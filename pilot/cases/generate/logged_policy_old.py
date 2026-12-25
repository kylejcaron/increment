"""Numeric snapshot of the public behaviour of logged-policy evaluation in ``increment``.

Saved at commit 1c259b6eb (tag ``answer-key-2026-12-25``) as
``pilot/cases/logged_policy_old.json.xz``; a path ending in ``.xz`` is written and read
compressed. Recording, comparing and the command line are shared with the other reference
scripts: ``_record.py`` beside this file.

    python logged_policy_old.py write <path.json>   record every call's public output
    python logged_policy_old.py compare <path>      recompute and print every difference; exit 1 if any
    python logged_policy_old.py list                print the call ids and what each exercises

``compare`` accepts ``--ignore-digests`` to skip fields whose saved and current values are
both opaque content digests (``sha256:...`` or a 64-hex string).

Only public entry points are imported: ``increment.estimators`` (the four documented names),
``increment.logged_policy`` (records, the protocol, constants and the refusal table),
``increment.results`` (the result type) and ``increment.simulate`` (the guide's own data).
Inputs are literal or seeded; nothing touches the network, a clock or a file.

Run it with the working directory (or ``PYTHONPATH``) at the checkout to measure; the
package directory in use is printed on stderr and never recorded.
"""

from __future__ import annotations

import copy
import enum
import inspect
import math
import pickle
import sys
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import UTC, date, datetime, time, timedelta, timezone, tzinfo
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa

import increment.estimators as estimators_module
import increment.logged_policy as logged_policy_module
import increment.results as results_module
from increment.estimators import (
    LoggedTrace,
    PolicyRegistry,
    TabularPolicy,
    estimate_policy_contrast,
)
from increment.logged_policy import (
    ESS_FLOOR,
    INDEPENDENT_UNIT_FLOOR,
    LOGGED_POLICY_REFUSALS,
    PROPENSITY_FLOOR,
    REFERENCE_POLICY_V1,
    TARGET_POLICY_V1,
    DecisionRecord,
    PolicyValueContrast,
    StochasticPolicy,
)
from increment.simulate import simulate_logged_run, simulate_logged_trace, true_policy_value

# The script is also executed from other directories, where its own is not on the path.
# The comparison tests read ``norm``, ``flatten`` and ``record`` from this module.
sys.path.append(str(Path(__file__).parent))
from _record import attempt, flatten, main, norm, raised, record, registry  # noqa: F401

CALLS, call = registry()

Record = dict[str, Any]
Law = Mapping[Any, Mapping[str, float]]

# --------------------------------------------------------------------------------------
# Inputs: decision records as plain mappings, the policies, and what a call reads back.
# --------------------------------------------------------------------------------------

START = datetime(2026, 1, 1, tzinfo=UTC)
PERIOD = timedelta(hours=2)
DELAY = timedelta(hours=1)
AB = ("A", "B")
HALF = {"A": 0.5, "B": 0.5}
UNIFORM: Law = {0: HALF, 1: HALF}
SKEWED: Law = {0: {"A": 0.7, "B": 0.3}, 1: {"A": 0.4, "B": 0.6}}
THREE: Law = {0: {"A": 0.2, "B": 0.3, "C": 0.5}, 1: {"A": 0.5, "B": 0.3, "C": 0.2}}
BASE_REWARD = (0.30, 0.50)


def decision(unit: str, index: int, action: str, reward: float | None, **changes: Any) -> Record:
    """One decision record as a mapping; ``changes`` replace or add fields."""
    when = START + (index - 1) * PERIOD
    out: Record = {
        "decision_time": when,
        "unit_id": unit,
        "decision_index": index,
        "candidate_actions": AB,
        "chosen_action": action,
        "propensity": 0.5,
        "logging_policy_id": "logger",
        "logging_policy_version": "v1",
        "pre_decision_context": {"x": 0},
        "update_batch": "b000",
        "reward_observation_boundary": when + DELAY,
        "reward": reward,
    }
    return out | changes


def one(**changes: Any) -> Record:
    """The single record ``u1`` at decision 1, with ``changes``."""
    return decision("u1", 1, "A", 1.0) | changes


def logged(
    n_units: int,
    horizon: int,
    seed: int,
    *,
    law: Law = UNIFORM,
    dependence: float = 0.0,
    effect: float = 0.1,
    transform: Callable[[float], Any] = float,
    **fixed: Any,
) -> tuple[list[Record], list[dict[str, float]]]:
    """Seeded records under one fixed logging law over the binary context ``x``.

    Rewards are Bernoulli with mean ``BASE_REWARD[x] +- effect * k`` for the k-th action
    (plus at ``x = 0``, minus at ``x = 1``); with ``dependence`` above zero a non-first
    action pushes the next context toward ``x = 1``. Returns the records and, in the same
    order, the complete logging distribution of each.
    """
    rng = np.random.default_rng(seed)
    records, laws = [], []
    for unit in range(n_units):
        p_one, prior = 0.5, None
        for index in range(1, horizon + 1):
            x = int(rng.random() < p_one)
            distribution = dict(law[x])
            actions = tuple(distribution)
            draw, cumulative, action = rng.random(), 0.0, actions[-1]
            for name, probability in distribution.items():
                cumulative += probability
                if draw < cumulative:
                    action = name
                    break
            rank = actions.index(action)
            mean = BASE_REWARD[x] + (1.0 if x == 0 else -1.0) * effect * rank
            reward = float(rng.random() < mean)
            records.append(
                decision(
                    f"u{unit + 1:05d}",
                    index,
                    action,
                    transform(reward),
                    candidate_actions=actions,
                    propensity=distribution[action],
                    pre_decision_context={"x": x, "prior": prior},
                    **fixed,
                )
            )
            laws.append(distribution)
            prior = reward
            p_one = min(0.95, max(0.05, 0.5 + 0.5 * dependence * (rank > 0)))
    return records, laws


def grid(
    n_units: int,
    horizon: int,
    cell: Callable[[int, int], Mapping[str, Any]],
) -> list[Record]:
    """Literal records: ``cell(unit, index)`` gives action, reward and any other field."""
    out = []
    for unit in range(n_units):
        for index in range(1, horizon + 1):
            fields = dict(cell(unit, index))
            out.append(
                decision(
                    f"u{unit + 1:03d}", index, fields.pop("action"), fields.pop("reward"), **fields
                )
            )
    return out


def alternating(unit: int, index: int) -> dict[str, Any]:
    """A fixed pattern over two actions, two contexts and rewards 0 to 4."""
    return {
        "action": "AB"[(unit + index) % 2],
        "reward": float((unit * 7 + index * 3) % 5),
        "pre_decision_context": {"x": (unit // 2 + index) % 2},
    }


def tabular(policy_id: str, law: Law, *, version: str = "v1", **fields: Any) -> Any:
    return TabularPolicy(policy_id=policy_id, version=version, probabilities=law, **fields)


def flat(policy_id: str, distribution: Mapping[str, float], *, version: str = "v1") -> Any:
    """A policy that ignores the history."""
    return TabularPolicy(policy_id=policy_id, version=version, default=distribution)


def target() -> Any:
    """The guide's target: ``B`` with probability 0.8 at ``x = 0`` and 0.2 at ``x = 1``."""
    return tabular("context-aware", {0: {"A": 0.2, "B": 0.8}, 1: {"A": 0.8, "B": 0.2}})


def reference() -> Any:
    """The guide's reference: uniform at every history."""
    return flat("uniform", HALF)


def logger(law: Law = UNIFORM, policy_id: str = "logger", version: str = "v1") -> Any:
    """A registry holding the one logging policy the records name."""
    return PolicyRegistry([tabular(policy_id, law, version=version)])


class HashableMapping(dict):
    """A mapping that can be a key; frozen, it is a read-only mapping that cannot."""

    def __hash__(self) -> int:  # type: ignore[override]
        return 7


class Rule:
    """A hand-written policy: any object with an id, a version and ``probability``."""

    def __init__(self, policy_id: str, version: str, rule: Callable[[str, Any], Any]) -> None:
        self.policy_id = policy_id
        self.version = version
        self._rule = rule

    def probability(self, action: str, context: Mapping[str, Any]) -> Any:
        return self._rule(action, context)


def registered(records: Iterable[Any], law: Law = UNIFORM, **options: Any) -> Any:
    return LoggedTrace.from_records(records, registry=logger(law), **options)


def recorded(records: Iterable[Any], laws: Iterable[Any], **options: Any) -> Any:
    return LoggedTrace.from_records(records, logging_distributions=laws, **options)


def halves(records: Sequence[Any]) -> list[dict[str, float]]:
    return [dict(HALF) for _ in records]


def describe(trace: Any, *, records: int | None = 2) -> dict[str, Any]:
    """What a user reads off a trace; ``records=None`` keeps every record."""
    kept = trace.records if records is None else trace.records[:records]
    out = {
        "horizon": trace.horizon,
        "n_units": trace.n_units,
        "n_records": len(trace.records),
        "candidate_actions": trace.candidate_actions,
        "unit_ids": trace.unit_ids if records is None else trace.unit_ids[:3],
        "last_unit_id": trace.unit_ids[-1],
        "logging_policy_versions": trace.logging_policy_versions,
        "update_batches": trace.update_batches,
        "records": kept,
        "last_record": trace.records[-1],
        "logging_distributions": (
            trace.logging_distributions
            if records is None
            else trace.logging_distributions[:records]
        ),
        "logging_policy_label": trace.records[0].logging_policy,
    }
    return norm(out)


def spelled(value: Any) -> Any:
    """A context with the scalar types the recorder knows by name only written out."""
    if isinstance(value, Mapping):
        return {key: spelled(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(spelled(item) for item in value)
    if isinstance(value, frozenset):
        return frozenset(spelled(item) for item in value)
    if isinstance(value, uuid.UUID):
        return f"uuid:{value}"
    if isinstance(value, time):
        return f"time:{value.isoformat()}"
    return value


def table(policy: Any) -> dict[str, Any]:
    """A tabular policy with every key by ``repr``, so ``1`` and ``"1"`` stay apart."""
    return {
        "policy_id": policy.policy_id,
        "version": policy.version,
        "context_key": policy.context_key,
        "probabilities": [
            [repr(key), dict(distribution)]
            for key, distribution in sorted(
                policy.probabilities.items(), key=lambda kv: repr(kv[0])
            )
        ],
        "default": None if policy.default is None else dict(policy.default),
    }


def contrast(trace: Any, *policies: Any, **options: Any) -> Any:
    """The contrast of the guide's two policies, or of the two given, as recorded."""
    pair = policies or (target(), reference())
    return attempt(lambda: estimate_policy_contrast(trace, *pair, **options))


def each(cases: Mapping[str, Any], function: Callable[[Any], Any]) -> dict[str, Any]:
    """One named sub-result per case."""
    return {name: attempt(lambda value=value: function(value)) for name, value in cases.items()}


def standard(n_units: int = 200, horizon: int = 3, seed: int = 11, **options: Any) -> Any:
    """A registry-admitted seeded trace under the uniform logger."""
    law = options.pop("law", UNIFORM)
    records, _ = logged(n_units, horizon, seed, law=law, **options)
    return registered(records, law)


def frame_rows(
    records: Sequence[Record], laws: Sequence[Mapping[str, float]] | None = None
) -> list[Record]:
    """Frame rows as the reference page builds them: context in columns, the law in one."""
    rows = []
    for position, item in enumerate(records):
        row = dict(item)
        row.update(row.pop("pre_decision_context"))
        if laws is not None:
            row["logging_distribution"] = dict(laws[position])
        rows.append(row)
    return rows


# --------------------------------------------------------------------------------------
# doc: the examples of the guide and the reference page, as written
# --------------------------------------------------------------------------------------


@call("doc.guide_example", "the guide's example: a simulated uniform logger, 200 units, horizon 3")
def doc_guide_example() -> Any:
    run = simulate_logged_run("fixed_random", n_units=200, horizon=3, seed=7)
    target_policy = TabularPolicy(
        policy_id="context-aware",
        version="v1",
        probabilities={0: {"A": 0.2, "B": 0.8}, 1: {"A": 0.8, "B": 0.2}},
    )
    reference_policy = TabularPolicy(
        policy_id="uniform", version="v1", default={"A": 0.5, "B": 0.5}
    )
    result = estimate_policy_contrast(run.trace, target_policy, reference_policy, alpha=0.05)
    return {
        "contrast": result,
        "asserts": {
            "estimator": result.estimator == "trajectory_hajek_ipw",
            "shape": result.n_units == 200 and result.horizon == 3,
            "ordered": result.lb < result.estimate < result.ub,
            "ess": min(result.ess_by_time) >= result.ess_floor,
            "target_exceeds_reference": result.estimate > 0,
        },
        "trace": describe(run.trace),
    }


@call(
    "doc.import_records", "the reference page's import example: four routes give the same records"
)
def doc_import_records() -> Any:
    run = simulate_logged_run("fixed_random", n_units=200, horizon=3, seed=7)
    records = [item.model_dump(mode="python") for item in run.trace.records]
    recorded_laws = [
        dict(zip(item.candidate_actions, probabilities, strict=True))
        for item, probabilities in zip(
            run.trace.records, run.trace.logging_distributions, strict=True
        )
    ]
    registry_trace = LoggedTrace.from_records(records, registry=run.registry)
    recorded_trace = LoggedTrace.from_records(records, logging_distributions=recorded_laws)
    frame_records = []
    for item, law in zip(records, recorded_laws, strict=True):
        row = dict(item)
        row.update(row.pop("pre_decision_context"))
        row["logging_distribution"] = law
        frame_records.append(row)
    frame = pd.DataFrame(frame_records, dtype=object)
    frame_trace = LoggedTrace.from_frame(
        frame,
        logging_distribution_column="logging_distribution",
        context_columns=("x", "prior"),
    )
    registry_frame_trace = LoggedTrace.from_frame(
        frame.drop(columns="logging_distribution"),
        registry=run.registry,
        context_columns=("x", "prior"),
    )
    routes = {
        "registry": registry_trace,
        "recorded": recorded_trace,
        "frame_recorded": frame_trace,
        "frame_registry": registry_frame_trace,
    }
    return {
        "same_records": {
            name: trace.records == run.trace.records for name, trace in routes.items()
        },
        "same_trace": {name: trace == run.trace for name, trace in routes.items()},
        "traces": {name: describe(trace) for name, trace in routes.items()},
        "contrasts": {name: contrast(trace) for name, trace in routes.items()},
        "registry_versions": run.registry.versions,
    }


@call("doc.three_candidates", "the reference page's recorded law over candidates A, B and C")
def doc_three_candidates() -> Any:
    law = {"A": 0.2, "B": 0.3, "C": 0.5}
    records = [
        decision("u1", 1, "C", 1.0, candidate_actions=("A", "B", "C"), propensity=0.5),
        decision("u1", 2, "A", 0.0, candidate_actions=("A", "B", "C"), propensity=0.2),
        decision("u2", 1, "B", 2.0, candidate_actions=("A", "B", "C"), propensity=0.3),
        decision("u2", 2, "C", 1.0, candidate_actions=("A", "B", "C"), propensity=0.5),
    ]
    return {
        "recorded": attempt(lambda: describe(recorded(records, [law] * 4), records=None)),
        "reordered_keys": attempt(
            lambda: recorded(records, [{"C": 0.5, "A": 0.2, "B": 0.3}] * 4).logging_distributions
        ),
        "chosen_propensity_alone": attempt(lambda: LoggedTrace.from_records(records)),
    }


@call("doc.persist_python", "Python persistence keeps every key type: dump, deepcopy and pickle")
def doc_persist_python() -> Any:
    when = datetime(2026, 1, 1, 12, tzinfo=UTC)
    policy = TabularPolicy(
        policy_id="mixed",
        version="v1",
        context_key="segment",
        probabilities={
            1: {"A": 1.0, "B": 0.0},
            "1": {"A": 0.0, "B": 1.0},
            (1, "a"): {"A": 0.25, "B": 0.75},
            when: {"A": 0.5, "B": 0.5},
        },
        default={"A": 0.9, "B": 0.1},
    )
    no_default = tabular("no-default", {"lo": {"A": 1.0}})
    copies = {
        "validate": lambda p: TabularPolicy.model_validate(p.model_dump(mode="python")),
        "deepcopy": copy.deepcopy,
        "pickle": lambda p: pickle.loads(pickle.dumps(p)),
        "model_copy": lambda p: p.model_copy(),
        "model_copy_deep": lambda p: p.model_copy(deep=True),
    }
    contexts = {"int": 1, "str": "1", "tuple": (1, "a"), "list": [1, "a"], "when": when, "other": 2}
    out: dict[str, Any] = {"table": table(policy), "dump": attempt(lambda: table(policy))}
    for name, rebuild in copies.items():
        out[name] = {
            "equal": attempt(lambda rebuild=rebuild: rebuild(policy) == policy),
            "table": attempt(lambda rebuild=rebuild: table(rebuild(policy))),
            "probabilities": each(
                contexts,
                lambda value, rebuild=rebuild: [
                    rebuild(policy).probability(action, {"segment": value}) for action in AB
                ],
            ),
            "no_default": attempt(lambda rebuild=rebuild: table(rebuild(no_default))),
            "no_default_equal": attempt(lambda rebuild=rebuild: rebuild(no_default) == no_default),
        }
    return out


@call("doc.persist_json", "JSON persistence: string keys round trip, any other key type refuses")
def doc_persist_json() -> Any:
    policies = {
        "string_keys": tabular("s", {"lo": {"A": 0.25, "B": 0.75}, "hi": HALF}, default=HALF),
        "default_only": flat("d", HALF),
        "no_default": tabular("n", {"lo": {"A": 1.0}}),
        "empty": TabularPolicy(policy_id="e", version="v1"),
        "int_keys": tabular("i", {0: HALF, 1: HALF}),
        "mixed_keys": tabular("m", {"1": HALF, 1: HALF, (1, 2): HALF, None: HALF, 1.5: HALF}),
        "bool_key": tabular("b", {True: HALF}),
        "builtin_target": TARGET_POLICY_V1,
        "builtin_reference": REFERENCE_POLICY_V1,
    }
    out = {}
    for name, policy in policies.items():
        out[name] = {
            "dump_json": attempt(lambda policy=policy: policy.model_dump(mode="json")),
            "dump_json_text": attempt(lambda policy=policy: policy.model_dump_json()),
            "round_trip_equal": attempt(
                lambda policy=policy: (
                    TabularPolicy.model_validate_json(policy.model_dump_json()) == policy
                )
            ),
            "round_trip_table": attempt(
                lambda policy=policy: table(
                    TabularPolicy.model_validate(policy.model_dump(mode="json"))
                )
            ),
            "dump_python": attempt(lambda policy=policy: table(policy)),
        }
    return out


@call("doc.constants", "the documented floors, the built-in policies and the refusal table")
def doc_constants() -> Any:
    return {
        "PROPENSITY_FLOOR": PROPENSITY_FLOOR,
        "ESS_FLOOR": ESS_FLOOR,
        "INDEPENDENT_UNIT_FLOOR": INDEPENDENT_UNIT_FLOOR,
        "TARGET_POLICY_V1": table(TARGET_POLICY_V1),
        "REFERENCE_POLICY_V1": table(REFERENCE_POLICY_V1),
        "refusals": {
            code: {"class": spec.error_type.__name__, "code": spec.code}
            for code, spec in LOGGED_POLICY_REFUSALS.items()
        },
        "exports": sorted(logged_policy_module.__all__),
        "result_type_is_shared": results_module.PolicyValueContrast is PolicyValueContrast,
        "protocol": {
            "tabular": isinstance(target(), StochasticPolicy),
            "rule": isinstance(Rule("r", "v1", lambda action, context: 0.5), StochasticPolicy),
            "mapping": isinstance({"policy_id": "p"}, StochasticPolicy),
        },
    }


@call(
    "doc.slashes_in_ids", "ids and versions are opaque: slashes allowed, equal labels do not merge"
)
def doc_slashes_in_ids() -> Any:
    records, _ = logged(
        120, 2, 3, logging_policy_id="team/logger", logging_policy_version="2026/01"
    )
    one_logger = LoggedTrace.from_records(
        records, registry=logger(UNIFORM, "team/logger", "2026/01")
    )
    mixed = [
        item
        | (
            {"logging_policy_id": "a/b", "logging_policy_version": "c"}
            if item["unit_id"] < "u00021"
            else {"logging_policy_id": "a", "logging_policy_version": "b/c"}
        )
        for item in records
    ]
    two = PolicyRegistry(
        [tabular("a/b", UNIFORM, version="c"), tabular("a", UNIFORM, version="b/c")]
    )
    two_loggers = LoggedTrace.from_records(mixed, registry=two)
    return {
        "one_logger": {"trace": describe(one_logger), "contrast": contrast(one_logger)},
        "two_loggers_one_label": {
            "versions": two_loggers.logging_policy_versions,
            "registry": two.versions,
            "contrast": contrast(two_loggers),
        },
    }


@call(
    "doc.zero_support", "a zero logging probability is allowed only where both policies assign zero"
)
def doc_zero_support() -> Any:
    actions = ("A", "B", "C")
    law = {"A": 0.5, "B": 0.5, "C": 0.0}
    records = grid(
        40,
        2,
        lambda unit, index: alternating(unit, index) | {"candidate_actions": actions},
    )
    trace = recorded(records, [law] * len(records))
    by_registry = LoggedTrace.from_records(records, registry=PolicyRegistry([flat("logger", law)]))
    with_c = flat("wants-c", {"A": 0.4, "B": 0.4, "C": 0.2})
    return {
        "both_zero": contrast(trace, flat("t", {"A": 0.3, "B": 0.7, "C": 0.0}), reference()),
        "both_zero_registry": contrast(
            by_registry, flat("t", {"A": 0.3, "B": 0.7, "C": 0.0}), reference()
        ),
        "target_positive": contrast(trace, with_c, reference()),
        "reference_positive": contrast(trace, reference(), with_c),
        "both_positive": contrast(trace, with_c, with_c),
        "distributions": trace.logging_distributions[:2],
    }


@call(
    "doc.hand_written_policy", "a StochasticPolicy object stands in for a table, also as the logger"
)
def doc_hand_written_policy() -> Any:
    records, _ = logged(400, 3, 5)
    sticky = Rule(
        "sticky",
        "v2",
        lambda action, context: (
            0.5
            if context["prior"] is None
            else (0.9 if (action == "B") == (context["prior"] > 0) else 0.1)
        ),
    )
    uniform_rule = Rule("uniform-rule", "v1", lambda action, context: 0.5)
    by_rule = LoggedTrace.from_records(
        records, registry=PolicyRegistry([Rule("logger", "v1", lambda action, context: 0.5)])
    )
    trace = registered(records)
    return {
        "history_dependent_target": contrast(trace, sticky, reference()),
        "rule_reference": contrast(trace, target(), uniform_rule),
        "numpy_outputs": contrast(
            trace, target(), Rule("np", "v1", lambda action, context: np.float32(0.5))
        ),
        "fraction_outputs": contrast(
            trace, target(), Rule("fr", "v1", lambda action, context: Fraction(1, 2))
        ),
        "integer_outputs": contrast(
            trace, Rule("always-a", "v1", lambda action, context: int(action == "A")), reference()
        ),
        "rule_logger_same_trace": by_rule == trace,
        "rule_logger": contrast(by_rule),
    }


@call("doc.entry_points", "the entry points and their options: names, order, kinds and defaults")
def doc_entry_points() -> Any:
    def default_of(field: Any) -> Any:
        if field.is_required():
            return "<required>"
        return "<factory>" if field.default_factory is not None else field.default

    def options(function: Any) -> list[list[Any]]:
        return [
            [
                name,
                parameter.kind.name,
                "<required>" if parameter.default is parameter.empty else parameter.default,
            ]
            for name, parameter in inspect.signature(function).parameters.items()
        ]

    return {
        "estimate_policy_contrast": options(estimate_policy_contrast),
        "from_records": options(LoggedTrace.from_records),
        "from_frame": options(LoggedTrace.from_frame),
        "registry": options(PolicyRegistry),
        "tabular_policy_fields": {
            name: default_of(field) for name, field in TabularPolicy.model_fields.items()
        },
        "decision_record_fields": {
            name: default_of(field) for name, field in DecisionRecord.model_fields.items()
        },
        "trace_fields": sorted(LoggedTrace.model_fields),
        "result_defaults": {
            name: field.default
            for name, field in PolicyValueContrast.model_fields.items()
            if not field.is_required()
        },
        "estimators_exports": [
            name
            for name in (
                "estimate_policy_contrast",
                "LoggedTrace",
                "PolicyRegistry",
                "TabularPolicy",
            )
            if getattr(estimators_module, name) is getattr(logged_policy_module, name)
        ],
    }


# --------------------------------------------------------------------------------------
# option: every documented option, its range and just outside it
# --------------------------------------------------------------------------------------


@call("option.alpha.accepted", "alpha at its default, typical values and both ends of (0, 1)")
def option_alpha_accepted() -> Any:
    trace = standard()
    levels = {
        "default": None,
        "0.05": 0.05,
        "0.1": 0.1,
        "0.01": 0.01,
        "0.5": 0.5,
        "1e-12": 1e-12,
        "1e-300": 1e-300,
        "1e-323": 1e-323,
        "smallest_float": 5e-324,
        "0.999999": 0.999999,
        "below_one": math.nextafter(1.0, 0.0),
        "numpy_float64": np.float64(0.05),
    }
    return each(
        levels, lambda alpha: contrast(trace, **({} if alpha is None else {"alpha": alpha}))
    )


@call("option.alpha.refused", "alpha outside (0, 1) or not a float")
def option_alpha_refused() -> Any:
    trace = standard()
    levels = {
        "zero": 0.0,
        "one": 1.0,
        "negative": -0.05,
        "negative_zero": -0.0,
        "above_one": 1.5,
        "nan": math.nan,
        "inf": math.inf,
        "int_one": 1,
        "int_zero": 0,
        "true": True,
        "text": "0.05",
        "none": None,
        "decimal": Decimal("0.05"),
        "fraction": Fraction(1, 20),
        "numpy_float32": np.float32(0.05),
        "tuple": (0.05,),
    }
    return each(levels, lambda alpha: contrast(trace, alpha=alpha))


@call("option.alpha.small_sample", "alpha on 20 units: the critical value at 19 degrees of freedom")
def option_alpha_small_sample() -> Any:
    trace = standard(20, 2, 13)
    same = (reference(), flat("uniform-too", HALF))
    return {
        "0.05": contrast(trace, *same),
        "0.2": contrast(trace, *same, alpha=0.2),
        "1e-12": contrast(trace, *same, alpha=1e-12),
        "trace": describe(trace),
    }


@call("option.horizon", "horizon: derived, given equal, longer, shorter, zero and other types")
def option_horizon() -> Any:
    records, laws = logged(90, 3, 17)
    horizons = {
        "derived": None,
        "equal": 3,
        "longer": 4,
        "shorter": 2,
        "one": 1,
        "zero": 0,
        "negative": -1,
        "text": "3",
        "float": 3.0,
        "fractional": 2.5,
        "true": True,
        "huge": 2**62,
    }

    def read(horizon: Any) -> Any:
        trace = registered(records, horizon=horizon)
        return {"horizon": trace.horizon, "n_units": trace.n_units, "contrast": contrast(trace)}

    frame = pl.DataFrame(frame_rows(records, laws))
    return {
        "records": each(horizons, read),
        "recorded": each(
            {"equal": 3, "longer": 4},
            lambda horizon: recorded(records, laws, horizon=horizon).horizon,
        ),
        "frame": each(
            {"derived": None, "equal": 3, "longer": 4, "zero": 0},
            lambda horizon: (
                LoggedTrace.from_frame(
                    frame, registry=logger(), context_columns=("x", "prior"), horizon=horizon
                ).horizon
            ),
        ),
    }


@call(
    "option.admission_route", "exactly one logging-law source: registry or recorded distributions"
)
def option_admission_route() -> Any:
    records, laws = logged(80, 2, 19)
    frame = pd.DataFrame(frame_rows(records, laws), dtype=object)
    by_registry = registered(records)
    by_record = recorded(records, laws)
    return {
        "records": {
            "registry": describe(by_registry),
            "recorded": describe(by_record),
            "same": by_registry == by_record,
            "both": attempt(
                lambda: LoggedTrace.from_records(
                    records, registry=logger(), logging_distributions=laws
                )
            ),
            "neither": attempt(lambda: LoggedTrace.from_records(records)),
            "both_empty_records": attempt(
                lambda: LoggedTrace.from_records([], registry=logger(), logging_distributions=[])
            ),
        },
        "frame": {
            "registry": attempt(
                lambda: (
                    LoggedTrace.from_frame(frame, registry=logger(), context_columns=("x", "prior"))
                    == by_registry
                )
            ),
            "recorded": attempt(
                lambda: (
                    LoggedTrace.from_frame(
                        frame,
                        logging_distribution_column="logging_distribution",
                        context_columns=("x", "prior"),
                    )
                    == by_registry
                )
            ),
            "both": attempt(
                lambda: LoggedTrace.from_frame(
                    frame, registry=logger(), logging_distribution_column="logging_distribution"
                )
            ),
            "neither": attempt(lambda: LoggedTrace.from_frame(frame)),
        },
        "contrast": {"registry": contrast(by_registry), "recorded": contrast(by_record)},
    }


@call(
    "option.context_columns",
    "frame context columns: default, several, none, missing, a bare string",
)
def option_context_columns() -> Any:
    records, laws = logged(80, 2, 23)
    frame = pd.DataFrame(frame_rows(records, laws), dtype=object)
    columns = {
        "default": None,
        "x": ("x",),
        "x_prior": ("x", "prior"),
        "prior_x": ("prior", "x"),
        "list": ["x", "prior"],
        "none": (),
        "missing": ("x", "segment"),
        "bare_string_x": "x",
        "bare_string_prior": "prior",
        "record_field": ("x", "reward"),
    }

    def read(chosen: Any) -> Any:
        options = {} if chosen is None else {"context_columns": chosen}
        trace = LoggedTrace.from_frame(frame, registry=logger(), **options)
        return {
            "context": trace.records[1].pre_decision_context,
            "contrast": contrast(trace),
            "policy_reading_prior": contrast(
                trace,
                target(),
                Rule(
                    "needs-prior",
                    "v1",
                    lambda action, context: 0.5 if context["prior"] is None else 0.5,
                ),
            ),
        }

    return each(columns, read)


@call(
    "option.context_key",
    "TabularPolicy.context_key: default x, another key, a key the context lacks",
)
def option_context_key() -> Any:
    records, _ = logged(60, 2, 29)
    trace = registered(records)
    on_prior = tabular(
        "on-prior",
        {None: HALF, 0.0: {"A": 0.3, "B": 0.7}, 1.0: {"A": 0.7, "B": 0.3}},
        context_key="prior",
    )
    return {
        "x": contrast(trace),
        "prior": contrast(trace, on_prior, reference()),
        "absent_key_with_default": contrast(
            trace,
            tabular("absent", {0: {"A": 1.0, "B": 0.0}}, context_key="segment", default=HALF),
            reference(),
        ),
        "absent_key_no_default": contrast(
            trace, tabular("absent", {0: {"A": 1.0, "B": 0.0}}, context_key="segment"), reference()
        ),
        "untabulated_value_no_default": contrast(
            trace, tabular("partial", {0: {"A": 0.2, "B": 0.8}}), reference()
        ),
        "untabulated_value_default": contrast(
            trace,
            tabular("partial", {0: {"A": 0.2, "B": 0.8}}, default={"A": 0.8, "B": 0.2}),
            reference(),
        ),
        "empty_policy": contrast(
            trace, TabularPolicy(policy_id="empty", version="v1"), reference()
        ),
        "action_outside_table": contrast(
            trace, tabular("only-a", {0: {"A": 1.0}, 1: {"A": 1.0}}), reference()
        ),
        "extra_action_in_table": contrast(
            trace, flat("three", {"A": 0.4, "B": 0.4, "C": 0.2}), reference()
        ),
    }


@call("option.policy_lookup", "TabularPolicy.distribution and probability over context value types")
def option_policy_lookup() -> Any:
    when = datetime(2026, 1, 1, tzinfo=UTC)
    identifier = uuid.UUID(int=7)

    class Colour(enum.Enum):
        RED = "red"

    keyed = tabular(
        "keys",
        {
            1: {"A": 1.0},
            "1": {"B": 1.0},
            (1, 2): HALF,
            None: {"A": 0.1, "B": 0.9},
            b"k": {"A": 0.2, "B": 0.8},
            Decimal("2.5"): {"A": 0.3, "B": 0.7},
            date(2026, 1, 2): {"A": 0.4, "B": 0.6},
            when: {"A": 0.6, "B": 0.4},
            time(12, 30): {"A": 0.65, "B": 0.35},
            timedelta(hours=1): {"A": 0.7, "B": 0.3},
            identifier: {"A": 0.8, "B": 0.2},
            Colour.RED: {"A": 0.9, "B": 0.1},
            frozenset({1, 2}): {"A": 0.15, "B": 0.85},
            np.int64(7): {"A": 0.25, "B": 0.75},
            np.float32(0.5): {"A": 0.35, "B": 0.65},
            np.datetime64("2026-03-01"): {"A": 0.45, "B": 0.55},
            np.bool_(False): {"A": 0.55, "B": 0.45},
        },
    )
    values = {
        "int": 1,
        "true": True,
        "float_one": 1.0,
        "numpy_int": np.int64(1),
        "numpy_float32_one": np.float32(1.0),
        "decimal_one": Decimal(1),
        "fraction_one": Fraction(1),
        "text": "1",
        "tuple": (1, 2),
        "list": [1, 2],
        "none": None,
        "bytes": b"k",
        "decimal": Decimal("2.5"),
        "float_2.5": 2.5,
        "date": date(2026, 1, 2),
        "datetime": when,
        "datetime_other_zone": when.astimezone(timezone(timedelta(hours=5))),
        "datetime_naive": when.replace(tzinfo=None),
        "time": time(12, 30),
        "timedelta": timedelta(hours=1),
        "numpy_timedelta": np.timedelta64(1, "h"),
        "uuid": identifier,
        "enum": Colour.RED,
        "enum_value": "red",
        "set": {1, 2},
        "frozenset": frozenset({2, 1}),
        "seven": 7,
        "half": 0.5,
        "numpy_date": date(2026, 3, 1),
        "false": False,
        "zero": 0,
        "mapping": {"a": 1},
        "nested_list_with_mapping": [1, {"a": 1}],
        "nan": math.nan,
        "object": object(),
        "numpy_array": np.array([1, 2]),
        "numpy_longdouble": np.longdouble(1),
        "numpy_complex": np.complex128(1),
        "untabulated": "elsewhere",
    }
    with_default = tabular("keys-default", {1: {"A": 1.0}}, default={"A": 0.05, "B": 0.95})
    return {
        "table": table(keyed),
        "distribution": each(values, lambda value: dict(keyed.distribution({"x": value}))),
        "probability_b": each(values, lambda value: keyed.probability("B", {"x": value})),
        "default": each(values, lambda value: dict(with_default.distribution({"x": value}))),
        "missing_key": {
            "no_default": attempt(lambda: keyed.distribution({"y": 1})),
            "default": attempt(lambda: dict(with_default.distribution({}))),
            "unknown_action": attempt(lambda: keyed.probability("Z", {"x": 1})),
            "not_a_mapping": attempt(lambda: keyed.distribution([("x", 1)])),
        },
    }


# --------------------------------------------------------------------------------------
# threshold: one call on each side of every documented threshold
# --------------------------------------------------------------------------------------


@call(
    "threshold.propensity_floor", "PROPENSITY_FLOOR 0.05 on the chosen action: at, below and above"
)
def threshold_propensity_floor() -> Any:
    values = {
        "at_floor": 0.05,
        "just_below": math.nextafter(0.05, 0.0),
        "just_above": math.nextafter(0.05, 1.0),
        "0.049": 0.049,
        "tiny": 5e-324,
        "0.95": 0.95,
        "just_below_one": math.nextafter(1.0, 0.0),
        "one": 1.0,
        "zero": 0.0,
        "negative_zero": -0.0,
        "negative": -0.1,
        "above_one": 1.5,
        "nan": math.nan,
        "inf": math.inf,
        "negative_inf": -math.inf,
        "none": None,
        "text": "0.5",
        "decimal": Decimal("0.25"),
        "true": True,
    }
    return each(values, lambda value: DecisionRecord(**one(propensity=value)).propensity)


@call(
    "threshold.propensity_floor_unchosen",
    "the floor on unchosen actions, by registry and recorded law",
)
def threshold_propensity_floor_unchosen() -> Any:
    laws = {
        "at_floor": {"A": 0.95, "B": 0.05},
        "just_below": {"A": 1.0 - math.nextafter(0.05, 0.0), "B": math.nextafter(0.05, 0.0)},
        "0.04": {"A": 0.96, "B": 0.04},
        "zero": {"A": 1.0, "B": 0.0},
        "three_with_low": {"A": 0.5, "B": 0.47, "C": 0.03},
        "three_with_zero": {"A": 0.5, "B": 0.5, "C": 0.0},
    }

    def read(law: Mapping[str, float]) -> Any:
        actions = tuple(law)
        records = [
            decision(
                f"u{unit}", 1, "A", float(unit), candidate_actions=actions, propensity=law["A"]
            )
            for unit in range(1, 4)
        ]
        return {
            "recorded": attempt(lambda: recorded(records, [law] * 3).logging_distributions[0]),
            "registry": attempt(
                lambda: LoggedTrace.from_records(
                    records, registry=PolicyRegistry([flat("logger", law)])
                ).logging_distributions[0]
            ),
        }

    return each(laws, read)


@call("threshold.propensity_match", "logged propensity against the supplied law: relative 1e-9")
def threshold_propensity_match() -> Any:
    values = {
        "exact": 0.5,
        "one_ulp": math.nextafter(0.5, 1.0),
        "within_5e-10": 0.5 * (1.0 + 5e-10),
        "within_below": 0.5 * (1.0 - 5e-10),
        "outside_2e-9": 0.5 * (1.0 + 2e-9),
        "outside_below": 0.5 * (1.0 - 2e-9),
        "0.4": 0.4,
    }

    def read(value: float) -> Any:
        records = [one(propensity=value)]
        return {
            "registry": attempt(lambda: registered(records).records[0].propensity),
            "recorded": attempt(lambda: recorded(records, [HALF]).records[0].propensity),
        }

    return each(values, read) | {
        "zero_for_chosen": attempt(lambda: recorded([one()], [{"A": 0.0, "B": 1.0}])),
        "law_for_other_action": attempt(
            lambda: recorded([one(propensity=0.3)], [{"A": 0.7, "B": 0.3}])
        ),
    }


@call(
    "threshold.normalization",
    "a distribution must sum to one within 1e-12, in every place one is read",
)
def threshold_normalization() -> Any:
    sums = {
        "exact": 0.5,
        "within_4e-13": 0.5 + 4e-13,
        "within_below": 0.5 - 4e-13,
        "outside_2e-12": 0.5 + 2e-12,
        "outside_below": 0.5 - 2e-12,
        "0.4": 0.4,
    }
    records, _ = logged(40, 1, 31)
    trace = registered(records)

    def read(b: float) -> Any:
        law = {"A": 0.5, "B": b}
        return {
            "table": attempt(lambda: table(tabular("t", {0: law, 1: law}))),
            "default": attempt(lambda: table(flat("t", law))),
            "recorded_law": attempt(lambda: recorded([one()], [law]).logging_distributions),
            "registry_rule": attempt(
                lambda: (
                    LoggedTrace.from_records(
                        [one()],
                        registry=PolicyRegistry(
                            [Rule("logger", "v1", lambda action, context: law[action])]
                        ),
                    ).logging_distributions
                )
            ),
            "evaluated_rule": contrast(
                trace, Rule("r", "v1", lambda action, context: law[action]), reference()
            ),
        }

    return each(sums, read)


@call("threshold.unit_floor", "20 independent units: 19 refused, 20 and 21 accepted")
def threshold_unit_floor() -> Any:
    def read(n_units: int) -> Any:
        records = grid(n_units, 2, alternating)
        return contrast(registered(records), reference(), flat("uniform-too", HALF))

    return each({"1": 1, "2": 2, "19": 19, "20": 20, "21": 21}, read) | {
        "19_unequal_weights": contrast(registered(grid(19, 2, alternating))),
    }


def ess_trace(n_units: int = 21) -> Any:
    """Every unit chooses ``A``; the last unit alone has ``x = 1``, so it alone is reweighted."""
    law = {0: HALF, 1: {"A": 0.4, "B": 0.6}}
    records = grid(
        n_units,
        1,
        lambda unit, index: {
            "action": "A",
            "reward": float(unit % 3),
            "pre_decision_context": {"x": int(unit == n_units - 1)},
            "propensity": 0.4 if unit == n_units - 1 else 0.5,
        },
    )
    return registered(records, law)


@call("threshold.ess_floor", "ESS_FLOOR 20 for both policies: exactly 20, just above, just below")
def threshold_ess_floor() -> Any:
    def weighted(share: float) -> Any:
        # Weights 0.8 on twenty units and ``share / 0.4`` on one.
        return tabular("weighted", {0: {"A": 0.4, "B": 0.6}, 1: {"A": share, "B": 1.0 - share}})

    trace = ess_trace()
    shares = {
        "ratio_2.1_above": 0.672,
        "ratio_2.11_below": 0.6752,
        "zero_weight_exactly_20": 0.0,
        "equal_weights_21": 0.32,
        "ratio_3_below": 0.96,
    }
    return {
        "target": each(shares, lambda share: contrast(trace, weighted(share), reference())),
        "reference": each(shares, lambda share: contrast(trace, reference(), weighted(share))),
        "both_below": contrast(trace, weighted(0.96), weighted(0.9)),
        "twenty_equal_units": contrast(
            ess_trace(20), weighted(0.32), tabular("as-logged", {0: HALF, 1: {"A": 0.4, "B": 0.6}})
        ),
        "twenty_units_one_unequal": contrast(ess_trace(20), weighted(0.32), flat("u", HALF)),
        "twenty_unequal_units": contrast(ess_trace(20), weighted(0.5), reference()),
    }


@call(
    "threshold.ess_floor_order",
    "which decision and policy an ESS refusal names; later decisions fall",
)
def threshold_ess_floor_order() -> Any:
    records, _ = logged(60, 4, 37)
    trace = registered(records)
    sharp = tabular("sharp", {0: {"A": 0.05, "B": 0.95}, 1: {"A": 0.95, "B": 0.05}})
    mild = tabular("mild", {0: {"A": 0.3, "B": 0.7}, 1: {"A": 0.7, "B": 0.3}})
    return {
        "target_sharp": contrast(trace, sharp, reference()),
        "reference_sharp": contrast(trace, reference(), sharp),
        "both_sharp": contrast(trace, sharp, sharp),
        "sharp_then_mild": contrast(trace, sharp, mild),
        "mild_then_sharp": contrast(trace, mild, sharp),
        "mild": contrast(trace, mild, reference()),
    }


@call(
    "threshold.boundary_time",
    "reward boundary against decision time: equal, before, after, mixed zones",
)
def threshold_boundary_time() -> Any:
    east = timezone(timedelta(hours=5))
    naive = START.replace(tzinfo=None)
    cases = {
        "equal": {"reward_observation_boundary": START},
        "one_microsecond_before": {
            "reward_observation_boundary": START - timedelta(microseconds=1)
        },
        "one_microsecond_after": {"reward_observation_boundary": START + timedelta(microseconds=1)},
        "same_instant_other_zone": {"reward_observation_boundary": START.astimezone(east)},
        "earlier_other_zone": {
            "reward_observation_boundary": (START - timedelta(seconds=1)).astimezone(east)
        },
        "both_naive": {"decision_time": naive, "reward_observation_boundary": naive + DELAY},
        "naive_decision": {"decision_time": naive},
        "naive_boundary": {"reward_observation_boundary": naive + DELAY},
        "text": {
            "decision_time": "2026-01-01T00:00:00Z",
            "reward_observation_boundary": "2026-01-01T01:00:00+00:00",
        },
        "text_naive_and_aware": {
            "decision_time": "2026-01-01T00:00:00",
            "reward_observation_boundary": "2026-01-01T01:00:00+00:00",
        },
        "date_only_text": {
            "decision_time": "2026-01-01",
            "reward_observation_boundary": "2026-01-02",
        },
        "epoch_seconds": {"decision_time": 0, "reward_observation_boundary": 3600},
        "date_objects": {
            "decision_time": date(2026, 1, 1),
            "reward_observation_boundary": date(2026, 1, 2),
        },
        "not_a_time": {"decision_time": "yesterday"},
    }

    def read(changes: Mapping[str, Any]) -> Any:
        item = DecisionRecord(**one(**changes))
        return [item.decision_time, item.reward_observation_boundary]

    return each(cases, read)


# --------------------------------------------------------------------------------------
# missing: results whose numbers sit at an edge, and the diagnostics a refusal carries
# --------------------------------------------------------------------------------------


def by_action(n_units: int, rewards: Mapping[str, float], horizon: int = 1) -> Any:
    """Half the units always choose ``A`` and half ``B``; the reward is fixed by the action."""
    records = grid(
        n_units,
        horizon,
        lambda unit, index: {"action": "AB"[unit % 2], "reward": rewards["AB"[unit % 2]]},
    )
    return registered(records)


@call(
    "missing.zero_standard_error", "se of exactly zero: p-value 1 at a zero estimate, 0 otherwise"
)
def missing_zero_standard_error() -> Any:
    always_a = flat("always-a", {"A": 1.0, "B": 0.0})
    always_b = flat("always-b", {"A": 0.0, "B": 1.0})
    split = by_action(64, {"A": 1.0, "B": 0.0})
    records, _ = logged(50, 2, 41)
    constant = [item | {"reward": 3.0} for item in records]
    return {
        "same_policy": contrast(standard(50, 2, 41), target(), target()),
        "equal_policies_two_ids": contrast(standard(50, 2, 41), reference(), flat("u2", HALF)),
        "constant_reward": contrast(registered(constant)),
        "reward_fixed_by_action": contrast(split, always_a, always_b),
        "reward_fixed_by_action_reversed": contrast(split, always_b, always_a),
        "reward_fixed_by_action_small_alpha": contrast(split, always_a, always_b, alpha=1e-300),
        "one_policy_degenerate": contrast(split, always_a, reference()),
    }


@call(
    "missing.weights_at_zero", "a policy that never plays the logged actions: ESS 0 in the refusal"
)
def missing_weights_at_zero() -> Any:
    always_a = flat("always-a", {"A": 1.0, "B": 0.0})
    all_b = grid(30, 2, lambda unit, index: {"action": "B", "reward": float(unit % 4)})
    late_b = grid(
        30,
        3,
        lambda unit, index: {
            "action": "B" if index == 3 else "AB"[unit % 2],
            "reward": float(unit % 4),
        },
    )
    few = grid(5, 2, lambda unit, index: {"action": "B", "reward": float(unit % 4)})
    return {
        "target_never": contrast(registered(all_b), always_a, reference()),
        "reference_never": contrast(registered(all_b), reference(), always_a),
        "both_never": contrast(registered(all_b), always_a, always_a),
        "from_third_decision": contrast(registered(late_b), always_a, reference()),
        "few_units": contrast(registered(few), always_a, reference()),
        "some_units_zero": contrast(by_action(80, {"A": 1.0, "B": 0.0}), always_a, reference()),
    }


@call("missing.weight_range", "cumulative weights past the float range: maximum weight inf or 0.0")
def missing_weight_range() -> Any:
    law = {"A": 0.05, "B": 0.95}

    def long(horizon: int) -> Any:
        """Twenty units always choose ``A``; twenty more choose ``B`` once, at the start."""

        def cell(unit: int, index: int) -> dict[str, Any]:
            action = "B" if unit >= 20 and index == 1 else "A"
            return {
                "action": action,
                "reward": float((unit * unit + 3 * index) % 7),
                "propensity": law[action],
            }

        records = grid(40, horizon, cell)
        return LoggedTrace.from_records(records, registry=PolicyRegistry([flat("logger", law)]))

    always_a = flat("always-a", {"A": 1.0, "B": 0.0})
    rarely_a = flat("rarely-a", {"A": 0.001, "B": 0.999})

    def brief(result: Any) -> Any:
        if "$raised" in result:
            return result
        keep = (
            "estimate se lb ub p_value target_value reference_value horizon n_units reference_df"
        ).split()
        ends = (
            "ess_by_time max_weight_by_time target_max_weight_by_time "
            "reference_max_weight_by_time min_propensity_by_time min_policy_probability_by_time"
        ).split()
        return {name: result[name] for name in keep} | {
            name: [result[name][0], result[name][-2], result[name][-1]] for name in ends
        }

    return {
        "overflow_240": brief(contrast(long(240), always_a, reference())),
        "finite_236": brief(contrast(long(236), always_a, reference())),
        "underflow_240": brief(contrast(long(240), rarely_a, reference())),
        "both_extreme_240": brief(contrast(long(240), always_a, rarely_a)),
    }


@call(
    "missing.unrepresentable",
    "rewards at the ends of the float range: estimate or interval refused",
)
def missing_unrepresentable() -> Any:
    big = 1.7e308
    always_a = flat("always-a", {"A": 1.0, "B": 0.0})
    always_b = flat("always-b", {"A": 0.0, "B": 1.0})
    split = by_action(64, {"A": big, "B": -big})
    records, _ = logged(80, 2, 43)
    wide = registered([item | {"reward": big if item["reward"] else -big} for item in records])
    high = registered([item | {"reward": big if item["reward"] else big / 2} for item in records])
    return {
        "estimate_overflows": contrast(split, always_a, always_b),
        "estimate_overflows_reversed": contrast(split, always_b, always_a),
        "one_side_fits": contrast(split, always_a, reference()),
        "wide_range": contrast(wide),
        "wide_range_small_alpha": contrast(wide, alpha=1e-12),
        "wide_range_alpha_1e-300": contrast(wide, alpha=1e-300),
        "near_maximum": contrast(high),
        "near_maximum_small_alpha": contrast(high, alpha=1e-12),
    }


@call(
    "missing.open_and_absent_values", "an open reward, a missing propensity and null context values"
)
def missing_open_and_absent_values() -> Any:
    records = grid(3, 2, alternating)
    opened = [
        item
        | ({"reward": None} if item["unit_id"] == "u002" and item["decision_index"] == 2 else {})
        for item in records
    ]
    return {
        "record_open_reward": attempt(lambda: DecisionRecord(**one(reward=None))),
        "record_reward_omitted": attempt(
            lambda: DecisionRecord(**{k: v for k, v in one().items() if k != "reward"}).reward
        ),
        "trace_open_reward": attempt(lambda: registered(opened)),
        "trace_all_open": attempt(
            lambda: registered([item | {"reward": None} for item in records])
        ),
        "propensity_missing": attempt(lambda: DecisionRecord(**one(propensity=None))),
        "propensity_omitted": attempt(
            lambda: DecisionRecord(**{k: v for k, v in one().items() if k != "propensity"})
        ),
        "context_omitted": attempt(
            lambda: (
                DecisionRecord(
                    **{k: v for k, v in one().items() if k != "pre_decision_context"}
                ).pre_decision_context
            )
        ),
        "context_null_value": attempt(
            lambda: DecisionRecord(**one(pre_decision_context={"x": None})).pre_decision_context
        ),
        "context_none": attempt(lambda: DecisionRecord(**one(pre_decision_context=None))),
        "null_context_through_policies": contrast(
            registered(
                [item | {"pre_decision_context": {"x": None}} for item in grid(24, 1, alternating)],
                {None: HALF},
            ),
            tabular("null-aware", {None: {"A": 0.3, "B": 0.7}}),
            reference(),
        ),
        "null_context_untabulated": contrast(
            LoggedTrace.from_records(
                [item | {"pre_decision_context": {"x": None}} for item in grid(24, 1, alternating)],
                registry=PolicyRegistry([flat("logger", HALF)]),
            ),
        ),
    }


# --------------------------------------------------------------------------------------
# refuse: declarations, columns and domains, values, unsupported requests, argument types
# --------------------------------------------------------------------------------------


@call(
    "refuse.declarations.policy",
    "TabularPolicy declarations that are not distributions or not tables",
)
def refuse_declarations_policy() -> Any:
    def build(**fields: Any) -> Callable[[], Any]:
        return lambda: table(TabularPolicy(**({"policy_id": "p", "version": "v1"} | fields)))

    cases = {
        "sums_below": build(default={"A": 0.5, "B": 0.4}),
        "sums_above": build(default={"A": 0.6, "B": 0.5}),
        "negative": build(default={"A": 1.5, "B": -0.5}),
        "above_one": build(probabilities={0: {"A": 1.5, "B": -0.5}}),
        "nan": build(default={"A": math.nan, "B": 0.5}),
        "inf": build(default={"A": math.inf, "B": 0.0}),
        "both_infinities": build(default={"A": math.inf, "B": -math.inf}),
        "empty_distribution": build(default={}),
        "empty_table_row": build(probabilities={0: {}}),
        "second_row_bad": build(probabilities={0: HALF, 1: {"A": 0.5, "B": 0.6}}),
        "table_and_default_bad": build(probabilities={0: {"A": 2.0}}, default={"A": 2.0}),
        "single_action": build(default={"A": 1.0}),
        "zero_and_one": build(default={"A": 0.0, "B": 1.0}),
        "text_probabilities": build(default={"A": "0.5", "B": "0.5"}),
        "integer_probabilities": build(default={"A": 1, "B": 0}),
        "boolean_probabilities": build(default={"A": True, "B": False}),
        "decimal_probabilities": build(default={"A": Decimal("0.1"), "B": Decimal("0.9")}),
        "none_probability": build(default={"A": None, "B": 1.0}),
        "non_text_action": build(default={1: 0.5, "B": 0.5}),
        "row_not_a_mapping": build(probabilities={0: [0.5, 0.5]}),
        "row_none": build(probabilities={0: None}),
        "table_is_list": build(probabilities=[HALF]),
        "table_is_none": build(probabilities=None),
        "table_key_unsupported": build(probabilities={object(): HALF}),
        "table_key_longdouble": build(probabilities={np.longdouble(1): HALF}),
        "table_as_pairs": lambda: TabularPolicy(
            policy_id="p", version="v1", probabilities=[({"a": 1}, HALF)]
        ),
        "table_key_hashable_mapping": build(probabilities={HashableMapping(a=1): HALF}),
        "default_is_list": build(default=[0.5, 0.5]),
        "empty_policy_id": build(policy_id=""),
        "empty_version": build(version=""),
        "numeric_policy_id": build(policy_id=7),
        "missing_version": lambda: TabularPolicy(policy_id="p"),
        "nothing": lambda: TabularPolicy(),
        "unknown_field": build(defaults=HALF),
        "context_key_not_text": build(context_key=1),
        "positional": lambda: TabularPolicy("p", "v1"),
        "numpy_keys_collapse": build(probabilities={np.int64(1): HALF, np.int32(2): HALF}),
        "true_and_one_collapse": build(
            probabilities=dict(zip((1, True), (HALF, {"A": 0.2, "B": 0.8}), strict=True))
        ),
    }
    return {name: attempt(thunk) for name, thunk in cases.items()}


@call("refuse.declarations.registry", "PolicyRegistry: duplicates, lookups and what it accepts")
def refuse_declarations_registry() -> Any:
    first, second = tabular("p", UNIFORM), tabular("p", SKEWED, version="v2")
    source = [first, second]
    held = PolicyRegistry(source)
    source.append(tabular("q", UNIFORM))
    return {
        "versions": held.versions,
        "contains": [("p", "v1") in held, ("q", "v1") in held, "p" in held],
        "contains_unhashable": attempt(lambda: ["p", "v1"] in held),
        "get": [held.get("p", "v2") is second, held.get("p", "v3") is None],
        "empty": attempt(lambda: PolicyRegistry([]).versions),
        "generator": attempt(lambda: PolicyRegistry(p for p in (first, second)).versions),
        "duplicate": attempt(lambda: PolicyRegistry([first, tabular("p", SKEWED)])),
        "same_object_twice": attempt(lambda: PolicyRegistry([first, first])),
        "same_id_other_version": attempt(lambda: PolicyRegistry([first, second]).versions),
        "duplicate_rule_and_table": attempt(
            lambda: PolicyRegistry([first, Rule("p", "v1", lambda action, context: 0.5)])
        ),
        "not_policies": attempt(lambda: PolicyRegistry([1, 2])),
        "mapping_entries": attempt(lambda: PolicyRegistry([{"policy_id": "p", "version": "v1"}])),
        "none": attempt(lambda: PolicyRegistry(None)),
        "single_policy": attempt(lambda: PolicyRegistry(first)),
        "no_argument": attempt(lambda: PolicyRegistry()),
        "new_attribute": attempt(lambda: setattr(held, "extra", 1)),
        "unhashable_id": attempt(lambda: PolicyRegistry([Rule(["p"], "v1", None)])),
    }


@call(
    "refuse.declarations.record",
    "DecisionRecord field declarations: lengths, ranges, types, extras",
)
def refuse_declarations_record() -> Any:
    cases = {
        "valid": {},
        "empty_unit_id": {"unit_id": ""},
        "integer_unit_id": {"unit_id": 1},
        "none_unit_id": {"unit_id": None},
        "index_zero": {"decision_index": 0},
        "index_negative": {"decision_index": -1},
        "index_text": {"decision_index": "2"},
        "index_float": {"decision_index": 2.0},
        "index_fractional": {"decision_index": 2.5},
        "index_true": {"decision_index": True},
        "index_none": {"decision_index": None},
        "index_above_int64": {"decision_index": 2**70},
        "no_candidates": {"candidate_actions": ()},
        "candidates_text": {"candidate_actions": "AB"},
        "candidates_list": {"candidate_actions": ["A", "B"]},
        "candidates_set": {"candidate_actions": {"A"}},
        "candidates_not_text": {"candidate_actions": (1, 2), "chosen_action": 1},
        "duplicate_candidates": {"candidate_actions": ("A", "B", "A")},
        "chosen_not_candidate": {"chosen_action": "C"},
        "chosen_none": {"chosen_action": None},
        "single_candidate": {"candidate_actions": ("A",)},
        "empty_action_name": {"candidate_actions": ("", "B"), "chosen_action": ""},
        "empty_policy_id": {"logging_policy_id": ""},
        "empty_version": {"logging_policy_version": ""},
        "empty_batch": {"update_batch": ""},
        "batch_none": {"update_batch": None},
        "unknown_field": {"arm": "A"},
        "reward_text": {"reward": "1.5"},
        "reward_words": {"reward": "high"},
        "reward_true": {"reward": True},
        "reward_decimal": {"reward": Decimal("1.5")},
        "reward_fraction": {"reward": Fraction(1, 3)},
        "reward_nan": {"reward": math.nan},
        "reward_inf": {"reward": math.inf},
        "reward_negative_inf": {"reward": -math.inf},
        "reward_huge_integer": {"reward": 10**400},
        "reward_largest_float": {"reward": sys.float_info.max},
        "reward_list": {"reward": [1.0]},
    }

    def read(changes: Mapping[str, Any]) -> Any:
        item = DecisionRecord(**one(**changes))
        return [
            item.unit_id,
            item.decision_index,
            item.candidate_actions,
            item.chosen_action,
            item.reward,
            item.logging_policy,
        ]

    def without(field: str) -> Any:
        return DecisionRecord(**{k: v for k, v in one().items() if k != field})

    return each(cases, read) | {
        "omitted": each(
            {name: name for name in one()},
            lambda field: without(field).model_dump(mode="python")[field],
        ),
        "positional": attempt(lambda: DecisionRecord(START, "u1")),
        "assign_field": attempt(lambda: setattr(DecisionRecord(**one()), "reward", 2.0)),
        "mutate_context": attempt(
            lambda: DecisionRecord(**one()).pre_decision_context.__setitem__("x", 1)
        ),
    }


@call(
    "refuse.declarations.context", "pre-decision context: supported values, freezing and refusals"
)
def refuse_declarations_context() -> Any:
    class Colour(enum.Enum):
        RED = "red"

    contexts = {
        "empty": {},
        "scalars": {
            "none": None,
            "flag": True,
            "count": 3,
            "level": 0.25,
            "name": "a",
            "raw": b"\x00\x01",
            "amount": Decimal("1.10"),
            "day": date(2026, 1, 1),
            "when": START,
            "clock": time(8, 30),
            "wait": timedelta(minutes=5),
            "id": uuid.UUID(int=1),
            "colour": Colour.RED,
        },
        "containers": {
            "list": [1, [2, 3]],
            "tuple": (1, 2),
            "set": {3, 1, 2},
            "frozen": frozenset({"a"}),
        },
        "nested_mapping": {"x": {"a": [1, {"b": 2}], (1, 2): 3, None: 4}},
        "numpy_scalars": {
            "i": np.int64(3),
            "f": np.float32(0.5),
            "f16": np.float16(0.25),
            "b": np.bool_(True),
            "d": np.datetime64("2026-01-01T00:00:00"),
            "t": np.timedelta64(90, "s"),
            "s": np.str_("a"),
        },
        "nan_and_inf": {"x": math.nan, "y": math.inf},
        "not_a_mapping_list": [("x", 1)],
        "not_a_mapping_text": "x",
        "none": None,
        "object_value": {"x": object()},
        "numpy_array": {"x": np.array([1, 2])},
        "numpy_longdouble": {"x": np.longdouble(1)},
        "numpy_complex": {"x": np.complex128(1)},
        "complex": {"x": 1j},
        "fraction": {"x": Fraction(1, 2)},
        "range": {"x": range(3)},
        "bytearray": {"x": bytearray(b"a")},
        "integer_key": {1: 2},
        "none_key": {None: 2},
        "nested_object": {"x": [1, {"a": object()}]},
        "nested_frozenset_key": {"x": {frozenset({1}): 1}},
        "nested_hashable_mapping_key": {"x": {HashableMapping(a=1): 1}},
        "pandas_timestamp": {"x": pd.Timestamp("2026-01-01", tz="UTC")},
        "pandas_na": {"x": pd.NA},
        "pandas_nat": {"x": pd.NaT},
    }
    return each(
        contexts,
        lambda context: spelled(
            DecisionRecord(**one(pre_decision_context=context)).pre_decision_context
        ),
    )


@call("refuse.columns.missing", "frame columns: each required one missing, extras, wrong names")
def refuse_columns_missing() -> Any:
    records, laws = logged(4, 2, 47)
    rows = frame_rows(records, laws)
    frame = pd.DataFrame(rows, dtype=object)
    needed = [name for name in frame.columns if name != "logging_distribution"]

    def read(native: Any, **options: Any) -> Any:
        options = {"registry": logger(), "context_columns": ("x", "prior")} | options
        return LoggedTrace.from_frame(native, **options).n_units

    return {
        "each_missing": each(
            {name: name for name in needed}, lambda name: read(frame.drop(columns=name))
        ),
        "several_missing": attempt(lambda: read(frame[["unit_id", "reward"]])),
        "no_columns": attempt(lambda: read(pd.DataFrame())),
        "law_column_missing": attempt(
            lambda: read(
                frame.drop(columns="logging_distribution"),
                registry=None,
                logging_distribution_column="logging_distribution",
            )
        ),
        "law_column_other_name": attempt(
            lambda: read(
                frame.rename(columns={"logging_distribution": "law"}),
                registry=None,
                logging_distribution_column="law",
            )
        ),
        "extra_columns_ignored": attempt(lambda: read(frame.assign(note="n", weight=1.0))),
        "context_in_one_column": attempt(
            lambda: read(
                pd.DataFrame(records, dtype=object), context_columns=("pre_decision_context",)
            )
        ),
        "context_column_unlisted": attempt(lambda: read(pd.DataFrame(records, dtype=object))),
        "renamed_case": attempt(lambda: read(frame.rename(columns={"unit_id": "Unit_ID"}))),
        "empty_frame": attempt(lambda: read(frame.iloc[0:0])),
        "empty_polars": attempt(lambda: read(pl.DataFrame(rows).head(0))),
    }


@call("refuse.columns.unit_id", "frame unit ids: text, integers, nulls, floats and colliding types")
def refuse_columns_unit_id() -> Any:
    records, laws = logged(4, 2, 53)
    rows = frame_rows(records, laws)

    def ids(values: Sequence[Any], build: Callable[[list[Record]], Any]) -> Any:
        swapped = [row | {"unit_id": values[position // 2]} for position, row in enumerate(rows)]
        trace = LoggedTrace.from_frame(
            build(swapped), registry=logger(), context_columns=("x", "prior")
        )
        return {"unit_ids": trace.unit_ids, "first": trace.records[0].unit_id}

    def as_object(swapped: list[Record]) -> Any:
        return pd.DataFrame(swapped, dtype=object)

    def as_pandas(swapped: list[Record]) -> Any:
        return pd.DataFrame(swapped)

    def as_polars(swapped: list[Record]) -> Any:
        return pl.DataFrame(swapped, strict=False)

    return {
        "pandas_object": each(
            {
                "text": ["a", "b", "c", "d"],
                "integers": [3, 1, 2, 10],
                "one_and_text_one": [1, "1", 2, 3],
                "one_and_float_one": [1, 1.0, 2, 3],
                "true_and_one": [True, 1, 2, 3],
                "float_ids": [1.0, 2.5, 3.0, 4.0],
                "none": ["a", None, "c", "d"],
                "nan": ["a", math.nan, "c", "d"],
                "inf": [1.0, math.inf, 3.0, 4.0],
                "pandas_na": ["a", pd.NA, "c", "d"],
                "empty_text": ["a", "", "c", "d"],
                "tuple_ids": [("a", 1), ("a", 2), ("b", 1), ("b", 2)],
                "bytes_ids": [b"a", b"b", b"c", b"d"],
                "uuid_ids": [uuid.UUID(int=n) for n in (4, 3, 2, 1)],
                "above_2**53": [2**53, 2**53 + 1, 2**53 + 2, 2**53 + 3],
                "above_int64": [2**64, 2**64 + 1, 2**64 + 2, 2**64 + 3],
                "negative": [-1, -2, 0, 1],
            },
            lambda values: ids(values, as_object),
        ),
        "pandas_typed": each(
            {
                "int64": [3, 1, 2, 10],
                "float64": [1.0, 2.0, 3.0, 4.0],
                "float64_with_nan": [1.0, math.nan, 3.0, 4.0],
                "above_2**53_int64": [2**53, 2**53 + 1, 2**53 + 2, 2**53 + 3],
                "above_2**53_float64": [float(2**53), float(2**53 + 2), 3.0, 4.0],
                "text": ["a", "b", "c", "d"],
                "text_with_none": ["a", None, "c", "d"],
            },
            lambda values: ids(values, as_pandas),
        ),
        "pandas_nullable_int": attempt(
            lambda: ids(
                [3, 1, 2, 10],
                lambda swapped: pd.DataFrame(swapped).astype({"unit_id": "Int64"}),
            )
        ),
        "pandas_nullable_int_with_null": attempt(
            lambda: ids(
                [3, None, 2, 10],
                lambda swapped: pd.DataFrame(swapped).astype({"unit_id": "Int64"}),
            )
        ),
        "pandas_categorical": attempt(
            lambda: ids(
                ["a", "b", "c", "d"],
                lambda swapped: pd.DataFrame(swapped).astype({"unit_id": "category"}),
            )
        ),
        "polars": each(
            {
                "text": ["a", "b", "c", "d"],
                "int64": [3, 1, 2, 10],
                "int64_with_null": [3, None, 2, 10],
                "text_with_null": ["a", None, "c", "d"],
                "float64": [1.0, 2.0, 3.0, 4.0],
                "float64_with_nan": [1.0, math.nan, 3.0, 4.0],
                "above_2**53": [2**53, 2**53 + 1, 2**53 + 2, 2**53 + 3],
                "boolean": [True, False, True, False],
            },
            lambda values: ids(values, as_polars),
        ),
        "polars_uint64": attempt(
            lambda: ids(
                [2**64 - 1, 2**64 - 2, 1, 0],
                lambda swapped: pl.DataFrame(swapped, schema_overrides={"unit_id": pl.UInt64}),
            )
        ),
        "records_integer_id": attempt(lambda: registered([one(unit_id=1)])),
    }


@call("refuse.columns.cells", "frame cells: candidate lists, nulls, NaN rewards, laws in a column")
def refuse_columns_cells() -> Any:
    records, laws = logged(4, 2, 59)
    rows = frame_rows(records, laws)

    def read(native: Any, *, law: bool = False) -> Any:
        source = (
            {"logging_distribution_column": "logging_distribution"}
            if law
            else {"registry": logger()}
        )
        trace = LoggedTrace.from_frame(native, context_columns=("x", "prior"), **source)
        return {
            "candidate_actions": trace.candidate_actions,
            "first": trace.records[0],
            "distribution": trace.logging_distributions[0],
        }

    def changed(position: int, **changes: Any) -> list[Record]:
        return [row | (changes if index == position else {}) for index, row in enumerate(rows)]

    def everywhere(**changes: Any) -> list[Record]:
        return [row | changes for row in rows]

    def obj(data: list[Record]) -> Any:
        return pd.DataFrame(data, dtype=object)

    return {
        "candidates_comma_text": attempt(lambda: read(obj(everywhere(candidate_actions="A,B")))),
        "candidates_spaced_text": attempt(
            lambda: read(obj(everywhere(candidate_actions=" A , B ")))
        ),
        "candidates_other_order_text": attempt(
            lambda: read(obj(everywhere(candidate_actions="B,A")))
        ),
        "candidates_trailing_comma": attempt(
            lambda: read(obj(everywhere(candidate_actions="A,B,")))
        ),
        "candidates_list": attempt(lambda: read(obj(everywhere(candidate_actions=["A", "B"])))),
        "candidates_numpy": attempt(
            lambda: read(obj(everywhere(candidate_actions=np.array(["A", "B"]))))
        ),
        "candidates_none": attempt(lambda: read(obj(changed(1, candidate_actions=None)))),
        "candidates_one_row_differs": attempt(
            lambda: read(obj(changed(3, candidate_actions=("B", "A"))))
        ),
        "candidates_polars_list": attempt(lambda: read(pl.DataFrame(rows))),
        "reward_none_object": attempt(lambda: read(obj(changed(1, reward=None)))),
        "reward_nan_object": attempt(lambda: read(obj(changed(1, reward=math.nan)))),
        "reward_none_float_column": attempt(
            lambda: read(pd.DataFrame(changed(1, reward=None)).astype({"prior": object}))
        ),
        "reward_null_polars": attempt(lambda: read(pl.DataFrame(changed(1, reward=None)))),
        "reward_nan_polars": attempt(lambda: read(pl.DataFrame(changed(1, reward=math.nan)))),
        "propensity_none_object": attempt(lambda: read(obj(changed(1, propensity=None)))),
        "propensity_nan_float_column": attempt(
            lambda: read(pd.DataFrame(changed(1, propensity=None)).astype({"prior": object}))
        ),
        "propensity_null_polars": attempt(lambda: read(pl.DataFrame(changed(1, propensity=None)))),
        "prior_as_float_column": attempt(lambda: read(pd.DataFrame(rows))),
        "prior_as_float_column_equal": attempt(
            lambda: (
                LoggedTrace.from_frame(
                    pd.DataFrame(rows), registry=logger(), context_columns=("x", "prior")
                )
                == registered(records)
            )
        ),
        "time_text": attempt(
            lambda: read(
                obj(
                    [
                        row
                        | {
                            "decision_time": row["decision_time"].isoformat(),
                            "reward_observation_boundary": row[
                                "reward_observation_boundary"
                            ].isoformat(),
                        }
                        for row in rows
                    ]
                )
            )
        ),
        "time_null": attempt(lambda: read(obj(changed(1, decision_time=None)))),
        "index_text": attempt(
            lambda: read(
                obj([row | {"decision_index": str(row["decision_index"])} for row in rows])
            )
        ),
        "index_float_column": attempt(
            lambda: read(pd.DataFrame(rows).astype({"decision_index": float, "prior": object}))
        ),
        "law_mapping": attempt(lambda: read(obj(rows), law=True)),
        "law_none": attempt(lambda: read(obj(changed(1, logging_distribution=None)), law=True)),
        "law_list": attempt(
            lambda: read(obj(changed(1, logging_distribution=[0.5, 0.5])), law=True)
        ),
        "law_text": attempt(
            lambda: read(obj(changed(1, logging_distribution='{"A": 0.5, "B": 0.5}')), law=True)
        ),
        "law_missing_action": attempt(
            lambda: read(obj(changed(1, logging_distribution={"A": 1.0})), law=True)
        ),
        "law_polars_struct": attempt(lambda: read(pl.DataFrame(rows), law=True)),
        "law_arrow_struct": attempt(lambda: read(pa.Table.from_pylist(rows), law=True)),
        "law_arrow_map": attempt(
            lambda: read(
                pa.Table.from_pylist(rows).set_column(
                    pa.Table.from_pylist(rows).schema.get_field_index("logging_distribution"),
                    "logging_distribution",
                    pa.array(
                        [list(law.items()) for law in laws],
                        type=pa.map_(pa.string(), pa.float64()),
                    ),
                ),
                law=True,
            )
        ),
    }


@call(
    "refuse.values.propensity",
    "trace propensities: stale, unregistered logger, law keys, alignment",
)
def refuse_values_propensity() -> Any:
    records = grid(3, 2, alternating)
    laws = halves(records)

    def changed(position: int, **changes: Any) -> list[Record]:
        return [item | (changes if index == position else {}) for index, item in enumerate(records)]

    def law_changed(position: int, law: Any) -> list[Any]:
        return [law if index == position else item for index, item in enumerate(laws)]

    return {
        "stale_registry": attempt(lambda: registered(changed(3, propensity=0.4))),
        "stale_recorded": attempt(lambda: recorded(changed(3, propensity=0.4), laws)),
        "first_stale_reported": attempt(
            lambda: registered(changed(5, propensity=0.4)[:5] + [records[5] | {"propensity": 0.3}])
        ),
        "unregistered_policy": attempt(lambda: registered(changed(2, logging_policy_id="other"))),
        "unregistered_version": attempt(
            lambda: registered(changed(2, logging_policy_version="v2"))
        ),
        "empty_registry": attempt(
            lambda: LoggedTrace.from_records(records, registry=PolicyRegistry([]))
        ),
        "registry_context_unsupported": attempt(
            lambda: registered(changed(2, pre_decision_context={"x": 9}))
        ),
        "registry_context_key_absent": attempt(
            lambda: registered(changed(2, pre_decision_context={}))
        ),
        "registry_not_over_candidates": attempt(
            lambda: LoggedTrace.from_records(
                records, registry=PolicyRegistry([flat("logger", {"A": 0.5, "C": 0.5})])
            )
        ),
        "registry_returns_text": attempt(
            lambda: LoggedTrace.from_records(
                records, registry=PolicyRegistry([Rule("logger", "v1", lambda a, c: "0.5")])
            )
        ),
        "registry_returns_none": attempt(
            lambda: LoggedTrace.from_records(
                records, registry=PolicyRegistry([Rule("logger", "v1", lambda a, c: None)])
            )
        ),
        "registry_returns_decimal": attempt(
            lambda: LoggedTrace.from_records(
                records,
                registry=PolicyRegistry([Rule("logger", "v1", lambda a, c: Decimal("0.5"))]),
            )
        ),
        "registry_returns_huge_integer": attempt(
            lambda: LoggedTrace.from_records(
                records, registry=PolicyRegistry([Rule("logger", "v1", lambda a, c: 10**400)])
            )
        ),
        "registry_returns_nan": attempt(
            lambda: LoggedTrace.from_records(
                records, registry=PolicyRegistry([Rule("logger", "v1", lambda a, c: math.nan)])
            )
        ),
        "registry_raises": attempt(
            lambda: LoggedTrace.from_records(
                records, registry=PolicyRegistry([Rule("logger", "v1", lambda a, c: c["absent"])])
            )
        ),
        "law_extra_action": attempt(
            lambda: recorded(records, law_changed(2, {"A": 0.5, "B": 0.25, "C": 0.25}))
        ),
        "law_missing_action": attempt(lambda: recorded(records, law_changed(2, {"A": 1.0}))),
        "law_other_actions": attempt(
            lambda: recorded(records, law_changed(2, {"X": 0.5, "Y": 0.5}))
        ),
        "law_empty": attempt(lambda: recorded(records, law_changed(2, {}))),
        "law_not_mapping": attempt(lambda: recorded(records, law_changed(2, [0.5, 0.5]))),
        "law_none": attempt(lambda: recorded(records, law_changed(2, None))),
        "law_text_values": attempt(
            lambda: recorded(records, law_changed(2, {"A": "0.5", "B": "0.5"}))
        ),
        "law_none_value": attempt(lambda: recorded(records, law_changed(2, {"A": None, "B": 1.0}))),
        "law_decimal_values": attempt(
            lambda: recorded(records, law_changed(2, {"A": Decimal("0.5"), "B": Decimal("0.5")}))
        ),
        "law_fraction_values": attempt(
            lambda: recorded(
                records, law_changed(2, {"A": Fraction(1, 2), "B": Fraction(1, 2)})
            ).logging_distributions[2]
        ),
        "law_numpy_values": attempt(
            lambda: recorded(
                records, law_changed(2, {"A": np.float32(0.5), "B": np.float64(0.5)})
            ).logging_distributions[2]
        ),
        "law_huge_integer": attempt(
            lambda: recorded(records, law_changed(2, {"A": 10**400, "B": 0}))
        ),
        "law_nan": attempt(lambda: recorded(records, law_changed(2, {"A": math.nan, "B": 0.5}))),
        "law_negative": attempt(lambda: recorded(records, law_changed(2, {"A": 1.5, "B": -0.5}))),
        "law_not_normalized": attempt(
            lambda: recorded(records, law_changed(2, {"A": 0.5, "B": 0.4}))
        ),
        "law_below_floor": attempt(
            lambda: recorded(records, law_changed(2, {"A": 0.97, "B": 0.03}))
        ),
        "fewer_laws": attempt(lambda: recorded(records, laws[:-1])),
        "more_laws": attempt(lambda: recorded(records, [*laws, dict(HALF)])),
        "no_laws": attempt(lambda: recorded(records, [])),
        "laws_as_one_mapping": attempt(lambda: recorded(records, dict(HALF))),
        "laws_generator": attempt(lambda: recorded(records, (dict(HALF) for _ in records)).horizon),
    }


@call("refuse.values.trace", "trace structure: order, gaps, duplicates, times, candidates, horizon")
def refuse_values_trace() -> Any:
    records = grid(3, 3, alternating)

    def changed(position: int, **changes: Any) -> list[Record]:
        return [item | (changes if index == position else {}) for index, item in enumerate(records)]

    def without(*positions: int) -> list[Record]:
        return [item for index, item in enumerate(records) if index not in positions]

    naive = [
        item
        | {
            "decision_time": item["decision_time"].replace(tzinfo=None),
            "reward_observation_boundary": item["reward_observation_boundary"].replace(tzinfo=None),
        }
        for item in records
    ]
    east = timezone(timedelta(hours=9))
    return {
        "valid": attempt(lambda: describe(registered(records), records=None)),
        "empty": attempt(lambda: registered([])),
        "empty_recorded": attempt(lambda: recorded([], [])),
        "gap_in_indices": attempt(lambda: registered(without(4))),
        "starts_at_two": attempt(lambda: registered(without(3))),
        "missing_last": attempt(lambda: registered(without(8))),
        "missing_last_of_first_unit": attempt(lambda: registered(without(2))),
        "duplicate_decision": attempt(lambda: registered([*records, records[4]])),
        "whole_unit_duplicated": attempt(lambda: registered([*records, *records[:3]])),
        "times_equal": attempt(
            lambda: registered(changed(4, decision_time=records[3]["decision_time"]))
        ),
        "times_decreasing": attempt(
            lambda: registered(
                changed(
                    4,
                    decision_time=records[3]["decision_time"] - PERIOD,
                    reward_observation_boundary=records[3]["decision_time"],
                )
            )
        ),
        "units_at_different_times": attempt(
            lambda: (
                registered(
                    [
                        item
                        | {
                            "decision_time": item["decision_time"]
                            + timedelta(minutes=7 * position),
                            "reward_observation_boundary": item["reward_observation_boundary"]
                            + timedelta(minutes=7 * position),
                        }
                        for position, item in enumerate(records)
                    ]
                ).horizon
            )
        ),
        "candidate_order_differs": attempt(
            lambda: registered(changed(4, candidate_actions=("B", "A")))
        ),
        "candidate_set_differs": attempt(
            lambda: recorded(
                changed(4, candidate_actions=("A", "B", "C")),
                [HALF] * 4 + [{"A": 0.5, "B": 0.5, "C": 0.0}] + [HALF] * 4,
            )
        ),
        "first_record_sets_candidates": attempt(
            lambda: registered(changed(0, candidate_actions=("B", "A")))
        ),
        "naive_times": attempt(lambda: registered(naive).horizon),
        "one_naive_record": attempt(lambda: registered([*records[:4], naive[4], *records[5:]])),
        "first_naive_rest_aware": attempt(lambda: registered([naive[0], *records[1:]])),
        "mixed_zones": attempt(
            lambda: registered(
                changed(
                    4,
                    decision_time=records[4]["decision_time"].astimezone(east),
                    reward_observation_boundary=records[4][
                        "reward_observation_boundary"
                    ].astimezone(east),
                )
            ).records[4]
        ),
        "horizon_longer": attempt(lambda: registered(records, horizon=4)),
        "horizon_shorter": attempt(lambda: registered(records, horizon=2)),
        "one_unit_shorter_derived": attempt(lambda: registered(without(7, 8))),
        "one_unit_shorter_given": attempt(lambda: registered(without(7, 8), horizon=1)),
        "unit_order_is_text_order": attempt(
            lambda: (
                registered(
                    [
                        item
                        | {"unit_id": {"u001": "u10", "u002": "u2", "u003": "U3"}[item["unit_id"]]}
                        for item in records
                    ]
                ).unit_ids
            )
        ),
        "mixed_models_and_mappings": attempt(
            lambda: registered([DecisionRecord(**records[0]), *records[1:]]) == registered(records)
        ),
        "record_not_a_mapping": attempt(lambda: registered([*records[:8], ("u003", 3)])),
        "record_missing_field": attempt(
            lambda: registered(
                [*records[:8], {k: v for k, v in records[8].items() if k != "reward"}]
            )
        ),
        "record_invalid_field": attempt(lambda: registered(changed(4, decision_index=0))),
        "record_sub_floor": attempt(lambda: registered(changed(4, propensity=0.01))),
    }


@call("refuse.unsupported.adaptive_logging", "more than one logging policy version in a trace")
def refuse_unsupported_adaptive_logging() -> Any:
    records, _ = logged(60, 3, 61)

    def relabel(rule: Callable[[Record], Mapping[str, Any]]) -> list[Record]:
        return [item | rule(item) for item in records]

    def version_by_index(item: Record) -> dict[str, Any]:
        return {
            "logging_policy_version": f"v{item['decision_index']}",
            "update_batch": f"b{item['decision_index']:03d}",
        }

    def version_by_unit(item: Record) -> dict[str, Any]:
        return {"logging_policy_version": "v2" if item["unit_id"] > "u00030" else "v1"}

    def policy_by_unit(item: Record) -> dict[str, Any]:
        return {"logging_policy_id": "other" if item["unit_id"] > "u00030" else "logger"}

    def batch_only(item: Record) -> dict[str, Any]:
        return {"update_batch": f"b{item['decision_index']:03d}"}

    versions = PolicyRegistry(
        [
            tabular("logger", UNIFORM),
            tabular("logger", UNIFORM, version="v2"),
            tabular("logger", UNIFORM, version="v3"),
            tabular("other", UNIFORM),
        ]
    )

    def read(rule: Callable[[Record], Mapping[str, Any]]) -> Any:
        relabelled = relabel(rule)
        trace = LoggedTrace.from_records(relabelled, registry=versions)
        by_law = recorded(relabelled, halves(relabelled))
        return {
            "versions": trace.logging_policy_versions,
            "batches": trace.update_batches,
            "registry": contrast(trace),
            "recorded": contrast(by_law),
        }

    return {
        "version_by_decision": attempt(lambda: read(version_by_index)),
        "version_by_unit": attempt(lambda: read(version_by_unit)),
        "policy_id_by_unit": attempt(lambda: read(policy_by_unit)),
        "batches_change_version_fixed": attempt(lambda: read(batch_only)),
        "one_record_differs": attempt(
            lambda: read(
                lambda item: (
                    {"logging_policy_version": "v2"}
                    if (item["unit_id"], item["decision_index"]) == ("u00060", 3)
                    else {}
                )
            )
        ),
    }


@call("refuse.unsupported.gate_order", "which refusal comes first when several apply")
def refuse_unsupported_gate_order() -> Any:
    few = grid(5, 2, alternating)
    two_versions = [item | {"logging_policy_version": f"v{item['decision_index']}"} for item in few]
    versions = PolicyRegistry(
        [tabular("logger", UNIFORM), tabular("logger", UNIFORM, version="v2")]
    )
    adaptive = LoggedTrace.from_records(two_versions, registry=versions)
    small = registered(few)
    unnormalized = Rule("bad", "v1", lambda action, context: 0.7)
    wants_c = flat("wants-c", {"A": 0.4, "B": 0.4, "C": 0.2})
    three = LoggedTrace.from_records(
        [item | {"candidate_actions": ("A", "B", "C")} for item in few],
        logging_distributions=[{"A": 0.5, "B": 0.5, "C": 0.0}] * len(few),
    )
    sharp = flat("sharp", {"A": 0.05, "B": 0.95})
    return {
        "alpha_before_adaptive": contrast(adaptive, alpha=2.0),
        "alpha_before_trace_type": attempt(
            lambda: estimate_policy_contrast(None, target(), reference(), alpha=2.0)
        ),
        "adaptive_before_support": contrast(adaptive, unnormalized, reference()),
        "adaptive_before_unit_floor": contrast(adaptive),
        "support_before_unit_floor": contrast(small, unnormalized, reference()),
        "unsupported_action_before_unit_floor": contrast(three, wants_c, reference()),
        "target_support_before_reference": contrast(small, unnormalized, wants_c),
        "target_unsupported_action_before_reference": contrast(three, wants_c, unnormalized),
        "normalization_before_unsupported_action": contrast(
            three, Rule("bad-c", "v1", lambda action, context: 0.4), reference()
        ),
        "unit_floor_before_ess": contrast(small, sharp, reference()),
        "ess_before_critical_value": contrast(
            registered(grid(30, 3, alternating)), sharp, reference(), alpha=5e-324
        ),
        "critical_value_before_unrepresentable": contrast(
            by_action(64, {"A": 1.7e308, "B": -1.7e308}),
            flat("always-a", {"A": 1.0, "B": 0.0}),
            flat("always-b", {"A": 0.0, "B": 1.0}),
            alpha=5e-324,
        ),
    }


@call(
    "refuse.unsupported.evaluated_policy",
    "evaluated policies that are not distributions or lack support",
)
def refuse_unsupported_evaluated_policy() -> Any:
    records, _ = logged(200, 2, 67)
    trace = registered(records)
    rules = {
        "sums_above": lambda action, context: 0.7,
        "sums_below": lambda action, context: 0.3,
        "negative": lambda action, context: 1.5 if action == "A" else -0.5,
        "nan": lambda action, context: math.nan,
        "inf": lambda action, context: math.inf,
        "both_infinities": lambda action, context: math.inf if action == "A" else -math.inf,
        "text": lambda action, context: "0.5",
        "none": lambda action, context: None,
        "decimal": lambda action, context: Decimal("0.5"),
        "complex": lambda action, context: 0.5 + 0j,
        "huge_integer": lambda action, context: 10**400 if action == "A" else 0,
        "true_false": lambda action, context: action == "A",
        "numpy_bool": lambda action, context: np.bool_(action == "A"),
        "raises_key_error": lambda action, context: context["absent"],
        "raises_zero_division": lambda action, context: 1 / 0,
        "bad_only_at_x1": lambda action, context: 0.5 if context["x"] == 0 else 0.6,
        "object": lambda action, context: object(),
    }

    class Bare:
        def probability(self, action: str, context: Mapping[str, Any]) -> float:
            return 0.5

    class BareBad(Bare):
        def probability(self, action: str, context: Mapping[str, Any]) -> float:
            return 0.7

    return {
        "target": each(rules, lambda rule: contrast(trace, Rule("r", "v1", rule), reference())),
        "reference": each(
            {name: rules[name] for name in ("sums_above", "none", "raises_key_error")},
            lambda rule: contrast(trace, reference(), Rule("r", "v1", rule)),
        ),
        "no_id_valid_probabilities": contrast(trace, Bare(), reference()),
        "no_id_bad_probabilities": contrast(trace, BareBad(), reference()),
        "numeric_ids": contrast(trace, Rule(7, 1.5, lambda action, context: 0.5), reference()),
        "none_ids": contrast(trace, Rule(None, None, lambda action, context: 0.5), reference()),
        "tabular_context_unsupported": contrast(trace, tabular("partial", {0: HALF}), reference()),
    }


@call("refuse.unsupported.construction", "a trace or result built outside the audited constructors")
def refuse_unsupported_construction() -> Any:
    records = grid(2, 2, alternating)
    trace = registered(records)
    fields = {
        "records": trace.records,
        "horizon": trace.horizon,
        "logging_distributions": trace.logging_distributions,
    }
    return {
        "direct": attempt(lambda: LoggedTrace(**fields)),
        "model_validate": attempt(lambda: LoggedTrace.model_validate(fields)),
        "model_validate_dump": attempt(
            lambda: LoggedTrace.model_validate(trace.model_dump(mode="python"))
        ),
        "model_validate_json": attempt(
            lambda: LoggedTrace.model_validate_json(trace.model_dump_json())
        ),
        "misaligned_before_audit": attempt(
            lambda: LoggedTrace(**(fields | {"logging_distributions": ()}))
        ),
        "no_records": attempt(lambda: LoggedTrace(**(fields | {"records": ()}))),
        "horizon_zero": attempt(lambda: LoggedTrace(**(fields | {"horizon": 0}))),
        "unknown_field": attempt(lambda: LoggedTrace(**fields, registry="logger")),
        "no_arguments": attempt(lambda: LoggedTrace()),
        "assign_horizon": attempt(lambda: setattr(trace, "horizon", 1)),
        "result_direct": attempt(lambda: PolicyValueContrast(estimate=0.0)),
        "result_unknown_field": attempt(
            lambda: PolicyValueContrast.model_validate(
                estimate_policy_contrast(standard(30, 1, 3), target(), reference()).model_dump()
                | {"lift": 0.1}
            )
        ),
    }


@call("refuse.types", "wrong argument types to the three public calls")
def refuse_types() -> Any:
    records = grid(24, 2, alternating)
    trace = registered(records)
    frame = pd.DataFrame(frame_rows(records), dtype=object)
    return {
        "contrast": {
            "trace_none": attempt(lambda: estimate_policy_contrast(None, target(), reference())),
            "trace_is_records": attempt(
                lambda: estimate_policy_contrast(records, target(), reference())
            ),
            "trace_is_frame": attempt(
                lambda: estimate_policy_contrast(frame, target(), reference())
            ),
            "target_none": attempt(lambda: estimate_policy_contrast(trace, None, reference())),
            "target_mapping": attempt(
                lambda: estimate_policy_contrast(trace, {"A": 0.5, "B": 0.5}, reference())
            ),
            "target_class_not_instance": attempt(
                lambda: estimate_policy_contrast(trace, TabularPolicy, reference())
            ),
            "reference_none": attempt(lambda: estimate_policy_contrast(trace, target(), None)),
            "reference_omitted": attempt(lambda: estimate_policy_contrast(trace, target())),
            "alpha_positional": attempt(
                lambda: estimate_policy_contrast(trace, target(), reference(), 0.05)
            ),
            "unknown_option": attempt(
                lambda: estimate_policy_contrast(trace, target(), reference(), horizon=2)
            ),
            "by_keyword": attempt(
                lambda: (
                    estimate_policy_contrast(
                        trace=trace, target=flat("u", HALF), reference=reference(), alpha=0.1
                    ).estimate
                )
            ),
        },
        "from_records": {
            "none": attempt(lambda: LoggedTrace.from_records(None, registry=logger())),
            "one_mapping": attempt(lambda: LoggedTrace.from_records(records[0], registry=logger())),
            "frame": attempt(lambda: LoggedTrace.from_records(frame, registry=logger())),
            "numbers": attempt(lambda: LoggedTrace.from_records([1, 2], registry=logger())),
            "registry_list": attempt(
                lambda: LoggedTrace.from_records(records, registry=[tabular("logger", UNIFORM)])
            ),
            "registry_policy": attempt(
                lambda: LoggedTrace.from_records(records, registry=tabular("logger", UNIFORM))
            ),
            "registry_positional": attempt(lambda: LoggedTrace.from_records(records, logger())),
            "laws_number": attempt(
                lambda: LoggedTrace.from_records(records, logging_distributions=0.5)
            ),
            "horizon_none_text": attempt(
                lambda: LoggedTrace.from_records(records, registry=logger(), horizon="two")
            ),
            "unknown_option": attempt(
                lambda: LoggedTrace.from_records(records, registry=logger(), context_columns=("x",))
            ),
        },
        "from_frame": {
            "mapping_of_columns": attempt(
                lambda: LoggedTrace.from_frame(frame.to_dict("list"), registry=logger())
            ),
            "records": attempt(lambda: LoggedTrace.from_frame(records, registry=logger())),
            "none": attempt(lambda: LoggedTrace.from_frame(None, registry=logger())),
            "lazy_polars": attempt(
                lambda: LoggedTrace.from_frame(
                    pl.DataFrame(frame_rows(records)).lazy(), registry=logger()
                )
            ),
            "series": attempt(lambda: LoggedTrace.from_frame(frame["unit_id"], registry=logger())),
            "numpy": attempt(lambda: LoggedTrace.from_frame(frame.to_numpy(), registry=logger())),
            "law_column_not_text": attempt(
                lambda: LoggedTrace.from_frame(frame, logging_distribution_column=3)
            ),
            "context_columns_none": attempt(
                lambda: LoggedTrace.from_frame(frame, registry=logger(), context_columns=None)
            ),
            "context_columns_number": attempt(
                lambda: LoggedTrace.from_frame(frame, registry=logger(), context_columns=3)
            ),
            "registry_positional": attempt(lambda: LoggedTrace.from_frame(frame, logger())),
        },
    }


# --------------------------------------------------------------------------------------
# frame: each dataframe library, the same records through every route
# --------------------------------------------------------------------------------------


def typed_frames(rows: list[Record]) -> dict[str, Callable[[], Any]]:
    """The same rows as each accepted library builds them."""

    def nullable() -> Any:
        return pd.DataFrame(rows).convert_dtypes()

    def arrow_backed() -> Any:
        return pa.Table.from_pylist(rows).to_pandas(types_mapper=pd.ArrowDtype)

    return {
        "pandas_object": lambda: pd.DataFrame(rows, dtype=object),
        "pandas_inferred": lambda: pd.DataFrame(rows),
        "pandas_nullable": nullable,
        "pandas_arrow_backed": arrow_backed,
        "polars": lambda: pl.DataFrame(rows),
        "pyarrow": lambda: pa.Table.from_pylist(rows),
    }


@call("frame.libraries", "pandas, polars and pyarrow frames against the records constructor")
def frame_libraries() -> Any:
    records, laws = logged(60, 3, 71)
    rows = frame_rows(records, laws)
    by_records = registered(records)
    out: dict[str, Any] = {
        "records": {"trace": describe(by_records), "contrast": contrast(by_records)}
    }
    for name, build in typed_frames(rows).items():

        def read(route: Mapping[str, Any], build: Callable[[], Any] = build) -> Any:
            trace = LoggedTrace.from_frame(build(), context_columns=("x", "prior"), **route)
            return {
                "same_records": trace.records == by_records.records,
                "same_trace": trace == by_records,
                "trace": describe(trace),
                "contrast": contrast(trace),
            }

        out[name] = {
            "registry": attempt(lambda read=read: read({"registry": logger()})),
            "recorded": attempt(
                lambda read=read: read({"logging_distribution_column": "logging_distribution"})
            ),
        }
    return out


@call(
    "frame.context_only_x", "frames with the default context column: no null-bearing column in play"
)
def frame_context_only_x() -> Any:
    records, laws = logged(40, 2, 73)
    plain = [
        item | {"pre_decision_context": {"x": item["pre_decision_context"]["x"]}}
        for item in records
    ]
    rows = frame_rows(plain, laws)
    by_records = registered(plain)
    out: dict[str, Any] = {"records": contrast(by_records)}
    for name, build in typed_frames(rows).items():
        out[name] = attempt(
            lambda build=build: {
                "same_trace": LoggedTrace.from_frame(build(), registry=logger()) == by_records,
                "contrast": contrast(LoggedTrace.from_frame(build(), registry=logger())),
                "context": LoggedTrace.from_frame(build(), registry=logger())
                .records[0]
                .pre_decision_context,
            }
        )
    return out


@call("frame.integer_unit_ids", "integer unit ids in each library: canonical text and its ordering")
def frame_integer_unit_ids() -> Any:
    records, laws = logged(80, 2, 79)
    numbered = [item | {"unit_id": int(item["unit_id"][1:]) * 5} for item in records]
    plain = [
        item | {"pre_decision_context": {"x": item["pre_decision_context"]["x"]}}
        for item in numbered
    ]
    rows = frame_rows(plain, laws)
    as_text = registered([item | {"unit_id": str(item["unit_id"])} for item in plain])
    out: dict[str, Any] = {
        "records_text_ids": {"unit_ids": as_text.unit_ids, "contrast": contrast(as_text)}
    }
    for name, build in typed_frames(rows).items():
        out[name] = attempt(
            lambda build=build: {
                "unit_ids": LoggedTrace.from_frame(build(), registry=logger()).unit_ids[:6],
                "same_trace": LoggedTrace.from_frame(build(), registry=logger()) == as_text,
                "contrast": contrast(LoggedTrace.from_frame(build(), registry=logger())),
            }
        )
    return out


@call("frame.row_order", "rows shuffled, laws shuffled with them: the same trace and contrast")
def frame_row_order() -> Any:
    records, laws = logged(50, 3, 83)
    order = np.random.default_rng(5).permutation(len(records)).tolist()
    shuffled = [records[position] for position in order]
    shuffled_laws = [laws[position] for position in order]
    rows = frame_rows(shuffled, shuffled_laws)
    base = registered(records)
    return {
        "records_registry": registered(shuffled) == base,
        "records_recorded": recorded(shuffled, shuffled_laws) == base,
        "reversed": registered(records[::-1]) == base,
        "polars": LoggedTrace.from_frame(
            pl.DataFrame(rows), registry=logger(), context_columns=("x", "prior")
        )
        == base,
        "pandas_recorded": LoggedTrace.from_frame(
            pd.DataFrame(rows, dtype=object),
            logging_distribution_column="logging_distribution",
            context_columns=("x", "prior"),
        )
        == base,
        "laws_not_shuffled_with_records": attempt(
            lambda: recorded(
                [
                    item | {"propensity": 0.7 if item["chosen_action"] == "A" else 0.3}
                    for item in shuffled
                ],
                [
                    {"A": 0.7, "B": 0.3}
                    if records[position]["chosen_action"] == "A"
                    else {"A": 0.3, "B": 0.7}
                    for position in range(len(records))
                ],
            )
        ),
        "contrast": contrast(registered(shuffled)),
        "contrast_base": contrast(base),
    }


# --------------------------------------------------------------------------------------
# estimate: the calculation over designs that change it
# --------------------------------------------------------------------------------------


@call("estimate.horizons", "horizon 1, 2, 3, 5 and 8 under one seed, contexts that follow actions")
def estimate_horizons() -> Any:
    mild = tabular("mild", {0: {"A": 0.4, "B": 0.6}, 1: {"A": 0.6, "B": 0.4}})
    return each(
        {"1": 1, "2": 2, "3": 3, "5": 5, "8": 8},
        lambda horizon: contrast(standard(300, horizon, 89, dependence=0.6), mild, reference()),
    )


@call("estimate.logging_laws", "uniform, skewed and three-action loggers; registry and recorded")
def estimate_logging_laws() -> Any:
    out = {}
    for name, law in {"uniform": UNIFORM, "skewed": SKEWED}.items():
        records, laws = logged(250, 3, 97, law=law, dependence=0.4)
        out[name] = {
            "registry": contrast(registered(records, law)),
            "recorded": contrast(recorded(records, laws)),
            "swapped": contrast(registered(records, law), reference(), target()),
        }
    records, laws = logged(400, 2, 101, law=THREE, effect=0.08)
    three_target = tabular(
        "three-target",
        {0: {"A": 0.1, "B": 0.3, "C": 0.6}, 1: {"A": 0.6, "B": 0.3, "C": 0.1}},
    )
    three_reference = flat("three-uniform", {"A": 1 / 3, "B": 1 / 3, "C": 1 / 3})
    out["three_actions"] = {
        "registry": contrast(registered(records, THREE), three_target, three_reference),
        "recorded": contrast(recorded(records, laws), three_target, three_reference),
        "two_action_policies": contrast(registered(records, THREE)),
        "trace": describe(registered(records, THREE)),
    }
    return out


@call(
    "estimate.policy_pairs",
    "target and reference swapped, equal, deterministic and history-reading",
)
def estimate_policy_pairs() -> Any:
    trace = standard(300, 3, 103, dependence=0.5)
    always_a = flat("always-a", {"A": 1.0, "B": 0.0})
    always_b = flat("always-b", {"A": 0.0, "B": 1.0})
    stay = Rule(
        "win-stay",
        "v1",
        lambda action, context: (
            0.5
            if context["prior"] is None
            else (0.8 if (action == "B") == (context["prior"] > 0) else 0.2)
        ),
    )
    return {
        "guide_pair": contrast(trace),
        "swapped": contrast(trace, reference(), target()),
        "builtin_pair": contrast(trace, TARGET_POLICY_V1, REFERENCE_POLICY_V1),
        "deterministic_target": contrast(standard(600, 2, 103), always_a, reference()),
        "deterministic_both": contrast(standard(600, 2, 103), always_a, always_b),
        "history_reading": contrast(trace, stay, reference()),
        "same_ids_different_tables": contrast(
            trace, target(), tabular("context-aware", {0: HALF, 1: HALF})
        ),
        "same_table_other_version": contrast(
            trace,
            target(),
            tabular(
                "context-aware", {0: {"A": 0.2, "B": 0.8}, 1: {"A": 0.8, "B": 0.2}}, version="v2"
            ),
        ),
    }


@call(
    "estimate.unit_counts", "20, 21, 50, 1,000 units; the degrees of freedom follow the unit count"
)
def estimate_unit_counts() -> Any:
    mild = tabular("mild", {0: {"A": 0.45, "B": 0.55}, 1: {"A": 0.55, "B": 0.45}})
    return each(
        {"20": 20, "21": 21, "50": 50, "1000": 1000},
        lambda n_units: contrast(standard(n_units, 2, 107), mild, reference()),
    )


@call(
    "estimate.two_units_hand_checkable",
    "a tiny literal trace: refused by the unit floor, with diagnostics",
)
def estimate_two_units_hand_checkable() -> Any:
    records = [
        decision("a", 1, "A", 1.0, pre_decision_context={"x": 0}),
        decision("a", 2, "B", 3.0, pre_decision_context={"x": 1}),
        decision("b", 1, "B", 2.0, pre_decision_context={"x": 0}),
        decision("b", 2, "B", 5.0, pre_decision_context={"x": 0}),
    ]

    def copies(count: int) -> list[Record]:
        return [
            item | {"unit_id": f"{item['unit_id']}{copy_index:02d}"}
            for copy_index in range(count)
            for item in records
        ]

    return {
        "two_units": contrast(registered(records)),
        "ten_copies": contrast(registered(copies(10))),
        "twenty_copies": contrast(registered(copies(20))),
        "twenty_copies_trace": describe(registered(copies(20)), records=4),
    }


# --------------------------------------------------------------------------------------
# edge: numeric edges
# --------------------------------------------------------------------------------------


def shifted(records: Sequence[Record], change: Callable[[float], Any]) -> list[Record]:
    return [item | {"reward": change(item["reward"])} for item in records]


@call("edge.reward_offsets", "the same rewards on large offsets and scales")
def edge_reward_offsets() -> Any:
    records, _ = logged(120, 3, 109, dependence=0.3)
    changes: dict[str, Callable[[float], Any]] = {
        "as_drawn": lambda reward: reward,
        "plus_1e9": lambda reward: reward + 1e9,
        "plus_1e15": lambda reward: reward + 1e15,
        "plus_2**53": lambda reward: reward * 2 + 2.0**53,
        "plus_1e300": lambda reward: reward + 1e300,
        "minus_1e15": lambda reward: reward - 1e15,
        "times_1e150": lambda reward: reward * 1e150,
        "times_1e300": lambda reward: reward * 1e300,
        "times_1e-300": lambda reward: reward * 1e-300,
        "times_5e-324": lambda reward: reward * 5e-324,
        "negated": lambda reward: -reward,
        "largest_floats": lambda reward: sys.float_info.max if reward else -sys.float_info.max,
        "upper_half": lambda reward: sys.float_info.max if reward else sys.float_info.max / 2,
    }
    return each(changes, lambda change: contrast(registered(shifted(records, change))))


@call("edge.integers_above_2**53", "integer rewards next to each other above 2**53")
def edge_integers_above_2_53() -> Any:
    records, _ = logged(80, 2, 113)
    return {
        "neighbours": contrast(registered(shifted(records, lambda r: 2**53 + int(r)))),
        "two_apart": contrast(registered(shifted(records, lambda r: 2**53 + 2 * int(r)))),
        "integers": contrast(registered(shifted(records, lambda r: 3 + 4 * int(r)))),
        "stored": attempt(
            lambda: [
                item.reward
                for item in registered(shifted(records, lambda r: 2**53 + int(r))).records[:4]
            ]
        ),
        "above_2**63": contrast(registered(shifted(records, lambda r: 2**64 + 4096 * int(r)))),
    }


@call(
    "edge.decimals_and_fractions",
    "decimal, fraction, text and boolean values where floats are read",
)
def edge_decimals_and_fractions() -> Any:
    records, laws = logged(60, 2, 127)
    base = contrast(registered(records))
    kinds: dict[str, Callable[[float], Any]] = {
        "decimal": lambda value: Decimal(repr(value)),
        "fraction": lambda value: Fraction(value),
        "text": repr,
        "numpy_float32": np.float32,
        "numpy_float64": np.float64,
        "integer": int,
        "boolean": lambda value: bool(value),
    }
    return {
        "floats": base,
        "rewards": each(kinds, lambda kind: contrast(registered(shifted(records, kind))) == base),
        "propensities": each(
            {
                name: kinds[name]
                for name in ("decimal", "fraction", "text", "numpy_float32", "numpy_float64")
            },
            lambda kind: (
                contrast(
                    registered(
                        [item | {"propensity": kind(item["propensity"])} for item in records]
                    )
                )
                == base
            ),
        ),
        "recorded_laws": each(
            {
                name: kinds[name]
                for name in ("decimal", "fraction", "text", "numpy_float32", "numpy_float64")
            },
            lambda kind: (
                contrast(recorded(records, [{a: kind(p) for a, p in law.items()} for law in laws]))
                == base
            ),
        ),
        "policy_tables": each(
            {
                name: kinds[name]
                for name in ("decimal", "fraction", "text", "numpy_float32", "numpy_float64")
            },
            lambda kind: (
                contrast(
                    registered(records),
                    tabular(
                        "context-aware",
                        {0: {"A": kind(0.2), "B": kind(0.8)}, 1: {"A": kind(0.8), "B": kind(0.2)}},
                    ),
                    reference(),
                )
                == base
            ),
        ),
        "decimal_reward_precision": attempt(
            lambda: (
                DecisionRecord(**one(reward=Decimal("0.1000000000000000055511151231257827"))).reward
            )
        ),
        "polars_decimal_column": attempt(
            lambda: (
                contrast(
                    LoggedTrace.from_frame(
                        pl.DataFrame(frame_rows(records)).with_columns(
                            pl.col("reward").cast(pl.Decimal(10, 2))
                        ),
                        registry=logger(),
                        context_columns=("x", "prior"),
                    )
                )
                == base
            )
        ),
    }


@call("edge.thirds", "probabilities that are not exact in binary: thirds and tenths")
def edge_thirds() -> Any:
    third = 1 / 3
    law = {0: {"A": third, "B": third, "C": third}, 1: {"A": 0.1, "B": 0.2, "C": 0.7}}
    records, laws = logged(300, 2, 131, law=law)
    tenths = tabular(
        "tenths", {0: {"A": 0.1, "B": 0.2, "C": 0.7}, 1: {"A": 0.3, "B": 0.3, "C": 0.4}}
    )
    thirds = flat("thirds", {"A": third, "B": third, "C": third})
    return {
        "registry": contrast(registered(records, law), tenths, thirds),
        "recorded": contrast(recorded(records, laws), tenths, thirds),
        "sum_of_tenths": attempt(lambda: table(flat("t", dict.fromkeys("ABCDEFGHIJ", 0.1)))),
        "sum_of_sevenths": attempt(lambda: table(flat("t", dict.fromkeys("ABCDEFG", 1 / 7)))),
        "sum_of_49ths": attempt(
            lambda: table(flat("t", {str(n): 1 / 49 for n in range(49)}))["policy_id"]
        ),
    }


@call("edge.time_and_identity", "naive times, mixed zones, unit ids that sort as text, long ids")
def edge_time_and_identity() -> Any:
    records, _ = logged(40, 2, 137)
    base = contrast(registered(records))
    east = timezone(timedelta(hours=5, minutes=30))

    def retimed(change: Callable[[datetime], Any]) -> list[Record]:
        return [
            item
            | {
                "decision_time": change(item["decision_time"]),
                "reward_observation_boundary": change(item["reward_observation_boundary"]),
            }
            for item in records
        ]

    def renamed(change: Callable[[int], str]) -> list[Record]:
        return [item | {"unit_id": change(int(item["unit_id"][1:]))} for item in records]

    return {
        "base": base,
        "naive": contrast(registered(retimed(lambda when: when.replace(tzinfo=None)))) == base,
        "other_zone": contrast(registered(retimed(lambda when: when.astimezone(east)))) == base,
        "text_times": contrast(registered(retimed(lambda when: when.isoformat()))) == base,
        "pandas_timestamps": contrast(registered(retimed(pd.Timestamp))) == base,
        "microsecond_steps": contrast(
            registered(
                [
                    item
                    | {
                        "decision_time": START + timedelta(microseconds=item["decision_index"]),
                        "reward_observation_boundary": START
                        + timedelta(microseconds=item["decision_index"]),
                    }
                    for item in records
                ]
            )
        )
        == base,
        "unpadded_ids": contrast(registered(renamed(lambda n: f"u{n}"))),
        "unpadded_unit_order": registered(renamed(lambda n: f"u{n}")).unit_ids[:5],
        "numeric_text_ids": contrast(registered(renamed(str)))
        == contrast(registered(renamed(lambda n: f"u{n}"))),
        "unicode_ids": registered(renamed(lambda n: f"ünit-{n:02d}")).unit_ids[:2],
        "spaces_and_case": registered(renamed(lambda n: f" U {n:02d} ")).unit_ids[:2],
        "long_ids": contrast(registered(renamed(lambda n: "x" * 500 + f"{n:03d}"))) == base,
    }


# --------------------------------------------------------------------------------------
# state: what is carried between calls, saved and read back
# --------------------------------------------------------------------------------------


@call(
    "state.growing_trace", "a growing trace re-read at horizons 1 to 4: repeated fixed-horizon runs"
)
def state_growing_trace() -> Any:
    records, _ = logged(150, 4, 139, dependence=0.5)
    out: dict[str, Any] = {}
    for horizon in (1, 2, 3, 4):
        closed = [item for item in records if item["decision_index"] <= horizon]
        trace = registered(closed)
        out[f"horizon_{horizon}"] = {
            "n_records": len(trace.records),
            "contrast": contrast(trace),
        }
    still_open = [
        item
        | ({"reward": None} if item["decision_index"] == 4 and item["unit_id"] > "u00100" else {})
        for item in records
    ]
    out["fourth_partly_open"] = attempt(lambda: registered(still_open))
    out["fourth_partly_arrived"] = attempt(
        lambda: registered(
            [i for i in records if i["decision_index"] < 4 or i["unit_id"] <= "u00100"]
        )
    )
    out["only_complete_units_kept"] = contrast(
        registered([i for i in records if i["unit_id"] <= "u00100"])
    )
    out["past_the_end_same_data"] = contrast(registered(records)) == contrast(registered(records))
    return out


@call(
    "state.trace_saved_and_read_back",
    "a trace dumped and re-admitted; edited, reordered and stale dumps",
)
def state_trace_saved_and_read_back() -> Any:
    records, _ = logged(40, 2, 149)
    trace = registered(records)
    base = contrast(trace)
    dumped = [item.model_dump(mode="python") for item in trace.records]
    as_json = [item.model_dump(mode="json") for item in trace.records]
    laws = [
        dict(zip(trace.candidate_actions, law, strict=True)) for law in trace.logging_distributions
    ]

    def edited(position: int, **changes: Any) -> list[Record]:
        return [item | (changes if index == position else {}) for index, item in enumerate(dumped)]

    return {
        "json_record": as_json[1],
        "python_dump_registry": registered(dumped) == trace,
        "python_dump_recorded": recorded(dumped, laws) == trace,
        "json_dump_registry": attempt(lambda: registered(as_json) == trace),
        "json_dump_contrast": contrast(registered(as_json)) == base,
        "pickle": attempt(lambda: pickle.loads(pickle.dumps(trace)) == trace),
        "pickle_contrast": attempt(lambda: contrast(pickle.loads(pickle.dumps(trace))) == base),
        "deepcopy": attempt(lambda: copy.deepcopy(trace) == trace),
        "deepcopy_contrast": attempt(lambda: contrast(copy.deepcopy(trace)) == base),
        "model_copy_contrast": attempt(lambda: contrast(trace.model_copy()) == base),
        "validate_whole_dump": attempt(
            lambda: LoggedTrace.model_validate(trace.model_dump(mode="python"))
        ),
        "validate_whole_json": attempt(
            lambda: LoggedTrace.model_validate_json(trace.model_dump_json())
        ),
        "edited_propensity": attempt(lambda: registered(edited(5, propensity=0.45))),
        "edited_reward_accepted": attempt(
            lambda: contrast(registered(edited(5, reward=7.0)))["estimate"] == base["estimate"]
        ),
        "edited_action_same_propensity": attempt(
            lambda: (
                contrast(
                    registered(
                        edited(5, chosen_action="B" if dumped[5]["chosen_action"] == "A" else "A")
                    )
                )["estimate"]
                == base["estimate"]
            )
        ),
        "edited_context": attempt(
            lambda: registered(edited(5, pre_decision_context={"x": 5, "prior": None}))
        ),
        "edited_version": attempt(lambda: registered(edited(5, logging_policy_version="v9"))),
        "dropped_record": attempt(lambda: registered(dumped[:-1])),
        "duplicated_record": attempt(lambda: registered([*dumped, dumped[0]])),
        "reordered": registered(dumped[::-1]) == trace,
        "copy_with_shorter_horizon": attempt(
            lambda: contrast(trace.model_copy(update={"horizon": 1}))
        ),
        "copy_with_fewer_records": attempt(
            lambda: contrast(trace.model_copy(update={"records": trace.records[:40]}))
        ),
        "other_registry_same_law": attempt(
            lambda: (
                LoggedTrace.from_records(
                    dumped, registry=PolicyRegistry([Rule("logger", "v1", lambda a, c: 0.5)])
                )
                == trace
            )
        ),
        "other_registry_other_law": attempt(
            lambda: LoggedTrace.from_records(
                dumped, registry=PolicyRegistry([flat("logger", {"A": 0.6, "B": 0.4})])
            )
        ),
    }


@call(
    "state.record_round_trips", "DecisionRecord dump, JSON, pickle and deepcopy with rich contexts"
)
def state_record_round_trips() -> Any:
    rich = DecisionRecord(
        **one(
            pre_decision_context={
                "count": 3,
                "pair": (1, "a"),
                "tags": {3, 1, 2},
                "nested": {"k": [1.5, None]},
                "amount": Decimal("2.50"),
                "day": date(2026, 1, 3),
                "when": START,
                "raw": b"\x01",
            }
        )
    )
    plain = DecisionRecord(**one(pre_decision_context={"x": 1, "prior": None, "name": "a"}))
    out = {}
    for name, item in {"rich": rich, "plain": plain}.items():
        out[name] = {
            "python_dump": attempt(lambda item=item: item.model_dump(mode="python")),
            "json_dump": attempt(lambda item=item: item.model_dump(mode="json")),
            "json_text": attempt(lambda item=item: item.model_dump_json()),
            "validate_python": attempt(
                lambda item=item: (
                    DecisionRecord.model_validate(item.model_dump(mode="python")) == item
                )
            ),
            "validate_json": attempt(
                lambda item=item: DecisionRecord.model_validate_json(item.model_dump_json()) == item
            ),
            "json_context": attempt(
                lambda item=item: (
                    DecisionRecord.model_validate_json(item.model_dump_json()).pre_decision_context
                )
            ),
            "pickle": attempt(lambda item=item: pickle.loads(pickle.dumps(item)) == item),
            "deepcopy": attempt(lambda item=item: copy.deepcopy(item) == item),
            "deepcopy_is_new": attempt(lambda item=item: copy.deepcopy(item) is not item),
            "copy": attempt(lambda item=item: copy.copy(item) == item),
            "model_copy_deep": attempt(lambda item=item: item.model_copy(deep=True) == item),
            "model_copy_update": attempt(
                lambda item=item: item.model_copy(update={"propensity": 0.01}).propensity
            ),
            "hashable": attempt(lambda item=item: isinstance(hash(item), int)),
        }
    return out


@call(
    "state.result_round_trips",
    "PolicyValueContrast dump, JSON, pickle and deepcopy; an infinite field",
)
def state_result_round_trips() -> Any:
    finite = estimate_policy_contrast(standard(60, 2, 151), target(), reference())
    law = {"A": 0.05, "B": 0.95}
    long = LoggedTrace.from_records(
        grid(
            20,
            240,
            lambda unit, index: {"action": "A", "reward": float(unit % 2), "propensity": 0.05},
        ),
        registry=PolicyRegistry([flat("logger", law)]),
    )
    infinite = estimate_policy_contrast(long, flat("always-a", {"A": 1.0, "B": 0.0}), reference())
    out = {}
    for name, result in {"finite": finite, "infinite_weight": infinite}.items():
        out[name] = {
            "validate_python": attempt(
                lambda result=result: (
                    PolicyValueContrast.model_validate(result.model_dump()) == result
                )
            ),
            "validate_json": attempt(
                lambda result=result: (
                    PolicyValueContrast.model_validate_json(result.model_dump_json()) == result
                )
            ),
            "json_maximum_weight": attempt(
                lambda result=result: result.model_dump(mode="json")["max_weight_by_time"][-1]
            ),
            "pickle": attempt(lambda result=result: pickle.loads(pickle.dumps(result)) == result),
            "deepcopy": attempt(lambda result=result: copy.deepcopy(result) == result),
            "assign": attempt(lambda result=result: setattr(result, "estimate", 0.0)),
            "fields": sorted(type(result).model_fields),
        }
    out["finite"]["json_dump"] = attempt(lambda: finite.model_dump(mode="json"))
    return out


@call(
    "state.refusal_round_trips",
    "a refusal pickled and deep-copied keeps its class, code and context",
)
def state_refusal_round_trips() -> Any:
    def caught(thunk: Callable[[], Any]) -> Any:
        try:
            thunk()
        except Exception as error:
            return error
        return None

    errors = {
        "ess_floor": caught(
            lambda: estimate_policy_contrast(
                standard(40, 3, 157), flat("sharp", {"A": 0.05, "B": 0.95}), reference()
            )
        ),
        "unit_floor": caught(
            lambda: estimate_policy_contrast(standard(5, 2, 157), target(), reference())
        ),
        "below_floor": caught(lambda: DecisionRecord(**one(propensity=0.01))),
        "json_keys": caught(lambda: TARGET_POLICY_V1.model_dump_json()),
        "boundary": caught(
            lambda: DecisionRecord(**one(reward_observation_boundary=START - DELAY))
        ),
        "alpha": caught(
            lambda: estimate_policy_contrast(standard(5, 2, 157), target(), reference(), alpha=1)
        ),
    }

    def read(error: Any) -> Any:
        return {
            "original": raised(error),
            "pickle": raised(pickle.loads(pickle.dumps(error))),
            "deepcopy": raised(copy.deepcopy(error)),
            "pickle_same": raised(pickle.loads(pickle.dumps(error))) == raised(error),
            "deepcopy_same": raised(copy.deepcopy(error)) == raised(error),
            "has_text": bool(str(error)),
            "is_value_error": isinstance(error, ValueError),
            "bases": [base.__name__ for base in type(error).__mro__[:4]],
        }

    return each(errors, read)


@call(
    "state.inputs_not_aliased",
    "later changes to the inputs do not reach a policy, registry or trace",
)
def state_inputs_not_aliased() -> Any:
    law = {0: {"A": 0.2, "B": 0.8}, 1: {"A": 0.8, "B": 0.2}}
    policy = tabular("context-aware", law)
    law[0]["A"] = 0.9
    law[2] = dict(HALF)
    records, laws = logged(30, 2, 163)
    trace = recorded(records, laws)
    before = contrast(trace)
    for item in records:
        item["reward"] = 100.0
        item["pre_decision_context"]["x"] = 1
    for item in laws:
        item["A"] = 0.9
    return {
        "policy_table": table(policy),
        "trace_reward_kept": trace.records[0].reward,
        "trace_context_kept": trace.records[0].pre_decision_context,
        "trace_law_kept": trace.logging_distributions[0],
        "contrast_unchanged": contrast(trace) == before,
        "two_runs_equal": contrast(trace) == contrast(trace),
    }


# --------------------------------------------------------------------------------------
# combo: the guide's other unit, the simulators that make its data
# --------------------------------------------------------------------------------------


@call(
    "combo.simulate.fixed_logger",
    "simulate: fixed_random runs, the trace-only call, the true values",
)
def combo_simulate_fixed_logger() -> Any:
    run = simulate_logged_run(
        "fixed_random", n_units=400, horizon=4, seed=11, context_dependence=0.6
    )
    trace = simulate_logged_trace(
        "fixed_random", n_units=400, horizon=4, seed=11, context_dependence=0.6
    )
    return {
        "trace_call_equal": trace == run.trace,
        "trace": describe(run.trace),
        "registry": run.registry.versions,
        "contrast": contrast(run.trace),
        "true_target": attempt(lambda: true_policy_value(target(), run.reward_model, horizon=4)),
        "true_reference": attempt(
            lambda: true_policy_value(reference(), run.reward_model, horizon=4)
        ),
        "builtin_pair": contrast(run.trace, TARGET_POLICY_V1, REFERENCE_POLICY_V1),
        "larger_effect": contrast(
            simulate_logged_trace(
                "fixed_random", n_units=400, horizon=2, seed=3, reward_effect=0.25
            )
        ),
        "never_updating_adaptive": contrast(
            simulate_logged_trace(
                "epsilon_greedy", n_units=100, horizon=2, seed=3, batch_size=10**6, epsilon=1.0
            )
        ),
    }


@call(
    "combo.simulate.adaptive_loggers", "simulate: updating bandits are refused, with their versions"
)
def combo_simulate_adaptive_loggers() -> Any:
    out = {}
    for name in ("epsilon_greedy", "thompson", "contextual_thompson"):
        out[name] = attempt(
            lambda name=name: {
                "versions": simulate_logged_run(
                    name, n_units=60, horizon=2, seed=3
                ).trace.logging_policy_versions,
                "batches": simulate_logged_run(
                    name, n_units=60, horizon=2, seed=3
                ).trace.update_batches,
                "contrast": contrast(
                    simulate_logged_run(name, n_units=60, horizon=2, seed=3).trace
                ),
            }
        )
    out["epsilon_greedy_one_batch"] = attempt(
        lambda: contrast(
            simulate_logged_trace("epsilon_greedy", n_units=150, horizon=2, seed=3, batch_size=300)
        )
    )
    out["contextual_thompson_below_floor"] = attempt(
        lambda: simulate_logged_run("contextual_thompson", n_units=60, horizon=2, seed=5)
    )
    out["thompson_below_floor"] = attempt(
        lambda: (
            simulate_logged_run(
                "thompson", n_units=400, horizon=3, seed=1, reward_effect=0.3
            ).trace.logging_policy_versions
        )
    )
    return out


@call("estimate.reward_kinds", "binary, count, continuous, negative and heavy-tailed rewards")
def estimate_reward_kinds() -> Any:
    records, _ = logged(200, 3, 167, dependence=0.4)
    noise = np.random.default_rng(9).standard_normal(len(records)).tolist()
    kinds: dict[str, Callable[[float, float], float]] = {
        "binary": lambda reward, z: reward,
        "continuous": lambda reward, z: 10.0 * reward + z,
        "negative": lambda reward, z: -3.0 - reward + 0.5 * z,
        "count": lambda reward, z: float(int(abs(4.0 * z)) + reward),
        "heavy_tailed": lambda reward, z: (1.0 + reward) * (1.0 + z * z) ** 4,
    }

    def read(kind: Callable[[float, float], float]) -> Any:
        changed = [
            item | {"reward": kind(item["reward"], z)}
            for item, z in zip(records, noise, strict=True)
        ]
        return contrast(registered(changed))

    return each(kinds, read)


# --------------------------------------------------------------------------------------
# directed: behaviour that one call saw, or that showed only as wording
# --------------------------------------------------------------------------------------


@call(
    "directed.versions_in_time_order",
    "logging versions and update batches are listed by decision time, ties by unit, not by unit order",
)
def directed_versions_in_time_order() -> Any:
    day = timedelta(days=1)

    def at(offset: timedelta) -> dict[str, Any]:
        return {
            "decision_time": START + offset,
            "reward_observation_boundary": START + offset + DELAY,
        }

    three = [
        decision("u1", 1, "A", 1.0, logging_policy_version="v2", update_batch="late", **at(day)),
        decision("u2", 1, "B", 0.0, logging_policy_version="v3", update_batch="tied"),
        decision("u3", 1, "B", 2.0, update_batch="early", **at(-day)),
        decision("u4", 1, "A", 2.0, logging_policy_version="v4", update_batch="tied"),
    ]
    versions = PolicyRegistry(
        [tabular("logger", UNIFORM, version=name) for name in ("v1", "v2", "v3", "v4")]
    )
    adaptive = LoggedTrace.from_records(three, registry=versions)
    # One version, two batches: the first twelve units by id decided a day after the rest.
    fixed = registered(
        grid(
            24,
            2,
            lambda unit, index: (
                alternating(unit, index)
                | {"update_batch": "late" if unit < 12 else "early"}
                | at((day if unit < 12 else timedelta(0)) + (index - 1) * PERIOD)
            ),
        )
    )
    same = (reference(), flat("uniform-too", HALF))
    return {
        "unit_ids": adaptive.unit_ids,
        "versions": adaptive.logging_policy_versions,
        "batches": adaptive.update_batches,
        "refusal": contrast(adaptive),
        "one_version_batches": fixed.update_batches,
        "one_version_result": contrast(fixed, *same),
    }


class NoOffset(tzinfo):
    """A time zone object that declines to give an offset."""

    def utcoffset(self, when: datetime | None) -> None:
        return None

    def dst(self, when: datetime | None) -> None:
        return None

    def tzname(self, when: datetime | None) -> str:
        return "none"


@call("directed.tzinfo_without_offset", "a time zone object whose offset is None counts as naive")
def directed_tzinfo_without_offset() -> Any:
    odd = START.replace(tzinfo=NoOffset())
    naive = START.replace(tzinfo=None)

    def read(changes: Mapping[str, Any]) -> Any:
        item = DecisionRecord(**one(**changes))
        return [item.decision_time.isoformat(), item.reward_observation_boundary.isoformat()]

    return each(
        {
            "both_without_offset": {
                "decision_time": odd,
                "reward_observation_boundary": odd + DELAY,
            },
            "decision_without_offset_boundary_aware": {"decision_time": odd},
            "decision_without_offset_boundary_naive": {
                "decision_time": odd,
                "reward_observation_boundary": naive + DELAY,
            },
            "decision_aware_boundary_without_offset": {"reward_observation_boundary": odd + DELAY},
        },
        read,
    ) | {
        "trace_naive_and_without_offset": attempt(
            lambda: (
                registered(
                    [
                        one(decision_time=naive, reward_observation_boundary=naive + DELAY),
                        decision(
                            "u2",
                            1,
                            "B",
                            0.0,
                            decision_time=odd,
                            reward_observation_boundary=odd + DELAY,
                        ),
                    ]
                ).n_units
            )
        ),
        "trace_aware_and_without_offset": attempt(
            lambda: registered(
                [
                    one(),
                    decision(
                        "u2",
                        1,
                        "B",
                        0.0,
                        decision_time=odd,
                        reward_observation_boundary=odd + DELAY,
                    ),
                ]
            )
        ),
    }


@call(
    "directed.unit_ids_that_render_alike",
    "frame unit ids of different types with the same text: merged, kept apart or refused",
)
def directed_unit_ids_that_render_alike() -> Any:
    rows = frame_rows([decision("a", 1, "A", 1.0), decision("b", 1, "B", 0.0)])

    def read(ids: Sequence[Any]) -> Any:
        frame = pd.DataFrame(
            [row | {"unit_id": unit} for row, unit in zip(rows, ids, strict=True)], dtype=object
        )
        return LoggedTrace.from_frame(frame, registry=logger()).unit_ids

    return each(
        {
            "decimal_one_and_one": [Decimal("1"), 1],
            "float_one_and_one": [1.0, 1],
            "decimal_scales": [Decimal("1.0"), Decimal("1.00")],
            "trailing_space": ["a ", "a"],
            "datetime_and_its_text": [datetime(2026, 1, 1), "2026-01-01 00:00:00"],
            "numpy_and_python_int": [np.int64(7), 7],
            "numpy_text_and_text": [np.str_("c1"), "c2"],
            "true_and_text_true": [True, "True"],
            "none_text": ["None", "nan"],
            "decimal_nan": [Decimal("NaN"), "b"],
            "numpy_float32_nan": [np.float32("nan"), "b"],
            "pandas_nat": [pd.NaT, "b"],
        },
        read,
    )


@call(
    "directed.zero_se_nonzero_estimate",
    "se exactly zero with a nonzero estimate, at horizon 2 and with three actions: p-value 0",
)
def directed_zero_se_nonzero_estimate() -> Any:
    always_a = flat("always-a", {"A": 1.0, "B": 0.0})
    always_b = flat("always-b", {"A": 0.0, "B": 1.0})
    two = by_action(64, {"A": 2.5, "B": -1.0}, horizon=2)
    actions = ("A", "B", "C")
    third = {"A": 0.25, "B": 0.25, "C": 0.5}
    records = grid(
        96,
        1,
        lambda unit, index: {
            "action": actions[unit % 3],
            "reward": (4.0, 1.0, -2.0)[unit % 3],
            "candidate_actions": actions,
            "propensity": third[actions[unit % 3]],
        },
    )
    three = LoggedTrace.from_records(records, registry=PolicyRegistry([flat("logger", third)]))
    only = {name: flat(f"only-{name}", {a: float(a == name) for a in actions}) for name in actions}
    return {
        "horizon_two": contrast(two, always_a, always_b),
        "horizon_two_alpha_0.5": contrast(two, always_a, always_b, alpha=0.5),
        "three_actions_a_c": contrast(three, only["A"], only["C"]),
        "three_actions_c_b": contrast(three, only["C"], only["B"]),
        "three_actions_same": contrast(
            three, only["B"], flat("only-b-too", {"A": 0.0, "B": 1.0, "C": 0.0})
        ),
    }


@call(
    "directed.estimate_at_the_float_range",
    "a mean over decisions whose partial sums pass the float range: exact, or refused when it does not fit",
)
def directed_estimate_at_the_float_range() -> Any:
    big = 1.7e308
    always_a = flat("always-a", {"A": 1.0, "B": 0.0})
    always_b = flat("always-b", {"A": 0.0, "B": 1.0})

    def split(by_index: Mapping[int, Mapping[str, float]]) -> Any:
        horizon = len(by_index)
        records = grid(
            64,
            horizon,
            lambda unit, index: {
                "action": "AB"[unit % 2],
                "reward": by_index[index]["AB"[unit % 2]],
            },
        )
        return registered(records)

    wide = {"A": big, "B": -big}
    unit = {"A": 1.0, "B": 0.0}
    return {
        "both_decisions_wide": contrast(split({1: wide, 2: wide}), always_a, always_b),
        "one_wide_one_unit": contrast(split({1: unit, 2: wide}), always_a, always_b),
        "wide_then_reversed": contrast(
            split({1: wide, 2: {"A": -big, "B": big}}), always_a, always_b
        ),
        "four_decisions_alternating": contrast(
            split({1: wide, 2: {"A": -big, "B": big}, 3: wide, 4: unit}), always_a, always_b
        ),
        "three_wide": contrast(split({1: wide, 2: wide, 3: unit}), always_a, always_b),
    }


@call(
    "directed.alpha_ends",
    "alpha exactly at 0 and 1 and one float inside each end, on a literal trace",
)
def directed_alpha_ends() -> Any:
    trace = registered(grid(24, 2, alternating))
    pair = (flat("leans-a", {"A": 0.6, "B": 0.4}), reference())
    levels = {
        "zero": 0.0,
        "above_zero": math.nextafter(0.0, 1.0),
        "one": 1.0,
        "below_one": math.nextafter(1.0, 0.0),
        "above_one": math.nextafter(1.0, 2.0),
        "half": 0.5,
    }
    return each(levels, lambda alpha: contrast(trace, *pair, alpha=alpha))


@call(
    "directed.action_never_chosen",
    "a supported action nobody chose: every weight zero, ESS 0.0 in the refusal",
)
def directed_action_never_chosen() -> Any:
    actions = ("A", "B", "C")
    law = {"A": 0.4, "B": 0.4, "C": 0.2}
    records = grid(
        30,
        2,
        lambda unit, index: {
            "action": "AB"[(unit + index) % 2],
            "reward": float(unit % 3),
            "candidate_actions": actions,
            "propensity": 0.4,
        },
    )
    trace = LoggedTrace.from_records(records, registry=PolicyRegistry([flat("logger", law)]))
    only_c = flat("only-c", {"A": 0.0, "B": 0.0, "C": 1.0})
    uniform = flat("uniform-3", {"A": 0.25, "B": 0.25, "C": 0.5})
    return {
        "target": contrast(trace, only_c, uniform),
        "reference": contrast(trace, uniform, only_c),
        "few_units": contrast(
            LoggedTrace.from_records(records[:20], registry=PolicyRegistry([flat("logger", law)])),
            only_c,
            uniform,
        ),
    }


@call(
    "directed.propensity_match_other_values",
    "the 1e-9 relative match at propensities 0.2 and 0.7, through a frame and a recorded law",
)
def directed_propensity_match_other_values() -> Any:
    law = {"A": 0.2, "B": 0.1, "C": 0.7}

    def read(chosen: str, factor: float) -> Any:
        item = decision(
            "u1", 1, chosen, 1.0, candidate_actions=tuple(law), propensity=law[chosen] * factor
        )
        frame = pl.DataFrame(frame_rows([item], [law]))
        return {
            "recorded": attempt(lambda: recorded([item], [law]).records[0].propensity),
            "registry": attempt(
                lambda: (
                    LoggedTrace.from_records([item], registry=PolicyRegistry([flat("logger", law)]))
                    .records[0]
                    .propensity
                )
            ),
            "frame": attempt(
                lambda: (
                    LoggedTrace.from_frame(
                        frame, logging_distribution_column="logging_distribution"
                    )
                    .records[0]
                    .propensity
                )
            ),
        }

    factors = {
        "exact": 1.0,
        "within_8e-10": 1.0 + 8e-10,
        "within_below": 1.0 - 8e-10,
        "outside_3e-9": 1.0 + 3e-9,
        "outside_below": 1.0 - 3e-9,
        "outside_5e-9": 1.0 + 5e-9,
    }
    return {
        chosen: each(factors, lambda factor, chosen=chosen: read(chosen, factor))
        for chosen in ("A", "C")
    }


@call(
    "directed.candidate_text_in_frames",
    "comma-separated candidate text with spaces, in a polars and a pyarrow text column",
)
def directed_candidate_text_in_frames() -> Any:
    records, _ = logged(6, 2, 173)
    rows = frame_rows(records)

    def read(text: str, build: Callable[[list[Record]], Any]) -> Any:
        trace = LoggedTrace.from_frame(
            build([row | {"candidate_actions": text} for row in rows]),
            registry=logger(),
            context_columns=("x", "prior"),
        )
        return {"candidates": trace.candidate_actions, "same": trace == registered(records)}

    texts = {
        "plain": "A,B",
        "spaces": "A , B",
        "leading_trailing": "  A,B  ",
        "tabs": "A,\tB",
        "inner_space": "A,B B",
        "semicolon": "A;B",
        "empty_part": "A,,B",
        "single": "A",
    }
    return {
        "polars": each(texts, lambda text: read(text, pl.DataFrame)),
        "pyarrow": each(texts, lambda text: read(text, pa.Table.from_pylist)),
    }


@call(
    "directed.equal_decision_times",
    "one unit's decisions at the same instant are refused; different units may share an instant",
)
def directed_equal_decision_times() -> Any:
    def at(*offsets: int) -> list[Record]:
        return [
            decision(
                "u1",
                index,
                "AB"[index % 2],
                float(index),
                decision_time=START + timedelta(microseconds=offset),
                reward_observation_boundary=START + timedelta(days=1),
            )
            for index, offset in enumerate(offsets, start=1)
        ]

    cases = {
        "increasing_by_a_microsecond": at(0, 1, 2),
        "first_two_equal": at(0, 0, 1),
        "last_two_equal": at(0, 1, 1),
        "all_equal": at(5, 5, 5),
        "decreasing": at(2, 1, 0),
        "same_instant_other_zone": [
            *at(0),
            decision(
                "u1",
                2,
                "A",
                2.0,
                decision_time=START.astimezone(timezone(timedelta(hours=3))),
                reward_observation_boundary=START + timedelta(days=1),
            ),
        ],
    }
    shared = [
        decision(f"u{unit}", 1, "AB"[unit % 2], float(unit), decision_time=START)
        for unit in range(4)
    ]
    return each(cases, lambda records: registered(records).horizon) | {
        "through_a_frame": attempt(
            lambda: LoggedTrace.from_frame(
                pl.DataFrame(frame_rows(cases["first_two_equal"])), registry=logger()
            )
        ),
        "units_share_an_instant": attempt(lambda: registered(shared).n_units),
    }


@call(
    "directed.recorded_law_key_order",
    "recorded laws whose keys are in another order than the candidates give the same trace",
)
def directed_recorded_law_key_order() -> Any:
    records, laws = logged(150, 2, 179, law=THREE)
    reordered = [dict(reversed(list(law.items()))) for law in laws]
    rotated = [{name: law[name] for name in ("B", "C", "A")} for law in laws]
    base = recorded(records, laws)
    policies = (
        tabular(
            "three-target", {0: {"A": 0.3, "B": 0.3, "C": 0.4}, 1: {"A": 0.4, "B": 0.3, "C": 0.3}}
        ),
        flat("three-uniform", {"A": 1 / 3, "B": 1 / 3, "C": 1 / 3}),
    )
    frame = pd.DataFrame(frame_rows(records, rotated), dtype=object)
    by_frame = LoggedTrace.from_frame(
        frame, logging_distribution_column="logging_distribution", context_columns=("x", "prior")
    )
    return {
        "reversed_same": recorded(records, reordered) == base,
        "rotated_same": recorded(records, rotated) == base,
        "frame_same": by_frame == base,
        "distributions": [
            base.logging_distributions[0],
            recorded(records, reordered).logging_distributions[0],
            by_frame.logging_distributions[0],
        ],
        "contrast": contrast(base, *policies),
        "contrast_reversed": contrast(recorded(records, reordered), *policies),
        "contrast_frame": contrast(by_frame, *policies),
    }


@call(
    "directed.non_finite_unit_ids",
    "infinite and NaN frame unit ids in float columns of each library",
)
def directed_non_finite_unit_ids() -> Any:
    rows = frame_rows([decision("a", 1, "A", 1.0), decision("b", 1, "B", 0.0)])

    def read(ids: Sequence[Any], build: Callable[[list[Record]], Any]) -> Any:
        frame = build([row | {"unit_id": unit} for row, unit in zip(rows, ids, strict=True)])
        return LoggedTrace.from_frame(frame, registry=logger()).unit_ids

    values = {
        "finite": [1.5, 2.5],
        "inf": [math.inf, 2.5],
        "negative_inf": [1.5, -math.inf],
        "nan": [math.nan, 2.5],
        "both_inf": [math.inf, -math.inf],
    }
    return {
        "polars": each(values, lambda ids: read(ids, pl.DataFrame)),
        "pyarrow": each(values, lambda ids: read(ids, pa.Table.from_pylist)),
        "pandas": each(values, lambda ids: read(ids, pd.DataFrame)),
    }


@call(
    "directed.unchosen_floor_by_rule",
    "a registered hand-written logger whose unchosen action falls below the floor in one context only",
)
def directed_unchosen_floor_by_rule() -> Any:
    def rule(low: float) -> Any:
        return Rule(
            "logger",
            "v1",
            lambda action, context: (
                0.5 if context["x"] == 0 else (1.0 - low if action == "A" else low)
            ),
        )

    def read(low: float) -> Any:
        records = [
            decision("u1", 1, "A", 1.0, pre_decision_context={"x": 0}),
            decision("u1", 2, "A", 0.0, pre_decision_context={"x": 1}, propensity=1.0 - low),
            decision("u2", 1, "B", 1.0, pre_decision_context={"x": 0}),
            decision("u2", 2, "A", 2.0, pre_decision_context={"x": 0}),
        ]
        return LoggedTrace.from_records(
            records, registry=PolicyRegistry([rule(low)])
        ).logging_distributions

    return each(
        {"0.05": 0.05, "0.0499": 0.0499, "0.01": 0.01, "0.2": 0.2, "tiny": 1e-300},
        read,
    )


@call(
    "directed.mixed_awareness_across_records",
    "naive and zone-aware decision times in one trace, by records and by a frame",
)
def directed_mixed_awareness_across_records() -> Any:
    records = grid(3, 2, alternating)

    def naive(item: Record) -> Record:
        return item | {
            "decision_time": item["decision_time"].replace(tzinfo=None),
            "reward_observation_boundary": item["reward_observation_boundary"].replace(tzinfo=None),
        }

    last_naive = [*records[:5], naive(records[5])]
    middle_naive = [*records[:2], naive(records[2]), naive(records[3]), *records[4:]]
    all_but_first = [records[0], *map(naive, records[1:])]
    return {
        "last_naive": attempt(lambda: registered(last_naive)),
        "middle_unit_naive": attempt(lambda: registered(middle_naive)),
        "all_but_first_naive": attempt(lambda: registered(all_but_first)),
        "recorded_route": attempt(lambda: recorded(last_naive, halves(last_naive))),
        "frame": attempt(
            lambda: LoggedTrace.from_frame(
                pd.DataFrame(frame_rows(last_naive), dtype=object), registry=logger()
            )
        ),
        "all_naive": attempt(lambda: registered([naive(item) for item in records]).n_units),
    }


@call(
    "directed.normalization_three_actions",
    "the 1e-12 sum tolerance over three actions: table, recorded law, registered and evaluated rule",
)
def directed_normalization_three_actions() -> Any:
    actions = ("A", "B", "C")
    records = grid(
        24,
        1,
        lambda unit, index: {
            "action": actions[unit % 3],
            "reward": float(unit % 4),
            "candidate_actions": actions,
            "propensity": 0.25 if unit % 3 else 0.5,
        },
    )
    law = {"A": 0.5, "B": 0.25, "C": 0.25}
    trace = recorded(records, [law] * len(records))

    def read(excess: float) -> Any:
        off = {"A": 0.5, "B": 0.25, "C": 0.25 + excess}
        return {
            "table": attempt(lambda: table(flat("t", off))),
            "recorded_law": attempt(
                lambda: recorded(
                    [item for item in records if item["chosen_action"] != "C"][:2], [off, off]
                ).logging_distributions[0]
            ),
            "registered_rule": attempt(
                lambda: LoggedTrace.from_records(
                    [item for item in records if item["chosen_action"] != "C"][:2],
                    registry=PolicyRegistry(
                        [Rule("logger", "v1", lambda action, context: off[action])]
                    ),
                ).logging_distributions[0]
            ),
            "evaluated_rule": contrast(
                trace,
                Rule("r", "v1", lambda action, context: off[action]),
                flat("as-logged", law),
            ),
        }

    return each(
        {
            "exact": 0.0,
            "within_5e-13": 5e-13,
            "within_below": -5e-13,
            "outside_3e-12": 3e-12,
            "outside_below": -3e-12,
        },
        read,
    )


@call(
    "directed.registry_duplicates",
    "a repeated (policy_id, version) anywhere in the registry is refused; near-duplicates are not",
)
def directed_registry_duplicates() -> Any:
    first = tabular("p", UNIFORM)
    cases = {
        "third_repeats_first": [first, tabular("q", UNIFORM), tabular("p", SKEWED)],
        "rule_then_table": [Rule("p", "v1", lambda action, context: 0.5), first],
        "same_id_two_versions": [first, tabular("p", UNIFORM, version="v2")],
        "same_version_two_ids": [first, tabular("q", UNIFORM)],
        "case_differs": [first, tabular("P", UNIFORM)],
        "slash_moves": [tabular("a/b", UNIFORM, version="c"), tabular("a", UNIFORM, version="b/c")],
        "trailing_space": [first, tabular("p ", UNIFORM)],
        "equal_tables_other_object": [first, tabular("p", UNIFORM)],
    }
    return each(cases, lambda policies: PolicyRegistry(policies).versions)


@call(
    "directed.unhashable_context_value",
    "a context value that cannot be a table key resolves to the default through the whole estimate",
)
def directed_unhashable_context_value() -> Any:
    records = [
        item | {"pre_decision_context": {"x": {"segment": item["pre_decision_context"]["x"]}}}
        for item in grid(40, 2, alternating)
    ]
    trace = LoggedTrace.from_records(records, registry=PolicyRegistry([flat("logger", HALF)]))
    with_default = tabular("with-default", {0: {"A": 1.0, "B": 0.0}}, default={"A": 0.6, "B": 0.4})
    listed = [
        item | {"pre_decision_context": {"x": [item["pre_decision_context"]["x"], "k"]}}
        for item in grid(40, 2, alternating)
    ]
    by_list = LoggedTrace.from_records(listed, registry=PolicyRegistry([flat("logger", HALF)]))
    on_tuple = tabular("on-tuple", {(0, "k"): {"A": 0.6, "B": 0.4}, (1, "k"): {"A": 0.4, "B": 0.6}})
    return {
        "mapping_value_default": contrast(trace, with_default, reference()),
        "mapping_value_no_default": contrast(
            trace, tabular("no-default", {0: {"A": 1.0, "B": 0.0}}), reference()
        ),
        "mapping_value_as_logger": attempt(lambda: registered(records)),
        "list_value_matches_tuple_key": contrast(by_list, on_tuple, reference()),
        "context_stored": trace.records[0].pre_decision_context,
        "list_stored": by_list.records[0].pre_decision_context,
    }


@call(
    "directed.policy_python_dump",
    "model_dump(mode='python') of a tabular policy: every key type kept, and its round trip",
)
def directed_policy_python_dump() -> Any:
    when = datetime(2026, 1, 1, 12, tzinfo=UTC)
    policies = {
        "mixed_keys": TabularPolicy(
            policy_id="mixed",
            version="v1",
            context_key="segment",
            probabilities={
                1: {"A": 1.0, "B": 0.0},
                "1": {"A": 0.0, "B": 1.0},
                (1, "a"): {"A": 0.25, "B": 0.75},
                when: HALF,
                None: {"A": 0.1, "B": 0.9},
                frozenset({2, 3}): {"A": 0.3, "B": 0.7},
                1.5: {"A": 0.6, "B": 0.4},
            },
            default={"A": 0.9, "B": 0.1},
        ),
        "string_keys": tabular("s", {"lo": {"A": 0.25, "B": 0.75}, "hi": HALF}, default=HALF),
        "default_only": flat("d", HALF),
        "no_default": tabular("n", {"lo": {"A": 1.0}}),
        "empty": TabularPolicy(policy_id="e", version="v1"),
        "builtin_target": TARGET_POLICY_V1,
        "builtin_reference": REFERENCE_POLICY_V1,
    }

    def keyed(mapping: Mapping[Any, Mapping[str, float]]) -> list[list[Any]]:
        """Rows by the ``repr`` and type of their key, so ``1`` and ``"1"`` stay apart."""
        return [
            [repr(key), type(key).__name__, dict(row)]
            for key, row in sorted(mapping.items(), key=lambda kv: repr(kv[0]))
        ]

    def read(policy: Any) -> Any:
        dump = policy.model_dump(mode="python")
        rebuilt = TabularPolicy.model_validate(dump)
        emptied = policy.model_dump(mode="python")
        for row in emptied["probabilities"].values():
            row.clear()
        return {
            "fields": list(dump),
            "policy_id": dump["policy_id"],
            "version": dump["version"],
            "context_key": dump["context_key"],
            "probabilities": keyed(dump["probabilities"]),
            "default": dump["default"],
            "containers": [
                type(dump["probabilities"]).__name__,
                type(dump["default"]).__name__,
                sorted({type(row).__name__ for row in dump["probabilities"].values()}),
            ],
            "mode_defaults_to_python": policy.model_dump() == dump,
            "round_trip_equal": rebuilt == policy,
            "round_trip_table": table(rebuilt),
            "round_trip_dump_equal": rebuilt.model_dump(mode="python") == dump,
            "policy_unchanged_by_editing_a_dump": table(policy) == table(rebuilt),
        }

    return each(policies, read)


@call(
    "directed.subnormal_alpha",
    "alpha below the smallest normal float: the critical value at 23, 63, 127 and 128 degrees of freedom",
)
def directed_subnormal_alpha() -> Any:
    smallest = sys.float_info.min
    levels = {
        "smallest_normal": smallest,
        "below_smallest_normal": math.nextafter(smallest, 0.0),
        "1e-310": 1e-310,
        "1e-320": 1e-320,
        "1e-323": 1e-323,
    }
    pair = (flat("leans-a", {"A": 0.6, "B": 0.4}), reference())

    def brief(result: Any) -> Any:
        if "$raised" in result:
            return result
        keep = "alpha estimate se lb ub p_value n_units reference_df".split()
        return {name: result[name] for name in keep}

    def read(n_units: int) -> Any:
        trace = registered(grid(n_units, 2, alternating))
        return each(levels, lambda alpha: brief(contrast(trace, *pair, alpha=alpha)))

    return each({"24_units": 24, "64_units": 64, "128_units": 128, "129_units": 129}, read)


@call(
    "directed.which_refusal_wins",
    "inputs with two faults: which one is reported, for a record, a policy, a trace, a frame and an estimate",
)
def directed_which_refusal_wins() -> Any:
    naive = START.replace(tzinfo=None)
    record_cases = {
        "field_type_before_missing_propensity": {"unit_id": 1, "propensity": None},
        "earlier_declared_field_given_later": {"decision_index": 0, "unit_id": 1},
        "declared_field_before_unknown_field": {"arm": "A", "update_batch": None},
        "context_refusal_before_earlier_field": {"pre_decision_context": [1], "unit_id": 1},
        "context_value_before_later_field": {
            "pre_decision_context": {"x": object()},
            "update_batch": None,
        },
        "fractional_index_hides_field_code": {"decision_index": 2.5, "unit_id": 1},
        "context_refusal_before_fractional_index": {
            "decision_index": 2.5,
            "pre_decision_context": [1],
        },
        "candidates_before_missing_propensity": {"chosen_action": "C", "propensity": None},
        "propensity_before_reward": {"propensity": math.nan, "reward": math.nan},
        "range_before_floor": {"propensity": -0.01, "reward": math.inf},
        "floor_before_reward": {"propensity": 0.01, "reward": math.inf},
        "reward_before_times": {
            "reward": math.inf,
            "reward_observation_boundary": START - DELAY,
        },
        "awareness_before_boundary_order": {
            "decision_time": naive,
            "reward_observation_boundary": START - DELAY,
        },
    }
    policy_cases = {
        "field_before_distribution": {"policy_id": "", "default": {"A": 0.4}},
        "table_type_before_earlier_field": {"policy_id": "", "probabilities": [1]},
        "table_key_before_later_default_type": {
            "probabilities": {object(): HALF},
            "default": [0.5, 0.5],
        },
        "first_table_row_in_given_order": {
            "probabilities": {1: {"A": 0.9}, 0: {"A": 0.8}},
        },
    }
    records = grid(3, 2, alternating)
    laws = halves(records)

    def changed(changes: Mapping[int, Mapping[str, Any]], source: Any = None) -> list[Record]:
        return [item | dict(changes.get(index, {})) for index, item in enumerate(source or records)]

    def without(*positions: int) -> list[Record]:
        return [item for index, item in enumerate(records) if index not in positions]

    naive_times = {
        "decision_time": records[5]["decision_time"].replace(tzinfo=None),
        "reward_observation_boundary": records[5]["reward_observation_boundary"].replace(
            tzinfo=None
        ),
    }
    first_unit_equal = {1: {"decision_time": records[0]["decision_time"]}}
    second_unit_equal = {3: {"decision_time": records[2]["decision_time"]}}
    trace_cases = {
        "every_record_read_before_any_is_audited": lambda: registered(
            changed({1: {"logging_policy_id": "other"}, 4: {"decision_index": 0}})
        ),
        "first_bad_record_in_input_order": lambda: registered(
            changed({0: {"propensity": 0.01}, 5: {"decision_index": 0}})[::-1]
        ),
        "audit_in_input_order_not_unit_order": lambda: registered(
            changed({1: {"logging_policy_id": "other"}, 4: {"pre_decision_context": {"x": 9}}})[
                ::-1
            ]
        ),
        "audit_before_horizon": lambda: registered(
            changed({1: {"logging_policy_id": "other"}}), horizon=0
        ),
        "horizon_before_trace_rules": lambda: registered(
            changed({3: {"propensity": 0.4}}), horizon=0
        ),
        "route_before_records": lambda: LoggedTrace.from_records([("u1", 1)]),
        "law_count_before_law_keys": lambda: recorded(records, [{"A": 1.0}] * 5),
        "law_keys_before_sum": lambda: recorded(
            records, [{"A": 0.7, "B": 0.7, "C": 0.1}, *laws[1:]]
        ),
        "law_sum_before_floor": lambda: recorded(records, [{"A": 0.97, "B": 0.02}, *laws[1:]]),
        "law_floor_before_stale": lambda: recorded(
            changed({0: {"propensity": 0.9}}), [{"A": 0.97, "B": 0.03}, *laws[1:]]
        ),
        "awareness_before_candidates": lambda: registered(
            changed({1: {"candidate_actions": ("B", "A")}, 5: naive_times})
        ),
        "candidates_before_open_reward": lambda: registered(
            changed({2: {"candidate_actions": ("B", "A"), "reward": None, "propensity": 0.4}})
        ),
        "open_reward_before_stale_same_record": lambda: registered(
            changed({2: {"reward": None, "propensity": 0.4}})
        ),
        "trace_rules_in_unit_order_not_input_order": lambda: registered(
            changed({0: {"reward": None}, 5: {"propensity": 0.4}})[::-1]
        ),
        "stale_in_last_unit_before_gap_in_first": lambda: registered(
            changed({5: {"propensity": 0.4}})[1:]
        ),
        "gap_before_short_same_unit": lambda: registered(without(0)),
        "equal_times_before_short_same_unit": lambda: registered(
            changed(first_unit_equal), horizon=3
        ),
        "short_first_unit_before_equal_times_second": lambda: registered(
            [item for index, item in enumerate(changed(second_unit_equal)) if index != 1]
        ),
    }
    rows = frame_rows(records)

    def frame(changes: Mapping[int, Mapping[str, Any]], *, drop: str | None = None) -> Any:
        built = pd.DataFrame(changed(changes, rows), dtype=object)
        return built if drop is None else built.drop(columns=drop)

    frame_cases = {
        "route_before_frame_type": lambda: LoggedTrace.from_frame(None),
        "columns_before_unit_ids": lambda: LoggedTrace.from_frame(
            frame({0: {"unit_id": None}}, drop="reward"), registry=logger()
        ),
        "missing_unit_id_before_colliding_ids": lambda: LoggedTrace.from_frame(
            frame({0: {"unit_id": 1}, 1: {"unit_id": "1"}, 4: {"unit_id": None}}),
            registry=logger(),
        ),
        "unit_ids_before_cells": lambda: LoggedTrace.from_frame(
            frame({0: {"decision_index": 0}, 4: {"unit_id": 1}, 5: {"unit_id": "1"}}),
            registry=logger(),
        ),
        "first_bad_row": lambda: LoggedTrace.from_frame(
            frame({1: {"propensity": None}, 3: {"decision_index": 0}}), registry=logger()
        ),
        "cells_before_law_audit": lambda: LoggedTrace.from_frame(
            frame({0: {"logging_policy_id": "other"}, 5: {"propensity": 0.01}}),
            registry=logger(),
        ),
    }
    three = LoggedTrace.from_records(
        [item | {"candidate_actions": ("A", "B", "C")} for item in grid(24, 2, alternating)],
        logging_distributions=[{"A": 0.5, "B": 0.5, "C": 0.0}] * 48,
    )

    def by_context(at_one: Mapping[str, float], at_zero: Mapping[str, float]) -> Any:
        return Rule(
            "by-context",
            "v1",
            lambda action, context: (at_one if context["x"] == 1 else at_zero)[action],
        )

    wants_c = {"A": 0.4, "B": 0.4, "C": 0.2}
    too_much = {"A": 0.6, "B": 0.6, "C": 0.0}
    return {
        "record": each(record_cases, lambda changes: DecisionRecord(**one(**changes))),
        "policy": each(
            policy_cases,
            lambda fields: table(TabularPolicy(**({"policy_id": "p", "version": "v1"} | fields))),
        ),
        "trace": {name: attempt(thunk) for name, thunk in trace_cases.items()},
        "frame": {name: attempt(thunk) for name, thunk in frame_cases.items()},
        "estimate": {
            "first_context_of_first_record": three.records[0].pre_decision_context,
            "unsupported_action_at_an_earlier_record": contrast(
                three, by_context(wants_c, too_much), reference()
            ),
            "bad_sum_at_an_earlier_record": contrast(
                three, by_context(too_much, wants_c), reference()
            ),
            "reference_checked_after_whole_target": contrast(
                three, by_context(HALF | {"C": 0.0}, too_much), by_context(wants_c, wants_c)
            ),
        },
    }


@call(
    "directed.lax_field_values",
    "values of other types where a field expects text, an integer, a number, a time or a list",
)
def directed_lax_field_values() -> Any:
    class Letter(enum.Enum):
        A = "A"

    class Count(enum.IntEnum):
        TWO = 2

    text_values = {
        "bytes": b"A",
        "bytearray": bytearray(b"A"),
        "bytes_not_utf8": b"\xff",
        "enum_member": Letter.A,
        "numpy_text": np.str_("A"),
        "integer": 1,
        "none": None,
    }
    index_values = {
        "fraction_whole": Fraction(2),
        "fraction_half": Fraction(5, 2),
        "decimal_whole": Decimal("2.0"),
        "decimal_half": Decimal("2.5"),
        "text_point_zero": "2.0",
        "text_spaces": " 2 ",
        "text_underscore": "2_0",
        "text_plus": "+2",
        "text_exponent": "1e0",
        "text_half": "2.5",
        "bytes": b"2",
        "numpy_integer": np.int64(2),
        "numpy_float32": np.float32(2.0),
        "int_enum": Count.TWO,
        "nan": math.nan,
        "inf": math.inf,
        "negative_zero": -0.0,
        "float_2**62": 2.0**62,
        "float_2**63": 2.0**63,
        "float_1e300": 1e300,
    }
    number_values = {
        "bytes": b"1.5",
        "text_exponent": "1e3",
        "text_underscore": "1_0",
        "text_hex": "0x10",
        "text_empty": "",
        "text_nan": "nan",
        "text_infinity": "Infinity",
        "integer_2**1023": 2**1023,
        "integer_2**1024": 2**1024,
        "decimal_1e400": Decimal("1e400"),
        "decimal_nan": Decimal("NaN"),
        "fraction_huge": Fraction(10**400),
        "numpy_zero_dim": np.array(1.5),
        "numpy_integer": np.int64(2),
        "pandas_na": pd.NA,
        "complex": 1.5 + 0j,
    }
    time_values = {
        "decimal_seconds": Decimal(0),
        "float_seconds": 1.5,
        "integer_milliseconds": 1_767_225_600_000,
        "text_seconds": "0",
        "text_space": "2026-01-01 00:00:00",
        "text_offset": "2026-01-01T00:00:00+05:30",
        "bytes": b"2026-01-01T00:00:00Z",
        "numpy_datetime": np.datetime64("2026-01-01T00:00:00"),
        "true": True,
        "time_of_day": time(1, 0),
        "none": None,
        "nan": math.nan,
        "integer_2**62": 2**62,
        "pandas_nat": pd.NaT,
    }
    list_values = {
        "generator": lambda: (name for name in AB),
        "dict_keys": lambda: dict.fromkeys(AB).keys(),
        "numpy_array": lambda: np.array(AB),
        "pandas_series": lambda: pd.Series(AB),
        "frozenset_one": lambda: frozenset({"A"}),
        "bytes_items": lambda: (b"A", b"B"),
        "range": lambda: range(2),
        "bytes": lambda: b"AB",
        "mapping": lambda: dict.fromkeys(AB),
        "none": lambda: None,
    }

    def both_times(value: Any) -> Any:
        item = DecisionRecord(**one(decision_time=value, reward_observation_boundary=value))
        return [item.decision_time, item.decision_time.isoformat()]

    def number_in_table(value: Any) -> Any:
        return [
            attempt(lambda: table(tabular("t", {0: {"A": value}}))["probabilities"]),
            attempt(lambda: table(flat("t", {"A": value}))["default"]),
        ]

    records = [one()]
    return {
        "unit_id": each(text_values, lambda value: DecisionRecord(**one(unit_id=value)).unit_id),
        "chosen_action": each(
            text_values, lambda value: DecisionRecord(**one(chosen_action=value)).chosen_action
        ),
        "decision_index": each(
            index_values, lambda value: DecisionRecord(**one(decision_index=value)).decision_index
        ),
        "horizon": each(
            {
                name: index_values[name]
                for name in ("fraction_whole", "decimal_half", "text_underscore", "nan", "bytes")
            }
            | {"one": 1, "false": False, "list": [1], "numpy_integer_one": np.int64(1)},
            lambda value: registered(records, horizon=value).horizon,
        ),
        "reward": each(number_values, lambda value: DecisionRecord(**one(reward=value)).reward),
        "propensity_half": each(
            {
                "bytes": b"0.5",
                "fraction": Fraction(1, 2),
                "numpy_float32": np.float32(0.5),
                "numpy_zero_dim": np.array(0.5),
                "pandas_na": pd.NA,
                "numpy_nan": np.float64("nan"),
            },
            lambda value: DecisionRecord(**one(propensity=value)).propensity,
        ),
        "times": each(time_values, both_times),
        "candidate_actions": each(
            list_values,
            lambda build: DecisionRecord(**one(candidate_actions=build())).candidate_actions,
        ),
        "table_probability_one": each(
            {
                "integer": 1,
                "true": True,
                "text": "1.0",
                "bytes": b"1.0",
                "decimal": Decimal("1.0"),
                "fraction": Fraction(1),
                "numpy_float32": np.float32(1.0),
                "none": None,
            },
            number_in_table,
        ),
        "policy_text": each(
            {name: text_values[name] for name in ("bytes", "enum_member", "integer")},
            lambda value: [
                attempt(lambda: TabularPolicy(policy_id=value, version="v1").policy_id),
                attempt(
                    lambda: (
                        TabularPolicy(policy_id="p", version="v1", context_key=value).context_key
                    )
                ),
            ],
        ),
        "context_keys": each(
            {
                "bytes_key": {b"x": 1},
                "numpy_text_key": {np.str_("x"): 1},
                "two_integer_keys": {1: 2, 2: 3},
                "tuple_key": {("a",): 1},
                "integer_key_and_unsupported_value": {1: Fraction(1, 2)},
                "nested_integer_key": {"x": {1: 2}},
            },
            lambda context: spelled(
                DecisionRecord(**one(pre_decision_context=context)).pre_decision_context
            ),
        ),
    }


@call(
    "directed.nan_context_value",
    "a NaN table key: found by the same NaN object, not by another NaN, also through a trace",
)
def directed_nan_context_value() -> Any:
    shared = math.nan
    other = float("nan")
    policy = tabular("on-nan", {shared: {"A": 0.6, "B": 0.4}}, default=HALF)
    strict = tabular("on-nan-only", {shared: {"A": 0.6, "B": 0.4}})

    def through_a_trace(value: float) -> Any:
        records = [
            item | {"pre_decision_context": {"x": value}} for item in grid(24, 1, alternating)
        ]
        trace = LoggedTrace.from_records(records, registry=PolicyRegistry([flat("logger", HALF)]))
        return contrast(trace, policy, reference())["min_policy_probability_by_time"]

    values = {"same_object": shared, "another_nan": other, "numpy_nan": np.float64("nan")}
    return {
        "lookup": each(values, lambda value: dict(policy.distribution({"x": value}))),
        "no_default": each(values, lambda value: dict(strict.distribution({"x": value}))),
        "through_a_trace": each(values, through_a_trace),
    }


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], CALLS, __doc__))
