"""Snapshot of the public behaviour of assignment and bandit weights in ``increment``.

Saved at commit 1c259b6eb (tag ``answer-key-2026-12-25``) as
``pilot/cases/assignment_old.json.xz``; a path ending in ``.xz`` is written and read
compressed. Recording, comparing and the command line are shared with the other reference
scripts: ``_record.py`` beside this file.

    python assignment_old.py write <path.json>      record every call's public output
    python assignment_old.py compare <path>         recompute and print every difference; exit 1 if any
    python assignment_old.py list                   print the call ids and what each exercises

``compare`` accepts ``--ignore-digests`` to skip fields whose saved and current values are
both opaque content digests (``sha256:...`` or a 64-hex string).

Scope: ``increment.assignment`` (``compile_allocation``, ``AllocationEvaluator.decide`` and
``.holdout_membership``, ``bandit_weights`` and the three record types) and the refusals they
raise. The feature takes no dataframe and has no warehouse or analysis entry point; the
dataframe libraries appear only where a user summarises a table before calling it.

Only modules and names without a leading underscore are imported: ``increment.assignment``
and ``increment.errors`` here, and ``increment`` and ``increment.workflows`` inside the one
call that hands bandit-assigned units to ``run()``.
Inputs are literal or seeded; nothing touches the network, a clock, a warehouse or a file.
The published conformance vectors (``docs/reference/assignment-v1-vectors.json``) are
rebuilt here as literals, not read.

Run it with the working directory (or ``PYTHONPATH``) at the checkout to measure; the
package directory in use is printed on stderr and never recorded.
"""

from __future__ import annotations

import copy
import json
import pickle
import random
import sys
from collections import Counter, OrderedDict
from collections.abc import Callable, Mapping
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pyarrow.compute as pc

from increment import assignment as assignment_api
from increment.assignment import (
    AllocationEvaluator,
    BanditWeights,
    Decision,
    Membership,
    bandit_weights,
    compile_allocation,
)
from increment.errors import InvalidRequestError

# The script is also executed from other directories, where its own is not on the path.
# The comparison tests read ``norm``, ``flatten`` and ``record`` from this module.
sys.path.append(str(Path(__file__).parent))
from _record import attempt, flatten, main, norm, raised, record, registry  # noqa: F401

CALLS, call = registry()

NAN = float("nan")
INF = float("inf")


def each(table: Mapping[str, Callable[[], Any]]) -> dict[str, Any]:
    """Named sub-results of one call; one that raises is recorded, not fatal."""
    return {name: attempt(thunk) for name, thunk in table.items()}


# --------------------------------------------------------------------------------------
# Allocation inputs: configurations as a user would decode them from JSON.
# --------------------------------------------------------------------------------------


def arms(*pairs: tuple[str, Any], **named: Any) -> list[dict[str, Any]]:
    """Arm records in the order given: ``arms(control=2500, treatment=7500)``."""
    return [{"key": key, "weight_bps": weight} for key, weight in (*pairs, *named.items())]


def experiment(key: Any, enrollment_bps: Any, arm_list: Any = None) -> dict[str, Any]:
    return {
        "key": key,
        "enrollment_bps": enrollment_bps,
        "arms": arms(treatment=7500, control=2500) if arm_list is None else arm_list,
    }


def span(experiment_key: Any, start_bps: Any, end_bps: Any) -> dict[str, Any]:
    return {"experiment": experiment_key, "start_bps": start_bps, "end_bps": end_bps}


def layer(key: Any, *ranges: dict[str, Any]) -> dict[str, Any]:
    return {"key": key, "ranges": list(ranges)}


def holdout(key: Any, held_out_bps: Any, *targets: Any) -> dict[str, Any]:
    return {"key": key, "held_out_bps": held_out_bps, "targets": list(targets)}


def config(
    revision: Any, experiments: Any, layers: Any = (), holdouts: Any = None
) -> dict[str, Any]:
    """A v1 configuration; ``holdouts`` is left out of the object unless given."""
    out = {
        "protocol": 1,
        "revision": revision,
        "experiments": list(experiments) if isinstance(experiments, (list, tuple)) else experiments,
        "layers": list(layers) if isinstance(layers, (list, tuple)) else layers,
    }
    if holdouts is not None:
        out["holdouts"] = holdouts
    return out


DROP = object()


def edited(base: Any, *edits: tuple[tuple[Any, ...], Any]) -> Any:
    """A deep copy of ``base`` with each ``(path, value)`` set; ``DROP`` removes the entry."""
    out = copy.deepcopy(base)
    for path, value in edits:
        node = out
        for step in path[:-1]:
            node = node[step]
        if value is DROP:
            del node[path[-1]]
        else:
            node[path[-1]] = value
    return out


def guide_config() -> dict[str, Any]:
    """The complete config of the assign-experiments guide."""
    return config(
        "checkout-launch",
        [experiment("cart", 3000, arms(control=2500, treatment=7500))],
        [layer("checkout", span("cart", 6000, 10000))],
        [holdout("shopping", 1000, "checkout")],
    )


def program() -> dict[str, Any]:
    """``examples/assignment/config.json``, which is also the vectors' ``program`` config."""
    return config(
        "release/\u03b2",
        [
            experiment("cart", 3000),
            experiment("pilot", 10000),
            experiment("smart", 6000),
            experiment("e", 5000),
            experiment("plain", 0),
        ],
        [
            layer("checkout", span("cart", 9071, 10000), span("pilot", 0, 7500)),
            layer("search", span("smart", 0, 5000)),
            layer("empty"),
        ],
        [holdout("shopping", 1000, "search", "e", "checkout")],
    )


def program_ramped() -> dict[str, Any]:
    """``examples/assignment/config-ramped.json``: only the cart enrollment rate changes."""
    return edited(
        program(),
        (("revision",), "release/\u6b21"),
        (("experiments", 0, "enrollment_bps"), 8000),
    )


def lab() -> dict[str, Any]:
    """This script's own config: every kind of target and every status is reachable.

    ``page`` is a covered layer with two ranges and three gaps, ``void`` an empty layer under
    a 0% holdout, ``solo`` a covered standalone experiment and ``free`` an uncovered one.
    """
    return config(
        "lab",
        [
            experiment("solo", 5000, arms(control=5000, treatment=5000)),
            experiment("left", 10000, arms(c=5000, a=2000, b=3000)),
            experiment("right", 2500, arms(treatment=1, control=9999)),
            experiment("free", 10000, arms(off=1, on=9999)),
        ],
        [layer("page", span("right", 6000, 9000), span("left", 1000, 4000)), layer("void")],
        [holdout("global", 2000, "page", "solo"), holdout("none", 0, "void")],
    )


LAB_TARGETS = ("page", "void", "solo", "free")
PROBES = {"acct1": "acct:1", "acct2": "acct:2", "u7": "u:7"}


def tried(
    configuration: Any,
    *targets: Any,
    holdouts: tuple[Any, ...] = (),
    units: Mapping[str, Any] = PROBES,
) -> Any:
    """Compile; when accepted, the probe units' decisions on ``targets`` and memberships."""

    def run() -> dict[str, Any]:
        evaluator = compile_allocation(configuration)
        out: dict[str, Any] = {"compiled": "accepted"}
        for target in targets:
            out[f"decide:{target}"] = {
                name: attempt(lambda unit=unit, target=target: evaluator.decide(target, unit))
                for name, unit in units.items()
            }
        for key in holdouts:
            out[f"membership:{key}"] = {
                name: attempt(lambda unit=unit, key=key: evaluator.holdout_membership(key, unit))
                for name, unit in units.items()
            }
        return out

    return attempt(run)


def token(decision: Mapping[str, Any]) -> str:
    """One decision as a short word: status initial, then the experiment and arm it reached."""
    parts = [decision["status"][0].upper(), decision["experiment"], decision["arm"]]
    return ":".join(part for part in parts if part is not None)


def sweep(evaluator: Any, target: str, units: list[str]) -> dict[str, Any]:
    """Decisions of many units on one target: counts by outcome and the outcomes in order."""
    tokens = [token(evaluator.decide(target, unit)) for unit in units]
    return {
        "counts": dict(sorted(Counter(tokens).items())),
        "in_order": [" ".join(tokens[start : start + 25]) for start in range(0, len(tokens), 25)],
    }


def users(count: int, prefix: str = "user-") -> list[str]:
    return [f"{prefix}{index}" for index in range(count)]


def bucket(stage: str, key: str, unit: str) -> int:
    """The unit's draw for one stage and key, read off public decisions by bisection on a rate.

    A draw below a rate passes that gate, so the smallest passing rate is the draw plus one.
    """
    other = "x" if key != "x" else "y"

    def below(rate: int) -> bool:
        if stage == "holdout":
            probe = config("probe", [experiment(other, 0)], [], [holdout(key, rate, other)])
            return compile_allocation(probe).holdout_membership(key, unit)["group"] == "held_out"
        if stage == "layer":
            probe = config("probe", [experiment(other, 0)], [layer(key, span(other, 0, rate))])
            return compile_allocation(probe).decide(key, unit)["status"] != "unallocated"
        if stage == "enroll":
            probe = config("probe", [experiment(key, rate)])
            return compile_allocation(probe).decide(key, unit)["status"] == "assigned"
        probe = config("probe", [experiment(key, 10000, arms(a=rate, b=10000 - rate))])
        return compile_allocation(probe).decide(key, unit)["arm"] == "a"

    low, high = 1, 9999 if stage == "arm" else 10000
    if not below(high):
        return high
    while low < high:
        middle = (low + high) // 2
        if below(middle):
            high = middle
        else:
            low = middle + 1
    return low - 1


STAGES = ("holdout", "layer", "enroll", "arm")


def buckets(key: str, unit: str) -> dict[str, int]:
    return {stage: bucket(stage, key, unit) for stage in STAGES}


# --------------------------------------------------------------------------------------
# The published conformance vectors, rebuilt as literals.
# --------------------------------------------------------------------------------------

EVEN = (("treatment", 5000), ("control", 5000))
_CART = ("experiments", 0)
_CHECKOUT = ("layers", 0)
_SHOPPING = ("holdouts", 0)


def _single(revision: Any, enrollment_bps: Any, arm_list: Any = None) -> dict[str, Any]:
    return config(
        revision, [experiment("e", enrollment_bps, arms(*EVEN) if arm_list is None else arm_list)]
    )


def _program(*edits: tuple[tuple[Any, ...], Any]) -> dict[str, Any]:
    return edited(program(), *edits)


def _program_reordered() -> dict[str, Any]:
    return config(
        "release/\u6b21",
        [
            experiment("plain", 0),
            experiment("e", 5000),
            experiment("smart", 6000),
            experiment("pilot", 10000),
            experiment("cart", 8000),
        ],
        [
            layer("empty"),
            layer("search", span("smart", 0, 5000)),
            layer("checkout", span("pilot", 0, 7500), span("cart", 9071, 10000)),
        ],
        [holdout("shopping", 1000, "checkout", "e", "search")],
    )


VECTOR_CONFIGS: dict[str, Callable[[], Any]] = {
    "retry": lambda: _single("retry", 5000, arms(treatment=7500, control=2500)),
    "zero": lambda: _single("zero/\u6625", 0),
    "low": lambda: _single("low/\u6625", 100),
    "ramp": lambda: _single("ramp/\u6625", 7000),
    "full": lambda: _single("full/\u6625", 10000),
    "program": program,
    "left-only": lambda: _program(((*_CHECKOUT, "ranges"), [span("pilot", 0, 9071)])),
    "adjacent": lambda: _program(((*_CHECKOUT, "ranges", 1, "end_bps"), 9071)),
    "holdout-at-bucket": lambda: _program(((*_SHOPPING, "held_out_bps"), 739)),
    "no-holdout-traffic": lambda: _program(((*_SHOPPING, "held_out_bps"), 0)),
    "all-holdout-traffic": lambda: _program(((*_SHOPPING, "held_out_bps"), 10000)),
    "program-ramp": _program_reordered,
    "mutated-program": lambda: _program(
        (("revision",), "new-snapshot"),
        ((*_CART, "arms"), arms(treatment=4000, control=6000)),
        ((*_CHECKOUT, "ranges", 0, "start_bps"), 9000),
        ((*_SHOPPING, "held_out_bps"), 2000),
        ((*_SHOPPING, "targets"), ["checkout"]),
    ),
    "disjoint-holdouts": lambda: _program(
        (
            ("holdouts",),
            [
                holdout("shopping", 1000, "search", "e", "checkout"),
                holdout("elsewhere", 0, "empty"),
            ],
        )
    ),
    "unicode": lambda: config(
        " v\u00e9r.\U00010000 ",
        [experiment("unicode", 10000, arms(("\U00010000", 5000), ("\ue000", 4000), ("a", 1000)))],
    ),
    "exact-identity": lambda: _single("exact-identity", 10000),
    "framed": lambda: config(
        "framed",
        [experiment(key, 10000, arms(*EVEN)) for key in ("a\x00b:c", "a\x00b", "a")],
    ),
    "literal-js-keys": lambda: config(
        "literal-js-keys",
        [experiment("__proto__", 10000, arms(baseline=5000, constructor=5000))],
    ),
    "bool-protocol": lambda: _program((("protocol",), True)),
    "text-protocol": lambda: _program((("protocol",), "1")),
    "unknown-protocol": lambda: _program((("protocol",), 2)),
    "missing-revision": lambda: _program((("revision",), DROP)),
    "empty-revision": lambda: _program((("revision",), "")),
    "numeric-revision": lambda: _program((("revision",), 1)),
    "null-revision": lambda: _program((("revision",), None)),
    "surrogate-revision": lambda: _program((("revision",), "\ud800")),
    "bool-enrollment": lambda: _program(((*_CART, "enrollment_bps"), True)),
    "string-enrollment": lambda: _program(((*_CART, "enrollment_bps"), "3000")),
    "fractional-enrollment": lambda: _program(((*_CART, "enrollment_bps"), 0.25)),
    "negative-enrollment": lambda: _program(((*_CART, "enrollment_bps"), -1)),
    "above-full-enrollment": lambda: _program(((*_CART, "enrollment_bps"), 10001)),
    "integral-float": lambda: _single("retry", 5000.0, arms(treatment=7500, control=2500)),
    "unknown-root-field": lambda: _program((("skip_holdout",), True)),
    "unknown-experiment-field": lambda: _program(((*_CART, "salt"), "ignored")),
    "unknown-layer-field": lambda: _program(((*_CHECKOUT, "bypass"), True)),
    "unknown-range-field": lambda: _program(((*_CHECKOUT, "ranges", 0, "inclusive"), True)),
    "unknown-arm-field": lambda: _program(((*_CART, "arms", 0, "control"), True)),
    "unknown-holdout-field": lambda: _program(((*_SHOPPING, "fallback"), True)),
    "missing-layers": lambda: _program((("layers",), DROP)),
    "experiments-not-array": lambda: _program((("experiments",), {})),
    "layer-not-object": lambda: _program((("layers",), [*program()["layers"], None])),
    "ranges-not-array": lambda: _program((("layers", 2, "ranges"), {})),
    "arms-not-array": lambda: _program(((*_CART, "arms"), {})),
    "arm-weight-zero": lambda: _program(((*_CART, "arms"), arms(control=10000, treatment=0))),
    "single-arm": lambda: _program(((*_CART, "arms"), arms(control=10000))),
    "bad-arm-total": lambda: _program(((*_CART, "arms", 0, "weight_bps"), 7000)),
    "duplicate-arm": lambda: _program(((*_CART, "arms", 0, "key"), "control")),
    "surrogate-arm": lambda: _program(((*_CART, "arms", 0, "key"), "\udfff")),
    "duplicate-experiment": lambda: _program(
        (("experiments",), [*program()["experiments"], experiment("cart", 3000)])
    ),
    "duplicate-layer": lambda: _program((("layers",), [*program()["layers"], layer("empty")])),
    "empty-experiment-key": lambda: _program((("experiments", 4, "key"), "")),
    "layer-experiment-collision": lambda: _program((("layers", 2, "key"), "plain")),
    "unknown-range-experiment": lambda: _program(
        ((*_CHECKOUT, "ranges", 0, "experiment"), "missing")
    ),
    "same-experiment-twice": lambda: _program(((*_CHECKOUT, "ranges", 0, "experiment"), "pilot")),
    "experiment-in-two-layers": lambda: _program(
        (("layers", 2, "ranges"), [span("cart", 9071, 10000)])
    ),
    "overlapping-layer-ranges": lambda: _program(((*_CHECKOUT, "ranges", 0, "start_bps"), 7499)),
    "empty-range": lambda: _program(((*_CHECKOUT, "ranges", 0, "start_bps"), 10000)),
    "reversed-range": lambda: _program(((*_CHECKOUT, "ranges", 0, "end_bps"), 9070)),
    "range-above-full": lambda: _program(((*_CHECKOUT, "ranges", 0, "end_bps"), 10001)),
    "null-holdouts": lambda: _program((("holdouts",), None)),
    "duplicate-holdout": lambda: _program(
        (
            ("holdouts",),
            [
                holdout("shopping", 1000, "search", "e", "checkout"),
                holdout("shopping", 1000, "plain"),
            ],
        )
    ),
    "holdout-key-collision": lambda: _program(((*_SHOPPING, "key"), "e")),
    "holdout-rate-above-full": lambda: _program(((*_SHOPPING, "held_out_bps"), 10001)),
    "holdout-targets-not-array": lambda: _program(((*_SHOPPING, "targets"), "checkout")),
    "empty-holdout-targets": lambda: _program(((*_SHOPPING, "targets"), [])),
    "unknown-holdout-target": lambda: _program(((*_SHOPPING, "targets"), ["missing"])),
    "duplicate-holdout-target": lambda: _program(
        ((*_SHOPPING, "targets"), ["checkout", "checkout"])
    ),
    "holdout-direct-layered-experiment": lambda: _program(((*_SHOPPING, "targets"), ["cart"])),
    "overlapping-holdout-scopes": lambda: _program(
        (
            ("holdouts",),
            [
                holdout("shopping", 1000, "search", "e", "checkout"),
                holdout("different", 1000, "checkout"),
            ],
        )
    ),
    "not-an-object": list,
}

# id, config, operation, target or holdout key, unit id; in the published order.
VECTORS: tuple[tuple[str, str, str, Any, Any], ...] = (
    ("retry-crosses-enrollment", "retry", "decide", "e", "1285995"),
    ("zero-excludes", "zero", "decide", "e", "u:288"),
    ("low-control", "low", "decide", "e", "u:288"),
    ("low-treatment", "low", "decide", "e", "u:562"),
    ("low-excluded", "low", "decide", "e", "u:1"),
    ("low-before-entry", "low", "decide", "e", "u:3"),
    ("ramp-excluded", "ramp", "decide", "e", "u:1"),
    ("ramp-keeps-treatment", "ramp", "decide", "e", "u:562"),
    ("ramp-adds-member", "ramp", "decide", "e", "u:3"),
    ("full-enrolls", "full", "decide", "e", "u:1"),
    ("entry-held_out", "program", "membership", "shopping", "acct:2"),
    ("holdout-before-checkout", "program", "decide", "checkout", "acct:2"),
    ("holdout-before-search", "program", "decide", "search", "acct:2"),
    ("holdout-before-e", "program", "decide", "e", "acct:2"),
    ("entry-eligible", "program", "membership", "shopping", "acct:1"),
    ("range-start-inclusive", "program", "decide", "checkout", "acct:1"),
    ("eligible-miss-other-layer", "program", "decide", "search", "acct:1"),
    ("eligible-standalone", "program", "decide", "e", "acct:1"),
    ("empty-layer", "program", "decide", "empty", "acct:1"),
    ("outside-holdout", "program", "decide", "plain", "acct:2"),
    ("range-end-exclusive", "left-only", "decide", "checkout", "acct:1"),
    ("adjacent-addition-retains-right", "adjacent", "decide", "checkout", "acct:1"),
    ("holdout-threshold-exclusive", "holdout-at-bucket", "membership", "shopping", "acct:2"),
    ("eligible-layer-gap", "holdout-at-bucket", "decide", "checkout", "acct:2"),
    ("no-holdout-traffic", "no-holdout-traffic", "membership", "shopping", "acct:2"),
    ("no-holdout-traffic-decision", "no-holdout-traffic", "decide", "checkout", "acct:2"),
    ("all-holdout-traffic", "all-holdout-traffic", "membership", "shopping", "acct:2"),
    ("all-holdout-traffic-decision", "all-holdout-traffic", "decide", "checkout", "acct:2"),
    ("ramp-preserves-cohort-and-arm", "program-ramp", "decide", "checkout", "acct:1"),
    ("ramp-still-held", "program-ramp", "decide", "checkout", "acct:2"),
    ("fresh-compile-of-edited-program", "mutated-program", "decide", "checkout", "acct:1"),
    ("fresh-scope-removes-membership", "mutated-program", "decide", "search", "acct:1"),
    ("another-legal-scope", "disjoint-holdouts", "decide", "e", "acct:1"),
    ("bmp-order", "unicode", "decide", "unicode", "acct:1"),
    ("composed-id", "unicode", "decide", "unicode", "\xe9"),
    ("decomposed-id", "unicode", "decide", "unicode", "e\u0301"),
    ("composed-arm", "exact-identity", "decide", "e", "\xe9"),
    ("decomposed-arm", "exact-identity", "decide", "e", "e\u0301"),
    ("embedded-nul-key", "framed", "decide", "a\x00b:c", "d"),
    ("same-delimited-text", "framed", "decide", "a\x00b", "c:d"),
    ("embedded-nul-unit", "framed", "decide", "a", "b:c\x00d"),
    ("prototype-names-are-literal", "literal-js-keys", "decide", "__proto__", "acct:1"),
    ("bool-protocol", "bool-protocol", "compile", None, None),
    ("text-protocol", "text-protocol", "compile", None, None),
    ("unknown-protocol", "unknown-protocol", "compile", None, None),
    ("missing-revision", "missing-revision", "compile", None, None),
    ("empty-revision", "empty-revision", "compile", None, None),
    ("numeric-revision", "numeric-revision", "compile", None, None),
    ("null-revision", "null-revision", "compile", None, None),
    ("surrogate-revision", "surrogate-revision", "compile", None, None),
    ("bool-enrollment", "bool-enrollment", "compile", None, None),
    ("string-enrollment", "string-enrollment", "compile", None, None),
    ("fractional-enrollment", "fractional-enrollment", "compile", None, None),
    ("negative-enrollment", "negative-enrollment", "compile", None, None),
    ("above-full-enrollment", "above-full-enrollment", "compile", None, None),
    ("integer-valued-number", "integral-float", "decide", "e", "1285995"),
    ("unknown-root-field", "unknown-root-field", "compile", None, None),
    ("unknown-experiment-field", "unknown-experiment-field", "compile", None, None),
    ("unknown-layer-field", "unknown-layer-field", "compile", None, None),
    ("unknown-range-field", "unknown-range-field", "compile", None, None),
    ("unknown-arm-field", "unknown-arm-field", "compile", None, None),
    ("unknown-holdout-field", "unknown-holdout-field", "compile", None, None),
    ("missing-layers", "missing-layers", "compile", None, None),
    ("experiments-not-array", "experiments-not-array", "compile", None, None),
    ("layer-not-object", "layer-not-object", "compile", None, None),
    ("ranges-not-array", "ranges-not-array", "compile", None, None),
    ("arms-not-array", "arms-not-array", "compile", None, None),
    ("arm-weight-zero", "arm-weight-zero", "compile", None, None),
    ("single-arm", "single-arm", "compile", None, None),
    ("bad-arm-total", "bad-arm-total", "compile", None, None),
    ("duplicate-arm", "duplicate-arm", "compile", None, None),
    ("surrogate-arm", "surrogate-arm", "compile", None, None),
    ("duplicate-experiment", "duplicate-experiment", "compile", None, None),
    ("duplicate-layer", "duplicate-layer", "compile", None, None),
    ("empty-experiment-key", "empty-experiment-key", "compile", None, None),
    ("layer-experiment-collision", "layer-experiment-collision", "compile", None, None),
    ("unknown-range-experiment", "unknown-range-experiment", "compile", None, None),
    ("same-experiment-twice", "same-experiment-twice", "compile", None, None),
    ("experiment-in-two-layers", "experiment-in-two-layers", "compile", None, None),
    ("overlapping-layer-ranges", "overlapping-layer-ranges", "compile", None, None),
    ("empty-range", "empty-range", "compile", None, None),
    ("reversed-range", "reversed-range", "compile", None, None),
    ("range-above-full", "range-above-full", "compile", None, None),
    ("null-holdouts", "null-holdouts", "compile", None, None),
    ("duplicate-holdout", "duplicate-holdout", "compile", None, None),
    ("holdout-key-collision", "holdout-key-collision", "compile", None, None),
    ("holdout-rate-above-full", "holdout-rate-above-full", "compile", None, None),
    ("holdout-targets-not-array", "holdout-targets-not-array", "compile", None, None),
    ("empty-holdout-targets", "empty-holdout-targets", "compile", None, None),
    ("unknown-holdout-target", "unknown-holdout-target", "compile", None, None),
    ("duplicate-holdout-target", "duplicate-holdout-target", "compile", None, None),
    (
        "holdout-direct-layered-experiment",
        "holdout-direct-layered-experiment",
        "compile",
        None,
        None,
    ),
    ("overlapping-holdout-scopes", "overlapping-holdout-scopes", "compile", None, None),
    ("not-an-object", "not-an-object", "compile", None, None),
    ("direct-layer-bypass", "program", "decide", "cart", "acct:2"),
    ("unknown-target", "program", "decide", "missing", "acct:1"),
    ("numeric-target", "program", "decide", 123, "acct:1"),
    ("invalid-target-scalar", "program", "decide", "\ud800", "acct:1"),
    ("unknown-holdout", "program", "membership", "e", "acct:1"),
    ("empty-unit", "program", "decide", "e", ""),
    ("numeric-unit", "program", "decide", "e", 123),
    ("null-unit", "program", "decide", "e", None),
    ("surrogate-unit", "program", "decide", "e", "pii-\ud800"),
    ("surrogate-membership-unit", "program", "membership", "shopping", "pii-\udfff"),
)


def run_vector(configuration: Any, operation: str, target: Any, unit_id: Any) -> Any:
    """One published vector as its consumer runs it: compile, then the operation it names."""
    evaluator = compile_allocation(configuration)
    if operation == "compile":
        return "accepted"
    if operation == "decide":
        return evaluator.decide(target, unit_id)
    return evaluator.holdout_membership(target, unit_id)


for _id, _config, _operation, _target, _unit in VECTORS:
    call(f"vector.{_id}", f"published conformance vector: {_operation} on config {_config!r}")(
        lambda c=_config, o=_operation, t=_target, u=_unit: run_vector(VECTOR_CONFIGS[c](), o, t, u)
    )


# --------------------------------------------------------------------------------------
# Guide: assign units to experiments
# --------------------------------------------------------------------------------------


@call("guide.assign.traffic_split", "the guide's complete config: decide on the layer, not on cart")
def guide_assign_traffic_split() -> Any:
    evaluator = compile_allocation(guide_config())
    units = ["acct:1", "acct:2", "acct:3", "007", "7", "A", "a", *users(12)]
    return {
        "decide": {unit: attempt(lambda u=unit: evaluator.decide("checkout", u)) for unit in units},
        "membership": {
            unit: attempt(lambda u=unit: evaluator.holdout_membership("shopping", u))
            for unit in units
        },
        "sweep": attempt(lambda: sweep(evaluator, "checkout", users(400))),
        "request_cart": attempt(lambda: evaluator.decide("cart", "acct:1")),
    }


@call("guide.assign.packaged_example", "examples/assignment/server.py: entries, decisions, ramp")
def guide_assign_packaged_example() -> Any:
    initial, ramped = compile_allocation(program()), compile_allocation(program_ramped())
    requests = (
        ("acct:1", "checkout"),
        ("acct:2", "checkout"),
        ("acct:3", "checkout"),
        ("acct:1", "search"),
        ("acct:1", "e"),
    )
    return {
        "memberships": [
            {"unit_id": unit, "membership": initial.holdout_membership("shopping", unit)}
            for unit in dict.fromkeys(unit for unit, _ in requests)
        ],
        "assignments": [
            {"unit_id": unit, "target": target, "decision": initial.decide(target, unit)}
            for unit, target in requests
        ],
        "ramp": {
            "before": initial.decide("checkout", "acct:1"),
            "after": ramped.decide("checkout", "acct:1"),
        },
    }


def _moved(before: Any, after: Any, target: str, units: list[str]) -> dict[str, Any]:
    """Who keeps and who changes outcome between two revisions."""
    changes = Counter()
    for unit in units:
        old, new = token(before.decide(target, unit)), token(after.decide(target, unit))
        changes["same" if old == new else f"{old} -> {new}"] += 1
    return dict(sorted(changes.items()))


@call("guide.assign.ramp", "ramping: more enrollment, a range in unused capacity, changed weights")
def guide_assign_ramp() -> Any:
    units = users(500)
    start = guide_config()
    steps = {
        "1_enrollment_3000_to_8000": edited(
            start, (("revision",), "r2"), (("experiments", 0, "enrollment_bps"), 8000)
        ),
    }
    steps["2_range_added_in_unused_capacity"] = edited(
        steps["1_enrollment_3000_to_8000"],
        (("revision",), "r3"),
        (("experiments",), [*start["experiments"], experiment("banner", 10000)]),
        (("layers", 0, "ranges"), [span("cart", 6000, 10000), span("banner", 0, 2000)]),
    )
    steps["3_arm_weights_changed"] = edited(
        steps["2_range_added_in_unused_capacity"],
        (("revision",), "r4"),
        (("experiments", 0, "arms"), arms(control=5000, treatment=5000)),
    )
    steps["4_occupied_range_moved"] = edited(
        steps["3_arm_weights_changed"],
        (("revision",), "r5"),
        (("layers", 0, "ranges", 0, "start_bps"), 5000),
        (("layers", 0, "ranges", 0, "end_bps"), 9000),
    )
    out: dict[str, Any] = {"0_start": sweep(compile_allocation(start), "checkout", units)}
    previous = compile_allocation(start)
    for name, configuration in steps.items():
        current = compile_allocation(configuration)
        out[name] = {
            "moved": _moved(previous, current, "checkout", units),
            "sweep": sweep(current, "checkout", units),
        }
        previous = current
    return out


# --------------------------------------------------------------------------------------
# Hash draws, read through public decisions
# --------------------------------------------------------------------------------------

DRAW_UNITS = {
    "acct1": "acct:1",
    "acct2": "acct:2",
    "seven": "7",
    "double_o_seven": "007",
    "upper": "A",
    "lower": "a",
    "space": " ",
    "nul": "\x00",
    "composed": "\xe9",
    "decomposed": "e\u0301",
    "astral": "\U0001f600",
    "last_bmp": "\uffff",
    "long": "x" * 100_000,
}


@call("draws.buckets", "each stage's draw for a spread of unit ids, by bisection on a rate")
def draws_buckets() -> Any:
    return {name: attempt(lambda u=unit: buckets("k", u)) for name, unit in DRAW_UNITS.items()}


@call("draws.keys", "the key is hashed with its stage: other keys and other stages draw apart")
def draws_keys() -> Any:
    keys = ("k", "K", "k ", "kk", "\xe9", "e\u0301", "\U00010000", "\ue000", "a\x00b", "x")
    return {key: attempt(lambda key=key: buckets(key, "acct:1")) for key in keys}


@call("draws.framing", "length-prefixed fields: key and unit that concatenate alike draw apart")
def draws_framing() -> Any:
    pairs = {"ab|c": ("ab", "c"), "a|bc": ("a", "bc"), "abc|-": ("abc", "-"), "a|b:c": ("a", "b:c")}
    return {name: attempt(lambda p=pair: buckets(*p)) for name, pair in pairs.items()}


# Unit ids whose first SHA-256 word falls in the rejected tail for the stage and key named,
# found by an offline search over the published frame layout.
RETRY_UNITS = {
    "holdout": ("h", ("u:298270", "u:585072")),
    "layer": ("l", ("u:905317", "u:1657655")),
    "enroll": ("x", ("u:29769", "u:208463")),
    "arm": ("x", ("u:1274102", "u:1620366")),
}


@call("draws.retry", "a rejected first word is redrawn with the next attempt counter, every stage")
def draws_retry() -> Any:
    out: dict[str, Any] = {"enroll:e:1285995": attempt(lambda: bucket("enroll", "e", "1285995"))}
    for stage, (key, units) in RETRY_UNITS.items():
        for unit in units:
            out[f"{stage}:{key}:{unit}"] = attempt(lambda s=stage, k=key, u=unit: bucket(s, k, u))
    return out


@call("draws.population", "600 units through every target of one config: counts and order")
def draws_population() -> Any:
    evaluator = compile_allocation(lab())
    units = users(600)
    out = {target: sweep(evaluator, target, units) for target in LAB_TARGETS}
    for key in ("global", "none"):
        groups = [evaluator.holdout_membership(key, unit)["group"][0] for unit in units]
        out[f"membership:{key}"] = {
            "counts": dict(sorted(Counter(groups).items())),
            "in_order": ["".join(groups[start : start + 100]) for start in range(0, 600, 100)],
        }
    return out


@call("draws.not_hashed", "revision, rates, weights and array order do not move a unit's draws")
def draws_not_hashed() -> Any:
    base = lab()
    reordered = edited(
        base,
        (("revision",), "lab reordered"),
        (("experiments",), list(reversed(base["experiments"]))),
        (("layers",), list(reversed(base["layers"]))),
        (("layers", 0, "ranges"), list(reversed(base["layers"][0]["ranges"]))),
        (("holdouts",), list(reversed(base["holdouts"]))),
        (("holdouts", 0, "targets"), ["solo", "page"]),
    )
    for index in range(4):
        reordered["experiments"][index]["arms"].reverse()
    units = users(300)
    first, second = compile_allocation(base), compile_allocation(reordered)
    return {
        "moved_by_reordering": {
            target: _moved(first, second, target, units) for target in LAB_TARGETS
        },
        "reordered": {target: sweep(second, target, units)["counts"] for target in LAB_TARGETS},
        "decision_fields": {
            name: attempt(lambda u=unit: [second.decide(target, u) for target in LAB_TARGETS])
            for name, unit in PROBES.items()
        },
    }


def _first_between(stage: str, key: str, low: int, high: int) -> tuple[str, int]:
    """The first probe unit whose draw leaves room on both sides, with that draw."""
    for unit in users(50, "edge-"):
        draw = bucket(stage, key, unit)
        if low <= draw <= high:
            return unit, draw
    raise AssertionError("no unit with a draw in range")


@call("threshold.holdout", "held out below the rate: the rate at the draw, and one above it")
def threshold_holdout() -> Any:
    unit, draw = _first_between("holdout", "h", 1, 9998)

    def at(rate: int) -> Any:
        evaluator = compile_allocation(
            config("t", [experiment("e", 10000)], [], [holdout("h", rate, "e")])
        )
        return {
            "membership": evaluator.holdout_membership("h", unit),
            "decide": evaluator.decide("e", unit),
        }

    return {
        "unit": unit,
        "draw": draw,
        **each({f"rate_draw{delta:+d}": lambda d=delta: at(draw + d) for delta in (-1, 0, 1, 2)}),
    }


@call("threshold.enrollment", "enrolled below the rate: the rate at the draw, and one above it")
def threshold_enrollment() -> Any:
    unit, draw = _first_between("enroll", "e", 1, 9998)
    return {
        "unit": unit,
        "draw": draw,
        **each(
            {
                f"rate_draw{delta:+d}": lambda d=delta: compile_allocation(
                    config("t", [experiment("e", draw + d)])
                ).decide("e", unit)
                for delta in (-1, 0, 1, 2)
            }
        ),
    }


@call("threshold.layer_range", "ranges are half-open: start included, end excluded, gaps around")
def threshold_layer_range() -> Any:
    unit, draw = _first_between("layer", "l", 2, 9997)

    def within(*ranges: tuple[int, int]) -> Any:
        experiments = [experiment(f"e{index}", 10000) for index in range(len(ranges))]
        spans = [span(f"e{index}", start, end) for index, (start, end) in enumerate(ranges)]
        return compile_allocation(config("t", experiments, [layer("l", *spans)])).decide("l", unit)

    return {
        "unit": unit,
        "draw": draw,
        **each(
            {
                "ends_at_draw": lambda: within((0, draw)),
                "ends_above_draw": lambda: within((0, draw + 1)),
                "starts_at_draw": lambda: within((draw, 10000)),
                "starts_above_draw": lambda: within((draw + 1, 10000)),
                "one_point_at_draw": lambda: within((draw, draw + 1)),
                "one_point_below": lambda: within((draw - 1, draw)),
                "one_point_above": lambda: within((draw + 1, draw + 2)),
                "adjacent_meet_at_draw": lambda: within((0, draw), (draw, 10000)),
                "adjacent_meet_above_draw": lambda: within((0, draw + 1), (draw + 1, 10000)),
                "gap_between": lambda: within((0, draw - 1), (draw + 1, 10000)),
                "gap_before_first": lambda: within((draw + 1, draw + 2), (draw + 2, 10000)),
                "gap_after_last": lambda: within((0, 1), (1, draw)),
                "whole_layer": lambda: within((0, 10000)),
                "listed_high_range_first": lambda: within((draw, 10000), (0, draw)),
            }
        ),
    }


@call("threshold.arm", "arms laid out by key in cumulative half-open ranges of their weights")
def threshold_arm() -> Any:
    unit, draw = _first_between("arm", "e", 2, 9997)

    def among(*pairs: tuple[str, int]) -> Any:
        return compile_allocation(config("t", [experiment("e", 10000, arms(*pairs))])).decide(
            "e", unit
        )

    return {
        "unit": unit,
        "draw": draw,
        **each(
            {
                "first_ends_at_draw": lambda: among(("a", draw), ("b", 10000 - draw)),
                "first_ends_above_draw": lambda: among(("a", draw + 1), ("b", 9999 - draw)),
                "listed_in_reverse": lambda: among(("b", 10000 - draw), ("a", draw)),
                "one_point_arm_at_draw": lambda: among(("a", draw), ("b", 1), ("c", 9999 - draw)),
                "one_point_arm_below": lambda: among(
                    ("a", draw - 1), ("b", 1), ("c", 10000 - draw)
                ),
                "one_point_arm_above": lambda: among(("a", draw + 1), ("b", 1), ("c", 9998 - draw)),
                "last_arm_one_point": lambda: among(("a", 9999), ("b", 1)),
                "first_arm_one_point": lambda: among(("a", 1), ("b", 9999)),
            }
        ),
    }


@call("arms.order", "arm ranges follow UTF-8 byte order of the keys, not the order listed")
def arms_order() -> Any:
    keys = ("b", "B", "a", "Z", "\xe9", "e\u0301", "\uffff", "\U00010000", " ", "10", "9")
    listed = arms(*((key, 900) for key in keys[:-1]), (keys[-1], 1000))
    shuffled = list(listed)
    random.Random(7).shuffle(shuffled)
    units = users(400)
    out = {}
    for name, arm_list in (("as_listed", listed), ("shuffled", shuffled)):
        evaluator = compile_allocation(config("order", [experiment("e", 10000, arm_list)]))
        decisions = [evaluator.decide("e", unit) for unit in units]
        out[name] = {
            "counts": dict(sorted(Counter(d["arm"] for d in decisions).items())),
            "arm_bps": dict(sorted({d["arm"]: d["arm_bps"] for d in decisions}.items())),
            "first_40": [d["arm"] for d in decisions[:40]],
        }
    # Cumulative ranges in key order, read off as the lowest and highest draw of each arm.
    draws: dict[str, list[int]] = {}
    evaluator = compile_allocation(config("order", [experiment("e", 10000, listed)]))
    for unit in units:
        draws.setdefault(evaluator.decide("e", unit)["arm"], []).append(bucket("arm", "e", unit))
    out["draw_span_by_arm"] = {key: [min(seen), max(seen)] for key, seen in sorted(draws.items())}
    return out


# --------------------------------------------------------------------------------------
# Configuration options and their refusals
# --------------------------------------------------------------------------------------

BPS_VALUES: dict[str, Any] = {
    "0": 0,
    "1": 1,
    "typical_3000": 3000,
    "9999": 9999,
    "10000": 10000,
    "minus_1": -1,
    "10001": 10001,
    "float_3000": 3000.0,
    "float_minus_zero": -0.0,
    "float_1e4": 1e4,
    "float_half": 0.5,
    "float_2999_5": 2999.5,
    "float_10000_5": 10000.5,
    "float_1e300": 1e300,
    "nan": NAN,
    "inf": INF,
    "minus_inf": -INF,
    "true": True,
    "false": False,
    "text": "3000",
    "none": None,
    "decimal": Decimal(3000),
    "fraction": Fraction(3000),
    "numpy_int64": np.int64(3000),
    "numpy_float64": np.float64(3000.0),
    "huge_int": 10**30,
    "list": [3000],
}


@call("config.enrollment_bps", "enrollment rate: each end, just outside, and every value type")
def config_enrollment_bps() -> Any:
    return {
        name: tried(config("r", [experiment("e", value)]), "e")
        for name, value in BPS_VALUES.items()
    }


@call("config.weight_bps", "arm weight: 1 through 9999, zero, totals off by one, value types")
def config_weight_bps() -> Any:
    def two(first: Any, second: Any) -> Any:
        return tried(config("r", [experiment("e", 10000, arms(a=first, b=second))]), "e")

    out = {name: two(value, 5000) for name, value in BPS_VALUES.items()}
    out |= {
        "1_and_9999": two(1, 9999),
        "9999_and_1": two(9999, 1),
        "5000_and_5000": two(5000, 5000),
        "10000_and_0": two(10000, 0),
        "0_and_10000": two(0, 10000),
        "total_9999": two(5000, 4999),
        "total_10001": two(5000, 5001),
        "float_pair": two(2500.0, 7500.0),
        "float_and_int": two(2500.0, 7500),
        "fractional_pair": two(2500.5, 7499.5),
    }
    return out


@call("config.arm_count", "arms: none, one, two, many, and as many as the weights allow")
def config_arm_count() -> Any:
    def count(total: int, weight: int, last: int | None = None) -> Any:
        weights = [weight] * total
        if last is not None:
            weights[-1] = last
        listed = arms(*((f"arm{index:05d}", w) for index, w in enumerate(weights)))
        evaluator = compile_allocation(config("r", [experiment("e", 10000, listed)]))
        return {name: evaluator.decide("e", unit) for name, unit in PROBES.items()}

    return each(
        {
            "0": lambda: count(0, 0),
            "1": lambda: count(1, 10000),
            "2": lambda: count(2, 5000),
            "3": lambda: count(3, 3333, 3334),
            "10": lambda: count(10, 1000),
            "10000_of_one_point": lambda: count(10000, 1),
            "10001_of_one_point": lambda: count(10001, 1),
            "9999_last_takes_two": lambda: count(9999, 1, 2),
        }
    )


@call("config.arms", "arm records: shapes, keys, duplicates and what counts as distinct")
def config_arms() -> Any:
    def with_arms(value: Any) -> Any:
        return tried(config("r", [experiment("e", 10000, value)]), "e")

    return {
        "missing_key": with_arms([{"weight_bps": 5000}, {"key": "b", "weight_bps": 5000}]),
        "missing_weight": with_arms([{"key": "a"}, {"key": "b", "weight_bps": 5000}]),
        "extra_field": with_arms(
            [{"key": "a", "weight_bps": 5000, "name": "A"}, {"key": "b", "weight_bps": 5000}]
        ),
        "arm_is_a_pair": with_arms([("a", 5000), ("b", 5000)]),
        "arm_is_none": with_arms([None, {"key": "b", "weight_bps": 10000}]),
        "arms_is_a_tuple": with_arms(tuple(arms(a=5000, b=5000))),
        "arms_is_a_mapping": with_arms({"a": 5000, "b": 5000}),
        "arms_is_none": tried(
            config("r", [{"key": "e", "enrollment_bps": 10000, "arms": None}]), "e"
        ),
        "duplicate_key": with_arms(arms(("a", 5000), ("a", 5000))),
        "duplicate_key_third": with_arms(arms(("a", 4000), ("b", 3000), ("a", 3000))),
        "keys_differ_by_case": with_arms(arms(("a", 5000), ("A", 5000))),
        "keys_differ_by_normal_form": with_arms(arms(("\xe9", 5000), ("e\u0301", 5000))),
        "keys_differ_by_space": with_arms(arms(("a", 5000), ("a ", 5000))),
        "key_empty": with_arms(arms(("", 5000), ("b", 5000))),
        "key_number": with_arms(arms((1, 5000), ("b", 5000))),
        "key_none": with_arms(arms((None, 5000), ("b", 5000))),
        "key_bytes": with_arms(arms((b"a", 5000), ("b", 5000))),
        "key_lone_surrogate": with_arms(arms(("a\udc00", 5000), ("b", 5000))),
        "key_nul": with_arms(arms(("\x00", 5000), ("b", 5000))),
        "key_space": with_arms(arms((" ", 5000), ("b", 5000))),
        "key_long": with_arms(arms(("a" * 300, 5000), ("b", 5000))),
        "non_text_field_name": with_arms(
            [{"key": "a", "weight_bps": 5000, 1: 2}, {"key": "b", "weight_bps": 5000}]
        ),
    }


@call("config.experiments", "experiment records: shapes, keys, none at all")
def config_experiments() -> Any:
    def with_experiments(value: Any, *targets: Any) -> Any:
        return tried(config("r", value), *targets)

    good = experiment("e", 5000)
    return {
        "none_configured": with_experiments([], "e"),
        "experiments_is_none": with_experiments(None),
        "experiments_is_a_tuple": tried(
            {"protocol": 1, "revision": "r", "experiments": (good,), "layers": []}
        ),
        "experiments_is_a_mapping": with_experiments({"e": good}),
        "experiment_is_none": with_experiments([None]),
        "experiment_is_text": with_experiments(["e"]),
        "missing_key": with_experiments([edited(good, (("key",), DROP))]),
        "missing_enrollment": with_experiments([edited(good, (("enrollment_bps",), DROP))]),
        "missing_arms": with_experiments([edited(good, (("arms",), DROP))]),
        "extra_field": with_experiments([edited(good, (("name",), "E"))]),
        "duplicate_key": with_experiments([good, experiment("e", 100)]),
        "keys_differ_by_case": with_experiments([good, experiment("E", 100)], "e", "E"),
        "key_empty": with_experiments([experiment("", 5000)]),
        "key_number": with_experiments([experiment(7, 5000)]),
        "key_none": with_experiments([experiment(None, 5000)]),
        "key_lone_surrogate": with_experiments([experiment("\udfff", 5000)]),
        "key_space": with_experiments([experiment(" ", 5000)], " "),
        "key_nul": with_experiments([experiment("\x00", 5000)], "\x00"),
        "second_experiment_wrong": with_experiments([good, experiment("f", 10001)]),
    }


@call("config.layers", "layers and ranges: shapes, bounds, overlap, membership in one range only")
def config_layers() -> Any:
    experiments = [experiment("e", 10000), experiment("f", 10000), experiment("g", 10000)]

    def with_layers(value: Any, *targets: Any) -> Any:
        return tried(config("r", experiments, value), *targets)

    def with_ranges(*ranges: Any) -> Any:
        return with_layers([layer("l", *ranges)], "l")

    return {
        "no_layers": with_layers([], "e", "f", "g"),
        "layers_is_none": with_layers(None),
        "layers_is_a_mapping": with_layers({"l": []}),
        "layer_is_text": with_layers(["l"]),
        "layer_missing_key": with_layers([{"ranges": []}]),
        "layer_missing_ranges": with_layers([{"key": "l"}]),
        "layer_extra_field": with_layers([{"key": "l", "ranges": [], "name": "L"}]),
        "layer_key_empty": with_layers([layer("")]),
        "layer_key_number": with_layers([layer(3)]),
        "layer_key_lone_surrogate": with_layers([layer("\ud800")]),
        "layer_key_is_an_experiment": with_layers([layer("e")]),
        "layer_key_is_a_layered_experiment": with_layers([layer("e", span("e", 0, 5000))]),
        "duplicate_layer_key": with_layers([layer("l"), layer("l")]),
        "empty_layer": with_layers([layer("l")], "l", "e"),
        "ranges_is_none": with_layers([{"key": "l", "ranges": None}]),
        "range_is_a_triple": with_ranges(("e", 0, 5000)),
        "range_missing_experiment": with_ranges({"start_bps": 0, "end_bps": 5000}),
        "range_missing_start": with_ranges({"experiment": "e", "end_bps": 5000}),
        "range_missing_end": with_ranges({"experiment": "e", "start_bps": 0}),
        "range_extra_field": with_ranges({**span("e", 0, 5000), "weight": 1}),
        "range_experiment_number": with_ranges(span(1, 0, 5000)),
        "range_experiment_unknown": with_ranges(span("z", 0, 5000)),
        "range_experiment_is_the_layer": with_ranges(span("l", 0, 5000)),
        "whole": with_ranges(span("e", 0, 10000)),
        "one_point_low": with_ranges(span("e", 0, 1)),
        "one_point_high": with_ranges(span("e", 9999, 10000)),
        "start_equals_end": with_ranges(span("e", 5000, 5000)),
        "start_equals_end_at_zero": with_ranges(span("e", 0, 0)),
        "reversed": with_ranges(span("e", 5000, 4999)),
        "start_minus_1": with_ranges(span("e", -1, 5000)),
        "end_10001": with_ranges(span("e", 0, 10001)),
        "start_10000": with_ranges(span("e", 10000, 10000)),
        "float_bounds": with_ranges(span("e", 0.0, 10000.0)),
        "fractional_start": with_ranges(span("e", 0.5, 5000)),
        "text_end": with_ranges(span("e", 0, "5000")),
        "bool_start": with_ranges(span("e", False, 5000)),
        "none_end": with_ranges(span("e", 0, None)),
        "adjacent": with_ranges(span("e", 0, 5000), span("f", 5000, 10000)),
        "overlap_by_one": with_ranges(span("e", 0, 5001), span("f", 5000, 10000)),
        "overlap_listed_high_first": with_ranges(span("f", 5000, 10000), span("e", 0, 5001)),
        "nested": with_ranges(span("e", 0, 10000), span("f", 4000, 6000)),
        "same_start": with_ranges(span("e", 0, 100), span("f", 0, 200)),
        "three_with_gaps": with_ranges(
            span("g", 8000, 9000), span("e", 1000, 2000), span("f", 4000, 6000)
        ),
        "experiment_twice_in_layer": with_ranges(span("e", 0, 100), span("e", 200, 300)),
        "experiment_in_two_layers": with_layers(
            [layer("l", span("e", 0, 100)), layer("m", span("e", 200, 300))]
        ),
        "two_layers_overlapping_ranges": with_layers(
            [layer("l", span("e", 0, 6000)), layer("m", span("f", 4000, 10000))], "l", "m", "g"
        ),
        "second_layer_wrong": with_layers([layer("l"), layer("m", span("e", 3, 2))]),
    }


@call("config.holdouts", "holdouts: omitted or empty, each rate, scopes and key collisions")
def config_holdouts() -> Any:
    experiments = [experiment("e", 10000), experiment("f", 10000), experiment("g", 10000)]
    layers = [layer("l", span("g", 0, 10000)), layer("m")]

    def with_holdouts(value: Any, *targets: Any, keys: tuple[Any, ...] = ()) -> Any:
        return tried(config("r", experiments, layers, value), *targets, holdouts=keys)

    def with_rate(value: Any) -> Any:
        return with_holdouts([holdout("h", value, "e")], "e", keys=("h",))

    out = {f"rate_{name}": with_rate(value) for name, value in BPS_VALUES.items()}
    out |= {
        "omitted": tried(config("r", experiments, layers), "e", "l", holdouts=("h",)),
        "empty_list": with_holdouts([], "e", "l", keys=("h",)),
        "none": tried({**config("r", experiments, layers), "holdouts": None}),
        "holdouts_is_a_mapping": with_holdouts({"h": 1000}),
        "holdout_is_text": with_holdouts(["h"]),
        "missing_key": with_holdouts([{"held_out_bps": 1000, "targets": ["e"]}]),
        "missing_rate": with_holdouts([{"key": "h", "targets": ["e"]}]),
        "missing_targets": with_holdouts([{"key": "h", "held_out_bps": 1000}]),
        "extra_field": with_holdouts([{**holdout("h", 1000, "e"), "name": "H"}]),
        "key_empty": with_holdouts([holdout("", 1000, "e")]),
        "key_number": with_holdouts([holdout(1, 1000, "e")]),
        "key_lone_surrogate": with_holdouts([holdout("\udc00", 1000, "e")]),
        "key_is_a_layer": with_holdouts([holdout("l", 1000, "e")]),
        "key_is_a_standalone_experiment": with_holdouts([holdout("f", 1000, "e")]),
        "key_is_its_own_target": with_holdouts([holdout("e", 1000, "e")]),
        "key_is_a_layered_experiment": with_holdouts(
            [holdout("g", 1000, "e")], "e", "g", keys=("g",)
        ),
        "duplicate_key": with_holdouts([holdout("h", 1000, "e"), holdout("h", 1000, "f")]),
        "targets_empty": with_holdouts([holdout("h", 1000)]),
        "targets_is_text": with_holdouts([{"key": "h", "held_out_bps": 1000, "targets": "e"}]),
        "targets_is_a_tuple": with_holdouts(
            [{"key": "h", "held_out_bps": 1000, "targets": ("e",)}]
        ),
        "target_number": with_holdouts([holdout("h", 1000, 5)]),
        "target_unknown": with_holdouts([holdout("h", 1000, "z")]),
        "target_is_a_layered_experiment": with_holdouts([holdout("h", 1000, "g")]),
        "target_is_a_holdout": with_holdouts([holdout("h", 1000, "h")]),
        "target_twice": with_holdouts([holdout("h", 1000, "e", "e")]),
        "target_in_two_holdouts": with_holdouts([holdout("h", 1000, "e"), holdout("i", 1000, "e")]),
        "layer_and_standalone": with_holdouts(
            [holdout("h", 5000, "l", "e")], "l", "e", "f", "m", keys=("h",)
        ),
        "two_holdouts": with_holdouts(
            [holdout("h", 5000, "l", "e"), holdout("i", 5000, "f", "m")],
            "l",
            "e",
            "f",
            "m",
            keys=("h", "i"),
        ),
        "second_holdout_wrong": with_holdouts([holdout("h", 1000, "e"), holdout("i", -1, "f")]),
    }
    return out


@call("config.root", "the root object: its type, protocol, revision, missing and extra fields")
def config_root() -> Any:
    good = config("r", [experiment("e", 5000)])

    class Text(str):
        __slots__ = ()

    class Record(dict):
        pass

    def root(*edits: Any) -> Any:
        return tried(edited(good, *edits), "e")

    return {
        "minimal": root(),
        "none": tried(None),
        "list": tried([good]),
        "json_text": tried(json.dumps(good)),
        "json_round_trip": tried(json.loads(json.dumps(good)), "e"),
        "tuple_of_items": tried(tuple(good.items())),
        "ordered_dict": tried(OrderedDict(good)),
        "dict_subclass": tried(Record(good)),
        "mapping_proxy": tried(MappingProxyType(good)),
        "empty_object": tried({}),
        "protocol_missing": root((("protocol",), DROP)),
        "protocol_float_1": root((("protocol",), 1.0)),
        "protocol_0": root((("protocol",), 0)),
        "protocol_2": root((("protocol",), 2)),
        "protocol_true": root((("protocol",), True)),
        "protocol_text": root((("protocol",), "1")),
        "protocol_none": root((("protocol",), None)),
        "revision_missing": root((("revision",), DROP)),
        "revision_space": root((("revision",), " ")),
        "revision_nul": root((("revision",), "\x00")),
        "revision_long": root((("revision",), "r" * 10_000)),
        "revision_astral": root((("revision",), "\U0001f600")),
        "revision_empty": root((("revision",), "")),
        "revision_number": root((("revision",), 7)),
        "revision_bytes": root((("revision",), b"r")),
        "revision_text_subclass": root((("revision",), Text("r"))),
        "revision_lone_surrogate": root((("revision",), "r\ud83d")),
        "experiments_missing": root((("experiments",), DROP)),
        "layers_missing": root((("layers",), DROP)),
        "extra_field": root((("comment",), "x")),
        "non_text_field_name": root(((1,), "x")),
        "holdouts_present_and_empty": root((("holdouts",), [])),
    }


@call("config.first_refusal", "several faults in one config: the one that is reported")
def config_first_refusal() -> Any:
    def wrong(*edits: Any) -> Any:
        return tried(edited(lab(), *edits))

    return {
        "protocol_and_revision": wrong((("protocol",), 2), (("revision",), "")),
        "revision_and_experiment": wrong(
            (("revision",), ""), (("experiments", 0, "enrollment_bps"), -1)
        ),
        "extra_root_field_and_protocol": wrong((("extra",), 1), (("protocol",), 2)),
        "missing_layers_and_protocol": wrong((("layers",), DROP), (("protocol",), 2)),
        "experiment_and_layer": wrong((("experiments", 3, "key"), ""), (("layers", 0, "key"), "")),
        "layer_and_holdout": wrong((("layers", 1, "key"), ""), (("holdouts", 0, "key"), "")),
        "enrollment_and_arms": wrong(
            (("experiments", 0, "enrollment_bps"), -1), (("experiments", 0, "arms"), [])
        ),
        "arm_weight_and_total": wrong(
            (("experiments", 0, "arms", 0, "weight_bps"), 0),
            (("experiments", 0, "arms", 1, "weight_bps"), 1),
        ),
        "duplicate_arm_and_weight": wrong(
            (("experiments", 0, "arms", 1, "key"), "control"),
            (("experiments", 0, "arms", 1, "weight_bps"), 0),
        ),
        "range_bounds_and_order": wrong(
            (("layers", 0, "ranges", 0, "start_bps"), 9000),
            (("layers", 0, "ranges", 0, "end_bps"), 10001),
        ),
        "holdout_rate_and_targets": wrong(
            (("holdouts", 0, "held_out_bps"), -1), (("holdouts", 0, "targets"), [])
        ),
        "holdout_targets_and_rate": wrong(
            (("holdouts", 0, "targets"), ["missing"]), (("holdouts", 0, "held_out_bps"), -1)
        ),
    }


# --------------------------------------------------------------------------------------
# Targets, unit ids, the evaluator object and its records
# --------------------------------------------------------------------------------------


class _Text(str):
    __slots__ = ()


BAD_TEXT: dict[str, Any] = {
    "empty": "",
    "number": 123,
    "float": 1.5,
    "none": None,
    "true": True,
    "bytes": b"acct:1",
    "list": ["acct:1"],
    "tuple": ("acct:1",),
    "text_subclass": _Text("acct:1"),
    "lone_high_surrogate": "\ud800",
    "lone_low_surrogate": "pii-\udfff",
    "surrogate_pair_as_two": "\ud83d\ude00",
}


@call("target.refusals", "decide and holdout_membership on a key that is not theirs to take")
def target_refusals() -> Any:
    evaluator = compile_allocation(lab())
    out = {
        f"decide_{name}": attempt(lambda v=value: evaluator.decide(v, "acct:1"))
        for name, value in BAD_TEXT.items()
    }
    out |= {
        f"membership_{name}": attempt(lambda v=value: evaluator.holdout_membership(v, "acct:1"))
        for name, value in BAD_TEXT.items()
    }
    out |= each(
        {
            "decide_unknown": lambda: evaluator.decide("missing", "acct:1"),
            "decide_layered_experiment": lambda: evaluator.decide("left", "acct:1"),
            "decide_holdout_key": lambda: evaluator.decide("global", "acct:1"),
            "decide_other_case": lambda: evaluator.decide("Page", "acct:1"),
            "decide_padded": lambda: evaluator.decide("page ", "acct:1"),
            "membership_unknown": lambda: evaluator.holdout_membership("missing", "acct:1"),
            "membership_layer_key": lambda: evaluator.holdout_membership("page", "acct:1"),
            "membership_experiment_key": lambda: evaluator.holdout_membership("solo", "acct:1"),
            "membership_other_case": lambda: evaluator.holdout_membership("Global", "acct:1"),
        }
    )
    return out


@call("unit.refusals", "unit ids that are not nonempty strings of Unicode scalar values")
def unit_refusals() -> Any:
    evaluator = compile_allocation(lab())
    out = {
        f"decide_{name}": attempt(lambda v=value: evaluator.decide("free", v))
        for name, value in BAD_TEXT.items()
    }
    out |= {
        f"membership_{name}": attempt(lambda v=value: evaluator.holdout_membership("global", v))
        for name, value in BAD_TEXT.items()
    }
    # Held out, in a gap or in an empty layer, the unit id is still checked first.
    out |= each(
        {
            "decide_empty_layer": lambda: evaluator.decide("void", ""),
            "decide_covered_layer": lambda: evaluator.decide("page", None),
            "decide_covered_standalone": lambda: evaluator.decide("solo", 0),
        }
    )
    return out


@call("unit.accepted", "unit ids taken exactly as given: case, spaces, NUL, forms, length")
def unit_accepted() -> Any:
    evaluator = compile_allocation(lab())
    return {
        name: {
            target: attempt(lambda u=unit, t=target: token(evaluator.decide(t, u)))
            for target in LAB_TARGETS
        }
        | {"global": attempt(lambda u=unit: evaluator.holdout_membership("global", u)["group"])}
        for name, unit in DRAW_UNITS.items()
    }


@call("refusal.order", "a wrong target and a wrong unit id together: which is reported")
def refusal_order() -> Any:
    evaluator = compile_allocation(lab())
    return each(
        {
            "decide_bad_target_bad_unit": lambda: evaluator.decide(None, None),
            "decide_unknown_target_bad_unit": lambda: evaluator.decide("missing", ""),
            "decide_layered_experiment_bad_unit": lambda: evaluator.decide("left", ""),
            "membership_bad_key_bad_unit": lambda: evaluator.holdout_membership(1, 2),
            "membership_unknown_key_bad_unit": lambda: evaluator.holdout_membership("page", ""),
        }
    )


def _refusal(thunk: Callable[[], Any]) -> InvalidRequestError:
    try:
        thunk()
    except InvalidRequestError as error:
        return error
    raise AssertionError("not refused")


def _transported(error: InvalidRequestError, secret: str | None = None) -> dict[str, Any]:
    """A refusal as raised, deep-copied and pickled, and whether its context can be edited."""

    def set_context() -> str:
        error.context["field"] = "other"  # type: ignore[index]
        return "edited"

    copies = {
        "raised": error,
        "deepcopy": copy.deepcopy(error),
        "pickle": pickle.loads(pickle.dumps(error)),
    }
    out: dict[str, Any] = {
        name: {
            "refusal": raised(each_error),
            "is_value_error": isinstance(each_error, ValueError),
            "has_text": bool(str(each_error)),
            "no_cause": each_error.__cause__ is None and each_error.__context__ is None,
        }
        for name, each_error in copies.items()
    }
    out["edit_context"] = attempt(set_context)
    if secret is not None:
        out["text_names_the_unit"] = secret in str(error)
        out["pickle_names_the_unit"] = secret.encode() in pickle.dumps(error)
    return out


@call("refusal.transport", "each refusal code survives pickle and deepcopy; context is read-only")
def refusal_transport() -> Any:
    evaluator = compile_allocation(lab())
    owner = owner_arms()
    return each(
        {
            "invalid_config": lambda: _transported(_refusal(lambda: compile_allocation({}))),
            "invalid_target": lambda: _transported(
                _refusal(lambda: evaluator.decide("private-target", "acct:1")), "private-target"
            ),
            "invalid_unit": lambda: _transported(
                _refusal(lambda: evaluator.decide("free", "private-unit-\ud800")), "private-unit-"
            ),
            "invalid_unit_membership": lambda: _transported(
                _refusal(lambda: evaluator.holdout_membership("global", "private-unit-\ud800")),
                "private-unit-",
            ),
            "invalid_goal": lambda: _transported(_refusal(lambda: bandit_weights(owner))),
            "invalid_results": lambda: _transported(
                _refusal(lambda: bandit_weights({"only": owner["haiku"]}, minimize="cost"))
            ),
        }
    )


@call(
    "evaluator.snapshot", "edits to the config or to a returned record do not reach the evaluator"
)
def evaluator_snapshot() -> Any:
    configuration = program()
    evaluator = compile_allocation(configuration)
    first = evaluator.decide("checkout", "acct:1")
    membership = evaluator.holdout_membership("shopping", "acct:1")
    out: dict[str, Any] = {"before": copy.deepcopy(first), "membership_before": dict(membership)}
    out["records_are_plain_dicts"] = [type(first) is dict, type(first["membership"]) is dict]
    out["membership_shared_with_decision"] = membership is first["membership"]
    membership["group_bps"] = 0
    first["membership"]["revision"] = "edited-output"
    first["arm"] = None
    configuration["revision"] = "new-snapshot"
    configuration["experiments"][0]["arms"][0]["weight_bps"] = 4000
    configuration["experiments"][0]["arms"][1]["weight_bps"] = 6000
    configuration["experiments"][0]["enrollment_bps"] = 0
    configuration["layers"][0]["ranges"][0]["start_bps"] = 9000
    configuration["holdouts"][0]["held_out_bps"] = 10000
    configuration["holdouts"][0]["targets"][:] = ["checkout"]
    configuration["experiments"].clear()
    out["after_edits"] = evaluator.decide("checkout", "acct:1")
    out["membership_after_edits"] = evaluator.holdout_membership("shopping", "acct:1")
    out["search_after_edits"] = evaluator.decide("search", "acct:1")
    out["repeat_is_equal"] = evaluator.decide("checkout", "acct:1") == out["before"]
    return out


@call("evaluator.object", "the evaluator as a Python object: construction, equality, copying")
def evaluator_object() -> Any:
    evaluator = compile_allocation(lab())
    return each(
        {
            "repr": lambda: repr(evaluator),
            "type_name": lambda: type(evaluator).__name__,
            "is_public_class": lambda: isinstance(evaluator, AllocationEvaluator),
            "equal_to_same_config": lambda: evaluator == compile_allocation(lab()),
            "equal_to_other_revision": lambda: (
                evaluator == compile_allocation(edited(lab(), (("revision",), "other")))
            ),
            "hash": lambda: hash(evaluator),
            "pickle": lambda: pickle.loads(pickle.dumps(evaluator)).decide("free", "acct:1"),
            "deepcopy": lambda: copy.deepcopy(evaluator).decide("free", "acct:1"),
            "copy": lambda: copy.copy(evaluator).decide("free", "acct:1"),
            "set_attribute": lambda: setattr(evaluator, "revision", "x"),
            "construct_without_arguments": lambda: AllocationEvaluator(),  # type: ignore[call-arg]
            "construct_from_a_config": lambda: AllocationEvaluator(lab()).decide("free", "acct:1"),  # type: ignore[arg-type]
            "keywords": lambda: evaluator.decide(target="free", unit_id="acct:1"),
            "membership_keywords": lambda: evaluator.holdout_membership(
                holdout_key="global", unit_id="acct:1"
            ),
            "decide_without_unit": lambda: evaluator.decide("free"),  # type: ignore[call-arg]
            "compile_keyword": lambda: compile_allocation(config=lab()).decide("free", "acct:1"),
            "compile_without_arguments": lambda: compile_allocation(),  # type: ignore[call-arg]
        }
    )


@call("records.fields", "the fields of Decision, Membership and BanditWeights, and of live records")
def records_fields() -> Any:
    evaluator = compile_allocation(lab())
    statuses: dict[str, Any] = {}
    for unit in users(400):
        for target in LAB_TARGETS:
            decision = evaluator.decide(target, unit)
            group = None if decision["membership"] is None else decision["membership"]["group"]
            statuses.setdefault(f"{decision['status']}|membership={group}", decision)
    return {
        "Decision": sorted(Decision.__required_keys__),
        "Decision_optional": sorted(Decision.__optional_keys__),
        "Membership": sorted(Membership.__required_keys__),
        "BanditWeights": sorted(BanditWeights.__required_keys__),
        "public_names": sorted(assignment_api.__all__),
        "decision_key_order": list(evaluator.decide("free", "acct:1")),
        "membership_key_order": list(evaluator.holdout_membership("global", "acct:1")),
        "bandit_key_order": list(bandit_weights(owner_arms(), **CLEAN_90)),
        "one_decision_of_each_kind": dict(sorted(statuses.items())),
    }


@call("sequence.archive_replay", "archive each revision as JSON, replay it, and replay it edited")
def sequence_archive_replay() -> Any:
    units = users(120)
    archive: dict[str, str] = {}
    saved: list[dict[str, Any]] = []
    revisions = {
        "r1": program(),
        "r2": program_ramped(),
        "r3": edited(program_ramped(), (("revision",), "r3"), (("holdouts", 0, "held_out_bps"), 0)),
    }
    out: dict[str, Any] = {}
    # Three revisions in turn; each decides its own forty units and is archived as JSON text.
    for step, (name, configuration) in enumerate(revisions.items()):
        archive[name] = json.dumps(configuration, ensure_ascii=False)
        evaluator = compile_allocation(configuration)
        mine = units[step * 40 : step * 40 + 40]
        decisions = [evaluator.decide("checkout", unit) for unit in mine]
        saved += [
            {"unit": unit, "archive": name, "decision": d}
            for unit, d in zip(mine, decisions, strict=True)
        ]
        out[f"step_{step + 1}_{name}"] = {
            "revision": decisions[0]["revision"],
            "decided": dict(sorted(Counter(token(d) for d in decisions).items())),
            "carried": {"archives": len(archive), "saved_decisions": len(saved)},
        }
    replayed = {name: compile_allocation(json.loads(text)) for name, text in archive.items()}
    out["replay_reproduces"] = all(
        replayed[row["archive"]].decide("checkout", row["unit"]) == row["decision"] for row in saved
    )
    # The wrong archive, an edited archive and JSON text in place of the decoded object.
    latest = replayed["r3"]
    out["replayed_on_latest_archive"] = dict(
        sorted(
            Counter(
                "same"
                if latest.decide("checkout", row["unit"]) == row["decision"]
                else "differs in "
                + ",".join(
                    field
                    for field, value in latest.decide("checkout", row["unit"]).items()
                    if value != row["decision"][field]
                )
                for row in saved
            ).items()
        )
    )
    edited_text = archive["r1"].replace('"held_out_bps": 1000', '"held_out_bps": 9000')
    stale = compile_allocation(json.loads(edited_text))
    out["replayed_on_edited_archive"] = dict(
        sorted(
            Counter(
                f"{token(row['decision'])} -> {token(stale.decide('checkout', row['unit']))}"
                for row in saved[:40]
            ).items()
        )
    )
    out["json_text_not_decoded"] = attempt(lambda: compile_allocation(archive["r1"]))
    out["truncated_archive"] = attempt(
        lambda: compile_allocation({**json.loads(archive["r1"]), "layers": None})
    )
    return out


# --------------------------------------------------------------------------------------
# Bandit inputs
# --------------------------------------------------------------------------------------


def number(n: Any, mean: Any, sd: Any = None) -> dict[str, Any]:
    """A number per unit, summarised."""
    return {"n": n, "mean": mean, "sd": sd}


def rate(n: Any, successes: Any) -> dict[str, Any]:
    """Yes or no per unit, summarised."""
    return {"n": n, "successes": successes}


def arms_of(**metrics: list[Any]) -> dict[str, dict[str, Any]]:
    """``arms_of(cost=[x, y], clean=[p, q])`` is arms ``a`` and ``b`` with those summaries."""
    count = len(next(iter(metrics.values())))
    return {
        "abcdefghij"[index]: {name: dict(values[index]) for name, values in metrics.items()}
        for index in range(count)
    }


CLEAN_90: dict[str, Any] = {"minimize": "cost", "require": {"clean": {"at_least": 0.90}}}


def owner_arms(**changes: Any) -> dict[str, dict[str, Any]]:
    """The first example of the bandit guide; ``haiku__cost__n=3`` replaces one field."""
    out = {
        "haiku": {"cost": number(80, 0.23, 0.20), "clean": rate(80, 75)},
        "opus": {"cost": number(33, 8.93, 9.50), "clean": rate(33, 33)},
    }
    for path, value in changes.items():
        key, metric, field = path.split("__")
        if value is DROP:
            del out[key][metric][field]
        else:
            out[key][metric][field] = value
    return out


def bandit_config(update: Mapping[str, Any], key: str = "impl_model") -> dict[str, Any]:
    """The guide's way to serve an update: one fully enrolled standalone experiment."""
    return {
        "protocol": 1,
        "revision": update["revision"],
        "layers": [],
        "experiments": [{"key": key, "enrollment_bps": 10_000, "arms": update["arms"]}],
    }


def weighed(arm_results: Any, **goal: Any) -> Any:
    """One ``bandit_weights`` call as a sub-result."""
    return attempt(lambda: bandit_weights(arm_results, **goal))


# --------------------------------------------------------------------------------------
# Guide: steer traffic with a bandit
# --------------------------------------------------------------------------------------


@call("guide.bandit.first_example", "compute weights and assign: the guide's first block")
def guide_bandit_first_example() -> Any:
    update = bandit_weights(
        {
            "haiku": {
                "cost": {"n": 80, "mean": 0.23, "sd": 0.20},
                "clean": {"n": 80, "successes": 75},
            },
            "opus": {
                "cost": {"n": 33, "mean": 8.93, "sd": 9.50},
                "clean": {"n": 33, "successes": 33},
            },
        },
        minimize="cost",
        require={"clean": {"at_least": 0.90}},
    )
    evaluator = compile_allocation(bandit_config(update))
    return {"update": update, "decision": evaluator.decide("impl_model", "task-118")}


def guide_units() -> pd.DataFrame:
    """The one-row-per-unit table of the guide's second block."""
    return pd.DataFrame(
        {
            "unit": ["task-1", "task-2", "task-3", "task-4", "task-5"],
            "arm": ["haiku", "haiku", "haiku", "opus", "opus"],
            "cost": [0.21, 0.30, 0.18, 9.40, 7.10],
            "clean": [True, True, None, True, None],
        }
    )


def pandas_summaries(units: pd.DataFrame, declared: tuple[str, ...]) -> dict[str, Any]:
    """The guide's own summary code: NumPy scalars from pandas, ``None`` below two results."""

    def as_number(values: pd.Series) -> dict[str, Any]:
        values = values.dropna()
        return {
            "n": len(values),
            "mean": values.mean() if len(values) else 0.0,
            "sd": values.std() if len(values) > 1 else None,
        }

    def yes_no(values: pd.Series) -> dict[str, Any]:
        values = values.dropna()
        return {"n": len(values), "successes": int(values.sum())}

    results = {}
    for arm in declared:
        rows = units[units["arm"] == arm]
        results[arm] = {"cost": as_number(rows["cost"]), "clean": yes_no(rows["clean"])}
    return results


@call("guide.bandit.summaries", "summaries built from a pandas table; a declared arm with no rows")
def guide_bandit_summaries() -> Any:
    declared = ("haiku", "opus", "sonnet")
    results = pandas_summaries(guide_units(), declared)
    update = bandit_weights(results, minimize="cost", require={"clean": {"at_least": 0.90}})
    grouped = pandas_summaries(guide_units(), ("haiku", "opus"))
    return {
        "update": update,
        "shares": {arm["key"]: arm["weight_bps"] for arm in update["arms"]},
        "summary_value_types": sorted(
            {
                type(value).__name__
                for arm in results.values()
                for m in arm.values()
                for value in m.values()
            }
        ),
        "undeclared_arm_left_out": weighed(
            grouped, minimize="cost", require={"clean": {"at_least": 0.90}}
        ),
    }


def bandit_loop(
    truth: Mapping[str, Mapping[str, float]],
    goal: Mapping[str, Any],
    *,
    seed: int,
    units: int,
    batch: int,
    delay: int = 0,
) -> dict[str, Any]:
    """Weights, decisions and results in turn; every step's output and what it carries on.

    Each unit's results come from seeded draws and are counted ``delay`` units later.
    """
    rng = random.Random(seed)
    results = {
        arm: {
            metric: rate(0, 0) if kind == "rate" else {"n": 0, "sum": 0.0, "squares": 0.0}
            for metric, (kind, *_) in metrics.items()
        }
        for arm, metrics in truth.items()
    }

    def summaries() -> dict[str, Any]:
        out: dict[str, Any] = {}
        for arm, metrics in results.items():
            out[arm] = {}
            for metric, tally in metrics.items():
                if "successes" in tally:
                    out[arm][metric] = dict(tally)
                    continue
                n = tally["n"]
                mean = tally["sum"] / n if n else 0.0
                spread = (tally["squares"] - n * mean * mean) / (n - 1) if n > 1 else None
                sd = None if spread is None else max(spread, 0.0) ** 0.5
                out[arm][metric] = number(n, mean, sd)
        return out

    pending: list[tuple[str, dict[str, float]]] = []
    steps: dict[str, Any] = {}
    saved: list[dict[str, Any]] = []
    for start in range(0, units, batch):
        given = summaries()
        update = bandit_weights(given, **goal)
        evaluator = compile_allocation(bandit_config(update))
        decided = []
        for task in range(start, start + batch):
            unit_id = f"task-{task}"
            decision = evaluator.decide("impl_model", unit_id)
            arm = decision["arm"]
            saved.append(
                {
                    "unit": unit_id,
                    "arm": arm,
                    "arm_bps": decision["arm_bps"],
                    "revision": decision["revision"],
                }
            )
            decided.append(arm)
            outcome = {}
            for metric, (kind, *parameters) in truth[arm].items():
                if kind == "rate":
                    outcome[metric] = float(rng.random() < parameters[0])
                else:
                    outcome[metric] = round(rng.gauss(*parameters), 6)
            pending.append((arm, outcome))
            while len(pending) > delay:
                seen_arm, seen = pending.pop(0)
                for metric, value in seen.items():
                    tally = results[seen_arm][metric]
                    tally["n"] += 1
                    if "successes" in tally:
                        tally["successes"] += int(value)
                    else:
                        tally["sum"] += value
                        tally["squares"] += value * value
        steps[f"after_{start:03d}_units"] = {
            "results_given": given,
            "update": update,
            "decided": decided,
            "results_pending": len(pending),
        }
    return {"steps": steps, "last_saved": saved[-1], "saved": len(saved)}


@call("guide.bandit.update_loop", "update as results arrive: six rounds of five units, seed 0")
def guide_bandit_update_loop() -> Any:
    # As written in the guide, whose one metric is yes or no and is learned at once.
    clean_rate = {"haiku": 0.80, "opus": 0.95}
    rng = random.Random(0)
    results = {arm: {"clean": {"n": 0, "successes": 0}} for arm in clean_rate}
    saved = []
    rounds: dict[str, Any] = {}
    for start in range(0, 30, 5):
        given = copy.deepcopy(results)
        update = bandit_weights(results, maximize="clean")
        evaluator = compile_allocation(bandit_config(update))
        for task in range(start, start + 5):
            unit_id = f"task-{task}"
            decision = evaluator.decide("impl_model", unit_id)
            saved.append(
                {
                    "unit": unit_id,
                    "arm": decision["arm"],
                    "arm_bps": decision["arm_bps"],
                    "revision": decision["revision"],
                }
            )
            clean = results[decision["arm"]]["clean"]
            clean["n"] += 1
            clean["successes"] += rng.random() < clean_rate[decision["arm"]]
        rounds[f"after_{start:02d}_units"] = {
            "results_given": given,
            "update": update,
            "shares": {arm["key"]: arm["weight_bps"] for arm in update["arms"]},
            "decided": [row["arm"] for row in saved[start:]],
            "results_carried": copy.deepcopy(results),
        }
    return {"rounds": rounds, "last_saved": saved[-1], "saved": saved}


@call("sequence.bandit_with_bar", "three arms, a bar, late results: 12 rounds of 10 units")
def sequence_bandit_with_bar() -> Any:
    truth = {
        "haiku": {"cost": ("number", 0.23, 0.20), "clean": ("rate", 0.86)},
        "opus": {"cost": ("number", 8.93, 3.0), "clean": ("rate", 0.97)},
        "sonnet": {"cost": ("number", 2.5, 1.0), "clean": ("rate", 0.93)},
    }
    return bandit_loop(truth, CLEAN_90, seed=11, units=120, batch=10, delay=3)


@call("sequence.bandit_number_goal", "two arms on a number metric alone: 8 rounds of 4, late by 2")
def sequence_bandit_number_goal() -> Any:
    truth = {"new": {"minutes": ("number", 9.0, 3.0)}, "old": {"minutes": ("number", 10.0, 3.0)}}
    return bandit_loop(truth, {"minimize": "minutes"}, seed=5, units=32, batch=4, delay=2)


@call("guide.bandit.share_table", "how the share follows the evidence: the six rows of the table")
def guide_bandit_share_table() -> Any:
    out = {}
    for successes, n in ((5, 5), (9, 10), (27, 30), (17, 20), (16, 20), (14, 20)):
        row = bandit_weights(
            {
                "cheap": {"cost": number(n, 0.23, 0.20), "clean": rate(n, successes)},
                "expensive": {"cost": number(10, 8.93, 9.50), "clean": rate(10, 10)},
            },
            minimize="cost",
            require={"clean": {"at_least": 0.90}},
        )
        out[f"{successes}_of_{n}"] = {
            "update": row,
            "chance_percent": round(100 * row["chance_clears_bar"]["cheap"]),
            "share_percent": (row["arms"][0]["weight_bps"] + 50) // 100,
        }
    return out


@call("guide.bandit.ten_results", "an arm borrows from the others below ten results: 9 against 10")
def guide_bandit_ten_results() -> Any:
    return {
        f"mini_n_{n}": weighed(
            {
                "haiku": {"cost": number(80, 0.23, 0.20)},
                "mini": {"cost": number(n, 0.10, 0.08)},
                "opus": {"cost": number(33, 8.93, 9.5)},
            },
            minimize="cost",
        )
        for n in (2, 8, 9, 10, 11, 40)
    }


@call("guide.bandit.refusal", "the guide's refusal: a bar on the goal's own metric")
def guide_bandit_refusal() -> Any:
    results = {
        "haiku": {"clean": {"n": 80, "successes": 75}},
        "opus": {"clean": {"n": 33, "successes": 33}},
    }
    return bandit_weights(results, maximize="clean", require={"clean": {"at_least": 0.90}})


@call("guide.bandit.goal_table", "set the goal: smaller or larger, a bar or none, either side")
def guide_bandit_goal_table() -> Any:
    owner = owner_arms()
    timed = {
        key: {**arm, "minutes": number(arm["cost"]["n"], minutes, 3.0)}
        for (key, arm), minutes in zip(owner.items(), (12.0, 7.0), strict=True)
    }
    return {
        "minimize_cost": weighed(owner, minimize="cost"),
        "maximize_clean": weighed(owner, maximize="clean"),
        "at_least_on_a_rate": weighed(owner, **CLEAN_90),
        "at_most_on_a_number": weighed(
            timed, minimize="cost", require={"minutes": {"at_most": 10}}
        ),
        "no_arm_clears": weighed(
            owner_arms(haiku__clean__successes=50, opus__clean__successes=25), **CLEAN_90
        ),
        "metric_not_named_is_not_read": weighed(
            {key: {**arm, "minutes": "not a summary"} for key, arm in owner.items()}, **CLEAN_90
        ),
    }


@call("guide.bandit.limits", "limits stated in the guide: ten zeros, the floor, an arm left out")
def guide_bandit_limits() -> Any:
    return {
        "ten_zeros_never_clear_a_bar_above_zero": weighed(
            arms_of(
                cost=[number(10, 1.0, 0.5), number(10, 1.2, 0.5)],
                revenue=[number(10, 0.0, 0.0), number(10, 0.4, 1.1)],
            ),
            minimize="cost",
            require={"revenue": {"at_least": 0.05}},
        ),
        "nine_zeros": weighed(
            arms_of(
                cost=[number(9, 1.0, 0.5), number(10, 1.2, 0.5)],
                revenue=[number(9, 0.0, 0.0), number(10, 0.4, 1.1)],
            ),
            minimize="cost",
            require={"revenue": {"at_least": 0.05}},
        ),
        "floor_two_arms": weighed(
            arms_of(cost=[number(500, 1.0, 0.1), number(500, 9.0, 0.1)]), minimize="cost"
        ),
        "floor_three_arms": weighed(
            arms_of(cost=[number(500, 1.0, 0.1), number(500, 9.0, 0.1), number(500, 8.0, 0.1)]),
            minimize="cost",
        ),
        "floor_seven_arms": weighed(
            arms_of(cost=[number(500, 1.0 + index, 0.1) for index in range(7)]), minimize="cost"
        ),
    }


# --------------------------------------------------------------------------------------
# Bandit: every goal variant on both kinds of metric
# --------------------------------------------------------------------------------------


def grid_arms() -> dict[str, dict[str, Any]]:
    """Three arms with two number metrics and two yes or no metrics, none of them decisive."""
    return {
        "a": {
            "cost": number(14, 5.0, 2.0),
            "won": rate(40, 30),
            "mins": number(12, 9.0, 3.0),
            "clean": rate(30, 26),
        },
        "b": {
            "cost": number(9, 5.6, 2.4),
            "won": rate(35, 29),
            "mins": number(8, 10.5, 2.5),
            "clean": rate(12, 11),
        },
        "c": {
            "cost": number(25, 4.7, 1.8),
            "won": rate(50, 36),
            "mins": number(30, 11.0, 4.0),
            "clean": rate(44, 37),
        },
    }


GRID_BARS: dict[str, Any] = {
    "no_bar": None,
    "number_at_least": {"mins": {"at_least": 10}},
    "number_at_most": {"mins": {"at_most": 10}},
    "rate_at_least": {"clean": {"at_least": 0.85}},
    "rate_at_most": {"clean": {"at_most": 0.85}},
}

for _main, _kind in (("cost", "number"), ("won", "rate")):
    for _direction in ("minimize", "maximize"):
        for _bar_name, _bar in GRID_BARS.items():
            call(
                f"bandit.goal.{_kind}.{_direction}.{_bar_name}",
                f"{_direction} a {_kind} metric with {_bar_name.replace('_', ' ')}, three arms",
            )(
                lambda m=_main, d=_direction, b=_bar: bandit_weights(
                    grid_arms(), require=b, **{d: m}
                )
            )


@call("bandit.results.counts", "results per arm from none to many, either side of two and ten")
def bandit_results_counts() -> Any:
    out = {}
    for n in (0, 1, 2, 3, 9, 10, 11, 100):
        sd = None if n < 2 else 2.0
        cost = number(n, 5.0 if n else 0.0, sd)
        mins = number(n, 9.0 if n else 0.0, None if n < 2 else 3.0)
        clean = rate(n, n - n // 5)
        fixed = {"cost": number(14, 5.6, 2.4), "mins": number(14, 10.5, 2.5), "clean": rate(14, 12)}
        pair = {"a": {"cost": cost, "mins": mins, "clean": clean}, "b": fixed}
        out[f"n_{n}"] = {
            "number_alone": weighed(pair, minimize="cost"),
            "rate_alone": weighed(pair, maximize="clean"),
            "number_bar": weighed(pair, minimize="cost", require={"mins": {"at_most": 10}}),
            "rate_bar": weighed(pair, **CLEAN_90),
            "both_arms": weighed({"a": pair["a"], "b": copy.deepcopy(pair["a"])}, **CLEAN_90),
        }
    return out


@call("bandit.results.none", "no results anywhere, or on one metric, or in one arm")
def bandit_results_none() -> Any:
    empty = number(0, 0.0, None)
    return {
        "two_arms_rate_bar": weighed(arms_of(cost=[empty] * 2, clean=[rate(0, 0)] * 2), **CLEAN_90),
        "three_arms_number_bar": weighed(
            arms_of(cost=[empty] * 3, mins=[empty] * 3),
            minimize="cost",
            require={"mins": {"at_most": 10}},
        ),
        "three_arms_number_bar_at_least": weighed(
            arms_of(cost=[empty] * 3, mins=[empty] * 3),
            maximize="cost",
            require={"mins": {"at_least": -4.5}},
        ),
        "two_arms_no_bar": weighed(arms_of(cost=[empty] * 2), minimize="cost"),
        "rate_main_no_bar": weighed(arms_of(won=[rate(0, 0)] * 3), maximize="won"),
        "results_on_main_only": weighed(
            arms_of(cost=[number(20, 1.0, 0.4), number(20, 1.3, 0.4)], clean=[rate(0, 0)] * 2),
            **CLEAN_90,
        ),
        "results_on_bar_only": weighed(
            arms_of(cost=[empty] * 2, clean=[rate(20, 19), rate(20, 15)]), **CLEAN_90
        ),
        "one_arm_empty": weighed(
            arms_of(
                cost=[number(20, 1.0, 0.4), empty, number(20, 1.3, 0.4)],
                clean=[rate(20, 19), rate(0, 0), rate(20, 18)],
            ),
            **CLEAN_90,
        ),
        "one_result_in_all": weighed(
            arms_of(cost=[number(1, 1.0), empty], mins=[number(1, 4.0), empty]),
            minimize="cost",
            require={"mins": {"at_most": 10.0}},
        ),
        "one_result_each": weighed(
            arms_of(cost=[number(1, 1.0), number(1, 2.0)], clean=[rate(1, 1), rate(1, 0)]),
            **CLEAN_90,
        ),
        "mean_and_sd_not_read_without_results": weighed(
            arms_of(cost=[number(0, NAN, NAN), number(0, "n/a", "n/a")], clean=[rate(0, 0)] * 2),
            **CLEAN_90,
        ),
        "sd_not_read_with_one_result": weighed(
            arms_of(cost=[number(1, 4.0, NAN), number(1, 5.0, "n/a")], clean=[rate(1, 1)] * 2),
            **CLEAN_90,
        ),
        "sd_left_out_below_two": weighed(
            {"a": {"cost": {"n": 0, "mean": 0}}, "b": {"cost": {"n": 1, "mean": 3.0}}},
            minimize="cost",
        ),
    }


@call("bandit.results.flat", "no variance: identical values, rounding noise, flat at the bar")
def bandit_results_flat() -> Any:
    noisy_10c = number(20, 0.10000000000000002, 1.4238309865648918e-17)
    pairs = {
        "10c_20_and_33_units": [noisy_10c, number(33, 0.1, 0.0)],
        "23c_100_and_57_units": [
            number(100, 0.23000000000000004, 2.7895403077993544e-17),
            number(57, 0.23, 0.0),
        ],
        "1999c_7_and_10_units": [
            number(7, 19.99, 0.0),
            number(10, 19.990000000000002, 3.744889033148481e-15),
        ],
        "10c_20_units_each": [noisy_10c, number(20, 0.1, 0.0)],
        "identical_five_each": [number(5, 2.0, 0.0)] * 2,
        "identical_fifty_each": [number(50, 2.0, 0.0)] * 2,
        "two_flat_prices": [noisy_10c, number(33, 0.2, 0.0)],
        "two_flat_prices_few_units": [number(4, 0.1, 0.0), number(6, 0.2, 0.0)],
        "all_zero": [number(30, 0.0, 0.0), number(12, 0.0, 0.0)],
        "zero_and_minus_zero": [number(30, 0.0, 0.0), number(30, -0.0, -0.0)],
        "flat_arm_beside_empty": [number(30, 3.0, 0.0), number(0, 0.0, None)],
    }
    out = {name: weighed(arms_of(cost=pair), minimize="cost") for name, pair in pairs.items()}
    out |= {
        "flat_fee_beside_arms_that_vary": weighed(
            arms_of(cost=[number(50, 0.0, 0.0), number(80, 0.23, 0.20), number(33, 8.93, 9.5)]),
            minimize="cost",
        ),
        "two_flat_beside_one_that_varies": weighed(
            arms_of(cost=[noisy_10c, number(33, 0.1, 0.0), number(30, 0.3, 0.2)]), minimize="cost"
        ),
        "flat_at_a_number_bar": weighed(
            arms_of(
                cost=[number(7, 1.0, 0.1), number(20, 1.2, 0.1)],
                mins=[number(7, 0.1, 0.0), noisy_10c],
            ),
            minimize="cost",
            require={"mins": {"at_most": 0.1}},
        ),
        "flat_at_a_number_bar_at_least": weighed(
            arms_of(
                cost=[number(7, 1.0, 0.1), number(20, 1.2, 0.1)],
                mins=[number(7, 0.1, 0.0), noisy_10c],
            ),
            minimize="cost",
            require={"mins": {"at_least": 0.1}},
        ),
        "flat_below_a_number_bar": weighed(
            arms_of(
                cost=[number(7, 1.0, 0.1), number(20, 1.2, 0.1)],
                mins=[number(7, 0.1, 0.0), noisy_10c],
            ),
            minimize="cost",
            require={"mins": {"at_most": 0.3}},
        ),
        "large_flat_at_a_number_bar": weighed(
            arms_of(
                cost=[number(100_000, 1.0, 0.1), number(100_000, 1.2, 0.1)],
                mins=[
                    number(100_000, 1000000000000.1, 0.0),
                    number(100_000, 1000000000000.1001, 0.0),
                ],
            ),
            minimize="cost",
            require={"mins": {"at_most": 1000000000000.1}},
        ),
        "rounding_in_a_flat_mean_at_a_bar": weighed(
            arms_of(
                cost=[number(1000, 1.0, 0.1)] * 3,
                mins=[
                    number(1_000_000, 0.1000000000013, 0.0),
                    number(500_000, 0.09999999999911, 0.0),
                    number(1000, 0.09, 0.03),
                ],
            ),
            minimize="cost",
            require={"mins": {"at_most": 0.1}},
        ),
        "rate_all_successes": weighed(arms_of(won=[rate(40, 40), rate(25, 25)]), maximize="won"),
        "rate_no_successes": weighed(arms_of(won=[rate(40, 0), rate(25, 0)]), maximize="won"),
        "rate_all_against_none": weighed(arms_of(won=[rate(40, 40), rate(40, 0)]), minimize="won"),
    }
    return out


@call("bandit.results.scale", "units, offsets and sizes: scaled, shifted, tiny, huge, past 2**53")
def bandit_results_scale() -> Any:
    base = [number(12, 5.0, 2.0), number(12, 6.0, 2.0), number(3, 5.5, 1.0)]

    def scaled(factor: float, shift: float = 0.0) -> Any:
        moved = [number(s["n"], s["mean"] * factor + shift, s["sd"] * abs(factor)) for s in base]
        return weighed(arms_of(cost=moved), minimize="cost")

    def timed(factor: float) -> Any:
        return weighed(
            arms_of(
                cost=[number(1, 1.0), number(0, 0.0)],
                time=[number(1, 4.0 * factor), number(0, 0.0)],
            ),
            minimize="cost",
            require={"time": {"at_most": 10.0 * factor}},
        )

    return {
        "as_given": scaled(1.0),
        "times_1e-6": scaled(1e-6),
        "times_1e6": scaled(1e6),
        "times_1e-90": scaled(1e-90),
        "times_1e90": scaled(1e90),
        "times_minus_1": scaled(-1.0),
        "plus_1e9": scaled(1.0, 1e9),
        "plus_1e15": scaled(1.0, 1e15),
        "minus_1e9": scaled(1.0, -1e9),
        "bar_in_minutes": timed(1.0),
        "bar_in_seconds": timed(60),
        "bar_in_hours": timed(1 / 60),
        "largest_allowed": weighed(
            arms_of(cost=[number(20, 1e100, 1e100), number(20, -1e100, 1e100)]), minimize="cost"
        ),
        "smallest_allowed": weighed(
            arms_of(cost=[number(20, 1e-100, 1e-100), number(20, -1e-100, 1e-100)]),
            minimize="cost",
        ),
        "largest_count_and_size": weighed(
            arms_of(cost=[number(10**12, 1e100, 1e100), number(10**12, -1e100, 1e100)]),
            minimize="cost",
        ),
        "largest_count_smallest_size": weighed(
            arms_of(cost=[number(10**12, 1e-100, 1e-100), number(10**12, 2e-100, 1e-100)]),
            minimize="cost",
        ),
        "largest_allowed_few_results": weighed(
            arms_of(cost=[number(3, 1e100, 1e100), number(3, -1e100, 1e100)]), minimize="cost"
        ),
        "largest_allowed_with_bar": weighed(
            arms_of(
                cost=[number(20, 1e100, 1e99), number(20, 9e99, 1e99)],
                mins=[number(5, 1e100, 1e100), number(5, -1e100, 1e100)],
            ),
            minimize="cost",
            require={"mins": {"at_most": 1e100}},
        ),
        "mixed_sizes": weighed(
            arms_of(cost=[number(20, 1e-100, 1e-100), number(20, 1e100, 1e100)]), maximize="cost"
        ),
        "neighbours_above_2**53_as_integers": weighed(
            arms_of(cost=[number(20, 2**53, 0), number(20, 2**53 + 1, 0)]), minimize="cost"
        ),
        "neighbours_above_2**53_two_apart": weighed(
            arms_of(cost=[number(20, 2**53, 0), number(20, 2**53 + 2, 0)]), minimize="cost"
        ),
        "neighbouring_floats": weighed(
            arms_of(cost=[number(20, 1.0, 0.0), number(20, 1.0000000000000002, 0.0)]),
            minimize="cost",
        ),
        "neighbouring_floats_with_spread": weighed(
            arms_of(cost=[number(20, 1.0, 1e-16), number(20, 1.0000000000000002, 1e-16)]),
            minimize="cost",
        ),
        "decimal_money": weighed(
            arms_of(
                cost=[
                    number(80, Decimal("0.23"), Decimal("0.20")),
                    number(33, Decimal("8.93"), Decimal("9.50")),
                ],
                clean=[rate(Decimal(80), Decimal(75)), rate(Decimal(33), Decimal(33))],
            ),
            minimize="cost",
            require={"clean": {"at_least": Decimal("0.90")}},
        ),
        "decimal_beyond_float_precision": weighed(
            arms_of(
                cost=[
                    number(12, Decimal("5.000000000000000000000001"), Decimal("2.0")),
                    number(12, Decimal("5.000000000000000000000002"), Decimal("2.0")),
                ]
            ),
            minimize="cost",
        ),
    }


@call(
    "bandit.results.large_counts",
    "a billion and a trillion results; successes mirrored as failures",
)
def bandit_results_large_counts() -> Any:
    def mirrored(rates: list[dict[str, Any]]) -> Any:
        failures = [rate(r["n"], r["n"] - r["successes"]) for r in rates]
        return {
            "as_successes": weighed(arms_of(ok=rates), maximize="ok"),
            "as_failures": weighed(arms_of(ok=failures), minimize="ok"),
        }

    return {
        "a_billion_per_arm": weighed(
            arms_of(
                cost=[number(10**9, 1.0, 0.5), number(10**9, 1.00001, 0.5)],
                clean=[rate(10**9, 950_000_000), rate(10**9, 951_000_000)],
            ),
            **CLEAN_90,
        ),
        "a_trillion_per_arm": weighed(
            arms_of(cost=[number(10**12, 1.0, 0.5), number(10**12, 1.000001, 0.5)]),
            minimize="cost",
        ),
        "moderate_rates": mirrored([rate(40, 31), rate(40, 36)]),
        "all_succeeded_small_and_large": mirrored([rate(10, 10), rate(1000, 1000)]),
        "all_succeeded_60000_each": mirrored([rate(60_000, 60_000)] * 2),
        "all_succeeded_a_trillion_each": mirrored([rate(10**12, 10**12)] * 2),
        "ten_and_twenty_failures_in_a_trillion": mirrored(
            [rate(10**12, 10**12 - 10), rate(10**12, 10**12 - 20)]
        ),
        "tied_main_follows_the_bar": weighed(
            arms_of(ok=[rate(200_000, 200_000)] * 2, clean=[rate(100, 96), rate(100, 99)]),
            minimize="ok",
            require={"clean": {"at_least": 0.9}},
        ),
    }


@call("bandit.bar.outcomes", "arms that clear, miss, or all miss: the fallback to the bar's metric")
def bandit_bar_outcomes() -> Any:
    cost = [number(20, 0.23, 0.2), number(20, 8.93, 9.5)]
    far = arms_of(
        cost=[number(40, 1.0, 0.3), number(40, 2.0, 0.3)],
        mins=[number(40, 4.0, 1.0), number(40, 400.0, 100.0)],
    )
    return {
        "no_arm_clears_rate_at_least": weighed(
            arms_of(cost=cost, clean=[rate(20, 13), rate(20, 16)]), **CLEAN_90
        ),
        "no_arm_clears_rate_at_most": weighed(
            arms_of(cost=cost, bug=[rate(20, 9), rate(20, 6)]),
            minimize="cost",
            require={"bug": {"at_most": 0.05}},
        ),
        "no_arm_clears_number_at_least": weighed(
            arms_of(cost=cost, score=[number(20, 3.1, 0.5), number(20, 3.6, 0.6)]),
            minimize="cost",
            require={"score": {"at_least": 4.5}},
        ),
        "no_arm_clears_number_at_most": weighed(
            arms_of(cost=cost, mins=[number(20, 14.0, 2.0), number(20, 12.5, 2.5)]),
            minimize="cost",
            require={"mins": {"at_most": 10}},
        ),
        "no_arm_clears_few_results": weighed(
            arms_of(cost=cost, mins=[number(4, 14.0, 2.0), number(6, 12.5, 2.5)]),
            minimize="cost",
            require={"mins": {"at_most": 10}},
        ),
        "every_arm_certain_to_clear": weighed(
            far, minimize="cost", require={"mins": {"at_most": 1e9}}
        ),
        "every_arm_certain_to_miss": weighed(
            far, minimize="cost", require={"mins": {"at_least": 1e9}}
        ),
        "one_clears_one_misses": weighed(far, minimize="cost", require={"mins": {"at_most": 10.0}}),
        "one_clears_one_misses_at_least": weighed(
            far, minimize="cost", require={"mins": {"at_least": 10.0}}
        ),
        "at_most_on_a_rate": weighed(
            arms_of(
                cost=[number(40, 1.0, 0.5), number(40, 3.0, 1.0)], bug=[rate(40, 2), rate(40, 0)]
            ),
            minimize="cost",
            require={"bug": {"at_most": 0.10}},
        ),
        "rate_main_number_bar": weighed(
            arms_of(
                merged=[rate(40, 30), rate(40, 34)],
                score=[number(12, 4.6, 0.8), number(12, 4.1, 0.9)],
            ),
            maximize="merged",
            require={"score": {"at_least": 4.0}},
        ),
        "more_costs_than_quality_results": weighed(
            arms_of(cost=[number(40, 5.0, 2.0), number(40, 5.6, 2.0)], clean=[rate(8, 8)] * 2),
            **CLEAN_90,
        ),
        "number_bar_far_from_the_data": weighed(
            arms_of(
                cost=[number(3, 1.0, 0.5), number(3, 2.0, 0.5)],
                mins=[number(3, 10.0, 2.0), number(3, 12.0, 3.0)],
            ),
            minimize="cost",
            require={"mins": {"at_most": 30.0}},
        ),
        "three_arms_one_out": weighed(
            arms_of(
                score=[number(30, 3.9, 1.0), number(30, 4.4, 1.0), number(30, 4.7, 1.0)],
                cost=[number(30, 0.3, 0.2), number(30, 1.2, 0.9), number(30, 9.0, 7.0)],
            ),
            maximize="score",
            require={"cost": {"at_most": 2.0}},
        ),
        "arms_with_0_1_and_6_results": weighed(
            arms_of(
                cost=[number(0, 0.0), number(1, 4.0), number(6, 2.0, 1.0)],
                clean=[rate(0, 0), rate(1, 1), rate(6, 6)],
            ),
            **CLEAN_90,
        ),
    }


BAR_VALUES: dict[str, Any] = {
    "int_0": 0,
    "float_0": 0.0,
    "minus_zero": -0.0,
    "1e-100": 1e-100,
    "below_1e-100": 9.999999999999999e-101,
    "1e-300": 1e-300,
    "5_percent": 0.05,
    "half": 0.5,
    "90_percent": 0.90,
    "below_1": 0.9999999999999999,
    "int_1": 1,
    "float_1": 1.0,
    "above_1": 1.0000000000000002,
    "10": 10,
    "minus_half": -0.5,
    "minus_10": -10,
    "1e100": 1e100,
    "above_1e100": 1.0000000000000002e100,
    "minus_1e100": -1e100,
    "minus_above_1e100": -1.0000000000000002e100,
    "inf": INF,
    "minus_inf": -INF,
    "nan": NAN,
    "true": True,
    "none": None,
    "text": "0.9",
    "list": [0.9],
    "complex": 0.9 + 0j,
    "decimal": Decimal("0.9"),
    "decimal_nan": Decimal("NaN"),
    "decimal_signalling_nan": Decimal("sNaN"),
    "decimal_infinity": Decimal("Infinity"),
    "fraction": Fraction(9, 10),
    "numpy_float32": np.float32(0.5),
    "numpy_int64": np.int64(10),
    "numpy_bool": np.bool_(True),
    "huge_int": 10**400,
}


@call("bandit.bar.values", "the bar's value on a yes or no metric and on a number: ends and types")
def bandit_bar_values() -> Any:
    timed = arms_of(
        cost=[number(12, 5.0, 2.0), number(12, 6.0, 2.0)],
        mins=[number(12, 0.4, 0.5), number(12, 0.7, 0.6)],
        clean=[rate(30, 26), rate(12, 11)],
    )
    out = {}
    for name, value in BAR_VALUES.items():
        out[name] = {
            "rate_at_least": weighed(
                timed, minimize="cost", require={"clean": {"at_least": value}}
            ),
            "rate_at_most": weighed(timed, minimize="cost", require={"clean": {"at_most": value}}),
            "number_at_least": weighed(
                timed, minimize="cost", require={"mins": {"at_least": value}}
            ),
            "number_at_most": weighed(timed, minimize="cost", require={"mins": {"at_most": value}}),
        }
    return out


@call("bandit.arms.count", "two arms through fifty: the even share, the floor, leftover points")
def bandit_arms_count() -> Any:
    empty = number(0, 0.0, None)

    def spread(count: int) -> dict[str, Any]:
        return {
            f"arm{index:02d}": {
                "cost": number(20 + index, 1.0 + index / 10, 1.0),
                "ok": rate(10 + index % 3, 9),
            }
            for index in range(count)
        }

    out = {
        f"{count}_without_results": weighed(
            {f"arm{index:02d}": {"cost": empty} for index in range(count)}, minimize="cost"
        )
        for count in (2, 3, 6, 7, 11, 50)
    }
    out |= {
        f"{count}_with_results": weighed(
            spread(count), minimize="cost", require={"ok": {"at_least": 0.5}}
        )
        for count in (2, 3, 7, 16)
    }
    out["50_with_results"] = weighed(spread(50), minimize="cost")
    return out


@call("bandit.arms.ties", "equal arms share one chance; leftover points go to the earlier key")
def bandit_arms_ties() -> Any:
    same = {"cost": number(10, 2.07, 1.43), "clean": rate(19, 11)}
    seeded = {
        "a": same,
        "b": {"cost": number(32, 7.73, 0.87), "clean": rate(29, 14)},
        "c": {"cost": number(18, 7.0, 2.68), "clean": rate(14, 13)},
        "d": same,
    }
    trio = {"cost": number(12, 5.0, 2.0)}
    return {
        "same_results_first_and_last": weighed(seeded, **CLEAN_90),
        "three_equal_arms": weighed({"x": trio, "y": trio, "z": trio}, minimize="cost"),
        "three_equal_arms_other_keys": weighed({"z9": trio, "B": trio, "a": trio}, minimize="cost"),
        "two_equal_one_better": weighed(
            {"p": trio, "q": {"cost": number(12, 4.0, 2.0)}, "r": trio}, minimize="cost"
        ),
        "equal_but_for_an_unread_metric": weighed(
            {"x": {**trio, "extra": rate(5, 1)}, "y": {**trio, "extra": rate(9, 9)}},
            minimize="cost",
        ),
        "equal_as_int_and_float": weighed(
            {"x": {"cost": number(12, 5, 2)}, "y": {"cost": number(12.0, 5.0, 2.0)}},
            minimize="cost",
        ),
        "equal_main_different_bar": weighed(
            {"x": {**trio, "clean": rate(20, 19)}, "y": {**trio, "clean": rate(20, 17)}},
            **CLEAN_90,
        ),
    }


@call("bandit.arms.keys", "arm keys: sorted in the output, any valid text, order given is ignored")
def bandit_arms_keys() -> Any:
    owner = owner_arms()
    keys = ("b", "B", "a", "\xe9", "e\u0301", "\U00010000", "\uffff", " ", "10", "9", "a.b", "\x00")
    wide = {key: {"cost": number(10 + index, 1.0 + index, 1.0)} for index, key in enumerate(keys)}
    return {
        "as_given": weighed(owner, **CLEAN_90),
        "arms_reversed": weighed(dict(reversed(owner.items())), **CLEAN_90),
        "metrics_reversed": weighed(
            {key: dict(reversed(arm.items())) for key, arm in owner.items()}, **CLEAN_90
        ),
        "fields_reversed": weighed(
            {
                key: {metric: dict(reversed(s.items())) for metric, s in arm.items()}
                for key, arm in owner.items()
            },
            **CLEAN_90,
        ),
        "unusual_keys": weighed(wide, minimize="cost"),
        "unusual_keys_compile": attempt(
            lambda: compile_allocation(bandit_config(bandit_weights(wide, minimize="cost"))).decide(
                "impl_model", "task-1"
            )
        ),
    }


@call("bandit.revision", "the revision names the weights and nothing else")
def bandit_revision() -> Any:
    empty = {"cost": number(0, 0.0, None), "clean": rate(0, 0)}
    five = {"cost": number(5, 2.0, 1.0), "clean": rate(5, 5)}
    return {
        "even_without_results": weighed({"haiku": empty, "opus": empty}, **CLEAN_90),
        "even_from_equal_results": weighed({"haiku": five, "opus": five}, **CLEAN_90),
        "even_other_goal": weighed({"haiku": five, "opus": five}, maximize="clean"),
        "even_other_keys": weighed({"a": five, "b": five}, **CLEAN_90),
        "even_three_arms": weighed({"a": five, "b": five, "c": five}, **CLEAN_90),
        "owner": weighed(owner_arms(), **CLEAN_90),
        "non_ascii_keys": weighed({"\xe9": five, "\u6625": five}, **CLEAN_90),
    }


@call("bandit.inputs.types", "the same results as other Python types, and types that are refused")
def bandit_inputs_types() -> Any:
    class Results(Mapping):  # type: ignore[type-arg]
        def __init__(self, data: Mapping[str, Any]) -> None:
            self._data = dict(data)

        def __getitem__(self, key: str) -> Any:
            return self._data[key]

        def __iter__(self) -> Any:
            return iter(self._data)

        def __len__(self) -> int:
            return len(self._data)

    owner = owner_arms()
    as_series = pd.Series(owner)
    return {
        "plain": weighed(owner, **CLEAN_90),
        "numpy_scalars": weighed(
            owner_arms(
                haiku__cost__n=np.int64(80),
                haiku__cost__mean=np.float64(0.23),
                haiku__cost__sd=np.float64(0.20),
                haiku__clean__successes=np.int64(75),
                opus__clean__n=np.int32(33),
            ),
            **CLEAN_90,
        ),
        "numpy_float32_values": weighed(
            owner_arms(haiku__cost__mean=np.float32(0.23), haiku__cost__sd=np.float32(0.20)),
            **CLEAN_90,
        ),
        "decimals": weighed(
            owner_arms(haiku__cost__mean=Decimal("0.23"), haiku__cost__sd=Decimal("0.2")),
            **CLEAN_90,
        ),
        "fractions": weighed(
            owner_arms(haiku__cost__mean=Fraction(23, 100), haiku__cost__sd=Fraction(1, 5)),
            **CLEAN_90,
        ),
        "whole_float_counts": weighed(
            owner_arms(haiku__cost__n=80.0, haiku__clean__n=80.0, haiku__clean__successes=75.0),
            **CLEAN_90,
        ),
        "whole_float32_count": weighed(owner_arms(haiku__cost__n=np.float32(80)), **CLEAN_90),
        "whole_decimal_count": weighed(owner_arms(haiku__cost__n=Decimal("80.0")), **CLEAN_90),
        "whole_fraction_count": weighed(owner_arms(haiku__cost__n=Fraction(160, 2)), **CLEAN_90),
        "integer_mean_and_sd": weighed(
            owner_arms(opus__cost__mean=9, opus__cost__sd=9), **CLEAN_90
        ),
        "minus_zero_sd": weighed(owner_arms(haiku__cost__sd=-0.0), **CLEAN_90),
        "extra_metric": weighed(
            {key: {**arm, "minutes": number(5, 3.0, 1.0)} for key, arm in owner.items()},
            **CLEAN_90,
        ),
        "mapping_proxy": weighed(
            MappingProxyType({key: MappingProxyType(arm) for key, arm in owner.items()}),
            **CLEAN_90,
        ),
        "ordered_dict": weighed(OrderedDict(owner), **CLEAN_90),
        "custom_mapping": weighed(
            Results(
                {
                    key: Results({m: Results(s) for m, s in arm.items()})
                    for key, arm in owner.items()
                }
            ),
            minimize="cost",
            require=Results({"clean": Results({"at_least": 0.90})}),
        ),
        "pandas_series_of_arms": weighed(as_series, **CLEAN_90),
        "pandas_series_summary": weighed(
            owner_arms(haiku__cost__n=80)
            | {"opus": {"cost": pd.Series(owner["opus"]["cost"]), "clean": owner["opus"]["clean"]}},
            **CLEAN_90,
        ),
        "list_of_pairs": weighed(list(owner.items()), **CLEAN_90),
        "pyarrow_scalar_mean": weighed(owner_arms(haiku__cost__mean=pa.scalar(0.23)), **CLEAN_90),
        "numpy_array_mean": weighed(owner_arms(haiku__cost__mean=np.array(0.23)), **CLEAN_90),
        "goal_positional": attempt(lambda: bandit_weights(owner, "cost")),  # type: ignore[misc]
        "goal_unknown_keyword": attempt(
            lambda: bandit_weights(owner, minimise="cost")  # type: ignore[call-arg]
        ),
        "no_arguments": attempt(lambda: bandit_weights()),  # type: ignore[call-arg]
        "arms_keyword": attempt(lambda: bandit_weights(arms=owner, minimize="cost")),
    }


def unit_rows() -> dict[str, list[Any]]:
    """One row per unit: 3 arms, a money column and a yes or no column with results missing."""
    rng = random.Random(3)
    rows: dict[str, list[Any]] = {"unit": [], "arm": [], "cost": [], "clean": []}
    for index in range(90):
        arm = ("haiku", "opus", "sonnet")[index % 3]
        centre = {"haiku": 0.25, "opus": 9.0, "sonnet": 2.5}[arm]
        rows["unit"].append(f"task-{index}")
        rows["arm"].append(arm)
        rows["cost"].append(round(abs(rng.gauss(centre, centre / 2)), 2))
        rows["clean"].append(None if index % 7 == 0 else rng.random() < 0.9)
    return rows


@call("bandit.inputs.frames", "summaries of one unit table made with pandas, polars and pyarrow")
def bandit_inputs_frames() -> Any:
    rows = unit_rows()
    declared = ("haiku", "opus", "sonnet", "unseen")
    goal = {"minimize": "cost", "require": {"clean": {"at_least": 0.80}}}

    def from_polars(frame: pl.DataFrame) -> dict[str, Any]:
        out = {}
        for arm in declared:
            part = frame.filter(pl.col("arm") == arm)
            clean = part["clean"].drop_nulls()
            n = part["cost"].len()
            out[arm] = {
                "cost": number(
                    n, part["cost"].mean() if n else 0.0, part["cost"].std() if n > 1 else None
                ),
                "clean": rate(clean.len(), int(clean.sum())),
            }
        return out

    def from_arrow(table: pa.Table, *, as_python: bool) -> dict[str, Any]:
        def value(scalar: Any) -> Any:
            return scalar.as_py() if as_python else scalar

        out = {}
        for arm in declared:
            part = table.filter(pc.equal(table["arm"], arm))
            clean = pc.drop_null(part["clean"])
            n = part.num_rows
            out[arm] = {
                "cost": number(
                    n,
                    value(pc.mean(part["cost"])) if n else 0.0,
                    value(pc.stddev(part["cost"], ddof=1)) if n > 1 else None,
                ),
                "clean": rate(
                    len(clean), value(pc.sum(pc.cast(clean, pa.int64()))) if len(clean) else 0
                ),
            }
        return out

    money = [None if value is None else Decimal(str(value)) for value in rows["cost"]]
    decimal_frame = pl.DataFrame(
        {**rows, "cost": money}, schema_overrides={"cost": pl.Decimal(10, 2)}
    )
    return {
        "pandas": weighed(pandas_summaries(pd.DataFrame(rows), declared), **goal),
        "polars": weighed(from_polars(pl.DataFrame(rows)), **goal),
        "pyarrow": weighed(from_arrow(pa.table(rows), as_python=True), **goal),
        "pyarrow_scalars_not_converted": weighed(
            from_arrow(pa.table(rows), as_python=False), **goal
        ),
        "polars_decimal_mean_as_decimal": weighed(
            {
                arm: {
                    "cost": number(
                        part.height,
                        part["cost"].sum() / part.height if part.height else Decimal(0),
                        float(part["cost"].cast(pl.Float64).std()) if part.height > 1 else None,
                    ),
                    "clean": rate(
                        part["clean"].drop_nulls().len(), int(part["clean"].drop_nulls().sum())
                    ),
                }
                for arm in declared
                for part in [decimal_frame.filter(pl.col("arm") == arm)]
            },
            **goal,
        ),
        "rows_in_another_order": weighed(
            pandas_summaries(pd.DataFrame(rows).iloc[::-1].reset_index(drop=True), declared), **goal
        ),
    }


# --------------------------------------------------------------------------------------
# Bandit refusals
# --------------------------------------------------------------------------------------


@call("bandit.refuse.goal", "goals that cannot be used: direction, metric names, the bar's shape")
def bandit_refuse_goal() -> Any:
    owner = owner_arms()
    partly = {"haiku": owner["haiku"], "opus": {"cost": owner["opus"]["cost"]}}
    goals: dict[str, dict[str, Any]] = {
        "neither_direction": {},
        "both_directions": {"minimize": "cost", "maximize": "clean"},
        "both_the_same_metric": {"minimize": "cost", "maximize": "cost"},
        "only_a_bar": {"require": {"clean": {"at_least": 0.9}}},
        "minimize_empty": {"minimize": ""},
        "maximize_empty": {"maximize": ""},
        "minimize_number": {"minimize": 3},
        "maximize_list": {"maximize": ["clean"]},
        "minimize_bytes": {"minimize": b"cost"},
        "minimize_none_maximize_none": {"minimize": None, "maximize": None},
        "minimize_unreported": {"minimize": "tokens"},
        "maximize_unreported": {"maximize": "tokens"},
        "minimize_other_case": {"minimize": "Cost"},
        "require_empty": {"minimize": "cost", "require": {}},
        "require_two_bars": {
            "minimize": "cost",
            "require": {"clean": {"at_least": 0.9}, "cost": {"at_most": 5}},
        },
        "require_list": {"minimize": "cost", "require": [("clean", {"at_least": 0.9})]},
        "require_text": {"minimize": "cost", "require": "clean"},
        "require_number": {"minimize": "cost", "require": 0.9},
        "require_false": {"minimize": "cost", "require": False},
        "require_metric_number": {"minimize": "cost", "require": {1: {"at_least": 0.9}}},
        "require_metric_empty": {"minimize": "cost", "require": {"": {"at_least": 0.9}}},
        "require_main_metric": {"minimize": "cost", "require": {"cost": {"at_most": 5}}},
        "require_main_metric_maximize": {
            "maximize": "clean",
            "require": {"clean": {"at_least": 0.9}},
        },
        "require_unreported": {"minimize": "cost", "require": {"speed": {"at_least": 1}}},
        "bar_is_a_number": {"minimize": "cost", "require": {"clean": 0.9}},
        "bar_is_none": {"minimize": "cost", "require": {"clean": None}},
        "bar_is_empty": {"minimize": "cost", "require": {"clean": {}}},
        "bar_both_sides": {
            "minimize": "cost",
            "require": {"clean": {"at_least": 0.9, "at_most": 1}},
        },
        "bar_unknown_side": {"minimize": "cost", "require": {"clean": {"above": 0.9}}},
        "bar_side_other_case": {"minimize": "cost", "require": {"clean": {"AT_LEAST": 0.9}}},
        "bar_side_number": {"minimize": "cost", "require": {"clean": {1: 0.9}}},
        "bar_value_text": {"minimize": "cost", "require": {"clean": {"at_least": "0.9"}}},
        "rate_bar_1": {"minimize": "cost", "require": {"clean": {"at_least": 1.0}}},
        "rate_bar_0": {"minimize": "cost", "require": {"clean": {"at_most": 0}}},
        "number_bar_infinite": {"maximize": "clean", "require": {"cost": {"at_most": INF}}},
        "number_bar_too_large": {"maximize": "clean", "require": {"cost": {"at_most": 1e101}}},
        "number_bar_too_small": {"maximize": "clean", "require": {"cost": {"at_most": 1e-101}}},
    }
    out = {name: weighed(owner, **goal) for name, goal in goals.items()}
    out |= {
        "main_reported_by_some": weighed(
            {"haiku": owner["haiku"], "opus": {"clean": owner["opus"]["clean"]}}, **CLEAN_90
        ),
        "bar_metric_reported_by_some": weighed(partly, **CLEAN_90),
        "bar_metric_reported_by_none_main_by_some": weighed(
            {"haiku": {"cost": owner["haiku"]["cost"]}, "opus": {}}, **CLEAN_90
        ),
    }
    return out


def _summary_refusals() -> dict[str, Any]:
    """One wrong field at a time in the guide's first example."""
    return {
        "summary_unknown_field": owner_arms(haiku__cost__total=18.4),
        "summary_missing_n": owner_arms(haiku__cost__n=DROP),
        "summary_missing_mean": owner_arms(haiku__cost__mean=DROP),
        "summary_missing_successes": owner_arms(haiku__clean__successes=DROP),
        "summary_mean_and_successes": owner_arms(haiku__cost__successes=3),
        "summary_rate_with_sd": owner_arms(haiku__clean__sd=0.1),
        "summary_rate_with_mean": owner_arms(haiku__clean__mean=0.9),
        "summary_sd_left_out": owner_arms(haiku__cost__sd=DROP),
        "n_minus_1": owner_arms(haiku__cost__n=-1),
        "n_fractional": owner_arms(haiku__cost__n=1.5),
        "n_true": owner_arms(haiku__cost__n=True),
        "n_text": owner_arms(haiku__cost__n="80"),
        "n_none": owner_arms(haiku__cost__n=None),
        "n_nan": owner_arms(haiku__cost__n=NAN),
        "n_inf": owner_arms(haiku__cost__n=INF),
        "n_at_limit": owner_arms(haiku__cost__n=10**12),
        "n_above_limit": owner_arms(haiku__cost__n=10**12 + 1),
        "n_above_limit_float": owner_arms(haiku__cost__n=1.000000000001e12),
        "n_tiny": owner_arms(haiku__cost__n=1e-200),
        "rate_n_minus_1": owner_arms(haiku__clean__n=-1),
        "rate_n_fractional": owner_arms(haiku__clean__n=80.5),
        "rate_n_at_limit": owner_arms(haiku__clean__n=10**12),
        "rate_n_above_limit": owner_arms(haiku__clean__n=10**12 + 1),
        "successes_above_n": owner_arms(haiku__clean__successes=81),
        "successes_equal_n": owner_arms(haiku__clean__successes=80),
        "successes_zero": owner_arms(haiku__clean__successes=0),
        "successes_minus_1": owner_arms(haiku__clean__successes=-1),
        "successes_fractional": owner_arms(haiku__clean__successes=1.5),
        "successes_true": owner_arms(haiku__clean__successes=True),
        "successes_none": owner_arms(haiku__clean__successes=None),
        "successes_text": owner_arms(haiku__clean__successes="75"),
        "mean_text": owner_arms(haiku__cost__mean="0.23"),
        "mean_none": owner_arms(haiku__cost__mean=None),
        "mean_true": owner_arms(haiku__cost__mean=True),
        "mean_nan": owner_arms(haiku__cost__mean=NAN),
        "mean_inf": owner_arms(haiku__cost__mean=INF),
        "mean_complex": owner_arms(haiku__cost__mean=0.23 + 0j),
        "mean_signalling_nan": owner_arms(haiku__cost__mean=Decimal("sNaN")),
        "mean_decimal_nan": owner_arms(haiku__cost__mean=Decimal("NaN")),
        "mean_huge_int": owner_arms(haiku__cost__mean=10**400),
        "mean_1e200": owner_arms(haiku__cost__mean=1e200),
        "mean_at_1e100": owner_arms(haiku__cost__mean=1e100),
        "mean_above_1e100": owner_arms(haiku__cost__mean=1.0000000000000002e100),
        "mean_at_minus_1e-100": owner_arms(haiku__cost__mean=-1e-100),
        "mean_below_1e-100": owner_arms(haiku__cost__mean=-9.999999999999999e-101),
        "mean_zero": owner_arms(haiku__cost__mean=0),
        "sd_none": owner_arms(haiku__cost__sd=None),
        "sd_negative": owner_arms(haiku__cost__sd=-0.1),
        "sd_nan": owner_arms(haiku__cost__sd=NAN),
        "sd_inf": owner_arms(haiku__cost__sd=INF),
        "sd_text": owner_arms(haiku__cost__sd="0.2"),
        "sd_true": owner_arms(haiku__cost__sd=True),
        "sd_zero": owner_arms(haiku__cost__sd=0),
        "sd_at_1e-100": owner_arms(haiku__cost__sd=1e-100),
        "sd_below_1e-100": owner_arms(haiku__cost__sd=1e-161),
        "sd_at_1e100": owner_arms(haiku__cost__sd=1e100),
        "sd_above_1e100": owner_arms(haiku__cost__sd=1.0000000000000002e100),
        "sd_required_at_two": owner_arms(haiku__cost__n=2, haiku__cost__sd=None),
        "sd_not_required_at_one": owner_arms(haiku__cost__n=1, haiku__cost__sd=None),
    }


@call(
    "bandit.refuse.results",
    "results that cannot be used: one wrong field at a time, and its neighbours",
)
def bandit_refuse_results() -> Any:
    return {name: weighed(results, **CLEAN_90) for name, results in _summary_refusals().items()}


@call("bandit.refuse.arms", "the arms mapping: its type, size, keys and each arm's shape")
def bandit_refuse_arms() -> Any:
    owner = owner_arms()
    empty = {"cost": number(0, 0.0, None), "clean": rate(0, 0)}
    return {
        "list_of_arms": weighed([owner["haiku"], owner["opus"]], **CLEAN_90),
        "none": weighed(None, **CLEAN_90),
        "text": weighed("haiku", **CLEAN_90),
        "no_arms": weighed({}, **CLEAN_90),
        "one_arm": weighed({"a": owner["haiku"]}, **CLEAN_90),
        "fifty_arms": weighed({f"arm{index:02d}": empty for index in range(50)}, **CLEAN_90),
        "fifty_one_arms": weighed({f"arm{index:02d}": empty for index in range(51)}, **CLEAN_90),
        "key_empty": weighed({"": empty, "b": empty}, **CLEAN_90),
        "key_number": weighed({1: empty, "b": empty}, **CLEAN_90),
        "key_none": weighed({None: empty, "b": empty}, **CLEAN_90),
        "key_tuple": weighed({("a",): empty, "b": empty}, **CLEAN_90),
        "key_lone_surrogate": weighed({"\ud800": empty, "b": empty}, **CLEAN_90),
        "key_text_subclass": weighed({_Text("a"): empty, "b": empty}, **CLEAN_90),
        "arm_number": weighed({"a": 3, "b": empty}, **CLEAN_90),
        "arm_none": weighed({"a": None, "b": empty}, **CLEAN_90),
        "arm_list": weighed({"a": [empty], "b": empty}, **CLEAN_90),
        "arm_empty": weighed({"a": {}, "b": empty}, **CLEAN_90),
        "arm_lacks_bar_metric": weighed({"a": empty, "b": {"cost": empty["cost"]}}, **CLEAN_90),
        "arm_lacks_main_metric": weighed({"a": empty, "b": {"clean": empty["clean"]}}, **CLEAN_90),
        "summary_number": weighed({"a": {**empty, "cost": 0.23}, "b": empty}, **CLEAN_90),
        "summary_none": weighed({"a": {**empty, "cost": None}, "b": empty}, **CLEAN_90),
        "summary_list": weighed({"a": {**empty, "cost": [0, 0.0, None]}, "b": empty}, **CLEAN_90),
        "summary_empty": weighed({"a": {**empty, "cost": {}}, "b": empty}, **CLEAN_90),
        "kind_differs_on_bar_metric": weighed(
            {"a": empty, "b": {**empty, "clean": number(0, 0.0, None)}}, **CLEAN_90
        ),
        "kind_differs_on_bar_metric_first_arm": weighed(
            {"a": {**empty, "clean": number(0, 0.0, None)}, "b": empty}, **CLEAN_90
        ),
        "kind_differs_on_main_metric": weighed(
            {"a": empty, "b": {**empty, "cost": rate(0, 0)}}, **CLEAN_90
        ),
        "kind_differs_in_third_arm": weighed(
            {"a": empty, "b": empty, "c": {**empty, "cost": rate(0, 0)}}, **CLEAN_90
        ),
        "rate_bar_ends_refused_only_for_a_rate": weighed(
            {
                "a": {**empty, "clean": number(0, 0.0, None)},
                "b": {**empty, "clean": number(0, 0.0, None)},
            },
            minimize="cost",
            require={"clean": {"at_least": 1}},
        ),
    }


@call("bandit.refuse.order", "several faults in one call: the one that is reported")
def bandit_refuse_order() -> Any:
    owner = owner_arms()
    return {
        "goal_before_arms": weighed({"only": owner["haiku"]}),
        "bar_shape_before_arms": weighed(None, minimize="cost", require={"clean": {"above": 1}}),
        "bar_value_before_arms": weighed(
            None, minimize="cost", require={"clean": {"at_least": "x"}}
        ),
        "arms_before_unreported_metric": weighed({"only": owner["haiku"]}, minimize="tokens"),
        "unreported_main_before_unreported_bar": weighed(
            owner, minimize="tokens", require={"speed": {"at_least": 1}}
        ),
        "unreported_metric_before_summary": weighed(
            owner_arms(haiku__cost__n=-1), minimize="tokens"
        ),
        "missing_metric_before_summary": weighed(
            {
                "haiku": owner_arms(haiku__cost__n=-1)["haiku"],
                "opus": {"cost": number(33, 8.93, 9.5)},
            },
            **CLEAN_90,
        ),
        "summary_shape_before_values": weighed(
            owner_arms(haiku__cost__n=-1, opus__clean__extra=1), **CLEAN_90
        ),
        "shape_before_kind": weighed(
            owner_arms(haiku__clean__extra=1)
            | {"opus": {"cost": number(33, 8.93, 9.5), "clean": number(3, 1.0, 1.0)}},
            **CLEAN_90,
        ),
        "kind_before_values": weighed(
            owner_arms(haiku__cost__n=-1)
            | {"opus": {"cost": number(33, 8.93, 9.5), "clean": number(3, 1.0, 1.0)}},
            **CLEAN_90,
        ),
        "main_metric_values_before_bar_metric": weighed(
            owner_arms(opus__cost__mean=NAN, haiku__clean__successes=-1), **CLEAN_90
        ),
        "first_arm_before_second": weighed(
            owner_arms(opus__cost__mean=NAN, haiku__cost__sd=-1), **CLEAN_90
        ),
        "n_before_mean_and_sd": weighed(
            owner_arms(haiku__cost__n=-1, haiku__cost__mean=NAN, haiku__cost__sd=-1), **CLEAN_90
        ),
        "mean_before_sd": weighed(
            owner_arms(haiku__cost__mean=NAN, haiku__cost__sd=-1), **CLEAN_90
        ),
        "values_before_rate_bar_range": weighed(
            owner_arms(haiku__cost__n=-1), minimize="cost", require={"clean": {"at_least": 1}}
        ),
        "rate_bar_range_last": weighed(owner, minimize="cost", require={"clean": {"at_least": 1}}),
    }


# --------------------------------------------------------------------------------------
# With the evaluator, and with run()
# --------------------------------------------------------------------------------------


@call(
    "combination.bandit_to_evaluator",
    "bandit arms and revision passed to compile_allocation as they are",
)
def combination_bandit_to_evaluator() -> Any:
    update = bandit_weights(owner_arms(), **CLEAN_90)
    evaluator = compile_allocation(bandit_config(update))
    fifty = bandit_weights(
        {f"arm{index:02d}": {"cost": number(0, 0.0, None)} for index in range(50)}, minimize="cost"
    )
    return {
        "decision_carries_weight_and_revision": evaluator.decide("impl_model", "task-118"),
        "sweep": sweep(evaluator, "impl_model", users(400, "task-")),
        "fifty_arms": sweep(compile_allocation(bandit_config(fifty)), "impl_model", users(100))[
            "counts"
        ],
        "inside_a_larger_config": attempt(
            lambda: compile_allocation(
                config(
                    "weekly-3",
                    [experiment("impl_model", 10_000, update["arms"]), experiment("cart", 3000)],
                    [layer("models", span("impl_model", 0, 5000))],
                    [holdout("baseline", 1000, "models")],
                )
            ).decide("models", "task-118")
        ),
        "update_edited_after_compile": attempt(
            lambda: (update["arms"].reverse(), evaluator.decide("impl_model", "task-118"))[1]
        ),
    }


@call(
    "combination.adaptive_run",
    "units a bandit assigned, read by run() with allocation_scheme adaptive",
)
def combination_adaptive_run() -> Any:
    from increment import MetricSpec, Randomized, from_frame, run
    from increment.workflows import health_check, srm

    saved = guide_bandit_update_loop()["saved"]
    rng = random.Random(0)
    rows = [
        {"unit": row["unit"], "arm": row["arm"], "clean": int(rng.random() < 0.9)} for row in saved
    ]
    out: dict[str, Any] = {}
    for scheme in ("adaptive", "independent", None):
        design = Randomized(
            control_group="haiku",
            allocation={"haiku": 0.5, "opus": 0.5},
            **({} if scheme is None else {"allocation_scheme": scheme}),
        )

        def read(design: Any = design) -> dict[str, Any]:
            experiment_, reader = from_frame(
                pl.DataFrame(rows),
                shape="summary",
                unit="unit",
                group="arm",
                metrics=[MetricSpec(name="clean", type="conversion")],
                design=design,
            )
            with reader:
                readout = run(experiment_, reader).readout().to_frame(backend="polars")
                checks = health_check(experiment_, reader).checks
                return {
                    "readout_rows": readout.height,
                    "assigned_allocation": [c for c in checks if c.check == "assigned_allocation"],
                    "srm": attempt(lambda: srm(experiment_, reader)),
                }

        out[f"scheme_{scheme}"] = attempt(read)
    return out


# --------------------------------------------------------------------------------------
# Directed cases: behaviours that few or no other calls saw, each one an input can reach.
# --------------------------------------------------------------------------------------


@call("directed.flat_tolerance", "a metric counts as flat up to the rounding of a mean: both sides")
def directed_flat_tolerance() -> Any:
    def pair(n: int, gap: float) -> Any:
        return weighed(
            arms_of(cost=[number(n, 1.0, 0.0), number(n, 1.0 + gap, 0.0)]), minimize="cost"
        )

    def at_bar(level: float, bar: float = 0.1) -> Any:
        return weighed(
            arms_of(
                cost=[number(7, 1.0, 0.1), number(20, 1.2, 0.1)],
                mins=[number(7, level, 0.0), number(20, level, 0.0)],
            ),
            minimize="cost",
            require={"mins": {"at_most": bar}},
        )

    return {
        "twenty_each_inside": pair(20, 1.6e-14),
        "twenty_each_outside": pair(20, 1.9e-14),
        "a_trillion_each_inside": pair(10**12, 1.9e-6),
        "a_trillion_each_outside": pair(10**12, 2.1e-6),
        "a_trillion_each_further": pair(10**12, 4e-6),
        "level_at_the_bar": at_bar(0.1),
        "level_at_the_bar_by_rounding": at_bar(0.10000000000000002),
        "level_off_the_bar": at_bar(0.1000000000001),
        "large_level_at_the_bar_by_rounding": at_bar(1e6 + 4e-9, 1e6),
        "large_level_off_the_bar": at_bar(1e6 + 8e-9, 1e6),
        "spread_within_the_rounding_of_a_large_mean": weighed(
            arms_of(
                cost=[number(12, 1e15 + 5, 2.0), number(4, 1e15 + 6, 3.0), number(6, 1e15 + 4, 1.0)]
            ),
            minimize="cost",
        ),
    }


@call("directed.bar_without_results", "a number bar whose metric has no results in any arm")
def directed_bar_without_results() -> Any:
    empty = number(0, 0.0)
    cost = [number(20, 1.0, 0.4), number(20, 1.3, 0.4)]

    def bar(side: str, value: float) -> Any:
        return weighed(
            arms_of(cost=cost, mins=[empty] * 2), minimize="cost", require={"mins": {side: value}}
        )

    return {
        "at_most_10": bar("at_most", 10),
        "at_least_10": bar("at_least", 10),
        "at_most_minus_3": bar("at_most", -3),
        "at_most_0": bar("at_most", 0),
        "one_arm_with_one_result": weighed(
            arms_of(cost=cost, mins=[number(1, 12.0), empty]),
            minimize="cost",
            require={"mins": {"at_most": 10}},
        ),
    }


@call("directed.equal_arms_share", "arms with equal results share one chance, to the last point")
def directed_equal_arms_share() -> Any:
    # Found by a seeded search: without the shared value, e takes the leftover point from c.
    first = {"cost": number(16, 5.63, 2.76), "clean": rate(1, 0)}
    second = {"cost": number(4, 2.92, 2.26), "clean": rate(27, 26)}
    other = {"cost": number(12, 7.55, 1.45), "clean": rate(16, 13)}
    return {
        "two_pairs_and_one": weighed(
            {"a": first, "b": first, "c": second, "d": other, "e": second}, **CLEAN_90
        ),
        "pairs_listed_apart": weighed(
            {"e": second, "d": other, "c": second, "b": first, "a": first}, **CLEAN_90
        ),
        "equal_values_in_separate_objects": weighed(
            {
                "a": copy.deepcopy(first),
                "b": copy.deepcopy(first),
                "c": copy.deepcopy(second),
                "d": other,
                "e": {"cost": number(4.0, 2.92, 2.26), "clean": rate(27, 26.0)},
            },
            **CLEAN_90,
        ),
    }


@call("directed.large_offsets", "means with a large common offset and little spread, not flat")
def directed_large_offsets() -> Any:
    # Found by a seeded search: each moves when the overall average is summed without centring.
    return {
        "3e15_two_arms": weighed(
            arms_of(
                cost=[
                    number(3, 2999999999999990.5, 13.467024263640864),
                    number(10, 2999999999999991.0, 18.748939345260833),
                ]
            ),
            maximize="cost",
        ),
        "1e6_four_arms": weighed(
            arms_of(
                cost=[
                    number(1, 1000000.000000001),
                    number(9, 1000000.0000000059, 2.9122561173726052e-09),
                    number(1, 1000000.0000000008),
                    number(3, 1000000.0000000014, 2.39345155231613e-09),
                ]
            ),
            maximize="cost",
        ),
        "1e14_three_arms": weighed(
            arms_of(
                cost=[
                    number(5, 99999999999999.77, 0.08747073029048376),
                    number(5, 100000000000000.56, 0.4175413667655854),
                    number(3, 100000000000000.36, 0.24415700269650825),
                ]
            ),
            minimize="cost",
        ),
        "minus_1e9_two_arms": weighed(
            arms_of(
                cost=[
                    number(20, -1000000000.0000045, 6.591118608190266e-06),
                    number(1, -999999999.9999828),
                ]
            ),
            minimize="cost",
        ),
    }


@call(
    "directed.direct_tails", "a chance near 0 is computed directly, not as 1 minus its complement"
)
def directed_direct_tails() -> Any:
    # Found by a seeded search: with the tail taken as a complement, a loses its leftover point.
    return weighed(
        {
            "a": {"ok": rate(100000, 13), "clean": rate(0, 0)},
            "b": {"ok": rate(10**12, 0), "clean": rate(3000, 0)},
            "c": {"ok": rate(1000, 28), "clean": rate(0, 0)},
        },
        maximize="ok",
        require={"clean": {"at_most": 0.5}},
    )


@call("directed.spread_floors", "an arm of equal values keeps some width: the two floors under it")
def directed_spread_floors() -> Any:
    def beside_a_far_arm(gap: float) -> Any:
        return weighed(
            arms_of(
                cost=[number(10, 1.0, 0.0), number(10, 1.0 + gap, 0.0), number(10, 1000.0, 0.0)]
            ),
            minimize="cost",
        )

    def large_mean(gap: float) -> Any:
        return weighed(
            arms_of(cost=[number(20, 1e6, 1e-12), number(20, 1e6 + gap, 1e-12)]), minimize="cost"
        )

    return {
        "far_arm_gap_1e-4": beside_a_far_arm(1e-4),
        "far_arm_gap_3e-4": beside_a_far_arm(3e-4),
        "far_arm_gap_6e-4": beside_a_far_arm(6e-4),
        "rounding_of_a_large_mean_gap_18e-9": large_mean(1.8e-8),
        "rounding_of_a_large_mean_gap_20e-9": large_mean(2e-8),
    }


@call("directed.flat_beside_one_result", "one differing result beside very many equal ones")
def directed_flat_beside_one_result() -> Any:
    # The rounding allowance grows with the count of results, so it can cover a real difference.
    def beside(n: int, level: float, single: float) -> Any:
        return weighed(arms_of(cost=[number(n, level, 0.0), number(1, single)]), minimize="cost")

    return {
        "a_trillion_at_1_one_at_half": beside(10**12, 1.0, 0.5),
        "a_trillion_at_1_one_at_a_thousandth": beside(10**12, 1.0, 0.001),
        "a_trillion_at_1_one_at_minus_half": beside(10**12, 1.0, -0.5),
        "1e8_at_1_one_at_1_0002": beside(10**8, 1.0, 1.0002),
        "1e8_at_1_one_at_1_0003": beside(10**8, 1.0, 1.0003),
        "a_thousand_at_1_one_at_half": beside(1000, 1.0, 0.5),
    }


@call("directed.config_fault_order", "two faults in one config: the order the parts are read in")
def directed_config_fault_order() -> Any:
    def wrong(*edits: Any) -> Any:
        return tried(edited(lab(), *edits))

    first = ("experiments", 0)
    ranges = ("layers", 0, "ranges")
    taken = lab()["layers"][0]["ranges"][0]["experiment"]
    return {
        "missing_and_extra_root_field": wrong((("layers",), DROP), (("extra",), 1)),
        "missing_and_extra_arm_field": wrong(((*first, "arms", 0), {"key": "a", "extra": 1})),
        "experiment_and_layers_not_an_array": wrong(((*first, "key"), ""), (("layers",), {})),
        "layer_and_holdouts_not_an_array": wrong((("layers", 0, "key"), ""), (("holdouts",), {})),
        "duplicate_experiment_and_its_rate": wrong(
            (("experiments", 1, "key"), lab()["experiments"][0]["key"]),
            (("experiments", 1, "enrollment_bps"), -1),
        ),
        "one_arm_and_its_record": wrong(((*first, "arms"), [{"key": ""}])),
        "unknown_experiment_and_bounds": wrong(
            ((*ranges, 0, "experiment"), "missing"), ((*ranges, 0, "start_bps"), -1)
        ),
        "experiment_twice_and_bounds": wrong((ranges, [span(taken, 0, 10), span(taken, -1, 20)])),
        "experiment_twice_and_empty_range": wrong(
            (ranges, [span(taken, 0, 10), span(taken, 20, 20)])
        ),
        "range_start_and_end": wrong((ranges, [span(taken, -1, 10001)])),
        "overlap_and_next_layer": wrong(
            ((*ranges, 0, "start_bps"), 0),
            ((*ranges, 0, "end_bps"), 10000),
            (("layers", 1, "key"), ""),
        ),
        "duplicate_layer_and_its_ranges": wrong(
            (("layers", 1, "key"), lab()["layers"][0]["key"]), (("layers", 1, "ranges"), None)
        ),
        "duplicate_holdout_and_its_rate": wrong(
            (("holdouts", 1, "key"), lab()["holdouts"][0]["key"]),
            (("holdouts", 1, "held_out_bps"), -1),
        ),
        "unknown_target_and_next_target": wrong((("holdouts", 0, "targets"), ["missing", ""])),
    }


@call("directed.bandit_fault_order", "two faults in one bandit call: the order things are read in")
def directed_bandit_fault_order() -> Any:
    owner = owner_arms()
    cost, clean = number(5, 2.0, 1.0), rate(5, 4)

    def goal(**given: Any) -> Any:
        return weighed(owner, **given)

    return {
        "goal_metric_and_bar_shape": goal(minimize="", require={"clean": {}}),
        "goal_metric_and_require_shape": goal(minimize="", require={}),
        "bar_metric_name_and_bar_shape": goal(minimize="cost", require={"": {}}),
        "same_metric_and_bar_shape": goal(minimize="cost", require={"cost": {}}),
        "same_metric_and_bar_value": goal(minimize="cost", require={"cost": {"at_most": "x"}}),
        "arm_key_and_arm": weighed({"a": 3, "": owner["opus"]}, **CLEAN_90),
        "two_arms_listed_in_reverse": weighed({"b": 3, "a": None}, **CLEAN_90),
        "bar_metric_of_a_and_goal_metric_of_b": weighed(
            {"a": {"cost": cost}, "b": {"clean": clean}}, **CLEAN_90
        ),
        "bar_shape_of_a_and_goal_shape_of_b": weighed(
            arms_of(cost=[cost, {}], clean=[{}, clean]), **CLEAN_90
        ),
        "bar_kind_of_b_and_goal_kind_of_c": weighed(
            arms_of(cost=[cost, cost, clean], clean=[clean, cost, clean]), **CLEAN_90
        ),
    }


@call("directed.metric_names", "a metric name is any nonempty text, looser than an arm key")
def directed_metric_names() -> Any:
    cost = [number(12, 1.0, 0.5), number(12, 1.4, 0.5)]
    clean = [rate(12, 11), rate(12, 12)]

    def named(main_name: str, bar_name: str) -> Any:
        return weighed(
            {
                key: {main_name: cost[index], bar_name: clean[index]}
                for index, key in enumerate("ab")
            },
            minimize=main_name,
            require={bar_name: {"at_least": 0.9}},
        )

    return {
        "plain": named("cost", "clean"),
        "goal_lone_surrogate": named("\ud800", "clean"),
        "bar_lone_surrogate": named("cost", "\udfff"),
        "goal_text_subclass": named(_Text("cost"), "clean"),
        "bar_text_subclass": named("cost", _Text("clean")),
        "spaces_and_nul": named(" ", "\x00"),
    }


@call(
    "directed.revision_escapes", "the revision's text: which characters of an arm key are escaped"
)
def directed_revision_escapes() -> Any:
    five = {"cost": number(5, 2.0, 1.0)}
    characters = {
        "quote": '"',
        "backslash": "\\",
        "slash": "/",
        "backspace": "\b",
        "tab": "\t",
        "line_feed": "\n",
        "form_feed": "\f",
        "carriage_return": "\r",
        "nul": "\x00",
        "unit_separator": "\x1f",
        "delete": "\x7f",
        "line_separator": "\u2028",
        "astral": "\U0001f600",
        "less_than": "<",
    }
    return {
        name: attempt(
            lambda c=character: bandit_weights({f"k{c}": five, "z": five}, minimize="cost")[
                "revision"
            ]
        )
        for name, character in characters.items()
    }


@call(
    "directed.allowance_size", "the rounding allowance follows the largest mean, in any arm order"
)
def directed_allowance_size() -> Any:
    single, many = number(1, 0.3), number(10**12, 1.0, 0.0)
    return {
        "smaller_mean_first": weighed(arms_of(cost=[single, many]), minimize="cost"),
        "larger_mean_first": weighed(arms_of(cost=[many, single]), minimize="cost"),
    }


@call("directed.equal_as_read", "arms equal once a flat metric is levelled share one chance")
def directed_equal_as_read() -> Any:
    # Found by a seeded search: judged on the results as given, e takes the leftover point from c.
    def flat(level: float) -> dict[str, Any]:
        return number(24, level, 0.0)

    first, second = number(12, 1.76, 2.86), number(16, 1.69, 2.78)
    cost = [first, first, second, number(4, 3.98, 1.61), second]
    mins = [flat(1.1), flat(1.1000000000000003), flat(1.1), flat(1.1), flat(1.0999999999999999)]
    return weighed(
        arms_of(cost=cost, mins=mins),
        minimize="cost",
        require={"mins": {"at_most": 1.6500000000000001}},
    )


@call(
    "directed.fallback_total", "the fallback is scaled to the chance that every arm misses the bar"
)
def directed_fallback_total() -> Any:
    # Found by a seeded search: unscaled, the grid's error on a very sure arm moves one point.
    def pair(sure: dict[str, Any], unsure: dict[str, Any]) -> Any:
        cost = [number(20, 1.0, 0.5), number(20, 1.2, 0.5)]
        return weighed(arms_of(cost=cost, clean=[sure, unsure]), **CLEAN_90)

    return {
        "a_billion_beside_16": pair(rate(10**9, 7 * 10**8), rate(16, 13)),
        "a_trillion_beside_33": pair(rate(10**12, 8 * 10**11), rate(33, 30)),
    }


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], CALLS, __doc__))
