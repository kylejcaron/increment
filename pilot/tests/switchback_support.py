"""The adapter of the switchback comparison: today's calls in the surface of ``API.md``, and back.

``cases/generate/switchback_old.py`` runs unedited: the names it imports from today's package are
answered here. Tables come first, today's word on the left. Then the declarations, the call, and
what a saved row says in the new names. The rules, the tally and the report are
``compare_support``'s; the implementation is ``incr``, or the module ``INCR_IMPL_switchback`` names.
"""

import functools
import math
from collections.abc import Mapping, Sequence
from types import SimpleNamespace

import numpy as np
import polars as pl
from scipy import stats

from . import compare_support as shared
from .compare_support import (
    FREE,
    LeftOut,
    NotExpressible,
    Option,
    Outcome,
    Record,
    is_null,
    leave_out,
    number,
)

# The ten saved calls outside the comparison.
SKIPPED_CALLS = dict.fromkeys(
    "doc.refusal_probability_two_arm doc.size_from_pilot doc.several_arms_sizing doc.power_curve "
    "doc.refusal_probability_several_arms doc.window_baseline_from_history".split(),
    "plans or sizes only",
) | dict.fromkeys(
    "read.experiment_json read.other_workflows read.portable_and_tables read.rendered_text".split(),
    "pins an output format",
)
RETIRED = "contrast_references (retired with the variance envelope)"
BETTER = {"increase": "higher", "decrease": "lower"}
CLOCKS = ("forecast_at", "assigned_at")
STEPS = {
    "washout_steps": "washout",
    "observation_steps": "observe",
    "carryover_order": "carryover",
    "burnout_steps": "burnout",
}
METHODS = {
    "switchback_unit_t_approximation": "switchback_unit_t",
    "switchback_block_t": "switchback_block_t",
    "switchback_window_welch_t": "switchback_window_welch_t",
    "switchback_ratio_delta_t": "switchback_ratio_t",
    "switchback_cuped_jackknife_t": "switchback_forecast_t",
}
REFERENCES = {"window_welch_t": "switchback_window_welch_t", "block_t": "switchback_block_t"}
REFERENCES |= {"unit_t_approximation": "switchback_unit_t"}
REFERENCES |= {name: METHODS[name] for name in list(METHODS)[3:]}
# Why a number is missing.
REASONS = {
    "insufficient_windows_per_arm": "too_few_windows",
    "insufficient_replicates": "too_few_repeats",
    "rank_deficient": "constant_covariate",
    "zero_spread": "zero_variance",
    "zero_standard_error": "zero_variance",
    "numeric_range": "not_representable",
    "control_level_unrecorded": "not_representable",
    "relative_unrepresentable": "not_representable",
    "joint_covariance_unrepresentable": "not_representable",
    "joint_covariance_indefinite": "zero_relative_variance",
    "nonpositive_arm_mean": "nonpositive_mean",
}
# A row's columns: ours -> how they are compared, and today's name where it is a copy.
COPIED = {
    "control": "mean_control",
    "diff": "estimate",
    "lift": "lift",
    "units": "n_units",
    "cycles": "n_cycles",
    "blocks": "n_blocks",
    "control_first": "ct_cycles",
    "treatment_first": "tc_cycles",
    "windows_control": "control_windows",
    "windows_treatment": "treated_windows",
    "assigned_control": "assigned_control_windows",
    "assigned_treatment": "assigned_treated_windows",
    "units_left_out": "excluded_units",
}
LEVELS = "diff_lower diff_upper se df lift_lower lift_upper confidence p_value".split()
LABELS = "metric arm control_arm role alternative method reason decided".split()
# What the declaration says of a row under today's names, read from the spec inside the result.
SPOKEN = (
    "randomization_law independence_grain washout_steps observation_steps carryover_order "
    "retained_steps periods_per_cycle treated_periods metric_type comparison value_scale "
    "point_available"
).split()
SHARES = "probability_ct treatment_probability null_abs mean_slope".split()
CYCLES = "minimum_cycles_per_unit maximum_cycles_per_unit".split()
COLUMNS = dict.fromkeys([*list(COPIED)[:3], *LEVELS, *SHARES], "number")
COLUMNS |= dict.fromkeys(CYCLES, "count")
COLUMNS |= dict.fromkeys(list(COPIED)[3:], "count") | dict.fromkeys([*LABELS, *SPOKEN], "label")
UNTESTED = ("inconclusive", "unavailable")

# Saved fields outside the comparison: the first pattern found in the path names the category;
# True marks what the new surface leaves out by design.
OUTSIDE = shared.outside(
    (r"\.pilot:|\.pilots\b", True, "pilot baseline"),
    (r"\.health\b", True, "health check"),
    (r"\.then\b", True, "planning from a pilot"),
    (r"\.assignment_evidence\b", True, "assignment integrity"),
    (r"\.(effects|decisions|metadata|cells|result_frame)\b", True, "other result view"),
    (
        r"\.(stats|declaration_identity|diagnostic_report|undeclared_metric|metrics"
        r"|contrast_references)\b",
        True,
        "panel source internals",
    ),
    (r"\.\$raised\.(code|context)", False, "refusal code and context"),
    (r"\.readout\.\$columns\[", False, "readout column list"),
    (r"\.readout\.\$rows\[", False, "other readout column"),
    (r"\.\$type$", False, "type name"),
    (r"draw_procedure$|procedure$", False, "procedure of a drawn schedule"),
    (r"\.(assignment|identification)\b", False, "declaration echo of a drawn schedule"),
    (
        r"\.(diagnostics?|law)\.(identifying_assumption|integrity_failures)",
        False,
        "a constant, and a list that is always empty",
    ),
)


# Declarations


def law(sequence: Record, window: Mapping, calendar: Mapping | None, periods, shares) -> object:
    """Today's order, window and calendar as one law; ``shares`` names the arm of a single one."""
    incr = shared.importlib.import_module("incr").switchback
    given = {STEPS[name]: value for name, value in window.items()}
    if calendar is not None:
        if isinstance(calendar["step"], str):
            raise NotExpressible("a step length given as text")
        given |= {"first_step": calendar["start"], "step_length": calendar["step"]}
    kwargs, called = sequence.kwargs, sequence.called
    given["shared"] = kwargs.get("independence_unit") == "shared_block"
    treatment = shares[0] if shares else None
    if called == "FixedCountOrder":
        treated = kwargs["treated_periods"]
        if not isinstance(treated, Mapping):
            treated = {treatment or "treatment": treated}
        return incr.FixedCount(periods=periods, treated=treated, **given)
    if periods not in (None, 1 if called == "BernoulliWindowOrder" else 2):
        raise NotExpressible("periods per cycle of a law that fixes them")
    if called == "BernoulliWindowOrder":
        chance = kwargs["probability_treated"]
        if isinstance(chance, Mapping):
            if len(chance) == 1:
                raise NotExpressible("today refuses a mapping with one arm, which now names it")
        elif treatment:
            chance = {treatment: chance}
        return incr.Coin(probability=chance, **given)
    given["shared"] = called == "SharedScheduleOrder"
    chance = kwargs.get("probability_ct", 0.5)
    return incr.Paired(probability=chance, treatment=treatment, **given)


NO_WINDOW = {"washout_steps": 0, "observation_steps": 1}


def declared(called: str, kwargs: dict) -> object:
    """Check one of today's declarations by the law it is a part of; what the script reads of it."""
    if called == "SwitchbackWindow":
        law(Record(nothing, "IndependentBernoulliOrder", {}), kwargs, None, None, None)
        full = {**NO_WINDOW, "carryover_order": 0, "burnout_steps": 0, **kwargs}
        steps = sum(full[name] for name in full if name != "carryover_order")
        return SimpleNamespace(**full, steps_per_period=steps)
    if called == "SwitchbackCalendar":
        law(Record(nothing, "IndependentBernoulliOrder", {}), NO_WINDOW, kwargs, None, None)
    elif called.endswith("Order"):
        treated = kwargs.get("treated_periods")
        counts = treated.values() if isinstance(treated, Mapping) else [treated]
        whole = all(isinstance(count, int) for count in counts)
        grain = kwargs.get("independence_unit", "unit_cycle")
        if grain not in ("unit_cycle", "shared_block"):
            raise NotExpressible("independence_unit other than its two words")
        law(Record(nothing, called, kwargs), NO_WINDOW, None, *_free(called, counts, whole=whole))
    elif called == "SwitchbackAssignment":
        sequence, window = kwargs.get("sequence"), kwargs.get("window")
        if not isinstance(sequence, Record) or not isinstance(window, Record):
            raise NotExpressible("a switchback without a law or a window")
        assignment_law(kwargs, None)
    return None


def _free(called: str, counts: Sequence, *, whole: bool) -> tuple:
    """Periods enough for a fixed count to be judged by itself."""
    if called != "FixedCountOrder":
        return None, None
    return (max(3, sum(counts) + 1) if whole else 3), None


def retired(**kwargs: object) -> None:
    raise NotExpressible(RETIRED)


def nothing(called: str, kwargs: dict) -> None:
    return None


def assignment_law(kwargs: Mapping, shares: Sequence[str] | None) -> object:
    calendar = kwargs.get("calendar")
    return law(
        kwargs["sequence"],
        kwargs["window"].kwargs,
        None if calendar is None else calendar.kwargs,
        kwargs.get("periods_per_cycle"),
        shares,
    )


def named_law(assignment: object, identification: object) -> tuple[object, str]:
    """The law with the arm today's allocation names, and the control.

    There is no allocation any more: one that contradicts the law cannot be written.
    """
    if not isinstance(assignment, Record) or assignment.called != "SwitchbackAssignment":
        raise NotExpressible("another design as a switchback")
    if not isinstance(identification, Record) or identification.called != "Randomized":
        raise NotExpressible("another identification than Randomized")
    if set(identification.kwargs) - {"control_group", "allocation"}:
        raise NotExpressible("Randomized with further options")
    control = identification.kwargs["control_group"]
    shares = identification.kwargs.get("allocation")
    others = [arm for arm in shares or () if arm != control]
    made = assignment_law(assignment.kwargs, others if len(others) == 1 else None)
    several = len(getattr(made, "treated", ())) > 1
    several = several or isinstance(assignment.sequence.probability_treated, Mapping)
    if shares is None:
        if not several and made.name != "coin":
            raise NotExpressible("a two-arm law without an allocation: the law names its arm")
        return made, control
    exact = exposure(made, control)
    close = shares.keys() == exact.keys() and all(
        math.isclose(shares[arm], exact[arm], rel_tol=1e-15) for arm in exact
    )
    if not close:
        raise NotExpressible("an allocation that contradicts the law")
    return made, control


def exposure(made: object, control: str) -> dict[str, float]:
    if made.name == "paired":
        return {control: 0.5, made.treatment: 0.5}
    if made.name == "coin":
        return {control: 1 - sum(made.probability.values()), **made.probability}
    treated = {arm: count / made.periods for arm, count in made.treated.items()}
    return {control: (made.periods - sum(made.treated.values())) / made.periods, **treated}


def as_logged(drawn: object, roles: Sequence[str], backend: str | None) -> object:
    """A drawn schedule's table with the seed on every row, as today's log has it."""
    table = drawn.to_frame("polars")
    seed = pl.lit(drawn.seed, pl.Int64).alias("draw_seed")
    procedure = pl.lit("").alias("draw_procedure")
    first = [name for name in roles if name in table.columns]
    table = table.select(*first, seed, procedure, pl.exclude(*first))
    return {"pandas": table.to_pandas, "pyarrow": table.to_arrow}.get(backend, lambda: table)()


class Drawn(SimpleNamespace):
    """A drawn schedule with the fields the script reads."""


# Results


class Ran:
    """Today's run result: the readout frame, and the notes where today keeps metadata."""

    def __init__(self, result: object) -> None:
        self._result = result

    def readout(self) -> SimpleNamespace:
        def frame(*, backend=None):
            return with_declaration(self._result, backend)

        return SimpleNamespace(to_frame=frame)

    def __getattr__(self, name: str) -> object:
        if name == "metadata":
            return {
                "notes": [
                    [note.code, note.metric, dict(note.details)] for note in self._result.notes
                ]
            }
        raise AttributeError(name) if name.startswith("__") else LeftOut(f"result view: {name}")


class Bound:
    """Today's experiment, reader and panel source at once: an analysis and its diagnostic."""

    context = SimpleNamespace(study_id="frame")

    def __init__(self, check, metrics: object, design: object) -> None:
        self._check, self.metrics, self.design = check, metrics, design
        self.result = self.refused = None  # a refusal of running waits until the script runs

    def __enter__(self) -> "Bound":
        return self

    def __exit__(self, *raised: object) -> None:
        pass

    def close(self) -> None:
        pass

    @functools.cached_property
    def diagnostics(self) -> dict:
        try:
            return Diagnosed(diagnosed(self._check(), self.design))
        except AttributeError as error:  # would read as a missing attribute of the binding
            raise RuntimeError(repr(error)) from error

    def __getattr__(self, name: str) -> object:
        methods = "assignment_evidence contrast_stats declaration_identity diagnostic_report "
        if name in f"{methods}planning_baseline".split():
            return functools.partial(leave_out, f"panel source: {name}")
        raise AttributeError(name) if name.startswith("__") else LeftOut(f"binding: {name}")


class Diagnosed(dict):
    ct_count = property(lambda self: self["ct_cycles"])
    tc_count = property(lambda self: self["tc_cycles"])


def law_of(design: object, arm: str | None = None) -> dict:
    """A schedule's law under today's names; what differs by arm is null without one."""
    law, grain = design.law, "shared_block" if design.law.shared else "unit_cycle"
    scheme = {"fixed_count": "fixed_count", "coin": "bernoulli_window"}.get(law.name)
    out = dict.fromkeys(("probability_ct", "treated_periods", "treatment_probability"))
    out |= {"periods_per_cycle": None, "independence_grain": grain}
    if scheme is None:
        scheme = "shared_schedule" if law.shared else "independent_bernoulli_order"
        out["probability_ct"] = law.probability
    chances = law.treated if scheme == "fixed_count" else law.probability
    if isinstance(chances, Mapping):  # of one arm alone, or of the arm asked for
        only = next(iter(chances)) if len(chances) == 1 else arm
        mine, others = chances.get(only), sum(chances.values())
    else:
        mine, others = chances, chances
    if mine is not None and scheme == "fixed_count":
        control = law.periods - others
        out |= {"treated_periods": mine, "periods_per_cycle": mine + control}
        out["treatment_probability"] = mine / (mine + control)
    elif mine is not None and scheme == "bernoulli_window":
        out |= {"periods_per_cycle": 1, "treatment_probability": mine / (mine + 1 - others)}
    return out | {
        "randomization_law": scheme,
        "washout_steps": law.washout,
        "observation_steps": law.observe,
        "carryover_order": law.carryover,
        "retained_steps": law.observe - law.carryover,
    }


def with_declaration(result: object, backend: str | None) -> object:
    """The full table with what the spec inside the result declares of each row."""
    frame = result.to_frame(detail="full", backend="polars")
    # Today's one reason column says why a sound row has no lift, too.
    reason = pl.coalesce("reason", pl.col("lift_reason").cast(pl.String))
    frame = frame.with_columns(reason=reason)
    metrics = {metric.name: metric for metric in result.spec.metrics}
    said = []
    for row, counts in zip(result.rows, frame.to_dicts(), strict=True):
        margin = metrics[row.metric].margin_diff or 0.0
        better = metrics[row.metric].better
        each = counts["cycles"] // counts["units"] if counts.get("units") else None
        plain = metrics[row.metric].kind != "ratio" and not metrics[row.metric].covariates
        said.append(
            law_of(result.spec.design, row.arm)
            | {
                "metric_type": metrics[row.metric].kind,
                "null_abs": margin if better == "lower" else 0.0 - margin,
                "comparison": f"{row.arm} vs {row.control_arm}",
                "value_scale": {"diff": "absolute"}.get(row.scale, row.scale),
                **dict.fromkeys(CYCLES, each),
                "point_available": row.diff is not None,
                "mean_slope": _slope(result.spec.design.law, counts) if plain else None,
            }
        )
    extra = pl.DataFrame(said, infer_schema_length=None) if said else pl.DataFrame()
    both = pl.concat([frame, extra], how="horizontal")
    default = backend or result.backend
    return {"pandas": both.to_pandas, "pyarrow": both.to_arrow}.get(default, lambda: both)()


def _slope(law: object, counts: Mapping) -> float | None:
    """The mean weight of the realised orders, from the counts in the full table."""
    if law.name != "paired" or law.shared or counts["control_first"] is None:
        return 1.0 if law.name == "fixed_count" else None
    first, other, p = counts["control_first"], counts["treatment_first"], law.probability
    return (first / p + other / (1 - p)) / (2 * (first + other))


def diagnosed(found: object, design: object) -> dict:
    """What ``incr.switchback.check`` says under today's field names, null as today's are."""
    out = dict.fromkeys(list(COPIED.values())[3:])
    out |= {"n_units": found.units, "n_cycles": found.units * found.cycles}
    rests = list(found.arms.values())
    if len(rests) == 1:
        (one,) = rests
        out |= {today: one.get(ours) for ours, today in list(COPIED.items())[3:]}
        if "blocks" in one:  # today counts the whole roster of a shared schedule
            out |= {"n_units": found.units, "n_cycles": found.units * found.cycles}
    else:
        out |= {
            name: rests[0].get(ours)
            for ours, name in (("control_first", "ct_cycles"), ("treatment_first", "tc_cycles"))
        }
        out["n_blocks"] = found.cycles if "blocks" in rests[0] else None
    law = law_of(design)
    periods = {"fixed_count": getattr(design.law, "periods", 0), "bernoulli_window": 1}
    rows = found.units * found.cycles * periods.get(law["randomization_law"], 2)
    out |= law | {"burnout_steps": design.law.burnout, "schedule_complete": True}
    if law["randomization_law"] == "fixed_count":  # a row speaks of its pair, this of the cycle
        out["periods_per_cycle"] = design.law.periods
    elif design.law.name == "coin":
        out["periods_per_cycle"] = 1
    out |= {
        f"{kind}_rows": rows * out[f"{kind}_steps"]
        for kind in ("washout", "observation", "retained", "burnout")
    }
    given = getattr(design.law, "treated", None), getattr(design.law, "probability", None)
    for name, one in zip(("treated_periods", "treatment_probability"), given, strict=True):
        several = isinstance(one, Mapping) and len(one) > 1
        out[f"per_arm_{name}"] = dict(one) if several else None
    return out | {
        "events_before_start": found.events_before,
        "events_after_end": found.events_after,
    }


# The call


class Today(shared.Today):
    """What the script imports from today's package, answered by an implementation of the surface."""

    def __getattr__(self, name: str) -> object:
        if name.startswith("__"):
            raise AttributeError(name)
        if name in DECLARED:
            return lambda **kwargs: Record(self._declare, name, kwargs)
        if name.startswith("UnitCycle"):
            return retired
        if name[:1].isupper():  # MetricSpec, Method, AnalysisPlan and options without counterpart
            return Option(name)
        return functools.partial(leave_out, name)  # planning, health checks, rendering

    def _declare(self, called: str, kwargs: dict) -> object:
        if called == "SwitchbackObservationSchedule":
            units, cycles = kwargs.get("units"), kwargs.get("cycles")
            size = (
                len(units) * cycles
                if isinstance(units, (list, tuple)) and isinstance(cycles, int)
                else 0
            )
            log = np.zeros((max(size, 0), 1), np.int8)  # judges the roster and the cycles alone
            coin = self.impl.switchback.Coin(probability=0.5, shared=False, washout=0, observe=1)
            self.attempt(
                self.impl.switchback.Schedule, coin, log, units=units, cycles=cycles, control="-"
            )
            return None
        if called == "Randomized":
            return None
        return self.attempt(declared, called, kwargs)

    # Metrics and roles

    def _metric(self, spec: object, plan: Mapping | None) -> object:
        if not isinstance(spec, Record):
            raise NotExpressible("a metric given as another value than MetricSpec")
        given = dict(spec.kwargs)
        name, kind = given.pop("name"), given.pop("type", "mean")
        covariate = _covariate(given.pop("decision_method", None))
        better = BETTER.get(given.pop("preferred_direction", None))
        missing = given.pop("missing", "error")
        if kind == "ratio":
            columns = given.pop("numerator"), given.pop("denominator")
        elif kind in ("mean", "conversion"):
            columns = (given.pop("value_column", name),)
        else:
            raise NotExpressible(f"MetricSpec(type={kind!r})")
        if given:
            raise NotExpressible(f"MetricSpec({min(given)}=)")
        if missing not in ("error", "zero"):
            raise NotExpressible(f"MetricSpec(missing={missing!r})")
        options = {"name": name, "covariate": covariate, "better": better}
        # Today takes zero for an absent row on a ratio too, and never uses it.
        options["missing"] = "zero" if missing == "zero" and kind != "ratio" else "refuse"
        if plan is not None:
            options |= plan.get(name, {"role": "secondary"})  # which a switchback refuses, as today
        make = getattr(self.impl, kind)
        return self.attempt(make, *columns, **options)

    def _roles(self, plan: Record | None, names: Sequence[str]) -> tuple[Mapping | None, dict]:
        """An ``AnalysisPlan`` as options of each metric, and as keywords of the call."""
        if plan is None:
            return None, {}
        given = dict(plan.kwargs)
        lists = {
            key: _entries(given.pop(key, None)) for key in ("primary", "secondaries", "guardrails")
        }
        call = {key: given.pop(key) for key in ("alpha", "alternative") if key in given}
        if given:
            raise NotExpressible(f"AnalysisPlan({min(given)}=)")
        roles = {"primary": "primary", "secondaries": "secondary", "guardrails": "guardrail"}
        found: dict[str, dict] = {}
        for key, entries in lists.items():
            for name, entry in entries:
                if name in found or name not in names:
                    raise NotExpressible("a plan that names a metric twice, or one not declared")
                margins = {"margin": "margin_lift", "margin_abs": "margin_diff"}
                if set(entry) - {"metric", *margins}:
                    raise NotExpressible(
                        f"ExperimentMetric({min(set(entry) - {'metric', *margins})}=)"
                    )
                options = {margins[k]: v for k, v in entry.items() if k in margins}
                found[name] = {"role": roles[key], **options}
        return found, call

    def metrics(self, given: object, plan: Record | None) -> tuple[list, dict]:
        if isinstance(given, Mapping):
            given = [Option("MetricSpec")(name=name, type=kind) for name, kind in given.items()]
        if not isinstance(given, (list, tuple)):
            raise NotExpressible("metrics given as another value than a list")
        names = [spec.kwargs["name"] for spec in given if isinstance(spec, Record)]
        roles, call = self._roles(plan, names)
        return [self._metric(spec, roles) for spec in given], call

    # The schedule

    def keywords(self, frame: object, binding: Mapping) -> dict:
        """Today's ``from_switchback_frame`` call as the keywords of ``incr.analyze``."""
        given = dict(binding)
        if given.pop("contrast_references", None) is not None:
            raise NotExpressible(RETIRED)
        metrics, call = self.metrics(given.pop("metrics"), given.pop("plan", None))
        log, table = given.pop("schedule", None), given.pop("pre_assignment_forecasts", None)
        roles = {
            key: given.pop(key, None)
            for key in ("unit", "cycle", "period", "group", "step", "timestamp")
        }
        declaration = {key: given.pop(key, None) for key in ("assignment", "identification")}
        given.pop("experiment_id", None)
        if given:
            raise NotExpressible(f"from_switchback_frame({min(given)}=)")
        if log is not None and not isinstance(log, (Record, Drawn)):
            raise NotExpressible("a schedule given as another value")
        if isinstance(log, Drawn):
            for key, value in declaration.items():
                if value is not None and same_kwargs(value) != same_kwargs(getattr(log, key)):
                    raise NotExpressible("a drawn schedule under another declaration")
                declaration[key] = getattr(log, key)
            roles |= {k: roles[k] or c for k, c in zip(ROLES, log.columns, strict=True)}
        if None in declaration.values():
            raise NotExpressible("a schedule without a law or a control")
        made, control = named_law(**declaration)
        design = self._schedule(made, control, log, roles)
        zero = {m.name for m in metrics if m.missing == "zero"}
        complete = set(log.complete_event_metrics or ()) if log is not None else set()
        ratios = {m.name for m in metrics if m.kind == "ratio"}
        if zero != complete - ratios:
            raise NotExpressible("missing='zero' without the same name in complete_event_metrics")
        adjusted = any(m.covariates for m in metrics)
        if table is not None and not adjusted:
            raise NotExpressible("a forecast table that no metric reads")
        if table is not None:
            frame, design = self._joined(frame, design, table)
        return {"data": frame, "design": self.attempt(design), "metrics": metrics, **call}

    def _schedule(self, made: object, control: str, log: object, roles: Mapping):
        for key in ("unit", "cycle", "group"):
            if roles[key] is None and not (key == "cycle" and roles["timestamp"]):
                raise NotExpressible(f"{key} without a name")
        optional = made.name == "coin", made.name == "coin" and made.steps == 1
        for key, may in zip(("period", "step"), optional, strict=True):
            if roles[key] is None and not may and roles["timestamp"] is None:
                raise NotExpressible(f"{key} without a name")
        if roles["timestamp"] is not None and roles["step"] is not None:
            raise NotExpressible("a step column beside timestamps")
        if any(not isinstance(name, str) for name in roles.values() if name is not None):
            raise NotExpressible("a column given as another value than its name")
        given = {
            ours: roles[today] for ours, today in zip(OURS, TODAYS, strict=True) if roles[today]
        }
        given = {"period": "(no period)", "step": "(no step)"} | given
        make = self.impl.switchback.Schedule
        if log is None:
            return functools.partial(make, made, control=control, **given)
        about = {"units": log.units, "cycles": log.cycles}
        return functools.partial(make, made, log.assignments, control=control, **about, **given)

    def _joined(self, frame: object, design: functools.partial, table: object) -> tuple:
        """The forecasts joined to the log, or to the rows when there is none; nothing is lost."""
        names = design.keywords
        log = design.args[1] if len(design.args) > 1 else None
        onto = frame if log is None else log
        try:
            one, other = pl.DataFrame(onto), pl.DataFrame(table)
        except Exception:
            raise NotExpressible("a forecast table that no library can join") from None
        keys = [names[k] for k in ("unit", "cycle", "period") if names[k] in other.columns]
        if any(names[k] not in other.columns for k in ("unit", "cycle")) or len(
            set(other.columns)
        ) < len(other.columns):
            raise NotExpressible("a forecast table without the keys to join it by")
        if [one.schema[k] for k in keys] != [other.schema[k] for k in keys]:
            raise NotExpressible("a forecast table whose keys have another type")
        fresh = [name for name in other.columns if name in keys or name not in one.columns]
        both = one.join(
            other.select(fresh), on=keys, how="full", coalesce=True, maintain_order="left"
        )
        both = _as(onto, both)
        if log is None:
            return both, design
        return frame, functools.partial(design.func, design.args[0], both, **names)

    # The entry points

    def from_switchback_frame(self, frame: object, **binding: object) -> tuple[Bound, Bound]:
        given = self.keywords(frame, binding)
        data, design = given.pop("data"), given["design"]
        check = functools.partial(self.attempt, self.impl.switchback.check, data, design=design)
        bound = Bound(check, binding["metrics"], design)
        try:
            bound.result = self.attempt(self.impl.analyze, data, **given)
        except Exception as refused:
            # Today two refusals come only when the analysis runs, its diagnostic still on offer.
            if (getattr(refused, "code", ""), getattr(refused, "field", "")) not in LATE:
                raise
            bound.refused = refused
        return bound, bound

    def from_switchback_panel(self, frame: object, **binding: object) -> Bound:
        return self.from_switchback_frame(frame, **binding)[0]

    def run(self, experiment: Bound, reader: Bound, **options: object) -> Ran:
        if options:
            raise LeftOut(f"run({min(options)}=)")
        if experiment.refused is not None:
            raise experiment.refused
        self.analyses.append(experiment.result)
        return Ran(experiment.result)

    def assignment_diagnostic(self, experiment: Bound, reader: Bound) -> dict:
        return experiment.diagnostics

    def draw_switchback_schedule(
        self, assignment: object, identification: object, **options: object
    ) -> Drawn:
        backend, given = options.pop("backend", None), dict(options)
        made, control = named_law(assignment, identification)
        complete = given.pop("complete_event_metrics", ())
        names = {k: given.pop(k, k) for k in ROLES}
        ours = {"arm" if k == "group" else k: name for k, name in names.items()}
        reserved = {"draw_seed", "draw_procedure"} & set(names.values())
        if reserved or not isinstance(complete, (list, tuple)):
            raise NotExpressible("columns the schedule no longer has, or no list of feeds")
        dated = {"time": "(time)"} if made.first_step is not None else {}
        drawn = self.attempt(
            self.impl.switchback.draw, made, control=control, **given, **ours, **dated
        )
        return Drawn(
            assignments=as_logged(drawn, tuple(names.values()), backend),
            units=drawn.units,
            cycles=drawn.cycles,
            complete_event_metrics=tuple(sorted(complete)),
            seed=drawn.seed,
            draw_attempts=drawn.attempts,
            procedure=None,
            columns=tuple(names.values()),
            assignment=assignment,
            identification=identification,
        )


DECLARED = (
    "SwitchbackAssignment SwitchbackWindow SwitchbackCalendar SwitchbackObservationSchedule "
    "IndependentBernoulliOrder SharedScheduleOrder FixedCountOrder BernoulliWindowOrder Randomized"
).split()
ROLES = ("unit", "cycle", "period", "group")
TODAYS = ("unit", "cycle", "period", "group", "step", "timestamp")
OURS = ("unit", "cycle", "period", "arm", "step", "time")
LATE = (("not_representable", "interval"), ("unsupported_schedule", "arm"))


def _entries(value: object) -> list[tuple[str, Mapping]]:
    """A list of a plan as names with their options."""
    out = []
    for entry in [] if value is None else value if isinstance(value, (list, tuple)) else [value]:
        if isinstance(entry, Record) and entry.called == "ExperimentMetric":
            out.append((entry.kwargs["metric"], entry.kwargs))
        elif isinstance(entry, str):
            out.append((entry, {}))
        else:
            raise NotExpressible("a plan entry that is no metric")
    return out


def _covariate(method: object) -> str | None:
    """The forecast column of ``Method.cuped(covariates=<column>)``, the one method expressible."""
    if method is None:
        return None
    called = getattr(method, "called", type(method).__name__)
    kwargs = getattr(method, "kwargs", {})
    if called != "Method.cuped" or set(kwargs) != {"covariates"}:
        raise NotExpressible(f"decision_method={called}({', '.join(map(str, kwargs))})")
    if not isinstance(kwargs["covariates"], str):
        raise NotExpressible("decision_method=Method.cuped(covariates=<not one column>)")
    return kwargs["covariates"]


def same_kwargs(value: object) -> object:
    """A declaration as what was written, to tell two apart."""
    return (
        repr({k: same_kwargs(v) for k, v in value.kwargs.items()})
        if isinstance(value, Record)
        else repr(value)
    )


def _as(like: object, frame: pl.DataFrame) -> object:
    """A polars frame in the library of another table."""
    library = type(like).__module__.split(".")[0]
    return {"pandas": frame.to_pandas, "pyarrow": frame.to_arrow}.get(library, lambda: frame)()


# What a saved row says in the new names


def new_row(row: Mapping) -> dict:
    """The expected row. The two bounds of a one-sided window, ratio or adjusted row are now both
    shown, and a paired row now shows its p-value: today says nothing about either.
    """
    get = {name: None if is_null(value) else value for name, value in row.items()}.get
    out = {ours: get(today) for ours, today in COPIED.items()}
    out |= {
        "metric": get("metric"),
        "arm": get("treatment_group"),
        "control_arm": get("control_group"),
    }
    out |= {"alternative": get("alternative"), "method": METHODS.get(get("method"))}
    out["role"] = None if get("role") == "unassigned" else get("role")
    tested, level = get("lb") is not None or get("ub") is not None, number(get("alpha"))
    one_sided = get("alternative") != "two-sided"
    out["confidence"] = f"float:{1 - level * (1 + one_sided)!r}" if tested else None
    ends = {"diff_lower": get("lb"), "diff_upper": get("ub")}
    if tested and get("open_side"):
        shut, other = ("lb", "diff_upper") if get("open_side") == "upper" else ("ub", "diff_lower")
        ends[other] = f"float:{2 * number(get('estimate')) - number(get(shut))!r}"
    out |= ends | {"lift_lower": get("lift_lb"), "lift_upper": get("lift_ub")}
    out |= {"se": get("standard_error") if tested else None, "df": get("dof") if tested else None}
    out["p_value"] = get("p_value") or (_p_value(get) if tested else None)
    out |= {name: get(name) for name in (*SPOKEN, *SHARES)}
    out |= {name: FREE if get(name) is None else get(name) for name in CYCLES}
    if get("estimate") is None:
        out["mean_slope"] = FREE
    reason = get("failure_context.$json.reason") or get("relative_unavailable_reason")
    out["reason"] = REASONS.get(reason, reason)
    if reason is None and get("lift") is not None and get("lift_lb") is None:
        out["reason"] = "disconnected_interval"  # today says nothing of a lift without ends
    if reason == "zero_denominator" and number(get("mean_control")) == 0.0:
        out["reason"] = "nonpositive_mean"  # the lift's denominator, not a ratio's
    out["decided"] = _decided(get) if tested else None
    if get("failure_context.$json.reason") == "unobserved_response":
        counts = ("windows", "assigned", "units", "cycles", "blocks")
        out |= {name: FREE for name in COPIED if name.startswith(counts) and out[name] is None}
        if out["method"] == "switchback_window_welch_t" and get("control_windows") is None:
            # Of several arms: today counts every cycle here, and on other rows those of the pair.
            out |= {"cycles": FREE, "blocks": FREE}
    return out


def _p_value(get) -> str:
    """The p-value that a row's estimate, error and degrees of freedom imply: today omits it."""
    away = number(get("estimate")) - number(get("null_abs"))
    t, df = away / number(get("standard_error")), number(get("dof"))
    tail = {"greater": t, "less": -t}.get(get("alternative"), abs(t))
    sides = 2 if get("alternative") == "two-sided" else 1
    return f"float:{float(sides * stats.t.sf(tail, df))!r}"


def _decided(get) -> bool:
    """Whether today's row rejects its null: by its interval, which every row has."""
    null = number(get("null_abs"))
    low, high = number(get("lb")), number(get("ub"))
    above, below = low is not None and low > null, high is not None and high < null
    return {"greater": above, "less": below}.get(get("alternative"), above or below)


# Differences the unit's report lists, each with why.
NAMED = "a coin with one chance names its arm 'treatment' where nothing else does"
WIDER = "exact sums have no limit of 64 bits or of a float before the estimate is rounded"
PRECISE = "contrasts are compared exactly: they differ past a float's digits, and today reads none"
EXACT = "the lift's set is read from exact moments; today reads it from rounded ones"
TEXT = "text that spells numbers is a mean's outcome on a calendar too, as it is off one"


class Switchback(shared.Unit):
    name, module = "switchback", "incr"
    promises = ("analyze", "switchback.draw", "switchback.check", "switchback.Schedule")
    adapter = Today
    key = ("metric", "arm")
    columns, outside, skipped = COLUMNS, OUTSIDE, SKIPPED_CALLS
    # Today calls a fault of the forecast table or of a metric's option unsupported; here a fault
    # of the data is one of the data, and a column that is not there is an argument.
    allowed = {
        "draw.window_laws": {r"omitted_allocation\.\$raised": NAMED},
        "calendar.value_kinds": {
            r"(integer_step_total_overflows|pandas_object_all_missing)\.\$raised": WIDER,
        },
        "metric.numeric_extremes": {
            r"(centered_reduction|shared_block)_overflow\.\$raised": WIDER,
            r"int64_total_exceeds_int64\.readout": PRECISE,
            r"control_opposite_signs|control_level_(opposite_signs|unrepresentable)": EXACT,
        },
        "metric.large_integers": {r"independent\.readout.*\.(lift_|reason)": EXACT},
        "doc.pilot_unequal_order": {r"readout\[orders\|treatment\]\.reason": EXACT},
        "refuse.values": {r"sum_overflow\.\$raised": WIDER},
        "refuse.roles_and_calendars": {r"text_metric\.\$raised": TEXT},
    }
    refusals = {
        "source.frame.switchback.metric": (
            "InvalidData",
            "InvalidArgument",
            "Unsupported",
            "OutOfRange",
        ),
        # A choice that no switchback has, whatever its class was.
        "source.frame.switchback.schedule": ("InvalidData", "InvalidArgument"),
    }

    def expected(self, saved: Mapping, site: str, rows: dict[int, dict]) -> dict[int, dict]:
        return {index: new_row(row) for index, row in rows.items()}

    def outside_of(self, saved: Mapping, key: str) -> tuple | None:
        row = self.rows.match(key)
        if row:  # every column of a readout is compared under its new name, or not at all
            return (None, False, "other readout column")
        return super().outside_of(saved, key)

    def _tables(self, flat: Mapping) -> dict:
        tables = super()._tables(flat)
        for rows in tables.values():
            for row in rows.values():
                if "finding" in row:
                    for name in COPIED:  # a count that no row of the call has is no column
                        row.setdefault(name, None)
                    row["decided"] = (
                        None
                        if row["finding"] == "unavailable"
                        else row["finding"] != "inconclusive"
                    )
        return tables

    def check_table(
        self, out: Outcome, saved: Mapping, new: Mapping, site: str, rows: Mapping
    ) -> None:
        """The notes: which approximations the tests rest on, few windows, units left out, and
        where a metric lacks a measurement."""
        start = site.removesuffix("readout") + "metadata.notes["
        notes: dict[str, dict] = {}
        for key, value in new.items():
            if key.startswith(start):
                index, _, name = key[len(start) :].partition("]")
                notes.setdefault(index, {})[name] = value
        by_code: dict[str, list[dict]] = {}
        for note in notes.values():
            by_code.setdefault(note["[0]"], []).append(note)
        for index, row in rows.items():
            self._check_gap(out, f"{site}[{index}]", row, by_code)
        wanted = {
            REFERENCES[str(value)]
            for row in rows.values()
            for name, value in row.items()
            if name.startswith("advisories.") and name.endswith("context.reference")
        }
        (told,) = by_code.get("approximate_t", [{}]) or [{}]
        got = set(filter(None, str(told.get("[2].methods", "")).split(", ")))
        out.check(f"{site}: approximations", sorted(wanted), sorted(map(str, got)))

    def _check_gap(self, out: Outcome, name: str, row: Mapping, notes: Mapping) -> None:
        start = "failure_context.$json."
        if row.get(f"{start}reason") != "unobserved_response":
            return
        told = [n for n in notes.get("unobserved_response", ()) if n["[1]"] == row["metric"]]
        told = [n for n in told if n["[2].arm"] == row.get(f"{start}arm", n["[2].arm"])]
        two_arms = f"{start}first_missing_key[1]"
        first = [
            row.get(two_arms),
            row.get(f"{start}first_missing_key[2]"),
            row.get(f"{start}first_missing_key[3]"),
        ]
        if first[0] is None:
            return
        out.check(
            f"{name}: first gap",
            first,
            [told[0][f"[2].{k}"] for k in ("cycle", "period", "step")] if told else None,
        )

    def check_call(self, out: Outcome, saved: Mapping, new: Mapping, live: tuple | None) -> None:
        """Today warns of few windows and of units left out; here both are notes.

        Beside rows without a number the two differ, and there is nothing to be careful with.
        """
        codes = {"few_minority_windows": "few_windows", "excluded_units": "units_left_out"}
        warned = {
            codes.get(str(value).rsplit(".", 1)[-1])
            for key, value in saved.items()
            if key.startswith("warnings[") and key.endswith("[1]")
        }
        told = {
            str(value)
            for key, value in new.items()
            if ".metadata.notes[" in key and key.endswith("][0]")
        }
        shared = set(codes.values())
        estimates = (value for key, value in saved.items() if key.endswith(".estimate"))
        if all(value in (None, "float:nan") for value in estimates):
            shared = set()
        out.check("warnings", sorted(warned & shared), sorted(told & shared))

    def example(self, rows: int) -> functools.partial:
        """A two-arm panel of 12 cycles, two periods and three steps a unit, with four metrics."""
        script, units, copies = self.reference().script, min(rows // 72, 14), max(rows // 1_008, 1)
        assignment = script.independent(0.5, washout=1, observation=2)
        orders = ("treatment", "control"), ("control", "treatment")
        arms = {(f"u{u:02d}", c): orders[(u + c) % 2] for u in range(units) for c in range(12)}
        frames = script.split(script.rows_for(assignment, arms))
        observations, forecasts = (
            pl.concat([frame.with_columns(pl.col("unit") + f".{n}") for n in range(copies)])
            for frame in frames
        )
        plan = script.AnalysisPlan(primary=list(script.FULL_NAMES))
        binding = {**script.ROLES, "metrics": script.FULL, "plan": plan, "assignment": assignment}
        binding |= {"identification": script.HALF, "pre_assignment_forecasts": forecasts}
        keywords = self.today.keywords(observations, binding)
        return functools.partial(self.implementation.analyze, **keywords)


UNIT = Switchback()
# What the switchback tests use.
reference, live, compared_calls = UNIT.reference, UNIT.live, UNIT.compared_calls
same, imported = shared.same, shared.imported
