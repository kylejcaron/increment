"""The adapter of the switchback comparison: today's calls in the surface of ``SPEC-switchback.md``.

The implementation is the module named by ``INCR_SWITCHBACK`` (default ``incr.switchback``). The
rules, the tally and the report are ``compare_support``'s; here are the stand-ins for the names
``cases/generate/switchback_old.py`` imports, the row key, the compared columns and what only this
unit compares: advisories, reason codes, warnings and the diagnostic.
"""

import functools
import importlib
import json
import re
import types
from collections.abc import Mapping

import polars as pl

from . import compare_support as shared
from .compare_support import (
    LeftOut,
    NotExpressible,
    Option,
    Outcome,
    Record,
    is_null,
    leave_out,
    unwrap,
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
DECLARATIONS = (
    "SwitchbackAssignment SwitchbackWindow SwitchbackCalendar SwitchbackObservationSchedule "
    "IndependentBernoulliOrder SharedScheduleOrder FixedCountOrder BernoulliWindowOrder Randomized "
    "UnitCycleTApproximation UnitCycleVarianceEnvelope"
).split()
# A field of UnitCycleVarianceEnvelope; given as a plain mapping when the surface has no such class.
PROVENANCE = "ProspectiveAssumptionProvenance"
PLAN = {"alpha", "alternative", "primary", "secondaries", "guardrails"}
# Today's diagnostic fields, read by attribute; integrity_failures is not compared.
DIAGNOSTIC = (
    "probability_ct randomization_law independence_grain schedule_complete n_units n_cycles "
    "ct_cycles tc_cycles n_blocks washout_steps observation_steps retained_steps washout_rows "
    "burnout_rows observation_rows retained_rows carryover_order burnout_steps "
    "identifying_assumption events_before_start events_after_end per_arm_treated_periods "
    "per_arm_treatment_probability periods_per_cycle treated_periods treatment_probability "
    "control_windows treated_windows assigned_control_windows assigned_treated_windows "
    "excluded_units"
).split()
# Methods of today's panel source that the surface leaves out.
SOURCE_METHODS = (
    "assignment_evidence contrast_stats declaration_identity diagnostic_report planning_baseline"
).split()
ABSENT = "<absent>"

# The compared columns of a result row, by how they are compared.
NUMBERS = (
    "estimate standard_error dof lb ub p_value stat_sig lift lift_lb lift_ub mean_control "
    "mean_slope alpha effective_alpha null_abs residual_p_value residual_cutoff "
    "refusal_probability_upper probability_ct treatment_probability"
).split()
COUNTS = (
    "n_units n_cycles n_blocks ct_cycles tc_cycles minimum_cycles_per_unit "
    "maximum_cycles_per_unit periods_per_cycle treated_periods retained_steps washout_steps "
    "observation_steps carryover_order control_windows treated_windows assigned_control_windows "
    "assigned_treated_windows excluded_units"
).split()
LABELS = (
    "metric metric_type treatment_group control_group comparison alternative role method "
    "reference estimand randomization_law independence_grain open_side residual_side "
    "value_scale point_available relative_unavailable_reason"
).split()
KINDS = {
    **dict.fromkeys(NUMBERS, "number"),
    **dict.fromkeys(COUNTS, "count"),
    **dict.fromkeys(LABELS, "label"),
}
# Saved columns compared in a derived form: the failure reason code and the advisories of a row.
DERIVED = re.compile(
    r"^(failure_context(\.\$json\.reason)?|advisories\.\$json(\[\d+\]\.(code|context\.reference))?)$"
)
WARNED = re.compile(r"^warnings\[\d+\]\[1\]$")
# Named exemption: the diagnostic computes the estimates but no interval, so it answers where only
# an interval is too large to hold and today's binding had already refused. Today's code for that
# refusal, and the class ``analyze`` raises. No saved or directed case reaches it; the summary
# prints any that does.
DIAGNOSE_ANSWERS_OVERFLOW = ("source.frame.switchback.numeric", "OutOfRange")
ALONE = {"diagnose": "answered"}  # marks a refusal of ``analyze`` that ``diagnose`` did not share
REPEATS = re.compile(r"\b14\b")  # the advisory's sentence about fewer than 14 independent repeats
# Saved fields outside the comparison: the first pattern found in the path names the category;
# True marks what the spec leaves out by design.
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
    (r"\.integrity_failures$", False, "integrity_failures"),
    (r"\.(assignment|identification)\b", False, "declaration echo of a drawn schedule"),
    (r"procedure$", False, "procedure identifier"),
)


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


def _plan(plan: Record | None) -> dict:
    """An ``AnalysisPlan`` as the five plan keywords; no plan is no keyword."""
    out = {}
    for key, value in (plan.kwargs if plan is not None else {}).items():
        if key not in PLAN:
            raise NotExpressible(f"AnalysisPlan({key}=)")
        entries = value if isinstance(value, (list, tuple)) else [value]
        entries = [_plan_entry(entry, mapping=key == "guardrails") for entry in entries]
        out[key] = entries if isinstance(value, (list, tuple)) else entries[0]
    return out


def _plan_entry(entry: object, *, mapping: bool) -> object:
    """An ``ExperimentMetric`` as a mapping of the fields given, or the bare name of a metric."""
    if not isinstance(entry, Record):
        return entry
    extra = sorted(set(entry.kwargs) - {"metric", "margin", "margin_abs"})
    if entry.called != "ExperimentMetric" or extra:
        raise NotExpressible(f"{entry.called}({''.join(extra[:1])}=)")
    return dict(entry.kwargs) if mapping or len(entry.kwargs) > 1 else entry.kwargs["metric"]


class Diagnosed(dict):
    """A diagnostic read by attribute into today's field names, with today's item access."""

    ct_count = property(lambda self: self["ct_cycles"])
    tc_count = property(lambda self: self["tc_cycles"])


def _notes(advisories: object) -> str:
    """Advisories as one comparable line: ``code (reference)`` for each, in the order given."""
    return "; ".join(f"{code} ({reference})" for code, reference in advisories)


class Ran:
    """Today's run result: the readout frame and, where today keeps metadata, the advisories."""

    def __init__(self, result: object) -> None:
        self._result = result

    def readout(self) -> types.SimpleNamespace:
        frame = functools.partial(self._result.to_frame, detail="full")
        return types.SimpleNamespace(to_frame=lambda *, backend=None: frame(backend=backend))

    def __getattr__(self, name: str) -> object:
        if name == "metadata":
            given = self._result.advisories
            return {"advisories": _notes((note["code"], note["reference"]) for note in given)}
        raise AttributeError(name) if name.startswith("__") else LeftOut(f"result view: {name}")


class Bound:
    """Today's experiment, reader and panel source at once: an analysis and its diagnostic."""

    context = types.SimpleNamespace(study_id="frame")

    def __init__(self, diagnose, metrics: object) -> None:
        self._diagnose, self.metrics = diagnose, metrics
        self.result = self.refused = None  # a refusal waits here until the script runs or closes
        self.warned: list[Warning] = []  # as do the warnings: today emits them when it runs

    def __enter__(self) -> "Bound":
        return self

    def __exit__(self, *raised: object) -> None:
        if raised[0] is None:
            self.close()

    def close(self) -> None:
        refused, self.refused = self.refused, None
        if refused is not None:
            raise refused

    @functools.cached_property
    def diagnostics(self) -> Diagnosed:
        try:
            diagnostic = self._diagnose()
        except AttributeError as error:  # would read as a missing attribute of the binding
            raise RuntimeError(repr(error)) from error
        return Diagnosed((name, getattr(diagnostic, name, ABSENT)) for name in DIAGNOSTIC)

    def __getattr__(self, name: str) -> object:
        if name in SOURCE_METHODS:
            return functools.partial(leave_out, f"panel source: {name}")
        raise AttributeError(name) if name.startswith("__") else LeftOut(f"binding: {name}")


class Today(shared.Today):
    """What the script imports from today's package, answered by an implementation of the surface."""

    def __getattr__(self, name: str) -> object:
        if name.startswith("__"):
            raise AttributeError(name)
        if name in DECLARATIONS or name == PROVENANCE:
            return lambda **kwargs: Record(self._declare, name, kwargs)
        if name[:1].isupper():  # MetricSpec, Method, AnalysisPlan and options without counterpart
            return Option(name)
        return functools.partial(leave_out, name)  # planning, health checks, rendering

    def _declare(self, name: str, kwargs: dict) -> object:
        if name == PROVENANCE and not hasattr(self.impl, name):
            return dict(kwargs)
        return self.attempt(getattr(self.impl, name), **unwrap(kwargs))

    def _metric(self, spec: object) -> object:
        """A ``MetricSpec`` as an incr metric, with ``metric(...)`` options when it has any."""
        if not isinstance(spec, Record):
            return spec
        given = dict(spec.kwargs)
        name, kind = given.pop("name"), given.pop("type", "mean")
        covariate = _covariate(given.pop("decision_method", None))
        options = {
            key: given.pop(key) for key in ("preferred_direction", "missing") if key in given
        }
        if kind == "ratio":
            columns = given.pop("numerator"), given.pop("denominator")
        elif kind in ("mean", "conversion"):
            columns = (given.pop("value_column", name),)
        else:
            raise NotExpressible(f"MetricSpec(type={kind!r})")
        if given:
            raise NotExpressible(f"MetricSpec({min(given)}=)")
        base = getattr(importlib.import_module("incr"), kind)(
            *columns, covariate=covariate, name=name
        )
        return self.impl.metric(base, **options) if options else base

    def keywords(self, binding: Mapping) -> dict:
        """Today's ``from_switchback_frame`` keywords as the keywords of ``analyze``."""
        given = dict(binding)
        plan, metrics = _plan(given.pop("plan", None)), given.pop("metrics")
        if isinstance(metrics, (list, tuple)):
            metrics = [self._metric(spec) for spec in metrics]
        return {**unwrap(given), "metrics": metrics, **plan}

    def from_switchback_frame(self, frame: object, **binding: object) -> tuple[Bound, Bound]:
        kwargs = self.keywords(binding)
        data = {key: value for key, value in kwargs.items() if key not in PLAN}
        diagnose = functools.partial(self.attempt, self.impl.diagnose, frame, **data)
        bound, emitted = Bound(diagnose, binding["metrics"]), len(self.warned)
        try:
            bound.result = self.attempt(self.impl.analyze, frame, **kwargs)
            self.analyses.append((bound.result, diagnose))
            bound.warned, self.warned[emitted:] = self.warned[emitted:], []
        except Exception as refused:
            del self.warned[emitted:]
            # Today binds first and may refuse only when it runs, the diagnostic still on offer.
            # So a refusal of ``analyze`` that ``diagnose`` does not share waits for the run.
            try:
                _ = bound.diagnostics
            except Exception:
                raise refused from None
            bound.refused = refused
            if not PLAN & kwargs.keys() and not hasattr(refused, "context"):
                refused.context = ALONE  # the script records it beside the refusal
        return bound, bound

    def from_switchback_panel(self, frame: object, **binding: object) -> Bound:
        bound = self.from_switchback_frame(frame, **binding)[0]
        bound.close()
        return bound

    def run(self, experiment: Bound, reader: Bound, **options: object) -> Ran:
        if options:
            raise LeftOut(f"run({min(options)}=)")
        experiment.close()
        self.warned += experiment.warned
        return Ran(experiment.result)

    def assignment_diagnostic(self, experiment: Bound, reader: Bound) -> Diagnosed:
        return experiment.diagnostics

    def draw_switchback_schedule(
        self, assignment: object, identification: object, **options: object
    ) -> object:
        drawn = unwrap(assignment), unwrap(identification)
        return self.attempt(self.impl.draw_schedule, *drawn, **options)


class Switchback(shared.Unit):
    name, module, variable = "switchback", "incr.switchback", "INCR_SWITCHBACK"
    promises = ("analyze", "diagnose", "metric", "draw_schedule")
    adapter = Today
    key = ("metric", "treatment_group")
    columns, derived, outside, skipped = KINDS, DERIVED, OUTSIDE, SKIPPED_CALLS

    def check_table(
        self, out: Outcome, saved: Mapping, new: Mapping, site: str, rows: Mapping
    ) -> None:
        """Today's rows each carry their pair's advisories: the analysis has the distinct ones."""
        if not any(key.startswith("advisories") for row in rows.values() for key in row):
            return
        notes = {
            (code.rsplit(".", 1)[-1], str(row.get(f"advisories.$json[{index}].context.reference")))
            for row in rows.values()
            for index in range(len(row))
            if (code := row.get(f"advisories.$json[{index}].code")) is not None
        }
        got = new.get(site.removesuffix("readout") + "metadata.advisories", "<missing>")
        out.check(f"{site}: advisories", _notes(sorted(notes)), got)

    def check_row(self, out: Outcome, name: str, saved: Mapping, new: Mapping) -> None:
        """The reason begins with today's failure reason code; its wording after that is free."""
        if any(key.startswith("failure_context") for key in saved):
            code, got = saved.get("failure_context.$json.reason"), new.get("reason", "<missing>")
            equal = is_null(got) if code is None else isinstance(got, str) and got.startswith(code)
            out.check(f"{name}.reason", code and f"{code}...", got, equal=equal)

    def check_call(self, out: Outcome, saved: Mapping, new: Mapping, live: tuple | None) -> None:
        warned = [getattr(note, "code", "<no code>") for note in self.today.warned]
        codes = {str(value).rsplit(".", 1)[-1] for key, value in saved.items() if WARNED.match(key)}
        out.check("warnings", sorted(codes), sorted(set(warned)))
        # ``diagnose`` binds as today does without a plan, so it refuses whatever today's binding
        # refuses: a refusal of ``analyze`` alone, no plan given, must be one today raises on running.
        for key, value in new.items():
            site = key.removesuffix(".$raised.context.diagnose").removesuffix(".run")
            if site == key or value != ALONE["diagnose"] or f"{site}.run{shared.REFUSED}" in saved:
                continue
            raised = new.get(f"{site}{shared.REFUSED}") or new.get(f"{site}.run{shared.REFUSED}")
            if (saved.get(f"{site}.$raised.code"), raised) == DIAGNOSE_ANSWERS_OVERFLOW:
                out.named.append(site)
                continue
            wanted = "refuses, as today's binding does before any diagnostic"
            out.check(f"{site}: diagnose", wanted, "answers; analyze alone refuses")
        if live is not None:
            _compare_notes(
                out, *live, self.today.warned, [result for result, _ in self.today.analyses]
            )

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
        keywords = self.today.keywords(binding)
        return functools.partial(self.implementation.analyze, observations, **keywords)


def _content(note: Warning, key: str) -> object:
    """One structured fact of a reliability warning: an entry of its ``context``, or an attribute."""
    context = getattr(note, "context", None)
    return (
        context[key]
        if isinstance(context, Mapping) and key in context
        else getattr(note, key, ABSENT)
    )


def _compare_notes(out: Outcome, warned: list, runs: list, new_warned: list, results: list) -> None:
    """What the saved format does not hold: the content of warnings and the advisory's 14 repeats."""
    was = {(note.code.rsplit(".", 1)[-1], tuple(sorted(note.context.items()))) for note in warned}
    keys = {code: [key for key, _ in content] for code, content in was}
    now = {
        (note.code, tuple((key, _content(note, key)) for key in keys.get(note.code, ())))
        for note in new_warned
        if hasattr(note, "code")
    }
    out.check("warnings: content", sorted(was, key=repr), sorted(now, key=repr))
    for index, (run, result) in enumerate(zip(runs, results, strict=False)):
        rows = run.readout().to_frame(backend="polars").to_dicts()
        notes = [note for row in rows for note in json.loads(row["advisories"])]
        was = {
            (note["code"].rsplit(".", 1)[-1], note["context"]["reference"])
            for note in notes
            if REPEATS.search(note["message"])
        }
        now = {
            (note["code"], note["reference"])
            for note in result.advisories
            if REPEATS.search(str(note.get("message", "")))
        }
        out.check(f"analysis {index}: advisories naming 14 repeats", sorted(was), sorted(now))


UNIT = Switchback()
# What the switchback tests use.
reference, live, compared_calls = UNIT.reference, UNIT.live, UNIT.compared_calls
same, imported = shared.same, shared.imported
