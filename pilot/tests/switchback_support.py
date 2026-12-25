"""The reference script's calls, run against an implementation of the switchback surface and compared.

The implementation is the module named by ``INCR_SWITCHBACK`` (default ``incr.switchback``).
``cases/generate/switchback_old.py`` is executed unedited: the names it imports from today's
package are stand-ins that turn each call in today's vocabulary into the surface of
``SPEC-switchback.md``. No expected value lives here; each comes from the saved output or, for
random panels, from today's package.

    cd pilot && ../.venv/bin/python tests/switchback_support.py [--json PATH] [CALL ...]
"""

import builtins
import copy
import functools
import importlib
import importlib.util
import json
import lzma
import math
import os
import pickle
import re
import statistics
import sys
import time
import types
import warnings
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

IMPLEMENTATION = os.environ.get("INCR_SWITCHBACK", "incr.switchback")
PILOT = Path(__file__).parents[1]
SCRIPT = PILOT / "cases/generate/switchback_old.py"
SAVED = PILOT / "cases/switchback_old.json.xz"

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
ROW = re.compile(r"^(.*\.readout)\.\$rows\[(\d+)\]\.(.+)$")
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
REFUSED = ".$raised.class"
REFUSALS = {
    "InvalidRequestError": ("InvalidArgument", "InvalidData", "OutOfRange"),
    "ValidationError": ("InvalidArgument", "InvalidData", "OutOfRange"),  # today's unwrapped form
    "CapabilityError": ("Unsupported",),
}
# Saved fields outside the comparison: the first pattern found in the path names the category;
# True marks what the spec leaves out by design.
OUTSIDE = [
    (re.compile(pattern), left_out, category)
    for pattern, left_out, category in (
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
]


class LeftOut(Exception):
    """The script asked for something the spec leaves out by design."""

    def __init__(self, what: str) -> None:
        super().__init__(what)
        self.code = what


class NotExpressible(Exception):
    """The script used an option the surface cannot express."""

    def __init__(self, option: str) -> None:
        super().__init__(option)
        self.code = option


@functools.cache
def implementation() -> types.ModuleType:
    """The module under test; one clear error when it cannot be imported."""
    try:
        return importlib.import_module(IMPLEMENTATION)
    except Exception as error:
        message = f"cannot import the switchback implementation {IMPLEMENTATION!r}"
        raise RuntimeError(
            f"{message} (set INCR_SWITCHBACK to choose another): {error!r}"
        ) from error


class Record:
    """One call in today's vocabulary: its name, its keywords and, for a declaration, the object."""

    def __init__(self, build, called: str, kwargs: dict) -> None:
        self._build, self.called, self.kwargs = build, called, kwargs
        self.built = build(called, kwargs)

    def model_copy(self, *, update: Mapping) -> "Record":
        return Record(self._build, self.called, {**self.kwargs, **update})

    def __getattr__(self, name: str) -> object:
        if name.startswith("__"):
            raise AttributeError(name)
        return self.kwargs.get(name) if self.built is None else getattr(self.built, name)


class Option:
    """A name of today's package without a counterpart of its own; calling it records the call."""

    def __init__(self, called: str) -> None:
        self.called = called

    def __getattr__(self, name: str) -> "Option":
        return Option(f"{self.called}.{name}")

    def __call__(self, *args: object, **kwargs: object) -> Record:
        return Record(lambda *_: None, self.called, {**dict(enumerate(args)), **kwargs})


def unwrap(value: object) -> object:
    """The surface's own objects in place of the records; an unbuilt record is not expressible."""
    if isinstance(value, Record):
        if value.built is None:
            raise NotExpressible(value.called)
        return value.built
    if isinstance(value, Mapping):
        return {key: unwrap(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(map(unwrap, value))
    return value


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
            return functools.partial(_leave_out, f"panel source: {name}")
        raise AttributeError(name) if name.startswith("__") else LeftOut(f"binding: {name}")


def _leave_out(what: str, *args: object, **kwargs: object) -> None:
    raise LeftOut(what)


class Today:
    """What the script imports from today's package, answered by an implementation of the surface."""

    def __init__(self, impl: types.ModuleType) -> None:
        self.impl = impl
        self.errors: list[Exception] = []  # what the implementation raised since the last call
        self.warned: list[Warning] = []  # the reliability warnings ``analyze`` emitted
        self.analyses: list[tuple[object, object]] = []  # each result with its diagnostic call

    def __getattr__(self, name: str) -> object:
        if name.startswith("__"):
            raise AttributeError(name)
        if name in DECLARATIONS or name == PROVENANCE:
            return lambda **kwargs: Record(self._declare, name, kwargs)
        if name[:1].isupper():  # MetricSpec, Method, AnalysisPlan and options without counterpart
            return Option(name)
        return functools.partial(_leave_out, name)  # planning, health checks, rendering

    def _try(self, function, *args: object, **kwargs: object) -> object:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                return function(*args, **kwargs)
            except Exception as error:
                self.errors.append(error)
                raise
            finally:
                emitted = [item.message for item in caught if function is self.impl.analyze]
                self.warned += [m for m in emitted if type(m).__name__ == "ReliabilityWarning"]

    def _declare(self, name: str, kwargs: dict) -> object:
        if name == PROVENANCE and not hasattr(self.impl, name):
            return dict(kwargs)
        return self._try(getattr(self.impl, name), **unwrap(kwargs))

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
        diagnose = functools.partial(self._try, self.impl.diagnose, frame, **data)
        bound, emitted = Bound(diagnose, binding["metrics"]), len(self.warned)
        try:
            bound.result = self._try(self.impl.analyze, frame, **kwargs)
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
        return self._try(self.impl.draw_schedule, *drawn, **options)


def load_script(today: Today | None = None) -> types.ModuleType:
    """The reference script as a module: on today's package, or on stand-ins for its imports."""
    module = types.ModuleType("switchback_old")
    module.__file__ = str(SCRIPT)
    if today is None and importlib.util.find_spec("increment") is None:
        sys.path.append(str(PILOT.parent))
    if today is not None:

        def stand_in(name: str, *args: object, **kwargs: object) -> object:
            if name.split(".")[0] == "increment":
                return today
            return __import__(name, *args, **kwargs)

        module.__builtins__ = {**vars(builtins), "__import__": stand_in}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        exec(compile(SCRIPT.read_text(), str(SCRIPT), "exec"), vars(module))
    return module


@dataclass
class Outcome:
    """One comparison: fields compared, every mismatch, and the saved fields outside it."""

    compared: int = 0
    mismatches: list[tuple[str, object, object, int]] = field(default_factory=list)
    inexpressible: dict[str, str] = field(default_factory=dict)  # sub-case -> option
    left_out: Counter = field(default_factory=Counter)  # by design, by category
    not_compared: Counter = field(default_factory=Counter)  # by category
    raised: list[str] = field(default_factory=list)
    codes: set[str] = field(default_factory=set)  # of the refusals the implementation raised
    refusal: str | None = None  # the code of the first of them
    overflowed: list[str] = field(default_factory=list)  # sub-cases under the named exemption

    @property
    def mismatched(self) -> int:
        return sum(count for *_, count in self.mismatches)

    def differ(self, name: str, saved: object, new: object, fields: int = 1) -> None:
        self.mismatches.append((name, saved, new, fields))

    def failure(self, limit: int = 25) -> str:
        """The mismatches as lines of field, saved and new, with what the implementation raised."""
        lines = [
            f"{name}: saved={saved!r} new={new!r}" + (f" ({count} fields)" if count > 1 else "")
            for name, saved, new, count in self.mismatches[:limit]
        ]
        lines += [f"... and {len(self.mismatches) - limit} more"] * (len(self.mismatches) > limit)
        raised = list(dict.fromkeys(self.raised))[:5]
        return "\n".join([*lines, *(f"the implementation raised: {error}" for error in raised)])


def _null(value: object) -> bool:
    return value is None or value == "float:nan"


def _number(value: object) -> float | None:
    if isinstance(value, str) and value.startswith("float:"):
        return float(value[6:])
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def same(saved: object, new: object, kind: str | None = None) -> bool:
    """The spec's equality: null only with null, floats within 1e-9 or 1e-12, the rest exact."""
    if _null(saved) or _null(new):
        return _null(saved) and _null(new)
    one, other = _number(saved), _number(new)
    if kind == "label" or one is None or other is None:
        return type(saved) is type(new) and saved == new
    if kind == "count" or (kind is None and isinstance(saved, int)):
        return one == other
    return math.isclose(one, other, rel_tol=1e-9, abs_tol=1e-12)


def _raised(new: Mapping, path: str) -> tuple[str, str] | None:
    """The nearest sub-case at or around a field where the new output raised: path and class."""
    while True:
        for where in (path, f"{path}.run"):  # refused outright, or when the script ran it
            if (raised := new.get(where + REFUSED)) is not None:
                return where, raised
        cut = max(path.rfind("."), path.rfind("["))
        if cut <= 0:
            return None
        path = path[:cut]


def _tables(flat: Mapping) -> dict[str, dict[int, dict]]:
    """The rows of every readout: site -> row number -> column -> value."""
    tables: dict[str, dict[int, dict]] = {}
    for key, value in flat.items():
        if found := ROW.match(key):
            tables.setdefault(found[1], {}).setdefault(int(found[2]), {})[found[3]] = value
    return tables


def _marked(out: Outcome, new: Mapping, raised: tuple | None, fields: int = 1) -> bool:
    """Count fields under a marker of the stand-ins: not expressible, or left out by design."""
    if raised is None or raised[1] not in (NotExpressible.__name__, LeftOut.__name__):
        return False
    what = new.get(f"{raised[0]}.$raised.code")
    if raised[1] == LeftOut.__name__:
        out.left_out[what] += fields
    else:
        out.inexpressible[raised[0]] = what
        out.not_compared["not expressible"] += fields
    return True


def _missing(out: Outcome, new: Mapping, key: str, saved: object, fields: int = 1) -> None:
    """A compared field the new output lacks: not expressible there, or a mismatch."""
    raised = _raised(new, key)
    if _marked(out, new, raised, fields):
        return
    out.compared += fields
    if key.endswith(REFUSED):
        if raised is None:
            where = key.removesuffix(REFUSED)
            got = {k: v for k, v in new.items() if k.startswith(where) and "$raised" not in k}
            out.differ(key, saved, f"<no refusal: {str(got)[:120]}>")
        elif raised[1] not in REFUSALS[saved]:
            out.differ(key, saved, raised[1])
    else:
        out.differ(
            key, saved, f"<raised {raised[1]} at {raised[0]}>" if raised else "<missing>", fields
        )


def _compare_rows(out: Outcome, new: Mapping, site: str, saved: dict, found: dict | None) -> None:
    """One readout: the number of rows, then each saved row against the row of its metric and arm."""
    if found is None:
        _missing(out, new, site, f"<{len(saved)} rows>", 1 + len(saved) * len(KINDS))
        return
    out.compared += 1
    if len(found) != len(saved):
        out.differ(f"{site}: number of rows", len(saved), len(found))
    if any(key.startswith("advisories") for row in saved.values() for key in row):
        notes = {  # today's rows each carry their pair's: the analysis has the distinct ones, sorted
            (code.rsplit(".", 1)[-1], str(row.get(f"advisories.$json[{index}].context.reference")))
            for row in saved.values()
            for index in range(len(row))
            if (code := row.get(f"advisories.$json[{index}].code")) is not None
        }
        got = new.get(site.removesuffix("readout") + "metadata.advisories", "<missing>")
        out.compared += 1
        if got != _notes(sorted(notes)):
            out.differ(f"{site}: advisories", _notes(sorted(notes)), got)
    rows = {(row.get("metric"), row.get("treatment_group")): row for row in found.values()}
    for row in saved.values():
        name = f"{site}[{row.get('metric')}|{row.get('treatment_group')}]"
        match = rows.get((row.get("metric"), row.get("treatment_group")))
        out.compared += len(KINDS)
        if match is None:
            out.differ(name, "<row>", "<no row for this metric and arm>", len(KINDS))
            continue
        for column, kind in KINDS.items():
            # A column today's frame omits is null for every row.
            if column in row and column not in match:
                out.differ(f"{name}.{column}", row[column], "<missing>")
            elif not same(row.get(column), match.get(column), kind):
                out.differ(f"{name}.{column}", row.get(column), match.get(column))
        if any(key.startswith("failure_context") for key in row):
            # The reason begins with today's failure reason code; its wording after that is free.
            code, got = row.get("failure_context.$json.reason"), match.get("reason", "<missing>")
            out.compared += 1
            if not (_null(got) if code is None else isinstance(got, str) and got.startswith(code)):
                out.differ(f"{name}.reason", code and f"{code}...", got)


def compare(saved: Mapping, new: Mapping, warned: list[str] | None = None) -> Outcome:
    """Compare one recorded call, saved against new, by the rules of "What must match".

    ``warned`` holds the codes of the reliability warnings the new call emitted; given, they are
    compared with the last segment of the code of each warning today's call emitted.
    """
    out = Outcome()
    found = _tables(new)
    for site, rows in _tables(saved).items():
        _compare_rows(out, new, site, rows, found.get(site))
    if warned is not None:
        codes = {str(value).rsplit(".", 1)[-1] for key, value in saved.items() if WARNED.match(key)}
        out.compared += 1
        if sorted(codes) != sorted(set(warned)):
            out.differ("warnings", sorted(codes), sorted(set(warned)))
    for key, value in saved.items():
        row = ROW.match(key)
        if (row and (row[3] in KINDS or DERIVED.match(row[3]))) or key.startswith("warnings"):
            continue
        outside = next((entry for entry in OUTSIDE if entry[0].search(key)), None)
        if outside is not None:
            (out.left_out if outside[1] else out.not_compared)[outside[2]] += 1
        elif key.endswith(REFUSED) and value not in REFUSALS:
            # Not a refusal of today's package but an error escaping it: the outcome is free.
            did = _raised(new, key)
            if not _marked(out, new, did):
                now = f"raised {did[1]}" if did else "returned"
                out.not_compared[f"today raised {value} (uncoded), new {now}"] += 1
        elif key.endswith(REFUSED) or key not in new:
            _missing(out, new, key, value)
        else:
            out.compared += 1
            if not same(value, new[key]):
                out.differ(key, value, new[key])
    return out


def _facts(error: Exception) -> tuple:
    """What must survive a copy of a refusal; a value is held to its type unless it is a scalar."""
    value = error.value
    scalar = repr(value) if isinstance(value, (str, int, float, bool, type(None))) else None
    return type(error), error.code, error.field, error.reason, error.route, type(value), scalar


def refusal_defects(error: Exception) -> list[str]:
    """Spec rule 6 for one error of the implementation: an IncrError with a field, that survives."""
    if not isinstance(error, importlib.import_module("incr.errors").IncrError):
        named = type(error).__name__ in sum(REFUSALS.values(), ())
        return ["is not an incr.errors.IncrError"] * named
    found = [] if isinstance(error.field, str) and error.field else [f"field is {error.field!r}"]
    if not (isinstance(error.route, str) and error.route.strip()):
        found.append(f"no way forward: route is {error.route!r}")
    clones = {"pickle": lambda kept: pickle.loads(pickle.dumps(kept)), "deepcopy": copy.deepcopy}
    for name, clone in clones.items():
        try:
            survived = _facts(clone(error)) == _facts(error)
        except Exception:
            survived = False
        found += [f"code, field, value, reason and route do not survive {name}"] * (not survived)
    return found


class Reference:
    """The saved output, and the script loaded on stand-ins for the implementation."""

    def __init__(self) -> None:
        with lzma.open(SAVED, "rt", encoding="utf-8") as handle:
            self.saved = json.load(handle)["calls"]
        self.today = Today(implementation())
        self.script = load_script(self.today)

    def run(self, call: str) -> Outcome:
        """Run one saved call on the implementation and compare it with its saved output."""
        return self.judge(self.saved[call], self.script.CALLS[call][1])

    def judge(self, saved: Mapping, function, today: tuple[list, list] | None = None) -> Outcome:
        """Record a function of the script on the implementation and compare it with saved output.

        ``today`` holds the warnings and the run results of the same function on today's package.
        """
        now = self.today
        for kept in (now.errors, now.warned, now.analyses):
            kept.clear()
        new = self.script.record(function)
        outcome = compare(saved, new, [getattr(note, "code", "<no code>") for note in now.warned])
        outcome.raised = [repr(error)[:300] for error in now.errors]
        outcome.codes = {error.code for error in now.errors if hasattr(error, "code")}
        outcome.refusal = next((error.code for error in now.errors if hasattr(error, "code")), None)
        for error in now.errors:
            for defect in refusal_defects(error):
                outcome.compared += 1
                outcome.differ(f"refusal {error!r}"[:200], "a refusal by spec rule 6", defect)
        # ``diagnose`` binds as today does without a plan, so it refuses whatever today's binding
        # refuses: a refusal of ``analyze`` alone, no plan given, must be one today raises on running.
        for key, value in new.items():
            site = key.removesuffix(".$raised.context.diagnose").removesuffix(".run")
            if site == key or value != ALONE["diagnose"] or f"{site}.run{REFUSED}" in saved:
                continue
            raised = new.get(f"{site}{REFUSED}") or new.get(f"{site}.run{REFUSED}")
            if (saved.get(f"{site}.$raised.code"), raised) == DIAGNOSE_ANSWERS_OVERFLOW:
                outcome.overflowed.append(site)
                continue
            outcome.compared += 1
            wanted = "refuses, as today's binding does before any diagnostic"
            outcome.differ(f"{site}: diagnose", wanted, "answers; analyze alone refuses")
        if today is not None:
            _compare_notes(outcome, *today, now.warned, [result for result, _ in now.analyses])
        return outcome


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
    out.compared += 1
    if was != now:
        out.differ("warnings: content", sorted(was, key=repr), sorted(now, key=repr))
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
        out.compared += 1
        if was != now:
            out.differ(f"analysis {index}: advisories naming 14 repeats", sorted(was), sorted(now))


reference = functools.cache(Reference)
today_script = functools.cache(load_script)  # the reference script on today's package


def imported(script: types.ModuleType, name: str) -> object:
    """A name of today's package as the script itself would import it: real, or a stand-in."""
    return eval(f"__import__('increment').{name}", vars(script))


def heard(function, kept: list) -> object:
    """Call a function, keeping today's warnings it emits and emitting them again for the caller."""
    caught = []
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            return function()
    finally:
        kept += [w.message for w in caught if type(w.message).__module__.startswith("increment")]
        for item in caught:
            warnings.warn(item.message, stacklevel=2)


def live(recipe, *args: object) -> tuple[dict, Outcome]:
    """Run ``recipe(script, *args)`` on today's package and on the implementation, and compare."""
    script, warned, runs = today_script(), [], []
    run = script.run
    script.run = lambda *given, **options: runs.append(run(*given, **options)) or runs[-1]
    try:
        want = script.record(lambda: heard(lambda: recipe(script, *args), warned))
    finally:
        script.run = run
    judged = reference().judge(want, lambda: recipe(reference().script, *args), (warned, runs))
    return want, judged


def compared_calls() -> list[str]:
    """The saved calls inside the comparison, read without the implementation."""
    with lzma.open(SAVED, "rt", encoding="utf-8") as handle:
        return [call for call in json.load(handle)["calls"] if call not in SKIPPED_CALLS]


def timing(repeats: int = 7) -> dict[str, float]:
    """Median seconds of one analysis of a two-arm panel of 20 units by 12 cycles, four metrics."""

    def panel(script: types.ModuleType) -> tuple[object, dict]:
        assignment = script.independent(0.5, washout=1, observation=2)
        orders = ("treatment", "control"), ("control", "treatment")
        arms = {(f"u{u:02d}", c): orders[(u + c) % 2] for u in range(20) for c in range(12)}
        observations, forecasts = script.split(script.rows_for(assignment, arms))
        plan = script.AnalysisPlan(primary=list(script.FULL_NAMES))
        binding = {**script.ROLES, "metrics": script.FULL, "plan": plan, "assignment": assignment}
        return observations, binding | {
            "identification": script.HALF,
            "pre_assignment_forecasts": forecasts,
        }

    def today() -> None:
        experiment, reader = old.from_switchback_frame(frame, **binding)
        with reader:
            old.run(experiment, reader).readout().to_frame(backend="polars")

    def median(call) -> float:
        seconds = []
        for _ in range(repeats):
            start = time.perf_counter()
            call()
            seconds.append(time.perf_counter() - start)
        return round(statistics.median(seconds), 5)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        old = load_script()
        frame, binding = panel(old)
        out = {"today": median(today)}
        frame, binding = panel(reference().script)
        kwargs, analyze = reference().today.keywords(binding), implementation().analyze
        out["new"] = median(
            lambda: analyze(frame, **kwargs).to_frame(detail="full", backend="polars")
        )
    return out


def summary(calls: list[str] | None = None) -> dict:
    """Every compared call run and compared: per-call counts, totals, mismatches and timing."""
    outcomes = {call: reference().run(call) for call in calls or compared_calls()}
    totals = Outcome()
    per_call = {}
    for call, out in outcomes.items():
        totals.compared += out.compared
        totals.mismatches += [(f"{call}\t{name}", *rest) for name, *rest in out.mismatches]
        totals.inexpressible |= {
            f"{call}:{case}": option for case, option in out.inexpressible.items()
        }
        totals.left_out += out.left_out
        totals.not_compared += out.not_compared
        totals.codes |= out.codes
        totals.overflowed += [f"{call}:{site}" for site in out.overflowed]
        per_call[call] = _counts(out)
    return {
        "implementation": IMPLEMENTATION,
        "calls": per_call,
        "totals": {"calls": len(outcomes), **_counts(totals)},
        "left_out_by_design": dict(totals.left_out),
        "not_compared": dict(totals.not_compared),
        "not_expressible": totals.inexpressible,
        "refusal_codes": sorted(totals.codes),
        "diagnose_answers_on_overflow": totals.overflowed,
        "mismatches": [
            {"field": name, "saved": saved, "new": new, "fields": count}
            for name, saved, new, count in totals.mismatches
        ],
        "seconds_per_analysis": timing(),
    }


def _counts(out: Outcome) -> dict[str, int]:
    return {
        "compared": out.compared,
        "matched": out.compared - out.mismatched,
        "mismatched": out.mismatched,
        "not_expressible": len(out.inexpressible),
        "left_out": sum(out.left_out.values()),
        "not_compared": sum(out.not_compared.values()),
    }


def main(argv: list[str]) -> int:
    """Print the summary, write it with ``--json PATH``; exit 1 when anything mismatches."""
    path = argv.pop(argv.index("--json") + 1) if "--json" in argv else None
    report = summary([arg for arg in argv if arg != "--json"])
    names = ("compared", "matched", "mismatched", "not_expressible", "left_out", "not_compared")
    print(f"{'call':42}" + "".join(f"{name:>16}" for name in names))
    for call, counts in [*report["calls"].items(), ("TOTAL", report["totals"])]:
        print(f"{call:42}" + "".join(f"{counts[name]:>16}" for name in names))
    print(f"calls: {report['totals']['calls']}, implementation: {report['implementation']}")
    for title in ("left_out_by_design", "not_compared", "not_expressible", "seconds_per_analysis"):
        print(f"{title}:")
        for name, value in report[title].items():
            print(f"  {name}: {value}")
    print(f"refusal codes: {len(report['refusal_codes'])} (at most 30 allowed)")
    print(
        f"diagnose answers on an overflow today refuses: {report['diagnose_answers_on_overflow']}"
    )
    print(f"mismatches: {len(report['mismatches'])}")
    for item in report["mismatches"]:
        print(f"  {item['field']}\tsaved={item['saved']!r}\tnew={item['new']!r}")
    if path:
        Path(path).write_text(json.dumps(report, indent=1, default=str) + "\n")
    return 1 if report["mismatches"] else 0


if __name__ == "__main__":
    sys.path.insert(
        0, str(PILOT)
    )  # run as a file: the repository's own ``tests`` package shadows -m
    sys.exit(main(sys.argv[1:]))
