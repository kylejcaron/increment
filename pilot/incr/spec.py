"""The declared analysis as one value: its checks that need no data, saving and loading."""

import json
from collections.abc import Iterable, Mapping
from dataclasses import MISSING, dataclass, field, fields
from os import PathLike
from pathlib import Path
from typing import Any, NoReturn

from incr import _units
from incr.design import Encouragement, Observational, Randomized, Sequential, label
from incr.errors import (
    check_alpha,
    check_alternative,
    check_choice,
    check_fraction,
    check_text,
    refuse,
)
from incr.metrics import Metric, checked

TRENDS = ("daily", "cumulative")
CORRECTIONS = ("fdr", "bonferroni", "none")
COLUMNS = ("arm", "unit", "by", "exposed", "date")
FORMAT = 1  # of saved files; a file with another number is refused
VALUES = {value.kind: value for value in (Randomized, Encouragement, Observational, Sequential)}
_UNSET: Any = None


@dataclass(frozen=True, slots=True, kw_only=True)
class Spec:
    """The keywords of `analyze` as one value; whatever can be refused without data is.

    A keyword left out, or given as None, is unset: it can still be given beside the spec.
    """

    metrics: tuple[Metric, ...] | None = None
    arm: str | None = None  # the column of each unit's arm
    control: str | None = None  # the arm the others are compared with, as text
    unit: str | None = None  # the column of unit ids; None: every row is a unit
    by: str | None = None  # the column rows are split by
    exposed: str | None = None  # the column of when a unit entered
    date: str | None = None  # the column of each row's day, when rows are per unit and day
    trend: str | None = None  # one of TRENDS: a row for every day
    design: Any = field(default=_UNSET)  # Randomized() when unset; else a design with a `kind`
    alpha: float = _UNSET  # 0.05 when unset
    alternative: str = _UNSET  # "two-sided" when unset
    fdr: float = _UNSET  # 0.10 when unset: the false discovery rate of secondaries
    segment_correction: str | None = None  # one of CORRECTIONS; None: `segment_rule` says which
    segment_fdr: float | None = None  # None: `segment_rule` says how much
    sequential: Sequential | None = None
    declared: tuple[str, ...] = field(default=(), init=False, repr=False, compare=False)
    # the keywords that were given, which no other place may then give again

    def __post_init__(self) -> None:
        given = tuple(name for name in KEYWORDS if getattr(self, name) is not None)
        object.__setattr__(self, "declared", given)
        for name, default in DEFAULTS.items():
            if getattr(self, name) is None:
                object.__setattr__(self, name, default)
        _check_words(self)
        _check_design(self)
        _check_metrics(self)
        _check_plan(self)
        _check_combinations(self)
        for word in _units.words(self.design, self.metrics or (), self.sequential):
            check = _units.find(word, "check")
            if check is not None:
                check(self)

    @property
    def segment_rule(self) -> tuple[str, float]:
        """How segments are selected together: the correction, and the rate "fdr" is held at."""
        by_design = "none" if self.design.kind == "encouragement" else "fdr"
        if self.sequential is not None and self.sequential.method == "asymptotic":
            by_design = "bonferroni"
        rate = 0.10 if self.segment_fdr is None else self.segment_fdr
        return self.segment_correction or by_design, rate

    def replace(self, **changes: object) -> "Spec":
        """The spec with some keywords changed; None unsets one."""
        _check_names(changes)
        return Spec(**{name: getattr(self, name) for name in self.declared} | changes)

    def adding(self, **given: object) -> "Spec":
        """The spec with the keywords passed beside it; one it already sets is refused."""
        _check_names(given)
        given = {name: value for name, value in given.items() if value is not None}
        for name in given:
            if name in self.declared:
                route = f"spec.replace({name}=...), or the call without {name}="
                _conflict(name, given[name], route, "the spec already sets it")
        return self.replace(**given) if given else self

    def names(self, declares: Mapping[str, str] | None = None) -> dict[str, str | None]:
        """The arm, unit, by, exposed and date columns and the control, wherever each is declared.

        `declares` is what the data itself says, by the same words. A name given twice is refused,
        and so is one missing that this analysis needs.
        """
        found = {name: getattr(self, name) for name in (*COLUMNS, "control")}
        sources = {"the data": declares or {}, "the design": _declares(self.design)}
        for source, said in sources.items():
            for name, value in said.items():
                if found.get(name) is not None:
                    _conflict(name, found[name], f"the call without {name}=", f"{source} says it")
                found[name] = value
        for name, why in _needed(self):
            if (self.metrics if name == "metrics" else found[name]) is None:
                call = f"incr.analyze(..., {name}=...)"
                refuse("missing_option", field=name, value=None, route=call, reason=why)
        return found

    def to_dict(self) -> dict[str, object]:
        """The spec as plain data, for `from_dict`."""
        found: dict[str, object] = {"declared": list(self.declared)}
        for name in KEYWORDS:
            value = getattr(self, name)
            if name == "metrics" and value is not None:
                found[name] = [_dump_metric(metric) for metric in value]
            elif value is not None:
                found[name] = value if isinstance(value, str | float) else dump_value(value)
        return found

    @classmethod
    def from_dict(cls, saved: Mapping[str, object]) -> "Spec":
        """The spec `to_dict` described, checked again."""
        if not isinstance(saved, Mapping) or not {*saved} <= {*KEYWORDS, "declared"}:
            _unreadable("saved", saved, "it does not hold the keywords of a spec")
        given = {name: value for name, value in saved.items() if name != "declared"}
        try:
            if "metrics" in given:
                given["metrics"] = tuple(map(_load_metric, given["metrics"]))
            for name in ("design", "sequential"):
                if name in given:
                    given[name] = load_value(given[name])
            declared = tuple(saved["declared"])
        except (TypeError, KeyError, AttributeError, ValueError) as broken:
            _unreadable("saved", type(broken).__name__, "a value in it has the wrong shape")
        spec = cls(**given)
        object.__setattr__(spec, "declared", declared)
        return spec

    def save(self, path: str | PathLike) -> None:
        """Write the spec to a file that `incr.load` reads."""
        write_file(path, "spec", self.to_dict())


KEYWORDS = tuple(one.name for one in fields(Spec) if one.init)
DEFAULTS = {"design": Randomized(), "alpha": 0.05, "alternative": "two-sided", "fdr": 0.10}


def load(path: str | PathLike) -> Spec:
    """The spec saved at a path."""
    holds, body = read_file(path)
    if holds != "spec":
        _unreadable("path", str(path), f"it holds a {holds}, not a spec")
    return Spec.from_dict(body)


def write_file(path: str | PathLike, holds: str, body: Mapping[str, object]) -> None:
    """Write plain data as JSON, stamped with the format and the word for what it holds."""
    text = json.dumps({"format": FORMAT, "holds": holds, "body": body}, allow_nan=False, indent=1)
    Path(path).write_text(text + "\n", encoding="utf-8")


def read_file(path: str | PathLike) -> tuple[str, Mapping[str, object]]:
    """What a saved file holds and its data; another format is refused."""
    try:
        saved = json.loads(Path(path).read_text(encoding="utf-8"))
        written, holds, body = (saved[name] for name in ("format", "holds", "body"))
    except (ValueError, KeyError, TypeError):
        _unreadable("path", str(path), "it is not a file incr saved")
    if written != FORMAT:
        route = "the release that wrote it, or the same call again and .save(path)"
        refuse("stale_artifact", field="format", value=written, allowed=FORMAT, route=route)
    return holds, body


def dump_value(value: Any) -> dict[str, object]:
    """A design, a sequential plan or a unit's value as plain data under its kind."""
    if type(value) not in VALUES.values():
        return {**value.to_dict(), "kind": value.kind}
    held = {one.name: getattr(value, one.name) for one in fields(value)}
    return {"kind": value.kind} | {name: item for name, item in held.items() if item is not None}


def load_value(saved: Mapping[str, object]) -> object:
    """The value `dump_value` described; a unit's own is read by its unit."""
    kind = saved["kind"]
    if kind not in VALUES:
        return _units.require(kind, "load")(saved)
    return VALUES[kind](**{name: item for name, item in saved.items() if name != "kind"})


def _dump_metric(metric: Metric) -> dict[str, object]:
    if metric.fn is not None:
        route = "spec.replace(metrics=[...]) without incr.custom, which a file cannot hold"
        refuse("unsupported", field="fn", value=metric.fn, route=route)
    found: dict[str, object] = {}
    for one in fields(metric):
        value = getattr(metric, one.name)
        if one.default is MISSING or value != one.default:
            found[one.name] = dump_value(value) if one.name == "prior" else value
    return found


def _load_metric(saved: Mapping[str, object]) -> Metric:
    given = {name: tuple(v) if isinstance(v, list) else v for name, v in saved.items()}
    if "prior" in given:
        given["prior"] = load_value(given["prior"])
    return checked(Metric(**given))


# The checks, in the order a spec with several faults reports them


def _check_names(given: Mapping[str, object]) -> None:
    for name in given:
        if name not in KEYWORDS:
            route = f"one of {', '.join(KEYWORDS)}"
            refuse("invalid_option", field=name, value=given[name], allowed=KEYWORDS, route=route)


def _check_words(spec: Spec) -> None:
    """Each keyword by itself."""
    object.__setattr__(spec, "alpha", check_alpha(spec.alpha))
    check_alternative(spec.alternative)
    object.__setattr__(spec, "fdr", check_fraction("fdr", spec.fdr, 0.1))
    if spec.segment_correction is not None:
        check_choice("segment_correction", spec.segment_correction, CORRECTIONS)
    if spec.segment_fdr is not None:
        rate = check_fraction("segment_fdr", spec.segment_fdr, 0.1)
        object.__setattr__(spec, "segment_fdr", rate)
    for name in COLUMNS:
        if getattr(spec, name) is not None:
            check_text(name, getattr(spec, name))
    if spec.trend is not None:
        check_choice("trend", spec.trend, TRENDS)
    if not isinstance(getattr(spec.design, "kind", None), str) or spec.design.kind == "sequential":
        route = "design=incr.Randomized(...), or a schedule or another design"
        refuse("invalid_option", field="design", value=spec.design, route=route)
    if spec.sequential is not None and not isinstance(spec.sequential, Sequential):
        route = "sequential=incr.Sequential(method='exact')"
        refuse("invalid_option", field="sequential", value=spec.sequential, route=route)


def _check_design(spec: Spec) -> None:
    """The control, and what the design says of it."""
    if spec.control is not None:
        control = label(spec.control)
        if control is None:
            route = "control='<the control arm>'"
            refuse("invalid_option", field="control", value=spec.control, route=route)
        object.__setattr__(spec, "control", control)
    for name in _declares(spec.design):
        if name in spec.declared:
            route = f"the call without {name}="
            _conflict(name, getattr(spec, name), route, "the design already says it")
    shares = getattr(spec.design, "allocation", None)
    if shares is not None and spec.control is not None and spec.control not in shares:
        reason = "the allocation needs a share for the control"
        route = f"control=<one of {', '.join(map(repr, shares))}>"
        allowed = tuple(shares)
        refuse(
            "unknown_control",
            field="control",
            value=spec.control,
            allowed=allowed,
            route=route,
            reason=reason,
        )


def _check_metrics(spec: Spec) -> None:
    """A list of metrics with names of their own."""
    if spec.metrics is None:
        return
    given = spec.metrics
    metrics = tuple(given) if isinstance(given, Iterable) and not isinstance(given, str) else ()
    if not metrics or not all(isinstance(metric, Metric) for metric in metrics):
        route = "metrics=[incr.mean('<column>'), ...]"
        refuse("invalid_option", field="metrics", value=metrics or given, route=route)
    object.__setattr__(spec, "metrics", metrics)
    seen = set()
    for metric in metrics:
        if metric.name in seen:
            route = f"incr.{metric.kind}(..., name='<another name>') for one of them"
            refuse("duplicate_metric_name", field="metrics", value=metric.name, route=route)
        seen.add(metric.name)


def _check_plan(spec: Spec) -> None:
    """The side and the level against the roles."""
    metrics = spec.metrics or ()
    good = {"greater": "higher", "less": "lower"}.get(spec.alternative)
    for metric in metrics:
        if good and metric.role == "primary" and metric.better not in (None, good):
            other = "less" if good == "higher" else "greater"
            route = f"alternative={other!r} or alternative='two-sided'"
            reason = f"{metric.name!r} is better when {metric.better}"
            _conflict("alternative", spec.alternative, route, reason)
    guarded = any(metric.role == "guardrail" for metric in metrics)
    if spec.alpha >= 0.5 and (good or guarded):
        reason = "a one-sided test, which every guardrail is, needs a level below one half"
        route = "alpha=0.05"
        refuse("out_of_range", field="alpha", value=spec.alpha, route=route, reason=reason)


def _check_combinations(spec: Spec) -> None:
    """Options that cannot hold together, for reasons that belong to no unit."""
    metrics, cluster = spec.metrics or (), getattr(spec.design, "cluster", None)
    if cluster is not None:
        _check_clusters(spec, metrics)
    if spec.by is not None and spec.by == spec.arm:
        reason = "a segment holding one arm has nothing to compare"
        _conflict("by", spec.by, "by=<a column other than the arm's>", reason)
    taken = {name for name in (spec.unit, spec.arm, cluster) if name is not None}
    for metric in metrics:
        for column in metric.columns:
            if column in taken:
                route = f"incr.{metric.kind}(<a column that holds an outcome>)"
                reason = f"{column!r} already names the unit, the arm or the cluster"
                _conflict("metrics", column, route, reason)
    correction, _ = spec.segment_rule
    pooled = correction == "fdr" or (correction == "bonferroni" and spec.sequential is not None)
    if spec.segment_fdr is not None and not pooled:
        route = "segment_correction='fdr' beside it, or no segment_fdr="
        _conflict("segment_fdr", spec.segment_fdr, route, f"the correction is {correction!r}")
    if spec.sequential is not None:
        _check_sequential(spec)


def _check_clusters(spec: Spec, metrics: tuple[Metric, ...]) -> None:
    """Whole clusters were assigned: what no estimate over clusters exists for."""
    faults = [("by", spec.by, "by=")] if spec.by is not None else []
    for metric in metrics:
        if metric.adjusted:
            faults.append(("covariate", metric.covariates, f"covariate= on {metric.name!r}"))
        if metric.kind == "quantile":
            faults.append(("metrics", metric.name, f"the quantile {metric.name!r}"))
        if metric.method == "exact":
            faults.append(("method", metric.method, f"method='exact' on {metric.name!r}"))
    if faults:
        name, value, without = faults[0]
        route = f"the call without {without}"
        reason = "it has no estimate when whole clusters were assigned"
        refuse("unsupported", field=name, value=value, route=route, reason=reason)


def _check_sequential(spec: Spec) -> None:
    """What a plan of looks needs declared before the first one."""
    design = spec.design
    shares, scheme = getattr(design, "allocation", None), getattr(design, "scheme", None)
    route = "design=incr.Randomized(allocation={...}, scheme='independent')"
    if shares is None:
        reason = "looks need the planned shares"
        refuse("missing_option", field="allocation", value=None, route=route, reason=reason)
    if scheme != "independent":
        code = "missing_option" if scheme is None else "unsupported"
        reason = "looks need each unit drawn on its own"
        refuse(code, field="scheme", value=scheme, route=route, reason=reason)
    if spec.by is not None and spec.by not in (spec.sequential.segments or {}):
        route = f"incr.Sequential(..., segments={{{spec.by!r}: [...]}})"
        reason = "segments are fixed before any outcome is read"
        refuse("missing_option", field="segments", value=None, route=route, reason=reason)


def _needed(spec: Spec) -> list[tuple[str, str]]:
    """The names this analysis cannot do without, and why."""
    windowed = [m for m in spec.metrics or () if m.days is not None or m.band is not None]
    needed = [("metrics", "there is nothing to compare without one")]
    needed += [("arm", "it is the column of each unit's arm")]
    needed += [("control", "it is the arm the others are compared with")]
    if spec.sequential is not None:
        needed += [("unit", "a look checks earlier units"), ("exposed", "a look orders units")]
    if spec.trend is not None or windowed:
        why = "days are counted from exposure"
        needed += [("date", "it is the day of each row"), ("exposed", why)]
    if spec.date is not None:
        needed += [("unit", "rows are per unit and day")]
    return needed


def _declares(design: object) -> Mapping[str, str]:
    return getattr(design, "declares", {})


def _conflict(field: str, value: object, route: str, reason: str) -> NoReturn:
    refuse("conflicting_option", field=field, value=value, route=route, reason=reason)


def _unreadable(field: str, value: object, reason: str) -> NoReturn:
    route = "a file or data that incr saved, or the same declaration written again"
    refuse("unreadable", field=field, value=value, route=route, reason=reason)
