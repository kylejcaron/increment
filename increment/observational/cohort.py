"""Who is compared: the units of a comparison, and what must hold of them for an answer.

Section numbers are those of docs/development/methods/observational.md.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from increment.cells import Note
from increment.compare import FEW_CLUSTERS
from increment.design import Observational
from increment.errors import refuse
from increment.observational.covariates import Covariates, Encoding, filled

UNBALANCED = 0.1  # a difference of covariate means, in standard deviations, worth a note (§2.5)


class TooFew(Exception):
    """Arms, by place, with too few units or clusters to estimate from; without them others can be."""

    def __init__(self, arms: list[int]) -> None:
        super().__init__()
        self.arms = arms


@dataclass(frozen=True, slots=True, eq=False)
class Cohort:
    """The units of a comparison, in one order throughout."""

    arms: tuple[str, ...]  # control first
    arm: np.ndarray  # as its place in `arms`
    y: np.ndarray  # the outcome
    held: Covariates
    ids: np.ndarray | None  # as given; None when the call names no unit column
    cluster: np.ndarray | None = None  # as its place in `labels`
    labels: Sequence[str] = ()

    def rows(self, kept: np.ndarray) -> "Cohort":
        """Some of the units."""
        ids, cluster = (None if one is None else one[kept] for one in (self.ids, self.cluster))
        own = self.arm[kept], self.y[kept], self.held.rows(kept)
        return Cohort(self.arms, *own, ids, cluster, self.labels)

    def pair(self, a: int) -> np.ndarray:
        """Which units are in control or in arm `a`."""
        return (self.arm == 0) | (self.arm == a)

    def sizes(self) -> np.ndarray:
        """Units by arm."""
        return np.bincount(self.arm, minlength=len(self.arms))

    def by_cluster(self, a: int) -> np.ndarray:
        """Units of arm `a` in each cluster."""
        return np.bincount(self.cluster[self.arm == a], minlength=len(self.labels))


@dataclass(frozen=True, slots=True)
class Told:
    """What a reader must know beside the numbers."""

    metric: str | None  # None when it is said of all units, and so of every metric alike
    notes: list[Note] = field(default_factory=list)
    who: list[str] = field(default_factory=list)  # the answer is about; empty: everyone

    def note(self, code: str, message: str, arm: str | None = None, **details: object) -> None:
        """Add a caution."""
        self.notes.append(Note(code, message, self.metric, arm, details=details))

    def left_out(self, cohort: Cohort, kept: np.ndarray, whose: str) -> None:
        """Say who the answer is about, and how many of each arm are not among them."""
        before, after = cohort.sizes(), cohort.rows(kept).sizes()
        units = dict(zip(cohort.arms, before.tolist(), strict=True))
        out = dict(zip(cohort.arms, (before - after).tolist(), strict=True))
        who = f"the {kept.sum()} of {len(kept)} units with {whose}"
        shown = ", ".join(f"{gone} of {units[arm]} in {arm!r}" for arm, gone in out.items())
        message = f"the answer is about {who}; left out: {shown}"
        self.note("units_left_out", message, left_out=out, units=units)
        self.who.append(who)


def without_gaps(cohort: Cohort, design: Observational, told: Told) -> tuple[Cohort, Covariates]:
    """The units under the rule for missing covariates, and the covariates balance is read on (§8)."""
    held, gaps = cohort.held, cohort.held.gaps
    if not gaps.any():
        return cohort, held
    units = dict(zip(held.names, gaps.sum(axis=0).tolist(), strict=True))
    units = {name: gone for name, gone in units.items() if gone}
    if design.missing == "refuse":
        ways = ["indicator", *(["pattern"] if design.method == "iptw" else []), "skip"]
        route = " or ".join(f"missing={way!r}" for way in ways)
        value = next(iter(units))
        refuse("missing_values", field="adjust", value=value, route=route, details=units)
    if design.missing == "skip":
        kept = ~gaps.any(axis=1)
        if (cohort.rows(kept).sizes() < 2).any():
            route, reason = "missing='indicator'", "an arm keeps fewer than two units"
            refuse("missing_values", field="missing", value="skip", route=route, reason=reason)
        told.left_out(cohort, kept, "a value of every covariate")
        cohort = cohort.rows(kept)
        return cohort, cohort.held
    if design.missing == "model" and (endless := np.isinf(held.x).any(axis=0)).any():
        route, reason = "data=<the table with a null for each>", "it holds infinite values"
        value = held.names[int(endless.argmax())]
        refuse("missing_values", field="adjust", value=value, route=route, reason=reason)
    rule = {
        "indicator": "take the mean or the commonest level, and each gap counts by itself",
        "pattern": "stay so, and units that lack the same ones have a model of their own",
        "model": "are left to your models, which must let a gap change what other covariates mean",
    }[design.missing]
    shown = ", ".join(f"{name!r} ({gone} units)" for name, gone in units.items())
    told.note("covariate_gaps", f"missing covariates {rule}: {shown}", units=units)
    whole = filled(held)
    return (replace(cohort, held=whole) if design.missing == "indicator" else cohort), whole


def check_overlap(cohort: Cohort, design: Observational, p: np.ndarray, inside: np.ndarray) -> None:
    """Refuse units that had almost no chance of an arm, unless they are to be left out (§2.4)."""
    thin = (cohort.rows(inside).sizes() < 2).any()
    if design.trim and not thin:
        return
    by_arm = {}
    for a, arm in enumerate(cohort.arms):
        known, own = p[np.isfinite(p[:, a]), a], cohort.arm == a
        ends = (float(known.min()), float(known.max())) if len(known) else None
        outside = int((own & ~inside).sum())
        by_arm[arm] = {"units": int(own.sum()), "outside": outside, "chances": ends}
    route = "trim=True, for an answer about the other units"
    reason = "some units had almost no chance of one of the arms, so it has nobody like them"
    if thin:
        route = "data=<the units among whom both arms were common choices>"
        reason = "without the units that had almost no chance of an arm, too few of an arm are left"
    given = {"field": "min_overlap", "value": design.min_overlap}
    details = {"units": len(inside), "outside": int((~inside).sum()), "arms": by_arm}
    refuse("no_overlap", **given, route=route, reason=reason, details=details)


def check_balance(
    held: Covariates, cohort: Cohort, a: int, w: np.ndarray, design: Observational, told: Told
) -> None:
    """Note or refuse covariates that still differ between an arm and control once weighted (§2.5)."""
    crossed, arm = design.missing == "model", cohort.arms[a]
    found = _imbalance(held, cohort.arm == a, cohort.arm == 0, w, crossed=crossed)
    limit = UNBALANCED if design.max_imbalance is None else design.max_imbalance
    over = {name: value for name, value in found.items() if abs(value) > limit}
    if over and design.max_imbalance is not None:
        worst = max(over, key=lambda name: abs(over[name]))
        route = "other covariates in adjust=, another propensity= or a larger max_imbalance="
        reason = f"weighted, {worst!r} still differs between {arm!r} and control"
        given = {"field": "max_imbalance", "value": limit}
        refuse("unbalanced", **given, route=route, reason=reason, details=over)
    if over:
        shown = ", ".join(f"{name!r} by {value:.2f}" for name, value in over.items())
        message = f"weighted covariates still differ from control's: {shown} standard deviations"
        told.note("unbalanced", message, arm, differs=over)


def _imbalance(
    held: Covariates, treated: np.ndarray, control: np.ndarray, w: np.ndarray, *, crossed: bool
) -> dict[str, float]:
    """The largest standardized difference of weighted means among each covariate's columns.

    `crossed` also compares the product of each gap's mark with every other covariate.
    """
    encoding = Encoding(held)
    x = encoding.design(held.x)
    names = [held.names[j] for j, _ in encoding.columns]
    if crossed:
        marks = {f"{name} missing" for name in held.names} & {*held.names}
        pairs = [
            (mark, j)
            for mark, gap in enumerate(names)
            for j, name in enumerate(names)
            if gap in marks and name not in marks and gap != f"{name} missing"
        ]
        x = np.column_stack([x, *(x[:, mark] * x[:, j] for mark, j in pairs)])
        names += [f"{names[mark]} x {names[j]}" for mark, j in pairs]
    one, other = x[treated], x[control]
    gap = w[treated] @ one / w[treated].sum() - w[control] @ other / w[control].sum()
    spread = np.sqrt((one.var(axis=0, ddof=1) + other.var(axis=0, ddof=1)) / 2.0)
    fixed = np.where(one[0] == other[0], 0.0, np.inf)  # where neither arm varies
    found: dict[str, float] = {}
    differs = np.divide(gap, spread, out=fixed, where=spread > 0)
    for name, value in zip(names, differs.tolist(), strict=True):
        found[name] = max(found.get(name, 0.0), value, key=abs)
    return found


def check_clusters(cohort: Cohort, a: int, told: Told) -> None:
    """An arm in one cluster shows nothing of how clusters differ; few of them are noted (§2.7)."""
    if cohort.cluster is None:
        return
    held = [cohort.by_cluster(b) > 0 for b in (0, a)]
    if thin := [b for b, own in zip((0, a), held, strict=True) if own.sum() < 2]:
        raise TooFew(thin)
    clusters = int((held[0] | held[1]).sum())
    if clusters < FEW_CLUSTERS:
        message = f"with {clusters} clusters in both arms, intervals can be too narrow"
        told.note("few_clusters", message, cohort.arms[a], clusters=clusters)
