"""The arm-size check: do the arms hold the shares they were meant to get?

One test for every call, looked at once or daily: the chance that units drawn one by one at the
planned shares ever fail it is at most `ALPHA`. Section numbers are those of
docs/development/methods/srm_health.md.
"""

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import accumulate
from typing import TYPE_CHECKING, Any

from increment.cells import NOTES, Arms, Note, Row, Trigger
from increment.errors import refuse

if TYPE_CHECKING:
    import numpy as np

    from increment.spec import Spec

ALPHA = 0.001
# How sure of the planned shares each part of the bet against them is, in units. The shares it expects
# lie about sqrt(share (1 - share) / (1 + SURE)) from the plan: 35 points from a half, 12, 3, 0.8, 0.2,
# 0.05 and 0.01. A finer or a longer row finds no more (§12.1).
SURE = tuple(16.0**at for at in range(7))
# The part of the bet that one arm alone is off, by which a broken one of many is seen.
ONE_ARM = 0.1
FINDINGS = ("consistent", "mismatch", "unavailable")

# Why the check was not made, or with "triggered" whom it failed: the words of `SampleRatio.reason`.
REASONS = {
    "observational": "units chose their arm, so no share was planned",
    "fixed_by_design": "the schedule fixes how often each arm occurs, so the counts test nothing",
    "triggered": "the units a trigger picked are off the planned shares, and all units together are not",
    "scheme_not_independent": "units were not drawn one by one, which the test needs",
    "allocation_not_declared": "the design does not say which shares were planned",
    "not_counted": "the source does not say how many units each arm enrolled",
}


@dataclass(frozen=True, slots=True)
class SampleRatio:
    """The arm sizes beside the plan, and whether they fit it."""

    counts: Mapping[str, int]  # units in each arm, or clusters; empty when nobody counted them
    expected: Mapping[str, float] | None  # each arm's planned share, adding up to 1; None: no plan
    finding: str  # one of FINDINGS, "unavailable" when the check was not made
    reason: str | None = None  # why it was not made, or "triggered" where the trigger fails it
    clusters: bool = False  # whether `counts` are of clusters, which were then what was drawn
    log_e_value: float | None = None  # evidence against the plan; a mismatch from -ln(ALPHA) on
    unassigned: int | None = None  # units without an arm, left out; None: the source cannot say
    mixed: int | None = None  # units seen in more than one arm; None: the source cannot say
    then: Mapping[str, int] | None = None
    # of a mismatch, the units each arm had on the day it was plainest; None: these are `counts`
    picked: Mapping[str, int] | None = None
    # the units, or clusters, of each arm that a trigger picked, which alone are compared; None: no trigger

    @property
    def said(self) -> str:
        """The finding as it is printed, with what the test assumes."""
        if self.finding == "unavailable":
            return self.finding
        drawn = "cluster" if self.clusters else "unit"
        said = f"{self.finding} with each {drawn} drawn on its own at these shares"
        plain = self.then is None and self.reason is None
        return said if plain else f"{said}: {self.plainest}"

    @property
    def tested(self) -> Mapping[str, int]:
        """The counts behind the finding: of all units, or of those a trigger picked."""
        return self.then or (self.picked if self.reason == "triggered" else self.counts)

    @property
    def plainest(self) -> str:
        """Where the arms lay furthest from the plan, and when."""
        held = self.tested
        total = sum(held.values())
        arm = max(held, key=lambda one: abs(held[one] / total / self.expected[one] - 1.0))
        share, planned = 100.0 * held[arm] / total, 100.0 * self.expected[arm]
        whom = (
            f"the {total:,} the trigger picked"
            if self.reason == "triggered"
            else f"the first {total:,}"
        )
        return f"of {whom} {share:.3g}% were {arm!r}, planned {planned:.3g}%"

    @property
    def p_value(self) -> float | None:
        """The p-value that holds however often the arms were looked at."""
        return None if self.log_e_value is None else math.exp(min(0.0, -self.log_e_value))


def check_all(arms: Arms, trigger: Trigger | None) -> SampleRatio:
    """The check on every unit assigned, which no trigger can change; where it holds, the same check on
    the units a trigger picked. If only these are off, the treatment decides who is compared.
    """
    sizes = check_arms(arms)
    if trigger is None:
        return sizes
    found = check_arms(replace(trigger.arms, scheme="independent"))
    sizes = replace(sizes, picked=found.counts)
    if sizes.finding != "consistent" or found.finding != "mismatch":
        return sizes
    return replace(sizes, finding="mismatch", reason="triggered", log_e_value=found.log_e_value)


def check_arms(arms: Arms) -> SampleRatio:
    """The check on the arms of a reading, or the first reason it cannot be made (§2.1, §2.8).

    Planned shares are taken to mean that each unit was drawn on its own, at shares that did not
    change, unless the design names another scheme. Most others hold the counts nearer to the plan,
    where the test keeps still; quotas and changing shares move them off it, where it alarms.

    Where the arms know the day each unit entered, the evidence is the most there was at the end of
    any day (`evidence_by_day`). A share that rose from 2% to 18% is 10% in all, and was not in the
    first days. The chance that sound arms ever fail is the same, as the test holds at every number
    of units (§12.1).
    """
    clustered = arms.clusters is not None
    counts = {} if arms.unchecked == "not_counted" else dict(arms.clusters or arms.units)
    expected = None if arms.shares is None else _normalized(arms.shares)
    if expected is not None and counts:
        counts = dict.fromkeys(expected, 0) | counts
    reason = _unchecked(arms, counts)
    evidence, finding, then = None, "unavailable", None
    if reason is None:
        evidence = _against(counts, expected)
        if arms.entered:
            evidence, once = _by_day(arms.entered, expected)
            then = once if once != counts else None
        finding = found_at(evidence)
    if finding != "mismatch":
        then = None
    return SampleRatio(
        counts, expected, finding, reason, clustered, evidence, arms.unassigned, arms.mixed, then
    )


def worst(now: SampleRatio, before: Mapping[str, Any]) -> SampleRatio:
    """The check at a look, or what an earlier one found if that is worse: its `evidence`, the `units`
    of each arm then and whether these are a trigger's. A look that blocked never passes later.
    """
    evidence, units = before["evidence"], before["units"]
    if evidence is None or evidence <= (now.log_e_value or -math.inf):
        return now
    finding = found_at(evidence)
    if now.log_e_value is None and finding != "mismatch":
        return now
    failed = finding == "mismatch"
    reason = before.get("reason") if failed else None
    kept = replace(now, finding=finding, reason=reason, log_e_value=evidence, then=None)
    return replace(kept, then=dict(units)) if failed and units != kept.tested else kept


def notes_on(
    sizes: SampleRatio, arms: Arms, exposed: str | None, *, looks: bool = False, alone: bool = False
) -> list[Note]:
    """What to say beside the check of `arms`, whatever returns it: of a rollout in steps, which is one
    reason for a mismatch, and of the day of entry, from the column `exposed`, that no one could read.
    `alone`: no finding of the check is returned beside the notes, so every mismatch gets one.
    """
    found = []
    if sizes.reason == "triggered" and sizes.finding == "mismatch":
        found.append(_trigger_off_plan(sizes))
    elif sizes.finding == "mismatch" and (alone or looks or arms.entered is not None or sizes.then):
        found.append(_off_plan(sizes, looks=looks))
    if arms.entered == {} and sizes.log_e_value is not None:
        found.append(_undated(exposed))
    return found


def had_by_all(rows: Iterable[Row], sizes: SampleRatio, spec: "Spec") -> list[Note]:
    """A note per yes or no that every unit a trigger picked has, in each arm, whatever table or view
    it is read from: what triggered them may be that very event. `incr.analyze` alone gives it.
    """
    found: dict[str, bool] = {}
    asked = {metric.name for metric in spec.metrics if metric.kind == "conversion"}
    for row in rows if sizes.picked is not None else ():
        units = row.n_control, row.n_treatment
        if (
            row.key.metric in asked
            and row.key.estimand != "late"
            and None not in units
            and 0 not in units
        ):
            every = row.successes == units or row.control == row.treatment == 1.0
            found[row.key.metric] = every and found.get(row.key.metric, True)
    code = "own_event_counts"
    return [Note(code, NOTES[code], metric) for metric, every in found.items() if every]


def _off_plan(sizes: SampleRatio, *, looks: bool) -> Note:
    """What a mismatch means, and the ways out of a rollout in steps or a look taken too early."""
    message = (
        "no row can be trusted, whatever its interval says, as the arms do not have the planned "
        f"shares: {sizes.plainest}. If the share was raised on the way, leave out the users who "
        "came before it reached the planned one (start= of an Exposures, or a filter on the "
        "table), or give each share a plan of its own"
    )
    if looks:
        message += (
            ". If a look was taken before the data of its day were complete, continue from the look "
            "before it (previous=). If one arm is always written on a later date than the other, begin "
            "again on tables cut at the end of the writing job's own day (utc_offset= of an Exposures)"
        )
    return Note("arms_off_plan", message, details={"units": dict(sizes.tested)})


def _trigger_off_plan(sizes: SampleRatio) -> Note:
    """That the treatment decides who is compared, and whom to compare instead."""
    message = (
        "no row can be trusted, whatever its interval says, as the treatment changes for whom the "
        f"trigger fires: {sizes.plainest}, while all users together fit the plan. Compare all users "
        "(without trigger=), or take as trigger what happens before anyone can tell the arms apart"
    )
    return Note("trigger_off_plan", message, details={"units": dict(sizes.tested)})


def _undated(column: str | None) -> Note:
    """That a share raised on the way would not be seen, as no day of entry could be read."""
    named = "" if column is None else f" from {column!r}"
    message = (
        f"the day each user entered cannot be read{named}, so only the arm sizes in all were checked: "
        "a share that was raised on the way would not be seen"
    )
    return Note("entry_not_dated", message)


def mismatch_code(sizes: SampleRatio) -> str | None:
    """The code for arms not split as planned; None when they were."""
    if sizes.finding != "mismatch":
        return None
    return "trigger_mismatch" if sizes.reason == "triggered" else "allocation_mismatch"


def found_at(evidence: float) -> str:
    """The finding of a test that has this much evidence."""
    return "mismatch" if evidence >= -math.log(ALPHA) else "consistent"


def _by_day(
    entered: Mapping[tuple[float, str], int], shares: Mapping[str, float]
) -> tuple[float, dict[str, int]]:
    """The most evidence at the end of any day; and the units each arm had when, of the days that
    fail, it lay furthest from the plan.
    """
    days = sorted({day for day, _ in entered})
    new = [[entered.get((day, arm), 0) for day in days] for arm in shares]
    by_day = evidence_by_day(new, shares, days)
    failed = [at for at, evidence in enumerate(by_day) if found_at(evidence) == "mismatch"]
    so_far = [
        dict(zip(shares, held, strict=True)) for held in zip(*map(accumulate, new), strict=True)
    ]
    plainest = max(failed, key=lambda at: _against(so_far[at], shares), default=None)
    return max(by_day), {} if plainest is None else so_far[plainest]


def evidence_by_day(
    new: Sequence[Sequence[int]], shares: Mapping[str, float], days: Sequence[float]
) -> list[float]:
    """The evidence against the shares at the end of each day, from the units that entered on it: a
    row for each arm, and the days as numbers.

    A job may write one arm in the morning and the other at night, and on another clock those are two
    days, so that one arm is always ahead. So before the last day an arm counts as anything from what
    it had to what it had on the next date, whatever speaks least against the plan. That is never more
    than the evidence of the counts as they were, whose bound it keeps. A day whose evidence is below 0
    keeps it, as nothing fails there.
    """
    import numpy as np  # a saved result opens without it

    share = np.array([*shares.values()])
    held = np.cumsum(np.array(new, dtype=np.int64), axis=1)
    found = _evidence(held, share)
    # The last day has no next one, and one that does not speak against the plan cannot fail.
    day = np.flatnonzero(found[:-1] > 0.0)
    if not len(day):
        return found.tolist()
    low = held[:, day]
    high = np.where(np.diff(days)[day] <= 1, held[:, day + 1], low)
    # The least lies at one total for which every arm has its planned part, or as near as it may. Such
    # totals fall into stretches in which the same arms are free; there the best is what the others
    # hold over their planned share, and where all are free the most units.
    planned = share[:, None]
    ends = np.sort(np.concatenate([low / planned, high / planned]), axis=0)
    middle = (ends[:-1, None] + ends[1:, None]) / 2.0  # stretch, arm, day
    near = np.clip(middle * planned, low, high)
    bound = near != middle * planned
    rest = (planned * bound).sum(axis=1)
    best = np.divide((near * bound).sum(axis=1), rest, where=rest > 0.0, out=ends[1:].copy())
    ways = np.clip(np.clip(best, ends[:-1], ends[1:])[:, None] * planned, low, high)
    eased = _evidence(np.moveaxis(ways, 1, 0).reshape(len(share), -1), share)
    found[day] = np.minimum(found[day], eased.reshape(len(ways), -1).min(axis=0))
    return found.tolist()


def _unchecked(arms: Arms, counts: Mapping[str, int]) -> str | None:
    if arms.unchecked not in (None, "not_counted"):
        return arms.unchecked
    if arms.scheme not in (None, "independent"):
        return "scheme_not_independent"
    if arms.shares is None:
        return "allocation_not_declared"
    return None if any(counts.values()) else "not_counted"


def _normalized(shares: Mapping[str, float]) -> dict[str, float]:
    """Weights of any scale as shares; divided by the largest first, so that none overflows."""
    largest = max(shares.values())
    total = math.fsum(weight / largest for weight in shares.values())
    found = {arm: weight / largest / total for arm, weight in shares.items()}
    for arm, share in found.items():
        if not share:
            route, reason = "allocation={'<arm>': 0.5}", f"beside the others, {arm!r} gets no units"
            value = shares[arm]
            refuse("out_of_range", field="allocation", value=value, route=route, reason=reason)
    return found


def _against(counts: Mapping[str, int], shares: Mapping[str, float]) -> float:
    """The evidence of one set of counts against the shares."""
    import numpy as np

    held = np.array([[counts[arm]] for arm in shares], dtype=float)
    return float(_evidence(held, np.array([*shares.values()]))[0])


def _evidence(counts: "np.ndarray", share: "np.ndarray") -> "np.ndarray":
    """The log of how much better other shares explain each column of counts, a row for each arm, than
    the planned: on average over a bet on what they are, spread around the plan by each of `SURE`
    (§12.1). The bet is made before any unit comes, so sound arms ever reach 1 / a with chance a.
    """
    import numpy as np
    from scipy import special

    every = special.logsumexp(_spread_around(counts, share), axis=0) - math.log(len(SURE))
    if len(share) < 3:  # of two arms neither is off alone
        return every
    alone = _spread_around(
        np.stack([counts, counts.sum(axis=0) - counts]), np.stack([share, 1.0 - share])
    )
    single = special.logsumexp(alone, axis=(0, 1)) - math.log(len(SURE) * len(share))
    return np.logaddexp(math.log1p(-ONE_ARM) + every, math.log(ONE_ARM) + single)


def _spread_around(counts: "np.ndarray", share: "np.ndarray") -> "np.ndarray":
    """The log of the average likelihood under a Dirichlet of each of `SURE` times the shares, over
    that at the shares. The first axis of both is what the units fall into, the last of `counts` the
    cases; the result has that of `SURE` first.

    The gammas are written as Stirling has them, whose large parts are gone: what is left is how far
    the counts lie from the plan, small where they lie near, at any number of units.
    """
    import numpy as np
    from scipy import special

    counts, share, total = np.asarray(counts, float), share[..., None], counts.sum(axis=0)
    sure = np.reshape(SURE, (-1, *[1] * counts.ndim))
    before, all_told = sure * share, sure[:, 0] + total
    planned = share * (sure + total)
    off = (counts - share * total) / planned
    found = planned * (special.xlog1py(1.0 + off, off) - off) - np.log1p(counts / before) / 2.0
    found = (found + _beyond_stirling(before + counts) - _beyond_stirling(before)).sum(axis=1)
    found += np.log1p(total / sure[:, 0]) / 2.0
    return found - _beyond_stirling(all_told) + _beyond_stirling(sure[:, 0])


def _beyond_stirling(x: "np.ndarray") -> "np.ndarray":
    """ln gamma(x) - (x - 1/2) ln x + x - ln(2 pi) / 2, for x above 0."""
    import numpy as np
    from scipy import special

    large = np.maximum(x, 30.0)  # beyond it these terms leave less than a float shows
    series = (1.0 - (1.0 / 30.0 - 1.0 / (105.0 * large**2)) / large**2) / (12.0 * large)
    small = np.minimum(x, 30.0)
    whole = special.gammaln(small) - (small - 0.5) * np.log(small) + small
    return np.where(x < 30.0, whole - math.log(2.0 * math.pi) / 2.0, series)
