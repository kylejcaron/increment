"""The arm-size check: do the arms hold the shares they were meant to get?

One test for every call, looked at once or daily: the chance that units drawn one by one at the
planned shares ever fail it is at most `ALPHA`. Section numbers are those of
pilot/features/srm_health/method.md.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import accumulate
from typing import Any

from incr.cells import Arms, Note
from incr.errors import refuse

ALPHA = 0.001
FINDINGS = ("consistent", "mismatch", "unavailable")

# Why the check was not made: the words of `SampleRatio.reason`.
REASONS = {
    "observational": "units chose their arm, so no share was planned",
    "fixed_by_design": "the schedule fixes how often each arm occurs, so the counts test nothing",
    "triggered": "the units were picked after assignment, which the treatment can change",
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
    reason: str | None = None  # why it was not made, a word of REASONS
    clusters: bool = False  # whether `counts` are of clusters, which were then what was drawn
    log_e_value: float | None = None  # evidence against the plan; a mismatch from -ln(ALPHA) on
    unassigned: int | None = None  # units without an arm, left out; None: the source cannot say
    mixed: int | None = None  # units seen in more than one arm; None: the source cannot say
    then: Mapping[str, int] | None = None
    # of a mismatch, the units each arm had on the day it was plainest; None: these are `counts`

    @property
    def said(self) -> str:
        """The finding as it is printed, with what the test assumes."""
        if self.finding == "unavailable":
            return self.finding
        drawn = "cluster" if self.clusters else "unit"
        said = f"{self.finding} with each {drawn} drawn on its own at these shares"
        return said if self.then is None else f"{said}: {self.plainest}"

    @property
    def plainest(self) -> str:
        """Where the arms lay furthest from the plan, and when."""
        held = self.then or self.counts
        total = sum(held.values())
        arm = max(held, key=lambda one: abs(held[one] / total / self.expected[one] - 1.0))
        share, planned = 100.0 * held[arm] / total, 100.0 * self.expected[arm]
        return f"of the first {total:,} {share:.3g}% were {arm!r}, planned {planned:.3g}%"

    @property
    def p_value(self) -> float | None:
        """The p-value that holds however often the arms were looked at."""
        return None if self.log_e_value is None else math.exp(min(0.0, -self.log_e_value))


def check_arms(arms: Arms) -> SampleRatio:
    """The check on the arms of a reading, or the first reason it cannot be made (§2.1, §2.8).

    Planned shares are taken to mean that each unit was drawn on its own, at shares that did not
    change, unless the design names another scheme. Most others hold the counts nearer to the plan,
    where the test keeps still; quotas and changing shares move them off it, where it alarms.

    Where the arms know the day each unit entered, the evidence is the most there was at the end of
    any day (`evidence_by_day`). A share that rose from 2% to 18% is 10% in all, and was not in the first days. The chance
    that sound arms ever fail is the same, as the test holds at every number of units (§12.1).
    """
    clustered = arms.clusters is not None
    counts = {} if arms.unchecked == "not_counted" else dict(arms.clusters or arms.units)
    expected = None if arms.shares is None else _normalized(arms.shares)
    if expected is not None and counts:
        counts = dict.fromkeys(expected, 0) | counts
    reason = _unchecked(arms, counts)
    evidence, finding, then = None, "unavailable", None
    if reason is None:
        evidence = _log_e_value(counts, expected)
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
    """The check at a look, or what an earlier one found if that is worse: its `evidence` and the
    `units` of each arm then. A look that blocked never passes later.
    """
    evidence, units = before["evidence"], before["units"]
    if evidence is None or evidence <= (now.log_e_value or -math.inf):
        return now
    finding = found_at(evidence)
    if now.log_e_value is None and finding != "mismatch":
        return now
    then = dict(units) if finding == "mismatch" and units != now.counts else None
    return replace(now, finding=finding, reason=None, log_e_value=evidence, then=then)


def notes_on(
    sizes: SampleRatio, arms: Arms, exposed: str | None, *, looks: bool = False
) -> list[Note]:
    """What to say beside the check of `arms`, whatever returns it: of a rollout in steps, which is one
    reason for a mismatch, and of the day of entry, from the column `exposed`, that no one could read.
    """
    found = []
    if sizes.finding == "mismatch" and (looks or arms.entered is not None or sizes.then):
        found.append(_off_plan(sizes, looks=looks))
    if arms.entered == {} and sizes.log_e_value is not None:
        found.append(_undated(exposed))
    return found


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
    return Note("arms_off_plan", message, details={"units": dict(sizes.then or sizes.counts)})


def _undated(column: str | None) -> Note:
    """That a share raised on the way would not be seen, as no day of entry could be read."""
    named = "" if column is None else f" from {column!r}"
    message = (
        f"the day each user entered cannot be read{named}, so only the arm sizes in all were checked: "
        "a share that was raised on the way would not be seen"
    )
    return Note("entry_not_dated", message)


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
    so_far = zip(*(accumulate(row) for row in new), strict=True)
    failed = [
        dict(zip(shares, held, strict=True))
        for held, evidence in zip(so_far, by_day, strict=True)
        if found_at(evidence) == "mismatch"
    ]
    plainest = max(failed, key=lambda held: _log_e_value(held, shares), default={})
    return max(by_day), plainest


def evidence_by_day(
    new: Sequence[Sequence[int]], shares: Mapping[str, float], days: Sequence[float]
) -> list[float]:
    """The evidence against the shares at the end of each day, from the units that entered on it: a
    row for each arm, and the days as numbers.

    A job may write one arm in the morning and the other at night, and on another clock those are two
    days, so that one arm is always ahead. So before the last day an arm counts as anything from what
    it had to what it had on the next date, whatever speaks least against the plan. That is never more
    than the evidence of the counts as they were, whose bound it keeps.
    """
    import numpy as np  # a saved result opens without them
    from scipy import special

    share = np.array([*shares.values()])[:, None]
    held = np.cumsum(np.array(new, dtype=np.int64), axis=1)
    low = held[:, :-1]
    high = np.where(np.diff(days) <= 1, held[:, 1:], low)
    # Units at which an arm begins or ceases to fit; between two of them lies any number that fits all.
    totals = np.concatenate([low / share, high / share])
    least = np.full(low.shape[1], np.inf)
    for counts in (low, *(np.clip(total * share, low, high) for total in totals)):
        evidence = (special.gammaln(counts + 1.0) - counts * np.log(share)).sum(axis=0)
        evidence += special.gammaln(len(share)) - special.gammaln(len(share) + counts.sum(axis=0))
        least = np.minimum(least, evidence)
    whole = dict(zip(shares, held[:, -1].tolist(), strict=True))
    return [*least.tolist(), _log_e_value(whole, shares)]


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


def _log_e_value(counts: Mapping[str, int], shares: Mapping[str, float]) -> float:
    """The log of how much better any shares, all equally likely, explain the counts (§12.1)."""
    k, n = len(counts), sum(counts.values())
    terms = [math.lgamma(size + 1) - size * math.log(shares[arm]) for arm, size in counts.items()]
    return math.lgamma(k) - math.lgamma(k + n) + math.fsum(terms)
