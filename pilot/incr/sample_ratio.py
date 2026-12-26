"""The arm-size check: do the arms hold the shares they were meant to get?

One test for every call, looked at once or daily: the chance that units drawn one by one at the
planned shares ever fail it is at most `ALPHA`. Section numbers are those of
pilot/features/srm_health/method.md.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass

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

    Where the arms know the day each unit entered, the evidence is the most there was when any day
    ended. A share that rose from 2% to 18% is 10% in all, and was not in the first days. The chance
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
            once = _plainest(arms.entered, expected)
            if (most := _log_e_value(once, expected)) > evidence:
                evidence, then = most, once
        finding = "mismatch" if evidence >= -math.log(ALPHA) else "consistent"
    if finding != "mismatch":
        then = None
    return SampleRatio(
        counts, expected, finding, reason, clustered, evidence, arms.unassigned, arms.mixed, then
    )


def off_plan(sizes: SampleRatio) -> Note:
    """What a mismatch means for the rows, and the ordinary way out of a rollout in steps."""
    message = (
        "no row can be trusted, whatever its interval says, as the arms do not have the planned "
        f"shares: {sizes.plainest}. If the share was raised on the way, leave out the users who "
        "came before it reached the planned one (start= of an Exposures, or a filter on the "
        "table), or give each share a plan of its own"
    )
    return Note("arms_off_plan", message, details={"units": dict(sizes.then or sizes.counts)})


def _plainest(
    entered: Mapping[tuple[float, str], int], shares: Mapping[str, float]
) -> dict[str, int]:
    """The units each arm had at the end of the day when the evidence was greatest. Within a day
    one arm may be written before the other.
    """
    import numpy as np  # a saved result opens without them
    from scipy import special

    days = sorted({day for day, _ in entered})
    new = [[entered.get((day, arm), 0) for day in days] for arm in shares]
    held = np.cumsum(np.array(new, dtype=np.int64), axis=1)
    log_shares = np.log([*shares.values()])[:, None]
    evidence = (special.gammaln(held + 1.0) - held * log_shares).sum(axis=0)
    evidence -= special.gammaln(len(shares) + held.sum(axis=0))
    return dict(zip(shares, held[:, np.argmax(evidence)].tolist(), strict=True))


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
