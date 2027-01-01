"""What a check of an index against past experiments found, and how it prints."""

import math
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Any, NamedTuple

import numpy as np

from increment import pool
from increment.cells import REASONS, Note
from increment.errors import check_choice
from increment.metrics import conflict
from increment.numerics import critical
from increment.result import as_plain
from increment.surrogate.slope import REASONS as SLOPE_REASONS
from increment.surrogate.slope import Slope, learn, numbers, spread_mean
from increment.tables import Piece, Printed, as_frame

CALLS = ("higher", "lower", "inconclusive")


class ArmGap(NamedTuple):
    """One treatment arm of one experiment; every error is of its users alone."""

    experiment: str
    arm: str
    n_control: int
    n_treatment: int
    outcome_diff: float | None
    outcome_diff_se: float | None
    index_diff: float | None
    index_diff_se: float | None
    gap_diff_se: float | None  # of outcome_diff - index_diff
    outcome_log: float | None  # None where there is no lift
    outcome_log_se: float | None
    index_log: float | None
    index_log_se: float | None
    gap_log_se: float | None  # None unless both have a lift
    outcome_call: str  # one of CALLS, at the check's alpha
    index_call: str  # what the long-term row, two-sided, would say: its weights' error included
    reason: str | None = None  # why there is no estimate, or no lift, a word of REASONS


class ExperimentGap(NamedTuple):
    """One experiment's gap, its treatment arms with an estimate added up."""

    experiment: str
    arms: int  # those added up
    n_control: int
    n_treatment: int
    diff: float | None  # the gap in the outcome's units
    diff_se: float | None
    log: float | None  # the gap of the lifts, on the log scale
    log_lift_se: float | None  # of the gap on the log scale
    level: float | None  # control's mean outcome over its mean index, less one
    level_se: float | None
    reason: str | None = None
    shift: float | None = None  # control's joint shift of the index's columns

    @property
    def lift(self) -> float | None:
        """How much larger the outcome's treatment-to-control ratio was than the index's."""
        return None if self.log is None else math.expm1(self.log)


class TenthGap(NamedTuple):
    """One tenth of the index in one experiment: its control's gap, with the treatment's beside it.

    The tenths add up to the experiment's gap only where each tenth has users of both arms. A gap
    is None only where an arm is missing; with no spread its `gap_se` is None, and `reason` says why.
    """

    experiment: str
    tenth: int  # of the index, from 0 (the lowest) to 9
    n_control: int
    n_treatment: int  # the treatment arms added up, as ExperimentGap has them
    index: float  # the tenth's mean index, all arms
    control_gap: float | None  # control's mean outcome less its mean index
    gap: float | None
    gap_se: float | None
    reason: str | None = None  # why there is no gap


class Pooled(NamedTuple):
    """The gaps pooled over experiments; a gap of the lifts is on the log scale."""

    experiments: int
    mean: float | None  # this and the next four: None below pool.FEWEST experiments
    lower: float | None
    upper: float | None
    spread: float | None  # the standard deviation between experiments
    q_p_value: float | None  # of "no spread"
    beyond: float | None  # the share of arms whose gap lies beyond its own error


# Fewer experiments cannot say how much the gaps vary, so no allowance is given.
_NEW_FEWEST = 4
# Fewer users in an arm estimate a tenth's error too poorly to weigh it by.
_TENTH_FEWEST = 50


def _compared(one: TenthGap) -> bool:
    """Whether `uneven` counts this tenth."""
    return one.gap_se is not None and min(one.n_control, one.n_treatment) >= _TENTH_FEWEST


def _pooled(gaps: list[tuple[float, float]], alpha: float, beyond: float | None) -> Pooled:
    """Gaps, each with its error, pooled; below `pool.FEWEST` of them, their count alone."""
    if len(gaps) < pool.FEWEST:
        return Pooled(len(gaps), None, None, None, None, None, beyond)
    y, se = np.array(gaps).T
    found = pool.spread_of(y, se * se, alpha)
    mean, lower, upper, _ = pool.pooled_mean(y, se * se, found.tau2, alpha)
    return Pooled(len(gaps), mean, lower, upper, math.sqrt(found.tau2), found.p_value, beyond)


@dataclass(frozen=True, slots=True, repr=False)
class IndexCheck(Printed):
    """How an index did on past experiments: each treatment arm's gap, and each experiment's."""

    outcome: str  # this and the next three: of the index checked
    columns: tuple[str, ...]
    constant: float
    weights: tuple[float, ...]
    alpha: float
    better: str | None
    arms: tuple[ArmGap, ...]
    experiments: tuple[ExperimentGap, ...]
    # What reading the experiments had to say, each with its experiment in `details`.
    notes: tuple[Note, ...] = field(default=(), hash=False)
    tenths: tuple[TenthGap, ...] = ()  # each experiment's tenths of the index, as read

    def is_of(self, index: Any) -> bool:  # an Index, or another check of one
        """Whether this is a check of that index: its names, and its numbers to nine digits."""
        if (self.outcome, self.columns) != (index.outcome, index.columns):
            return False
        own, other = (self.constant, *self.weights), (index.constant, *index.weights)
        return all(
            math.isclose(one, two, rel_tol=1e-9, abs_tol=1e-12)
            for one, two in zip(own, other, strict=True)
        )

    def __add__(self, other: "IndexCheck") -> "IndexCheck":
        """The checks of two sets of experiments, of one index at one alpha and `better`."""
        again = "incr.surrogate.check(<this check's index>, <the other experiments>, ...)"
        if not self.is_of(other):
            conflict("index", other.outcome, again, "the other check is of another index")
        for name in ("alpha", "better"):
            if getattr(self, name) != getattr(other, name):
                value, reason = getattr(other, name), "the two checks were made with different ones"
                route = f"{again[:-1]}, {name}={getattr(self, name)!r})"
                conflict(name, value, route, reason)
        named = {one.experiment for one in self.experiments}
        if twice := sorted(named & {one.experiment for one in other.experiments}):
            route = "incr.surrogate.check(index, {'<another name>': <the experiment's table>}, ...)"
            reason = "both checks hold an experiment of this name"
            conflict("experiments", ", ".join(twice), route, reason)
        both = self.experiments + other.experiments
        arms, notes = self.arms + other.arms, self.notes + other.notes
        tenths = self.tenths + other.tenths
        return replace(self, arms=arms, experiments=both, notes=notes, tenths=tenths)

    def _experiment_gaps(self, scale: str) -> list[tuple[float, float]]:
        """Each experiment's gap and its error, on the log scale for a lift, where it has one."""
        of = ("log", "log_lift_se") if scale == "lift" else ("diff", "diff_se")
        gaps = [(getattr(one, of[0]), getattr(one, of[1])) for one in self.experiments]
        return [(gap, se) for gap, se in gaps if gap is not None]

    def pooled(self, scale: str = "lift") -> Pooled:
        """The gaps pooled over experiments: `"lift"`, on the log scale, or `"diff"`."""
        check_choice("scale", scale, ("lift", "diff"))
        out, arms = self._beyond(scale)
        beyond = out / arms if arms else None
        return _pooled(self._experiment_gaps(scale), self.alpha, beyond)

    def new_gap(self, scale: str = "lift") -> tuple[float, float] | None:
        """An allowance for where a new experiment's gap may fall: the ratio less one for a lift,
        the difference for a diff. The pooled mean, widened by the spread between experiments.

        Not a 95% interval. None below `_NEW_FEWEST` experiments, which cannot say how much the
        gaps vary.
        """
        check_choice("scale", scale, ("lift", "diff"))
        gaps = self._experiment_gaps(scale)
        if len(gaps) < _NEW_FEWEST:
            return None
        _, mean, lower, upper, *_ = _pooled(gaps, self.alpha, None)
        y, se = np.array(gaps).T
        df = len(gaps) - 1
        spread = math.sqrt(spread_mean((y - mean) ** 2, se**2, np.ones(len(gaps)), df))
        half = math.hypot((upper - lower) / 2, critical(self.alpha / 2, df) * spread)
        low, high = mean - half, mean + half
        return (low, high) if scale == "diff" else (math.expm1(low), math.expm1(high))

    def slope(self) -> Slope:
        """The outcome's effects against the index's, learned from the arms of past experiments
        on the lift where any has one; its interval and spread. This row does not use it."""
        return learn(self.arms, self.alpha)

    def uneven(self) -> tuple[int, int]:
        """The experiments whose tenths' gaps differ beyond chance at `alpha`, and those with two
        tenths or more: a gap the same in every tenth is no uneven gap."""
        found: dict[str, list[tuple[float, float]]] = {}
        for one in self.tenths:
            if _compared(one):
                found.setdefault(one.experiment, []).append((one.gap, one.gap_se))
        several = [np.array(tenths).T for tenths in found.values() if len(tenths) > 1]
        tests = [pool.spread_of(gap, se**2, self.alpha) for gap, se in several]
        return sum(one.p_value < self.alpha for one in tests), len(tests)

    def _beyond(self, scale: str) -> tuple[int, int]:
        """The arms whose gap's interval leaves out zero, and those that have a gap."""
        names = ("outcome_log", "index_log", "gap_log_se")
        if scale == "diff":
            names = ("outcome_diff", "index_diff", "gap_diff_se")
        arms = [[getattr(one, name) for name in names] for one in self.arms]
        z = critical(self.alpha / 2.0, None)
        out = [abs(seen - said) > z * se for seen, said, se in arms if se is not None]
        return sum(out), len(out)

    def finding(self) -> str:
        """What the lifts' gaps showed, as a sentence without its period."""
        pooled = self.pooled("lift")
        counted = _counted(pooled.experiments, "past experiment")
        if not pooled.experiments:
            tried = len(self.experiments)
            whole = "as a whole" if self._beyond("lift")[1] else "to show"
            which = "it has no" if tried == 1 else "none has a"
            return f"{_counted(tried, 'past experiment')} checked this index, and {which} lift gap {whole}"
        if pooled.mean is None:
            return f"{counted} could be compared with this index on the lift, too few for an average gap"
        mean, low, high = map(math.expm1, (pooled.mean, pooled.lower, pooled.upper))
        ends = _ends(low, high, ".1%")
        size = f"{pooled.spread:.0%}" if pooled.spread >= 0.1 else f"{100 * pooled.spread:.2g}%"
        spread = _differ(pooled, self.alpha, size)
        return (
            f"in {counted} the outcome's treatment-to-control ratio was on average "
            f"{abs(mean):.1%} {'lower' if mean < 0 else 'higher'} than the index's ({ends}), "
            f"and {spread}"
        )

    def said(self) -> str:
        """All that a checked index says of its check, wherever it is shown."""
        doubted = len({note.details["experiment"] for note in self.notes})
        carry = "carries" if doubted == 1 else "carry"
        more = f"{doubted} of {len(self.experiments)} checked {carry} a note of the reading: print(index.check)"
        tenths = self._tenths_said() if self.uneven()[1] >= pool.FEWEST else ""
        parts = (self.finding(), tenths, doubted and more, self._slope_said(), self.outliers())
        return "; ".join(filter(None, parts))

    def _tenths_said(self) -> str:
        """In how many experiments the gap differs between tenths; "" with none to compare."""
        uneven, several = self.uneven()
        if not several:
            return ""
        return (
            f"in {uneven} of {several} past experiments the gap differs between tenths of users "
            f"by the index beyond chance; by chance about {self.alpha:.0%} of experiments would"
        )

    def outliers(self) -> str:
        """In how many arms the gap is more than chance, on the lift where any arm has it."""
        scale = self._shown_scale()
        out, arms = self._beyond(scale)
        if arms:
            return (
                f"the {scale} gap's {1.0 - self.alpha:.4g} interval leaves out zero in "
                f"{out} of {_of(arms)} that {'has' if arms == 1 else 'have'} one"
            )
        return ""

    def _shown_scale(self) -> str:
        """The scale that the arms are counted on."""
        return "lift" if self._beyond("lift")[1] else "diff"

    def _slope_sentence(self, fit: Slope) -> str:
        """What the slope says of the outcome against the index, with its interval, the spread of
        the experiments about it, and what it holds on; "" when no slope is learned."""
        if fit.slope is None:
            return ""
        what = "lift" if fit.scale == "lift" else "difference"
        spread = _size(fit.spread, fit.scale)
        clause = "it holds only if the experiments were not kept for their results"
        if fit.one_way:
            calls = {one.index_call for one in self.arms if numbers(one, fit.scale) is not None}
            way = {"higher": "up", "lower": "down"}[calls.pop()]
            clause = (
                f"every one of them moved the index {way} beyond its noise, and if they were kept "
                "because it did, the slope leans toward 1"
            )
        return (
            f"across {fit.experiments} past experiments the outcome's {what} was {fit.slope:.2f} "
            f"times the index's ({fit.lower:.2f} to {fit.upper:.2f}); allowing for what so few "
            f"experiments cannot rule out, one experiment may lie about {spread} from that line; "
            f"{clause}, for changes like the checked ones, in size and kind"
        )

    def _slope_said(self) -> str:
        """The slope's sentence as the note quotes it, which says the row does not use it."""
        sentence = self._slope_sentence(self.slope())
        return f"{sentence}; this row does not use it" if sentence else ""

    def _slope_lines(self) -> list[str]:
        """The slope with what it holds on, and the smallest index effect it can show; or why none
        is learned."""
        fit = self.slope()
        if fit.slope is None:
            return [
                f"no slope is learned from these experiments: {SLOPE_REASONS[fit.reason]}; more "
                "past experiments, or ones that moved the index further, would give one"
            ]
        lines = [self._slope_sentence(fit)]
        what = "lift" if fit.scale == "lift" else "difference"
        if fit.held is not None:
            inside, read = fit.held
            lines.append(
                "left out one experiment at a time and read from the others, "
                f"{inside} of {read} past arms had the outcome's {what} inside the interval"
            )
        if (least := fit.least_effect(self.alpha)) is not None:
            shown = f"{math.expm1(least):.1%}" if fit.scale == "lift" else f"{least:.3g}"
            lines.append(
                f"an index {what} under {shown} cannot be told from no long-term effect at any "
                "number of users"
            )
        return lines

    def to_frame(self, of: str = "experiments", backend: str | None = None) -> Any:
        """One row per experiment, with its gap on both scales, or with `of="tenths"` one row per
        tenth of the index in each experiment, as a dataframe."""
        check_choice("of", of, ("experiments", "tenths"))
        if of == "tenths":
            return as_frame(self.tenths, TenthGap._fields, backend, TenthGap)
        names = ("experiment", "arms", "n_control", "n_treatment", "lift", "log_lift_se")
        names += ("diff", "diff_se", "level", "level_se", "reason", "shift")
        return as_frame(self.experiments, names, backend, ExperimentGap)

    def to_dict(self) -> dict[str, object]:
        """The check as plain data."""
        return as_plain(self)

    def _parts(self) -> list[Piece]:
        head = f"checked on {_counted(len(self.experiments), 'past experiment')}, "
        lines: list[Piece] = [head + _counted(len(self.arms), "treatment arm")]
        lines += [
            f"{one.experiment!r}, arm {one.arm!r}, is left out of what follows: {REASONS[one.reason]}"
            for one in self.arms
            if one.gap_diff_se is None
        ]
        lines += [f"note on {one.details['experiment']!r}: {one.message}" for one in self.notes]
        lines += ["", self._table()]
        lines.append(
            "lift gap: how much larger the outcome's treatment-to-control ratio was than the "
            "index's; diff gap: the same of the differences"
        )
        lines.append("level: control's mean outcome over its mean index, less one")
        lines += ["", *self._averages()]
        return lines + self._calls()

    def _table(self) -> list[list[str]]:
        z = critical(self.alpha / 2.0, None)
        level = f"{1.0 - self.alpha:.4g}"
        head = ["experiment", "users", "lift gap", f"{level} interval"]
        head += ["diff gap", f"{level} interval", "level", "shift"]
        rows = [head]
        for one in self.experiments:
            log, diff = (one.log, one.log_lift_se), (one.diff, one.diff_se)
            gaps = self._gaps(log, diff, one.reason, z)
            level = "none" if one.level is None else f"{one.level:+.1%}"
            shift = "none" if one.shift is None else f"{one.shift:.2f}"
            rows.append([one.experiment, str(one.n_control + one.n_treatment), *gaps, level, shift])
            arms = [arm for arm in self.arms if arm.experiment == one.experiment]
            for arm in arms if len(arms) > 1 else ():
                log, diff = (None, None), (None, None)
                if arm.gap_log_se is not None:
                    log = arm.outcome_log - arm.index_log, arm.gap_log_se
                if arm.gap_diff_se is not None:
                    diff = arm.outcome_diff - arm.index_diff, arm.gap_diff_se
                gaps = [
                    cell if cell != "none" else "" for cell in self._gaps(log, diff, arm.reason, z)
                ]
                rows.append([f"  {arm.arm}", str(arm.n_control + arm.n_treatment), *gaps, "", ""])
        return rows

    @staticmethod
    def _gaps(log: tuple, diff: tuple, reason: str | None, z: float) -> list[str]:
        """A gap and its interval as a lift and then as a difference, or "none"."""
        cells = ["none" if diff[0] is None or reason is None else REASONS[reason], ""]
        if log[0] is not None:
            low, high = (math.expm1(log[0] + side * z * log[1]) for side in (-1, 1))
            cells = [f"{math.expm1(log[0]):+.1%}", f"{low:+.1%} to {high:+.1%}"]
        if diff[0] is None:
            return [*cells, "none", ""]
        half = z * diff[1]
        low, high = diff[0] - half, diff[0] + half
        return [*cells, f"{diff[0]:+.3g}", f"{low:+.3g} to {high:+.3g}"]

    def _averages(self) -> list[str]:
        """The average gap on each scale, and the arms beyond their own error."""
        lines = [self.finding()]
        if (lift := self.pooled("lift")).mean is not None:
            lines[0] += f" (p = {lift.q_p_value:.2g})"
        if (diff := self.pooled("diff")).mean is not None:
            lines.append(
                f"in the outcome's units the gap was {diff.mean:+.3g} on average "
                f"({diff.lower:+.3g} to {diff.upper:+.3g}), and "
                f"{_differ(diff, self.alpha, f'{diff.spread:.3g}')} (p = {diff.q_p_value:.2g})"
            )
        if tenths := self._tenths_said():
            if left := sum(not _compared(one) for one in self.tenths):
                tenths += f"; {_counted(left, 'tenth')} left out, with fewer than {_TENTH_FEWEST} "
                tenths += "users in an arm, or no spread"
            lines.append(tenths)
        elif self.tenths:
            lines.append(
                f"no past experiment has two tenths of users by the index with {_TENTH_FEWEST} "
                "users or more in each arm and a spread, so whether the gap depends on the index "
                "is not shown"
            )
        if outliers := self.outliers():
            lines.append(f"{outliers}; by chance about {self.alpha:.0%} of arms would")
        return lines + self._slope_lines()

    def _calls(self) -> list[Piece]:
        """The calls of the outcome against those of the index, and how often they agree."""
        arms = [one for one in self.arms if one.gap_diff_se is not None]
        if not arms:
            return []
        count = Counter((one.outcome_call, one.index_call) for one in arms)
        table = [["outcome's call \\ index's", *CALLS]]
        table += [[row, *(str(count[row, column]) for column in CALLS)] for row in CALLS]
        seen = Counter(one.outcome_call for one in arms)
        said = Counter(one.index_call for one in arms)
        agree = sum(count[call, call] for call in CALLS) / len(arms)
        chance = sum(seen[call] * said[call] for call in CALLS) / len(arms) ** 2
        lines: list[Piece] = ["", table]
        lines.append(f"they agree on {agree:.0%} of arms; by chance they would on {chance:.0%}")
        if (better := self.better) is not None:
            both = count[better, better]
            shown = f"precision {both / said[better]:.0%}" if said[better] else None
            found = f"recall {both / seen[better]:.0%}" if seen[better] else None
            shown = shown or "no precision, as the index never made it"
            found = found or "no recall, as the outcome never made it"
            lines.append(f"of the call to launch ({better!r}): {shown}, {found}")
        moved = sum(one.index_call != "inconclusive" for one in arms)
        lines.append(
            "a wrong weight shows only where the index's columns move; the index itself is seen "
            f"to move in {moved} of {_of(len(arms))}"
        )
        return lines


def _differ(pooled: Pooled, alpha: float, size: str) -> str:
    """How the experiments' gaps differ: a size only where the test finds more than chance."""
    if pooled.q_p_value >= alpha or not pooled.spread:
        return "the experiments' gaps differ by no more than chance can explain"
    return f"beyond chance, the gap differs between experiments by about {size}"


def _size(spread: float, scale: str) -> str:
    """A spread about a line on the lift as a percent, on the difference as it is."""
    return f"{math.expm1(spread):.1%}" if scale == "lift" else f"{spread:.3g}"


def _ends(low: float, high: float, digits: str) -> str:
    """An interval in words, each end by its size and way."""
    near, far = (format(abs(end), digits) for end in (low, high))
    if high < 0:
        return f"{far} to {near} lower"
    return f"{near} to {far} higher" if low > 0 else f"from {near} lower to {far} higher"


def _of(arms: int) -> str:
    return f"{arms} arm{'' if arms == 1 else 's'}"


def _counted(n: int, what: str) -> str:
    """A number of things, as a sentence says it."""
    return f"{ {0: 'no', 1: 'one'}.get(n, n) } {what}{'' if n <= 1 else 's'}"
