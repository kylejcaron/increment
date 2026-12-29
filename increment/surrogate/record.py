"""What a check of an index against past experiments found, and how it prints."""

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, NamedTuple, Protocol

import numpy as np

from increment import pool
from increment.cells import REASONS
from increment.errors import refuse
from increment.numerics import critical
from increment.result import as_plain
from increment.tables import Piece, Printed, as_frame

CALLS = ("higher", "lower", "inconclusive")


class Fitted(Protocol):
    """What says which index is meant: its columns, constant and weights."""

    @property
    def columns(self) -> tuple[str, ...]: ...

    @property
    def constant(self) -> float: ...

    @property
    def weights(self) -> tuple[float, ...]: ...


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
    index_call: str  # what the long-term row would have said, its weights' error included
    reason: str | None = None  # why there is no estimate, a word of REASONS


class ExperimentGap(NamedTuple):
    """One experiment's gap, its treatment arms added up."""

    experiment: str
    arms: int
    n_control: int
    n_treatment: int
    diff: float | None  # the gap in the outcome's units
    diff_se: float | None
    log: float | None  # the gap of the lifts, on the log scale
    log_se: float | None
    level: float | None  # control's mean outcome over its mean index, less one
    level_se: float | None
    reason: str | None = None

    @property
    def lift(self) -> float | None:
        """How much larger the outcome's treatment-to-control ratio was than the index's."""
        return None if self.log is None else math.expm1(self.log)

    @property
    def log_lift_se(self) -> float | None:
        """The error of log(1 + lift)."""
        return self.log_se


class Pooled(NamedTuple):
    """The gaps pooled over experiments; a gap of the lifts is on the log scale."""

    experiments: int
    mean: float | None  # this and the next four: None below pool.FEWEST experiments
    lower: float | None
    upper: float | None
    spread: float | None  # the standard deviation between experiments
    q_p_value: float | None  # of "no spread"
    beyond: float | None  # the share of arms whose gap lies beyond its own error


@dataclass(frozen=True, slots=True, repr=False)
class IndexCheck(Printed):
    """How an index did on past experiments: each treatment arm's gap, and each experiment's."""

    columns: tuple[str, ...]  # of the index checked
    constant: float
    weights: tuple[float, ...]
    alpha: float
    better: str | None
    arms: tuple[ArmGap, ...]
    experiments: tuple[ExperimentGap, ...]

    def is_of(self, index: Fitted) -> bool:
        """Whether this is a check of that index: its columns, and its numbers to nine digits."""
        if self.columns != index.columns:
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
            reason = "the other check is of another index"
            value = ", ".join(other.columns)
            refuse("conflicting_option", field="index", value=value, route=again, reason=reason)
        for name in ("alpha", "better"):
            if getattr(self, name) != getattr(other, name):
                value, reason = getattr(other, name), "the two checks were made with different ones"
                route = f"{again[:-1]}, {name}={getattr(self, name)!r})"
                refuse("conflicting_option", field=name, value=value, route=route, reason=reason)
        named = {one.experiment for one in self.experiments}
        if twice := sorted(named & {one.experiment for one in other.experiments}):
            route = "incr.surrogate.check(index, {'<another name>': <the experiment's table>}, ...)"
            reason = "both checks hold an experiment of this name"
            value = ", ".join(twice)
            refuse(
                "conflicting_option", field="experiments", value=value, route=route, reason=reason
            )
        both = self.experiments + other.experiments
        return replace(self, arms=self.arms + other.arms, experiments=both)

    def pooled(self, scale: str = "lift") -> Pooled:
        """The gaps pooled over experiments: `"lift"`, on the log scale, or `"diff"`."""
        if scale == "lift":
            gaps = [(one.log, one.log_se) for one in self.experiments if one.log is not None]
            arms = [
                (one.outcome_log - one.index_log, one.gap_log_se)
                for one in self.arms
                if one.gap_log_se is not None
            ]
        else:
            gaps = [(one.diff, one.diff_se) for one in self.experiments if one.diff is not None]
            arms = [
                (one.outcome_diff - one.index_diff, one.gap_diff_se)
                for one in self.arms
                if one.reason is None
            ]
        z = critical(self.alpha / 2.0, None)
        beyond = sum(abs(gap) > z * se for gap, se in arms) / len(arms) if arms else None
        if len(gaps) < pool.FEWEST:
            return Pooled(len(gaps), None, None, None, None, None, beyond)
        y = np.array([gap for gap, _ in gaps])
        v = np.array([se * se for _, se in gaps])
        found = pool.spread_of(y, v, self.alpha)
        mean, lower, upper, _ = pool.pooled_mean(y, v, found.tau2, self.alpha)
        spread = math.sqrt(found.tau2)
        return Pooled(len(gaps), mean, lower, upper, spread, found.p_value, beyond)

    def finding(self) -> str:
        """What the lifts' gaps showed, in words that follow "in"."""
        pooled = self.pooled("lift")
        if pooled.mean is None:
            return (
                f"{pooled.experiments} past experiments with a lift gap, too few for an average "
                "gap or a spread"
            )
        gap = math.expm1(pooled.mean)
        return (
            f"{pooled.experiments} past experiments the outcome's treatment-to-control ratio was "
            f"on average {abs(gap):.1%} {'lower' if gap < 0 else 'higher'} than the index's, and "
            f"differed between experiments by {pooled.spread:.1%}"
        )

    def to_frame(self, backend: str | None = None) -> Any:
        """One row per experiment, with its gap on both scales, as a dataframe."""
        names = ("experiment", "arms", "n_control", "n_treatment", "lift", "log_lift_se")
        names += ("diff", "diff_se", "level", "level_se", "reason")
        return as_frame(self.experiments, names, backend, ExperimentGap)

    def to_dict(self) -> dict[str, object]:
        """The check as plain data."""
        return as_plain(self)

    def _parts(self) -> list[Piece]:
        lines: list[Piece] = [
            f"checked on {len(self.experiments)} past experiments, {len(self.arms)} treatment arms"
        ]
        lines += self._left_out()
        lines += ["", self._table(), "gap: the outcome's effect beside the index's; level: "]
        lines[-1] += "control's mean outcome over its mean index, less one"
        lines += ["", *self._averages()]
        lines += self._calls()
        return lines

    def _left_out(self) -> list[str]:
        """The experiments and arms without an estimate, and why."""
        lost = [(f"{one.experiment!r}", one.reason) for one in self.experiments if one.reason]
        lost += [(f"{one.experiment!r}, arm {one.arm!r}", one.reason) for one in self.arms]
        said = [f"  {who}: {REASONS[why]}" for who, why in lost if why]
        experiments = sum(one.reason is not None for one in self.experiments)
        arms = sum(one.reason is not None for one in self.arms)
        head = f"without an estimate, and left out of what follows: {experiments} experiments, "
        return [head + f"{arms} treatment arms", *said] if said else []

    def _table(self) -> list[list[str]]:
        z = critical(self.alpha / 2.0, None)
        level = f"{1.0 - self.alpha:.4g}"
        head = ["experiment", "users", "lift gap", f"{level} interval"]
        head += ["diff gap", f"{level} interval", "level"]
        rows = [head]
        for one in self.experiments:
            row = [one.experiment, str(one.n_control + one.n_treatment)]
            if one.log is None:
                row += ["none", ""]
            else:
                low, high = (math.expm1(one.log + side * z * one.log_se) for side in (-1, 1))
                row += [f"{one.lift:+.1%}", f"{low:+.1%} to {high:+.1%}"]
            if one.diff is None:
                row += ["none", ""]
            else:
                half = z * one.diff_se
                row += [f"{one.diff:+.3g}", f"{one.diff - half:+.3g} to {one.diff + half:+.3g}"]
            rows.append([*row, "none" if one.level is None else f"{one.level:+.1%}"])
        return rows

    def _averages(self) -> list[str]:
        """The average gap on each scale, and the arms beyond their own error."""
        lines = []
        for scale in ("lift", "diff"):
            pooled = self.pooled(scale)
            if pooled.mean is None:
                lines.append(
                    f"{scale}: {pooled.experiments} experiments with a gap are too few for an "
                    "average, so each stands alone above"
                )
                continue
            ends = (pooled.mean, pooled.lower, pooled.upper)
            if scale == "lift":
                mean, lower, upper = (f"{math.expm1(end):+.1%}" for end in ends)
                spread = f"{pooled.spread:.1%}"
            else:
                mean, lower, upper = (f"{end:+.3g}" for end in ends)
                spread = f"{pooled.spread:.3g}"
            lines.append(
                f"{scale}: average gap {mean} ({lower} to {upper}) over {pooled.experiments} "
                f"experiments; they differ by {spread}; p of no spread {pooled.q_p_value:.3g}"
            )
        for scale in ("lift", "diff"):
            if (beyond := self.pooled(scale).beyond) is not None:
                lines.append(
                    f"{beyond:.0%} of arms have a {scale} gap beyond its own error; about "
                    f"{self.alpha:.0%} would by chance"
                )
                break
        return lines

    def _calls(self) -> list[Piece]:
        """The calls of the outcome against those of the index, and how often they agree."""
        arms = [one for one in self.arms if one.reason is None]
        if not arms:
            return []
        count = {(row, column): 0 for row in CALLS for column in CALLS}
        for one in arms:
            count[one.outcome_call, one.index_call] += 1
        table = [["outcome's call \\ index's", *CALLS]]
        table += [[row, *(str(count[row, column]) for column in CALLS)] for row in CALLS]
        agree = sum(count[call, call] for call in CALLS) / len(arms)
        chance = (
            sum(
                sum(count[call, other] for other in CALLS)
                * sum(count[other, call] for other in CALLS)
                for call in CALLS
            )
            / len(arms) ** 2
        )
        lines: list[Piece] = ["", table]
        lines.append(f"they agree on {agree:.0%} of arms; by chance they would on {chance:.0%}")
        if self.better is not None:
            lines.append(_launch(arms, self.better))
        return lines


def _launch(arms: Sequence[ArmGap], better: str) -> str:
    """The precision and recall of the index's call to launch."""
    both = sum(one.index_call == one.outcome_call == better for one in arms)
    shown = []
    for name, calls in (("precision", "index_call"), ("recall", "outcome_call")):
        said = sum(getattr(one, calls) == better for one in arms)
        shown.append(f"{name} {f'{both / said:.0%}' if said else 'none to take it of'}")
    return f"of the call to launch ({better!r}): {', '.join(shown)}"
