"""Compute bandit arm weights from each arm's results so far."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from numbers import Integral, Real
from typing import cast

from increment._canonical import canonical_json_bytes
from increment.estimation._bandit_weights import NumberSummary, RateSummary, bandit_chances

from ._types import BanditWeights, _ArmWeight

_TOTAL_BPS = 10_000
# One unit in ten goes to an arm picked evenly; the rest follow the chance of being the right pick.
_EXPLORING_SHARE = 0.10
_FOLLOWING_SHARE = 0.90


@dataclass(frozen=True, slots=True)
class _Request:
    """A goal and each arm's results on the metrics it names, in arm key order."""

    keys: tuple[str, ...]
    main: list[NumberSummary] | list[RateSummary]
    lower_is_better: bool
    bar: list[NumberSummary] | list[RateSummary] | None
    bar_value: float | None
    bar_at_least: bool


def _count(value: object) -> int:
    """Read a count given as an integer or as a float with a whole value."""
    if isinstance(value, Integral):
        return int(value)
    if isinstance(value, float) and value.is_integer():
        return int(value)
    raise TypeError(f"expected a whole number, got {value!r}")


def _value(value: object) -> float:
    """Read a real number, including a NumPy scalar."""
    if isinstance(value, Real):
        return float(value)
    raise TypeError(f"expected a number, got {value!r}")


def _rate(summary: Mapping[str, object]) -> RateSummary:
    return RateSummary(n=_count(summary["n"]), successes=_count(summary["successes"]))


def _number(summary: Mapping[str, object]) -> NumberSummary:
    # A mean with no results and an sd with fewer than two are not read.
    n = _count(summary["n"])
    return NumberSummary(
        n=n,
        mean=_value(summary["mean"]) if n else 0.0,
        sd=_value(summary["sd"]) if n >= 2 else None,
    )


def _summaries(
    arms: Mapping[str, object], keys: Sequence[str], metric: str
) -> list[NumberSummary] | list[RateSummary]:
    """Read one metric from every arm; a summary with ``successes`` is a rate."""
    raw = [
        cast("Mapping[str, object]", cast("Mapping[str, object]", arms[key])[metric])
        for key in keys
    ]
    if "successes" in raw[0]:
        return [_rate(summary) for summary in raw]
    return [_number(summary) for summary in raw]


def _read(
    arms: Mapping[str, object],
    minimize: str | None,
    maximize: str | None,
    require: Mapping[str, object] | None,
) -> _Request:
    """Read the goal and, from each arm, only the metrics the goal names."""
    keys = tuple(sorted(arms))
    main = _summaries(arms, keys, cast("str", minimize if maximize is None else maximize))
    bar, bar_value, bar_at_least = None, None, True
    if require is not None:
        ((metric, rule),) = require.items()
        ((side, value),) = cast("Mapping[str, object]", rule).items()
        bar, bar_value, bar_at_least = (
            _summaries(arms, keys, metric),
            _value(value),
            side == "at_least",
        )
    return _Request(
        keys=keys,
        main=main,
        lower_is_better=minimize is not None,
        bar=bar,
        bar_value=bar_value,
        bar_at_least=bar_at_least,
    )


def _basis_points(chances: Sequence[float]) -> list[int]:
    """Split 10,000 basis points: an even exploring share, the rest by chance."""
    raw = [
        _TOTAL_BPS * (_EXPLORING_SHARE / len(chances) + _FOLLOWING_SHARE * chance)
        for chance in chances
    ]
    # A value within 1e-9 below a whole number is that number.
    weights = [math.floor(value + 1e-9) for value in raw]
    # Leftover points go to the largest remainders; the stable sort lets the earlier key win a tie.
    # Rounding the remainders makes arms with the same results tie exactly.
    by_remainder = sorted(range(len(raw)), key=lambda index: -round(raw[index] - weights[index], 9))
    for index in by_remainder[: _TOTAL_BPS - sum(weights)]:
        weights[index] += 1
    return weights


def bandit_weights(
    arms: Mapping[str, object],
    *,
    minimize: str | None = None,
    maximize: str | None = None,
    require: Mapping[str, object] | None = None,
) -> BanditWeights:
    """Compute arm weights from each arm's results so far and a goal.

    Each arm keeps an equal part of one tenth of the units. The rest follow
    each arm's chance of being the right pick: the best on the goal's metric
    among arms whose average meets the bar, or the closest to the bar when
    none meets it. The chances come from a simple model of each arm's average
    and are not confidence statements or a basis for a launch decision.

    Parameters
    ----------
    arms : Mapping[str, object]
        Each arm's results by metric name. A number per unit is
        ``{"n": count, "mean": average, "sd": standard deviation}``, with
        ``sd`` ``None`` below two results. Yes or no per unit is
        ``{"n": count, "successes": count}``. An arm with no results is valid.
    minimize : str | None
        Metric to make as small as possible. Give this or ``maximize``.
    maximize : str | None
        Metric to make as large as possible. Give this or ``minimize``.
    require : Mapping[str, object] | None
        One metric and the bar its average must meet, as
        ``{metric: {"at_least": bar}}`` or ``{metric: {"at_most": bar}}``.

    Returns
    -------
    BanditWeights
        A revision that names the weights, the arms with weights in basis
        points that total 10,000, ready for ``compile_allocation``, and the
        chances behind them rounded to 4 decimals. ``chance_clears_bar`` is
        ``None`` without a bar, and holds ``None`` for an arm with no results
        on the bar's metric.
    """
    request = _read(arms, minimize, maximize, require)
    right, clears = bandit_chances(
        request.main,
        lower_is_better=request.lower_is_better,
        bar=request.bar,
        bar_value=request.bar_value,
        bar_at_least=request.bar_at_least,
    )
    weighted: list[_ArmWeight] = [
        {"key": key, "weight_bps": weight}
        for key, weight in zip(request.keys, _basis_points(right), strict=True)
    ]
    chance_clears_bar: dict[str, float | None] | None = None
    if request.bar is not None and clears is not None:
        # With no results the chance would only show the starting point.
        chance_clears_bar = {
            key: round(chance, 4) if summary.n else None
            for key, summary, chance in zip(request.keys, request.bar, clears, strict=True)
        }
    return {
        "revision": "bandit-" + sha256(canonical_json_bytes(weighted)).hexdigest()[:16],
        "arms": weighted,
        "chance_clears_bar": chance_clears_bar,
        "chance_right_pick": {
            key: round(chance, 4) for key, chance in zip(request.keys, right, strict=True)
        },
    }
