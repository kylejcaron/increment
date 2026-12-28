"""Compute bandit arm weights from each arm's results so far."""

import math
from collections.abc import Mapping, Sequence
from decimal import Decimal
from hashlib import sha256
from numbers import Real
from typing import NoReturn, cast

from increment._canonical import canonical_json_bytes
from increment.errors import InvalidRequestError, raiser, refusals
from increment.estimation._bandit_weights import NumberSummary, RateSummary, bandit_chances

from ._config import _is_scalar
from ._types import BanditWeights, _ArmWeight

_REFUSALS = refusals(
    InvalidRequestError,
    {
        "bandit.invalid_goal": "Invalid bandit goal: {field} {reason}.",
        "bandit.invalid_results": "Invalid bandit results: {field} {reason}.",
    },
)
_raise = raiser(_REFUSALS)
_MAX_ARMS = 50
_MAX_COUNT = 10**12
# Round limits, well inside the sizes at which the square of a mean, sd or bar overflows or becomes 0.
_SMALLEST, _LARGEST = 1e-100, 1e100
_SIZE_REASON = "must be a finite number that is 0, or between 1e-100 and 1e100 in size"
_TOTAL_BPS = 10_000
# One unit in ten goes to an arm picked evenly; the rest follow the chance of being the right pick.
_EXPLORING_SHARE = 0.10
_FOLLOWING_SHARE = 0.90


def _invalid_goal(field: str, reason: str) -> NoReturn:
    _raise("bandit.invalid_goal", field=field, reason=reason)


def _invalid_results(field: str, reason: str) -> NoReturn:
    _raise("bandit.invalid_results", field=field, reason=reason)


def _mapping(value: object) -> Mapping[str, object] | None:
    """Return a mapping as one; else ``None``. Its keys are checked where they are read."""
    return cast("Mapping[str, object]", value) if isinstance(value, Mapping) else None


def _real(value: object) -> float | None:
    """Read a real number or ``Decimal`` that is 0 or of a size the rule can square.

    A NumPy scalar is a real number. Anything else is ``None``.
    """
    if isinstance(value, bool) or not isinstance(value, Real | Decimal):
        return None
    try:
        number = float(value)
    except (OverflowError, ValueError):
        # An integer too large for a float, or a signaling ``Decimal`` NaN.
        return None
    return number if number == 0 or _SMALLEST <= abs(number) <= _LARGEST else None


def _whole(value: object) -> int | None:
    """Read a real number or ``Decimal`` with a whole value, such as an integer; else ``None``."""
    number = _real(value)
    return int(number) if number is not None and number.is_integer() else None


def _goal(
    minimize: object, maximize: object, require: object
) -> tuple[str, str, tuple[str, str, float] | None]:
    """Check the goal; return its metric, the argument naming it, and the bar.

    The bar is its metric, ``"at_least"`` or ``"at_most"``, and its value.
    """
    if (minimize is None) == (maximize is None):
        _invalid_goal("minimize", "or maximize: give exactly one of minimize and maximize")
    main, direction = (minimize, "minimize") if maximize is None else (maximize, "maximize")
    if not isinstance(main, str) or not main:
        _invalid_goal(direction, "must be the name of a metric, as a nonempty string")
    if require is None:
        return main, direction, None
    bars = _mapping(require)
    if bars is None or len(bars) != 1:
        _invalid_goal(
            "require",
            'must hold one metric and its bar, as {metric: {"at_least": bar}} or '
            '{metric: {"at_most": bar}}',
        )
    ((metric, raw_bar),) = bars.items()
    if not isinstance(metric, str) or not metric:
        _invalid_goal("require", "must name its metric with a nonempty string")
    if metric == main:
        _invalid_goal("require", f"must name a metric other than the one to {direction}")
    bar = _mapping(raw_bar)
    if bar is None or len(bar) != 1 or next(iter(bar)) not in ("at_least", "at_most"):
        _invalid_goal(f"require.{metric}", 'must be {"at_least": bar} or {"at_most": bar}')
    ((side, raw_value),) = bar.items()
    value = _real(raw_value)
    if value is None:
        _invalid_goal(f"require.{metric}.{side}", _SIZE_REASON)
    return main, direction, (metric, side, value)


def _arm_results(arms: object) -> tuple[tuple[str, ...], list[Mapping[str, object]]]:
    """Check the arms; return their keys in order and each arm's results by metric."""
    by_key = _mapping(arms)
    if by_key is None or not 2 <= len(by_key) <= _MAX_ARMS:
        _invalid_results(
            "arms", f"must map each of 2 to {_MAX_ARMS} arm keys to that arm's results"
        )
    for key in by_key:
        if not _is_scalar(key):
            _invalid_results(
                "arms", "must have keys that are nonempty strings of valid Unicode text"
            )
    keys = tuple(sorted(by_key))
    results: list[Mapping[str, object]] = []
    for key in keys:
        arm = _mapping(by_key[key])
        if arm is None:
            _invalid_results(f"arms.{key}", "must map each metric name to the arm's results on it")
        results.append(arm)
    return keys, results


def _cell(key: str, metric: str, raw: object) -> tuple[str, str, Mapping[str, object], bool]:
    """Check a summary's fields; return its arm, metric, itself and whether it is yes or no per unit."""
    summary = _mapping(raw)
    if summary is not None and "n" in summary:
        if "successes" in summary:
            if len(summary) == 2:
                return key, metric, summary, True
        elif "mean" in summary and len(summary) == 2 + ("sd" in summary):
            return key, metric, summary, False
    _invalid_results(
        f"arms.{key}.{metric}",
        'must be {"n", "mean", "sd"} for a number per unit or {"n", "successes"} for yes or no '
        "per unit, with no other field",
    )


def _values(cell: tuple[str, str, Mapping[str, object], bool]) -> NumberSummary | RateSummary:
    """Check and read one summary. A mean with no results and an sd with fewer than two are not read."""
    key, metric, summary, rate = cell
    n = _whole(summary["n"])
    if n is None or not 0 <= n <= _MAX_COUNT:
        _invalid_results(
            f"arms.{key}.{metric}.n", f"must be a whole number from 0 through {_MAX_COUNT:,}"
        )
    if rate:
        count = _whole(summary["successes"])
        if count is None or not 0 <= count <= n:
            _invalid_results(
                f"arms.{key}.{metric}.successes", "must be a whole number from 0 through n"
            )
        return RateSummary(n=n, successes=count)
    mean = 0.0 if n == 0 else _real(summary["mean"])
    if mean is None:
        _invalid_results(f"arms.{key}.{metric}.mean", _SIZE_REASON)
    sd = None
    if n >= 2:
        raw_sd = summary.get("sd")
        if raw_sd is None:
            _invalid_results(f"arms.{key}.{metric}.sd", "is required when n is 2 or more")
        sd = _real(raw_sd)
        if sd is None or sd < 0:
            _invalid_results(
                f"arms.{key}.{metric}.sd",
                "must be a finite number that is 0, or from 1e-100 through 1e100",
            )
    return NumberSummary(n=n, mean=mean, sd=sd)


def _summaries(
    results: Sequence[Mapping[str, object]], keys: Sequence[str], metrics: Sequence[str]
) -> list[list[NumberSummary] | list[RateSummary]]:
    """Check each summary's fields, then its kind, then read each metric from every arm."""
    cells = [
        _cell(key, metric, arm[metric])
        for metric in metrics
        for key, arm in zip(keys, results, strict=True)
    ]
    for index, (key, metric, _, rate) in enumerate(cells):
        # The first arm in key order sets the kind.
        if rate is not cells[index - index % len(keys)][3]:
            _invalid_results(
                f"arms.{key}.{metric}",
                f"must be {'a number' if rate else 'yes or no'} per unit, as in arm {keys[0]}",
            )
    read = [_values(cell) for cell in cells]
    return [
        cast("list[NumberSummary] | list[RateSummary]", read[start : start + len(keys)])
        for start in range(0, len(cells), len(keys))
    ]


def _basis_points(chances: Sequence[float]) -> list[int]:
    """Split 10,000 basis points: an even exploring share, the rest by chance."""
    raw = [
        _TOTAL_BPS * (_EXPLORING_SHARE / len(chances) + _FOLLOWING_SHARE * chance)
        for chance in chances
    ]
    weights = [math.floor(value) for value in raw]
    # Leftover points go to the largest remainders; the stable sort lets the earlier key win a tie.
    by_remainder = sorted(range(len(raw)), key=lambda index: weights[index] - raw[index])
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
        A value may be a ``Decimal``.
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
    # Every input is checked before anything is calculated; only the goal's metrics are read.
    main, direction, bar = _goal(minimize, maximize, require)
    keys, results = _arm_results(arms)
    named = [(main, direction)] if bar is None else [(main, direction), (bar[0], "require")]
    for metric, argument in named:
        if not any(metric in arm for arm in results):
            _invalid_goal(argument, f"must name a metric the arms report; none reports {metric}")
    for metric, _ in named:
        for key, arm in zip(keys, results, strict=True):
            if metric not in arm:
                _invalid_results(f"arms.{key}", f"must report {metric}, which the goal names")
    read = _summaries(results, keys, [metric for metric, _ in named])
    on_bar, bar_value, bar_at_least = None, None, True
    if bar is not None:
        on_bar = read[1]
        metric, side, bar_value = bar
        bar_at_least = side == "at_least"
        if isinstance(on_bar[0], RateSummary) and not 0 < bar_value < 1:
            # No arm could ever be shown to clear a rate bar of exactly 0 or 1.
            _invalid_goal(
                f"require.{metric}.{side}", "must be above 0 and below 1 for a yes or no metric"
            )
    right, clears = bandit_chances(
        read[0],
        lower_is_better=minimize is not None,
        bar=on_bar,
        bar_value=bar_value,
        bar_at_least=bar_at_least,
    )
    weighted: list[_ArmWeight] = [
        {"key": key, "weight_bps": weight}
        for key, weight in zip(keys, _basis_points(right), strict=True)
    ]
    chance_clears_bar: dict[str, float | None] | None = None
    if on_bar is not None and clears is not None:
        # With no results the chance would only show the starting point.
        chance_clears_bar = {
            key: round(chance, 4) if summary.n else None
            for key, summary, chance in zip(keys, on_bar, clears, strict=True)
        }
    return {
        "revision": "bandit-" + sha256(canonical_json_bytes(weighted)).hexdigest()[:16],
        "arms": weighted,
        "chance_clears_bar": chance_clears_bar,
        "chance_right_pick": {
            key: round(chance, 4) for key, chance in zip(keys, right, strict=True)
        },
    }
