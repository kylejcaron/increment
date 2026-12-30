"""The Interactions view: whether another experiment changes an experiment's effect."""

from typing import Any

import increment as incr
from increment.dashboard.layout import choice, note, pick
from increment.dashboard.markup import Html, folded, h, joined, table
from increment.dashboard.tables import ROLE, estimates, fragment, title
from increment.dashboard.text import PERCENT, PLAIN, TONES, Format, confidence, count
from increment.errors import refuse

INTERACTION = "interaction"  # the comparison of an experiment with another one's arms
PP = Format(100.0, decimals=1)  # percentage points, the unit in the heading
PP_WORDS = Format(100.0, after="\u00a0pp", decimals=1)
SIDES = ("higher", "lower")  # an interaction has a side, never a good or bad one


def check(overlap: Any, spec: incr.Spec | None) -> None:
    """Refuse what is not a scan of this experiment's own effect."""
    rows = overlap.rows if isinstance(overlap, incr.overlap.Overlap) else ()
    of, others = {row.experiment for row in rows}, {row.other for row in rows}
    arm = spec and spec.arm
    named = arm in of | others  # a table of one experiment may call its arms otherwise
    if len(of) == 1 and None not in of and (arm in of or not named):
        return
    refuse(
        "invalid_option",
        field="interactions",
        value=type(overlap).__name__,
        route=f"incr.overlap.scan(..., experiment='{arm if named else '<this experiment>'}')",
        reason="the page shows what changes the effect of its own experiment",
    )


def detected(overlap: Any) -> bool:
    """Whether an interaction with another experiment has a side."""
    return any(r.comparison == INTERACTION and r.finding in SIDES for r in overlap.rows)


def opening(overlap: Any) -> str:
    """The state the view opens in: its first metric, and the first pair that has a side."""
    for index, metric in enumerate(_metrics(overlap)):
        for given, row in enumerate(_rows(overlap, metric)):
            if row.finding in SIDES:
                return f"ixmetric:0 pair:{index}-{given}"
    return "ixmetric:0"


def tab(overlap: Any) -> Html:
    """Each metric's pairs with the change in its effect; one pair open beneath its table."""
    metrics = _metrics(overlap)
    others = len({row.other for row in overlap.rows})
    head = h(
        "div",
        h("h3", "Did another experiment change this effect?"),
        h("span", f"{others} other experiment{'s' * (others != 1)}", class_="ix-muted"),
        class_="ix-head",
    )
    names = dict(enumerate(map(title, metrics)))
    control = choice("ixmetric", names, 0) if len(metrics) > 1 else None
    cards = [_metric(overlap, index, metric) for index, metric in enumerate(metrics)]
    none = None if cards else h("p", "No other experiment was compared.", class_="ix-muted")
    return h("section", head, control, *cards, none, _method(overlap), class_="ix")


def _metrics(overlap: Any) -> list[str]:
    return list(dict.fromkeys(r.metric for r in overlap.rows if r.comparison == INTERACTION))


def _rows(overlap: Any, metric: str) -> list[Any]:
    return [r for r in overlap.rows if r.metric == metric and r.comparison == INTERACTION]


def _metric(overlap: Any, index: int, metric: str) -> Html:
    rows, opened = _rows(overlap, metric), opening(overlap).split()
    conversion = any(g.metric == metric and g.successes is not None for g in overlap.groups)
    lift = all(row.lift is not None for row in rows)
    points = lift or conversion  # the change is in percentage points
    first = "Other experiment"
    cells, details = [], []
    for given, row in enumerate(rows):
        pair = f"{index}-{given}"
        side = f"{row.finding.capitalize()} with {row.other} on"
        said = side if row.finding in SIDES else "None detected"
        control = pick(row.other, "pair", pair, on=f"pair:{pair}" in opened)
        cells.append({first: control} | _cells(pair, row, PP if points else PLAIN, said, lift=lift))
        details.append(_detail(overlap, row, pair, conversion=conversion))
    cells.sort(key=lambda cell: cell["found"] in ("None detected", "Unavailable"))
    head = f"Change in {'lift' if lift else 'effect'}{' (pp)' if points else ''}"
    body = fragment(estimates(cells, [first], head, PP if points else PLAIN))
    return h("div", h("div", body, class_="card"), *details, data_when=f"ixmetric:{index}")


def _cells(key: str, row: Any, form: Format, found: str, *, lift: bool) -> dict[str, Any]:
    """A comparison as a row of `estimates`: its lift, or its effect in the metric's units."""
    point, low, high = row.effect, row.effect_lower, row.effect_upper
    if lift:
        point, low, high = row.lift, row.lift_lower, row.lift_upper
    ends = f"[{form.text(low, signed=True)}, {form.text(high, signed=True)}]"
    span = h("div", "–" if low is None and high is None else ends, class_="interval")
    return {
        "row": key,
        "text": joined([h("div", h("strong", form.text(point, signed=True))), span]),
        "bar": point,
        "low": low,
        "high": high,
        "null": None,
        "found": "Unavailable" if point is None else found,
        "tone": ROLE[TONES.get(row.finding, "open")],
    }


def _detail(overlap: Any, row: Any, pair: str, *, conversion: bool) -> Html:
    """What an interaction rests on: the effect with the other experiment off, and on."""
    e, o = row.experiment, row.other
    about = (row.metric, e, o)
    by = {r.comparison: r for r in overlap.rows if (r.metric, r.experiment, r.other) == about}
    off, on = by["other off"], by["other on"]
    lift = all(one.lift is not None for one in (off, on, row))
    effect = PERCENT if lift else PP_WORDS if conversion else PLAIN
    change = PP_WORDS if lift or conversion else PLAIN
    spots = [
        (f"{e} with {o} off", off, effect),
        (f"{e} with {o} on", on, effect),
        ("Change", row, change),
    ]
    cells = [
        {"Comparison": joined([name])}
        | _cells(name, one, form, one.finding.replace("_", " ").capitalize(), lift=lift)
        for name, one, form in spots
    ]
    axis = PP if lift or conversion else PLAIN
    return h(
        "div",
        h("h3", o),
        fragment(estimates(cells, ["Comparison"], "Effect", axis)),
        _groups(overlap, row, conversion=conversion),
        class_="ix-detail",
        data_when=f"pair:{pair}",
    )


def _groups(overlap: Any, row: Any, *, conversion: bool) -> Html | None:
    e, o = row.experiment, row.other
    labels = {
        f"{e} off, {o} off": "both off",
        f"{e} on, {o} off": f"{e} on",
        f"{e} off, {o} on": f"{o} on",
        f"{e} on, {o} on": "both on",
    }
    held = {g.group: g for g in overlap.groups if g.metric == row.metric}
    found = [(said, held[group]) for group, said in labels.items() if group in held]
    if not found:
        return None
    heads = ["Group", "Units", "With a value", "Rate" if conversion else "Average"]
    rate = PERCENT if conversion else PLAIN
    body = [[said, count(g.units), count(g.n), rate.text(g.mean)] for said, g in found]
    if conversion:
        heads.append("Successes")
        body = [[*cells, count(g.successes)] for cells, (_, g) in zip(body, found, strict=True)]
    return h(
        "div",
        h("p", "Outcomes by group", class_="ix-label"),
        table(heads, body, class_="ix-groups"),
    )


def _method(overlap: Any) -> Html:
    levels = [r.confidence for r in overlap.rows if r.confidence is not None]
    tests = sum(r.p_adjusted is not None for r in overlap.rows)
    lines: list[object] = ["No unit is left out."]
    if overlap.left_out:
        units = count(overlap.left_out)
        lines = [f"{units} units are in too few of the experiments and are left out."]
    if levels:
        level = confidence(max(levels))
        lines.insert(0, f"Intervals at {level} confidence; {tests} tests share the error rate.")
    return folded("Method", *(h("p", line) for line in [*lines, *map(note, overlap.notes)]))
