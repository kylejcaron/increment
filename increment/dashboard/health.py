"""The Health tab: whether the arms hold their planned shares, and what else was checked."""

from collections.abc import Mapping
from itertools import cycle
from typing import Any

import pandas as pd
from coeftable import DateAxis, Passthrough, Rule, Sparkline

import increment as incr
from increment.dashboard.layout import Page, misfit, straddled
from increment.dashboard.markup import Html, folded, h, joined, listed, table
from increment.dashboard.series import ARMS, CONTROL
from increment.dashboard.tables import LIGHT, _KeyedTable, _theme, fragment, title
from increment.dashboard.text import PERCENT, PLAIN, Format, count, listing

PILLS = {  # "described" is seen, not tested
    "consistent": ("In order", "good"),
    "described": ("In order", "good"),
    "mismatch": ("Out of order", "bad"),
    "warning": ("Look into it", "inconclusive"),
    "unavailable": ("Not available", "open"),
}
CHECKS = {
    "arm_sizes": "Arm sizes",
    "unassigned_units": "Units without an arm",
    "units_in_two_arms": "Units in two arms",
    "trigger": "Trigger",
    "triggered_arm_sizes": "Arm sizes among triggered units",
    "trigger_rates": "How often each arm triggers",
    "trigger_days": "Days read",
    "trigger_feed": "Events behind the trigger",
}
SHARED = ("planned", "rates")
SHOWN = 3  # messages per metric before folding


def tab(page: Page) -> Html:
    sizes = page.first.sample_ratio
    head = h("div", h("h2", "Experiment health"), class_="section-head")
    parts = [_status(sizes), _sizes(page, sizes), _others(page), _caution(page)]
    return h("section", head, *parts, id="health")


def _status(sizes: Any) -> Html:
    if sizes.finding == "consistent":
        label, tone, note = "✓ Allocation check passed", "good", None
    elif sizes.finding == "mismatch":
        label, tone, note = "Allocation mismatch", "bad", misfit(sizes)
    else:
        label, tone = "Allocation not checked", "open"
        note = incr.explain(sizes.reason) if sizes.reason else None
    return h("p", h("strong", label), f" {note}" if note else None, class_=f"health-status {tone}")


def _sizes(page: Page, sizes: Any) -> Html | None:
    if not sizes.counts:
        return None
    total = sum(sizes.counts.values())
    observed = bool(total) and not straddled(sizes)
    head = ["Arm", "Enrolled clusters" if sizes.clusters else "Enrolled units"]
    if sizes.picked:
        head.append("Triggered")
    if sizes.then:
        head.append(f"Of the first {count(sum(sizes.then.values()))}")
    if observed:
        head.append("Observed share")
    head.append("Target share")
    rows = [_row(page, sizes, arm, total, observed=observed) for arm in sizes.counts]
    return h("div", table(head, rows, class_="health-table"), _over_time(page), class_="card")


def _row(page: Page, sizes: Any, arm: str, total: int, *, observed: bool) -> list[object]:
    tone = page.arms.get(arm, "arm1")
    target = sizes.expected.get(arm) if sizes.expected else None
    tag = h("span", "Control" if tone == "control" else "Treatment", class_=f"tag {tone}")
    cells: list[object] = [joined([arm, tag]), count(sizes.counts[arm])]
    if sizes.picked:
        cells.append(count(sizes.picked.get(arm)))
    if sizes.then:
        part, whole = sizes.then.get(arm), sum(sizes.then.values())
        cells.append(PERCENT.text(part / whole) if part is not None and whole else "–")
    if observed:
        share = sizes.counts[arm] / total
        tick = h("b", style=f"left:{100 * target:.2f}%") if target is not None else None
        drawn = h("i", style=f"width:{100 * share:.2f}%")
        aria = f"Observed {PERCENT.text(share)}"
        bar = h("span", drawn, tick, class_=f"bar {tone}", role="img", aria_label=aria)
        cells.append(joined([bar, PERCENT.text(share)]))
    cells.append(PERCENT.text(target) if target is not None else "–")
    return cells


def _over_time(page: Page) -> Html | None:
    rows: list[Any] = list(getattr(page.views.shares, "rows", None) or ())
    if not any(r.share is not None for r in rows):
        return None
    arms = list(dict.fromkeys(r.arm for r in rows))
    planned = {r.arm: r.planned for r in rows if r.planned is not None}
    index = {arm: str(n) for n, arm in enumerate(arms)}
    treated = cycle(ARMS)
    colours = {arm: CONTROL if page.arms.get(arm) == "control" else next(treated) for arm in arms}
    trend = pd.DataFrame(
        [
            {
                "row": index[r.arm],
                "side": r.arm,
                "date": pd.Timestamp(r.date),
                "y": r.share,
                "lo": r.share_lower,
                "hi": r.share_upper,
                "planned": planned.get(r.arm),
            }
            for r in rows
        ]
    )
    share = Sparkline(
        label="Share by day",
        value="y",
        ci=("lo", "hi"),
        x="date",
        data=trend,
        series="side",
        series_colors=colours,
        ref=None,
        show_ribbon=True,
        annotations=(Rule(at="planned", axis="y", color=LIGHT["muted"], width=1, dash="dashed"),),
        width=560,
        height=90,
        show_y_axis=True,
        autoscale="robust",
        scale="table",
        axis_fmt=DateAxis(),
        y_axis_fmt=PERCENT.text,
    )
    main = pd.DataFrame(
        [{"row": index[arm], "arm": joined([arm]), "planned": planned.get(arm)} for arm in arms]
    )
    grid = _KeyedTable(main, rows="row", columns=[Passthrough("Arm", "arm"), share], theme=_theme())
    return folded("Allocation over time", fragment(grid))


def _others(page: Page) -> Html | None:
    checks = getattr(page.views.checks, "rows", ())
    rows = [r for r in checks if r.check != "arm_sizes" and r.finding != "not_asked"]
    if not rows:
        return None
    return h(
        "div",
        h("h3", "Other checks"),
        listed((_check(r) for r in rows), class_="checks"),
        class_="card",
    )


def _check(row: Any) -> Html:
    label, tone = PILLS[row.finding]
    why = incr.health.REASONS.get(row.reason) if row.reason else None
    numbers = [
        f"{_detail(v, PERCENT if k in SHARED else PLAIN)} {k.replace('_', ' ')}"
        for k, v in (row.details or {}).items()
        if v is not None and not isinstance(v, bool)
    ]
    tag = h("span", label, class_=f"badge {tone}", title=why)
    shown = h("span", "; ".join(numbers), class_="muted") if numbers else None
    return joined([h("strong", check_name(row)), tag, shown])


def check_name(one: Any) -> str:
    about = one.metric or one.feed
    return CHECKS.get(one.check, one.check) + (f": {about}" if about else "")


def _detail(value: object, form: Format) -> str:
    if isinstance(value, Mapping):
        return listing(f"{key} {_detail(one, form)}" for key, one in value.items())
    if isinstance(value, float):
        return form.text(value)
    return count(value) if value is None or isinstance(value, int) else str(value)


def _caution(page: Page) -> Html | None:
    found: dict[str | None, dict[str, set[int]]] = {}
    for index, result in enumerate(page.views.results):
        for note in result.notes:
            found.setdefault(note.metric, {}).setdefault(note.message, set()).add(index)
    if not found:
        return None
    blocks = [_metric(name, found[name]) for name in sorted(found, key=lambda n: n is not None)]
    return h("div", h("h3", "Results needing caution"), *blocks, class_="card")


def _metric(name: str | None, messages: dict[str, set[int]]) -> Html:
    items = [_message(text, len(held)) for text, held in messages.items()]
    rest = (
        folded(f"{len(items) - SHOWN} more", listed(items[SHOWN:])) if len(items) > SHOWN else None
    )
    head = h("h4", "Experiment" if name is None else title(name))
    return h("div", head, listed(items[:SHOWN]), rest)


def _message(text: str, held: int) -> Html:
    times = "result" if held == 1 else "results"
    said = f"{text[:1].upper()}{text[1:].rstrip('.')}."
    return joined([said, h("span", f" {held} {times}", class_="muted")])
