"""The Health tab: whether the arms hold their planned shares, and what else was checked."""

from collections.abc import Mapping, Sequence
from typing import Any

from coeftable import Rule

import increment as incr
from increment.dashboard import series
from increment.dashboard.layout import CONTROL, Page, misfit, straddled
from increment.dashboard.markup import Html, folded, h, joined, listed, table
from increment.dashboard.tables import LIGHT, fragment, grid, title
from increment.dashboard.text import (
    ALLOCATION,
    ALLOCATION_OPEN,
    PERCENT,
    PLAIN,
    Format,
    count,
    listing,
    sentence,
)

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
HIDDEN = ("log_e_value",)  # the finding says what it means
SHOWN = 3  # messages per metric before folding


def tab(page: Page) -> Html:
    sizes = page.first.sample_ratio
    pairs = page.first.spec.design.kind == "interleaved"
    parts = [_status(sizes, pairs=pairs), _sizes(page, sizes), _others(page), _caution(page)]
    return h("section", *parts, id="health")


def _status(sizes: Any, *, pairs: bool) -> Html | None:
    """What the header's badge on arm sizes leaves to say; nothing when they fit."""
    label, tone = ALLOCATION.get(sizes.finding, ALLOCATION_OPEN)
    note = None
    if sizes.finding == "mismatch":
        note = misfit(sizes)
    elif sizes.finding not in ALLOCATION and sizes.reason:
        note = incr.explain(sizes.reason)
        if pairs and sizes.reason == "not_counted":
            note = sentence(incr.health.REASONS["no_first_picks"])
    return h("p", h("strong", label), f" {note}", class_=f"health-status {tone}") if note else None


def flagged(page: Page, *also: str) -> list[str]:
    """The checks that make the results doubtful, by name; those with the findings `also` too."""
    asked = getattr(page.views.checks, "rows", ())
    rows = [one for one in asked if one.finding in ("mismatch", *also)]
    named = [check_name(one) for one in rows]
    sizes = [CHECKS["arm_sizes"]] if page.first.sample_ratio.finding == "mismatch" else []
    return list(dict.fromkeys(named + sizes))


def _sizes(page: Page, sizes: Any) -> Html | None:
    counts, then = sizes.counts, sizes.then or {}
    if not counts:
        return None
    total, first = sum(counts.values()), sum(then.values())
    planned = {arm: (sizes.expected or {}).get(arm) for arm in counts}
    shares = {} if straddled(sizes) or not total else {a: n / total for a, n in counts.items()}
    counted = "Enrolled clusters" if sizes.clusters else "Enrolled units"
    if page.first.spec.design.kind == "interleaved":
        counted = "First picks"
    columns = [
        (counted, counts, count),
        ("Triggered", sizes.picked, count),
        (f"Of the first {count(first)}", {a: n / first for a, n in then.items()}, PERCENT.text),
        ("Observed share", {a: _bar(page, a, n, planned[a]) for a, n in shares.items()}, joined),
        ("Target share", planned, PERCENT.text),
    ]
    held = [column for column in columns if column[1]]
    rows = [[_arm(page, arm), *(form(of.get(arm)) for _, of, form in held)] for arm in counts]
    shown = table(["Arm", *(name for name, *_ in held)], rows, class_="health-table")
    return h("div", shown, _over_time(page), class_="card")


def _arm(page: Page, arm: str) -> Html:
    colour = page.arms.get(arm, LIGHT["muted"])
    label = "Control" if colour == CONTROL else "Treatment"
    if arm.lower() == label.lower():
        return joined([arm])
    return joined([arm, h("span", label, class_="tag", style=f"--tone:{colour}")])


def _bar(page: Page, arm: str, share: float, target: float | None) -> list[object]:
    """An arm's share as a bar with a mark at its target, and in words."""
    said = PERCENT.text(share)
    tick = h("b", style=f"left:{100 * target:.2f}%") if target is not None else None
    given = {"role": "img", "aria_label": f"Observed {said}", "class_": "bar"}
    tone = f"--tone:{page.arms.get(arm, LIGHT['muted'])}"
    return [h("span", h("i", style=f"width:{100 * share:.2f}%"), tick, style=tone, **given), said]


def _over_time(page: Page) -> Html | None:
    rows: Sequence[Any] = getattr(page.views.shares, "rows", ())
    if not any(row.share is not None for row in rows):
        return None
    dates = dict.fromkeys(row.date for row in rows)
    main, trend = [], []
    for n, ((arm,), group) in enumerate(series.by(rows, "arm").items()):
        planned = next((row.planned for row in group if row.planned is not None), None)
        main.append({"row": str(n), "Arm": joined([arm]), "planned": planned})
        trend += series.points(n, arm, "share", dates, group)
    plan = Rule(at="planned", axis="y", color=LIGHT["muted"], width=1, dash="dashed")
    colours = {row["side"]: page.arms.get(row["side"], LIGHT["muted"]) for row in trend}
    column = series.lines("Share by day", trend, colours, PERCENT, height=90, annotations=(plan,))
    return folded("Allocation over time", fragment(grid(main, ["Arm"], column)))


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
        if v is not None and not isinstance(v, bool) and k not in HIDDEN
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
    return joined([f"{sentence(text.rstrip('.'))}.", h("span", f" {held} {times}", class_="muted")])
