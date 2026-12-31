"""Whether the data is in order, what was declared, and what the page lacks."""

from collections.abc import Mapping, Sequence

import increment as incr
from increment.dashboard.charts import Line, over_days
from increment.dashboard.effects import definition
from increment.dashboard.layout import Page, Section, csv_link, legend, misfit, straddled
from increment.dashboard.markup import Html, facts, folded, h, joined, listed, table
from increment.dashboard.text import (
    PERCENT,
    PLAIN,
    Format,
    between,
    confidence,
    count,
    listing,
    p_text,
)
from increment.dashboard.views import SHARES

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
SHARED = ("planned", "rates")  # details of a check that are shares


def checks(page: Page) -> Section:
    """Whether the data behind the results is in order."""
    sizes, shares, asked = page.first.sample_ratio, page.views.shares, page.views.checks
    if sizes.finding == "unavailable":
        text, why = "The arm sizes were not checked.", incr.explain(sizes.reason)
    else:
        text = misfit(sizes) if sizes.finding == "mismatch" else incr.explain(sizes.finding)
        why = (
            "This check may be repeated every day: a sound experiment fails it once in a thousand "
            f"(p = {p_text(sizes.p_value)})."
        )
    tone = {"consistent": "good", "mismatch": "bad"}.get(sizes.finding, "open")
    parts = [
        h("p", text, class_=f"verdict {tone}"),
        h("p", why),
        _sizes(sizes, pairs=page.first.spec.design.kind == "interleaved"),
    ]
    if shares is not None and shares.rows:
        drawn = _share_drawing(page, shares.rows)
        parts += [h("h3", "Arm sizes by day"), drawn, csv_link(shares.rows, SHARES)]
    others = [one for one in asked.rows if one.check != "arm_sizes"] if asked else []
    if others:
        parts += [h("h3", "Other checks"), table(["Check", "Found"], map(_checked, others))]
    return Section("Data checks", joined(parts))


def _sizes(sizes: object, *, pairs: bool) -> Html | None:
    if not sizes.counts:
        return None
    total = 0 if straddled(sizes) else sum(sizes.counts.values())
    shares, then = sizes.expected or {}, sizes.then or {}
    first = sum(then.values())
    return table(
        [
            "Arm",
            "First picks" if pairs else "Clusters" if sizes.clusters else "Units",
            *("Share", "Planned"),
            *([f"Of the first {first:,}"] if then else []),
        ],
        [
            [
                arm,
                count(n),
                PERCENT.text(n / total if total else None),
                PERCENT.text(shares.get(arm)),
                *([PERCENT.text(then[arm] / first)] if then else []),
            ]
            for arm, n in sizes.counts.items()
        ],
    )


def _share_drawing(page: Page, rows: Sequence) -> Html:
    dates = list(dict.fromkeys(row.date for row in rows))
    arms: dict[str, list] = {}
    for row in rows:
        arms.setdefault(row.arm, []).append((row.share, row.share_lower, row.share_upper))
    lines = [Line(arm, page.arms.get(arm, "arm1"), points) for arm, points in arms.items()]
    planned = {row.planned for row in rows} - {None}
    drawing, _ = over_days(
        dates, lines, PERCENT.tick, across=[(share, "margin") for share in planned]
    )
    level = confidence(rows[0].confidence)
    text = f"Each arm's share of all units up to a day, with its {level} band for that day alone. "
    text += "Dashed: the planned shares. " if planned else ""
    text += "The bands test nothing."
    head = ["Day", "Arm", "New units", "Units so far", "Share", "Band"]
    numbers = (
        [
            row.date,
            row.arm,
            count(row.units),
            count(row.units_so_far),
            PERCENT.text(row.share),
            between(PERCENT, row.share_lower, row.share_upper),
        ]
        for row in rows
    )
    table_of = folded("The numbers", table(head, numbers))
    return h("figure", h("figcaption", text), legend(lines), drawing, table_of)


def check_name(one: object) -> str:
    """What was asked, and of which metric or source."""
    about = one.metric or one.feed
    return CHECKS.get(one.check, one.check) + (f": {about}" if about else "")


def _checked(one: object) -> list[object]:
    """A check and what it found, in words."""
    said = {
        "consistent": "In order.",
        "mismatch": "Out of order.",
        "warning": "Look into it.",
        "described": "",
        "unavailable": "Cannot be answered.",
        "not_asked": "Not needed.",
    }[one.finding]
    why = one.reason and incr.health.REASONS.get(one.reason)
    held = [
        f"{_detail(value, PERCENT if key in SHARED else PLAIN)} {key.replace('_', ' ')}"
        for key, value in one.details.items()
    ]
    parts = [said, why and f"{why[0].upper()}{why[1:]}.", "; ".join(held) or None]
    return [check_name(one), " ".join(filter(None, parts))]


def _detail(value: object, form: Format) -> str:
    """A number behind a check, or those of every arm."""
    if isinstance(value, Mapping):
        return listing(f"{key} {_detail(one, form)}" for key, one in value.items())
    if isinstance(value, float):
        return form.text(value)
    return count(value) if isinstance(value, int) else "not known" if value is None else str(value)


def about(page: Page) -> Section:
    """What was declared, where it came from, and what this page lacks."""
    result, spec, design = page.first, page.first.spec, page.first.spec.design
    treated = [arm for arm, tone in page.arms.items() if tone != "control"]
    shares = getattr(design, "allocation", None) or {}
    sides = {"greater": "increases", "less": "decreases"}
    plan = [
        *page.about.items(),
        ("Compared", listing(treated) if treated else None),
        ("Against", listing(arm for arm in page.arms if arm not in treated) if treated else None),
        ("Design", design.kind),
        ("Planned shares", ", ".join(f"{arm} {share:g}" for arm, share in shares.items())),
        ("Units were drawn", getattr(design, "scheme", None)),
        ("Clusters", getattr(design, "cluster", None)),
        ("Chance of a false alarm (alpha)", f"{spec.alpha:g}"),
        ("Tests look at", sides.get(spec.alternative, "both sides")),
        ("False discovery rate of secondary metrics", f"{spec.fdr:g}"),
        ("Looks", spec.sequential and f"any number, {spec.sequential.method}"),
    ]
    metrics = [(name, definition(metric)) for name, metric in page.words.metrics.items()]
    made = {"Release": "release", "Made (UTC)": "created", "Data": "source"}
    saved = page.views.saved or result.provenance.get("plan_saved")
    saved = (
        f"{saved}; its file says so, which is no proof" if saved else "This page does not show it"
    )
    lacking = [
        joined([h("strong", f"{one.view}: "), f"{one.why}. ", h("code", one.route)])
        for one in page.views.missing
    ]
    parts = [
        facts(plan),
        h("h3", "Metrics"),
        facts(metrics),
        h("h3", "How this page was made"),
        facts(
            [
                *((name, result.provenance.get(key)) for name, key in made.items()),
                ("Plan saved", saved),
            ]
        ),
        joined([h("h3", "Not on this page"), listed(lacking)]) if lacking else None,
    ]
    return Section("About", joined(parts))
