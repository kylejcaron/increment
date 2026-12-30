"""The metric panel: what a metric is, what each arm's row says, and every number behind it.

The page shows one section at a time; a click on a metric name opens its section.
"""

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import increment as incr
from increment.dashboard import text
from increment.dashboard.layout import Page
from increment.dashboard.markup import Html, facts, folded, h, table
from increment.dashboard.tables import brackets, outcome, title
from increment.dashboard.text import Words
from increment.dashboard.views import Views

if TYPE_CHECKING:
    from increment.result import ResultRow


def drawer(result: incr.Result, metrics: Mapping[str, incr.Metric], words: Words) -> Html:
    """The panel, holding a section for each metric of the result."""
    names = dict.fromkeys(row.metric for row in result.rows if row.metric is not None)
    page = Page(Views(whole=result), words, {}, ())
    sections = [
        _metric(
            name, metrics[name], [row for row in result.rows if row.metric == name], words, page
        )
        for name in names
    ]
    return h(
        "aside", *sections, id="panel", class_="panel", hidden=True, aria_label="Metric evidence"
    )


def _metric(
    name: str, metric: incr.Metric, rows: Sequence["ResultRow"], words: Words, page: Page
) -> Html:
    several = len(rows) > 1
    return h(
        "section",
        h(
            "header",
            h(
                "div",
                h("small", "Metric evidence", class_="kicker"),
                h("h3", title(name), tabindex=-1),
            ),
            h("button", "×", type="button", class_="close", aria_label="Close"),
            class_="panel-head",
        ),
        h("p", _sentence(definition(metric)), class_="panel-definition"),
        *(_arm(row, words, several=several) for row in rows),
        folded("Every number", *(exact(page, row) for row in rows)),
        data_metric=name,
        hidden=True,
    )


def _arm(row: "ResultRow", words: Words, *, several: bool) -> Html:
    reason = words.reason(row)
    return h(
        "div",
        h("h4", row.arm) if several else None,
        facts(
            [
                ("Arm", f"{row.arm} against {row.control_arm}"),
                ("Estimand", text.ESTIMANDS.get(row.estimand)),
                ("Effect", words.effect(row)),
                ("Interval", brackets(words, row)),
                ("Confidence", None if row.confidence is None else text.confidence(row.confidence)),
                ("Outcome", h("span", outcome(words, row), class_=f"label {words.tone(row)}")),
                ("Test", None if row.method is None else incr.explain(row.method)),
                ("p-value", text.p_text(row.p_value)),
                ("Margin", words.margin(row)),
            ]
        ),
        None if reason is None else h("p", reason, class_="panel-reason"),
        _groups(words, row),
    )


def _groups(words: Words, row: "ResultRow") -> Html | None:
    """Each arm's values, units, clusters and successes; a column that no arm fills is left out."""
    form = words.value_format(row.metric)
    columns = [
        ("Value", [row.control, row.treatment], lambda v: form.text(v)),
        ("Units", [row.n_control, row.n_treatment], lambda v: text.count(v)),
        ("Clusters", [row.clusters_control, row.clusters_treatment], lambda v: text.count(v)),
        ("Successes", [row.successes_control, row.successes_treatment], lambda v: text.count(v)),
    ]
    held = [
        (name, [shown(value) for value in values])
        for name, values, shown in columns
        if any(value is not None for value in values)
    ]
    if not held:
        return None
    head = ["", *(name for name, _ in held)]
    body = [
        [label, *(cells[i] for _, cells in held)]
        for i, label in enumerate(("Control", "Treatment"))
    ]
    return h(
        "details",
        h("summary", "Data by group"),
        table(head, body, class_="panel-groups"),
        open=True,
    )


def definition(metric: incr.Metric) -> str:
    """What a metric is, from the options it was declared with."""
    column, below = metric.outcome, metric.denominator
    base = {
        "mean": f"average of {column} per unit",
        "ratio": f"total of {column} over total of {below}",
        "conversion": f"share of units with {column}",
        "quantile": f"the {metric.q} quantile of {column} over units",
        "custom": f"your own statistic of {column}",
        "long_term": metric.index
        and f"what {metric.index.outcome} is expected to be in the long term, by an index of "
        f"{text.listing(metric.measured)}",
    }[metric.kind]
    first, after = metric.band or (None, None)
    until = "or later" if after is None else f"to {after - 1}"
    parts = [
        base,
        metric.better and f"{metric.better} is better",
        metric.band and f"on day {first} {until}, counted from entering as day 0",
        metric.days and f"over the first {metric.days} days of each unit",
        None if metric.floor is None else f"values below {metric.floor:g} raised to it",
        None if metric.cap is None else f"values above {metric.cap:g} cut to it",
        {"zero": "a missing value counts as 0", "skip": "a unit without a value is left out"}.get(
            metric.missing
        ),
        metric.covariates and f"adjusted for {text.listing(metric.covariates)}",
    ]
    return "; ".join(filter(None, parts))


def exact(page: Page, row: "ResultRow") -> Html:
    """Everything a row holds, in words, unrounded."""
    words, metric = page.words, page.words.metrics.get(row.metric)
    named = [words.name(row), row.segment, row.date, row.arm]
    names = [str(one) for one in named if one is not None]
    sides = {"greater": "above", "less": "below", "two-sided": "either side of"}
    side = sides.get(row.alternative)  # a statistic of your own may not say
    margin = words.margin(row)
    judged = {None: None, True: "yes", False: "no"}[row.selected]
    size = row.extra.get("family_size")
    held = [
        ("Measures", None if metric is None else definition(metric)),
        (
            "Control",
            _arm_counts(row.control, row.n_control, row.clusters_control, row.successes_control),
        ),
        (
            "Treatment",
            _arm_counts(
                row.treatment, row.n_treatment, row.clusters_treatment, row.successes_treatment
            ),
        ),
        ("Lift", _both(row.lift, row.lift_lower, row.lift_upper)),
        ("Difference", _both(row.diff, row.diff_lower, row.diff_upper)),
        (
            "Own scale",
            _both(row.effect, row.effect_lower, row.effect_upper) if row.scale == "own" else None,
        ),
        ("Shown on", {"lift": "lift", "diff": "difference", "own": "its own scale"}[row.scale]),
        ("Confidence", row.confidence and text.confidence(row.confidence)),
        ("Tested", side and f"{side} {'its margin' if margin else 'no change'}"),
        ("Margin", margin),
        ("Test", row.method and incr.explain(row.method)),
        ("p-value", text.p_text(row.p_value)),
        ("Standard error", _raw(row.se)),
        ("Degrees of freedom", _raw(row.df)),
        ("Selected", judged and (f"{judged}, among {size} judged together" if size else judged)),
        *(
            (name.replace("_", " "), _raw(value))
            for name, value in row.extra.items()
            if not name.startswith("_") and name != "family_size"
        ),
    ]
    return h("section", h("h4", ", ".join(names)), facts(held), class_="exact")


def _raw(value: object) -> str | None:
    if isinstance(value, float):
        return f"{value:.6g}"
    return None if value is None else str(value)


def _both(point: float | None, lower: float | None, upper: float | None) -> str | None:
    if (point, lower, upper) == (None, None, None):
        return None
    ends = [_raw(end) or "open" for end in (lower, upper)]
    held = "no interval" if (lower, upper) == (None, None) else f"{ends[0]} to {ends[1]}"
    return f"{_raw(point) or 'no value'} ({held})"


def _arm_counts(
    value: float | None, units: int | None, clusters: int | None, met: int | None
) -> str | None:
    parts = [
        _raw(value),
        None if units is None else f"{text.count(units)} units",
        None if clusters is None else f"{text.count(clusters)} clusters",
        None if met is None else f"{text.count(met)} of them yes",
    ]
    return ", ".join(filter(None, parts)) or None


def _sentence(line: str) -> str:
    """The first letter capital, the rest as written."""
    return line[:1].upper() + line[1:]


def reading(rows: Sequence["ResultRow"]) -> list[str]:
    """What a reader needs for the rows shown: the rules their intervals follow."""
    said = ["Inconclusive is no proof that nothing changed, and unavailable is not zero."]
    if any(row.scale == "lift" for row in rows):
        said.append("A lift is relative to control: +5% means 5% more than control's value.")
    if any(row.role == "guardrail" for row in rows):
        said.append(
            "A guardrail passes when its whole interval stays on the good side of its margin."
        )
    return said
