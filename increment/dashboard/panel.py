"""The metric panel: what a metric is, what each arm's row says, and every number behind it.

The page shows one section at a time; a click on a metric name opens its section.
"""

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import increment as incr
from increment.dashboard import text
from increment.dashboard.effects import definition, exact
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
            "A guardrail is judged against its margin, the dashed line: within it when the "
            "whole interval stays on the good side, worse when all of it lies beyond."
        )
    return said
