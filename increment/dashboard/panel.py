"""The metric panel: what a metric is, what each arm's row says, and every number behind it.

The page shows one section at a time; a click on a metric name opens its section.
"""

from collections.abc import Sequence

import increment as incr
from increment.dashboard import text
from increment.dashboard.layout import Page, segment_name
from increment.dashboard.markup import Html, facts, folded, h, table
from increment.dashboard.tables import brackets, outcome, title
from increment.dashboard.text import Words
from increment.result import ResultRow


def drawer(page: Page) -> Html:
    """The panel, with a section for each metric of the tables: its rows for all units, or else the
    first ones by segment.
    """
    whole, held = page.views.whole, {}
    for result in [*filter(None, [whole]), *(split.result for split in page.views.splits)]:
        for name in {row.metric for row in result.rows} - {None, *held}:
            held[name] = [row for row in result.rows if row.metric == name]
    sections = [
        _metric(page.words, name, held[name]) for name in page.words.metrics if name in held
    ]
    return h(
        "aside", *sections, id="panel", class_="panel", hidden=True, aria_label="Metric evidence"
    )


def _metric(words: Words, name: str, rows: Sequence[ResultRow]) -> Html:
    heading = h(
        "div",
        h("h3", title(name), tabindex=-1),
        h("small", name, class_="code"),
    )
    close = h("button", "×", type="button", class_="close", aria_label="Close")
    return h(
        "section",
        h("header", heading, close, class_="panel-head"),
        *(
            h("p", text.sentence(line), class_="panel-definition")
            for line in definition(words.metrics[name])
        ),
        *(_arm(row, words, several=len(rows) > 1) for row in rows),
        folded("Every number", *(_exact(words, row) for row in rows)),
        data_metric=name,
        hidden=True,
    )


def _arm(row: ResultRow, words: Words, *, several: bool) -> Html:
    reason, where = words.reason(row), row.segment and segment_name(row.segment)
    held = [
        ("Arm", f"{row.arm} against {row.control_arm}"),
        ("Estimand", text.ESTIMANDS.get(row.estimand)),
        ("Effect", words.effect(row)),
        ("Interval", brackets(words, row)),
        ("Confidence", row.confidence and text.confidence(row.confidence)),
        ("Outcome", h("span", outcome(words, row), class_=f"label {words.tone(row)}")),
        ("Test", row.method and incr.explain(row.method)),
        ("p-value", text.p_text(row.p_value)),
        ("Margin", words.margin(row)),
    ]
    return h(
        "div",
        h("h4", " · ".join(filter(None, [where, row.arm]))) if several else None,
        facts(held),
        reason and h("p", reason, class_="panel-reason"),
        _groups(words, row),
    )


def _groups(words: Words, row: ResultRow) -> Html | None:
    """Each arm's values, units, clusters and successes; a column that no arm fills is left out."""
    columns = [
        ("Value", (row.control, row.treatment), words.value_format(row.metric).text),
        ("Units", (row.n_control, row.n_treatment), text.count),
        ("Clusters", (row.clusters_control, row.clusters_treatment), text.count),
        ("Successes", (row.successes_control, row.successes_treatment), text.count),
    ]
    held = [column for column in columns if column[1] != (None, None)]
    if not held:
        return None
    body = [
        [arm, *(shown(values[at]) for _, values, shown in held)]
        for at, arm in enumerate(("Control", "Treatment"))
    ]
    made = table(["", *(name for name, *_ in held)], body, class_="panel-groups")
    return h("details", h("summary", "Data by group"), made, open=True)


def definition(metric: incr.Metric) -> list[str]:
    """What a metric is: the author's words when it has them, else a line from its options."""
    first, after = metric.band or (None, None)
    until = "or later" if after is None else f"to {after - 1}"
    options = [
        metric.band and f"on day {first} {until}, counted from entering as day 0",
        metric.days and f"over the first {metric.days} days of each unit",
        None if metric.floor is None else f"values below {metric.floor:g} raised to it",
        None if metric.cap is None else f"values above {metric.cap:g} cut to it",
        {"zero": "a missing value counts as 0", "skip": "a unit without a value is left out"}.get(
            metric.missing
        ),
        metric.covariates and f"adjusted for {text.listing(metric.covariates)}",
    ]
    line = "; ".join(filter(None, options))
    if metric.description is not None:
        return [metric.description, line] if line else [metric.description]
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
    better = metric.better and f"{metric.better} is better"
    return ["; ".join(filter(None, [base, better, *options]))]


def _exact(words: Words, row: ResultRow) -> Html:
    """The numbers of a row that nothing above it shows, unrounded."""
    named = [words.name(row), row.segment and segment_name(row.segment), row.date, row.arm]
    sides = {"greater": "above", "less": "below", "two-sided": "either side of"}
    side = sides.get(row.alternative)  # a statistic of your own may not say
    judged = {None: None, True: "yes", False: "no"}[row.selected]
    size = row.extra.get("family_size")
    held = [
        ("Control", _raw(row.control)),
        ("Treatment", _raw(row.treatment)),
        ("Lift", _both(row.lift, row.lift_lower, row.lift_upper)),
        ("Difference", _both(row.diff, row.diff_lower, row.diff_upper)),
        ("Shown on", {"lift": "lift", "diff": "difference", "own": "its own scale"}[row.scale]),
        ("Tested", side and f"{side} {'its margin' if words.margin(row) else 'no change'}"),
        ("Standard error", _raw(row.se)),
        ("Degrees of freedom", _raw(row.df)),
        ("Selected", judged and (f"{judged}, among {size} judged together" if size else judged)),
    ]
    if row.scale == "own":
        held.append(("Own scale", _both(row.effect, row.effect_lower, row.effect_upper)))
    held += [
        (name.replace("_", " "), _raw(value))
        for name, value in row.extra.items()
        if not name.startswith("_") and name != "family_size"
    ]
    names = ", ".join(str(one) for one in named if one is not None)
    return h("section", h("h4", names), facts(held), class_="exact")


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


def reading(rows: Sequence[ResultRow], spec: incr.Spec) -> list[str]:
    """What a reader needs for the rows shown: the rules their intervals follow."""
    said = ["Inconclusive is no proof that nothing changed, and unavailable is not zero."]
    if any(row.scale == "lift" for row in rows):
        said.append("A lift is relative to control: +5% means 5% more than control's value.")
    if any(row.role == "guardrail" for row in rows):
        said.append(
            "A guardrail passes when its whole interval stays on the good side of its margin."
        )
    if any(row.selected is not None for row in rows) and spec.by is None:
        said.append(
            "Secondary metrics were selected together, so that at most "
            f"{text.confidence(spec.fdr)} of those called different are expected to be false; "
            "this assumes that they are independent or move together."
        )
    if spec.sequential is None:
        looks = (
            "The results hold for one look, planned in advance. Looking every day and stopping at "
            "the first good one finds differences that are not there."
        )
    elif spec.sequential.method == "exact":
        looks = "The results hold at every look, so the experiment may stop at any of them."
    else:
        looks = (
            "The results hold at every look when each arm has many units; that is an "
            "approximation, not a guarantee for few."
        )
    return [*said, looks]
