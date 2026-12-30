"""The Report tab: the whole experiment on one sheet for paper, with its CSV beside it.

It shows numbers the Readout tab already shows, laid out to print. Its sentences only say what
changes how the table is read, so each one is short.
"""

import increment as incr
from increment.dashboard import hero, tables
from increment.dashboard.health import CHECKS, flagged
from increment.dashboard.layout import Page, csv_link, misfit
from increment.dashboard.markup import Html, h
from increment.dashboard.text import ARM_SIZES, listing

# A reason that names its metrics: one sentence for each of them.
SAYS = {
    "primary_inconclusive": "{} is not shown to differ, or to stay within its margin.",
    "primary_worse": "{} moved the wrong way.",
    "guardrail_inconclusive": "{} is not shown to stay within its margin.",
    "guardrail_worse": "{} is shown to lose more than its margin allows.",
}


def _plan(result: incr.Result) -> list[str]:
    """Why the plan is not passed, with the metrics; nothing when it passes or cannot be decided."""
    decision = result.decision
    if decision.verdict != "block":
        return []
    said = []
    for code in decision.reasons:
        if code in ARM_SIZES:
            continue
        names = decision.metrics.get(code, ())
        if code in SAYS and names:
            said += [SAYS[code].format(tables.title(name)) for name in names]
        else:
            said.append(incr.explain(code))
    return ["Plan not passed yet." if result.spec.sequential else "Plan not passed.", *said]


def tab(page: Page, title: str) -> Html | None:
    """The experiment's report: a bar with the CSV and the print, then the sheet."""
    whole = page.views.whole
    if whole is None:
        return None
    bar = h(
        "div",
        csv_link(whole.rows, "report", whole.columns("full")),
        h("button", "Print / Save PDF", type="button", onclick="print()", class_="report-print"),
        class_="report-bar",
    )
    about = h(
        "div",
        h("h3", title, class_="sheet-title"),
        h("p", hero.meta(whole, page.views.shares), class_="meta"),
    )
    cards = hero.primary(page.words, whole, "sheet-primary")
    # One line after the table: the plan's reasons and the data's notes together.
    sizes = CHECKS["arm_sizes"]
    said = _plan(whole) + [
        misfit(whole.sample_ratio) if name == sizes else f"Data check out of order: {name}."
        for name in flagged(page)
    ]
    if hero.predicted(whole):
        said.append(incr.explain("verdict_on_prediction"))
    arms = listing(dict.fromkeys(row.arm for row in whole.rows))
    made = whole.provenance.get("created")
    foot = [f"{arms} vs {whole.rows[0].control_arm}", made and f"made {str(made)[:10]}"]
    sheet = h(
        "article",
        h("p", h("strong", "Increment"), " / experiment report", class_="sheet-kicker"),
        h("header", about, cards, class_="sheet-head"),
        tables.results(page.words, whole, width=260),
        h("p", " ".join(said), class_="sheet-note") if said else None,
        h("footer", h("p", " · ".join(filter(None, foot))), class_="sheet-foot"),
        class_="report-sheet",
    )
    return h("section", bar, sheet, id="report")
