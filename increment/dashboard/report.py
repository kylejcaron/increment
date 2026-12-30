"""The Report tab: the whole experiment on one sheet for paper, with its CSV beside it.

It shows numbers the Readout tab already shows, laid out to print. Its sentences only say what
changes how the table is read, so each one is short.
"""

import increment as incr
from increment.dashboard import hero, tables
from increment.dashboard.health import check_name
from increment.dashboard.layout import Page, download, misfit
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
    lead = "Plan not passed yet." if result.spec.sequential else "Plan not passed."
    return [" ".join([lead, *said])]


def _notes(page: Page, result: incr.Result) -> list[str]:
    """The sample ratio and the data's checks that are out of order, each in one sentence."""
    checks = getattr(page.views.checks, "rows", ())
    notes = [
        f"Data check out of order: {check_name(one)}."
        for one in checks
        if one.finding == "mismatch" and one.check != "arm_sizes"
    ]
    if result.sample_ratio.finding == "mismatch":
        notes.append(misfit(result.sample_ratio))
    return notes


def tab(page: Page, title: str) -> Html | None:
    """The experiment's report: a bar with the CSV and the print, then the sheet."""
    whole = page.views.whole
    if whole is None:
        return None
    primary = [row for row in whole.rows if row.role == "primary"]
    many = len(primary) > 1
    bar = h(
        "div",
        download(whole, "report"),
        h("button", "Print / Save PDF", type="button", onclick="print()", class_="report-print"),
        class_="report-bar",
    )
    head = h(
        "header",
        h(
            "div",
            h("h3", title, class_="sheet-title"),
            h("p", hero.meta(whole, page.views.shares), class_="meta"),
        ),
        h(
            "div",
            *(hero.primary(row, whole, page.words, many=many) for row in primary),
            class_="sheet-primary",
        ),
        class_="sheet-head",
    )
    # One line after the table: the plan's reasons and the data's notes together.
    extra = [incr.explain("verdict_on_prediction")] if hero.predicted(whole) else []
    said = " ".join(_plan(whole) + _notes(page, whole) + extra)
    notes = [h("p", said, class_="sheet-note")] if said else []
    made = whole.provenance.get("created")
    arms = listing(dict.fromkeys(row.arm for row in whole.rows)) if whole.rows else ""
    compared = f"{arms} vs {whole.rows[0].control_arm}" if whole.rows else ""
    foot = h(
        "footer",
        h("p", " · ".join(filter(None, [compared, made and f"made {str(made)[:10]}"]))),
        class_="sheet-foot",
    )
    sheet = h(
        "article",
        h("p", h("strong", "Increment"), " / experiment report", class_="sheet-kicker"),
        head,
        tables.results(page.words, whole, width=260),
        *notes,
        foot,
        class_="report-sheet",
    )
    return h("section", bar, sheet, id="report")
