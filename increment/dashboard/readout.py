"""The Readout tab: the results table, what to look into first, and one fold with the rest."""

import increment as incr
from increment.dashboard import health, tables
from increment.dashboard.layout import Page, jump, note
from increment.dashboard.markup import Html, facts, h, joined, listed
from increment.dashboard.panel import reading


def tab(page: Page) -> Html | None:
    whole = page.views.whole
    if whole is None:
        return None
    doubts = health.flagged(page)
    return h(
        "section",
        h("div", h("h2", "Experiment results"), class_="section-head"),
        h("p", f"Look into: {', '.join(doubts)}", class_="look") if doubts else None,
        h("div", tables.results(page.words, whole), class_="card"),
        _about(page, whole),
        id="readout",
    )


def _about(page: Page, result: incr.Result) -> Html:
    shares = result.sample_ratio.expected or {}
    planned = ", ".join(f"{arm} {share:g}" for arm, share in shares.items())
    lacking = [
        joined([h("strong", f"{'; '.join(one.views)}: "), f"{one.why}. ", h("code", one.route)])
        for one in page.views.missing
    ]
    saved = page.views.saved or result.provenance.get("plan_saved")
    said = (
        f"{saved}; its file says so, which is no proof" if saved else "This page does not show it"
    )
    parts = {
        "Plan": facts([*page.about.items(), ("Planned shares", planned), ("Plan saved", said)]),
        "How to read the intervals": listed(reading(result.rows)),
        "Cautions": None if "health" in page.parts else listed([note(one) for one in result.notes]),
        "Not on this page": listed(lacking),
    }
    noted = len(result.notes)
    many = f"{noted} caution{'s' * (noted != 1)}"
    return h(
        "div",
        h(
            "details",
            h("summary", "About this experiment"),
            *(joined([h("h3", name), inside]) for name, inside in parts.items() if inside),
            class_="readout-details",
        ),
        jump(page, "health", many, "caution-link") if noted and "health" in page.parts else None,
        class_="about-line",
    )
