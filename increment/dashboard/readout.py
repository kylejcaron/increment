"""The Readout tab: the results table, what to look into first, and one fold with the rest."""

import increment as incr
from increment.dashboard import health, tables
from increment.dashboard.layout import Page, jump, note, plan_saved
from increment.dashboard.markup import Html, facts, h, joined, listed
from increment.dashboard.panel import reading
from increment.dashboard.views import Views


def tab(page: Page) -> Html | None:
    whole = page.views.whole
    if whole is None:
        return None
    return h(
        "section",
        h("div", h("h2", "Experiment results"), class_="section-head"),
        _look(whole, page.views),
        h("div", tables.results(page.words, whole), class_="card"),
        _about(page, whole),
        id="readout",
    )


def _look(result: incr.Result, found: Views) -> Html | None:
    """The checks that make the results doubtful, by name."""
    rows = getattr(found.checks, "rows", ())
    flagged = {one.check: health.check_name(one) for one in rows if one.finding == "mismatch"}
    if result.sample_ratio.finding == "mismatch":
        flagged.setdefault("arm_sizes", "Arm sizes")
    return h("p", "Look into: " + ", ".join(flagged.values()), class_="look") if flagged else None


def _about(page: Page, result: incr.Result) -> Html:
    shares = result.sample_ratio.expected or {}
    planned = ", ".join(f"{arm} {share:g}" for arm, share in shares.items())
    lacking = [
        joined([h("strong", f"{'; '.join(one.views)}: "), f"{one.why}. ", h("code", one.route)])
        for one in page.views.missing
    ]
    saved = plan_saved(page.views, result)
    parts = {
        "Plan": facts([*page.about.items(), ("Planned shares", planned), ("Plan saved", saved)]),
        "How to read the intervals": listed(reading(result.rows)),
        "Cautions": None if "health" in page.parts else listed([note(one) for one in result.notes]),
        "Not on this page": listed(lacking),
    }
    details = h(
        "details",
        h("summary", "About this experiment"),
        *(joined([h("h3", name), inside]) for name, inside in parts.items() if inside),
        class_="readout-details",
    )
    return h("div", details, _cautions(page, result), class_="about-line")


def _cautions(page: Page, result: incr.Result) -> Html | None:
    """The count of cautions, linking to the checks on Health."""
    noted = len(result.notes)
    if not noted or "health" not in page.parts:
        return None
    many = "" if noted == 1 else "s"
    return jump(page, "health", f"{noted} caution{many}", "caution-link")
