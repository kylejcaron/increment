"""The Readout tab: the results table, what to look into first, and one fold with the rest."""

from collections.abc import Mapping

import increment as incr
from increment.dashboard import checks, tables, views
from increment.dashboard.layout import plan_saved
from increment.dashboard.markup import Html, facts, h, joined, listed
from increment.dashboard.panel import reading
from increment.dashboard.text import Words


def tab(result: incr.Result, words: Words, found: views.Views, about: Mapping[str, str]) -> Html:
    return h(
        "section",
        h("div", h("h2", "Experiment results"), class_="section-head"),
        _look(result, found),
        h("div", tables.results(words, result), class_="card"),
        _about(result, found, about),
        id="readout",
    )


def _look(result: incr.Result, found: views.Views) -> Html | None:
    """The checks that make the results doubtful, by name."""
    rows = getattr(found.checks, "rows", ())
    flagged = {one.check: checks.check_name(one) for one in rows if one.finding == "mismatch"}
    if result.sample_ratio.finding == "mismatch":
        flagged.setdefault("arm_sizes", "Arm sizes")
    return h("p", "Look into: " + ", ".join(flagged.values()), class_="look") if flagged else None


def _about(result: incr.Result, found: views.Views, about: Mapping[str, str]) -> Html:
    shares = result.sample_ratio.expected or {}
    planned = ", ".join(f"{arm} {share:g}" for arm, share in shares.items())
    lacking = [
        joined([h("strong", f"{one.view}: "), f"{one.why}. ", h("code", one.route)])
        for one in found.missing
    ]
    saved = plan_saved(found, result)
    parts = {
        "Plan": facts([*about.items(), ("Planned shares", planned), ("Plan saved", saved)]),
        "How to read the intervals": listed(reading(result.rows)),
        "Not on this page": listed(lacking),
    }
    details = h(
        "details",
        h("summary", "About this experiment"),
        *(joined([h("h3", name), inside]) for name, inside in parts.items() if inside),
        class_="readout-details",
    )
    return h("div", details, _cautions(result), class_="about-line")


def _cautions(result: incr.Result) -> Html | None:
    """The count of cautions, linking to the checks on Health."""
    noted = len(result.notes)
    if not noted:
        return None
    many = "" if noted == 1 else "s"
    return h(
        "button",
        f"{noted} caution{many}",
        type="button",
        class_="caution-link",
        data_set="tab:health",
    )
