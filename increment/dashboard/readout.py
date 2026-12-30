"""The Readout tab: the results table, what to look into first, and the folds that explain it."""

from collections.abc import Mapping

import increment as incr
from increment.dashboard import checks, tables, views
from increment.dashboard.layout import note
from increment.dashboard.markup import Html, facts, h, joined, listed
from increment.dashboard.panel import reading
from increment.dashboard.text import Words


def tab(result: incr.Result, words: Words, found: views.Views, about: Mapping[str, str]) -> Html:
    cautions = listed([note(one) for one in result.notes])
    return h(
        "section",
        h("div", h("h2", "Experiment results"), class_="section-head"),
        _look(result, found),
        h("div", tables.results(words, result), class_="card"),
        h("p", "Select a metric for its details.", class_="readout-help"),
        h(
            "details",
            h("summary", f"Cautions ({len(result.notes)})"),
            cautions,
            class_="readout-details",
        )
        if result.notes
        else None,
        h(
            "details",
            h("summary", "How to read these intervals"),
            listed(reading(result.rows)),
            class_="readout-details",
        ),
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
    return h(
        "details",
        h("summary", "About this experiment"),
        facts([*about.items(), ("Planned shares", planned), ("Plan saved", found.saved)]),
        joined([h("h3", "Not on this page"), listed(lacking)]) if lacking else None,
        class_="readout-details",
    )
