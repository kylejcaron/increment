"""The page: its header, its tabs and the document that holds them."""

from collections.abc import Mapping, Sequence
from pathlib import Path

import increment as incr
from increment.dashboard import panel, readout, tables, views
from increment.dashboard.layout import straddled
from increment.dashboard.markup import Html, h
from increment.dashboard.tables import outcome, title
from increment.dashboard.text import Words, confidence
from increment.result import ResultRow

STYLE = Path(__file__).with_name("tabs.css")
SCRIPT = Path(__file__).with_name("tabs.js")
TABS = ("Readout", "Explore", "Health", "Report")  # only the first is built
ALLOCATION = {
    "consistent": ("✓ Allocation check passed", "good"),
    "mismatch": ("Allocation mismatch", "bad"),
}
ALLOCATION_OPEN = ("Allocation not checked", "open")
# the codes that make a plan unfavorable rather than merely not passed
UNFAVORABLE = {"primary_worse", "guardrail_worse", "allocation_mismatch", "trigger_mismatch"}


def draw(
    data: object,
    spec: incr.Spec | None = None,
    *,
    by: str | Sequence[str] = (),
    title: str = "Experiment",
    description: str = "",
    symbols: Mapping[str, str] | None = None,
    about: Mapping[str, str] | None = None,
    css: str = "",
    trend: Sequence[str] = (),
) -> str:
    """The page of an experiment as one HTML document, from data to analyse or from results."""
    found = _views(data, spec, by, trend)
    words = Words(found.metrics, views.check_symbols(symbols, found))
    result = found.whole
    assert result is not None  # the page is about the result of the whole data
    head = [
        h("meta", charset="utf-8"),
        h("meta", name="viewport", content="width=device-width, initial-scale=1"),
        h("title", title),
        h("style", Html(STYLE.read_text(encoding="utf-8") + css.replace("</", "<\\/"))),
    ]
    shell = h(
        "div",
        _masthead(),
        _hero(title, description, result, found, words),
        _tabs(),
        h("main", readout.tab(result, words, found, about or {})),
        class_="shell",
    )
    body = [
        shell,
        panel.drawer(result, found.metrics, words),
        h("script", Html(SCRIPT.read_text(encoding="utf-8"))),
    ]
    return "<!doctype html>\n" + h("html", h("head", *head), h("body", *body), lang="en") + "\n"


def _views(
    data: object, spec: incr.Spec | None, by: str | Sequence[str], trend: Sequence[str]
) -> views.Views:
    if isinstance(data, incr.Result):
        return views.of_results([data])
    if (
        isinstance(data, (list, tuple))
        and data
        and all(isinstance(one, incr.Result) for one in data)
    ):
        return views.of_results(data)
    return views.of_data(data, spec, (by,) if isinstance(by, str) else by, trend)


def _masthead() -> Html:
    return h(
        "header",
        h("span", "increment", class_="brand"),
        h(
            "button",
            h("span", "☾", class_="theme-toggle-mark", aria_hidden="true"),
            h("span", "Dark mode", class_="theme-toggle-label"),
            type="button",
            id="theme",
        ),
        class_="masthead",
    )


def _tabs() -> Html:
    named = (
        h(
            "button",
            name,
            type="button",
            role="tab",
            aria_selected="true" if name == TABS[0] else "false",
            disabled=name != TABS[0],
            title=None if name == TABS[0] else "Not rebuilt yet",
        )
        for name in TABS
    )
    return h(
        "nav",
        h("div", *named, role="tablist", class_="tabs"),
        class_="navigation",
        aria_label="Views",
    )


def _hero(
    title: str, description: str, result: incr.Result, found: views.Views, words: Words
) -> Html:
    primary = [row for row in result.rows if row.role == "primary"]
    many = len(primary) > 1
    classes = "experiment-hero" + (" many" if many else "") + ("" if primary else " no-primary")
    return h(
        "header",
        h(
            "div",
            h("p", "Experiment", class_="kicker"),
            h("div", h("h1", title), *_badges(result), class_="hero-titleline"),
            h("p", description, class_="said") if description else None,
            h("p", _meta(result, found.shares), class_="meta"),
        ),
        h(
            "div",
            *(_primary(row, result, words, many=many) for row in primary),
            class_="primary-cards",
        )
        if primary
        else None,
        class_=classes,
    )


def _badges(result: incr.Result) -> list[Html]:
    text, tone = ALLOCATION.get(result.sample_ratio.finding, ALLOCATION_OPEN)
    badges = [h("span", text, class_=f"badge {tone}")]
    if plan := _plan(result):
        badges.append(h("span", plan[0], class_=f"badge {plan[1]}"))
    return badges


def _plan(result: incr.Result) -> tuple[str, str] | None:
    """Whether the plan passes, or how many arms do; None when nothing can be decided."""
    decision = result.decision
    if decision.verdict == "not_evaluated" or not any(
        m.role == "primary" for m in result.spec.metrics or ()
    ):
        return None
    if len(decision.arms) > 1:
        passing = sum(one.verdict == "pass" for one in decision.arms.values())
        text = f"{passing} of {len(decision.arms)} arms pass"
    else:
        text = "Plan passed" if decision.verdict == "pass" else "Plan not passed"
    if decision.verdict == "pass":
        return text, "good"
    return text, "bad" if UNFAVORABLE & set(decision.reasons) else "inconclusive"


def _primary(row: ResultRow, result: incr.Result, words: Words, *, many: bool) -> Html:
    """A primary metric's estimate as one card; with several, the card names its arm."""
    level = f"{confidence(row.confidence)} CI · " if row.confidence is not None else ""
    sided = (
        ""
        if row.alternative is None
        else (" · two-sided test" if row.alternative == "two-sided" else " · one-sided test")
    )
    method = ("sequential" if result.spec.sequential else "fixed-horizon") + " interval" + sided
    arm = f" · {row.arm}" if many else ""
    return h(
        "div",
        h(
            "p",
            f"Primary · {title(row.metric or '')}{arm} · {outcome(words, row)}",
            class_="primary-label",
        ),
        h("p", words.effect(row), class_="primary-value"),
        h("p", f"{level}{tables.brackets(words, row)}", class_="primary-interval"),
        h("p", method, class_="primary-method"),
        class_=f"primary-box {words.tone(row)}",
    )


def _meta(result: incr.Result, shares: object) -> str:
    """When the users entered, how many there were, and whether the look is fixed or sequential."""
    sizes = result.sample_ratio
    rows = getattr(shares, "rows", ())
    held = []
    if rows:
        held.append(f"{rows[0].date} → {rows[-1].date}")
    if sizes.counts and not straddled(sizes):
        picked = f"{sum(sizes.picked.values()):,} triggered of " if sizes.picked else ""
        total = f"{sum(sizes.counts.values()):,} {'clusters' if sizes.clusters else 'units'}"
        held.append(picked + total)
    held.append("sequential" if result.spec.sequential else "fixed-horizon")
    return " · ".join(held)
