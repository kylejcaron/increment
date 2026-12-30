"""The page's header: the title, the badges that say what the checks found, and the primary estimate."""

from typing import Any

import increment as incr
from increment.dashboard import interactions as interaction_view
from increment.dashboard import tables, views
from increment.dashboard.layout import straddled
from increment.dashboard.markup import Html, h
from increment.dashboard.tables import outcome
from increment.dashboard.text import HARM, Words, confidence
from increment.result import ResultRow
from increment.words import explain

ALLOCATION = {
    "consistent": ("✓ Allocation check passed", "good"),
    "mismatch": ("Allocation mismatch", "bad"),
}
ALLOCATION_OPEN = ("Allocation not checked", "open")


def whole(found: views.Views) -> incr.Result:
    """The whole experiment's result: every page is about it, so none is drawn without it."""
    if found.whole is None:
        raise incr.InvalidArgument(
            "invalid_option",
            field="data",
            value=None,
            route="a result of incr.analyze(data, spec) among the results",
            reason="the whole experiment is not given",
        )
    return found.whole


def hero(
    title: str,
    description: str,
    result: incr.Result,
    found: views.Views,
    words: Words,
    interactions: Any,
) -> Html:
    primary_rows = [row for row in result.rows if row.role == "primary"]
    many = len(primary_rows) > 1
    classes = (
        "experiment-hero" + (" many" if many else "") + ("" if primary_rows else " no-primary")
    )
    return h(
        "header",
        h(
            "div",
            h("p", "Experiment", class_="kicker"),
            h("div", h("h1", title), *_badges(result, interactions), class_="hero-titleline"),
            h("p", description, class_="said") if description else None,
            h("p", meta(result, found.shares), class_="meta"),
        ),
        h(
            "div",
            *(primary(row, result, words, many=many) for row in primary_rows),
            class_="primary-cards",
        )
        if primary_rows
        else None,
        class_=classes,
    )


def _badges(result: incr.Result, interactions: Any) -> list[Html]:
    text, tone = ALLOCATION.get(result.sample_ratio.finding, ALLOCATION_OPEN)
    if tone == "bad":  # the mismatch is explained by the checks on Health
        badges = [h("button", text, type="button", class_=f"badge {tone}", data_set="tab:health")]
    else:
        badges = [h("span", text, class_=f"badge {tone}")]
    if found := _plan(result):
        badges.append(h("span", found[0], class_=f"badge {found[1]}", title=found[2]))
    if interactions is not None and interaction_view.detected(interactions):
        badges.append(
            h(
                "button",
                "Possible interaction",
                type="button",
                class_="badge inconclusive",
                data_set="tab:explore",
            )
        )
    return badges


def _plan(result: incr.Result) -> tuple[str, str, str | None] | None:
    """Whether the plan passes, how many arms do, and why; None when nothing can be decided."""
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
    why = " ".join(dict.fromkeys(explain(code) for code in decision.reasons)) or None
    if decision.verdict == "pass":
        return text, "good", why
    return text, "bad" if HARM & {*decision.reasons} else "inconclusive", why


def primary(row: ResultRow, result: incr.Result, words: Words, *, many: bool) -> Html:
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
            f"Primary · {tables.title(row.metric or '')}{arm} · {outcome(words, row)}",
            class_="primary-label",
        ),
        h("p", words.effect(row), class_="primary-value"),
        h("p", f"{level}{tables.brackets(words, row)}", class_="primary-interval"),
        h("p", method, class_="primary-method"),
        class_=f"primary-box {words.tone(row)}",
    )


def meta(result: incr.Result, shares: object) -> str:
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
