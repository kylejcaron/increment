"""The page's header: the title, the badges that say what the checks found, and the primary estimate."""

from typing import Any

import increment as incr
from increment.dashboard import health, tables
from increment.dashboard import interactions as interaction_view
from increment.dashboard.layout import Page, jump, straddled
from increment.dashboard.markup import Html, h
from increment.dashboard.text import (
    ALLOCATION,
    ALLOCATION_OPEN,
    HARM,
    NO_MARGIN,
    Words,
    confidence,
)
from increment.result import ResultRow
from increment.words import explain


def hero(page: Page, title: str, description: str, interactions: Any) -> Html:
    # The badge says it of the arms' sizes.
    doubts = [one for one in health.flagged(page, "warning") if one != health.CHECKS["arm_sizes"]]
    about = h(
        "div",
        h("p", "Experiment", class_="kicker"),
        h("div", h("h1", title), *_badges(page, interactions), class_="hero-titleline"),
        h("p", description, class_="said") if description else None,
        h("p", meta(page.first, page.views.shares), class_="meta"),
        h("p", f"Look into: {', '.join(doubts)}", class_="look") if doubts else None,
    )
    cards = page.views.whole and primary(page.words, page.views.whole, "primary-cards")
    return h("header", about, cards, class_="experiment-hero")


def _badges(page: Page, interactions: Any) -> list[Html]:
    text, tone = ALLOCATION.get(page.first.sample_ratio.finding, ALLOCATION_OPEN)
    # A mismatch is explained by the checks on Health.
    if tone == "bad":
        badges = [jump(page, "health", text, f"badge {tone}")]
    else:
        badges = [h("span", text, class_=f"badge {tone}")]
    if found := _plan(page.views.whole, page.words):
        badges.append(h("span", found[0], class_=f"badge {found[1]}", title=found[2]))
    if interactions is not None and interaction_view.detected(interactions):
        badges.append(
            jump(page, "explore", "Possible interaction", "badge inconclusive", view="interactions")
        )
    return badges


def _plan(result: incr.Result | None, words: Words) -> tuple[str, str, str | None] | None:
    """Whether the plan passes, how many arms do, and why; None when nothing can be decided."""
    if result is None:
        return None
    decision = result.decision
    if decision.verdict == "not_evaluated" or not any(
        m.role == "primary" for m in result.spec.metrics or ()
    ):
        return None
    passed = decision.verdict == "pass"
    # A plan with looks may still pass at a later one.
    late = result.spec.sequential and not passed
    if len(decision.arms) > 1:
        passing = sum(one.verdict == "pass" for one in decision.arms.values())
        text = f"{passing} of {len(decision.arms)} arms pass" + (" so far" if late else "")
    else:
        text = ("Plan passed" if passed else "Plan not passed") + (" yet" if late else "")
    reasons = [explain(code) for code in decision.reasons]
    if predicted(result):
        reasons.append(explain("verdict_on_prediction"))
    why = " ".join(dict.fromkeys(reasons)) or None
    if passed:
        return text, "good", why
    harm = HARM & {*decision.reasons} or any(map(words.adverse, result.rows))
    return text, "bad" if harm else "inconclusive", why


def predicted(result: incr.Result) -> bool:
    """Whether a verdict on a primary or guardrail metric rests on an index's prediction."""
    decision = result.decision
    judged = decision.verdict != "not_evaluated" or any(
        one.verdict != "not_evaluated" for one in decision.arms.values()
    )
    return judged and any(
        m.index is not None and m.role in ("primary", "guardrail")
        for m in result.spec.metrics or ()
    )


def primary(words: Words, result: incr.Result, class_: str) -> Html | None:
    """A card for each arm's effect of being assigned to it on a primary metric, if there is one."""
    rows = [r for r in result.rows if r.role == "primary" and r.estimand not in NO_MARGIN]
    cards = (_card(words, result, row, many=len(rows) > 1) for row in rows)
    return h("div", *cards, class_=class_) if rows else None


def _card(words: Words, result: incr.Result, row: ResultRow, *, many: bool) -> Html:
    """An estimate; one of several names its arm."""
    level = f"{confidence(row.confidence)} CI · " if row.confidence is not None else ""
    method = ("sequential" if result.spec.sequential else "fixed-horizon") + " interval"
    if row.alternative is not None:
        method += f" · {'two' if row.alternative == 'two-sided' else 'one'}-sided test"
    arm = f" · {row.arm}" if many else ""
    label = f"Primary · {tables.title(row.metric or '')}{arm} · {tables.outcome(words, row)}"
    return h(
        "div",
        h("p", label, class_="primary-label"),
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
