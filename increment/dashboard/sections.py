"""The sections of the page, in reading order: the answer, then what it rests on.

To add a view, write a function from `Page` to a `Section` or None and name it in `SECTIONS`.
The name is what `parts=` takes and what a link leads to.
"""

from collections import Counter
from collections.abc import Sequence
from typing import TYPE_CHECKING

import increment as incr
from increment.dashboard.checks import about, check_name, checks
from increment.dashboard.days import days
from increment.dashboard.effects import by_metric, by_segment, effects, exact, label
from increment.dashboard.layout import Page, Section, download, misfit, note
from increment.dashboard.markup import Html, folded, h, joined, listed
from increment.dashboard.text import confidence, listing, off_scale, p_text

if TYPE_CHECKING:
    from increment.result import ResultRow


ROLES = {
    "primary": "Primary metrics",
    "guardrail": "Guardrails",
    "secondary": "Secondary metrics",
    None: "Other metrics, which decide nothing",
}
HARM = {
    "primary_worse",
    "guardrail_worse",
    "allocation_mismatch",
    "trigger_mismatch",
}  # not merely unsettled
# Who, how "pass" and "do" end for them, whom no decision is for, and whether a look may follow.
VERDICTS = {
    "pass": "{0} pass{1} the plan.",
    "block": "{0} {2} not pass the plan{4}.",
    "not_evaluated": "The plan gives no decision{3}.",
}


def answer(page: Page) -> Section:
    """The verdict in words, why, and the primary metrics."""
    whole = page.views.whole
    if whole is None:
        text = "This page has no overall result, so it holds no decision."
        return Section("Answer", h("p", text, class_="verdict open"))
    decision, arms = whole.decision, whole.decision.arms
    # Those that pass first; two that pass are not ranked, for no test compared them.
    order = sorted(arms, key=lambda arm: arms[arm].verdict != "pass")
    if not any(metric.role == "primary" for metric in whole.spec.metrics):
        text = "No metric is declared primary, so this page shows results and no decision."
        said = [h("p", text, class_="verdict open")]
    elif len(arms) > 1:
        alike: dict[tuple, list[str]] = {}
        for arm in order:
            alike.setdefault((arms[arm].verdict, arms[arm].reasons), []).append(arm)
        said = [part for some in alike.values() for part in _verdict(page, arms[some[0]], some)]
        who = "The experiment as a whole"
        text = VERDICTS[decision.verdict].format(who, "es", "does", "", _yet(whole))
        said.append(h("p", h("strong", text), " It passes only when every arm does."))
    else:
        said = _verdict(page, decision)
    predicted = [
        metric.name
        for metric in whole.spec.metrics
        if metric.index is not None and metric.role in ("primary", "guardrail")
    ]
    reached = any(one.verdict != "not_evaluated" for one in (decision, *arms.values()))
    if predicted and reached:
        sentence = incr.explain("verdict_on_prediction")
        said.append(h("p", f"{sentence} Predicted: {listing(predicted)}."))
    lead = [row for row in whole.rows if _leads(row)]
    if order:  # a result of one part of the units has no verdict by arm
        lead.sort(key=lambda row: order.index(row.arm))
    parts = [
        *said,
        h("div", *(_headline(page, row) for row in lead), class_="headlines") if lead else None,
        *alarms(page),
    ]
    return Section("Answer", joined(parts))


def _verdict(page: Page, decided: object, arms: Sequence[str] = ()) -> list[Html | None]:
    """The verdict of the experiment, or of arms that share it, in words and why."""
    whole = page.views.whole
    rows = [row for row in whole.rows if not arms or row.arm in arms]
    harm = HARM & {*decided.reasons} or any(map(page.words.adverse, rows))
    tone = {"pass": "good", "block": "bad" if harm else "open"}.get(decided.verdict, "open")
    who, verb = (
        listing(arms) if arms else "The experiment",
        ("", "do") if arms[1:] else ("es", "does"),
    )
    whom = f" for {who}" if arms else ""
    text = VERDICTS[decided.verdict].format(who, *verb, whom, _yet(whole))
    why = listed(map(incr.explain, decided.reasons or [decided.verdict]))
    return [h("p", text, class_=f"verdict {tone}"), why]


def _yet(result: incr.Result) -> str:
    return "" if result.spec.sequential is None else " yet"


def _leads(row: "ResultRow") -> bool:
    """Whether the answer shows a row: the primaries, and the guardrails that hold it back."""
    if row.estimand not in (None, "itt", "unadjusted"):
        return False
    return row.role == "primary" or (row.role == "guardrail" and row.finding != "no_worse")


def _headline(page: Page, row: "ResultRow") -> Html:
    words, shown = page.words, row.effect is not None
    ends = (row.effect_lower, row.effect_upper) != (None, None)
    level = f" ({confidence(row.confidence)} interval)" if ends and row.confidence else ""
    other = off_scale(row, page.views.whole.rows)
    return h(
        "div",
        h("h3", words.name(row, arm=page.several_arms)),
        h("p", words.effect(row) if shown else "No estimate", class_="big"),
        h("p", other) if other else None,
        h("p", f"{words.interval(row)}{level}") if ends else None,
        h("p", label(page, row), " ", words.meaning(row)),
        h("p", words.reason(row)) if row.reason and not shown else None,
        class_=f"headline {page.words.tone(row)}",
    )


def alarms(page: Page) -> list[Html]:
    """What makes the results doubtful, where nobody can miss it, whichever parts are shown."""
    found, result = [], page.first
    if result.sample_ratio.finding == "mismatch":
        found.append(h("p", "Arm sizes. ", misfit(result.sample_ratio), class_="alarm"))
    bad = dict.fromkeys(  # those the answer does not show already
        page.words.name(row, arm=page.several_arms)
        for row in result.rows
        if page.words.adverse(row) and not _leads(row)
    )
    if bad:
        named = listing(f"{one}," if "," in one else one for one in bad)
        text = f"Harm: the whole interval of {named} lies on the bad side."
        found.append(h("p", text, class_="alarm"))
    asked = page.views.checks
    odd = [one for one in asked.rows if one.finding in ("mismatch", "warning")] if asked else []
    if named := [check_name(one) for one in odd if one.check != "arm_sizes"]:
        text = f" found something to look into: {listing(named)}."
        name = "The data checks"
        name = h("a", name, href="#checks") if "checks" in page.parts else name
        found.append(h("p", name, text, class_="alarm"))
    if result.notes:
        some = "1 caution" if len(result.notes) == 1 else f"{len(result.notes)} cautions"
        if "results" in page.parts:
            found.append(h("p", h("a", some, href="#cautions"), " below the results."))
        else:
            found += [h("p", some, ":"), listed(map(note, result.notes))]
    return found


def results(page: Page) -> Section | None:
    """Every metric beside the others, then the cautions and the exact numbers."""
    whole = page.views.whole
    if whole is None:
        return None
    groups = {ROLES[role]: [row for row in whole.rows if row.role == role] for role in ROLES}
    if not any(metric.role for metric in whole.spec.metrics):
        groups = {None: whole.rows}
    cautions = listed(map(note, whole.notes))
    parts = [
        effects(page, groups, by_metric),
        h("div", h("h3", "Cautions"), cautions, id="cautions") if cautions else None,
        _how_to_read(whole),
        folded(
            "Every number and how each metric was tested", *(exact(page, r) for r in whole.rows)
        ),
        download(whole, "results"),
    ]
    return Section("Results", joined(parts))


def _how_to_read(result: incr.Result) -> Html:
    """What the words and the intervals mean, only as far as this result uses them."""
    spec, rows = result.spec, result.rows
    said = [
        "An interval holds the effects the data do not rule out. The line at zero is no change.",
        "Inconclusive is no proof that nothing changed, and unavailable is not zero.",
    ]
    if any(row.scale == "lift" for row in rows):
        said.append("A lift is relative to control: +5% means 5% more than control's value.")
    if any(row.role == "guardrail" for row in rows):
        text = (
            "A guardrail is judged against its margin, the dashed line: within it when the whole "
        )
        text += "interval stays on the good side, worse when all of it lies beyond. "
        said.append(text + "It can be within its margin while the metric gets a little worse.")
    if any(row.alternative in ("greater", "less") for row in rows if row.role != "guardrail"):
        text = (
            "A test for one side rests on one end of its interval: the lower if it asks for more "
        )
        said.append(text + "than a value, the upper if it asks for less.")
    if any(row.selected is not None for row in rows) and spec.by is None:
        text = f"Secondary metrics were selected together, so that at most {confidence(spec.fdr)} "
        text += "of those called different are expected to be false; this assumes that they are "
        said.append(text + "independent or move together.")
    said.append(_looks(spec))
    return folded("How to read this", listed(said))


def _looks(spec: incr.Spec) -> str:
    if spec.sequential is None:
        text = "The results hold for one look, planned in advance. Looking every day and stopping "
        return text + "at the first good one finds differences that are not there."
    if spec.sequential.method == "exact":
        return "The results hold at every look, so the experiment may stop at any of them."
    text = "The results hold at every look when each arm has many units; that is an approximation, "
    return text + "not a guarantee for few."


def segments(page: Page) -> Section | None:
    """The effects by each column asked for, under the effect on all units."""
    if not page.views.splits:
        return None
    parts = []
    for split in page.views.splits:
        rows, whole = split.result.rows, page.views.whole
        blocks = []
        for of in dict.fromkeys((row.metric, row.estimand) for row in rows):
            every = [*(whole.rows if whole else ()), *rows]
            held = [row for row in every if (row.metric, row.estimand) == of]
            said = _differ(split.differences, of, held)
            name = h("h4", page.words.name(held[0]))
            blocks += [name, *said, effects(page, {None: held}, by_segment)]
        parts += [
            h("h3", f"By {split.column}"),
            h("p", _selected(split.result.spec)),
            *blocks,
            listed(map(note, split.result.notes)),
            download(split.result, f"by {split.column}"),
        ]
    return Section("Segments", joined(parts))


def _selected(spec: incr.Spec) -> str:
    """How the segments were judged, and what that allows a reader to say."""
    rule, rate = spec.segment_rule
    how = {
        "fdr": "All segments of all metrics are judged together: of those called different, at "
        f"most {confidence(rate)} are expected to be false.",
        "bonferroni": "Each metric's segments share its chance of a false alarm.",
        "none": "Each segment is judged by itself, so with many segments some differ by chance.",
    }[rule]
    return f"{how} Read segments as leads to test, not as findings; the decision does not use them."


def _differ(answer: object, of: tuple[str | None, ...], rows: Sequence["ResultRow"]) -> list[Html]:
    """Whether one effect on a metric differs between segments, on the scale the rows show."""
    shown = Counter(row.scale for row in rows if row.effect is not None).most_common(1)
    several = len({row.arm for row in rows}) > 1
    found = []
    for one in answer.rows if answer and shown else ():
        if (one.metric, one.estimand) != of or one.scale != shown[0][0]:
            continue
        p = f" (p = {p_text(one.p_value)})" if one.p_value is not None else ""
        what = "lift" if one.scale == "lift" else "effect in the metric's units"
        text = {
            "differs": f"The {what} differs between segments{p}.",
            "inconclusive": f"No sign that the {what} differs between segments{p}; few or noisy "
            "segments can hide a difference.",
            "unavailable": f"Whether the {what} differs between segments could not be tested.",
        }[one.finding]
        found.append(h("p", h("strong", f"{one.arm}: ") if several else None, text))
    return found


SECTIONS = {
    "answer": answer,
    "results": results,
    "segments": segments,
    "days": days,
    "checks": checks,
    "about": about,
}
