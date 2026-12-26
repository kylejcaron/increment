"""What a code of a result or a refusal means, in a sentence, and what to do about it."""

from difflib import get_close_matches

from incr import _units, cells, errors, sample_ratio
from incr.errors import refuse

FINDINGS = {
    "better": "the metric moved its good way, by more than chance explains",
    "worse": "the metric moved its bad way by more than chance explains, and past its margin if it "
    "has one",
    "higher": "treatment lies above control, and the metric does not say which way is good",
    "lower": "treatment lies below control, and the metric does not say which way is good",
    "no_worse": "any loss is shown to stay within the metric's margin, which proves no gain",
    "inconclusive": "the test does not settle it, which is no proof that there is no effect",
    "unavailable": "it could not be tested, which is not the same as finding no effect",
    "monitoring": "a row of one day is for watching and concludes nothing",
    "reported": "your own statistic, shown as you gave it: nothing is concluded from it",
    "consistent": "the arm sizes fit the planned shares, if each unit was drawn on its own at "
    "shares that did not change",
    "mismatch": "the arm sizes do not fit the planned shares",
}
# What the answers of other calls conclude: `incr.health`, `.heterogeneity`, `.targeting`.
ELSEWHERE = {
    "described": "nothing was tested: this is what was seen",
    "warning": "something is there that should not be",
    "not_asked": "nothing you declared raises the question",
    "differs": "the effect is not the same in all segments, by more than chance explains",
    "gains": "a rollout to the chosen segments is worth more than it costs, and at least one of them "
    "very likely gains",
    "expected_gain": "a rollout is worth more than it costs on average, but no segment is shown to "
    "gain, and without any effect this comes up about half of the time",
    "no_gain": "no gain over the cost is expected, once the luck of choosing is taken out",
    "confirmed": "units ranked higher do gain more",
    "target": "treat the units the rule picks: the ranking is confirmed, and they are shown to gain "
    "more than the cost",
    "treat_nobody": "treat nobody: those ranked highest are shown to lose, or to gain less than the "
    "cost",
    "treat_alike": "the ranking is not confirmed, so treat all units the same",
}
VERDICTS = {
    "pass": "every primary metric and guardrail is shown to be as declared, and the arm sizes fit",
    "block": "a primary metric, a guardrail or the arm sizes stand in the way",
    "not_evaluated": "something a decision needs is missing",
}

_WAIT = "Wait for more units."
_BOTH_ENDS = "Read the difference in the metric's units, or wait for more units."
_NUMERATOR = "Compare the numerator by itself with incr.mean, or check the denominator's column."
_DIRECTION = "Add better='higher' or better='lower' to the metric."
_ASSIGNMENT = "Read the effect of the encouragement itself, the row 'itt'."
_COMPLETE = "Fill or drop such rows on purpose, or say what they mean with an option of the metric."
_RANDOMIZED = "Add design=incr.Randomized(allocation={...}) with the planned share of each arm."
_CYCLES = "Run more cycles, or more units."

# What to do, for the codes where something can be done.
ADVICE = {
    # Reasons
    "not_selected": "Do not read its own interval as a finding: with many rows some exclude zero by "
    "chance.",
    "nonpositive_mean": "Read the difference, in the metric's units.",
    "zero_variance": "Check that the column holds what you expect.",
    "unreliable_lift": _BOTH_ENDS,
    "no_values": "Check the column's missing values, and that the metric's days are over.",
    "no_units": "Wait for units, or leave out this arm, segment or day.",
    "too_few_units": "Wait for more units, or merge small segments.",
    "weak_denominator": _NUMERATOR,
    "skewed_for_looks": "Wait for more units, as its note says. Before a first look: plan equal "
    "arms, or method='exact' for a conversion.",
    "zero_denominator": _NUMERATOR,
    "nonpositive_denominator": _NUMERATOR,
    "too_few_for_quantile": "Wait for more units, or take a quantile nearer the median.",
    "nonpositive_quantile": "Compare the share of units over a limit with incr.conversion.",
    "beyond_exact_test": "Leave out method='exact', or use a larger alpha.",
    "not_representable": "Measure the metric in larger or smaller units.",
    "disconnected_interval": _BOTH_ENDS,
    "one_sided": "Use alternative='two-sided' to see both ends.",
    "missing_covariate": "Say what a gap means with covariate_missing=.",
    "constant_covariate": "Leave the covariate out.",
    "redundant_covariates": "Leave one of them out.",
    "too_many_covariates": "Name fewer covariates, or merge levels.",
    "unsupported_construction": "Read the difference, in the metric's units.",
    "not_finite": "Handle empty or constant values inside your function.",
    "not_stated": "Return the missing keys from your function if you want them shown.",
    "weak_first_stage": _ASSIGNMENT,
    "negative_first_stage": _ASSIGNMENT,
    "unobserved_response": "Add missing='zero' to the metric if no row means none.",
    "missing_forecast": "Give every period a forecast, or leave out covariate=.",
    "too_few_windows": _CYCLES,
    "too_few_repeats": _CYCLES,
    "high_leverage": "Look at that unit, or leave out covariate=.",
    # Notes
    "few_clusters": "Read a result near the edge as inconclusive.",
    "imprecise_denominator": _WAIT,
    "skewed_denominator": _WAIT,
    "covariate_imbalance": "Check the assignment, and that the covariate was measured before it.",
    "near_weak_first_stage": "Decide on the effect of the encouragement itself, the row 'itt'.",
    "covariate_widens": "Leave the covariate out next time, not after seeing this result.",
    "adjusted_small_arm": "Read a result near the edge as inconclusive.",
    "adjusted_small_counts": "Compare without covariate=: such counts are then tested exactly.",
    "missing_differs_by_arm": "Find out why: the treatment may decide who is measured.",
    "segments_differ_by_arm": "Split by what was known before the experiment. If the shares were "
    "planned to differ by segment, there is nothing to do.",
    "skewed_segments": "Read a reported segment as a lead. Arms of equal size help most, and a cap= "
    "taken from earlier data helps.",
    "small_segments": "Read these segments as rough.",
    "small_days": "Read these days as rough.",
    "window_not_over": "Look again when they are.",
    "table_starts_late": "Start the table on the day the first unit entered, or leave out the units "
    "that entered before it.",
    "conflicting_units": "Check the assignment log.",
    "no_events": "Check the events table and its dates.",
    "events_end_early": "Load the missing days, or give observed_through= the last full one.",
    "events_in_future": "Check the clock of whatever wrote them.",
    "exposure_day_whole": "With times on both tables, only what follows the exposure counts.",
    "exposed_before_start": "Give start= the first day of the experiment, if they belong to it.",
    "events_skipped": "A unit keeps what its other events say, so its value may be too low.",
    "late_needs_exclusion": "Add exclusion='<why it works only through uptake>' to the design.",
    "unbalanced": "Adjust for more covariates, or compare units that are alike.",
    "unplanned_segments": "Name every segment in the plan before the first look.",
    # Findings and decisions
    "higher": _DIRECTION,
    "lower": _DIRECTION,
    "inconclusive": "Read the interval: every effect inside it still fits the data.",
    "unavailable": "The reason beside it says why.",
    "mismatch": "Find out why before you read a result: assignment, logging or the plan is wrong.",
    "incomplete_scope": "Make the same call without by= and trend=.",
    "primary_unavailable": "Give a metric role='primary', or see the reason on its row.",
    "primary_inconclusive": "Read its interval: every effect inside it still fits the data.",
    "direction_unspecified": _DIRECTION,
    "guardrail_unavailable": "See the reason on its row.",
    "guardrail_inconclusive": "Read its interval against the margin: this alone is no proof of harm.",
    "guardrail_worse": "Do not launch, unless you accept the loss that its interval shows.",
    "allocation_mismatch": "Find out why before you read a result: assignment, logging or the plan "
    "is wrong.",
    "allocation_not_declared": _RANDOMIZED,
    # Refusals, whose own route says more
    "changed_look": "Continue from an earlier look, if one was saved before the change. If there is "
    "none and the change has nothing to do with the results and follows one rule in both arms, call "
    "again with the same plan, the corrected table and no previous=: every look reads the whole "
    "table, so this is the interval you would have had with the right values from the start, at the "
    "same alpha. Only the check that nothing else changed is lost, and what was frozen, so write "
    "down what changed and why. Otherwise keep the values as they were read until the end. "
    "Starting again because of what a look showed voids alpha; and if you would also have acted on "
    "the looks before the correction, the two can raise a false alarm twice as often, up to 0.10 at "
    "0.05.",
}


def _vocabulary() -> dict[str, str]:
    """Every code and its sentence. A code of several tables has the first one's here."""
    refusals = {code: text for code, (_, text) in errors.CODES.items()}
    results = FINDINGS | ELSEWHERE | VERDICTS | cells.METHODS | cells.NOTES | sample_ratio.REASONS
    return refusals | results | cells.DECISION_REASONS | cells.REASONS


def explain(code: str) -> str:
    """What a code means in one sentence, and what to do about it where something can be done.

    It knows the codes of an `analyze` result (reasons, notes, findings, methods, the decision and
    the arm sizes), of refusals, and of the answers of `incr.health`, `incr.overlap` and the like.
    """
    known = _vocabulary()
    if isinstance(code, str) and code not in known:  # only then, as it loads every unit
        known = _units.vocabularies() | known
    if not isinstance(code, str) or code not in known:
        near = tuple(get_close_matches(str(code), known, n=3, cutoff=0.6)) or None
        route = " or ".join(f"incr.explain({one!r})" for one in near or ("<a code of a result>",))
        reason = "it is no code of a result; a statistic of your own may give words of its own"
        refuse("invalid_option", field="code", value=code, allowed=near, route=route, reason=reason)
    text = known[code]
    return " ".join(filter(None, [f"{text[0].upper()}{text[1:]}.", ADVICE.get(code)]))
