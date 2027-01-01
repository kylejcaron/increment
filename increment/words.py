"""What a word of a result or a refusal means, in a sentence, and what to do about it."""

from collections.abc import Sequence
from decimal import Decimal
from difflib import get_close_matches
from typing import TYPE_CHECKING

from increment import _units, cells, errors, sample_ratio
from increment.errors import refuse

if TYPE_CHECKING:
    from increment.result import Result

# The words a result is printed and read with. The table in docs/api.md has the same sentences.
_TABLE = {
    ("metric",): "what was measured, by the name the metric has in the call",
    ("segment",): "the units the row is about: those with this value in the column of by=",
    ("date",): "the day the row is about, when trend= asks for one a day",
    ("p_se",): "how exactly the p-value is known: its standard error over the drawn schedules",
    ("next_probability", "next_units", "next_cycles"): "what the next experiment needs for this "
    "row's interval to have an end",
    ("arm",): "the treatment arm that the row compares with control",
    ("control_arm",): "the arm that the others are compared with",
    ("control", "treatment"): "each arm's plain average, ratio or rate; where people chose for "
    "themselves, the averages after adjustment, with the plain ones as unadjusted_control and "
    "unadjusted_treatment in full detail",
    ("effect",): "the estimate, on the scale named beside it or under the table",
    (
        "tipping_gap",
    ): "how much the outcome's effect may differ from the predicted one before the row's "
    "interval reaches zero, or its margin; empty where it already does. The ratio less one "
    "for a lift, the difference for a diff; full detail on a long-term row",
    ("effect_lower", "effect_upper", "lift_lower", "lift_upper", "diff_lower", "diff_upper"): "the "
    "ends of the interval: every effect between them still fits the data",
    ("scale",): "what the effect is: lift, diff, or own for a statistic of your own",
    ("lift",): "treatment over control minus one, so 0.05 is 5% more",
    ("diff",): "treatment minus control, in the metric's units",
    ("confidence",): "how often an interval made this way covers the truth. A guardrail and a "
    "one-sided test show 0.9 at alpha=0.05 with both ends, each of which fails in 5%, and 0.95 with "
    "one end. It is higher where the level is divided among several rows, and at a look where "
    "both ends share the level, as with the exact method. A two-sided row with one end, as a "
    "conversion that nobody in control has, shows 0.975 at alpha=0.05, and 0.95 at a look",
    ("p_value",): "how often chance alone would give a result at least this far from no effect, or "
    "from the margin of a metric that has one. It is not the chance that there is no "
    "effect. In a conversion tested exactly, 2e-09 or less means at most that",
    (
        "finding",
    ): "higher, lower are conclusions given when the metric does not say which way is good, and "
    "better, worse when it does (worse with a margin means beyond it); no_worse; inconclusive; "
    "unavailable; monitoring for a row of one day; reported for your own statistic and for a "
    "long-term row without a role",
    ("reason",): "why a number on the row is missing",
    (
        "decision",
    ): "pass, block or not_evaluated, with its reasons, the metrics of each, and the same "
    "for each treatment arm in arms. A call with by= or trend= never decides",
    (
        "arm sizes",
    ): "whether the arms have the shares planned: consistent, mismatch or unavailable. "
    "With exposed= it is made at the end of every day, so a share that was raised on the way is a mismatch too. The check may be repeated daily and raises a false alarm once in 1,000 experiments",
    (
        "estimand",
    ): "whose effect, under an encouragement: itt of being encouraged, late of taking it "
    "up; unadjusted where people chose their arm and nothing is adjusted for",
    ("n_control", "n_treatment"): "the units of each arm that the row is about",
    ("clusters_control", "clusters_treatment"): "the clusters of each arm that the row is about",
    ("successes_control", "successes_treatment"): "the units of each arm that converted",
    ("se",): "the standard error of the effect; for a lift it is that of log(1 + lift)",
    ("log_lift_se",): "the standard error of log(1 + lift), the scale on which a lift is tested",
    ("diff_se",): "the standard error of the diff, in the metric's units",
    ("df",): "the degrees of freedom of the test: the fewer, the wider the interval",
    (
        "log_lift_df",
        "diff_df",
    ): "the degrees of freedom of a segment's log_lift_se and diff_se, by which segments are "
    "compared; empty where the error is taken as known",
    ("role",): "what the metric is for: a primary or a guardrail decides, a secondary informs",
    (
        "alternative",
    ): "the changes that the test looks for: two-sided for both ways, greater or less for one",
    ("method",): "how the row was tested; its word can be explained too",
    ("selected",): "whether the row is reported as changed once all rows it was selected with are "
    "weighed together; empty when it stands alone",
    # Columns that one feature adds, in full detail.
    ("family_size",): "how many rows this one was selected with, itself among them",
    ("family_threshold",): "the largest p-value that was selected; empty when none was",
    ("posterior",): "the median effect after the data, starting from the prior",
    ("posterior_lower", "posterior_upper"): "the ends of the interval around the posterior",
    ("posterior_scale",): "what the posterior is about: the lift or the diff",
    ("posterior_reason",): "why a number of the posterior is missing",
    ("chance_higher",): "the chance, with this prior, that the effect is above zero",
    ("chance_better",): "the chance, with this prior, that the effect is on the good side",
    ("chance_no_worse",): "the chance, with this prior, that any loss stays within the margin",
    ("expected_loss",): "what shipping costs on average, counting a gain as 0",
    (
        "first_stage",
    ): "how much the encouragement moved uptake: the share in treatment minus that in control",
    ("first_stage_se",): "the standard error of the first stage",
    (
        "first_stage_z",
    ): "the first stage divided by its error; below min_first_stage_z= there is no "
    "effect on takers",
    ("control_lower", "control_upper", "treatment_lower", "treatment_upper"): "the ends of the "
    "interval around the arm's own value",
    (
        "unadjusted_control",
        "unadjusted_treatment",
    ): "the arm's plain average, before the adjustment",
    ("effective_n_control", "effective_n_treatment"): "how many units of equal weight the weighted "
    "ones of the arm are worth",
    ("largest_weight_control", "largest_weight_treatment"): "the largest share of the arm's weight "
    "that one unit has",
    ("population",): "the units whose average effect this is",
    ("covariate_columns",): "how many columns the covariates take up in the regression",
    ("max_leverage",): "how much of the regression hangs on one unit at most, from 0 to 1",
    ("classical_se",): "the lift's error without the allowance for values that repeat",
    ("least_units",): "the units per arm from which this quantile has an interval at this level",
    ("log_evidence",): "the logarithm of the evidence against the null, over all units so far",
    ("lift_pieces",): "the lifts that are not ruled out, where they lie in two pieces",
    ("lift_reason",): "why the lift beside a tested difference is missing",
    # Of a long-term row: the part of its error that its own users make, and the index's weights.
    ("users_diff_se",): "the part of a long-term row's diff_se from this experiment's own users; "
    "the rest comes from the index's weights, which every segment shares",
    ("users_log_lift_se",): "the part of a long-term row's log_lift_se from this experiment's own "
    "users; the rest comes from the index's weights, which every segment shares",
    ("users_diff_df", "users_log_lift_df"): "the degrees of freedom of users_diff_se and "
    "users_log_lift_se",
    ("weights_df",): "the degrees of freedom of the index's weights; present only where the "
    "weights add error to the row",
    # Of a switchback
    ("units",): "how many units the comparison rests on",
    ("cycles",): "how many cycles these units ran, added up",
    ("blocks",): "how many times the shared schedule was drawn",
    ("windows_control", "windows_treatment"): "the windows of the arm that are compared",
    ("assigned_control", "assigned_treatment"): "the windows of the arm in the schedule",
    ("control_first", "treatment_first"): "how many of the draws began a cycle with this arm",
    ("furthest_input",): "the column of the index whose mean in control is furthest from its mean "
    "among the past users it was fitted on; empty for a column you scored",
    (
        "furthest_input_shift",
    ): "how far control's mean of furthest_input is from the past users' mean of it, in their "
    "standard deviations",
    (
        "inputs_shift",
    ): "how far control's means of the index's columns lie from the past users', all "
    "together, in the standard deviations of the weighted sum of columns that shows it most, less "
    "what chance alone gives; empty for a column you scored",
    ("run",): "the run of the store that the row is from",
    ("saved",): "when that run was saved",
    # Words that stand in the cells of a table.
    ("own",): "the effect is a statistic of your own, on its own scale",
    ("primary",): "the metric decides, and shares alpha with the other primaries and over the arms",
    ("guardrail",): "the metric must be shown to lose no more than its margin, in every arm",
    ("secondary",): "the metric informs and never decides; all secondaries are selected together",
    ("two-sided",): "the test looks for a change either way",
    ("greater",): "the test looks for a treatment above control, or above the margin's end",
    ("less",): "the test looks for a treatment below control, or below the margin's end",
    ("itt",): "the effect of being encouraged, on everyone assigned",
    ("late",): "the effect of taking it up, on those whom the encouragement moved",
    ("uptake",): "how much the encouragement moved the share that takes it up",
    ("unadjusted",): "the plain comparison of units that chose their arm: nothing is adjusted for",
}
COLUMNS = {word: text for words, text in _TABLE.items() for word in words}
FINDINGS = {
    "better": "the metric moved its good way, by more than chance explains",
    "worse": "the metric moved its bad way by more than chance explains, and past its margin if it "
    "has one",
    "higher": "treatment lies above control by more than chance explains; whether this is good is "
    "not known, as the metric has no better= or the row is an interaction",
    "lower": "treatment lies below control by more than chance explains; whether this is good is "
    "not known, as the metric has no better= or the row is an interaction",
    "no_worse": "any loss is shown to stay within the metric's margin, which proves no gain",
    "inconclusive": "the test does not settle it, which is no proof that there is no effect",
    "unavailable": "it could not be tested, which is not the same as finding no effect",
    "monitoring": "a row of one day is for watching and concludes nothing",
    "reported": "a statistic of your own or a long-term row without a role, shown with no "
    "conclusion drawn from it",
    "verdict_on_prediction": "the verdict rests on a prediction of a long-term outcome, so it holds "
    "only under the conditions that the note on that metric's row states",
    "consistent": "the arm sizes are not shown to differ from the planned shares",
    "mismatch": "the arm sizes do not fit the planned shares: a gap this large is unlikely to be "
    "chance",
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
# What a note on segments with few units or clusters says of their errors.
FEW_MEASURED = {
    "allowed": "errors measured on so few {what} are themselves uncertain: the test and the "
    "comparison of two {word} allow for that, the shrunken effects and the rollout do not, and "
    "with skewed values a difference in lift is still found too often",
    "known": "errors measured on so few {what} are themselves uncertain, and these were taken as "
    "known, so differences are found too often",
    "counted": "the errors of these conversions come from their counts and are taken as known",
    "rollout": "errors measured on so few {what} are themselves uncertain, and the chances of a "
    "rollout take them as known: more {what} are the remedy",
    # Added only where the degrees of freedom can still be given.
    "mend": "give each row's degrees of freedom as diff_df and log_lift_df, or analyze the data "
    "again if this result was saved without them",
}

_WAIT = "Wait for more units."
_BOTH_ENDS = "Read the difference in the metric's units, or wait for more units."
_NUMERATOR = "Compare the numerator by itself with incr.mean, or check the denominator's column."
_DIRECTION = "Add better='higher' or better='lower' to the metric; an interaction has no good way."
_ASSIGNMENT = "Read the effect of the encouragement itself, the row 'itt'."
_RANDOMIZED = "Add design=incr.Randomized(allocation={...}) with the planned share of each arm."
_CYCLES = "Run more cycles, or more units."

# What to do, for the codes where something can be done.
ADVICE = {
    "steps_unordered": "For the share of one step's users who went on to the next, name the steps "
    "in the order they happen, each after=<the step before it>; if they are not steps, check that "
    "the ratio cannot pass 1.",
    "draws_near_level": "Read the p-value as borderline: run longer before calling the effect settled.",
    # Reasons
    "not_selected": "Do not read its own interval as a finding: with many rows some exclude zero by "
    "chance.",
    "not_a_count": "Use a count or a yes or no column. An amount turned into cents is still an "
    "amount, and a few large ones can make a difference look sure.",
    "nonpositive_mean": "Read the difference, in the metric's units, where it is shown. A "
    "conversion tested exactly shows the lowest lift the counts allow, unless it is a selected "
    'test of a decrease alone; without looks it keeps the difference in to_frame(detail="full"). '
    "Where the "
    "difference is shown, a guardrail takes margin_diff= in place of margin_lift=.",
    "zero_variance": "Check that the column holds what you expect.",
    "unreliable_lift": _BOTH_ENDS,
    "no_values": "Check the column's missing values, and that the metric's days are over.",
    "no_units": "Wait for units, or leave out this arm, segment or day.",
    "too_few_units": "Wait for more units, or merge small segments.",
    "unknown_spread": "Give the arm's sd, the sample's standard deviation of its units.",
    "weak_denominator": "Wait for more units, or split into fewer segments; or check the "
    "denominator's column.",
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
    "too_few_schedules": "Run more cycles, or more units: the row's columns next_units and "
    "next_cycles say how many.",
    "common_schedule": "Draw the order at probability=0.5 next time: the row's column next_cycles "
    "says with how many cycles, if more are needed.",
    "high_leverage": "Look at that unit or cluster and its covariates, or leave out covariate=.",
    # Notes
    "power_off_test": 'Read the size as the formula\'s: "A plan promises too much" in the '
    "switchbacks guide has the power the test was measured to have.",
    "single_precision": "Store the column with 64 bits where it is made: a later cast mends nothing.",
    "few_clusters": "Read a result near the edge as inconclusive.",
    "imprecise_denominator": _WAIT,
    "skewed_denominator": _WAIT,
    "covariate_imbalance": "Check the assignment, and that the covariate was measured before it.",
    "covariate_gaps_differ_by_arm": "Find out why: the treatment may decide who is measured. Leave "
    "out covariate=. With a row per unit, assigned at random and read once at the end, "
    "covariate_missing='indicator' serves as well.",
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
    "many_segments": "Give by= a column of a few groups. Cut one of numbers into ranges first.",
    "tied_values": "The interval is right, but less sharp than the data could give: compare the mean "
    "as well, or the share of units over a limit with incr.conversion.",
    "window_not_over": "Look again when they are.",
    "table_starts_late": "Start the table on the day the first unit entered, or leave out the units "
    "that entered before it.",
    "conflicting_units": "Check the assignment log.",
    "no_events": "Check the id column, the filter and the dates of the events table.",
    "events_end_early": "Load the missing days, or give observed_through= the last full one.",
    "events_in_future": "Check the clock of whatever wrote them.",
    "exposure_day_whole": "With times on both tables, only what follows the exposure counts.",
    "exposures_torn": "Check the exposure log.",
    "exposed_before_start": "Give start= the first day of the experiment, if they belong to it.",
    "events_skipped": "A unit keeps what its other events say, so its value may be too low.",
    "late_needs_exclusion": "Add exclusion='<why it works only through uptake>' to the design.",
    "unbalanced": "Adjust for more covariates, or compare units that are alike.",
    "unplanned_segments": "Name every segment in the plan before the first look.",
    "skewed_for_looks": "Nothing to do: in simulations such verdicts kept to alpha. For an earlier one, plan equal arms, or add "
    "incr.conversion(..., method='exact') before the first look.",
    "untidy_arms": "If it is another arm, written differently, mend the column first: "
    "nw.col('<arm>').str.strip_chars() of narwhals takes the spaces off.",
    "no_spread": "Check that the column is still filled: a broken log looks like this too.",
    "arms_off_plan": "Find out why. If the share was raised on the way, leave out the users from before it "
    "was reached, or give each share a plan of its own. If one of several arms gets no more users, go on "
    "with the others as a plan of their own: the table without that arm, alpha times the treatment arms "
    "that go on over all treatment arms, and no previous= at its first look. The page on looks has an "
    "example.",
    "entry_not_dated": "Give exposed= a column of dates, of times, of ISO text or of days counted from a "
    "first one. date= alone is not enough.",
    # Findings and decisions
    "higher": _DIRECTION,
    "lower": _DIRECTION,
    "inconclusive": "Read the interval: every effect inside it still fits the data.",
    "unavailable": "The reason beside it says why.",
    "consistent": "The test assumes each unit was drawn on its own, at shares that did not change.",
    "mismatch": "Find out why before you read a result: assignment, logging or the plan is wrong.",
    "split_scope": "Make the same incr.analyze call without by= and trend=.",
    "incomplete_scope": "In incr.overlap.analyze name two experiments, and leave out compare= "
    "or put 'both' in it.",
    "primary_unavailable": "Give a metric role='primary', or see the reason on its row.",
    "primary_inconclusive": "Read its interval: every effect inside it still fits the data.",
    "direction_unspecified": _DIRECTION,
    "guardrail_unavailable": "See the reason on its row.",
    "guardrail_inconclusive": "Read its interval against the margin: this alone is no proof of harm.",
    "guardrail_worse": "Do not launch, unless you accept the loss that its interval shows.",
    "allocation_mismatch": "Find out why before you read a result: assignment, logging or the plan "
    "is wrong.",
    "trigger_mismatch": "Compare all users, or take as trigger what happens before the arms can differ.",
    "allocation_not_declared": _RANDOMIZED,
    # Refusals, whose own route says more
    "missing_values": "Fill or drop such rows on purpose. For a metric, missing= can say what they "
    "mean, and covariate_missing= for its covariate.",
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


def _way(share: float, scale: str) -> str:
    """A gap as a reader says it, two digits in fixed notation and its direction: '1.4% lower'."""
    size = Decimal(f"{abs(100 * share if scale == 'lift' else share):.2g}").normalize()
    return f"{size:f}{'%' if scale == 'lift' else ''} {'lower' if share < 0 else 'higher'}"


def _past(metric: str, notes: "Sequence[cells.Note]", scale: str, gap: float) -> str:
    """What the past experiments say of the gap on its scale, and whether that reaches past the
    tipping gap `gap` on the side of the flip; or why they say nothing."""
    checked = (one.details for one in notes if one.code == "checked" and one.metric == metric)
    found = next(checked, {})
    lift = scale == "lift"
    count = found.get("experiments" if lift else "experiments_diff")
    if not count:
        if found.get("experiments") or found.get("experiments_diff"):  # on the other scale
            return f"no past experiment has a gap of the {'lift' if lift else 'difference'}"
        return "no past experiment shows how large the gap has been"
    if (ends := found[f"new_gap_{scale}"]) is None:
        few = "one past experiment is" if count == 1 else f"{count} past experiments are"
        return f"{few} too few to show how large the gap has been"
    if ends[0] < gap if gap < 0 else ends[1] > gap:
        said = "that is enough to flip it"
    elif found["depends_on_index"]:  # the range is of average gaps, which can cancel
        said = (
            f"but in {found['uneven']} of {found['with_tenths']} of them the gap depends on the "
            "index, so it may be off by more"
        )
    elif not found["tenths_shown"]:  # silence of the tenths is no reassurance
        said = (
            "that would not flip it, but too few of them can show whether the gap depends on the "
            "index"
        )
    else:
        said = "that would not flip it"
    low, high = (_way(end, scale) for end in ends)
    return (
        f"for a change like those checked, allowing for what {count} past experiments cannot rule "
        f"out, a new experiment's {'ratio' if lift else 'difference'} lies between {low} and "
        f"{high} than it; {said}"
    )


def on_prediction(result: "Result") -> list[str]:
    """What a verdict resting on a long-term prediction says: that it holds on it, and how far the
    outcome may move from the prediction before each concluding row's finding flips."""
    roles, decision = ("primary", "guardrail"), result.decision
    predicted = [one.name for one in result.spec.metrics if one.index and one.role in roles]
    if not predicted or all(
        one.verdict == "not_evaluated" for one in (decision, *decision.arms.values())
    ):
        return []
    found = [f"{explain('verdict_on_prediction')} Predicted: {', '.join(predicted)}."]
    for row in result.rows:
        gap = row.extra.get("tipping_gap")
        concluding = ("better", "worse", "no_worse", "higher", "lower")
        judged = decision.arms.get(row.arm, decision).verdict != "not_evaluated"
        if not (gap and judged and row.role in roles and row.finding in concluding):
            continue
        arm = f"For {row.arm}, " if len(decision.arms) > 1 else ""
        what = "treatment-to-control ratio" if row.scale == "lift" else "difference"
        found.append(
            f"{arm}{row.metric} stays {row.finding.replace('_', ' ')} unless the outcome's {what} "
            f"is more than {_way(gap, row.scale)} than the predicted one; "
            f"{_past(row.metric, result.notes, row.scale, gap)}."
        )
    return found


def _vocabulary() -> dict[str, str]:
    """Every code and its sentence. A code of several tables has the first one's here."""
    refusals = {code: text for code, (_, text) in errors.CODES.items()}
    results = FINDINGS | ELSEWHERE | VERDICTS | cells.METHODS | cells.NOTES | sample_ratio.REASONS
    return COLUMNS | refusals | results | cells.DECISION_REASONS | cells.REASONS


def explain(code: str) -> str:
    """What a word means in one sentence, and what to do about it where something can be done.

    It knows the columns of an `analyze` result and the codes in it (reasons, notes, findings,
    methods, the decision and the arm sizes), those of refusals, and those of the answers of
    `incr.health`, `incr.overlap` and the like.
    """
    known = _vocabulary()
    if isinstance(code, str) and code not in known:  # only then, as it loads every unit
        known = _units.vocabularies() | known
    if not isinstance(code, str) or code not in known:
        near = tuple(get_close_matches(str(code), known, n=3, cutoff=0.6)) or None
        route = " or ".join(f"incr.explain({one!r})" for one in near or ("<a word of a result>",))
        reason = "it is no word of a result; a statistic of your own may give words of its own"
        refuse("invalid_option", field="code", value=code, allowed=near, route=route, reason=reason)
    text = known[code]
    return " ".join(filter(None, [f"{text[0].upper()}{text[1:]}.", ADVICE.get(code)]))
