"""From the plan to procedures, and from a Fit to a result row (§4, §5, §11)."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from fractions import Fraction
from numbers import Real

from incr.errors import ALTERNATIVES
from incr.switchback.estimate import fit
from incr.switchback.numeric import (
    down,
    quadratic_interval,
    share,
    t_quantile,
    tail_exact,
    tail_float,
    up,
)
from incr.switchback.schedule import PAIRED, counts, windows
from incr.switchback.types import Fit, Measure, Panel, Procedure, ReliabilityWarning, Row, refuse

ESTIMANDS = {"mean": "total", "conversion": "conversion", "ratio": "ratio"}
FAVOURABLE = {"increase": "greater", "decrease": "less"}
OPEN_SIDE = {"greater": "upper", "less": "lower"}
NO_POINT = ("insufficient_replicates", "numeric_range")
T_REFERENCES = ("block_t", "unit_t_approximation", "window_welch_t")
T_REFERENCES += ("switchback_ratio_delta_t", "switchback_cuped_jackknife_t")
FEW_REPEATS = 14  # several arms on fewer independent repeats: a few periods can sway a row
FEW_WINDOWS = 40  # a per-window estimate with fewer windows in its smaller arm is warned about


def _check_references(panel: Panel, references: Mapping[str, object]) -> None:
    """Refuse a contrast reference that does not fit the law, the metric or the design (§4.6)."""
    law = panel.law
    if references and law.scheme == "bernoulli_window":
        refuse(
            "reference_unsupported",
            field="contrast_references",
            value=sorted(references),
            reason="a per-window law is tested window by window and takes no reference",
            route="remove contrast_references",
        )
    measures = {measure.name: measure for measure in panel.measures}
    for name, reference in references.items():
        measure = measures.get(name)
        envelope = hasattr(reference, "residual_variance_upper")
        if measure is None:
            reason = "it names a metric that is not declared"
        elif envelope and reference.metric != name:
            reason = "the envelope was declared for another metric"
        elif measure.kind == "ratio" or measure.forecast_column is not None:
            reason = "ratio and forecast-adjusted metrics take no reference"
        elif law.shared:
            reason = "a shared schedule is tested over blocks and takes no reference"
        elif not envelope:
            continue
        elif (
            law.scheme != "independent_bernoulli_order"
            or reference.assignment != panel.assignment
            or (reference.control_group, reference.treatment_group)
            != (law.control, *law.treatments)
        ):
            reason = "the envelope's assignment or arms differ from the analysis"
        elif measure.kind != "mean":
            reason = "a variance envelope applies to a mean only"
        else:
            continue
        route = "declare the reference for this metric and design, or remove it"
        field = f"contrast_references[{name!r}]"
        refuse("reference", field=field, value=reference, reason=reason, route=route)


def _entries(value: object, role: str) -> list[tuple[str, Mapping]]:
    """A plan keyword as (metric name, options) pairs."""
    listed = isinstance(value, Sequence) and not isinstance(value, str)
    out = []
    for entry in [] if value is None else value if listed else [value]:
        name = entry.get("metric") if isinstance(entry, Mapping) else entry
        if not isinstance(name, str):
            route = f'give each {role} entry as a metric name or {{"metric": name}}'
            refuse("plan", field=role, value=entry, reason="an entry names no metric", route=route)
        out.append((name, entry if isinstance(entry, Mapping) else {}))
    return out


def _plan(
    panel: Panel, alpha: object, alternative: object, roles: Mapping[str, object]
) -> tuple[list[str], dict[str, float]]:
    """Check a plan against the metrics (§4.3, §6): its primaries and its guardrail margins."""
    measures = {measure.name: measure for measure in panel.measures}
    if isinstance(alpha, bool) or not isinstance(alpha, Real) or not 0 < alpha < 1:
        route = "pass alpha as a number above 0 and below 1"
        refuse("out_of_range", field="alpha", value=alpha, reason=route, route=route)
    if alternative not in ALTERNATIVES:
        route = f"pass alternative as one of {', '.join(ALTERNATIVES)}"
        refuse("invalid_option", field="alternative", value=alternative, reason=route, route=route)
    plan = {role: _entries(value, role) for role, value in roles.items()}
    named = [(role, name, options) for role, entries in plan.items() for name, options in entries]
    names = [name for _, name, _ in named]
    for role, name, options in named:
        if options.get("margin") is not None or set(options) - {"metric", "margin_abs", "margin"}:
            reason = "a switchback takes an absolute guardrail margin and no other plan option"
            route = 'give a guardrail as {"metric": name, "margin_abs": amount}, else the name'
            refuse("plan_unsupported", field=role, value=options, reason=reason, route=route)
        if name not in measures or names.count(name) > 1:
            reason = "a metric is named twice" if name in measures else "the metric is not declared"
            route = f"name each declared metric once: {', '.join(measures)}"
            refuse("plan", field=role, value=name, reason=reason, route=route)
    primaries, margins = [name for name, _ in plan["primary"]], {}
    for name, options in plan["guardrails"]:
        margin = options.get("margin_abs")
        if measures[name].direction not in FAVOURABLE:
            reason = "a guardrail needs the direction in which the metric should move"
            route = "declare the metric with preferred_direction='increase' or 'decrease'"
            refuse("plan", field="guardrails", value=name, reason=reason, route=route)
        if isinstance(margin, bool) or not isinstance(margin, Real) or not 0 < margin < math.inf:
            reason = "a guardrail needs a positive absolute margin"
            route = 'give the guardrail as {"metric": name, "margin_abs": amount}'
            refuse("plan", field="guardrails", value=options or name, reason=reason, route=route)
        margins[name] = float(margin)
    for name in primaries:
        direction = measures[name].direction
        if alternative != "two-sided" and FAVOURABLE.get(direction, alternative) != alternative:
            reason = f"the plan tests {alternative} but the metric should {direction}"
            route = "use the alternative on the metric's favourable side, or two-sided"
            refuse("plan", field="alternative", value=alternative, reason=reason, route=route)
    rest = [name for name in measures if name not in primaries and name not in margins]
    if rest:
        reason = "a switchback tests primaries and guardrails only, not a secondary family"
        route = "make every declared metric a primary or a guardrail, or pass no plan"
        refuse("plan_unsupported", field="secondaries", value=rest, reason=reason, route=route)
    return primaries, margins


def procedures(
    panel: Panel,
    *,
    alpha: float | None = None,
    alternative: str | None = None,
    primary: object = None,
    secondaries: object = None,
    guardrails: object = None,
    references: Mapping[str, object] | None = None,
) -> dict[str, Procedure]:
    """One procedure per declared metric: role, level, side, null and reference (§4.3, §4.4).

    Reads no data: of the panel only its law, its assignment, and each measure's name, kind,
    direction and forecast_column. An envelope's cycle count is checked by schedule.admit.
    """
    references = dict(references or {})
    _check_references(panel, references)
    envelopes = {  # metric -> (variance bound, cycles per unit) of its envelope, if it has one
        measure.name: (
            getattr(references.get(measure.name), "residual_variance_upper", None),
            getattr(references.get(measure.name), "cycles_per_unit", None),
        )
        for measure in panel.measures
    }
    roles = {"primary": primary, "secondaries": secondaries, "guardrails": guardrails}
    if alpha is None and alternative is None and all(value is None for value in roles.values()):
        return {
            name: Procedure("unassigned", 0.05, "two-sided", 0.0, *envelope)
            for name, envelope in envelopes.items()
        }
    alpha = 0.05 if alpha is None else alpha
    alternative = "two-sided" if alternative is None else alternative
    primaries, margins = _plan(panel, alpha, alternative, roles)
    level = share(alpha, len(primaries) * len(panel.law.treatments)) if primaries else alpha
    out = {}
    for measure in panel.measures:
        name, envelope = measure.name, envelopes[measure.name]
        if name in margins:
            side = FAVOURABLE[measure.direction]
            null = -margins[name] if side == "greater" else margins[name]
            out[name] = Procedure("guardrail", alpha, side, null, *envelope)
        else:
            out[name] = Procedure("primary", level, alternative, 0.0, *envelope)
        made = out[name]
        # A one-sided row shows a central interval at twice its level; an envelope row does not.
        if made.alternative != "two-sided" and made.alpha >= 0.5 and made.variance_bound is None:
            reason = f"the one-sided test of {name!r} has level {made.alpha}, not below 0.5"
            route = "use a smaller alpha, or a two-sided plan"
            refuse("out_of_range", field="alpha", value=made.alpha, reason=reason, route=route)
    return out


def _tail(procedure: Procedure) -> float:
    return procedure.alpha / 2 if procedure.alternative == "two-sided" else procedure.alpha


def _fieller(made: Fit, procedure: Procedure) -> dict[str, object]:
    """Outward bounds of the Fieller set for effect over control level, when it is bounded."""
    level, dof, var_a, var_c, cov = made.control
    tail = _tail(procedure)
    if procedure.alternative == "two-sided" and 2.0 * tail > procedure.alpha:
        tail = math.nextafter(tail, 0.0)
    try:
        cross = float(cov)
        error, scale = abs(Fraction(cross) - cov), Fraction(1)
        if error:
            bits = var_a.numerator.bit_length() - var_a.denominator.bit_length()
            bits -= var_c.numerator.bit_length() - var_c.denominator.bit_length()
            scale = Fraction(2) ** (bits // 2)
        wide_a, wide_c = up(var_a + error * scale), up(var_c + error / scale)
        q2 = Fraction(t_quantile(tail, dof)) ** 2
        a, c = Fraction(made.point), Fraction(level)
        bounds = quadratic_interval(
            c * c - q2 * Fraction(wide_c),
            -2 * a * c + 2 * q2 * Fraction(cross),
            a * a - q2 * Fraction(wide_a),
        )
    except OverflowError:
        return {"relative_unavailable_reason": "joint_covariance_unrepresentable"}
    except ArithmeticError:
        return {"lift": None, "relative_unavailable_reason": "relative_unrepresentable"}
    return dict(zip(("lift_lb", "lift_ub"), bounds, strict=True)) if bounds else {}


def _lift(
    made: Fit, procedure: Procedure, *, construction: bool, untested: str | None
) -> dict[str, object]:
    """Lift, its bounds, the control level and the reason for what is missing (§4.5)."""
    if construction:
        return {"relative_unavailable_reason": "unsupported_construction"}
    if made.point is None:
        reason = made.reason if made.reason in NO_POINT else "unobserved_response"
        return {"relative_unavailable_reason": reason}
    if made.control is None:
        return {"relative_unavailable_reason": "control_level_unrecorded"}
    level, _, var_a, var_c, cov = made.control
    if level <= 0.0:
        reason = "nonpositive_arm_mean" if level else "zero_denominator"
        return {"relative_unavailable_reason": reason, "mean_control": level}
    out: dict[str, object] = {"mean_control": level}
    try:
        out["lift"] = float(Fraction(made.point) / Fraction(level))
    except OverflowError:
        return out | {"relative_unavailable_reason": "relative_unrepresentable"}
    determinant = var_a * var_c - cov * cov
    flat = var_a * Fraction(level) ** 2 + var_c * Fraction(made.point) ** 2
    if untested is not None:
        reason = untested
    elif var_a > 0 and var_c == 0:
        reason = "zero_variance"
    elif determinant < 0:
        reason = "joint_covariance_indefinite"
    elif determinant == 0 and flat == 2 * cov * Fraction(made.point) * Fraction(level):
        reason = "zero_relative_variance"
    else:
        return out | _fieller(made, procedure)
    return out | {"relative_unavailable_reason": reason}


def _labels(panel: Panel, measure: Measure, *, envelope: bool, two_sided: bool) -> dict[str, str]:
    """The method, reference and estimand labels of a metric's rows (§3, §11)."""
    kind = "mean" if measure.forecast is not None else measure.kind
    estimand = f"retained_window_{ESTIMANDS[kind]}_difference"
    if panel.law.scheme == "bernoulli_window":
        method, reference = "switchback_window_welch_t", "window_welch_t"
    elif measure.kind == "ratio":
        method = reference = "switchback_ratio_delta_t"
    elif measure.forecast is not None:
        method = reference = "switchback_cuped_jackknife_t"
    elif envelope:
        method = "switchback_unit_variance_envelope"
        reference = "residual_chebyshev" if two_sided else "residual_cantelli"
        estimand = "mean_unit_retained_window_difference"
    elif panel.law.shared:
        method, reference = "switchback_block_t", "block_t"
    else:
        method, reference = "switchback_unit_t_approximation", "unit_t_approximation"
    return {"method": method, "reference": reference, "estimand": estimand}


def _tested(made: Fit, procedure: Procedure, *, central: bool, name: str) -> dict[str, object]:
    """Interval, tail and open side of a fit that has a standard error (§4.1, §4.2)."""
    alternative, null = procedure.alternative, procedure.null_abs
    try:
        q = t_quantile(_tail(procedure), made.dof)
        if made.centre is None:
            half = q * made.se
            if not math.isfinite(half):
                raise OverflowError
            p = tail_float(made.point, made.se, made.dof, null, alternative)
            return {"lb": made.point - half, "ub": made.point + half, "p_value": p}
        half = Fraction(q) * Fraction(made.se)
        lower, upper = down(made.centre - half), up(made.centre + half)
    except ArithmeticError:  # no finite quantile or endpoint
        if central:
            reason = "the interval cannot be held as finite numbers"
            route = "rescale the outcome column, or use a larger alpha"
            refuse("overflow", field=name, value=procedure.alpha, reason=reason, route=route)
        return {"standard_error": None, "dof": None, "reason": "numeric_range"}
    p, side = tail_exact(made.centre, made.se, made.dof, null, alternative)
    out = {"lb": lower, "ub": upper, "p_value": p, "residual_p_value": p, "residual_side": side}
    if not central and alternative != "two-sided":
        out |= {"ub" if alternative == "greater" else "lb": None}
        out["open_side"] = OPEN_SIDE[alternative]
    return out


def _row(panel: Panel, measure: Measure, arm: str, procedure: Procedure, made: Fit) -> Row:
    """One metric and treatment arm: from its estimate to interval, tail and lift."""
    law = panel.law
    joint = measure.kind == "ratio" or measure.forecast is not None
    envelope = made.effective_alpha is not None
    named = {"treatment": arm, "control": law.control}.get(made.arm)
    values: dict[str, object] = {
        "estimate": made.point,
        "standard_error": made.se,
        "dof": made.dof,
        "mean_slope": made.mean_slope,
        "reason": f"{made.reason} ({named})" if named else made.reason,
    }
    untested = "zero_standard_error" if made.control and made.control[2] == 0 else None
    untested = "numeric_range" if made.reason == "numeric_range" else untested
    if envelope:
        values |= {"lb": made.lb, "ub": made.ub, "p_value": made.p_value}
        values |= {"residual_p_value": made.p_value, "residual_side": made.side}
        values |= {"residual_cutoff": made.residual_cutoff, "effective_alpha": made.effective_alpha}
        values["refusal_probability_upper"] = made.refusal_probability_upper
        values["open_side"] = OPEN_SIDE.get(procedure.alternative)
    elif made.reason is None:
        central = not joint and law.scheme != "bernoulli_window"
        values |= _tested(made, procedure, central=central, name=measure.name)
        untested = untested or values["reason"]
    lost = made.reason == "unobserved_response"
    values |= counts(panel, arm, unobserved=lost)
    values |= _lift(made, procedure, construction=joint or envelope, untested=untested)
    if law.scheme == "independent_bernoulli_order" and not joint and not lost:
        values["minimum_cycles_per_unit"] = values["maximum_cycles_per_unit"] = panel.cycles
    bounded, two_sided = procedure.variance_bound is not None, procedure.alternative == "two-sided"
    return Row(
        metric=measure.name,
        metric_type=measure.kind,
        treatment_group=arm,
        control_group=law.control,
        comparison=f"{arm} vs {law.control}",
        alternative=procedure.alternative,
        role=procedure.role,
        randomization_law=law.scheme,
        independence_grain="shared_block" if law.shared else "unit_cycle",
        alpha=procedure.alpha,
        null_abs=procedure.null_abs,
        retained_steps=panel.observation_steps - panel.carryover_order,
        washout_steps=panel.washout_steps,
        observation_steps=panel.observation_steps,
        carryover_order=panel.carryover_order,
        point_available=made.point is not None,
        **_labels(panel, measure, envelope=bounded, two_sided=two_sided),
        **values,
    )


def estimates(panel: Panel, procedures: Mapping[str, Procedure]) -> dict[tuple[str, str], Fit]:
    """The estimate of every metric against every treatment arm, keyed (metric, arm) (§2, §3).

    Call after schedule.admit. A period total, contrast, spread or envelope cutoff that cannot
    be held as a finite number is refused here, which is when today's package refuses it: when
    the analysis is bound, so also where only the diagnostic is wanted (§6).
    """
    return {
        (measure.name, arm): fit(panel, measure, arm, procedures[measure.name])
        for measure in panel.measures
        for arm in panel.law.treatments
    }


def rows(
    panel: Panel, procedures: Mapping[str, Procedure], fitted: Mapping[tuple[str, str], Fit]
) -> tuple[Row, ...]:
    """Every metric against every treatment arm, as today's result shows them (§11).

    `fitted` is what `estimates(panel, procedures)` returned. Two refusals belong to this
    step, as today's belong to running the result: a several-arm coin pair with no window of
    either arm, and an interval that cannot be held as finite numbers.
    """
    law = panel.law
    if law.scheme == "bernoulli_window" and len(law.treatments) > 1:
        for arm in law.treatments:
            if not any(map(sum, windows(panel, arm))):
                refuse(
                    "support",
                    field="group",
                    value=arm,
                    reason=f"no window is labelled {arm!r} or {law.control!r}",
                    route="analyse a schedule in which this arm or the control occurs",
                )
    made = [
        _row(panel, measure, arm, procedures[measure.name], fitted[measure.name, arm])
        for measure in panel.measures
        for arm in law.treatments
    ]
    # Today's frame has a p_value column only with one of these rows, and stat_sig only here.
    decided = law.scheme not in PAIRED
    tails = decided or any(m.kind == "ratio" or m.forecast is not None for m in panel.measures)
    out = []
    for row in made:
        p = row.p_value if tails else None
        verdict = p < row.alpha if decided and p is not None else None
        out.append(replace(row, p_value=p, stat_sig=verdict))
    return tuple(out)


def reliability_notes(
    rows: Sequence[Row],
) -> tuple[tuple[dict[str, str], ...], tuple[ReliabilityWarning, ...]]:
    """What a result says about how far its intervals can be trusted (§11.1).

    `rows` is the tuple `rows(panel, procedures, fitted)` returned. Nothing is refused.

    Returns `(advisories, warnings)`. `advisories` is the result's own: one mapping with keys
    "code", "reference" and "message" for each reference a tested row used that is a t
    approximation (code "approximate_t"), distinct and in reference order. `warnings` are the
    ReliabilityWarning instances for the caller to emit, in order: under a per-window law
    "few_minority_windows", then "excluded_units".
    """
    approximate = (
        "This test uses a t approximation; depending on the schedule and outcomes, false "
        "positives can be more frequent than the chosen level."
    )
    several = len({row.treatment_group for row in rows}) > 1
    thin: dict[str, list[str]] = {}  # reference -> the comparisons on few independent repeats
    for row in rows:
        if row.reason is None and row.standard_error and row.reference in T_REFERENCES:
            swayed = thin.setdefault(row.reference, [])
            repeats = row.n_cycles if row.n_blocks is None else row.n_blocks
            if several and repeats < FEW_REPEATS and row.comparison not in swayed:
                swayed.append(row.comparison)
    advisories = []
    for reference, comparisons in sorted(thin.items()):
        swayed = (
            f"{', '.join(comparisons)}: fewer than {FEW_REPEATS} independent repeats, so a few "
            "unusual periods can sway the result. "
        )
        message = (swayed if comparisons else "") + approximate
        advisories.append({"code": "approximate_t", "reference": reference, "message": message})
    warnings = []
    kept = [row for row in rows if min(row.treated_windows or 0, row.control_windows or 0) > 0]
    if kept:
        thinnest = min(kept, key=lambda row: min(row.treated_windows, row.control_windows))
        treated, control = thinnest.treated_windows, thinnest.control_windows
        if min(treated, control) < FEW_WINDOWS:
            arm = thinnest.treatment_group if treated < control else thinnest.control_group
            message = (
                f"the {arm!r} arm has {min(treated, control)} windows in the estimate of "
                f"{thinnest.comparison}, fewer than {FEW_WINDOWS}; the interval may be unreliable"
            )
            fewest = min(treated, control)
            facts = {"minority_arm": arm, "retained_windows": fewest, "threshold": FEW_WINDOWS}
            warnings.append(ReliabilityWarning("few_minority_windows", message, facts))
        most = max(kept, key=lambda row: row.excluded_units or 0)
        if most.excluded_units:
            message = (
                f"the estimate of {most.comparison} covers {most.n_units} of "
                f"{most.n_units + most.excluded_units} units; {most.excluded_units} had fewer "
                "than two windows of an arm and were left out"
            )
            total = most.n_units + most.excluded_units
            facts = {"excluded_units": most.excluded_units, "units": total}
            warnings.append(ReliabilityWarning("excluded_units", message, facts))
    return tuple(advisories), tuple(warnings)
