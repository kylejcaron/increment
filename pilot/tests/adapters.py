"""Run one case through the implementation named by IMPL: `new` (incr) or `old` (increment)."""

import os
import warnings

FIELDS = (
    "control_level",
    "treatment_level",
    "diff",
    "diff_se",
    "diff_df",
    "diff_lower",
    "diff_upper",
    "lift",
    "lift_lower",
    "lift_upper",
    "p_value",
    "reason",
)


def _columns(case, number):
    """One row per unit: arm, the case's y, w and x columns, and a unit id."""
    arms = case["arms"]
    columns = {"arm": [label for label, arm in arms.items() for _ in arm["y"]]}
    for name in next(iter(arms.values())):
        columns[name] = [number(value) for arm in arms.values() for value in arm[name]]
    return columns | {"unit": list(range(len(columns["arm"])))}


def _new_runtime(case):
    """Analyze the case with incr.analyze."""
    import incr
    import polars as pl

    kind = case["metric"]["kind"]
    covariate = "x" if case["metric"]["covariate"] else None
    if kind == "ratio":
        metric = incr.ratio("y", "w", covariate=covariate)
    else:
        metric = getattr(incr, kind)("y", covariate=covariate)
    result = incr.analyze(
        pl.DataFrame(_columns(case, lambda value: value)),
        arm="arm",
        control=case["control"],
        metrics=[metric],
        alpha=case["alpha"],
        alternative=case["alternative"],
    )
    return {
        row["arm"]: {"control_level": row["control"], "treatment_level": row["treatment"]}
        | {field: row[field] for field in FIELDS[2:]}
        for row in result.to_dicts(detail="full")
    }


def _new_planning(case):
    """Solve the case with incr.sample_size, incr.power or incr.mde."""
    import incr

    arguments = dict(case)
    baseline = dict(arguments.pop("baseline"))
    constructor = getattr(incr.Baseline, baseline.pop("kind"))
    plan = getattr(incr, arguments.pop("solve"))(constructor(**baseline), **arguments)
    return {
        "n_control": plan.n_control,
        "n_treatment": plan.n_treatment,
        "power": plan.power,
        "lift": plan.lift,
    }


def _old_runtime(case):
    """Analyze the case with increment.from_frame and increment.run."""
    import polars as pl

    import increment
    from increment.errors import CodedError

    kind, alpha, alternative = case["metric"]["kind"], case["alpha"], case["alternative"]
    method = {}
    if case["metric"]["covariate"]:
        method = {"decision_method": increment.Method.cuped(covariates="x")}
    if kind == "ratio":
        metric = increment.MetricSpec(
            name="m", type="ratio", numerator="y", denominator="w", **method
        )
    else:
        metric = increment.MetricSpec(name="m", type="mean", value_column="y", **method)
    plan = None
    if (alpha, alternative) != (0.05, "two-sided"):
        plan = increment.AnalysisPlan(alpha=alpha, alternative=alternative, primary="m")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            experiment, reader = increment.from_frame(
                pl.DataFrame(_columns(case, float)),
                shape="summary",
                unit="unit",
                group="arm",
                control=case["control"],
                metrics=[metric],
                plan=plan,
            )
            rows = increment.run(experiment, reader).readout()
    except CodedError as refusal:
        unavailable = dict.fromkeys(FIELDS) | {"reason": refusal.code}
        return {label: unavailable for label in case["arms"] if label != case["control"]}
    return {
        row.group_id: {
            "control_level": row.mean_control,
            "treatment_level": row.mean_treat,
            "diff": row.abs_diff,
            "diff_se": row.abs_se,
            "diff_df": row.abs_reference_df,
            "diff_lower": row.abs_lb,
            "diff_upper": row.abs_ub,
            "lift": row.lift and row.lift.value,
            "lift_lower": row.lift and row.lift.lb,
            "lift_upper": row.lift and row.lift.ub,
            "p_value": row.p_value(),
            "reason": row.failure_code or row.relative_unavailable_reason,
        }
        for row in rows
    }


def _old_planning(case):
    """Solve the case with increment.power; its n_per_arm is the treatment arm's size."""
    from increment.errors import CodedError
    from increment.estimators import Baseline, PowerDesign
    from increment.power import (
        ArmPlanningProcedure,
        achieved_power,
        minimum_detectable_effect,
        required_sample_size,
    )

    given = dict(case["baseline"])
    kind, rho = given.pop("kind"), given.pop("rho", 0.0)
    if kind == "mean":
        baseline = Baseline(mean=given["mean"], var=given["sd"] ** 2, cuped_rho=rho)
    elif kind == "conversion":
        baseline = Baseline.from_proportion(given["rate"], cuped_rho=rho)
    else:
        sd_y, sd_w = given["numerator_sd"], given["denominator_sd"]
        baseline = Baseline.from_ratio(
            given["numerator_mean"],
            given["denominator_mean"],
            sd_y**2,
            sd_w**2,
            given["correlation"] * sd_y * sd_w,
            cuped_rho=rho,
        )
    procedure = ArmPlanningProcedure.standard(
        kind, alpha=case["alpha"], alternative=case["alternative"]
    )
    n_control = case.get("n_control")
    n_treatment = case.get("n_treatment") or n_control
    allocation = case.get("allocation") or n_treatment / (n_control + n_treatment)
    design = PowerDesign(power=case.get("power", 0.8), allocation=allocation)
    try:
        if case["solve"] == "sample_size":
            plan = required_sample_size(case["lift"], baseline, procedure, design)
        elif case["solve"] == "power":
            plan = achieved_power(n_treatment, case["lift"], baseline, procedure, design)
        else:
            plan = minimum_detectable_effect(n_treatment, baseline, procedure, design)
    except CodedError as refusal:
        return dict.fromkeys(("n_control", "n_treatment", "power", "lift")) | {
            "reason": refusal.code
        }
    return {
        "n_control": plan.n_total - plan.n_per_arm,
        "n_treatment": plan.n_per_arm,
        "power": plan.power,
        "lift": plan.mde_relative,
        "reason": plan.mde_unavailable_reason,
    }


IMPL = os.environ.get("IMPL", "new")
run_runtime = {"new": _new_runtime, "old": _old_runtime}[IMPL]
run_planning = {"new": _new_planning, "old": _old_planning}[IMPL]
