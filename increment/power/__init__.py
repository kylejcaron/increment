"""Power analysis: sample-size, achieved-power, and minimum-detectable-effect.

The arm solvers invert the estimator's log-ratio variance with each arm
evaluated at its own mean under the alternative. Mean-like planning assumes
equal absolute effective arm variances; conversion and retention planning use
the Bernoulli variance shape at the implied treatment rate. Where the runtime
routes an unadjusted, unclustered, fixed-horizon conversion or retention
contrast by its counts (``conversion_inference``), planning follows that route:
the rejection probability of the runtime's union of the delta-method decision on dense counts
and the finite-sample binomial risk-ratio decision on the rest, summed over the count lattice.
An enumerated point resolves to absolute error at most ``1e-6`` conditional on the deployed
SciPy/Boost special-function error model; this is not a cross-build floating-point proof.
Where the evaluation budgets leave the enclosure wider, the result states its lower end
(``"lower_bound"``) with both ends in ``power_lower``/``power_upper``; a size or effect
reaches a target only when the lower end does.
Where counts are dense with near certainty and the lattice is too large to
enumerate, ``"asymptotic"`` reports the closed-form model's own point probability.
Segment-pairwise planning deliberately retains its separate baseline-only
approximation.

A valid supplied-effect result can have no admissible or numerically resolved
companion MDE. In that case ``mde_relative`` is ``None`` and
``mde_unavailable_reason`` records why.
Binomial MDE uses a numerical effect tolerance, not a first-representable-float
guarantee, and reports point power evaluated at the returned effect.

Sequential planning is declared through ``ArmPlanningProcedure.standard(
inference=InferenceSpec(kind="asymptotic_mean"))``, the runtime's own
declaration object -- it builds ``GaussianScoreMixture`` internally, tuned
to the runtime's boundary family. Planning evaluates it at each look's
information time, so on unequal arm counts an intermediate look's planned
boundary can differ from the runtime's count-clock boundary.
"""

from increment.estimation.arm_contract import (
    AnalysisAxes,
    ArmPlanningProcedure,
    FamilyPolicy,
    MetricCapabilities,
    PlanningFamilyExpansion,
    RelativeDecisionPolicy,
)
from increment.estimation.decision_types import ContrastDecisionProcedure
from increment.power.core import (
    Baseline,
    PowerDesign,
    PowerResult,
    achieved_power,
    joint_q_power_fixed,
    joint_q_power_random,
    minimum_detectable_effect,
    required_sample_size,
)
from increment.power.curve import PowerCurve, PowerCurvePoint, power_curve
from increment.power.pairwise import (
    segment_pairwise_achieved_power,
    segment_pairwise_minimum_detectable_effect,
    segment_pairwise_required_sample_size,
)
from increment.power.switchback import SwitchbackBaseline, SwitchbackPowerResult
from increment.power.switchback_planning import (
    switchback_achieved_power,
    switchback_minimum_detectable_effect,
    switchback_required_blocks_or_units,
)
from increment.power.switchback_profiles import (
    SwitchbackConversionBaseline,
    SwitchbackProfilePlan,
    SwitchbackTrajectoryBaseline,
    switchback_profile_plan,
)
from increment.power.switchback_schedule import switchback_schedule_refusal_probability
from increment.power.switchback_windows import (
    SwitchbackWindowBaseline,
    SwitchbackWindowPowerResult,
)
from increment.power.unit_cycle import (
    UnitCyclePowerLowerBoundResult,
    unit_cycle_power_lower_bound,
)

__all__ = [
    "SwitchbackBaseline",
    "SwitchbackConversionBaseline",
    "SwitchbackProfilePlan",
    "SwitchbackTrajectoryBaseline",
    "ContrastDecisionProcedure",
    "switchback_profile_plan",
    "switchback_schedule_refusal_probability",
    "SwitchbackPowerResult",
    "SwitchbackWindowBaseline",
    "SwitchbackWindowPowerResult",
    "switchback_achieved_power",
    "switchback_minimum_detectable_effect",
    "switchback_required_blocks_or_units",
    "UnitCyclePowerLowerBoundResult",
    "unit_cycle_power_lower_bound",
    "Baseline",
    "ArmPlanningProcedure",
    "AnalysisAxes",
    "FamilyPolicy",
    "MetricCapabilities",
    "PlanningFamilyExpansion",
    "RelativeDecisionPolicy",
    "PowerDesign",
    "PowerResult",
    "PowerCurvePoint",
    "PowerCurve",
    "power_curve",
    "required_sample_size",
    "achieved_power",
    "minimum_detectable_effect",
    "segment_pairwise_required_sample_size",
    "segment_pairwise_achieved_power",
    "segment_pairwise_minimum_detectable_effect",
    "joint_q_power_fixed",
    "joint_q_power_random",
]
