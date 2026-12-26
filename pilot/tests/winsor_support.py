"""The adapter of winsorization's saved calls: the plain one. ``cap`` and ``floor`` are options of
``incr.mean``, so the calls with fixed values are compared; a percentile cap is not in the new
surface (``API.md``, "What is gone"), and the calls that only have one are left out.
"""

import functools
import types

from .compare_support import outside
from .plain_support import OUTSIDE, Plain
from .plain_support import _calls as calls
from .today_support import Declared

SKIPPED_CALLS = {
    **calls(
        "gone: a percentile cap",
        "guide.metric_types_yaml_percentile guide.result_fields_zero_control "
        "guide.result_fields_live_result option.percentile_levels option.percentile_methods "
        "option.seed_and_stream option.inference_literals option.support option.alpha "
        "path.percentile_explicit_methods path.percentile_positive_below_route "
        "path.percentile_sequential path.percentile_zero_inclusive_analytic_route "
        "path.percentile_zero_inclusive_below_route route.analytic_at_scale "
        "route.bootstrap_pool_sizes route.size_thresholds missing.bootstrap_replicate_failure "
        "missing.bootstrap_tail_unresolved missing.endpoint_unrepresentable missing.rank_endpoints "
        "edge.percentile_numeric edge.cutoff_interpolation refuse.percentile_shape "
        "refuse.percentile_unsupported refuse.columns_and_domains directed.failed_roots_row "
        "directed.rank_arm_size_limit directed.route_tail_boundary "
        "directed.unusable_studentization directed.missing_identity_as_nan combo.mixed_readout "
        "state.edited_rows state.endpoint_models "
        "state.raw_state_validation state.reintervalize_sequence state.saved_row_round_trip",
    ),
    **calls(
        "internal: a function a user no longer reaches",
        "direct.bootstrap_reference direct.estimate_lift_mixed direct.estimate_lift_raw "
        "direct.influence_reference direct.panel_day_moments direct.permutation_test "
        "direct.rank_projection direct.raw_state_from_frame direct.raw_state_from_source "
        "direct.references direct.row_tests",
    ),
    **calls("unit: warehouse", "refuse.definitions_yaml"),
    **calls("unit: planning, and other surfaces that read a cap", "combo.other_surfaces"),
    **calls("source: moments file", "moments.cap_metadata"),
    **calls("unit: encouragement", "directed.encouragement_with_cap"),
    **calls(
        "unit: sequential",
        "guide.variance_reduction_predictable path.fixed_cap_sequential "
        "directed.sequential_cap_continuation directed.sequential_replay_other_cap",
    ),
}


ALLOWED = {
    "path.mixed_cuped_with_caps": {r"panel_windowed": "a covariate works beside a window"},
}


class Winsor(Plain):
    name = "winsor"
    skipped, allowed = SKIPPED_CALLS, ALLOWED
    outside = [
        *outside(
            (
                r"\.raw_(arm|outcomes)_\w+",
                True,
                "internal: the raw state of a percentile cap",
            ),
            (r"\.serialized_\w+", True, "today only: a declaration as a dictionary"),
            (
                r"^result\.estimate_ate\.",
                True,
                "internal: a function a user no longer reaches",
            ),
        ),
        *OUTSIDE,
    ]

    @functools.cached_property
    def script(self) -> types.ModuleType:
        """The script, whose ``refused`` asks whether a declaration alone is accepted."""
        script = super().script
        asks = script.refused
        script.refused = lambda build: asks(lambda: settled(build()))
        script.adjusted_directly = lambda _: {}  # estimate_ate on a source without an experiment
        return script


def settled(built: object) -> object:
    return built.held if isinstance(built, Declared) else built


UNIT = Winsor()
