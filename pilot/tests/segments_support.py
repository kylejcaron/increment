"""The adapter of the segments' saved calls: the plain one, and where this script differs.

``cases/generate/segments_old.py`` records the rows of one reading by segment as objects
(``readout.rows[i]``), their p-values beside them (``readout.reads[i]``), and the frame.
"""

import re

from .compare_support import outside
from .conversion_exact_support import VIEW, ConversionExact
from .plain_support import BY_SEGMENT, CLUSTERS
from .plain_support import _calls as calls

SKIPPED_CALLS = {
    **calls("unit: warehouse", "path.definitions path.unit_day_artifact "),
    **calls("unit: store", "combination.decision_log doc.selected_segments_saved"),
    **calls(
        "internal: a function a user no longer reaches",
        "directed.row_validation directed.estimator_function collection.rows collection.operations",
    ),
    **calls(
        "unit: sequential",
        "directed.registered_allocations state.asymptotic_mean_four_looks state.corrections "
        "state.declarations state.exact_conversion_four_looks state.freeze state.labels state.panel "
        "state.refused_sequences state.two_metrics_three_arms state.warehouse_paths",
    ),
}


_ONE_ROW = "CORE.md: one segment never refuses a call"
_NAMES = "a segment column may have any name: nothing here clashes with it"
_ONE_ARM = "a table with one arm is refused; today gives no rows and no word"
_NOISY = "with several covariates too, no lift over a control mean that is mostly noise"
ALLOWED = {
    "unavailable.family_incomplete": {r"^result\.bh\.run": _ONE_ROW},
    "correction.alpha_tiny": {r"^result\.bh\.run": _ONE_ROW},
    "directed.cuped_lost_arms": {
        r"\.(one_unit_beside_a_live_arm|negative_treatment_mean):sensitivity": _ONE_ROW,
        r"\.bh\.run\.\$raised": _ONE_ROW,
        r"\.negative_control_mean:decision\.bh": BY_SEGMENT,  # and so another selection
    },
    "directed.covariate_fails_in_one_segment": {r"\.bh\.run\.\$raised": _ONE_ROW},
    "refuse.breakout_declarations": {r"^result\.(reserved_\w+|underscore)\.": _NAMES},
    "design.clustered": {r"^result\.(cluster|unit)\.": CLUSTERS},
    "directed.which_refusal_wins": {r"^result\.declarations\.clusters_and_absent\.": CLUSTERS},
    "directed.conversion_mixed_methods": {r"\|GB\|linear\]\.": _NOISY},
    "refuse.columns_and_values": {r"^result\.one_arm_only\.": _ONE_ARM},
}


class Segments(ConversionExact):
    name = "segments"
    rows = re.compile(r"^(.*\.readout\.(?:rows|frame(?=\.\$rows)))(?:\.\$rows)?\[(\d+)\]\.(.+)$")
    table = re.compile(r"readout\.(rows|frame)$")
    skipped, allowed = SKIPPED_CALLS, ALLOWED
    outside = [
        *outside(
            (
                r"\.reads\[\d+\]",
                True,
                "methods of a row, the p-value compared in the row",
            ),
            (r"\.(families|collection|partial|populations)\b", True, VIEW),
            (r"\.(overall|as_cells|to_\w+|result_default|default)\b", True, VIEW),
            (r"\.empty_collection\b", True, "today only: a collection built by hand"),
            (r"\.advisories\b", False, "warnings, compared as notes"),
        ),
        *ConversionExact.outside,
    ]

    @staticmethod
    def beside(case: str, index: int, name: str) -> str:
        return f"{case}reads[{index}].{name}"


UNIT = Segments()
