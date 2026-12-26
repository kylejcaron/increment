"""The adapter of the covariates' saved calls: the plain one, which already knows today's methods."""

from .compare_support import outside
from .plain_support import OUTSIDE, Plain
from .plain_support import _calls as calls

NAMES = "today only: a method as an object with a name"
SKIPPED_CALLS = {**calls("unit: planning", "combo.planning_baseline")}


OUTSIDE = [
    *outside(
        (r"\.warnings\[", False, "warnings, compared as notes"),
        (
            r"^result\.(declared|(sensitivity|decision|covariates)_m\w+|.*method_name_integer|.*unadjusted_with_covariates|mixed_duplicate_names|binding_without_source|.*name_\w+|.*name_mismatch)\b",
            True,
            NAMES,
        ),
    ),
    *OUTSIDE,
]


_ROUNDING = "core/reports/cuped.md: a covariate that explains the outcome leaves only rounding"
_ANY_FORM = "today only: which of its two method objects a metric takes"
_BY_TYPE = "API.md: a text column is a category and a number a number, by the column's type"
_FAILS_ALONE = "a gap in a category, or a square past the floats, is its own row's reason"
_TAKEN = "a column with a part of its own is refused as a covariate; today adjusts for it"
_MEASURED = "a covariate that the metric itself measures is refused"
ALLOWED = {
    "refusal.columns": {
        r"^result\.(scalar_(unit_column|text|numeric_text)|mixed_categorical_\w+)\.": _BY_TYPE,
        r"^result\.scalar_(denominator|outcome)_column\.": _MEASURED,
        r"^result\.mixed_group_column\.": _TAKEN,
    },
    "ingress.panel_rules": {
        r"^result\.conversion\.": "a covariate beside a daily table is served",
        r"^result\.text_covariate\.": _BY_TYPE,
    },
    "multi.missing_policy": {r"^result\.categorical:(zero|impute)\.": _FAILS_ALONE},
    "directed.lift_past_float_range": {r"\.\$raised": _FAILS_ALONE},
    "directed.imbalance_statistic_past_float_range": {r"\.\$raised": _FAILS_ALONE},
    "directed.ratio_screens": {r"^result\.both_follow_the_covariate_nearly\.": _ROUNDING},
    "scalar.declaration_forms": {r"^result\.(method_spec|binding)\.": _ANY_FORM},
}


class Cuped(Plain):
    name = "cuped"
    outside, skipped, allowed = OUTSIDE, SKIPPED_CALLS, ALLOWED

    def compared_calls(self) -> list[str]:
        kinds = ("estimator.", "evidence.", "sequence.")
        return [call for call in super().compared_calls() if not call.startswith(kinds)]


UNIT = Cuped()
