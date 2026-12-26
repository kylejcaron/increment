"""The adapter of the days' saved calls: the plain one, over a table with a row per unit and day.

``cases/generate/days_old.py`` records each view of a panel on its own, as a frame and as rows, and
the whole window beside them.
"""

import re
from collections.abc import Mapping

from .compare_support import FREE, number, outside
from .plain_support import OUTSIDE, RULED, Plain
from .plain_support import _calls as calls

SKIPPED_CALLS = {
    **calls("unit: planning", "combo.other_workflows"),
    **calls("today only: a source's own readouts", "directed.source_readout_edges"),
    **calls(
        "unit: warehouse",
        "warehouse.conversion warehouse.conversion_windowed warehouse.horizon warehouse.mean "
        "warehouse.mean_windowed warehouse.moments_parity warehouse.ratio "
        "warehouse.ratio_windowed warehouse.refusals warehouse.retention_bounded "
        "warehouse.retention_unbounded warehouse.several_metrics_one_run "
        "warehouse.stale_and_empty_facts warehouse.triggered",
    ),
    **calls(
        "unit: sequential",
        "state.refused_sequences state.retention_monitoring state.windowed_mean_monitoring",
    ),
}


NO_UNITS = "a day on which a metric has no unit has a row that says so; today it has none"
AT_THE_LEVEL = "an arm's own interval is at the call's level; today always 95%"
_AT_THE_LEVEL = {r"\.value_(lower|upper)\b": AT_THE_LEVEL}
_FAR = "a number of days beyond 100,000 is a date or a time in disguise, and is refused"
_ANY_DAY = "days may be numbers or labels; today only its daily view takes them"
_NAMED = "a metric's column may have any name"
_WHOLE = "a number of days is a whole number, not text and not 3.0"
_BY_SEGMENT = "reports/days.md: a declared Bonferroni applies by day too, and fdr is refused there"
ALLOWED = {
    "edge.day_index_extremes": {
        r"\.asof_values\.": _ANY_DAY,
        r"^result\.(float_days_beyond|near_int64)\w+\.": _FAR,
    },
    "library.other_inputs": {r"\.period_days\.": "pandas periods are refused: .dt.to_timestamp()"},
    "refuse.columns": {
        r"\.exposure_time_of_day\.": "CORE.md: an exposure within a day counts that day",
        r"\.one_arm_only\.": "a table with one arm is refused: every row is a comparison",
        r"\.date_and_string\.": "dates as text beside dates are read as dates",
    },
    "refuse.declarations": {
        r"\.(metric_(named|value_column)|ratio_denominator)_": _NAMED,
        r"\.(retention|windowed)_covariate\.": "a covariate works beside a window or a band",
        r"\.covariate_varies_": "a covariate that varies within a unit is refused, also by day",
    },
    "refuse.unsupported": {
        r"\.(bh|bonferroni)_by_segment\.": _BY_SEGMENT,
        r"\.cuped_metric\.\w+_values": "trend= takes no covariate; today's values leave it out",
    },
    "doc.daily_flags_become_counts": {r"\.conversion\.": "CORE.md: a conversion by day is ever"},
    "option.plan_level_and_side": _AT_THE_LEVEL,
    "directed.lower_is_better": _AT_THE_LEVEL,
    "option.window_days_mean": {r"^result\.('3'|1\.0)\.": _WHOLE},
    "option.threshold_days": {r"^result\.('2'|\(1\.0, 3\.0\)|1\.0)\.": _WHOLE},
}


class Days(Plain):
    """Today hides the counts and values of a day without an estimate; here they are shown."""

    name = "days"
    rows = re.compile(r"^(.*?)\.\$rows\[(\d+)\]\.(.+)$")
    table = re.compile(r"[^.]+(\.frame)?$")
    skipped, allowed = SKIPPED_CALLS, ALLOWED
    outside = [
        *outside(
            (r"\.type$", False, "type name"),
            (r"\.view\.|\.declared_again\b", False, "echo of a view"),
            (r"\.\$columns", False, "readout column list"),
            (r"\.\$rows\[", False, "other readout column"),
            (r"\.(\$rows|rows)$", False, "an empty table, whose days have rows here"),
        ),
        *OUTSIDE,
    ]

    def expected(self, saved: Mapping, site: str, rows: dict[int, dict]) -> dict[int, dict]:
        out = super().expected(saved, site, rows)
        for row in out.values():
            if row["date"] is not None and row["dimension"] is not None and "value" not in row:
                row["role"] = FREE  # by segment today hides the role a metric has
            if row["date"] is not None and row.get(RULED):
                row["thin"] = FREE
            if row["date"] is not None and "value" not in row and row["effect"] is None:
                shown = ("control", "treatment", "n_control", "n_treatment")
                row |= {name: FREE for name in shown if row[name] is None} | {"thin": FREE}
        return out

    def met(self, row: Mapping, new: Mapping) -> Mapping:
        if "value" in row and row["value"] is None and (number(new["value"]) or 0) <= 0:
            return {**row, "value": FREE}  # today hides a value at or below zero
        return super().met(row, new)

    def surplus(self, new: Mapping) -> str | None:
        empty = new.get("reason") in ("no_units", "no_values") or new.get("n") in (
            0,
            None,
        )
        return NO_UNITS if new.get("date") and empty else super().surplus(new)


UNIT = Days()
