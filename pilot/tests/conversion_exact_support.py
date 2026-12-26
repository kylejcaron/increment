"""The adapter of the exact conversion route's saved calls: the plain one, and where it differs.

``cases/generate/conversion_exact_old.py`` records the rows as objects (``rows[i]``), their
p-values beside them, and in some calls the frame as well; both are compared.
"""

import re
from collections.abc import Mapping

from .compare_support import FREE, Outcome, outside
from .plain_support import HARM, OUTSIDE, Plain
from .plain_support import _calls as calls

VIEW = "another view of the same rows"
SKIPPED_CALLS = {
    **calls(
        "unit: planning",
        "combo.planning.from_pilot combo.planning.power_curve directed.planning_delta_decision "
        "plan.baseline.fields plan.baseline.rate plan.basis.asymptotic plan.design.allocation "
        "plan.design.power plan.docs.power_analysis.first_example plan.option.alpha "
        "plan.option.alternative.greater plan.option.alternative.less "
        "plan.option.alternative.two-sided plan.option.conversion_inference plan.option.null_lift "
        "plan.option.role plan.refusal.arm_ceiling plan.refusal.declarations "
        "plan.refusal.replay_bound plan.refusal.tail_level plan.sizes.small plan.solvers.standard "
        "state.planning.repeated_calls",
    ),
    **calls(
        "internal: a function a user no longer reaches",
        "set.construction set.null_p_value set.null_p_value.edges",
    ),
    **calls(
        "today only: a finished row, edited or tested again",
        "state.row.edited_payload state.row.retested state.row.saved_and_restored "
        "directed.retest_notes directed.delta_row_on_another_side "
        "directed.null_past_the_float_margin docs.result_fields.one_sided "
        "combo.family.exploratory_selection directed.exploratory_geometry",
    ),
    **calls("unit: store", "state.store.three_runs"),
    **calls("unit: encouragement", "combo.encouragement.breakout_zero_control"),
    **calls("unit: days", "ingress.backends.panel"),
    **calls("unit: warehouse", "directed.definition_file_option"),
}
AS_OBJECT = {
    "lift": "value",
    "lb": "lb",
    "ub": "ub",
}  # frame column -> field of ``lift``
BOUNDS = {
    "lb": "binomial_set.lower",
    "ub": "binomial_set.upper",
}  # where a row has no lift


_HUGE = "arms past 2**53 units, which no experiment has: no result, where today gives one"
ALLOWED = {
    "counts.beyond_2_53": {r"^result\.(exact_refused_size|past_int64)\.": _HUGE},
    "directed.one_sided_exact_family": {r"\.p_value\[\d+\]": HARM},
    "null.guardrail.decrease": {r"\.p_value\[\d+\]": HARM},
    "null.absolute.score_edges": {r"\.p_value\[\d+\]": HARM},
}


class ConversionExact(Plain):
    name = "conversion_exact"
    rows = re.compile(r"^(.*\.(?:rows|(?:frame|native)(?=\.\$rows)))(?:\.\$rows)?\[(\d+)\]\.(.+)$")
    table = re.compile(r"(rows|frame|native)$")
    skipped, allowed = SKIPPED_CALLS, ALLOWED
    outside = [
        *outside(
            (
                r"\.(stat_sig|excludes_zero)\b",
                True,
                "a row's own test, compared as finding",
            ),
            (r"\.(rows|(frame|native)\.\$rows)\[", False, "other readout column"),
            (r"\.(frame|native)\.\$columns", False, "readout column list"),
            (
                r"\.(table_rows|\w*_frame|frame_converted|zero_control_native)\b",
                True,
                VIEW,
            ),
            (
                r"\.(to_(polars|pandas|pyarrow)|row|printed|bounds|open_side)\b",
                True,
                VIEW,
            ),
            (r"\.binomial_set\.", True, "today only: the exact set as an object"),
        ),
        *OUTSIDE,
    ]

    def expected(self, saved: Mapping, site: str, rows: dict[int, dict]) -> dict[int, dict]:
        """Rows recorded as objects, under the names a frame has."""
        if not site.endswith("rows"):
            return super().expected(saved, site, rows)
        case, frame = site.removesuffix("rows"), {}
        for index, row in rows.items():
            lift = {name: row.get(f"lift.{field}") for name, field in AS_OBJECT.items()}
            if lift["lift"] is None:
                lift |= {name: row.get(field) for name, field in BOUNDS.items()}
            test = {
                name: saved.get(self.beside(case, index, name)) for name in ("stat_sig", "p_value")
            }
            frame[index] = {**row, **lift, **test, "control_group": FREE}
        out = super().expected(saved, site, frame)
        for index, row in out.items():
            if self.beside(case, index, "p_value") not in saved:
                row["p_value"] = FREE
        return out

    @staticmethod
    def beside(case: str, index: int, name: str) -> str:
        """Where a row's own answer is saved, beside the row."""
        return f"{case}{name}[{index}]"

    def objects(self, site: str) -> str:
        return re.sub(r"\w+$", "rows[", site)

    def check_table(
        self, out: Outcome, saved: Mapping, new: Mapping, site: str, rows: Mapping
    ) -> None:
        if site.endswith("rows"):  # once for a case that records its frame too
            super().check_table(out, saved, new, site, rows)


UNIT = ConversionExact()
