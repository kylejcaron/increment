"""The adapter of the decision plans' saved calls: the plain one, and where this script differs.

``cases/generate/decisions_old.py`` asks for the same calls in the same words. It records a case
under other names: the rows of ``readout.frame`` without their nulls, the levels of each row
beside them, and the program's verdict on its own.
"""

import re
from collections import defaultdict
from collections.abc import Mapping

from . import compare_support as shared
from . import plain_support as plain
from .days_support import Days


def _calls(reason: str, names: str) -> dict[str, str]:
    return dict.fromkeys(names.split(), reason)


SKIPPED_CALLS = {
    **_calls(
        "internal: a function a user no longer reaches",
        "select.bh select.bh_with_nonrejections select.e_bh",
    ),
    **_calls(
        "today only: a family chosen over finished rows",
        "explore.whole_window explore.q_outside explore.with_segments explore.constructions "
        "explore.one_sided_and_margins explore.unavailable_rows explore.refused_rows "
        "explore.matches_breakout_view directed.exploratory_constructions_refused "
        "directed.exploratory_rows_without_evidence",
    ),
}
SKIPPED_CALLS |= {
    **_calls(
        "unit: store",
        "state.log_three_looks state.memory_and_file_logs state.log_breakout_families "
        "directed.logged_asof_and_registered_families",
    ),
    **_calls(
        "source: moments file",
        "state.moments_stored_plan directed.stored_plan_versions",
    ),
}
_SIDE = "CORE.md: a margin tests for not being worse, also under a one-sided plan"
_ON_MOMENTS = "defects-today.md: from_moments ignores an entry's own method; asked for, it is used"
ALLOWED = {  # the margin's own row, and the secondary selected together with it
    "directed.margins_under_a_one_sided_plan": {
        r"^result\.greater:\w+\.readout\.frame\[(latency|sessions)\|": _SIDE,
        r"^result\.less:\w+\.readout\.frame\[(revenue|sessions)\|": _SIDE,
    },
    "directed.level_by_arms_and_segments": {
        r"\]\.thin -> True": "the note on small days names the days, not the arms"
    },
    "directed.entry_method_on_moments": {
        r"^result\.moments\.readout\.frame\[converted\|": _ON_MOMENTS
    },
}
OUTSIDE = [
    *shared.outside(
        (r"\.(verdicts|families)\b", True, "verdicts per cell, compared as finding"),
        (
            r"\.(family|exclusions)\b",
            True,
            "today only: a family chosen over finished rows",
        ),
        (r"\.result\.\$", True, "another view of the same rows"),
        (r"\.(side_by_side|equal_to_summary)\.", True, "another view of the same rows"),
        (
            r"\.(plan_dump|plan_json|declared_plan|refusal_\w+|\w+_frozen)\b",
            True,
            "today only: a plan as an object",
        ),
        (r"\.levels\[", True, "each row's levels, read for the confidence"),
        (
            r"\.(evidence|binding|registration|compiled)\b",
            True,
            "today only: the compiled plan and its evidence",
        ),
        (r"\.readout(:[\w:]+)?\.frame\.\$columns", False, "readout column list"),
        (r"\.readout(:[\w:]+)?\.frame\.\$rows\[", False, "other readout column"),
    ),
    *plain.OUTSIDE,
]


class Decisions(Days):
    name = "decisions"
    rows = re.compile(r"^(.*\.readout(?::[\w:]+)?(?:\.frame)?)\.\$rows\[(\d+)\]\.(.+)$")
    program = "program"
    outside, skipped, allowed = OUTSIDE, SKIPPED_CALLS, ALLOWED

    def details(self, saved: Mapping, site: str) -> dict[int, dict]:
        """The level of each row's lift, which the script records beside the frame."""
        out: dict[int, dict] = defaultdict(dict)
        start = site.removesuffix("frame") + "levels["
        for key, value in saved.items():
            if key.startswith(start) and key.endswith("].lift_alpha"):
                out[int(key[len(start) :].partition("]")[0])] = {"lift.alpha": value}
        return out


UNIT = Decisions()
