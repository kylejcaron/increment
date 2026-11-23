"""One three-mean comparison shared across measured frontier ingress routes."""

from increment import AnalysisPlan, MetricSpec, Randomized, from_frame
from increment.semantics.models import Definitions
from tests.analysis_factory import make_binding
from tests.parity_harness import dataset as ds
from tests.parity_harness.cases import (
    Bound,
    ParityCase,
    _export_and_replay,
    _publish_and_adopt,
    _track_connection,
)


def multimetric_frontier_case() -> ParityCase:
    """Add one session to each B unit so the third objective breaks A's dominance."""
    rows = ds.multiplicity_event_rows()
    rows += [
        dict(row)
        for row in rows
        if row["event"] == "session_end" and row["sess"] == 1
        for _ in range(int(row["user_id"].startswith("treatment_b")) + int(row["user_id"][-1]) % 2)
    ]
    plan = AnalysisPlan(secondaries=("revenue", "latency", "sessions"))
    definitions = ds.multiplicity_definitions_dict(plan=plan)
    definitions["metrics"] = [
        *(metric for metric in definitions["metrics"] if metric["type"] == "mean"),
        {
            "name": "sessions",
            "type": "mean",
            "entity": "user_id",
            "fact": "session_end",
            "aggregation": "count",
            "window_days": 1,
        },
    ]
    declared = Definitions.model_validate(definitions)
    design = Randomized(control_group="control", allocation=ds.multiplicity_allocation())
    metrics = [
        MetricSpec(name="revenue", type="mean", missing="zero", preferred_direction="increase"),
        MetricSpec(name="latency", type="mean", missing="zero", preferred_direction="decrease"),
        MetricSpec(name="sessions", type="mean", missing="zero"),
    ]

    def warehouse(*, artifact: bool) -> Bound:
        con = ds.duckdb_connection(rows)
        try:
            bound = make_binding(con, declared, experiment="exp")
        except BaseException:
            con.disconnect()
            raise
        return _publish_and_adopt(con, bound) if artifact else _track_connection(bound, con)

    def frame(*, panel: bool) -> Bound:
        con = ds.duckdb_connection(rows)
        try:
            summary = ds.multiplicity_summary_frame(con)
        finally:
            con.disconnect()
        if panel:
            return from_frame(
                ds.multiplicity_panel_frame(summary),
                shape="panel",
                unit="user_id",
                group="variant",
                date="date",
                design=design,
                metrics=metrics,
                plan=plan,
            )
        return from_frame(
            summary,
            shape="summary",
            unit="user_id",
            group="variant",
            design=design,
            metrics=metrics,
            plan=plan,
        )

    return ParityCase(
        id="multimetric_observed_frontier",
        build={
            "from_definitions": lambda: warehouse(artifact=False),
            "from_unit_day_artifact": lambda: warehouse(artifact=True),
            "from_unit_summary": lambda: frame(panel=False),
            "from_unit_panel": lambda: frame(panel=True),
            "from_moments": lambda: _export_and_replay(frame(panel=False), metrics, plan=plan),
        },
    )
