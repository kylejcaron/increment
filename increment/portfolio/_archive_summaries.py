"""Read a table of per-arm summaries and compute each experiment's record from its row."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from math import sqrt
from numbers import Integral, Real
from typing import TYPE_CHECKING, Literal, cast

from increment import Randomized, from_moments, run
from increment._replication_evidence import capture_record
from increment.errors import MODEL_FIELD_REFUSALS, CodedError, RefusalSpec, refuse
from increment.estimators import moments_from_summaries
from increment.portfolio._archive_frames import FrameRow, check_rows, frame_rows
from increment.synthesis import Member, Replication

if TYPE_CHECKING:
    from narwhals.typing import IntoDataFrame

_SIDES = ("control", "treatment")
_MEANS = ("mean_control", "mean_treatment", "sd_control", "sd_treatment")
_SUCCESSES = ("successes_control", "successes_treatment")
_ASSIGNED = ("assigned_control", "assigned_treatment")
COLUMNS = (
    "experiment_id",
    "metric",
    "n_control",
    "n_treatment",
    *_MEANS,
    *_SUCCESSES,
    *_ASSIGNED,
    "stopped_early",
)
_REQUIRED = ("experiment_id", "n_control", "n_treatment")
# The column each ``moments_from_summaries`` field is read from, before its arm suffix.
_STEMS = {
    "n": "n",
    "mean": "mean",
    "var": "sd",
    "successes": "successes",
    "assignment_counts": "assigned",
}
_ONE_FORM = "mean_* and sd_*, or successes_* for a metric whose values are 0 or 1, not both"
_BOTH_ASSIGNED = "assigned_control and assigned_treatment given together"


@dataclass(frozen=True, slots=True)
class SummaryRow:
    """One experiment's checked row as moments rows, whether it gave assigned counts, and
    whether the experiment was stopped early."""

    moments: tuple[dict[str, object], ...]
    assigned: bool
    stopped_early: bool


@dataclass(frozen=True, slots=True)
class SummaryTable:
    """A table's checked rows by experiment, and its rows that matched no experiment.

    ``other_metrics``: per experiment ID in the set, the metrics of its rows for
    another metric, in table order. ``unmatched``: rows matching no experiment and
    the combined metric.
    """

    rows: dict[str, SummaryRow]
    other_metrics: dict[str, tuple[str, ...]]
    unmatched: int


def read_summaries(
    frame: IntoDataFrame, *, method: str, members: Sequence[Member], duplicate: RefusalSpec
) -> SummaryTable:
    """Check the rows for ``members`` and the combined metric, ignoring every other row.

    All-or-nothing as ``check_rows`` is: the refusal lists every refusing row. A second
    row for one experiment refuses with ``duplicate``.
    """
    rows = frame_rows(frame, method=method, columns=COLUMNS, required=_REQUIRED)
    by_id = {member.experiment_id: member for member in members}
    seen: set[str] = set()
    kept: dict[str, SummaryRow] = {}
    other_metrics: dict[str, dict[str, None]] = {}
    unmatched = 0

    def check(model: str, row: FrameRow, refused: Collection[str]) -> None:
        nonlocal unmatched
        del refused  # a repeat is caught by ``seen``, which also holds refused rows
        experiment_id = row.cells.get("experiment_id")
        member = by_id.get(experiment_id) if isinstance(experiment_id, str) else None
        if member is None:
            unmatched += 1
            return
        # A null metric cell, like an absent column, means the combined metric.
        metric = row.cells.get("metric", member.metric)
        if metric != member.metric:
            unmatched += 1
            other_metrics.setdefault(member.experiment_id, {})[str(metric)] = None
            return
        if member.experiment_id in seen:
            refuse(
                duplicate,
                model=model,
                field="experiment_id",
                kind="summary row for experiment",
                name=member.experiment_id,
                action="remove the repeated row",
            )
        seen.add(member.experiment_id)
        kept[member.experiment_id] = _checked(model, row.cells, member)

    check_rows(method, rows, check, kept="combined")
    return SummaryTable(
        kept, {eid: tuple(metrics) for eid, metrics in other_metrics.items()}, unmatched
    )


def _checked(model: str, cells: Mapping[str, object], member: Member) -> SummaryRow:
    means = [column for column in _MEANS if column in cells]
    successes = [column for column in _SUCCESSES if column in cells]
    if bool(means) == bool(successes):
        field = successes[0] if successes else "mean_control"
        refuse(
            MODEL_FIELD_REFUSALS["model.field.type"],
            model=model,
            field=field,
            value=cells.get(field),
            constraint=_ONE_FORM,
        )
    stopped_early = cells.get("stopped_early", False)
    if not isinstance(stopped_early, bool):
        refuse(
            MODEL_FIELD_REFUSALS["model.field.type"],
            model=model,
            field="stopped_early",
            value=stopped_early,
            constraint="True or False",
        )
    assigned = [column for column in _ASSIGNED if column in cells]
    if len(assigned) == 1:
        (absent,) = set(_ASSIGNED) - set(assigned)
        refuse(
            MODEL_FIELD_REFUSALS["model.field.type"],
            model=model,
            field=absent,
            value=None,
            constraint=_BOTH_ASSIGNED,
        )
    arms = dict(zip(_SIDES, (member.control, member.treatment), strict=True))
    counts = {side: cells.get(f"n_{side}") for side in _SIDES}
    if successes:
        rows = [
            {
                "metric": member.metric,
                "group_id": arm,
                "n": counts[side],
                "successes": cells.get(f"successes_{side}"),
            }
            for side, arm in arms.items()
        ]
        _moments(model, member, rows, "conversion")
        summaries = [_from_successes(row) for row in rows]
    else:
        summaries = [
            {
                "metric": member.metric,
                "group_id": arm,
                "n": counts[side],
                "mean": cells.get(f"mean_{side}"),
                "var": _variance(model, f"sd_{side}", cells.get(f"sd_{side}")),
            }
            for side, arm in arms.items()
        ]
    if assigned:
        assignment = {arm: cells[f"assigned_{side}"] for side, arm in arms.items()}
    elif all(_is_integer(count) for count in counts.values()):
        # Without assigned counts every assigned unit is taken to be analyzed.
        assignment = {arm: counts[side] for side, arm in arms.items()}
    else:
        assignment = None  # the count's own refusal follows
    moments = _moments(model, member, summaries, "mean", assignment)
    if assigned:
        for side in _SIDES:
            # Both are integers once moments_from_summaries accepted them.
            given, analyzed = cast(int, cells[f"assigned_{side}"]), cast(int, counts[side])
            if given < analyzed:
                refuse(
                    MODEL_FIELD_REFUSALS["model.field.range"],
                    model=model,
                    field=f"assigned_{side}",
                    value=given,
                    constraint=f"at least n_{side}, {analyzed}",
                )
    return SummaryRow(tuple(moments), assigned=bool(assigned), stopped_early=stopped_early)


def _is_integer(value: object) -> bool:
    return isinstance(value, Integral) and not isinstance(value, bool)


def _variance(model: str, column: str, sd: object) -> object:
    """The variance of a sample SD; any other value passes on for its own refusal."""
    if not isinstance(sd, Real) or isinstance(sd, bool):
        return sd
    if sd < 0:
        refuse(
            MODEL_FIELD_REFUSALS["model.field.range"],
            model=model,
            field=column,
            value=sd,
            constraint="a standard deviation, at least 0",
        )
    return sd * sd


def _from_successes(row: Mapping[str, object]) -> dict[str, object]:
    """A 0/1 metric's mean and sample variance from its checked count and successes."""
    n, s = row["n"], row["successes"]
    assert isinstance(n, int) and isinstance(s, int)
    # n = 1 passes on with no variance and refuses as a count below two.
    variance = s * (n - s) / (n * (n - 1)) if n > 1 else 0.0
    return {
        "metric": row["metric"],
        "group_id": row["group_id"],
        "n": n,
        "mean": s / n,
        "var": variance,
    }


def _moments(
    model: str,
    member: Member,
    rows: Sequence[Mapping[str, object]],
    kind: Literal["mean", "conversion"],
    assignment: Mapping[str, object] | None = None,
) -> list[dict[str, object]]:
    """``moments_from_summaries`` for one experiment; a refusal names the table's column."""
    try:
        return moments_from_summaries(
            rows,  # ty: ignore[invalid-argument-type] -- its own refusals check each value
            metrics={member.metric: kind},
            control=member.control,
            study_id=member.experiment_id,
            assignment_counts=assignment,  # ty: ignore[invalid-argument-type]
        )
    except CodedError as error:
        side = "control" if error.context.get("group_id") == member.control else "treatment"
        column = f"{_STEMS[str(error.context['field'])]}_{side}"
        context = {**error.context, "field": column}
        raise type(error)(f"{model}.{column}: {error}", code=error.code, context=context) from error


def summary_record(
    member: Member,
    row: SummaryRow,
    scale: Literal["difference", "percent"],
    planned_split: tuple[int, int] | None = None,
) -> Replication:
    """Compute a member's record from its row as a run of the same moments would.

    The design allocates by the registered planned counts when both are set, else by
    ``planned_split`` (control, treatment); without either, assignment is not checked.
    """
    registered = (member.planned_n_control, member.planned_n_treat)
    planned = planned_split if None in registered else registered
    allocation = (
        None
        if planned is None
        else dict(zip((member.control, member.treatment), planned, strict=True))
    )
    design = Randomized(
        control_group=member.control, allocation=allocation, allocation_scheme="independent"
    )
    experiment, reader = from_moments(
        list(row.moments),
        metrics={member.metric: "mean"},
        experiment_id=member.experiment_id,
        design=design,
    )
    with reader:
        result = run(experiment, reader)
    return capture_record(
        member,
        result.envelope,
        scale=scale,
        stopped_early=row.stopped_early,
        relative_variances=_relative_variances(member, row) if scale == "percent" else None,
    )


def _relative_variances(member: Member, row: SummaryRow) -> tuple[float, float] | None:
    """Each group's variance of its mean over its mean squared, from the row's moments;
    None when a group's mean is not positive, which leaves no percent estimate."""
    by_group = {moments["group_id"]: moments for moments in row.moments}
    relative = []
    for group in (member.control, member.treatment):
        moments = by_group[group]
        n, cy1 = cast(int, moments["n"]), cast(float, moments["cy1"])
        mean = cast(float, moments["ref_y"]) + cy1 / n
        if mean <= 0:
            return None
        variance = (cast(float, moments["cy2"]) - cy1 * cy1 / n) / (n - 1)
        relative.append((sqrt(variance / n) / mean) ** 2)
    return relative[0], relative[1]
