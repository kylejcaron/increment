"""Each arm's relative variance is recovered from a saved row, and percent lifts lose
their small-sample bias."""

from __future__ import annotations

import json

import pytest

from increment import Randomized, from_moments, run
from increment.estimation.percent_effects import corrected_log_ratio, relative_variances
from increment.estimators import moments_from_summaries
from increment.result_envelope import AnalysisEnvelope


def _saved_row(n: tuple[int, int], mean: tuple[float, float], var: tuple[float, float]):
    """The unadjusted row a run of these (control, treatment) moments keeps, read back."""
    groups = ("control", "treatment")
    summaries = [
        {"group_id": g, "metric": "m", "n": k, "mean": m, "var": v}
        for g, k, m, v in zip(groups, n, mean, var, strict=True)
    ]
    counts = dict(zip(groups, n, strict=True))
    rows = moments_from_summaries(
        summaries, metrics={"m": "mean"}, control="control", study_id="x", assignment_counts=counts
    )
    design = Randomized(control_group="control", allocation=counts, allocation_scheme="independent")
    experiment, reader = from_moments(rows, metrics={"m": "mean"}, experiment_id="x", design=design)
    with reader:
        envelope = run(experiment, reader).envelope
    saved = AnalysisEnvelope.from_payload(json.loads(json.dumps(envelope.to_payload())))
    (cell,) = (cell for cell in saved.cells if cell.row_kind == "lift_estimate")
    return cell.retained_row()


@pytest.mark.parametrize("lift", [1e-8, 1e-5, 0.3, 0.0])
def test_recovered_relative_variances_match_the_arms(lift):
    n, mean = (1500, 4000), (3.7, 3.7 * (1 + lift))
    # Unequal relative spreads, except at equal means, where only equal ones can be told apart.
    var = (mean[0] ** 2 * 6.25, mean[1] ** 2 * (6.25 if lift == 0 else 16.0))
    row = _saved_row(n, mean, var)
    assert row.lift is not None
    truth = [v / (k * m * m) for k, m, v in zip(n, mean, var, strict=True)]
    got = relative_variances(
        row.abs_se, row.lift.log_se, row.mean_control, row.mean_treat, row.n_control, row.n_treat
    )
    se2 = sum(truth)
    assert [abs(g - t) / se2 for g, t in zip(got, truth, strict=True)] < [1e-6, 1e-6]


def test_correction_moves_a_lift_by_half_the_difference_of_relative_variances():
    assert corrected_log_ratio(0.07, 0.003, 0.003) == 0.07
    # The control arm's larger relative variance pulls its log mean down, lifting the ratio.
    assert corrected_log_ratio(0.07, 0.003, 0.001) == pytest.approx(0.069)
