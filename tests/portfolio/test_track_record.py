"""A program's track record: what its experiments achieved and what the next one may do."""

import json
import shutil
import statistics
from collections import Counter
from datetime import UTC, datetime, timedelta
from math import fsum, sqrt
from typing import Any

import numpy as np
import polars as pl
import pytest
from scipy import stats

import increment.synthesis as synthesis
from increment import (
    AnalysisPlan,
    CupedCovariate,
    InferenceSpec,
    Method,
    MetricSpec,
    Randomized,
    Winsorization,
    from_frame,
    run,
)
from increment.errors import CodedError, IncrementWarning
from increment.estimation.program_effects import fit_program_effects
from increment.portfolio import (
    ArchivedMetric,
    DeploymentEvent,
    ExperimentArchive,
    ExperimentStop,
    TerminalDecision,
)
from increment.store import ParquetResultsStore

REGISTERED = datetime(2026, 1, 5, tzinfo=UTC)
STOPPED = datetime(2026, 2, 1, tzinfo=UTC)
DEFINITION = "seven-day revenue per assigned account v1"
PROGRAM: dict[str, Any] = {
    "intervention_class": "checkout",
    "intervention": "new checkout",
    "comparator": "current checkout",
    "population": "eligible checkout accounts",
    "observation_window": "first seven days after assignment",
    "randomization_unit": "account",
    "control": "current",
    "treatment": "new",
    "one_fixed_look": True,
    "independent_units": True,
}
RULE: dict[str, Any] = {
    "rule_id": "checkout-ship",
    "rule_version": "1",
    "rule_available_at": REGISTERED,
}
CUPED = Method.cuped(covariates=CupedCovariate(name="pre_revenue", kind="continuous"))
# Units per arm: at the size where the small-group caution stops.
N = 2000
EFFECTS = (0.30, -0.10, 0.50, 0.05, 0.20, -0.25, 0.40, 0.10, 0.00, 0.15, 0.35, -0.05)
# The unequal-group CUPED runs: 100 control and 300 treatment units, and one whose
# smaller group is just large enough to keep CUPED.
UNEQUAL = (100, 300)
LARGE = (synthesis.CUPED_UNEQUAL_MIN_GROUP, 3 * synthesis.CUPED_UNEQUAL_MIN_GROUP)
CAP = 12.0


def _id(index):
    return f"e{index:02d}"


def _units(index, n=N):
    """Each arm's outcomes; spreads differ by experiment, so their standard errors do."""
    spread = 1.0 + index % 3 / 2
    control = [10.0 + (j * 7 % 11) / 3 for j in range(n)]
    effect = EFFECTS[index % len(EFFECTS)]
    treatment = [10.0 + (j * 5 % 13) / 3 * spread + effect for j in range(n)]
    return control, treatment


def _row(index, n=N, **changes):
    control, treatment = _units(index, n)
    row = {"experiment_id": _id(index)}
    for side, values in (("control", control), ("treatment", treatment)):
        row |= {
            f"n_{side}": len(values),
            f"mean_{side}": statistics.fmean(values),
            f"sd_{side}": statistics.stdev(values),
        }
    return row | changes


def _welch(control, treatment):
    """Difference of means, Welch standard error and Welch-Satterthwaite df."""
    parts = [statistics.variance(arm) / len(arm) for arm in (control, treatment)]
    se2 = fsum(parts)
    df = se2**2 / fsum(
        part**2 / (len(arm) - 1) for part, arm in zip(parts, (control, treatment), strict=True)
    )
    return statistics.fmean(treatment) - statistics.fmean(control), sqrt(se2), df


def _plain_average(estimates):
    """Equal-weight mean, sqrt(sum se^2) / K and a Satterthwaite t interval."""
    y, se, df = zip(*estimates, strict=True)
    k = len(y)
    point = fsum(y) / k
    error = sqrt(fsum(s * s for s in se)) / k
    dof = fsum(s * s for s in se) ** 2 / fsum(s**4 / d for s, d in zip(se, df, strict=True))
    half = stats.t.isf(0.025, dof) * error
    return point, point - half, point + half


def _archive(
    tmp_path, ids, *, finite_variance=True, positive_ratio_scale=True, planned=(N, N), rule=False
):
    archive = ExperimentArchive.create(tmp_path / "archive.json")
    metric = ArchivedMetric(
        DEFINITION,
        "USD",
        untransformed=True,
        finite_variance=finite_variance,
        positive_ratio_scale=positive_ratio_scale,
    )
    archive.add_program(
        "checkout-v1", **PROGRAM, metrics={"revenue": metric}, **(RULE if rule else {})
    )
    for eid in ids:
        _register(archive, eid, planned)
    return archive


def _register(archive, eid, planned=(N, N), **changes):
    archive.register(
        eid,
        program="checkout-v1",
        setting=eid,
        independence_group=eid,
        registered_at=REGISTERED,
        planned_control=planned[0],
        planned_treatment=planned[1],
        **changes,
    )


def _rows(indices, **changes):
    return pl.DataFrame([_row(i, **changes) for i in indices])


def _lines(record):
    return {line.experiment_id: line for line in record.experiments}


def _named(record):
    return {caution.code: caution.context for caution in record.cautions}


# Saved runs. Each test copies the store; none writes to the template.
def _frame(eid, control, treatment, pre=None):
    n_c, n_t = len(control), len(treatment)
    # Arms interleave in exposure order, so every look sees both.
    positions = [j / n_c for j in range(n_c)] + [j / n_t for j in range(n_t)]
    exposure = [0] * len(positions)
    for rank, row in enumerate(sorted(range(len(positions)), key=positions.__getitem__)):
        exposure[row] = rank
    return pl.DataFrame(
        {
            "unit": [f"{eid}/{j}" for j in range(n_c + n_t)],
            "arm": ["current"] * n_c + ["new"] * n_t,
            "revenue": [*control, *treatment],
            "pre_revenue": pre if pre is not None else [float(j % 7) for j in range(n_c + n_t)],
            "visits": [1.0 + j % 2 for j in range(n_c + n_t)],
            "exposure": exposure,
        }
    )


def _save(store, eid, control, treatment, *, spec=None, monitored=False, pre=None):
    sequential: dict[str, Any] = (
        {
            "plan": AnalysisPlan(
                primary="revenue", inference=InferenceSpec(kind="asymptotic_mean")
            ),
            "exposure_date": "exposure",
        }
        if monitored
        else {}
    )
    experiment, reader = from_frame(
        _frame(eid, control, treatment, pre),
        shape="summary",
        unit="unit",
        group="arm",
        experiment_id=eid,
        metrics=[spec or MetricSpec(name="revenue", type="mean")],
        design=Randomized(
            control_group="current",
            allocation={"current": len(control), "new": len(treatment)},
            allocation_scheme="independent",
        ),
        **sequential,
    )
    with reader:
        run(experiment, reader, results_store=store)


def _sizes(eid):
    return LARGE if eid == "cuped-large" else UNEQUAL


def _cuped_units(eid):
    """Outcomes tracking a pre-period covariate, in arms of ``_sizes(eid)`` units."""
    control = _sizes(eid)[0]
    rng = np.random.default_rng(sum(map(ord, eid)))
    pre = rng.normal(5.0, 1.0, sum(_sizes(eid)))
    outcome = 3.0 + 0.8 * pre + rng.normal(0.0, 1.0, len(pre))
    outcome[control:] += 0.3
    values = outcome.tolist()
    return values[:control], values[control:], pre.tolist()


# Each CUPED run's sensitivity methods: one also kept its unadjusted estimate, one was
# monitored, and the small and large ones have neither.
CUPED_RUNS: dict[str, tuple[Method, ...]] = {
    "cuped-kept": (Method.unadjusted(),),
    "cuped-monitored": (),
    "cuped-only": (),
    "cuped-large": (),
}
SMALL_CUPED = ("cuped-kept", "cuped-monitored", "cuped-only")


@pytest.fixture(scope="module")
def runs_template(tmp_path_factory):
    root = tmp_path_factory.mktemp("track-record-runs")
    store = ParquetResultsStore(root)
    for index in range(4):
        _save(store, _id(index), *_units(index))
    _save(store, "changed", *_units(4, n=200))
    ratio = MetricSpec(name="revenue", type="ratio", numerator="revenue", denominator="visits")
    _save(store, "ratio", *_units(6, n=200), spec=ratio, monitored=True)
    capped = MetricSpec(name="revenue", type="mean", winsorization=Winsorization(upper_value=CAP))
    _save(store, "capped", *_units(5, n=200), spec=capped)
    # Half the treatment outcomes were lost after assignment.
    lost = [*_units(7, n=200)[1][:100], *[None] * 100]
    with pytest.warns(IncrementWarning):
        _save(
            store,
            "lost-run",
            _units(7, n=200)[0],
            lost,
            spec=MetricSpec(name="revenue", type="mean", missing="skip"),
        )
    for eid, sensitivity in CUPED_RUNS.items():
        control, treatment, pre = _cuped_units(eid)
        spec = MetricSpec(
            name="revenue", type="mean", decision_method=CUPED, sensitivity_methods=sensitivity
        )
        _save(
            store, eid, control, treatment, spec=spec, monitored=eid == "cuped-monitored", pre=pre
        )
    return root


@pytest.fixture
def store(runs_template, tmp_path):
    root = tmp_path / "runs"
    shutil.copytree(runs_template, root)
    return ParquetResultsStore(root)


def _add_run(archive, store, eid):
    (saved,) = store.saved_runs(eid)
    archive.add_run(store, saved)


def _add_cuped(archive, store, eid):
    _register(archive, eid, _sizes(eid), methods={"revenue": CUPED})
    _add_run(archive, store, eid)


@pytest.mark.integration
@pytest.mark.parametrize("source", ["runs", "summary_rows", "both"])
def test_the_three_lines_for_a_known_program(tmp_path, store, source):
    ids = [_id(i) for i in range(4)]
    archive = _archive(tmp_path, ids)
    from_runs = {"runs": ids, "summary_rows": (), "both": ids[:2]}[source]
    for eid in from_runs:
        _add_run(archive, store, eid)
    record = archive.track_record(
        "checkout-v1",
        store=None if source == "summary_rows" else store,
        summaries=None if source == "runs" else _rows(range(4)),
    )

    expected = [_welch(*_units(i)) for i in range(4)]
    average = record.average
    assert (average.n_included, average.n_selected, average.reason) == (4, 4, None)
    assert (average.estimate, average.lower, average.upper) == pytest.approx(
        _plain_average(expected), rel=1e-9
    )
    assert average.measured == average.estimate
    upcoming = fit_program_effects([y for y, _, _ in expected], [s for _, s, _ in expected])
    forecast = upcoming.next_effect()
    nxt = record.next_experiment
    assert (nxt.probability_increase, nxt.lower, nxt.upper) == pytest.approx(
        (forecast.probability_increase, forecast.lower, forecast.upper), rel=1e-6
    )
    assert nxt.reason is None
    assert [(line.status, line.estimate) for line in record.experiments] == [
        ("included", pytest.approx(y, rel=1e-9)) for y, _, _ in expected
    ]
    # No experiment has a decision rule: no decisions are counted, and all are named.
    assert record.decisions.rows == ()
    assert _named(record)["track_record.no_decision_rule"]["experiment_ids"] == tuple(ids)


def _failed_check(tmp_path, store):
    archive = _archive(tmp_path, [*map(_id, range(4)), "failed"])
    row = _row(4, n_treatment=1500) | {"experiment_id": "failed"}
    return archive, None, [row]


def _no_run(tmp_path, store):
    return _archive(tmp_path, [*map(_id, range(4)), "missing"]), None, []


def _units_lost(tmp_path, store):
    archive = _archive(tmp_path, [*map(_id, range(4)), "lost"])
    row = _row(4, assigned_control=N, assigned_treatment=N + 50) | {"experiment_id": "lost"}
    return archive, None, [row]


def _stopped_run_lost_units(tmp_path, store):
    """A run whose outcomes were lost, stopped early: its lost units are not unfinished."""
    archive, store, _ = _with_run("lost-run")(tmp_path, store)
    return archive, store, [_row(7, n=200, stopped_early=True) | {"experiment_id": "lost-run"}]


def _with_run(eid, planned=(200, 200)):
    def build(tmp_path, store):
        archive = _archive(tmp_path, map(_id, range(4)))
        _register(archive, eid, planned)
        _add_run(archive, store, eid)
        return archive, store, []

    return build


def _changed_run(tmp_path, store):
    archive, store, rows = _with_run("changed")(tmp_path, store)
    archive.save()
    path = tmp_path / "archive.json"
    data = json.loads(path.read_text())
    (other,) = store.saved_runs(_id(0))
    data["experiments"]["changed"]["run"]["manifest_hash"] = other.manifest_hash
    path.write_text(json.dumps(data))
    return ExperimentArchive.open(path), store, rows


@pytest.mark.integration
@pytest.mark.parametrize(
    ("problem", "bad", "code"),
    [
        (_failed_check, "failed", "synthesis.assignment_integrity_failed"),
        (_no_run, "missing", "summary_missing"),
        (_units_lost, "lost", "synthesis.incomplete_assigned_outcomes"),
        (_stopped_run_lost_units, "lost-run", "synthesis.incomplete_assigned_outcomes"),
        (_with_run("ratio"), "ratio", "synthesis.unsupported_evidence"),
        (_changed_run, "changed", "portfolio.corpus.run_mismatch"),
    ],
    ids=[
        "failed_check",
        "no_run",
        "units_lost",
        "stopped_run_units_lost",
        "monitored_ratio",
        "changed_run",
    ],
)
def test_one_bad_experiment_is_left_out_and_named(tmp_path, store, problem, bad, code):
    archive, store, rows = problem(tmp_path, store)
    table = pl.DataFrame([_row(i) for i in range(4)] + rows)
    record = archive.track_record("checkout-v1", store=store, summaries=table)
    good = [_id(i) for i in range(4)]
    others = archive.track_record(
        "checkout-v1",
        store=store,
        summaries=table,
        experiments=good,
        inclusion_rule="the experiments without a known problem",
    )

    assert (record.average.n_included, record.average.n_selected) == (4, 5)
    assert record.average.estimate == others.average.estimate
    assert (record.average.lower, record.average.upper) == (
        others.average.lower,
        others.average.upper,
    )
    assert record.next_experiment == others.next_experiment
    line = _lines(record)[bad]
    assert (line.status, line.estimate, line.se) == ("left_out", None, None)
    assert line.reason is not None
    assert line.reason.code == code


@pytest.mark.integration
@pytest.mark.parametrize("uncapped", [1, 2], ids=["tie", "majority"])
def test_an_experiment_capped_unlike_most_is_left_out(tmp_path, store, uncapped):
    archive, store, _ = _with_run("capped")(tmp_path, store)
    # The registered experiments without a row have no estimate and do not count.
    summaries = _rows(range(uncapped))
    if uncapped == 1:
        with pytest.raises(CodedError) as excinfo:
            archive.track_record("checkout-v1", store=store, summaries=summaries)
        assert excinfo.value.code == "synthesis.target_mismatch"
        caps = excinfo.value.context["caps"]
        assert isinstance(caps, tuple) and ("capped", None, CAP) in caps
        return

    record = archive.track_record("checkout-v1", store=store, summaries=summaries)

    assert record.average.n_included == 2
    line = _lines(record)["capped"]
    assert line.status == "left_out" and line.reason is not None
    assert line.reason.code == "track_record.different_cap"
    context = line.reason.context
    assert (context["caps"], context["caps_used"]) == ((None, CAP), (None, None))


@pytest.mark.integration
@pytest.mark.parametrize(
    ("trait", "code"),
    [
        ("not_checked", "synthesis.assignment_not_checked"),
        ("small_group", "track_record.small_group"),
        ("cuped_unequal", "track_record.cuped_unequal_groups"),
        ("recorded_stop", "track_record.recorded_stop"),
        ("unmeasured_units", "synthesis.unfinished_units"),
    ],
)
def test_unproven_experiments_are_included_with_a_caution(tmp_path, store, trait, code):
    good = [_id(i) for i in range(4)]
    archive = _archive(tmp_path, good)
    rows = [_row(i) for i in range(4)]
    if trait == "not_checked":
        _register(archive, "trait", (None, None))
        rows.append(_row(4) | {"experiment_id": "trait"})
    elif trait == "small_group":
        _register(archive, "trait", (N - 1, N - 1))
        rows.append(_row(4, n=N - 1) | {"experiment_id": "trait"})
    elif trait == "cuped_unequal":
        _add_cuped(archive, store, "cuped-large")
    elif trait == "recorded_stop":
        _register(archive, "trait")
        rows.append(_row(4) | {"experiment_id": "trait"})
        stop = ExperimentStop(occurred_at=STOPPED, available_at=STOPPED, reason="pricing incident")
        archive.record("trait", stop)
    else:
        # Stopped early, before ten assigned units per arm were measured.
        _register(archive, "trait")
        unmeasured = {"assigned_control": N + 10, "assigned_treatment": N + 10}
        rows.append(_row(4, stopped_early=True, **unmeasured) | {"experiment_id": "trait"})
    named = "cuped-large" if trait == "cuped_unequal" else "trait"

    record = archive.track_record("checkout-v1", store=store, summaries=pl.DataFrame(rows))

    assert (record.average.n_included, record.average.n_selected) == (5, 5)
    assert record.average.estimate is not None and record.next_experiment.lower is not None
    line = _lines(record)[named]
    assert line.status == "included" and code in line.cautions
    context = _named(record)[code]
    if code == "synthesis.unfinished_units":
        assert [item["experiment_id"] for item in context["experiments"]] == [named]
    else:
        assert context["experiment_ids"] == (named,)
    assert not any(code in _lines(record)[eid].cautions for eid in good)


def test_unequal_cuped_is_kept_with_enough_units_and_few_such_tests():
    least, load = synthesis.CUPED_UNEQUAL_MIN_GROUP, synthesis.CUPED_UNEQUAL_LOAD
    kept = synthesis.unequal_cuped_kept
    assert kept({"enough": least, "short": least - 1, "uncounted": None}, 3) == {"enough"}
    # Every one of k experiments such a test: m * m <= load * k keeps them up to k = load.
    at_limit = {f"e{i}": least for i in range(load)}
    assert kept(at_limit, load) == set(at_limit)
    assert kept(at_limit | {"one more": least}, load + 1) == frozenset()


@pytest.mark.integration
@pytest.mark.parametrize("enough_units", [True, False], ids=["kept", "replaced"])
def test_unequal_cuped_without_enough_units_uses_the_unadjusted_estimate(
    tmp_path, store, enough_units
):
    good = [_id(i) for i in range(4)]
    archive = _archive(tmp_path, good)
    for eid in ("cuped-large",) if enough_units else SMALL_CUPED:
        _add_cuped(archive, store, eid)
    table = _rows(range(4))

    record = archive.track_record("checkout-v1", store=store, summaries=table)
    combined = archive.combine("checkout-v1", store=store, summaries=table, scale="difference")

    lines = _lines(record)
    cuped = {r.member.experiment_id: r.y for r in combined.records if r.member.method is not None}
    if enough_units:
        assert record.average.n_included == 5
        assert lines["cuped-large"].estimate == cuped["cuped-large"]
        assert "track_record.cuped_unequal_groups" in lines["cuped-large"].cautions
        return
    # Smaller groups of 100 units are too few to keep CUPED.
    assert (record.average.n_included, record.average.n_selected) == (6, 7)
    for eid in ("cuped-kept", "cuped-monitored"):
        control, treatment, _ = _cuped_units(eid)
        assert lines[eid].estimate == pytest.approx(_welch(control, treatment)[0], rel=1e-9)
        assert lines[eid].estimate != pytest.approx(cuped[eid], rel=1e-6)
        assert "track_record.cuped_unadjusted" in lines[eid].cautions
    left_out = lines["cuped-only"]
    assert left_out.status == "left_out" and left_out.reason is not None
    assert left_out.reason.code == "track_record.no_unadjusted_estimate"
    estimates = [_welch(*_units(i)) for i in range(4)]
    estimates += [_welch(*_cuped_units(eid)[:2]) for eid in ("cuped-kept", "cuped-monitored")]
    order = ["cuped-kept", "cuped-monitored", *good]
    assert [line.experiment_id for line in record.experiments if line.status == "included"] == order
    assert (record.average.estimate, record.average.lower, record.average.upper) == pytest.approx(
        _plain_average(estimates), rel=1e-9
    )


@pytest.mark.parametrize(("k", "corrected"), [(9, False), (10, True)])
def test_only_monitored_tests_are_corrected_in_the_average(tmp_path, k, corrected):
    ids = [_id(i) for i in range(k)]
    archive = _archive(tmp_path, ids)
    monitored = [i % 3 == 0 for i in range(k)]
    table = pl.DataFrame(
        [_row(i, stopped_early=flag) for i, flag in zip(range(k), monitored, strict=True)]
    )

    record = archive.track_record("checkout-v1", summaries=table)

    expected = [_welch(*_units(i)) for i in range(k)]
    plain = _plain_average(expected)
    average = record.average
    assert average.measured == pytest.approx(plain[0], rel=1e-9)
    named = _named(record)
    assert named["synthesis.monitored"]["experiment_ids"] == tuple(
        eid for eid, flag in zip(ids, monitored, strict=True) if flag
    )
    if not corrected:
        assert (average.estimate, average.lower, average.upper) == pytest.approx(plain, rel=1e-9)
        assert "track_record.average_corrected" not in named
        return
    y, se = [e[0] for e in expected], [e[1] for e in expected]
    flags = np.array(monitored, dtype=float)
    part = fit_program_effects(y, se)._weighted_average(flags / k)
    point = fsum(v for v, flag in zip(y, monitored, strict=True) if not flag) / k + part.estimate
    variance = fsum(s * s for s, flag in zip(se, monitored, strict=True) if not flag) / k**2
    error = sqrt(variance + part.sd**2)
    half = stats.norm.isf(0.025) * error
    assert (average.estimate, average.lower, average.upper) == pytest.approx(
        (point, point - half, point + half), rel=1e-9
    )
    assert (
        named["track_record.average_corrected"]["experiment_ids"]
        == named["synthesis.monitored"]["experiment_ids"]
    )


def test_without_a_rule_a_no_launch_confirmation_of_any_age_is_the_latest_launch_fact(tmp_path):
    archive = _archive(tmp_path, [_id(i) for i in range(4)])
    confirmed = REGISTERED + timedelta(days=3)
    no_launch = DeploymentEvent(occurred_at=confirmed, available_at=confirmed, launched=False)
    archive.record(_id(0), no_launch)
    table = _rows(range(4))

    def launch(as_of):
        record = archive.track_record("checkout-v1", summaries=table, as_of=as_of)
        line = _lines(record)[_id(0)]
        return line.launch, line.launch_date

    assert launch(confirmed + timedelta(days=6)) == ("unknown", confirmed)
    assert launch(confirmed) == ("not_launched", confirmed)
    assert launch(confirmed - timedelta(days=1)) == ("unknown", None)


# m monitored in k are named past m * m = load * k: with k = load + 2, at m = load + 1.
@pytest.mark.parametrize(
    ("monitored", "named"),
    [(synthesis.MANY_MONITORED_LOAD, False), (synthesis.MANY_MONITORED_LOAD + 1, True)],
)
def test_many_monitored_experiments_are_named(tmp_path, monitored, named):
    k = synthesis.MANY_MONITORED_LOAD + 2
    archive = _archive(tmp_path, [_id(i) for i in range(k)])
    table = pl.DataFrame([_row(i, stopped_early=i < monitored) for i in range(k)])

    record = archive.track_record("checkout-v1", summaries=table)

    caution = _named(record).get("track_record.many_monitored")
    assert caution == ({"monitored": monitored, "experiments": k} if named else None)


@pytest.mark.parametrize(
    ("declaration", "assumed", "refused"),
    [
        (
            "finite_variance",
            "track_record.finite_variance_assumed",
            "track_record.infinite_variance",
        ),
        (
            "positive_ratio_scale",
            "track_record.positive_ratio_scale_assumed",
            "track_record.not_positive_ratio_scale",
        ),
    ],
)
@pytest.mark.parametrize("declared", [None, False])
def test_an_unstated_metric_assumption_is_named_and_a_denied_one_makes_both_lines_unavailable(
    tmp_path, declaration, assumed, refused, declared
):
    ids = [_id(i) for i in range(4)]
    archive = _archive(tmp_path, ids, **{declaration: declared})
    # Whether the metric is on a ratio scale matters for percent changes only.
    scale = "percent" if declaration == "positive_ratio_scale" else "difference"
    record = archive.track_record("checkout-v1", summaries=_rows(range(4)), scale=scale)
    named = _named(record)
    if declared is None:
        assert record.average.estimate is not None and record.next_experiment.lower is not None
        assert named[assumed] == {"metric": "revenue"}
        return
    assert assumed not in named
    for line in (record.average, record.next_experiment):
        assert line.reason is not None and line.reason.code == refused
    average, nxt = record.average, record.next_experiment
    assert (average.estimate, average.lower, average.upper, average.measured) == (None,) * 4
    assert (nxt.probability_increase, nxt.lower, nxt.upper) == (None,) * 3
    # The experiments keep their own estimates.
    assert all(line.estimate is not None for line in record.experiments)


@pytest.mark.parametrize("k", [0, 1, 2, 9, 10])
def test_few_experiments(tmp_path, k):
    archive = _archive(tmp_path, [_id(i) for i in range(k)])
    table = _rows(range(k)) if k else pl.DataFrame([_row(0)])
    record = archive.track_record("checkout-v1", summaries=table)
    named = _named(record)
    average, nxt = record.average, record.next_experiment
    if k < 2:
        for line in (average, nxt):
            assert line.reason is not None and line.reason.code == "track_record.too_few"
            assert line.reason.context["experiments"] == k
        assert (average.estimate, nxt.probability_increase) == (None, None)
        return
    assert average.reason is None and nxt.reason is None
    if k < 10:
        assert named["track_record.few_experiments"]["experiments"] == k
    else:
        assert "track_record.few_experiments" not in named


def test_no_decision_rule_still_gives_the_average_and_names_them(tmp_path):
    ids = [_id(i) for i in range(4)]
    archive = _archive(tmp_path, ids[1:])
    _register(archive, ids[0], **RULE)
    decided = datetime(2026, 2, 1, tzinfo=UTC)
    archive.record(
        ids[0],
        TerminalDecision(
            outcome="win",
            occurred_at=decided,
            available_at=decided,
            rule_id="checkout-ship",
            rule_version="1",
        ),
    )

    record = archive.track_record("checkout-v1", summaries=_rows(range(4)))

    assert record.average.n_included == 4 and record.average.estimate is not None
    decisions = record.decisions
    assert [row.experiment_id for row in decisions.rows] == ids[:1]
    assert (decisions.n_win, decisions.completed_win_fraction) == (1, 1.0)
    assert _named(record)["track_record.no_decision_rule"]["experiment_ids"] == tuple(ids[1:])


class _Counting:
    """A store that counts how often each run is opened."""

    def __init__(self, store):
        self._store, self.opened = store, Counter()

    def open_run(self, experiment_id, analysis_spec_hash, run_id=None):
        self.opened[run_id] += 1
        return self._store.open_run(experiment_id, analysis_spec_hash, run_id)


@pytest.mark.integration
def test_each_run_is_opened_once(tmp_path, store):
    ids = [_id(i) for i in range(4)]
    archive = _archive(tmp_path, ids, rule=True)
    for eid in ids:
        _add_run(archive, store, eid)
    _add_cuped(archive, store, "cuped-monitored")
    counting: Any = _Counting(store)

    record = archive.track_record("checkout-v1", store=counting)

    assert record.average.n_included == 5
    assert len(record.decisions.rows) == 5
    assert sorted(counting.opened.values()) == [1] * 5


# Percent changes. Each row's groups have 50 units; the treatment group's spread and lift
# grow together, so the log ratio's extra variance is positive.
def _percent_row(index, n=50, *, spread_control=3.0, spread=None, lift=None):
    mean_treatment = 10.0 * (1 + 0.05 * index if lift is None else lift)
    return {
        "experiment_id": _id(index),
        "n_control": n,
        "mean_control": 10.0,
        "sd_control": spread_control,
        "n_treatment": n,
        "mean_treatment": mean_treatment,
        "sd_treatment": 3.0 + index if spread is None else spread,
    }


def _percent_terms(rows):
    """Each row's log ratio, relative variances (q_c, q_t) and corrected log ratio."""
    terms = []
    for row in rows:
        means = row["mean_control"], row["mean_treatment"]
        q = tuple(
            row[f"sd_{side}"] ** 2 / (row[f"n_{side}"] * mean**2)
            for side, mean in zip(("control", "treatment"), means, strict=True)
        )
        y = np.log(means[1] / means[0])
        terms.append((float(y), q, float(y - (q[0] - q[1]) / 2)))
    return terms


def _percent_average(rows):
    """Average of corrected lifts, its widened standard error, its leftover bias ratio,
    the excess variance and the t critical value of the experiments' Welch degrees of
    freedom combined as in ``_plain_average``."""
    terms = _percent_terms(rows)
    k = len(terms)
    corrected = [c for _, _, c in terms]
    q_c, q_t = [q[0] for _, q, _ in terms], [q[1] for _, q, _ in terms]
    df = [
        (c + t) ** 2 / (c * c / (row["n_control"] - 1) + t * t / (row["n_treatment"] - 1))
        for c, t, row in zip(q_c, q_t, rows, strict=True)
    ]
    se2 = [c + t for c, t in zip(q_c, q_t, strict=True)]
    dof = fsum(se2) ** 2 / fsum(s * s / d for s, d in zip(se2, df, strict=True))
    excess = 2 * statistics.covariance(
        corrected, [t - c for c, t in zip(q_c, q_t, strict=True)]
    ) + 1.5 * statistics.fmean(c * c + t * t for c, t in zip(q_c, q_t, strict=True))
    se = sqrt(fsum(c + t for c, t in zip(q_c, q_t, strict=True)) / k**2 + max(0.0, excess) / k)
    leftover = -2 / 3 * statistics.covariance(
        corrected, [c + t for c, t in zip(q_c, q_t, strict=True)]
    ) + 7 / 12 * statistics.fmean(c * c - t * t for c, t in zip(q_c, q_t, strict=True))
    return fsum(corrected) / k, se, abs(leftover) / se, excess, stats.t.isf(0.025, dof)


def test_a_percent_record_averages_corrected_lifts_with_a_widened_range(tmp_path):
    ids = [_id(i) for i in range(6)]
    archive = _archive(tmp_path, ids)
    _launch(archive, ids[0])
    rows = [_percent_row(i) for i in range(6)]

    record = archive.track_record("checkout-v1", summaries=pl.DataFrame(rows), scale="percent")

    terms = _percent_terms(rows)
    point, se, ratio, excess, critical = _percent_average(rows)
    assert excess > 0 and ratio <= 0.05
    half = critical * se
    average = record.average
    assert (average.estimate, average.lower, average.upper, average.measured) == pytest.approx(
        (point, point - half, point + half, point), rel=1e-9
    )
    # Each experiment keeps its own estimate; the lines use the corrected ones.
    assert [line.estimate for line in record.experiments] == pytest.approx(
        [y for y, _, _ in terms], rel=1e-9
    )
    named = _named(record)
    assert named["track_record.percent_corrected"]["experiment_ids"] == tuple(ids)
    assert "synthesis.percent_skew" not in named
    fit = fit_program_effects(
        [c for _, _, c in terms], [sqrt(q[0] + q[1]) for _, q, _ in terms]
    ).next_effect()
    upcoming = record.next_experiment
    assert (upcoming.probability_increase, upcoming.lower, upcoming.upper) == pytest.approx(
        (fit.probability_increase, fit.lower, fit.upper), rel=1e-6
    )
    with pytest.raises(CodedError) as excinfo:
        record.shipped_impact(_exposure({ids[0]: 1000}))
    assert excinfo.value.code == "model.field.literal"
    assert excinfo.value.context["value"] == "percent"


def test_a_percent_average_with_too_much_leftover_bias_keeps_its_point_only(tmp_path):
    ids = [_id(i) for i in range(10)]
    archive = _archive(tmp_path, ids)
    # Every other experiment has a far noisier control group and a large lift.
    rows = [
        _percent_row(i, n=20, spread_control=20.0, spread=1.0, lift=np.e)
        if i % 2 == 0
        else _percent_row(i, n=20, spread_control=0.5, spread=0.5, lift=1.0)
        for i in range(10)
    ]

    record = archive.track_record("checkout-v1", summaries=pl.DataFrame(rows), scale="percent")

    point, _, ratio, _, _ = _percent_average(rows)
    assert ratio > 0.15
    average = record.average
    assert (average.estimate, average.measured) == pytest.approx((point, point), rel=1e-9)
    assert (average.lower, average.upper) == (None, None)
    assert average.reason is not None and average.reason.context["reason"] == (
        "percent_skew_too_large"
    )
    assert average.reason.context["leftover_bias"] == pytest.approx(ratio, rel=1e-9)
    # The next-experiment range has no such limit.
    assert record.next_experiment.reason is None and record.next_experiment.lower is not None


@pytest.mark.integration
def test_on_the_percent_scale_unequal_cuped_uses_its_unadjusted_lift(tmp_path, store):
    good = [_id(i) for i in range(4)]
    archive = _archive(tmp_path, good)
    for eid in (*SMALL_CUPED, "cuped-large"):
        _add_cuped(archive, store, eid)
    table = _rows(range(4))

    record = archive.track_record("checkout-v1", store=store, summaries=table, scale="percent")

    lines = _lines(record)
    # Kept on the difference scale, but not here: its run has no unadjusted estimate.
    for eid in ("cuped-only", "cuped-large"):
        assert lines[eid].reason is not None
        assert lines[eid].reason.code == "track_record.no_unadjusted_estimate"
    replaced = ("cuped-kept", "cuped-monitored")
    groups = [_cuped_units(eid)[:2] for eid in replaced] + [_units(i) for i in range(4)]
    corrected = []
    for control, treatment in groups:
        means = statistics.fmean(control), statistics.fmean(treatment)
        q = [
            statistics.variance(arm) / (len(arm) * m * m)
            for arm, m in zip((control, treatment), means, strict=True)
        ]
        corrected.append(np.log(means[1] / means[0]) - (q[0] - q[1]) / 2)
    for eid, (control, treatment) in zip(replaced, groups[:2], strict=True):
        own = np.log(statistics.fmean(treatment) / statistics.fmean(control))
        assert lines[eid].estimate == pytest.approx(own, rel=1e-9)
        assert "track_record.cuped_unadjusted" in lines[eid].cautions
    assert record.average.n_included == 6
    assert record.average.estimate == pytest.approx(fsum(corrected) / 6, rel=1e-9)


def test_summary_rows_read_at_a_past_date_are_named_as_undated(tmp_path):
    ids = [_id(0), _id(1)]
    archive = _archive(tmp_path, ids)
    now = archive.track_record("checkout-v1", summaries=_rows(range(2)))
    assert "track_record.summary_row_undated" not in _named(now)
    then = datetime(2026, 3, 1, tzinfo=UTC)
    past = archive.track_record("checkout-v1", summaries=_rows(range(2)), as_of=then)
    assert past.as_of == then
    assert _named(past)["track_record.summary_row_undated"]["experiment_ids"] == tuple(ids)
    with pytest.raises(CodedError) as excinfo:
        archive.track_record("checkout-v1", summaries=_rows(range(2)), as_of=datetime(2026, 3, 1))
    assert excinfo.value.code == "portfolio.event.invalid_chronology"


# Shipped impact.
LAUNCHED = datetime(2026, 2, 10, tzinfo=UTC)
AS_OF = datetime(2026, 3, 1, tzinfo=UTC)


def _launch(archive, eid, at=LAUNCHED, *, launched=True):
    archive.record(eid, DeploymentEvent(occurred_at=at, available_at=at, launched=launched))


def _exposure(units):
    return pl.DataFrame(
        {"experiment_id": list(units), "units": list(units.values())},
        schema={"experiment_id": pl.String, "units": pl.Float64},
    )


def _expected_total(record, units):
    """``weighted_total`` of a model fitted to the record's included experiments, in order."""
    included = [line for line in record.experiments if line.status == "included"]
    fit = fit_program_effects([line.estimate for line in included], [line.se for line in included])
    total = fit.weighted_total([units.get(line.experiment_id, 0) for line in included])
    corrected = dict(zip((line.experiment_id for line in included), total.effects, strict=True))
    return total, corrected, {line.experiment_id: line.estimate for line in included}


def _shipped_rows(impact):
    return {
        row.experiment_id: (row.status, row.units, None if row.reason is None else row.reason.code)
        for row in impact.rows
    }


def test_the_total_weights_the_model_of_every_included_experiment_by_units(tmp_path):
    ids = [_id(i) for i in range(10)]
    archive = _archive(tmp_path, ids)
    for eid in (ids[0], ids[2]):
        _launch(archive, eid)
    record = archive.track_record("checkout-v1", summaries=_rows(range(10)))
    units = {ids[0]: 1000, ids[1]: 0, ids[2]: 2500, ids[5]: 400}

    # A column the total does not use is ignored.
    impact = record.shipped_impact(_exposure(units).with_columns(team=pl.lit("checkout")))

    expected, corrected, measured = _expected_total(record, units)
    assert expected.lower > 0
    assert (impact.total, impact.lower, impact.upper) == pytest.approx(
        (expected.total, expected.lower, expected.upper), rel=1e-12
    )
    # A warehouse SUM arrives as a decimal.
    decimals = _exposure(units).with_columns(pl.col("units").cast(pl.Decimal(38, 0)))
    assert record.shipped_impact(decimals).total == impact.total
    assert impact.unadjusted_total == pytest.approx(
        fsum(n * measured[eid] for eid, n in units.items()), rel=1e-12
    )
    assert [
        (row.experiment_id, row.status, row.units, row.measured, row.corrected)
        for row in impact.rows
    ] == [
        (eid, "counted", units[eid], measured[eid], pytest.approx(corrected[eid], rel=1e-12))
        for eid in ids
        if eid in units
    ]
    # One observation window per unit, named.
    assert (impact.unit, impact.window) == ("account", PROGRAM["observation_window"])
    assert "account" in impact.label and PROGRAM["observation_window"] in impact.label
    assert {caution.code: caution.context for caution in impact.cautions} == {
        "shipped_impact.launch_from_exposure": {"experiment_ids": (ids[1], ids[5])}
    }


def test_launch_facts_and_listed_ids_decide_what_counts(tmp_path):
    ids = [_id(i) for i in range(6)]
    archive = _archive(tmp_path, ids)
    for eid in (ids[0], ids[2], ids[5]):
        _launch(archive, eid)
    # An old confirmation that it was not launched.
    _launch(archive, ids[1], REGISTERED + timedelta(days=3), launched=False)
    archive.register(
        "late",
        program="checkout-v1",
        setting="late",
        independence_group="late",
        registered_at=AS_OF + timedelta(days=1),
    )
    record = archive.track_record("checkout-v1", summaries=_rows([0, 1, 2, 4, 5]), as_of=AS_OF)
    units = {
        ids[0]: 1000,
        ids[1]: 500,
        ids[3]: 700,
        ids[4]: 300,
        ids[5]: None,
        "late": 50,
        "elsewhere": 80,
    }

    impact = record.shipped_impact(_exposure(units))

    assert _shipped_rows(impact) == {
        ids[0]: ("counted", 1000, None),
        ids[1]: ("left_out", 500, "shipped_impact.not_launched"),
        ids[2]: ("left_out", None, "shipped_impact.not_in_exposure"),
        ids[3]: ("left_out", 700, "summary_missing"),
        ids[4]: ("counted", 300, None),
        ids[5]: ("left_out", None, "shipped_impact.units_missing"),
    }
    expected, _, _ = _expected_total(record, {ids[0]: 1000, ids[4]: 300})
    assert (impact.total, impact.lower, impact.upper) == pytest.approx(
        (expected.total, expected.lower, expected.upper), rel=1e-12
    )
    named = {caution.code: caution.context for caution in impact.cautions}
    assert named["shipped_impact.launch_from_exposure"] == {"experiment_ids": (ids[4],)}
    assert named["shipped_impact.launches_not_in_exposure"] == {
        "launches": 1,
        "experiment_ids": (ids[2],),
    }
    assert named["shipped_impact.not_in_record"] == {"experiment_ids": ("late", "elsewhere")}
    assert named["track_record.few_experiments"] == {"experiments": 5}
    # None has a decision rule, and they count all the same.
    assert "track_record.no_decision_rule" in _named(record)


@pytest.mark.parametrize("as_of", [None, AS_OF])
def test_a_launch_recorded_after_the_record_changes_nothing(tmp_path, as_of):
    ids = [_id(i) for i in range(4)]
    archive = _archive(tmp_path, ids)
    table = _exposure({ids[0]: 1000, ids[1]: 2000})
    record = archive.track_record("checkout-v1", summaries=_rows(range(4)), as_of=as_of)
    before = record.shipped_impact(table)
    assert before.total is not None

    later = datetime.now(UTC)
    _launch(archive, ids[0], later, launched=False)
    _launch(archive, ids[1], later)

    assert record.shipped_impact(table) == before
    taken_now = archive.track_record("checkout-v1", summaries=_rows(range(4)))
    assert taken_now.shipped_impact(table) != before


def test_bad_exposure_rows_refuse_together_and_a_table_of_other_ids_refuses(tmp_path):
    ids = [_id(i) for i in range(4)]
    archive = _archive(tmp_path, ids)
    record = archive.track_record("checkout-v1", summaries=_rows(range(4)))
    table = pl.DataFrame(
        {
            "experiment_id": [ids[0], ids[0], ids[1], ids[2], "elsewhere"],
            "units": [100.0, 200.0, -5.0, float("inf"), 10.0],
        }
    )

    with pytest.raises(CodedError) as excinfo:
        record.shipped_impact(table)

    assert excinfo.value.code == "portfolio.archive.duplicate_entry"
    refused: Any = excinfo.value.context["rows"]
    assert [(row["position"], row["code"]) for row in refused] == [
        (1, "portfolio.archive.duplicate_entry"),
        (2, "model.field.range"),
        (3, "model.field.range"),
    ]
    with pytest.raises(CodedError) as excinfo:
        record.shipped_impact(_exposure({"elsewhere": 10, "other": 20}))
    assert excinfo.value.code == "portfolio.archive.missing_entry"


@pytest.mark.parametrize("case", ["empty_table", "no_usable_row", "one_experiment"])
def test_without_units_or_a_fit_the_total_is_unavailable_and_rows_are_kept(tmp_path, case):
    k = 1 if case == "one_experiment" else 4
    ids = [_id(i) for i in range(k)]
    archive = _archive(tmp_path, ids)
    record = archive.track_record("checkout-v1", summaries=_rows(range(k)))
    units = {
        "empty_table": {},
        "no_usable_row": {ids[0]: None, ids[-1]: 0},
        "one_experiment": {ids[0]: 100},
    }[case]

    impact = record.shipped_impact(_exposure(units))

    assert (impact.total, impact.lower, impact.upper, impact.unadjusted_total) == (None,) * 4
    assert impact.reason is not None
    assert impact.reason.code == (
        "track_record.too_few" if case == "one_experiment" else "shipped_impact.no_units"
    )
    assert [row.experiment_id for row in impact.rows] == list(units)


def test_a_range_including_zero_says_it_is_too_early(tmp_path):
    ids = [_id(i) for i in range(4)]
    archive = _archive(tmp_path, ids)
    # No true difference between the groups.
    table = pl.DataFrame([_row(i, mean_treatment=_row(i)["mean_control"]) for i in range(4)])
    record = archive.track_record("checkout-v1", summaries=table)
    units = {ids[0]: 1000}

    impact = record.shipped_impact(_exposure(units))

    expected, _, _ = _expected_total(record, units)
    assert expected.lower < 0 < expected.upper
    assert impact.total == pytest.approx(expected.total, rel=1e-12)
    codes = {caution.code for caution in impact.cautions}
    assert {"shipped_impact.range_includes_zero", "track_record.few_experiments"} <= codes
