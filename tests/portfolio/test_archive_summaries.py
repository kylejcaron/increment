"""Combine a program from a table of per-arm summaries, saved runs, or both."""

import math
import re
import shutil
import statistics
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, cast

import polars as pl
import polars.selectors as cs
import pytest

from increment import CupedCovariate, Method, MetricSpec, Randomized, from_frame, run
from increment.errors import CodedError
from increment.portfolio import ArchivedMetric, ExperimentArchive
from increment.store import ParquetResultsStore
from increment.synthesis import SummaryRows, SynthesisResult, synthesize

REGISTERED = datetime(2026, 1, 5, tzinfo=UTC)
REVENUE = ArchivedMetric(
    "seven-day revenue per assigned account v1",
    "USD",
    untransformed=True,
    finite_variance=True,
    positive_ratio_scale=True,
)
LATENCY = ArchivedMetric("seven-day mean page latency v1", "ms", untransformed=True)
CONVERTED = ArchivedMetric(
    "signed up within seven days",
    "share of accounts",
    untransformed=True,
    finite_variance=True,
    positive_ratio_scale=True,
)
CUPED = Method.cuped(covariates=CupedCovariate(name="pre_revenue", kind="continuous"))
_PROGRAM: dict[str, Any] = {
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
    "metrics": {"revenue": REVENUE},
}
JUDGMENTS: dict[str, Any] = {
    "model": "exchangeable",
    "scale": "difference",
    "selection": "outcome_independent",
}
EXPERIMENTS = ("east", "north", "south", "west", "e5", "e6", "e7")


def _register(archive, experiment_id, program="checkout-v1", **changes):
    fields = {
        "program": program,
        "setting": experiment_id,
        "independence_group": experiment_id,
        "registered_at": REGISTERED,
        "planned_control": 200,
        "planned_treatment": 200,
    }
    archive.register(experiment_id, **(fields | changes))


def _archive(tmp_path, experiments=EXPERIMENTS):
    archive = ExperimentArchive.create(tmp_path / "archive.json")
    archive.add_program("checkout-v1", **_PROGRAM)
    for experiment_id in experiments:
        _register(archive, experiment_id)
    return archive


def _mean_row(eid, **changes):
    row = {
        "experiment_id": eid,
        "n_control": 200,
        "n_treatment": 200,
        "mean_control": 10.0,
        "mean_treatment": 10.5,
        "sd_control": 2.0,
        "sd_treatment": 2.0,
    }
    return row | changes


def _successes_row(eid, **changes):
    row = {
        "experiment_id": eid,
        "n_control": 200,
        "n_treatment": 200,
        "successes_control": 40,
        "successes_treatment": 50,
    }
    return row | changes


def test_every_bad_row_is_listed_and_the_archive_is_unchanged(tmp_path):
    archive = _archive(tmp_path)
    archive.save()
    saved = (tmp_path / "archive.json").read_bytes()
    rows = [
        _mean_row("east"),
        _mean_row("north", n_control=1),
        _successes_row("south", successes_treatment=250),
        _mean_row("west", mean_control=float("inf")),
        _mean_row("e5", successes_control=20),
        _mean_row("e6", assigned_control=200),
        _mean_row("e7", assigned_control=150, assigned_treatment=200),
        _mean_row("east"),
        _mean_row("not-registered", n_control=1),
    ]
    with pytest.raises(CodedError) as excinfo:
        archive.combine("checkout-v1", summaries=pl.DataFrame(rows), **JUDGMENTS)
    assert excinfo.value.code == "moments.summaries.invalid"
    assert excinfo.value.context["field"] == "n_control"
    listed = [
        (row["position"], row["experiment_id"], row["code"], row["field"])
        for row in cast(list[dict[str, object]], excinfo.value.context["rows"])
    ]
    assert listed == [
        (1, "north", "moments.summaries.invalid", "n_control"),
        (2, "south", "moments.summaries.invalid", "successes_treatment"),
        (3, "west", "moments.summaries.invalid", "mean_control"),
        (4, "e5", "model.field.type", "successes_control"),
        (5, "e6", "model.field.type", "assigned_treatment"),
        (6, "e7", "model.field.range", "assigned_control"),
        (7, "east", "portfolio.archive.duplicate_entry", "experiment_id"),
    ]
    archive.save()
    assert (tmp_path / "archive.json").read_bytes() == saved


@pytest.mark.parametrize("form", [_mean_row, _successes_row], ids=["mean", "successes"])
def test_warehouse_decimals_read_as_the_same_numbers(tmp_path, form):
    archive = _archive(tmp_path)
    rows = pl.DataFrame([form(eid) for eid in EXPERIMENTS])
    decimals = rows.with_columns(cs.numeric().cast(pl.Decimal(38, 6)))

    got, expected = (
        archive.combine("checkout-v1", summaries=table, **JUDGMENTS) for table in (decimals, rows)
    )

    assert expected.mean.point is not None
    assert (got.mean.point, got.mean.se) == (expected.mean.point, expected.mean.se)


def test_neither_store_nor_summaries_refuses_before_the_program_is_read(tmp_path):
    archive = _archive(tmp_path)
    with pytest.raises(CodedError) as excinfo:
        archive.combine("no-such-program", **JUDGMENTS)
    assert (excinfo.value.code, dict(excinfo.value.context)) == (
        "model.field.missing",
        {"model": "ExperimentArchive.combine", "field": "store"},
    )


SETTING_EFFECTS: dict[str, Any] = {
    "model": "exchangeable",
    "selection": "outcome_independent",
    "setting_effects": "approximately_normal",
    "setting_effects_rationale": "similar markets with no distinct groups of effects",
    "new_setting_independent_draw": True,
}
EFFECTS = (0.6, -0.4, 0.5, -0.3)


@dataclass(frozen=True)
class _Variant:
    """Four experiments' unit data, saved as runs; each knows its per-arm summary row."""

    name: str
    binary: bool
    n: tuple[int, int]

    def experiment_ids(self):
        return tuple(f"{self.name}-{i}" for i in range(len(EFFECTS)))

    def values(self, index):
        n_control, n_treatment = self.n
        if self.binary:
            # Conversion near 0.2 + 0.05 * effect, with a fixed pattern of converting units.
            def arm(n, shift):
                share = 0.2 + 0.05 * shift + 0.01 * index
                return [1.0 if (i * share) % 1 + share >= 1 else 0.0 for i in range(n)]

            return arm(n_control, 0.0), arm(n_treatment, EFFECTS[index])
        # Unequal spreads, so the arms' standard deviations cannot stand in for each other.
        control = [10.0 + index + (i * 7 % 11) / 3 for i in range(n_control)]
        treatment = [10.0 + index + (i * 7 % 11) / 2 + EFFECTS[index] for i in range(n_treatment)]
        return control, treatment

    def design(self):
        return Randomized(
            control_group="current",
            allocation=dict(zip(("current", "new"), self.n, strict=True)),
            allocation_scheme="independent",
        )

    def row(self, index, *, assigned):
        control, treatment = self.values(index)
        cells: dict[str, Any] = {"experiment_id": self.experiment_ids()[index]}
        for side, values in (("control", control), ("treatment", treatment)):
            cells[f"n_{side}"] = len(values)
            if self.binary:
                cells[f"successes_{side}"] = int(sum(values))
            else:
                cells[f"mean_{side}"] = statistics.fmean(values)
                cells[f"sd_{side}"] = statistics.stdev(values)
            if assigned:
                cells[f"assigned_{side}"] = len(values)
        return cells


VARIANTS = {
    variant.name: variant
    for variant in (
        _Variant("continuous", binary=False, n=(200, 200)),
        _Variant("binary", binary=True, n=(200, 200)),
        _Variant("continuous-90-10", binary=False, n=(360, 40)),
        _Variant("binary-90-10", binary=True, n=(360, 40)),
    )
}


@pytest.fixture(scope="module")
def runs_template(tmp_path_factory):
    """Every variant's experiments run from unit data and saved; never written by a test."""
    root = tmp_path_factory.mktemp("summary-runs")
    store = ParquetResultsStore(root)
    for variant in VARIANTS.values():
        for index, experiment_id in enumerate(variant.experiment_ids()):
            control, treatment = variant.values(index)
            units = pl.DataFrame(
                {
                    "unit": [f"{experiment_id}/{i}" for i in range(len(control) + len(treatment))],
                    "arm": ["current"] * len(control) + ["new"] * len(treatment),
                    "revenue": control + treatment,
                }
            )
            experiment, reader = from_frame(
                units,
                shape="summary",
                unit="unit",
                group="arm",
                experiment_id=experiment_id,
                metrics=[MetricSpec(name="revenue", type="mean")],
                design=variant.design(),
            )
            with reader:
                run(experiment, reader, results_store=store)
    return root


@pytest.fixture
def runs(runs_template, tmp_path):
    root = tmp_path / "runs"
    shutil.copytree(runs_template, root)
    return ParquetResultsStore(root)


def _variant_archive(tmp_path, variant, store: Any = None, with_runs=()):
    archive = _archive(tmp_path, experiments=())
    for experiment_id in variant.experiment_ids():
        _register(
            archive, experiment_id, planned_control=variant.n[0], planned_treatment=variant.n[1]
        )
    for experiment_id in with_runs:
        (saved,) = store.saved_runs(experiment_id)
        archive.add_run(store, saved)
    return archive


def _close(left, right):
    if isinstance(left, float) and isinstance(right, float):
        return math.isclose(left, right, rel_tol=1e-9, abs_tol=0.0)
    return left == right


_RECORD_FIELDS = (
    "y",
    "se",
    "reference",
    "reference_df",
    "n_control",
    "n_treat",
    "status",
    "reason",
)


def _parity(left, right):
    """The fields that must agree between a run and a row of the same unit data."""
    mismatches = []
    for a, b in zip(left.records, right.records, strict=True):
        for field in _RECORD_FIELDS:
            if not _close(getattr(a, field), getattr(b, field)):
                mismatches.append(
                    (a.member.experiment_id, field, getattr(a, field), getattr(b, field))
                )
        statuses = [None if r.integrity is None else r.integrity.status for r in (a, b)]
        if statuses[0] != statuses[1]:
            mismatches.append((a.member.experiment_id, "integrity", *statuses))
    if left.cautions != right.cautions:
        mismatches.append(("cautions", left.cautions, right.cautions))
    combined = (
        ("mean", ("point", "lower", "upper", "interval_reason")),
        ("prediction", ("center", "lower", "upper", "interval_reason")),
    )
    for part, fields in combined:
        for field in fields:
            a, b = getattr(getattr(left, part), field), getattr(getattr(right, part), field)
            if not _close(a, b):
                mismatches.append((part, field, a, b))
    return mismatches


@pytest.mark.integration
@pytest.mark.parametrize(
    ("variant", "scale", "assigned"),
    [
        pytest.param("continuous", "difference", False, id="continuous-difference"),
        pytest.param("continuous", "percent", True, id="continuous-percent"),
        pytest.param("binary", "difference", False, id="successes-difference"),
        pytest.param("binary-90-10", "percent", True, id="successes-90-10-percent"),
        pytest.param("continuous-90-10", "difference", True, id="continuous-90-10"),
    ],
)
def test_rows_match_runs_of_the_same_unit_data(tmp_path, runs, variant, scale, assigned):
    variant = VARIANTS[variant]
    from_runs = _variant_archive(tmp_path / "from-runs", variant, runs, variant.experiment_ids())
    from_rows = _variant_archive(tmp_path / "rows", variant)
    table = pl.DataFrame([variant.row(i, assigned=assigned) for i in range(len(EFFECTS))])

    expected = from_runs.combine("checkout-v1", store=runs, scale=scale, **SETTING_EFFECTS)
    actual = from_rows.combine("checkout-v1", summaries=table, scale=scale, **SETTING_EFFECTS)

    # An arm below 200 units withholds the combined interval on both paths.
    assert (expected.mean.lower is not None) == (variant.n[0] == variant.n[1])
    assert _parity(expected, actual) == []
    if scale == "percent":
        # Each log ratio less half its arms' difference in variance of the mean over the
        # mean squared, from the unit data: runs recover it, rows give it directly.
        lifts = []
        for index in range(len(EFFECTS)):
            arms = variant.values(index)
            means = [statistics.fmean(values) for values in arms]
            relative = [
                statistics.variance(values) / (len(values) * mean**2)
                for values, mean in zip(arms, means, strict=True)
            ]
            lifts.append(math.log(means[1] / means[0]) - (relative[0] - relative[1]) / 2)
        for result in (expected, actual):
            assert result.mean.point == pytest.approx(statistics.fmean(lifts), rel=1e-9)


@pytest.mark.integration
def test_units_lost_after_assignment_fail_the_assignment_check(tmp_path):
    variant = VARIANTS["continuous"]
    ids = variant.experiment_ids()
    rows = [variant.row(i, assigned=True) for i in range(len(EFFECTS))]
    rows[1] |= {"assigned_treatment": 300}
    archive = _variant_archive(tmp_path, variant)

    result = archive.combine(
        "checkout-v1", summaries=pl.DataFrame(rows), scale="difference", **SETTING_EFFECTS
    )

    lossy = result.records[1]
    assert lossy.integrity is not None and lossy.integrity.status == "failed"
    assert lossy.reason is not None
    assert lossy.reason.code == "synthesis.incomplete_assigned_outcomes"
    assert [r.status for r in result.records] == ["available", "unavailable", *["available"] * 2]
    reason = result.mean.interval_reason
    assert reason is not None
    assert (reason.code, reason.context["experiment_ids"]) == (
        "synthesis.incomplete_assigned_outcomes",
        (ids[1],),
    )


def _unplanned(tmp_path, ids, planned=()):
    """An archive of ``ids`` registered without planned counts, except those in ``planned``."""
    archive = _archive(tmp_path, experiments=())
    for experiment_id in ids:
        counts = (1000, 1000) if experiment_id in planned else (None, None)
        _register(archive, experiment_id, planned_control=counts[0], planned_treatment=counts[1])
    return archive


def _split_rows(splits):
    """A row per experiment of 1,000 control units and ``1,000 * ratio`` treatment units."""
    return pl.DataFrame(
        [
            _mean_row(eid, n_control=1000, n_treatment=1000 * ratio, mean_treatment=10.4 + i / 10)
            for i, (eid, ratio) in enumerate(splits.items())
        ]
    )


@pytest.mark.integration
def test_planned_split_checks_rows_without_planned_counts(tmp_path):
    ids = ("e1", "e2", "e3")
    archive = _unplanned(tmp_path, ids)
    table = _split_rows(dict.fromkeys(ids, 9))

    def combine(**split):
        return archive.combine(
            "checkout-v1", summaries=table, scale="difference", **SETTING_EFFECTS, **split
        )

    unchecked = combine()
    assert [(c.code, c.context["experiment_ids"]) for c in unchecked.cautions] == [
        ("synthesis.assignment_not_checked", ids)
    ]
    assert unchecked.mean.lower is not None and unchecked.prediction.lower is not None

    checked = combine(planned_split=(1, 9))
    assert checked.cautions == () and checked.qualifications == ()
    assert checked.mean.lower is not None and checked.prediction.lower is not None
    assert checked.mean.point == unchecked.mean.point

    wrong = combine(planned_split=(1, 1))
    assert wrong.mean.point == unchecked.mean.point
    assert wrong.mean.lower is None and wrong.prediction.lower is None
    assert [(q.context["reason"], q.context["experiment_id"]) for q in wrong.qualifications] == [
        ("assignment_check_failed", eid) for eid in ids
    ]


@pytest.mark.integration
def test_planned_split_by_experiment_and_registered_counts_check_a_mixed_catalog(tmp_path):
    splits = {"even-1": 1, "even-2": 1, "skewed-1": 9, "skewed-2": 9}
    archive = _unplanned(tmp_path, splits, planned=("even-1",))
    result = archive.combine(
        "checkout-v1",
        summaries=_split_rows(splits),
        scale="difference",
        # Registered planned counts win over a split given for the same experiment.
        planned_split={"even-1": (1, 9), "even-2": (1, 1), "skewed-1": (1, 9), "skewed-2": (1, 9)},
        **SETTING_EFFECTS,
    )
    assert result.cautions == () and result.qualifications == ()
    assert [r.integrity and r.integrity.status for r in result.records] == ["not_rejected"] * 4
    assert result.mean.lower is not None and result.prediction.lower is not None


@pytest.mark.parametrize(
    ("planned_split", "code"),
    [
        pytest.param({"elsewhere": (1, 1)}, "portfolio.archive.missing_entry", id="unknown-id"),
        pytest.param((0, 1), "model.field.range", id="zero"),
        pytest.param({"e1": (1, -2)}, "model.field.range", id="negative"),
    ],
)
def test_planned_split_refuses_before_any_row_is_read(tmp_path, planned_split, code):
    archive = _unplanned(tmp_path, ("e1",))
    unreadable = pl.DataFrame([_mean_row("e1", n_control=1)])
    with pytest.raises(CodedError) as excinfo:
        archive.combine(
            "checkout-v1",
            summaries=unreadable,
            scale="difference",
            planned_split=planned_split,
            **SETTING_EFFECTS,
        )
    assert excinfo.value.code == code


@pytest.mark.integration
def test_a_mixed_set_equals_the_all_run_set(tmp_path, runs):
    variant = VARIANTS["continuous"]
    ids = variant.experiment_ids()
    from_runs = _variant_archive(tmp_path / "from-runs", variant, runs, ids)
    mixed = _variant_archive(tmp_path / "mixed", variant, runs, ids[:2])
    table = pl.DataFrame([variant.row(i, assigned=False) for i in range(len(EFFECTS))])

    expected = from_runs.combine("checkout-v1", store=runs, scale="difference", **SETTING_EFFECTS)
    actual = mixed.combine(
        "checkout-v1", store=runs, summaries=table, scale="difference", **SETTING_EFFECTS
    )

    assert _parity(expected, actual) == []
    assert actual.records[:2] == expected.records[:2]
    # The notes are not saved: the wire format is synthesize's for the same records.
    assert actual.to_json() == synthesize(actual.roster, actual.records).to_json()
    assert SynthesisResult.from_json(actual.to_json()).to_json() == actual.to_json()


@pytest.mark.integration
def test_a_run_in_place_of_a_row_stopped_early_is_named_in_a_caution(tmp_path, runs):
    variant = VARIANTS["continuous"]
    ids = variant.experiment_ids()
    archive = _variant_archive(tmp_path, variant, runs, ids[:1])
    rows = [variant.row(i, assigned=False) for i in range(len(EFFECTS))]
    arguments = {"store": runs, "scale": "difference", **SETTING_EFFECTS}

    unstopped = archive.combine("checkout-v1", summaries=pl.DataFrame(rows), **arguments)
    rows[0] |= {"stopped_early": True}
    stopped = archive.combine("checkout-v1", summaries=pl.DataFrame(rows), **arguments)

    assert stopped.summary_rows.ignored_for_runs == (ids[0],)
    assert [record.monitored for record in stopped.records] == [True, False, False, False]
    named = [
        c.context["experiment_ids"] for c in stopped.cautions if c.code == "synthesis.monitored"
    ]
    assert named == [(ids[0],)]
    assert stopped.records[0].y == unstopped.records[0].y
    assert stopped.mean.point == unstopped.mean.point


@pytest.mark.integration
def test_rows_are_checked_after_the_set_and_before_any_run_is_read(tmp_path, runs):
    variant = VARIANTS["continuous"]
    ids = variant.experiment_ids()
    archive = _variant_archive(tmp_path, variant, runs, ids[:1])
    table = pl.DataFrame(
        [variant.row(0, assigned=False), variant.row(1, assigned=False) | {"n_control": 1}]
    )
    shutil.rmtree(tmp_path / "runs")
    arguments = {"store": runs, "summaries": table, "scale": "difference", **SETTING_EFFECTS}

    with pytest.raises(CodedError) as excinfo:
        archive.combine("checkout-v1", **arguments)
    assert (excinfo.value.code, excinfo.value.context["field"]) == (
        "moments.summaries.invalid",
        "n_control",
    )

    _register(archive, ids[2], independence_group=ids[3], replace=True)
    with pytest.raises(CodedError) as excinfo:
        archive.combine("checkout-v1", **arguments)
    assert excinfo.value.code == "synthesis.dependent"


@pytest.mark.integration
def test_one_catalog_combines_each_program_from_runs_and_rows(tmp_path, runs):
    """A catalog of two programs and three metrics; some experiments also have runs."""
    revenue, conversion = VARIANTS["continuous"], VARIANTS["binary"]
    archive = _variant_archive(tmp_path, revenue, runs, revenue.experiment_ids()[:2])
    archive.add_program(
        "checkout-v1",
        **_PROGRAM | {"metrics": {"revenue": REVENUE, "latency": LATENCY}},
        replace=True,
    )
    archive.add_program("signup-v1", **_PROGRAM | {"metrics": {"converted": CONVERTED}})
    for experiment_id in conversion.experiment_ids():
        _register(archive, experiment_id, "signup-v1")
    _register(archive, "adjusted", "checkout-v1", methods={"revenue": CUPED})
    _register(archive, "not-in-catalog", "checkout-v1")
    rows = [
        revenue.row(i, assigned=i % 2 == 0) | {"metric": "revenue"} for i in range(len(EFFECTS))
    ]
    rows += [revenue.row(0, assigned=False) | {"metric": "latency", "n_control": 1}]
    rows += [
        conversion.row(i, assigned=True) | {"metric": "converted"} for i in range(len(EFFECTS))
    ]
    rows += [revenue.row(1, assigned=False) | {"experiment_id": "adjusted", "metric": "revenue"}]
    catalog = pl.DataFrame(rows)

    checkout = archive.combine(
        "checkout-v1",
        store=runs,
        summaries=catalog,
        metric="revenue",
        scale="difference",
        **SETTING_EFFECTS,
    )
    signup = archive.combine(
        "signup-v1", store=runs, summaries=catalog, scale="percent", **SETTING_EFFECTS
    )

    by_id = {record.member.experiment_id: record for record in checkout.records}
    for experiment_id in revenue.experiment_ids():
        assert by_id[experiment_id].status == "available"
    for experiment_id in revenue.experiment_ids()[:2]:
        (saved,) = runs.saved_runs(experiment_id)
        binding = by_id[experiment_id].binding
        assert binding is not None and binding.run_id == saved.run_id
    assert (by_id["adjusted"].status, by_id["adjusted"].reason.code) == (
        "unavailable",
        "summary_not_adjusted",
    )
    assert (by_id["not-in-catalog"].status, by_id["not-in-catalog"].reason.code) == (
        "missing",
        "summary_missing",
    )
    # Withheld until the two experiments without a usable row have a run.
    reason = checkout.mean.interval_reason
    assert reason is not None
    assert (reason.code, reason.context["experiment_ids"]) == (
        "synthesis.incomplete_roster",
        ("adjusted", "not-in-catalog"),
    )
    assert [record.status for record in signup.records] == ["available"] * len(EFFECTS)
    assert signup.mean.point is not None

    ids = revenue.experiment_ids()
    # Rows for the other program or metric match nothing here.
    assert checkout.summary_rows == SummaryRows(
        used=ids[2:], without_assigned_counts=ids[3:], ignored_for_runs=ids[:2], unmatched_rows=5
    )
    assert signup.summary_rows == SummaryRows(used=conversion.experiment_ids(), unmatched_rows=6)
    shown = {
        row["experiment_id"]: row["summary_row"]
        for row in checkout.to_frame(backend="polars").to_dicts()
        if row["row_kind"] == "experiment"
    }
    assert shown == {
        "adjusted": None,
        ids[0]: "ignored_for_run",
        ids[1]: "ignored_for_run",
        ids[2]: "used",
        ids[3]: "used_without_assigned_counts",
        "not-in-catalog": None,
    }
    # The notes last for the session only.
    assert SynthesisResult.from_json(checkout.to_json()).summary_rows == SummaryRows()

    pytest.importorskip("coeftable")
    from increment.tables import synthesis_table

    html = synthesis_table(checkout).gt().as_raw_html()
    notes = re.findall(r"<td[^>]*\bgt_sourcenote\b[^>]*>(.*?)</td>", html, flags=re.DOTALL)
    # One note per list, each naming exactly that list's experiments.
    listed = sorted(named for note in notes if (named := tuple(i for i in ids if i in note)))
    assert listed == sorted([ids[:2], ids[2:], ids[3:]])


@pytest.mark.integration
def test_a_missing_experiment_names_the_metrics_its_rows_gave(tmp_path):
    """A metric spelled differently leaves its experiment missing, and says so."""
    variant = VARIANTS["continuous"]
    ids = variant.experiment_ids()
    archive = _variant_archive(tmp_path, variant)
    rows = [variant.row(i, assigned=False) | {"metric": "revenue"} for i in range(2)]
    rows += [
        variant.row(2, assigned=False) | {"metric": "Revenue"},
        variant.row(2, assigned=False) | {"metric": "Revenue"},
        variant.row(2, assigned=False) | {"metric": "latency"},
        variant.row(0, assigned=False) | {"experiment_id": "elsewhere", "metric": "revenue"},
    ]

    result = archive.combine(
        "checkout-v1", summaries=pl.DataFrame(rows), scale="difference", **SETTING_EFFECTS
    )

    reasons = {r.member.experiment_id: r.reason for r in result.records if r.reason is not None}
    assert {eid: (r.code, dict(r.context)) for eid, r in reasons.items()} == {
        ids[2]: ("summary_missing", {"table_metrics": ("Revenue", "latency")}),
        ids[3]: ("summary_missing", {"table_metrics": ()}),
    }
    assert result.summary_rows == SummaryRows(
        used=ids[:2], without_assigned_counts=ids[:2], unmatched_rows=4
    )


@pytest.mark.integration
def test_a_removed_run_without_a_row_keeps_its_removal(tmp_path, runs):
    variant = VARIANTS["continuous"]
    ids = variant.experiment_ids()
    archive = _variant_archive(tmp_path, variant, runs, ids[:1])
    archive.remove_run(ids[0], at=datetime.now(UTC), note="window misconfigured")
    table = pl.DataFrame([variant.row(i, assigned=False) for i in range(1, len(EFFECTS))])
    arguments = {"scale": "difference", **SETTING_EFFECTS}

    (from_runs, *_) = archive.combine("checkout-v1", store=runs, **arguments).records
    assert from_runs.reason is not None
    assert (from_runs.reason.code, from_runs.reason.context["note"]) == (
        "run_not_added",
        "window misconfigured",
    )
    for store in (None, runs):
        result = archive.combine("checkout-v1", store=store, summaries=table, **arguments)
        assert result.records[0] == from_runs


def test_a_row_stopped_early_is_named_in_a_caution(tmp_path):
    archive = _archive(tmp_path, experiments=("east", "north", "south"))
    rows = [
        # Ten units per arm assigned near the stop were not measured.
        _mean_row("east", stopped_early=True, assigned_control=210, assigned_treatment=210),
        _mean_row("north", stopped_early=False),
        _mean_row("south", stopped_early=None),
    ]
    result = archive.combine("checkout-v1", summaries=pl.DataFrame(rows), **JUDGMENTS)
    assert [record.monitored for record in result.records] == [True, False, False]
    assert [record.status for record in result.records] == ["available"] * 3
    named = {caution.code: caution.context for caution in result.cautions}
    assert named["synthesis.monitored"]["experiment_ids"] == ("east",)
    (unfinished,) = cast(
        "tuple[dict[str, Any], ...]", named["synthesis.unfinished_units"]["experiments"]
    )
    assert (
        unfinished["experiment_id"],
        dict(unfinished["assigned"]),
        dict(unfinished["analyzed"]),
    ) == (
        "east",
        {"current": 210, "new": 210},
        {"current": 200, "new": 200},
    )

    numbered = [row | {"stopped_early": 1} for row in rows]
    with pytest.raises(CodedError) as excinfo:
        archive.combine("checkout-v1", summaries=pl.DataFrame(numbered), **JUDGMENTS)
    assert (excinfo.value.code, excinfo.value.context["field"]) == (
        "model.field.type",
        "stopped_early",
    )
