"""The several-arm switchback verdicts follow the protocol's pass rule and the committed counts."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from calibration.switchback_multiple_arms import (
    ALTERNATIVE_REPS,
    CYCLES,
    GRID,
    METRIC_KINDS,
    NULL_REPS,
    PERCENT_TALLIES,
    confirmation_cells,
    detectable_rate,
    level_for,
    level_keys,
    reps_for,
)
from calibration.switchback_multiple_arms_summary import (
    CANDIDATE_FACTOR,
    candidate_designs,
    design_cells,
    false_positive_summary,
    load_summary,
    power,
    results_markdown,
    summarize_record,
    write_outputs,
)

PROTOCOLS = Path(__file__).resolve().parents[2] / "calibration" / "protocols"
STEM = "switchback_multiple_arms_v3"
ARMS = ("B", "C", "D")


def _summary(kind, grain):
    return load_summary(PROTOCOLS / f"{STEM}.{kind}.{grain}.summary.json.gz")


@pytest.mark.parametrize("kind", METRIC_KINDS)
def test_committed_summaries_and_pages_regenerate_from_their_records(kind, tmp_path):
    grains = ("shared_block", "unit_cycle", *(("window",) if kind == "total" else ()))
    records = [record for grain in grains for record in _summary(kind, grain)["records"]]
    written = write_outputs(records, tmp_path / f"{STEM}.{kind}")
    assert {path.name for path in written} == {
        path.name for path in PROTOCOLS.glob(f"{STEM}.{kind}.*")
    }
    for path in written:
        # Compressed bytes depend on the platform's zlib, so the summaries' contents are compared.
        read = gzip.decompress if path.suffix == ".gz" else bytes
        unchanged = read(path.read_bytes()) == read((PROTOCOLS / path.name).read_bytes())
        assert unchanged, path.name
    drawn = {record["cell"] for record in records if not record["cell"].startswith("v3c/")}
    assert drawn == {cell.cell_id for cell in GRID if cell.metric_kind == kind}


def _table(heading):
    """The protocol's first table under ``heading``, as rows of cells without its header."""
    section = (PROTOCOLS / "switchback_multiple_arms.md").read_text().split(f"\n{heading}\n")[1]
    lines = section[section.index("\n|") + 1 :].split("\n\n")[0].splitlines()
    return [[cell.strip() for cell in line.strip("|").split("|")] for line in lines[2:]]


def test_protocol_tables_match_the_committed_records():
    results = _table("## Results")
    assert len(results) == 9
    for kind, grain, designs, again, average, largest, margin in results:
        summary = _summary(kind, grain)
        rates = false_positive_summary(summary, "0.05")
        assert int(designs) == len(summary["design_cells"])
        assert int(again) == sum(bool(cell["candidates"]) for cell in summary["design_cells"])
        assert average == f"{rates['average']:.2%}"
        assert largest == f"{rates['largest']:.2%}"
        assert margin == f"{rates['margin']:.3f}"
    found = {
        (grain, rho): power(_summary("total", grain), key="0.05", rho=rho)
        for grain in ("unit_cycle", "shared_block")
        for rho in (0.0, 0.5)
    }
    sizes = [(units, cycles) for units in (4, 10) for cycles in CYCLES]
    rows = _table("### Power")
    assert len(rows) == 14
    for schedule, grain, *entries in rows:
        assert entries == [
            " / ".join(f"{found[grain, rho][schedule, *size]:.2f}" for rho in (0.0, 0.5))
            for size in sizes
        ]


@pytest.mark.parametrize(
    ("level", "null", "alternative"),
    [(0.01, 0.0141, 0.0163), (0.05, 0.0644, 0.0689), (0.10, 0.1260, 0.1321)],
)
def test_first_pass_flags_the_rates_the_protocol_states(level, null, alternative):
    bound = CANDIDATE_FACTOR * level
    assert detectable_rate(bound, reps=NULL_REPS) == pytest.approx(null, abs=5e-5)
    assert detectable_rate(bound, reps=ALTERNATIVE_REPS) == pytest.approx(alternative, abs=5e-5)


def _raw_records(rate, *, prefix="v3/", grain="unit_cycle"):
    """Raw records of one design cell: null records reject at ``rate`` times each level.

    The design has four units and 14 cycles; alternative records never reject a null arm.
    Confirmation records (``v3c/``) are the judged records at ten times the draws.
    """
    confirmation = prefix == "v3c/"
    schedule = "J3" if grain == "window" else "K4_A1_B1_C1_D1"
    records = []
    for rho in (0.0, 0.5):
        for kind, carryover in (("null", 0.0), ("alternative", 0.0), ("alternative", 0.5)):
            if confirmation and carryover:
                continue
            null = kind == "null"
            reps = (NULL_REPS if null else ALTERNATIVE_REPS) * (10 if confirmation else 1)
            null_arms = ARMS if null else ("C", "D")
            record = {
                "cell": f"{prefix}{kind}/{schedule}/U4/C14/{grain}/two-sided/rho{rho}"
                f"/carry{carryover}",
                "effects": {"A": 0.0, **{arm: 0.0 if arm in null_arms else 2.0 for arm in ARMS}},
                "seed": 1,
                "reps": reps,
                "chunk": 1,
                "unavailable": dict.fromkeys(ARMS, 0),
                "bias_b_vs_a": 0.0,
                "wall_seconds": 0.0,
                "window_refused_by_comparison": {arm: {"k": 0} for arm in ARMS},
            }
            slot = "type_one_by_comparison" if null else "partial_null_by_comparison"
            for key in level_keys(len(ARMS)):
                k = round(rate * level_for(key) * reps) if null else 0
                record[key] = {
                    "familywise": {"k": k},
                    slot: {arm: {"k": k} for arm in null_arms},
                    **({} if null else {"power_by_comparison": {"B": {"k": reps // 2}}}),
                }
            records.append(record)
    return records


def _as_ratio(records, *, refused):
    for record in records:
        record["cell"] += "/kind=ratio"
        weak = {arm: {"k": round(refused * record["reps"])} for arm in ARMS}
        for key in level_keys(len(ARMS)):
            record[key]["weak_denominator_by_comparison"] = weak
    return records


def _as_percent_lift(records, *, miss, disagreements=0):
    """Every judged interval misses its lift at ``miss`` times the level."""
    for record in records:
        record["cell"] += "/kind=percent_lift"
        for key in level_keys(len(ARMS)):
            misses = round(miss * level_for(key) * record["reps"])
            counts = {
                **dict.fromkeys(PERCENT_TALLIES, 0),
                "noncover": misses,
                "bounded": record["reps"],
                "noncover_bounded": misses,
                "disagreements": disagreements,
            }
            record[key]["percent_lift_by_comparison"] = {
                arm: {"theta": 0.0, "judged": True, "counts": counts} for arm in ARMS
            }
    return records


def _verdict_at_05(records):
    (cell,) = design_cells([summarize_record(record) for record in records])
    return cell["verdicts"]["0.05"]


@pytest.mark.parametrize(
    ("first", "again", "verdict"),
    [
        # 20,000 null draws at 1.15 L have a 99% lower bound of 1.07 L at 0.05, and at most 1.2 L
        # at every level, so the excess is read as chance.
        pytest.param(1.15, None, "ok", id="not-a-candidate"),
        # 1.5 L is a candidate. 200,000 new draws at L, 1.4 L and 2.2 L have bounds of 0.98 L,
        # 1.37 L and 2.16 L.
        pytest.param(1.5, 1.0, "ok", id="excess-not-confirmed"),
        pytest.param(1.5, 1.4, "note", id="confirmed-up-to-2L"),
        pytest.param(1.5, 2.2, "refuse", id="confirmed-above-2L"),
    ],
)
def test_candidates_are_graded_from_their_new_draws_alone(first, again, verdict):
    records = _raw_records(first)
    if again is not None:
        records += _raw_records(again, prefix="v3c/")
    graded, rate, no_answer = _verdict_at_05(records)
    assert (graded, no_answer) == (verdict, None)
    assert rate == pytest.approx((again or first) * 0.05, abs=1e-4)


def test_confirmation_records_and_candidates_need_each_other():
    with pytest.raises(ValueError, match="candidate at .*0.05.* needs confirmation records"):
        _verdict_at_05(_raw_records(1.5))
    with pytest.raises(ValueError, match="candidate at no level key"):
        _verdict_at_05(_raw_records(1.0) + _raw_records(1.0, prefix="v3c/"))


def test_candidates_are_drawn_again_at_ten_times_the_draws(tmp_path):
    path = tmp_path / "records.jsonl"
    path.write_text(
        "".join(
            json.dumps(record) + "\n"
            for record in _raw_records(1.0, grain="shared_block") + _raw_records(1.5)
        )
    )
    cells = confirmation_cells(candidate_designs([path]))
    design = "K4_A1_B1_C1_D1/U4/C14/unit_cycle/two-sided"
    assert {cell.cell_id: reps_for(cell) for cell in cells} == {
        f"v3c/{kind}/{design}/rho{rho}/carry0.0": 10 * reps
        for kind, reps in (("null", NULL_REPS), ("alternative", ALTERNATIVE_REPS))
        for rho in (0.0, 0.5)
    }


@pytest.mark.parametrize("source", ["ratio", "window"])
@pytest.mark.parametrize(
    ("refused", "verdict", "shown"),
    [
        # Over 60,000 draws per comparison, 5% and 10.5% have 99% lower bounds on each side of 10%.
        pytest.param(0.05, "ok", None, id="within-cap"),
        pytest.param(0.105, "refuse", 0.105, id="above-cap"),
    ],
)
def test_no_answer_in_more_than_ten_percent_of_draws_is_refused(source, refused, verdict, shown):
    if source == "ratio":
        records = _as_ratio(_raw_records(0.0), refused=refused)
    else:
        records = _raw_records(0.0, grain="window")
        for record in records:
            count = {"k": round(refused * record["reps"])}
            record["window_refused_by_comparison"] = dict.fromkeys(ARMS, count)
    graded, _, no_answer = _verdict_at_05(records)
    assert (graded, no_answer) == (verdict, shown)


@pytest.mark.parametrize(
    ("miss", "again", "disagreements", "verdict"),
    [
        pytest.param(1.0, None, 0, "ok", id="misses-at-level"),
        pytest.param(1.5, 1.4, 0, "note", id="excess-confirmed"),
        pytest.param(1.0, None, 1, "unsound", id="contradicts-the-test"),
    ],
)
def test_percent_lift_intervals_are_graded_like_the_error_rate(miss, again, disagreements, verdict):
    records = _as_percent_lift(_raw_records(0.0), miss=miss, disagreements=disagreements)
    if again is not None:
        records += _as_percent_lift(_raw_records(0.0, prefix="v3c/"), miss=again)
    assert _verdict_at_05(records)[0] == verdict


@pytest.mark.parametrize("confirmed", [False, True])
def test_a_draw_without_a_standard_error_leaves_its_design_ungraded(confirmed):
    records = _raw_records(1.5 if confirmed else 1.0)
    records[0]["unavailable"]["B"] = 1
    if confirmed:
        records += _raw_records(1.0, prefix="v3c/")
    summarized = [summarize_record(record) for record in records]
    (cell,) = design_cells(summarized)
    assert {verdict for verdict, _, _ in cell["verdicts"].values()} == {"unsound"}
    assert not any(passed for passed, _ in cell["levels"].values())
    page = results_markdown(summarized, [cell], summary_names=["total.summary.json.gz"])
    listed = page.split("no standard error")[1].split("\n## ")[0]
    assert listed.count("| K4_A1_B1_C1_D1 | unit_cycle |") == len(level_keys(len(ARMS)))
