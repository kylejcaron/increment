"""Comparing two policies from a log: the estimate by hand, a known truth, and what a log must hold."""

import datetime as dt
import json
import math
import pickle

import incr
import numpy as np
import polars as pl
import pytest
from incr import logged_policy
from incr.logged_policy import Table, compare, read
from scipy import stats

START = dt.datetime(2026, 1, 1, tzinfo=dt.UTC)
LOGGER = Table("logger", "v1", default={"A": 0.4, "B": 0.6})
NEW = Table("new", "v2", {0: {"A": 0.2, "B": 0.8}, 1: {"A": 0.7, "B": 0.3}})
OLD = Table("old", "v1", default={"A": 0.5, "B": 0.5})


def logged(units=120, horizon=3, seed=1, reward=lambda x, taken: x + 2.0 * taken):
    """Rows decided by LOGGER; taking B makes the context 1 likelier at the next decision."""
    rng, rows = np.random.default_rng(seed), []
    for unit in range(units):
        likely = 0.5
        for index in range(1, horizon + 1):
            x, taken = int(rng.random() < likely), int(rng.random() < 0.6)
            decided = START + dt.timedelta(hours=index)
            rows.append(
                {
                    "unit_id": unit,
                    "decision_index": index,
                    "decision_time": decided,
                    "candidate_actions": ["A", "B"],
                    "chosen_action": "AB"[taken],
                    "propensity": 0.6 if taken else 0.4,
                    "reward": reward(x, taken) + rng.normal(),
                    "reward_observation_boundary": decided + dt.timedelta(minutes=5),
                    "logging_policy_id": "logger",
                    "logging_policy_version": "v1",
                    "update_batch": f"b{index}",
                    "x": x,
                    "law": {"A": 0.4, "B": 0.6},
                }
            )
            likely = 0.3 + 0.4 * taken
    return rows


ROWS = logged()
CLOCKS = ("decision_time", "reward_observation_boundary")
LIBRARIES = {
    "records": lambda rows: rows,
    "polars": pl.DataFrame,
    "pandas": lambda rows: pl.DataFrame(rows).to_pandas(),
    "pyarrow": lambda rows: pl.DataFrame(rows).to_arrow(),
}


def answer(rows=ROWS, *, target=NEW, reference=OLD, alpha=0.05, **given):
    given = {"logging": LOGGER, "context": "x"} | given
    return compare(read(rows, **given), target, reference, alpha=alpha)


def by_hand(rows, policy, horizon=3):
    """The weighted mean at each decision, its effective units, and each unit's part in it."""
    units = sorted({row["unit_id"] for row in rows})
    weight, found = dict.fromkeys(units, 1.0), []
    for index in range(1, horizon + 1):
        here = {row["unit_id"]: row for row in rows if row["decision_index"] == index}
        for unit, row in here.items():
            weight[unit] *= policy.probability(row["chosen_action"], row) / row["propensity"]
        w = np.array([weight[unit] for unit in units])
        y = np.array([here[unit]["reward"] for unit in units])
        mean = (w * y).sum() / w.sum()
        found.append((mean, w.sum() ** 2 / (w * w).sum(), w.max(), w * (y - mean) / w.sum()))
    return found


def test_the_estimate_and_its_error_by_hand():
    found, new, old = answer(alpha=0.1), by_hand(ROWS, NEW), by_hand(ROWS, OLD)
    target, reference = (np.mean([step[0] for step in one]) for one in (new, old))
    assert (found.target, found.reference) == pytest.approx((target, reference), rel=1e-12)
    assert found.diff == pytest.approx(target - reference, rel=1e-12)
    parts = np.mean([a[3] - b[3] for a, b in zip(new, old, strict=True)], axis=0)
    se = math.sqrt(120 / 119 * (parts**2).sum())
    assert (found.se, found.df, found.confidence) == (pytest.approx(se, rel=1e-12), 119, 0.9)
    ends = stats.t(119, found.diff, se).ppf([0.05, 0.95])
    assert (found.diff_lower, found.diff_upper) == pytest.approx(ends, rel=1e-9)
    assert found.p_value == pytest.approx(2 * stats.t(119).sf(abs(found.diff) / se), rel=1e-9)
    for step, one, other in zip(found.steps, new, old, strict=True):
        shown = (step.target, step.target_units, step.target_max_weight)
        assert shown == pytest.approx(one[:3], rel=1e-12)
        shown = (step.reference, step.reference_units, step.reference_max_weight)
        assert shown == pytest.approx(other[:3], rel=1e-12)
        assert (step.min_propensity, step.min_probability) == (0.4, 0.2)
    assert (found.n_units, found.horizon, found.logging_policy) == (120, 3, "logger/v1")
    assert (found.target_policy, found.update_batches) == ("new/v2", ("b1", "b2", "b3"))


def test_the_finding_says_which_policy_earns_more():
    always = {name: Table(name, "1", default={name: 1.0}) for name in "AB"}
    found = answer(logged(200, 1), target=always["B"], reference=always["A"])
    assert (found.finding, found.reason) == ("better", None)
    assert found.diff_lower < 2.0 < found.diff_upper
    turned = answer(logged(200, 1), target=always["A"], reference=always["B"])
    assert (turned.finding, turned.diff) == ("worse", -found.diff)
    for one, other in ((NEW, OLD), (OLD, NEW)):
        assert answer(target=one, reference=other).steps[0].min_probability == 0.2
    same = answer(target=OLD, reference=OLD)
    assert (same.finding, same.diff, same.se, same.p_value) == ("inconclusive", 0.0, 0.0, 1.0)
    none = answer(logged(200, 1, reward=lambda x, taken: 0.0))
    assert none.finding == "inconclusive" and none.p_value > 0.05


@pytest.mark.parametrize("library", LIBRARIES)
def test_neither_the_library_the_order_nor_the_way_the_law_is_given_changes_a_number(library):
    mixed = [ROWS[at] for at in np.random.default_rng(3).permutation(len(ROWS))]
    log = LIBRARIES[library](mixed)
    for logging in (LOGGER, "law"):
        found = answer(log, logging=logging)
        assert found.diff == pytest.approx(answer().diff, rel=1e-12)
        assert found.se == pytest.approx(answer().se, rel=1e-12)
        assert found.update_batches == ("b1", "b2", "b3")
    turned = [row | {"law": {"B": 0.6, "A": 0.4}} for row in ROWS]
    assert answer(turned, logging="law").diff == answer().diff
    listed = [row | {"candidate_actions": "A, B"} for row in ROWS]
    assert answer(LIBRARIES[library](listed)).diff == answer().diff


def test_the_logger_may_look_at_the_context_and_batches_come_in_order_of_time():
    laws = {0: {"A": 0.4, "B": 0.6}, 1: {"A": 0.6, "B": 0.4}}
    late = dt.timedelta(days=9)
    rows = [
        row
        | {"law": laws[row["x"]], "propensity": laws[row["x"]][row["chosen_action"]]}
        | {name: row[name] + late for name in CLOCKS if row["unit_id"] == 0}
        | ({"update_batch": "late"} if row["unit_id"] == 0 else {})
        for row in ROWS
    ]
    found = answer(rows, logging=Table("logger", "v1", laws))
    assert found.target == pytest.approx(np.mean([s[0] for s in by_hand(rows, NEW)]), rel=1e-12)
    assert found.diff == answer(rows, logging="law").diff
    assert found.update_batches == ("b1", "b2", "b3", "late")


def test_an_offset_and_a_unit_of_measure_cost_no_digits():
    usual = answer()
    moved = answer([row | {"reward": row["reward"] + 2.0**30} for row in ROWS])
    assert (moved.diff, moved.se) == pytest.approx((usual.diff, usual.se), rel=1e-6)
    for scale in (1e-200, 1e200):
        scaled = answer([row | {"reward": row["reward"] * scale} for row in ROWS])
        found = scaled.diff / scale, scaled.se / scale, scaled.p_value
        assert found == pytest.approx((usual.diff, usual.se, usual.p_value), rel=1e-9)


def test_hundreds_of_decisions_do_not_overflow_the_weights():
    rows = [row | {"chosen_action": "A", "propensity": 0.05} for row in logged(25, 300)]
    logger = Table("logger", "v1", default={"A": 0.05, "B": 0.95})
    always = Table("always", "1", default={"A": 1.0})
    found = answer(rows, logging=logger, target=always, reference=always)
    assert found.diff == 0.0
    assert found.steps[-1].target_units == pytest.approx(25)
    assert found.steps[-1].target_max_weight == math.inf


def test_thin_data_gives_a_reason_and_what_the_weights_leave():
    few = answer(logged(19))
    assert (few.finding, few.reason, few.diff, few.target) == (
        "unavailable",
        "few_units",
        None,
        None,
    )
    assert answer(logged(20, 1), target=LOGGER, reference=LOGGER).reason is None  # equal weights
    rare = Table("rare", "1", default={"A": 0.99, "B": 0.01})
    uneven = answer(target=rare)
    assert uneven.reason == "too_uneven_weights" and "too_uneven_weights" in str(uneven)
    wanted = [step[1] for step in by_hand(ROWS, rare)]
    assert [step.target_units for step in uneven.steps] == pytest.approx(wanted, rel=1e-9)
    assert answer(target=OLD, reference=rare).reason == "too_uneven_weights"
    never = [row | {"chosen_action": "B", "propensity": 0.6} for row in ROWS]
    gone = answer(never, target=Table("a", "1", default={"A": 1.0}))
    assert [step.target_units for step in gone.steps] == [0.0] * 3
    assert len(gone.to_frame()) == 3


def bought(units, taken="AB", index=1):
    """A log in which so many users bought, at one decision and after one of these actions first."""
    rows = [row | {"reward": 0.0} for row in logged(400, 2)]
    able = [row["unit_id"] for row in rows[::2] if row["chosen_action"] in taken][:units]
    for row in rows:
        if row["unit_id"] in able and row["decision_index"] == index:
            row["reward"] = 5.0 + row["unit_id"]
    return rows


def test_a_few_uncommon_rewards_are_not_enough_under_either_policy():
    equal = {"target": LOGGER, "reference": LOGGER}
    few = answer(bought(9), **equal)
    assert (few.finding, few.reason) == ("unavailable", "rare_rewards")
    assert (few.diff, few.p_value, few.target, few.steps[0].target) == (None,) * 4
    assert answer(bought(10), **equal).reason is None
    always = Table("b", "1", default={"B": 1.0})
    for index in (1, 2):  # after A, the policy that always takes B is no longer followed
        log = bought(100, "A", index)
        assert answer(log, **equal).reason is None
        assert answer(log, target=always, reference=OLD).reason == "rare_rewards"
        assert answer(log, target=OLD, reference=always).reason == "rare_rewards"
    by_action = [row | {"reward": float(row["chosen_action"] == "B")} for row in logged(200, 1)]
    by_action.sort(key=lambda row: row["reward"])
    for log in (by_action, by_action[:110]):  # B earns 1 for certain, in most rows or in few
        assert answer(log, target=always, reference=OLD).reason == "rare_rewards"


def test_times_are_compared_as_moments_and_a_reward_may_be_final_at_once():
    west, east = (dt.timezone(dt.timedelta(hours=hours)) for hours in (-9, 9))
    rows = []
    for row in ROWS:  # at the second decision the clock shows less than at the first
        at = row["decision_time"].astimezone(west if row["decision_index"] == 2 else dt.UTC)
        rows.append(row | {"decision_time": at, "reward_observation_boundary": at})
    assert numbers(answer(rows)) == numbers(answer())
    rows[1]["decision_time"] = rows[0]["decision_time"].astimezone(east)  # more, at one moment
    with pytest.raises(incr.InvalidData) as caught:
        answer(rows, closed=None)
    assert caught.value.field == "time"


def test_a_table_answers_by_its_context_column():
    plans = Table(
        "p",
        "1",
        {None: {"A": 1}, ("x", 1): {"B": 1.0}},
        default={"A": 0.5, "B": 0.5},
        context_key="k",
    )
    asked = {"none": None, "listed": ["x", 1], "other": 7, "nested": {"a": 1}}
    chances = {name: plans.probability("A", {"k": value}) for name, value in asked.items()}
    assert chances == {"none": 1.0, "listed": 0.0, "other": 0.5, "nested": 0.5}
    assert plans.probability("Z", {}) == 0.0
    copied = Table(**json.loads(json.dumps(plans.to_dict())))
    assert copied == plans == pickle.loads(pickle.dumps(plans))
    numbered = Table("p", "1", {1: {"A": 1.0}, "1": {"B": 1.0}})
    assert Table(**json.loads(json.dumps(numbered.to_dict()))) == numbered


def test_a_policy_may_be_any_object_and_look_at_every_context_column():
    class Rule:
        policy_id, version = "rule", "3"

        def probability(self, action, context):
            likely = 0.8 if context["x"] and context["plan"] is None else 0.4
            return likely if action == "A" else 1 - likely

    rows = [row | {"plan": None if row["unit_id"] % 2 else "pro"} for row in ROWS]
    found = answer(rows, target=Rule(), context=["x", "plan"])
    assert found.diff == pytest.approx(
        np.mean([step[0] for step in by_hand(rows, Rule())]) - answer().reference, rel=1e-9
    )


def test_contexts_that_only_python_calls_equal_are_asked_for_apart():
    class Rule:
        policy_id, version = "rule", "1"

        def probability(self, action, context):
            return 0.8 if (action == "A") is (context["x"] is True) else 0.2

    rows = [row | {"x": True if row["unit_id"] % 2 else 1} for row in ROWS]
    wanted = np.mean([step[0] for step in by_hand(rows, Rule())])
    assert answer(rows, target=Rule()).target == pytest.approx(wanted, rel=1e-12)


def changed(at=1, **fields):
    return [*ROWS[:at], ROWS[at] | fields, *ROWS[at + 1 :]]


def without(name):
    return [{key: value for key, value in row.items() if key != name} for row in ROWS]


LOW = Table("logger", "v1", default={"A": 0.04, "B": 0.96})
HALVES = {"A": 0.5, "B": 0.5}
BAD_LOGS = [
    (without("reward"), {}, "unknown_column", "reward"),
    (without("x"), {}, "unknown_column", "context"),
    (ROWS, {"unit": "user"}, "unknown_column", "unit"),
    (ROWS, {"batch": "wave"}, "unknown_column", "batch"),  # named, so it must be there
    ([], {}, "inconsistent_log", "log"),
    (changed(reward=None), {}, "missing_values", "reward"),
    (changed(reward=math.nan), {}, "missing_values", "reward"),
    (changed(reward=math.inf), {}, "out_of_range", "reward"),
    (changed(reward="1"), {}, "not_numeric", "reward"),
    (changed(unit_id=""), {}, "invalid_option", "unit"),
    (changed(0, unit_id="1"), {}, "ambiguous_labels", "unit"),
    (changed(chosen_action="C"), {}, "inconsistent_log", "action"),
    (changed(candidate_actions=["B", "A"]), {}, "inconsistent_log", "candidates"),
    (changed(propensity=ROWS[1]["propensity"] * (1 + 1e-7)), {}, "inconsistent_log", "propensity"),
    (
        [
            row | {"chosen_action": "A", "propensity": 1.0, "law": {"A": 1.0, "B": 0.0}}
            for row in ROWS
        ],
        {"logging": "law"},
        "inconsistent_log",
        "propensity",
    ),
    (changed(decision_index=1.5), {}, "inconsistent_log", "decision"),
    (changed(decision_index=1), {}, "inconsistent_log", "decision"),
    (changed(decision_index=math.inf), {}, "inconsistent_log", "decision"),
    (changed(decision_index=-1), {}, "inconsistent_log", "decision"),
    (ROWS[1:], {}, "inconsistent_log", "decision"),
    (ROWS, {"horizon": 2}, "inconsistent_log", "decision"),
    (changed(decision_time=START), {}, "inconsistent_log", "time"),
    (changed(decision_time=ROWS[0]["decision_time"]), {}, "inconsistent_log", "time"),
    (changed(decision_time="soon"), {}, "invalid_option", "time"),
    (changed(decision_time=dt.datetime(2026, 1, 1)), {}, "inconsistent_log", "time"),
    (changed(reward_observation_boundary=START), {}, "inconsistent_log", "closed"),
    (changed(logging_policy_version="v2"), {}, "unsupported", "version"),
    (changed(logging_policy_id="other"), {}, "unsupported", "logger"),
    (ROWS, {"logging": OLD}, "inconsistent_log", "logging"),
    (ROWS, {"logging": Table("logger", "v2", default=HALVES)}, "inconsistent_log", "logging"),
    (ROWS, {"logging": LOW}, "out_of_range", "propensity"),
    (changed(law={"A": 0.4}), {"logging": "law"}, "inconsistent_log", "logging"),
    (
        changed(law={"A": 0.4, "B": 0.6, "C": 0.0}),
        {"logging": "law"},
        "inconsistent_log",
        "logging",
    ),
    (changed(law={"A": 0.4, "B": 0.61}), {"logging": "law"}, "inconsistent_log", "logging"),
    (ROWS, {"logging": 7}, "invalid_option", "logging"),
    (ROWS, {"context": None}, "invalid_option", "context"),
]


@pytest.mark.parametrize(("rows", "given", "code", "field"), BAD_LOGS)
def test_a_log_that_cannot_be_weighted_is_refused(rows, given, code, field):
    with pytest.raises(incr.IncrError) as caught:
        read(rows, **({"logging": LOGGER, "context": "x"} | given))
    assert (caught.value.code, caught.value.field) == (code, field)
    assert caught.value.route


NOTED = {
    "time": "decision_time",
    "closed": "reward_observation_boundary",
    "logger": "logging_policy_id",
    "version": "logging_policy_version",
    "batch": "update_batch",
}


def numbers(found):
    return found.diff, found.se, found.p_value, found.steps


def test_a_keyword_names_each_column():
    names = {name: name for name in ("reward", "propensity")} | NOTED
    names |= {"unit": "unit_id", "decision": "decision_index"}
    names |= {"candidates": "candidate_actions", "action": "chosen_action"}
    own = {column: f"my {column}" for column in names.values()}
    rows = [{own.get(name, name): value for name, value in row.items()} for row in ROWS]
    found = answer(rows, **{role: own[column] for role, column in names.items()})
    assert found == answer()
    with pytest.raises(incr.InvalidData) as caught:
        bad = [rows[0] | {own["reward"]: None}, *rows[1:]]
        answer(bad, **{role: own[column] for role, column in names.items()})
    assert (caught.value.field, caught.value.value) == ("reward", "my reward")


def test_the_bookkeeping_may_be_absent_and_costs_only_its_checks():
    bare = [{k: v for k, v in row.items() if k not in NOTED.values()} for row in ROWS]
    found = answer(bare)
    assert numbers(found) == numbers(answer())
    assert (found.logging_policy, found.update_batches) == ("logger/v1", ())
    assert answer(bare, logging="law").logging_policy is None
    unversioned = without("logging_policy_version")
    assert answer(unversioned, logging="law").logging_policy == "logger"
    wrong = {
        "time": changed(decision_time=START),
        "closed": changed(reward_observation_boundary=START),
        "logger": changed(logging_policy_id="other"),
        "version": changed(logging_policy_version="v2"),
        "batch": changed(update_batch=None),
    }
    for role, rows in wrong.items():
        with pytest.raises(incr.IncrError) as caught:
            answer(rows)
        assert caught.value.field == role
        assert numbers(answer(rows, **{role: None})) == numbers(answer())
        assert numbers(answer([{k: v for k, v in row.items() if k != NOTED[role]} for row in rows]))


BAD_POLICIES = [
    (lambda: Table("p", "1", {0: {"A": 0.5, "B": 0.6}}), "invalid_option", "probabilities[0]"),
    (lambda: Table("p", "1", default={"A": 1.5, "B": -0.5}), "invalid_option", "default"),
    (lambda: Table("", "1", default=HALVES), "invalid_option", "policy_id"),
    (lambda: Table("p", "1", [1]), "invalid_option", "probabilities"),
    (lambda: answer(target=Table("p", "1", {0: HALVES})), "invalid_option", "probabilities"),
    (lambda: answer(target=Table("p", "1", default={"C": 1.0})), "invalid_option", "target"),
    (lambda: answer(reference="old"), "invalid_option", "reference"),
    (lambda: answer(alpha=1.0), "out_of_range", "alpha"),
    (lambda: compare(ROWS, NEW, OLD), "invalid_option", "trace"),
]


@pytest.mark.parametrize(("call", "code", "field"), BAD_POLICIES)
def test_a_policy_that_cannot_be_asked_is_refused(call, code, field):
    with pytest.raises(incr.IncrError) as caught:
        call()
    assert (caught.value.code, caught.value.field) == (code, field)
    assert caught.value.route


def test_an_action_the_logger_never_takes_is_out_of_reach():
    law = {"A": 0.4, "B": 0.6, "C": 0.0}
    rows = [row | {"candidate_actions": list(law), "law": law} for row in ROWS]
    assert answer(rows, logging="law").diff == answer().diff
    tries = Table("tries", "1", {0: law}, default={"A": 0.4, "B": 0.5, "C": 0.1})
    for given in ({"target": tries}, {"reference": tries}):
        with pytest.raises(incr.Unsupported) as caught:
            answer(rows, logging="law", **given)
        assert caught.value.details["decisions"] == sum(row["x"] for row in rows)


def test_intervals_cover_a_known_difference():
    """After B the context 1 is likelier, so a policy also changes what it will meet."""

    def value(policy):
        likely, total = 0.5, 0.0
        for _ in range(3):
            chance = [policy.probability("B", {"x": x}) for x in (0, 1)]
            takes = (1 - likely) * chance[0] + likely * chance[1]
            total += likely + 2.0 * takes
            likely = 0.3 + 0.4 * takes
        return total / 3

    truth = value(NEW) - value(OLD)
    found = [answer(logged(120, 3, seed)) for seed in range(150)]
    covered = sum(one.diff_lower <= truth <= one.diff_upper for one in found)
    assert 134 <= covered <= 150  # 142.5 +- 3 standard errors
    error = np.array([one.diff - truth for one in found])
    assert abs(error.mean()) < 3 * error.std() / math.sqrt(150)


def test_the_namespace():
    assert incr.logged_policy is logged_policy
