"""Assignment and bandit weights: the published protocol, and chances anyone can draw."""

import copy
import dataclasses
import hashlib
import json
import math
import pickle
import random
import re
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from scipy import stats

import increment as incr
from increment import assignment
from increment.assignment import bandit_weights
from increment.cells import Note

FULL = 10_000


def arms(**weights):
    return [{"key": key, "weight_bps": weight} for key, weight in weights.items()]


CONFIG = {
    "protocol": 1,
    "revision": "launch/β",
    "experiments": [
        {"key": "cart", "enrollment_bps": 3000, "arms": arms(treatment=7500, control=2500)},
        {"key": "smart", "enrollment_bps": 6000, "arms": arms(é=1000, b=2000, a=7000)},
        {"key": "e", "enrollment_bps": 5000, "arms": arms(treatment=7500, control=2500)},
        {"key": "zero", "enrollment_bps": 0, "arms": arms(x=1, y=9999)},
        {"key": "all", "enrollment_bps": 10_000, "arms": arms(x=9999, y=1)},
    ],
    "layers": [
        {
            "key": "checkout",
            "ranges": [
                {"experiment": "smart", "start_bps": 6000, "end_bps": 9000},
                {"experiment": "cart", "start_bps": 1000, "end_bps": 6000},
            ],
        },
        {"key": "empty", "ranges": []},
    ],
    "holdouts": [{"key": "shopping", "held_out_bps": 1000, "targets": ["checkout", "all"]}],
}
UNITS = [f"user-{i}" for i in range(400)] + ["", " 7", "7"][1:] + ["漢字"]


def bucket(*parts, pair=b""):
    """The published draw, written out."""
    body = b"increment.alloc.v1\0"
    for part in parts:
        body += len(part.encode()).to_bytes(4, "big") + part.encode()
    body += pair
    for attempt in range(9):
        word = int(hashlib.sha256(body + attempt.to_bytes(4, "big")).hexdigest()[:8], 16)
        if word < 4_294_960_000:
            return word % FULL


def expected(config, target, unit):
    """The published decision: holdout, layer, enrollment, arm, each by its own draw."""
    held = next((h for h in config["holdouts"] if target in h["targets"]), None)
    record = {"protocol": 1, "revision": config["revision"], "target": target, "membership": None}
    record |= dict.fromkeys(("experiment", "arm")) | {"status": "unallocated"}
    record |= dict.fromkeys(("layer_bps", "enrollment_bps", "arm_bps"))
    if held:
        out = bucket("holdout", held["key"], unit) < held["held_out_bps"]
        record["membership"] = {
            "protocol": 1,
            "revision": config["revision"],
            "holdout": held["key"],
            "group": "held_out" if out else "eligible",
            "group_bps": held["held_out_bps"] if out else FULL - held["held_out_bps"],
        }
        if out:
            return record | {"status": "held_out"}
    width, name = FULL, target
    for layer in config["layers"]:
        if layer["key"] == target:
            at, name = bucket("layer", target, unit), None
            for part in layer["ranges"]:
                if part["start_bps"] <= at < part["end_bps"]:
                    name, width = part["experiment"], part["end_bps"] - part["start_bps"]
    if name is None:
        return record
    one = next(e for e in config["experiments"] if e["key"] == name)
    record |= {"experiment": name, "layer_bps": width, "enrollment_bps": one["enrollment_bps"]}
    if bucket("enroll", name, unit) >= one["enrollment_bps"]:
        return record | {"status": "not_enrolled"}
    at = bucket("arm", name, unit)
    for arm in sorted(one["arms"], key=lambda arm: arm["key"].encode()):
        if at < arm["weight_bps"]:
            return record | {
                "status": "assigned",
                "arm": arm["key"],
                "arm_bps": arm["weight_bps"],
            }
        at -= arm["weight_bps"]


def edited(path, value):
    """The configuration with one place changed; an Ellipsis removes it."""
    config = copy.deepcopy(CONFIG)
    node = config
    for step in path[:-1]:
        node = node[step]
    if value is ...:
        del node[path[-1]]
    else:
        node[path[-1]] = value
    return config


@pytest.mark.parametrize("target", ["checkout", "empty", "all"])
def test_every_unit_gets_what_the_published_protocol_says(target):
    compiled = assignment.compile(CONFIG)
    records = [one.to_dict() for one in compiled.assign_all(target, UNITS)]
    wanted = [expected(CONFIG, target, unit) for unit in UNITS]
    assert [json.dumps(record) for record in records] == [json.dumps(one) for one in wanted]
    assert compiled.assign(target, UNITS[0]).to_dict() == records[0]
    if target == "checkout":
        statuses = {record["status"] for record in records}
        assert statuses == {"held_out", "unallocated", "not_enrolled", "assigned"}
        for unit, record in zip(UNITS, records, strict=True):
            assert compiled.holdout("shopping", unit).to_dict() == record["membership"]


def test_the_arms_of_an_experiment_whether_or_not_it_is_in_a_layer():
    compiled = assignment.compile(CONFIG)
    for experiment, target in (("cart", "checkout"), ("smart", "checkout"), ("e", "e")):
        found = [expected(CONFIG, target, unit) for unit in UNITS]
        wanted = [one["arm"] if one["experiment"] == experiment else None for one in found]
        assert compiled.arms(experiment, UNITS) == wanted and len({*wanted}) > 2
    with pytest.raises(incr.InvalidArgument) as caught:
        compiled.arms("checkout", UNITS)
    assert caught.value.field == "experiment" and "cart" in str(caught.value)


def test_a_word_that_would_favour_low_buckets_is_drawn_again():
    """The published vector: the first draw is refused, the second gives 1168."""
    compiled = assignment.compile(edited(("experiments", 2, "enrollment_bps"), 1169))
    assert compiled.assign("e", "1285995").status == "assigned"
    compiled = assignment.compile(edited(("experiments", 2, "enrollment_bps"), 1168))
    assert compiled.assign("e", "1285995").status == "not_enrolled"


def test_order_and_later_edits_change_nothing_and_a_ramp_keeps_every_member():
    config = copy.deepcopy(CONFIG)
    compiled = assignment.compile(config)
    before = compiled.assign_all("checkout", UNITS)
    for name in ("experiments", "layers"):
        config[name].reverse()
    config["experiments"][-1]["arms"].reverse()
    config["layers"][-1]["ranges"].reverse()
    assert assignment.compile(config).assign_all("checkout", UNITS) == before
    config["experiments"].clear()
    assert compiled.assign_all("checkout", UNITS) == before
    assert pickle.loads(pickle.dumps(compiled)).assign_all("checkout", UNITS) == before
    ramped = assignment.compile(edited(("experiments", 0, "enrollment_bps"), 9000.0))
    for old, new in zip(before, ramped.assign_all("checkout", UNITS), strict=True):
        assert old.arm is None or old.arm == new.arm


FIRST = ("experiments", 0)
RANGE = ("layers", 0, "ranges", 1)
HELD = ("holdouts", 0)
BAD_CONFIGS = [
    (("protocol",), 2, "protocol"),
    (("protocol",), True, "protocol"),
    (("revision",), "", "revision"),
    (("layers",), ..., "config"),
    (("salt",), "x", "config"),
    (("experiments",), {}, "experiments"),
    (FIRST, None, "experiments[0]"),
    ((*FIRST, "salt"), 1, "experiments[0]"),
    ((*FIRST, "key"), "smart", "experiments[1].key"),
    ((*FIRST, "key"), "a\ud800", "experiments[0].key"),
    ((*FIRST, "enrollment_bps"), 10_001, "experiments[0].enrollment_bps"),
    ((*FIRST, "enrollment_bps"), 0.5, "experiments[0].enrollment_bps"),
    ((*FIRST, "arms"), arms(a=FULL), "experiments[0].arms"),
    ((*FIRST, "arms"), arms(a=5000, b=4999), "experiments[0].arms"),
    ((*FIRST, "arms"), arms(a=FULL, b=0), "experiments[0].arms[1].weight_bps"),
    ((*FIRST, "arms"), arms(a=5000) * 2, "experiments[0].arms[1].key"),
    (("layers", 0, "key"), "e", "layers[0].key"),
    ((*RANGE, "experiment"), "nope", "layers[0].ranges[1].experiment"),
    ((*RANGE, "experiment"), "smart", "layers[0].ranges[1].experiment"),
    ((*RANGE, "start_bps"), 6000, "layers[0].ranges[1]"),
    ((*RANGE, "end_bps"), 6001, "layers[0].ranges"),
    (("holdouts",), None, "holdouts"),
    ((*HELD, "key"), "checkout", "holdouts[0].key"),
    ((*HELD, "held_out_bps"), -1, "holdouts[0].held_out_bps"),
    ((*HELD, "targets"), [], "holdouts[0].targets"),
    ((*HELD, "targets", 0), "cart", "holdouts[0].targets[0]"),
    ((*HELD, "targets", 0), "all", "holdouts[0].targets[1]"),
]


@pytest.mark.parametrize(("path", "value", "field"), BAD_CONFIGS)
def test_a_fault_in_the_configuration_is_refused_where_it_is(path, value, field):
    with pytest.raises(incr.InvalidDefinition) as caught:
        assignment.compile(edited(path, value))
    assert (caught.value.code, caught.value.field) == ("invalid_definition", field)
    assert field in caught.value.route


@pytest.mark.parametrize(
    ("ask", "field"),
    [
        (lambda compiled: compiled.assign("cart", "u"), "target"),  # through its layer only
        (lambda compiled: compiled.assign("nope", "u"), "target"),
        (lambda compiled: compiled.holdout("checkout", "u"), "holdout"),
        (lambda compiled: compiled.assign("e", "secret\ud800"), "unit"),
        (lambda compiled: compiled.assign("e", ""), "unit"),
        (lambda compiled: compiled.assign_all("e", ["u", 7]), "unit"),
        (lambda compiled: compiled.assign("secret", "e"), "target"),  # the two mixed up
    ],
)
def test_an_unknown_target_or_unit_is_refused_without_repeating_an_id(ask, field):
    with pytest.raises(incr.InvalidArgument) as caught:
        ask(assignment.compile(CONFIG))
    assert (caught.value.code, caught.value.field) == ("invalid_option", field)
    assert caught.value.route and "secret" not in str(caught.value)


# Bandit weights


def number(n, mean, sd=None):
    return {"n": n, "mean": mean, "sd": sd}


def rate(n, successes):
    return {"n": n, "successes": successes}


GUIDE = {
    "opus": {"cost": number(33, 8.93, 9.50), "clean": rate(33, 33)},
    "haiku": {"cost": number(80, 0.23, 0.20), "clean": rate(80, 75)},
}
BAR = {"clean": {"at_least": 0.90}}


def test_the_guides_example():
    found = bandit_weights(GUIDE, minimize="cost", require=BAR)
    assert found.to_dict() == {
        "revision": "bandit-c78295e05fd2aba6",
        "arms": arms(haiku=8644, opus=1356),
        "chance_clears_bar": {"haiku": 0.9048, "opus": 0.9992},
        "chance_right_pick": {"haiku": 0.9049, "opus": 0.0951},
        "even_bps": 1000,
        "steered": arms(haiku=9049, opus=951),
        "expected": {"haiku": 0.23, "opus": 8.93},
        "notes": [],
    }
    experiment = {"key": "model", "enrollment_bps": FULL, "arms": found.arms}
    config = CONFIG | {"experiments": [experiment], "layers": [], "holdouts": []}
    assert assignment.compile(config).assign("model", "task-118").arm == "haiku"


def test_the_steered_weights_and_the_even_share_give_the_arms():
    found = bandit_weights(GUIDE, minimize="cost", require=BAR)
    steered = {one["key"]: one["weight_bps"] for one in found.steered}
    assert found.even_bps == 1000 and sum(steered.values()) == FULL
    chances = found.chance_right_pick
    assert list(steered.values()) == pytest.approx([FULL * chances[k] for k in steered], abs=1.5)
    for arm in found.arms:  # an even tenth, then the steered weights, is the published weight
        both = 1000 / len(steered) + 0.9 * steered[arm["key"]]
        assert arm["weight_bps"] == pytest.approx(both, abs=2.0)  # the two lists are rounded apart
    lost = bandit_weights({"a": {"y": rate(1000, 900)}, "b": {"y": rate(1000, 100)}}, maximize="y")
    assert lost.steered == arms(a=9999, b=1)  # no arm is steered to nothing
    swapped = bandit_weights(
        {"a": {"y": rate(1000, 100)}, "b": {"y": rate(1000, 900)}}, maximize="y"
    )
    assert swapped.steered == arms(a=1, b=9999)
    four = dict(zip("abcd", (900, 900, 100, 100), strict=True))
    tied = bandit_weights({k: {"y": rate(1000, n)} for k, n in four.items()}, maximize="y")
    assert tied.steered == arms(a=4999, b=4999, c=1, d=1)  # a point from each leader in turn


def test_the_expected_value_is_the_centre_of_what_the_rule_believes():
    found = bandit_weights({"a": {"y": rate(40, 30)}, "b": {"y": rate(0, 0)}}, maximize="y")
    assert found.expected == {"a": pytest.approx(30.5 / 41), "b": None}
    found = bandit_weights({k: {"y": number(*v)} for k, v in NUMBERS.items()}, minimize="y")
    start = (40 * 1.0 + 12 * 1.2 + 4 * 0.7) / 56  # nine results or fewer lean on the rest
    assert found.expected == pytest.approx({"a": 1.0, "b": 1.2, "c": (start + 4 * 0.7) / 5})


def test_the_javascript_guide_shows_what_its_configuration_gives():
    """The SDK follows the same protocol, so Python can check what the guide prints."""
    guide = Path(__file__).parents[1] / "docs/guides/assign-experiments.md"
    page = guide.read_text(encoding="utf-8")
    (config,) = re.findall(r"^```json\n(.*?)^```$", page, re.MULTILINE | re.DOTALL)
    ran = re.findall(r"^```js\n(.*?)^```\n```text\n(.*?)^```$", page, re.MULTILINE | re.DOTALL)
    (choose, chosen), (ask, group) = ran
    compiled = assignment.compile(json.loads(config))
    (target,) = re.findall(r"decide\('(.+?)'", choose)
    users = re.findall(r"'(user-\d+)'", choose)
    found = [(user, compiled.assign(target, user)) for user in users]
    assert [f"{user} {one.status} {one.arm or 'null'}" for user, one in found] == (
        chosen.splitlines()
    )
    (asked,) = re.findall(r"holdoutMembership\('(.+?)', '(.+?)'\)", ask)
    assert compiled.holdout(*asked).group == group.strip()


def drawn(goal, bar, at, *, lower, at_least):
    """The chance to be the right pick, over a million draws of every arm's true average."""
    rng = np.random.default_rng(5)
    averages = np.array([one.rvs(10**6, random_state=rng) for one in goal])
    best = np.where(lower, averages, -averages)
    if bar:
        on_bar = np.array([one.rvs(10**6, random_state=rng) for one in bar])
        short = at - on_bar if at_least else on_bar - at
        best = np.where((short <= 0).any(axis=0), np.where(short <= 0, best, np.inf), short)
    return np.bincount(best.argmin(axis=0), minlength=len(goal)) / 10**6


NUMBERS = {"a": (40, 1.0, 0.5), "b": (12, 1.2, 0.7), "c": (4, 0.7, 0.6)}


def believed(at=None):
    """The Student t of each arm of NUMBERS: its own from ten results, else an update of the rest."""
    n, mean, sd = map(np.array, zip(*NUMBERS.values(), strict=True))
    average = (n * mean).sum() / n.sum()
    spread = ((n - 1) * sd**2 + n * (mean - average) ** 2).sum() / (n.sum() - 1)
    start = average if at is None else at
    own = [stats.t(n[k] - 1, mean[k], sd[k] / math.sqrt(n[k])) for k in (0, 1)]
    shape, rate_ = 1 + 4 / 2, spread + 3 * 0.6**2 / 2 + 4 * (0.7 - start) ** 2 / (2 * 5)
    borrowed = stats.t(2 * shape, (start + 4 * 0.7) / 5, math.sqrt(rate_ / (shape * 5)))
    return [*own, borrowed]


@pytest.mark.parametrize(
    ("numbers_first", "side", "lower"),
    [
        (True, None, True),
        (False, None, False),
        (True, "at_least", False),
        (False, "at_least", True),
        (True, "at_most", False),
        (False, "at_most", False),
    ],
)
def test_the_chances_are_those_of_the_stated_model(lower, side, numbers_first):
    """Rates start from one imaginary result: half a success, or on the bar's metric the bar."""
    counts = {"a": (40, 30), "b": (12, 10), "c": (0, 0)}
    at = None if side is None else 0.8

    def rates(start):
        return [stats.beta(start + y, 1 - start + n - y) for n, y in counts.values()]

    results = {k: {"num": number(*NUMBERS[k]), "yes": rate(*counts[k])} for k in NUMBERS}
    goal, other = ("num", "yes") if numbers_first else ("yes", "num")
    on_goal = believed() if numbers_first else rates(0.5)
    on_bar = side and (rates(at) if numbers_first else believed(at))
    wanted = drawn(on_goal, on_bar, at, lower=lower, at_least=side == "at_least")
    given = {"minimize" if lower else "maximize": goal}
    given |= {"require": {other: {side: at}}} if side else {}
    found = bandit_weights(results, **given)
    assert list(found.chance_right_pick.values()) == pytest.approx(wanted, abs=2.5e-3)
    weights = [arm["weight_bps"] for arm in found.arms]
    assert sum(weights) == FULL
    chances = np.array(list(found.chance_right_pick.values()))
    assert weights == pytest.approx(FULL * (0.1 / 3 + 0.9 * chances), abs=1.5)
    if side is None:
        assert found.chance_clears_bar is None
        return
    clears = [one.sf(at) if side == "at_least" else one.cdf(at) for one in on_bar]
    clears[2] = None if numbers_first else clears[2]  # an arm with no result there says nothing
    assert list(found.chance_clears_bar.values()) == pytest.approx(clears, abs=6e-5)


def test_equal_arms_tie_and_every_arm_keeps_its_share_of_the_even_tenth():
    same = {f"m{i:02}": {"y": number(20, 3.7, 0.4)} for i in range(10)}
    assert {arm["weight_bps"] for arm in bandit_weights(same, minimize="y").arms} == {1000}
    flat = {key: {"y": number(n, 5.0, 0.0)} for key, n in {"a": 9, "b": 9, "c": 9}.items()}
    found = bandit_weights(flat, maximize="y").arms
    assert found == arms(a=3334, b=3333, c=3333)  # the odd point goes to the first key
    lost = {"a": {"y": rate(10**6, 0)}, "b": {"y": rate(10**6, 10**6)}}
    assert bandit_weights(lost, maximize="y").arms == arms(a=500, b=9500)
    for nothing in (rate(0, 0), number(0, None)):
        new = {"a": {"y": nothing}, "b": {"y": nothing}}
        assert bandit_weights(new, maximize="y").arms == arms(a=5000, b=5000)


def test_the_order_of_arms_the_unit_of_measure_and_an_offset_change_nothing():
    def weights(scale=1.0, offset=0.0, keys="abc"):
        table = {k: number(n, m * scale + offset, s * scale) for k, (n, m, s) in NUMBERS.items()}
        return bandit_weights({k: {"y": table[k]} for k in keys}, minimize="y")

    usual = weights()
    assert weights(keys="cab") == usual
    for other in (weights(scale=2.0**40), weights(offset=2.0**20)):
        assert [a["weight_bps"] for a in other.arms] == pytest.approx(
            [a["weight_bps"] for a in usual.arms], abs=1
        )
    # The overall average is taken about one arm's, or these would get 8226 and 1774.
    far = {
        "a": {"y": number(20, -1000000000.0000045, 6.591118608190266e-06)},
        "b": {"y": number(1, -999999999.9999828)},
    }
    assert bandit_weights(far, minimize="y").arms == arms(a=8251, b=1749)
    ten = {"a": {"y": number(10**9, 1.0, 1.0)}, "b": {"y": number(10**9, 1.00002, 1.0)}}
    normal = stats.norm.cdf(2e-5 / math.sqrt(2e-9))
    assert bandit_weights(ten, maximize="y").chance_right_pick["b"] == pytest.approx(
        normal, abs=2e-4
    )


def test_ten_results_are_an_arms_own_and_nine_borrow_from_the_rest():
    """The guide's table: the same mean and spread, from one result fewer."""

    def chance(n):
        mini = {"mini": {"cost": number(n, 0.10, 0.08)}}
        return bandit_weights(GUIDE | mini, minimize="cost").chance_right_pick["mini"]

    assert (chance(9), chance(10)) == (0.4477, 0.9993)


def test_equal_arms_differ_by_the_odd_point_only():
    """Each arm's own sum can differ in the last digit, which must not say who gets the point."""
    one = {"cost": number(16, 5.63, 2.76), "clean": rate(1, 0)}
    two = {"cost": number(4, 2.92, 2.26), "clean": rate(27, 26)}
    other = {"cost": number(12, 7.55, 1.45), "clean": rate(16, 13)}
    results = {"a": one, "b": one, "c": two, "d": other, "e": two}
    found = bandit_weights(results, minimize="cost", require=BAR).arms
    assert found == arms(a=215, b=215, c=4680, d=211, e=4679)


def test_results_that_are_all_the_same_are_no_difference():
    noisy = number(20, 0.10000000000000002, 1.4e-17)  # twenty times 0.1, as floats add it up
    results = {"a": {"y": noisy}, "b": {"y": number(33, 0.1, 0.0)}}
    assert bandit_weights(results, minimize="y").arms == arms(a=5000, b=5000)
    # Away from the bar, the distance to it is the only spread there is.
    results = {k: {"c": number(9, 1.0, 0.1), "m": number(3, 0.1, 0.0)} for k in "ab"}
    found = bandit_weights(results, minimize="c", require={"m": {"at_most": 0.3}})
    scale = math.sqrt((0.2**2 + 3 * 0.2**2 / 8) / (2.5 * 4))
    clears = stats.t(5).cdf((0.3 - 0.15) / scale)
    assert found.chance_clears_bar["a"] == pytest.approx(clears, abs=6e-5)


def test_the_revision_names_the_arms_and_weights_as_published():
    found = bandit_weights({"é/": {"y": rate(0, 0)}, 'a"': {"y": rate(0, 0)}}, maximize="y")
    text = '[{"key":"a\\"","weight_bps":5000},{"key":"é/","weight_bps":5000}]'
    assert found.revision == "bandit-" + hashlib.sha256(text.encode()).hexdigest()[:16]


def test_constant_results_are_not_read_as_certain():
    """Arms with no spread keep a millionth of the spread of all, or the rounding of their mean."""
    results = {"a": number(50, 1.0, 0.0), "b": number(50, 1.0001, 0.0), "c": number(50, 1000, 1)}
    found = bandit_weights({k: {"y": v} for k, v in results.items()}, minimize="y")
    pooled = math.sqrt((49 * 1 + 2 * 50 * 333**2 + 50 * 666**2) / 149)
    scale = 1e-6 * pooled / math.sqrt(50)
    gap = stats.t(49).rvs((2, 400_000), random_state=3) * scale
    assert 0.6 < found.chance_right_pick["a"] < 0.95
    wanted = np.mean(1.0 + gap[0] < 1.0001 + gap[1])
    assert found.chance_right_pick["a"] == pytest.approx(wanted, abs=0.004)


def with_(arm, metric, **fields):
    results = copy.deepcopy(GUIDE)
    results[arm][metric] |= fields
    return results


GOAL = {"minimize": "cost", "require": BAR}
BAD_CALLS = [
    (GUIDE, {}, "missing_option", "minimize"),
    (GUIDE, {"minimize": "cost", "maximize": "clean"}, "conflicting_option", "minimize"),
    (GUIDE, {"minimize": 5}, "invalid_option", "minimize"),
    (GUIDE, {"minimize": "price"}, "unknown_metric", "minimize"),
    (GUIDE, {"minimize": "cost", "require": {"cost": {"at_most": 1}}}, "invalid_option", "require"),
    (GUIDE, {"minimize": "cost", "require": {"clean": 0.9}}, "invalid_option", "require.clean"),
    (
        GUIDE,
        {"minimize": "cost", "require": {"clean": {"at_least": 1}}},
        "out_of_range",
        "require.clean.at_least",
    ),
    ([GUIDE], GOAL, "invalid_option", "arms"),
    ("tasks.csv", GOAL, "invalid_option", "arms"),
    ({"opus": GUIDE["opus"]}, GOAL, "out_of_range", "arms"),
    (GUIDE | {7: GUIDE["opus"]}, GOAL, "invalid_option", "arms"),
    (GUIDE | {"new": None}, GOAL, "invalid_option", "arms.new"),
    (GUIDE | {"new": {"cost": number(0, 0)}}, GOAL, "missing_values", "arms.new"),
    (with_("opus", "clean", mean=1), GOAL, "invalid_option", "arms.opus.clean"),
    (
        GUIDE | {"new": {"cost": rate(1, 1)}},
        {"minimize": "cost"},
        "invalid_option",
        "arms.new.cost",
    ),
    (with_("opus", "cost", n=1.5), GOAL, "out_of_range", "arms.opus.cost.n"),
    (with_("opus", "cost", n=True), GOAL, "invalid_option", "arms.opus.cost.n"),
    (with_("opus", "clean", successes=34), GOAL, "out_of_range", "arms.opus.clean.successes"),
    (with_("opus", "cost", mean=math.nan), GOAL, "out_of_range", "arms.opus.cost.mean"),
    (with_("opus", "cost", sd=None), GOAL, "missing_values", "arms.opus.cost.sd"),
    (with_("opus", "cost", sd=-1), GOAL, "out_of_range", "arms.opus.cost.sd"),
]


@pytest.mark.parametrize(("results", "goal", "code", "field"), BAD_CALLS)
def test_results_or_a_goal_that_cannot_be_read_are_refused(results, goal, code, field):
    with pytest.raises(incr.IncrementError) as caught:
        bandit_weights(results, **goal)
    assert (caught.value.code, caught.value.field) == (code, field)
    assert caught.value.route


# A table of units in place of the sums

MODELS = ("haiku", "opus", "sonnet")
COSTS = [0.2, 0.4, 0.1, 0.3, 0.2, 0.5, 0.3, 0.1, 0.2, 0.4, 0.3, 0.2]  # haiku's
COSTS += [4.0, 9.0, 7.5, 6.0, 8.5, 5.0, 9.5, 7.0, 6.5, 8.0, 5.5, 7.0]  # opus's
COSTS += [1.5, 2.5, 1.0, 3.0, 2.0, 1.5, 2.5, 3.5, 1.0, 2.0, 1.5, 2.0]  # sonnet's
CLEAN = [1, 1, 0, 1, 1, 1, 1, 0, 1, 1, 1, 1]
CLEAN += [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
CLEAN += [1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1]
TASKS = pl.DataFrame(
    {
        "task_id": range(36),
        "model": [model for model in MODELS for _ in range(12)],
        "cost": COSTS,
        "clean": CLEAN,
    }
)
SAID = {
    "arm": "model",
    "unit": "task_id",
    "metrics": [incr.mean("cost"), incr.conversion("clean")],
}


def sums(table):
    """The mapping of a table, made with NumPy; a task without a cost is left out of the cost."""
    found = {}
    for model in sorted(set(table["model"])):
        rows = table.filter(pl.col("model") == model)
        cost, clean = rows["cost"].drop_nulls().to_numpy(), rows["clean"].to_numpy()
        spread = float(np.std(cost, ddof=1)) if len(cost) > 1 else None
        found[model] = {
            "cost": number(len(cost), float(np.mean(cost)) if len(cost) else 0.0, spread),
            "clean": rate(len(clean), int(clean.sum())),
        }
    return found


def agree(found, wanted):
    assert found.arms == wanted.arms and found.steered == wanted.steered
    assert found.chance_right_pick == pytest.approx(wanted.chance_right_pick, abs=1e-4)
    assert found.chance_clears_bar == pytest.approx(wanted.chance_clears_bar, abs=1e-4)
    assert found.expected == pytest.approx(wanted.expected)


@pytest.fixture
def tasks(library):
    return library(TASKS)


@pytest.fixture
def mapping():
    return sums(TASKS)


def test_a_table_its_summary_and_the_mapping_give_the_same_weights(tasks, mapping):
    wanted = bandit_weights(mapping, **GOAL)
    for found in (
        bandit_weights(tasks, **SAID, **GOAL),  # no control: a bandit has none
        bandit_weights(tasks, incr.Spec(**SAID), **GOAL),
        bandit_weights(incr.summarize(tasks, **SAID), **GOAL),
    ):
        agree(found, wanted)
        assert found.units == 36 and wanted.units is None
        assert found.to_dict()["units"] == 36 and "units" not in wanted.to_dict()


def test_an_arm_with_no_row_enters_through_the_design(tasks, mapping):
    design = incr.Randomized(allocation={"a_new": 1, "haiku": 1, "opus": 1, "sonnet": 1})
    found = bandit_weights(
        tasks,
        arm="model",
        unit="task_id",
        design=design,
        metrics=[incr.conversion("clean")],
        maximize="clean",
    )
    known = {k: {"clean": v["clean"]} for k, v in mapping.items()}
    # `a_new` sorts first, and the rule takes its path from the first arm: it must be read as yes or no
    wanted = bandit_weights({"a_new": {"clean": rate(0, 0)}} | known, maximize="clean")
    assert found.arms == wanted.arms and found.units == 36


def test_saved_totals_are_a_table_too(mapping):
    stats_ = [
        {"metric": metric, "arm": arm, **results}
        for arm, by_metric in mapping.items()
        for metric, results in by_metric.items()
    ]
    totals = incr.Summary.from_stats(
        pl.DataFrame(stats_), metrics=[incr.mean("cost"), incr.conversion("clean")]
    )
    agree(bandit_weights(totals, **GOAL), bandit_weights(mapping, **GOAL))


def test_tasks_without_a_cost_are_left_out_of_the_cost(library):
    gaps = TASKS.with_columns(
        pl.when(pl.col("task_id").is_in([1, 14])).then(None).otherwise("cost").alias("cost")
    )
    metrics = [incr.mean("cost", missing="skip"), incr.conversion("clean")]
    found = bandit_weights(library(gaps), arm="model", metrics=metrics, **GOAL)
    agree(found, bandit_weights(sums(gaps), **GOAL))


def test_an_arm_without_one_cost_is_an_arm_with_no_results():
    none = TASKS.with_columns(
        pl.when(pl.col("model") != "opus").then("cost").alias("cost")  # all of opus's are empty
    )
    metrics = [incr.mean("cost", missing="skip"), incr.conversion("clean")]
    found = bandit_weights(none, arm="model", metrics=metrics, **GOAL)
    agree(found, bandit_weights(sums(none), **GOAL))


def test_a_cap_is_applied_before_the_rule_sees_a_value(tasks):
    metrics = [incr.mean("cost", cap=5.0), incr.conversion("clean")]
    found = bandit_weights(tasks, arm="model", metrics=metrics, **GOAL)
    capped = TASKS.with_columns(pl.Series("cost", np.minimum(COSTS, 5.0)))
    agree(found, bandit_weights(sums(capped), **GOAL))


def test_a_note_of_the_summary_is_in_the_record_with_what_it_is_about():
    summary = incr.summarize(TASKS, **SAID)
    note = Note(
        "values_skipped",
        "two units without a value are left out",
        metric="cost",
        details={"units": 2},
    )
    found = bandit_weights(dataclasses.replace(summary, notes=(note,)), **GOAL)
    assert found.notes == (note,)
    assert found.to_dict()["notes"] == [
        {
            "code": "values_skipped",
            "message": "two units without a value are left out",
            "metric": "cost",
            "arm": None,
            "details": {"units": 2},
        }
    ]


def said(**changes):
    return SAID | GOAL | changes


def goal_of(metric):
    return said(metrics=[metric, incr.conversion("clean")])


def bar_of(metric):
    return said(metrics=[incr.mean("cost"), metric])


SHARES = incr.Randomized(allocation=dict.fromkeys(MODELS, 1))


class Unread:
    """In the place of a table: reading it would refuse it, as data."""


# Each is refused before any data is read: there is none here to read.
BAD_TABLE_CALLS = [
    (goal_of(incr.ratio("cost", "clean", name="cost")), "unsupported", "minimize"),
    (bar_of(incr.retention("clean", 7)), "unsupported", "require"),
    (goal_of(incr.mean("cost", covariate="past")), "unsupported", "covariate"),
    (goal_of(incr.mean("cost", prior=incr.bayes.Normal(0, 0.05))), "unsupported", "prior"),
    (goal_of(incr.mean("cost", days=7)), "unsupported", "days"),
    (bar_of(incr.conversion("clean", method="exact")), "unsupported", "method"),
    (goal_of(incr.mean("cost", better="lower", margin_lift=0.1)), "unsupported", "margin_lift"),
    (goal_of(incr.mean("cost", better="lower", margin_diff=0.1)), "unsupported", "margin_diff"),
    (said(by="clean_before"), "unsupported", "by"),
    (said(trend="daily"), "unsupported", "trend"),
    (
        said(
            design=SHARES, sequential=incr.Sequential(method="exact"), metrics=SAID["metrics"][1:]
        ),
        "unsupported",
        "sequential",
    ),
    (said(date="day"), "unsupported", "date"),
    (said(sequential="exact"), "unsupported", "sequential"),
    (said(design=incr.Encouragement(uptake="took", exclusion="none")), "unsupported", "design"),
    (said(design=incr.Randomized(cluster="team")), "unsupported", "cluster"),
    (said(minimize="price"), "unknown_metric", "minimize"),
    (said(require={"price": {"at_most": 1}}), "unknown_metric", "require"),
    (said(require={"clean": {"at_least": 90}}), "out_of_range", "require.clean.at_least"),
    (said(spec="cost"), "invalid_option", "spec"),
    (said(metric=[]), "invalid_option", "metric"),
    (said(alpha=0.01), "unsupported", "alpha"),
    (said(alternative="greater"), "unsupported", "alternative"),
    (said(fdr=0.2), "unsupported", "fdr"),
    (said(segment_correction="none"), "unsupported", "segment_correction"),
    (said(segment_fdr=0.2), "unsupported", "segment_fdr"),
    ({"spec": incr.Spec(**SAID, alpha=0.01)} | GOAL, "unsupported", "alpha"),
]


@pytest.mark.parametrize(("call", "code", "field"), BAD_TABLE_CALLS)
def test_what_a_bandit_cannot_use_is_refused_before_a_table_is_read(call, code, field):
    with pytest.raises(incr.IncrementError) as caught:
        bandit_weights(Unread(), **call)
    assert (caught.value.code, caught.value.field) == (code, field)
    assert caught.value.route


def test_a_sequential_test_with_no_design_is_refused_for_sequential():
    with pytest.raises(incr.IncrementError) as caught:
        bandit_weights(Unread(), **said(sequential=incr.Sequential(method="exact")))
    assert (caught.value.code, caught.value.field) == ("unsupported", "sequential")
    assert caught.value.route


def test_an_unknown_keyword_lists_only_the_keywords_a_bandit_takes():
    refused = {"by", "trend", "sequential", "date", "alpha", "alternative"}
    refused |= {"fdr", "segment_correction", "segment_fdr"}
    with pytest.raises(incr.IncrementError) as caught:
        bandit_weights(Unread(), **said(days=7))
    assert (caught.value.code, caught.value.field) == ("invalid_option", "days")
    assert not refused & set(caught.value.allowed)
    assert not any(f"{name}=" in caught.value.route for name in refused)


def lacking():
    return incr.Randomized(allocation={"haiku": 1, "opus": 1})


BAD_TABLES = [
    (TASKS, said(design=lacking()), "undeclared_arm", "allocation"),
    (TASKS.filter(model="haiku"), said(), "out_of_range", "arms"),
    (pl.concat([TASKS, TASKS[:1]]), said(), "duplicate_units", "unit"),
    (TASKS.lazy(), said(), "invalid_option", "arms"),
    (TASKS.with_columns(pl.col("cost") * 1e120), said(), "out_of_range", "metrics"),  # as §1.4
    (TASKS.with_columns(pl.col("model").replace("opus", "")), said(), "invalid_option", "arms"),
]


@pytest.mark.parametrize(("table", "call", "code", "field"), BAD_TABLES)
def test_a_table_that_gives_no_weights_is_refused(table, call, code, field):
    with pytest.raises(incr.IncrementError) as caught:
        bandit_weights(table, **call)
    assert (caught.value.code, caught.value.field) == (code, field)
    assert caught.value.route
    for refused in ("data=", "date="):  # the table is `arms` here, and a bandit reads no days
        assert refused not in caught.value.route


def test_a_summary_is_refused_the_keywords_of_a_test_between_arms():
    with pytest.raises(incr.IncrementError) as caught:
        bandit_weights(incr.summarize(TASKS, **SAID), **GOAL, alpha=0.01)
    assert (caught.value.code, caught.value.field) == ("unsupported", "alpha")
    assert caught.value.route


def test_a_summary_is_refused_what_it_does_not_hold():
    summary = incr.summarize(TASKS, **SAID)
    with pytest.raises(incr.IncrementError) as caught:
        bandit_weights(summary, minimize="absent")
    assert (caught.value.code, caught.value.field) == ("unknown_metric", "minimize")
    assert set(caught.value.allowed) == {"cost", "clean"}
    with pytest.raises(incr.IncrementError) as caught:  # its sums are of uncapped costs
        bandit_weights(summary, metrics=[incr.mean("cost", cap=5.0)], minimize="cost")
    assert (caught.value.code, caught.value.field) == ("unknown_metric", "metrics")
    stores = TASKS.with_columns(store=pl.col("task_id") // 2)
    clustered = incr.summarize(stores, **SAID, design=incr.Randomized(cluster="store"))
    with pytest.raises(incr.IncrementError) as caught:  # its sums count stores, not tasks
        bandit_weights(clustered, **GOAL)
    assert (caught.value.code, caught.value.field) == ("unsupported", "cluster")
    design = incr.Encouragement(uptake="clean", exclusion="none")
    encouraged = incr.summarize(TASKS, arm="model", metrics=[incr.mean("cost")], design=design)
    with pytest.raises(incr.IncrementError) as caught:  # as the table with that design is
        bandit_weights(encouraged, minimize="cost")
    assert (caught.value.code, caught.value.field) == ("unsupported", "design")


def test_saved_totals_without_a_spread_are_refused_as_sums_without_one_are():
    stats_ = pl.DataFrame(
        {"metric": ["cost"] * 2, "arm": ["a", "b"], "n": [12, 12], "mean": [1.0, 9.0]}
    ).with_columns(sd=pl.Series([0.5, None]))
    totals = incr.Summary.from_stats(stats_, metrics=[incr.mean("cost")])
    with pytest.raises(incr.IncrementError) as caught:
        bandit_weights(totals, minimize="cost")
    assert (caught.value.code, caught.value.field) == ("missing_values", "arms.b.cost.sd")


@pytest.mark.parametrize(
    ("given", "field"),
    [({"spec": incr.Spec()}, "spec"), ({"metrics": SAID["metrics"]}, "metrics")],
)
def test_a_mapping_takes_nothing_that_says_how_to_read_a_table(given, field, mapping):
    with pytest.raises(incr.IncrementError) as caught:
        bandit_weights(mapping, **GOAL, **given)
    assert (caught.value.code, caught.value.field) == ("conflicting_option", field)
    assert caught.value.route


def test_values_left_out_are_said_as_an_analysis_says_them():
    gaps = TASKS.with_columns(
        pl.when(pl.col("task_id").is_in([0, 1, 2, 3])).then(None).otherwise("cost").alias("cost")
    )
    metric = incr.mean("cost", missing="skip")
    found = bandit_weights(gaps, arm="model", metrics=[metric], minimize="cost")
    (note,) = found.notes
    # 4 of 36 are missing, 1.3 expected in an arm: too few to test whether the arms differ
    assert (note.code, note.metric) == ("values_skipped", "cost")
    assert note.details["missing"] == {"haiku": 4, "opus": 0, "sonnet": 0}
    assert note.details["units"] == {"haiku": 12, "opus": 12, "sonnet": 12}
    analyzed = incr.analyze(gaps, arm="model", control="haiku", metrics=[metric])
    assert {note.code} == {one.code for one in analyzed.notes if one.metric == "cost"}
    summary = incr.summarize(gaps, arm="model", metrics=[metric])
    assert bandit_weights(summary, minimize="cost").notes == found.notes


def test_values_cut_to_a_cap_are_said():
    metrics = [incr.mean("cost", cap=5.0)]
    found = bandit_weights(TASKS, arm="model", metrics=metrics, minimize="cost")
    assert [(note.code, note.metric) for note in found.notes] == [("values_limited", "cost")]


@pytest.mark.parametrize("role", ["arm", "unit", "exposed"])
def test_a_summary_made_from_another_column_is_refused(role):
    summary = incr.summarize(TASKS, **SAID)
    with pytest.raises(incr.IncrementError) as caught:
        bandit_weights(summary, **{role: "other"}, **GOAL)
    assert (caught.value.code, caught.value.field) == ("conflicting_option", role)


def test_an_arm_with_statistics_of_one_metric_only_is_refused_as_a_mapping_of_it_is():
    stats_ = pl.DataFrame(
        {
            "metric": ["cost"] * 3 + ["clean"] * 2,
            "arm": ["a", "b", "c", "a", "b"],
            "n": [20] * 5,
            "mean": [1.0, 2.0, 3.0, None, None],
            "sd": [0.5, 0.5, 0.5, None, None],
            "successes": [None, None, None, 19, 19],
        }
    )
    totals = incr.Summary.from_stats(stats_, metrics=[incr.mean("cost"), incr.conversion("clean")])
    with pytest.raises(incr.IncrementError) as caught:
        bandit_weights(totals, **GOAL)
    assert (caught.value.code, caught.value.field) == ("missing_values", "arms.c")
    assert caught.value.route


def test_a_table_of_one_arm_gives_weights_once_the_design_names_a_second():
    design = incr.Randomized(allocation={"haiku": 1, "new": 1})  # an arm without a row yet
    found = bandit_weights(TASKS.filter(model="haiku"), design=design, **SAID, **GOAL)
    assert [arm["key"] for arm in found.arms] == ["haiku", "new"]


def test_a_summary_says_nothing_about_a_metric_the_bandit_does_not_use():
    summary = incr.summarize(TASKS, **SAID)
    notes = tuple(Note("values_skipped", "left out", metric=name) for name in ("cost", "clean"))
    found = bandit_weights(dataclasses.replace(summary, notes=notes), maximize="clean")
    assert [note.metric for note in found.notes] == ["clean"]


def test_rows_by_day_give_weights_once_they_are_summarized():
    days = pl.concat([TASKS.with_columns(day=pl.lit(day)) for day in (1, 2)])
    summary = incr.summarize(days, **SAID, date="day")
    found = bandit_weights(summary, **GOAL)
    assert found.units == 36 and len(found.arms) == 3


LISTS = {"current": ["a", "b", "c", "d"], "candidate": ["b", "a", "e", "c"]}


def test_the_published_merges_are_what_is_shown_and_logged():
    page = Path(__file__).parents[1] / "docs/reference/assignment-v1-vectors.json"
    cases = json.loads(page.read_text("utf-8"))["cases"]
    blamed = {
        "allocation.invalid_target": ["experiment"],
        "allocation.invalid_unit": ["unit"],
        "allocation.invalid_request": ["request", "lists"],
    }
    for case in (one for one in cases if one["op"] == "interleave"):
        ask = [case[name] for name in ("target", "unit_id", "request", "lists")]
        if "error" in case:
            with pytest.raises(incr.InvalidArgument) as caught:
                assignment.interleave(*ask)
            assert caught.value.field in blamed[case["error"]]
        else:
            merged = assignment.interleave(*ask)
            assert merged.rows() == case["expected"]
            assert merged.shown == tuple(row["item"] for row in case["expected"])


def test_each_pair_is_ordered_by_the_published_draw_and_half_go_each_way():
    low = 0
    for n in range(4000):  # both pairs of LISTS fill two positions each: 0 and 1, 2 and 3
        items = assignment.interleave("ranking", "user-6", f"r{n}", LISTS).items
        for pair in (0, 1):
            at = bucket("interleave", "ranking", "user-6", f"r{n}", pair=pair.to_bytes(4, "big"))
            assert items[2 * pair].ranker == ("candidate" if at < 5000 else "current")
            low += at < 5000
    assert abs(low - 4000) < 135  # three standard errors of 8,000 fair coins


def test_the_top_of_a_merged_list_needs_only_the_top_of_each_list():
    rng = random.Random(1)
    for n in range(200):
        a, b, k = rng.sample("abcdefghij", 8), rng.sample("abcdefghij", 8), rng.randrange(1, 8)
        whole = assignment.interleave("e", "u", f"q{n}", {"x": a, "y": b}).shown
        top = assignment.interleave("e", "u", f"q{n}", {"x": a[:k], "y": b[:k]}).shown
        assert whole[:k] == top[:k]


@pytest.mark.parametrize(
    ("given", "field", "route"),
    [
        (("", "user-6", "req-81", LISTS), "experiment", "str(key)"),
        (("ranking", 90210, "req-81", LISTS), "unit", "str(id)"),
        (("ranking", "user-6", 90210, LISTS), "request", "str(id)"),
        (("ranking", "user-6", "req-81", {"user-6": ["a"]}), "lists", "lists={"),
        (("ranking", "user-6", "req-81", {"a": "user-6", "b": ["y"]}), "lists", "to_list()"),
        (("ranking", "user-6", "req-81", {"a": np.array(["x"]), "b": ["y"]}), "lists", "tolist()"),
        (("ranking", "user-6", "req-81", {"a": [90210], "b": ["y"]}), "lists", "str(item)"),
        (("ranking", "user-6", "req-81", {90210: ["x"], "b": ["y"]}), "lists", "str(item)"),
    ],
)
def test_a_merge_that_cannot_be_drawn_is_refused_without_repeating_an_id(given, field, route):
    with pytest.raises(incr.InvalidArgument) as caught:
        assignment.interleave(*given)
    assert (caught.value.code, caught.value.field) == ("invalid_option", field)
    assert route in caught.value.route
    assert not any(shown in str(caught.value) for shown in ("user-6", "90210"))
