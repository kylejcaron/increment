"""Assignment and bandit weights: the published protocol, and chances anyone can draw."""

import collections
import copy
import hashlib
import json
import math
import pickle
import random
import re
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

import increment as incr
from increment import assignment
from increment.assignment import bandit_weights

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


def bucket(stage, key, unit):
    """The published draw, written out."""
    body = b"increment.alloc.v1\0"
    for part in (stage, key, unit):
        body += len(part.encode()).to_bytes(4, "big") + part.encode()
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
    }
    experiment = {"key": "model", "enrollment_bps": FULL, "arms": found.arms}
    config = CONFIG | {"experiments": [experiment], "layers": [], "holdouts": []}
    assert assignment.compile(config).assign("model", "task-118").arm == "haiku"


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


LISTS = {"current": ["a", "b", "c", "d"], "candidate": ["b", "a", "e", "c"]}


def test_two_lists_are_merged_as_the_published_rule_says():
    merged = assignment.interleave("ranking", "user-6", "req-81", LISTS)
    assert merged.shown == ("a", "b", "c", "e", "d")
    assert [tuple(item) for item in merged.items] == [
        ("a", 0, "current", 0),
        ("b", 1, "candidate", 0),
        ("c", 2, "current", 1),
        ("e", 3, "candidate", 1),
        ("d", 4, None, None),
    ]
    logged = {"experiment": "ranking", "request": "req-81"}
    assert merged.rows()[1] == logged | {
        "item": "b",
        "position": 1,
        "ranker": "candidate",
        "pair": 0,
    }
    assert merged.rows()[4] == logged | {"item": "d", "position": 4, "ranker": None, "pair": None}
    again = assignment.interleave("ranking", "user-6", "req-84", LISTS)
    assert again.shown == ("b", "a", "e", "c", "d")


def coin(experiment, unit, request, pair):
    """The published draw for a competing pair, written out as `bucket` is above."""
    body = b"increment.alloc.v1\0"
    for part in ("interleave", experiment, unit, request):
        body += len(part.encode()).to_bytes(4, "big") + part.encode()
    body += pair.to_bytes(4, "big")
    for attempt in range(9):
        word = int(hashlib.sha256(body + attempt.to_bytes(4, "big")).hexdigest()[:8], 16)
        if word < 4_294_960_000:
            return word % FULL


def test_each_pair_is_ordered_by_the_published_draw_and_half_go_each_way():
    first, drawn = collections.Counter(), collections.Counter()
    for n in range(4000):  # both pairs of LISTS fill two positions each: 0 and 1, 2 and 3
        items = assignment.interleave("ranking", "user-6", f"r{n}", LISTS).items
        first.update(item.ranker for item in items[:4] if item.position % 2 == 0)
        low = (coin("ranking", "user-6", f"r{n}", pair) < 5000 for pair in (0, 1))
        drawn.update("candidate" if one else "current" for one in low)  # "candidate" sorts first
    assert first == drawn
    assert abs(first["current"] - 4000) < 135  # three standard errors of 8,000 fair coins


def test_the_top_of_a_merged_list_needs_only_the_top_of_each_list():
    rng = random.Random(1)
    for n in range(200):
        a, b, k = rng.sample("abcdefghij", 8), rng.sample("abcdefghij", 8), rng.randrange(1, 8)
        whole = assignment.interleave("e", "u", f"q{n}", {"x": a, "y": b}).shown
        top = assignment.interleave("e", "u", f"q{n}", {"x": a[:k], "y": b[:k]}).shown
        assert whole[:k] == top[:k]


@pytest.mark.parametrize(
    ("given", "field"),
    [
        (("", "user-6", "req-81", LISTS), "experiment"),
        (("ranking", "\ud800", "req-81", LISTS), "unit"),
        (("ranking", 90210, "req-81", LISTS), "unit"),
        (("ranking", "user-6", "", LISTS), "request"),
        (("ranking", "user-6", 90210, LISTS), "request"),
        (("ranking", "user-6", "req-81", {"current": ["a"]}), "lists"),
        (("ranking", "user-6", "req-81", {"a": ["x"], "b": ["y"], "c": ["z"]}), "lists"),
        (("ranking", "user-6", "req-81", {"a": [1], "b": ["y"]}), "lists"),
        (("ranking", "user-6", "req-81", {"a": "xyz", "b": ["y"]}), "lists"),
        (("ranking", "user-6", "req-81", {"a": ["x", ""], "b": ["y"]}), "lists"),
        (("ranking", "user-6", "req-81", {"": ["x"], "b": ["y"]}), "lists"),
        (("ranking", "user-6", "req-81", {90210: ["x"], "b": ["y"]}), "lists"),
        (("ranking", "user-6", "req-81", {"a": np.array(["x", "y"]), "b": ["y"]}), "lists"),
    ],
)
def test_a_merge_that_cannot_be_drawn_is_refused_without_repeating_an_id(given, field):
    with pytest.raises(incr.InvalidArgument) as caught:
        assignment.interleave(*given)
    assert (caught.value.code, caught.value.field) == ("invalid_option", field)
    assert caught.value.route
    assert not any(shown in str(caught.value) for shown in ("user-6", "90210"))


def test_each_way_to_give_lists_wrongly_has_its_own_route():
    wrong = [{"a": ["x"]}, {"a": np.array(["x"]), "b": ["y"]}, {"a": [1], "b": ["y"]}]
    routes = set()
    for lists in wrong:
        with pytest.raises(incr.InvalidArgument) as caught:
            assignment.interleave("ranking", "user-6", "req-81", lists)
        routes.add(caught.value.route)
    assert len(routes) == len(wrong)
