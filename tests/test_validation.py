"""The command that makes the simulated figures of the pages come out again."""

import json
import pkgutil
import shutil
from types import SimpleNamespace

import pytest

import increment as incr
from validation import _tools
from validation import studies as study_modules
from validation.__main__ import main
from validation._report import Figure, Measured, average, read, share, study, verdict
from validation.studies import targeting

pytestmark = pytest.mark.tooling


@pytest.mark.parametrize(
    ("shown", "low", "high", "rounding"),
    [
        ("9.8%", 0.098, 0.098, 0.0005),
        ("42%", 0.42, 0.42, 0.005),
        ("0.754", 0.754, 0.754, 0.0005),
        ("+17.6%", 0.176, 0.176, 0.0005),
        ("99 of 100", 0.99, 0.99, 0.005),
        ("1,000", 1000.0, 1000.0, 0.5),
        ("79 to 81%", 0.79, 0.81, 0.005),
        ("4 to 9 of 100", 0.04, 0.09, 0.005),
        ("0.86 to 0.89", 0.86, 0.89, 0.005),
    ],
)
def test_a_figure_is_read_as_the_page_prints_it(shown, low, high, rounding):
    assert read(shown) == pytest.approx((low, high, rounding))


def test_text_that_is_no_number_needs_its_value():
    with pytest.raises(ValueError):
        read("half of the time")


def alarms(kind="about"):
    return Figure("guide.md", "false alarms", "9.8%", kind=kind)


@pytest.mark.parametrize(
    ("figure", "measured", "word"),
    [  # about: 3.5 * 0.0003 * sqrt(2) + 0.0005 = 0.002 around 0.098; a bound: 0.0015 beyond it
        (alarms(), Measured(0.0998, 0.0003), "same"),
        (alarms(), Measured(0.1002, 0.0003), "moved"),
        (alarms(), Measured(0.0962, 0.0003), "same"),
        (alarms(), Measured(0.0958, 0.0003), "moved"),
        (alarms("at most"), Measured(0.01, 0.0003), "same"),
        (alarms("at most"), Measured(0.0993, 0.0003), "same"),
        (alarms("at most"), Measured(0.0998, 0.0003), "moved"),
        (alarms("at least"), Measured(0.9, 0.0003), "same"),
        (alarms("at least"), Measured(0.0962, 0.0003), "moved"),
        # An exact sum has no error and a bound no rounding: the level itself.
        (Figure("guide.md", "most", "5%", kind="at most"), Measured(0.0495), "same"),
        (Figure("guide.md", "most", "5%", kind="at most"), Measured(0.0504), "moved"),
        # A range holds every value between its ends.
        (Figure("guide.md", "power", "79 to 81%"), Measured(0.80, 0.009), "same"),
        (Figure("guide.md", "power", "79 to 81%"), Measured(0.87, 0.009), "moved"),
        # Text that is no number, with its value given.
        (
            Figure("guide.md", "right", "half", value=0.5, rounding=0.1),
            Measured(0.52, 0.03),
            "same",
        ),
    ],
)
def test_a_figure_is_the_same_within_five_errors_and_its_rounding(figure, measured, word):
    assert verdict(figure, measured) == word


def test_more_runs_than_the_pages_do_not_narrow_what_is_allowed():
    measured = Measured(0.110, 0.0017)  # ten times the page's 3,000 runs
    assert verdict(alarms(), measured, scale=10.0) == "same"
    assert verdict(alarms(), measured) == "moved"


def test_a_share_of_none_still_has_an_error():
    none = share(0, 200)
    assert none.value == 0.0 and none.error > 0.005
    assert verdict(Figure("guide.md", "misses", "0.4%"), none) == "same"


def test_an_average_has_the_standard_error_of_its_mean():
    # mean 2.5; sample variance 5/3, over 4 values, gives an error of sqrt(5/12)
    assert average([1.0, 2.0, 3.0, 4.0]) == pytest.approx((2.5, 0.6454972243679028))


def claims(printed):
    """The first column of every table line, as words: a description that wraps reads on."""
    cells = [line.split("|")[1] for line in printed.splitlines() if line.startswith("|")]
    return " ".join(" ".join(cell.split()) for cell in cells)


def declared(figure, value=0.098, error=0.003):
    """What the command runs: one topic, whose one study measured this value of the figure."""

    @study(runs=400, figures={"it": figure})
    def one(runs, rng):
        return {"it": Measured(value, error)}

    return {"guide": [one]}


def test_the_command_fails_when_a_figure_moved(tmp_path, capsys):
    (tmp_path / "guide.md").write_text("false alarms came to 9.8% of experiments")
    assert main(["guide"], declared(alarms(), 0.101), tmp_path) == 0
    assert "All 1 number matches the docs." in capsys.readouterr().out
    assert main(["guide"], declared(alarms(), 0.13), tmp_path) == 1
    assert "1 does not match" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("figure", "measured", "text"),
    [
        (
            Figure("guide.md", "false alarms", "9.8%"),
            Measured(0.0972, 0.0054),
            "9.8% | 9.7% ± 0.5 | yes",
        ),
        (
            Figure("guide.md", "estimate", "+17.6%"),
            Measured(0.1694, 0.0058),
            "+17.6% | +16.9% ± 0.6 | yes",
        ),
        (
            Figure("guide.md", "found", "99 of 100"),
            Measured(0.9914, 0.00016),
            "99 of 100 | 99.140 of 100 ± 0.016 | yes",
        ),
        (
            Figure("guide.md", "alarms", "1,000", kind="at most", value=0.001),
            Measured(0.00062, 0.00008),
            "at most 0.001 | 0.00062 ± 0.00008 | yes",
        ),
        (
            Figure("guide.md", "user", "user 3,500", value=3500, rounding=50),
            Measured(3512.4, 54.0),
            "3,500 | 3,512 ± 54 | yes",
        ),
    ],
)
def test_a_measurement_is_printed_in_the_unit_of_its_page(tmp_path, capsys, figure, measured, text):
    (tmp_path / "guide.md").write_text("9.8% +17.6% 99 of 100 1,000 user 3,500")
    main(["guide"], declared(figure, measured.value, measured.error), tmp_path)
    lines = capsys.readouterr().out.splitlines()
    assert any(text in " ".join(line.split()) for line in lines)


@pytest.mark.parametrize("width", [60, 80])
def test_no_line_is_wider_than_the_terminal(tmp_path, capsys, monkeypatch, width):
    monkeypatch.setenv("COLUMNS", str(width))
    claim = (
        "the share of experiments with equal arms in which a finding is made after every "
        "look at the data"
    )
    (tmp_path / "guide.md").write_text("it is right half of the time")
    figure = Figure("guide.md", claim, "half", value=0.5, rounding=0.1)
    # 0.9 is a NO, so this run prints a Needs a look table as well.
    for argv, value in ((["--list"], 0.52), (["all"], 0.52), (["all"], 0.9)):
        main(argv, declared(figure, value, 0.03), tmp_path)
        printed = capsys.readouterr().out
        assert max(map(len, printed.splitlines())) <= width
        assert claim.capitalize() in claims(printed)


@pytest.mark.parametrize("width", [80, 140])
def test_the_reference_table_fits_the_terminal(tmp_path, capsys, monkeypatch, width):
    monkeypatch.setenv("COLUMNS", str(width))
    main([], declared(alarms()), tmp_path)
    printed = capsys.readouterr().out
    assert max(map(len, printed.splitlines())) <= width


ONE = Figure("guide.md", "arms", "1")
NEAR = Figure("guide.md", "coverage with a covariate", "92%", near="a covariate")
HALF = Figure("guide.md", "right", "half", value=0.5, rounding=0.1)


@pytest.mark.parametrize(
    ("figure", "text", "found"),
    [
        (alarms(), "false alarms came to 9.8% of experiments", True),
        (alarms(), "false alarms came to 19.8% of experiments, not 9.9%", False),
        (ONE, "with 1, the control", True),
        (ONE, "with 1,000 users", False),
        # On its own line, where the page prints the same text for another figure.
        (NEAR, "| a skewed mean | 92% |\n| a covariate, 10 users | 92% |\n", True),
        (NEAR, "| a skewed mean | 92% |\n| a covariate, 10 users | 90% |\n", False),
        (HALF, "it is right half of the time", True),
        (HALF, "on behalf of those who stop halfway", False),
    ],
)
def test_a_figure_is_found_whole_and_on_its_own_line(tmp_path, capsys, figure, text, found):
    (tmp_path / "guide.md").write_text(text)
    assert main(["--list"], declared(figure), tmp_path) == (0 if found else 1)
    main(["all"], declared(figure), tmp_path)
    assert capsys.readouterr().out.count("1 is no longer in the docs") == (0 if found else 2)


def test_a_page_of_also_that_lacks_the_figure_is_named(tmp_path, capsys):
    (tmp_path / "guide.md").write_text("9.8%")
    (tmp_path / "other.md").write_text("9.9%")
    figure = Figure("guide.md", "false alarms", "9.8%", also=("other.md",))
    for argv in (["--list"], ["all"]):
        assert main(argv, declared(figure), tmp_path) == 1
        assert "missing from other.md" in claims(capsys.readouterr().out)


def test_a_run_of_another_size_is_held_to_the_noise_of_the_pages(tmp_path, capsys):
    @study(runs=3_000, figures={"alarms": alarms()})
    def sized(runs, rng):
        value = 0.110 if runs == 30_000 else 0.5
        return {"alarms": Measured(value, 0.0054 * (3_000 / runs) ** 0.5)}

    (tmp_path / "guide.md").write_text("9.8%")
    assert main(["guide", "--runs", "30000"], {"guide": [sized]}, tmp_path) == 0
    assert "3,000" in capsys.readouterr().err


def test_two_studies_of_a_page_print_one_table_when_their_topic_is_done(tmp_path, capsys):
    (tmp_path / "guide.md").write_text("9.8% and 5%")

    @study(runs=400, figures={"a": Figure("guide.md", "false alarms", "9.8%")})
    def one(runs, rng):
        return {"a": Measured(0.098, 0.003)}

    @study(runs=400, figures={"b": Figure("guide.md", "misses", "5%")})
    def two(runs, rng):
        return {"b": Measured(0.05, 0.003)}

    @study(runs=400, figures={"c": Figure("guide.md", "stopped", "5%")})
    def stopped(runs, rng):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        main(["all"], {"guide": [one, two], "long": [stopped]}, tmp_path)
    lines = capsys.readouterr().out.splitlines()
    table = [line for line in lines if line.startswith("|")]
    assert len(table) == 4  # the head, its rule and the two rows
    start = lines.index(table[0])
    assert lines[start : start + 4] == table


def test_every_figure_of_the_studies_is_on_its_page():
    assert main(["--list"]) == 0


def test_a_study_that_cannot_be_imported_is_named(monkeypatch, capsys):
    found = list(pkgutil.iter_modules(study_modules.__path__))
    found.append(pkgutil.ModuleInfo(None, "no_such_study", False))
    monkeypatch.setattr(pkgutil, "iter_modules", lambda path: found)
    assert main(["--list"]) == 1
    printed = capsys.readouterr().out
    assert "no_such_study" in printed and "ModuleNotFoundError" in printed


def test_a_name_that_is_no_study_runs_nothing(tmp_path, capsys):
    with pytest.raises(SystemExit, match="2"):
        main(["giude"], declared(alarms()), tmp_path)
    assert "guide" in capsys.readouterr().err


def test_a_study_that_fails_is_named_and_the_others_still_run(tmp_path, capsys):
    (tmp_path / "guide.md").write_text("9.8%")

    @study(runs=10, figures={"a": Figure("guide.md", "other key", "9.8%")})
    def broken(runs, rng):
        return {"b": Measured(0.1, 0.01)}

    @study(runs=10, figures={"a": Figure("guide.md", "refused", "9.8%")})
    def raising(runs, rng):
        raise ValueError("boom")

    @study(runs=10, figures={"a": Figure("guide.md", "bare mean", "9.8%")})
    def errorless(runs, rng):
        return {"a": Measured(0.098)}

    # Alone, so that no other study's failure stands in for this one's.
    for one, reason in [(broken, "returned ['b']"), (raising, "boom"), (errorless, "no error for")]:
        assert main(["all"], {"other": [one]}, tmp_path) == 1
        assert reason in claims(capsys.readouterr().out)

    failing = {"other": [broken, raising, errorless]}
    assert main(["all"], failing | declared(alarms()), tmp_path) == 1
    printed = capsys.readouterr().out
    assert all(name in printed for name in ("broken", "raising", "errorless", "False alarms"))


@pytest.mark.parametrize("runs", ["0", "-3", "1"])
def test_a_run_of_fewer_than_two_is_refused(tmp_path, capsys, runs):
    with pytest.raises(SystemExit) as refused:
        main(["guide", "--runs", runs], declared(alarms()), tmp_path)
    assert refused.value.code == 2
    assert "--runs" in capsys.readouterr().err


def test_a_topic_is_named_as_its_guide_is(tmp_path):
    (tmp_path / "guide.md").write_text("false alarms came to 9.8% of experiments")
    assert main(["my-guide"], {"my_guide": declared(alarms())["guide"]}, tmp_path) == 0


def test_a_ranking_nobody_confirms_measures_nothing(monkeypatch, capsys):
    class Unconfirmed:
        validation = SimpleNamespace(finding="not confirmed")

    monkeypatch.setattr(incr.targeting, "rule", lambda *args, **kwargs: Unconfirmed())
    assert main(["targeting", "--runs", "2"], {"targeting": [targeting.curse]}) == 1
    assert "2 do not match" in capsys.readouterr().out


def test_a_targeting_case_without_an_interval_is_not_passed_over(monkeypatch, capsys):
    """Of six cases of two runs, the second shows no group's interval; the others hold."""
    calls = iter(range(12))

    def checked(*args, **kwargs):
        lower, upper = (None, None) if next(calls) in (2, 3) else (-1.0, 1.0)
        group = SimpleNamespace(effect_lower=lower, effect_upper=upper)
        return SimpleNamespace(finding="not confirmed", groups=[group])

    monkeypatch.setattr(incr.targeting, "validate", checked)
    assert main(["targeting", "--runs", "2"], {"targeting": [targeting.skewed_nulls]}) == 1
    assert "2 do not match" in capsys.readouterr().out  # its lowest and highest


@pytest.mark.parametrize(
    ("name", "case"),
    [
        pytest.param(name, case, id=f"{name}-{case['name']}")
        for name, spec in _tools.METHODS.items()
        for case in _tools.cases(spec.file)
    ],
)
def test_a_saved_number_is_the_packages_number(name, case):
    """Each saved number of a case is the package's, to 1e-9 relative, and no name is missing.
    The aipw error is not saved or compared: both sides normalise the weights, but the package
    also centres the residual in the influence (section 2.2 of the method note), which DoubleML
    does not."""
    saved = _tools.saved(name, case)
    ours = _tools.package(name, case)
    assert ours.keys() == saved.keys()
    for key, value in saved.items():
        if isinstance(value, float):
            assert ours[key] == pytest.approx(value, rel=1e-9, abs=0.0), key
        else:
            assert ours[key] == value, key


def test_a_saved_number_moved_by_a_millionth_is_a_mismatch(tmp_path, monkeypatch, capsys):
    for path in _tools.REFERENCES.glob("*.json"):
        shutil.copy(path, tmp_path)
    moved = tmp_path / "plain.json"
    data = json.loads(moved.read_text("utf-8"))
    data["cases"][0]["expected"]["difference"] += 1e-6
    moved.write_text(json.dumps(data), "utf-8")
    monkeypatch.setattr(_tools, "REFERENCES", tmp_path)
    monkeypatch.setenv("COLUMNS", "200")
    assert main([]) == 1
    out = capsys.readouterr().out
    assert "NO" in out and "saved difference" in out
