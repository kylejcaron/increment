"""The command that makes the simulated figures of the pages come out again."""

import pkgutil

import pytest

from validation import studies as study_modules
from validation.__main__ import main
from validation._report import Figure, Measured, average, read, share, study, verdict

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


def one_study(measured):
    @study(runs=400, figures={"alarms": Figure("guide.md", "false alarms", "9.8%")})
    def alarms(runs, rng):
        return {"alarms": Measured(measured, 0.003)}

    return {"guide": [alarms]}


def test_the_command_fails_when_a_figure_moved(tmp_path):
    (tmp_path / "guide.md").write_text("false alarms came to 9.8% of experiments")
    assert main(["guide"], one_study(0.101), tmp_path) == 0
    assert main(["guide"], one_study(0.13), tmp_path) == 1


def test_a_figure_the_page_no_longer_shows_is_not_the_same(tmp_path):
    (tmp_path / "guide.md").write_text("false alarms came to 19.8% of experiments, not 9.9%")
    assert main(["guide"], one_study(0.098), tmp_path) == 1
    assert main(["--list"], one_study(0.098), tmp_path) == 1


def test_a_figure_is_not_found_before_more_of_its_number(tmp_path):
    figure = Figure("guide.md", "arms", "1")

    @study(runs=1, figures={"arms": figure})
    def arms(runs, rng):
        return {"arms": Measured(1.0)}

    (tmp_path / "guide.md").write_text("with 1, the control")
    assert main(["--list"], {"guide": [arms]}, tmp_path) == 0
    (tmp_path / "guide.md").write_text("with 1,000 users")
    assert main(["--list"], {"guide": [arms]}, tmp_path) == 1


def test_a_page_of_also_that_lacks_the_figure_is_named(tmp_path, capsys):
    figure = Figure("guide.md", "false alarms", "9.8%", also=("other.md",))

    @study(runs=400, figures={"alarms": figure})
    def alarms(runs, rng):
        return {"alarms": Measured(0.098, 0.003)}

    (tmp_path / "guide.md").write_text("9.8%")
    (tmp_path / "other.md").write_text("9.9%")
    for argv in (["--list"], []):
        assert main(argv, {"guide": [alarms]}, tmp_path) == 1
        assert "not on page other.md" in capsys.readouterr().out


def test_a_run_of_another_size_is_held_to_the_noise_of_the_pages(tmp_path):
    figure = Figure("guide.md", "false alarms", "9.8%")

    @study(runs=3_000, figures={"alarms": figure})
    def alarms(runs, rng):
        value = 0.110 if runs == 30_000 else 0.5
        return {"alarms": Measured(value, 0.0054 * (3_000 / runs) ** 0.5)}

    (tmp_path / "guide.md").write_text("9.8%")
    assert main(["guide", "--runs", "30000"], {"guide": [alarms]}, tmp_path) == 0


def test_a_figure_is_looked_for_on_its_own_line(tmp_path):
    figure = Figure("guide.md", "coverage with a covariate", "92%", near="a covariate")

    @study(runs=400, figures={"covered": figure})
    def covered(runs, rng):
        return {"covered": Measured(0.92, 0.01)}

    (tmp_path / "guide.md").write_text("| a skewed mean | 92% |\n| a covariate, 10 users | 92% |\n")
    assert main(["--list"], {"guide": [covered]}, tmp_path) == 0
    (tmp_path / "guide.md").write_text("| a skewed mean | 92% |\n| a covariate, 10 users | 90% |\n")
    assert main(["--list"], {"guide": [covered]}, tmp_path) == 1


def test_a_figure_in_words_is_not_found_inside_another_word(tmp_path):
    figure = Figure("guide.md", "right", "half", value=0.5, rounding=0.1)

    @study(runs=400, figures={"right": figure})
    def right(runs, rng):
        return {"right": Measured(0.5, 0.03)}

    (tmp_path / "guide.md").write_text("it is right half of the time")
    assert main(["--list"], {"guide": [right]}, tmp_path) == 0
    (tmp_path / "guide.md").write_text("on behalf of those who stop halfway")
    assert main(["--list"], {"guide": [right]}, tmp_path) == 1


def test_every_figure_of_the_studies_is_on_its_page():
    assert main(["--list"]) == 0


def test_a_study_that_cannot_be_imported_is_named(monkeypatch, capsys):
    found = list(pkgutil.iter_modules(study_modules.__path__))
    found.append(pkgutil.ModuleInfo(None, "no_such_study", False))
    monkeypatch.setattr(pkgutil, "iter_modules", lambda path: found)
    assert main(["--list"]) == 1
    assert "no_such_study  ModuleNotFoundError" in capsys.readouterr().out


def test_a_name_that_is_no_study_runs_nothing(tmp_path, capsys):
    assert main(["giude"], one_study(0.098), tmp_path) == 2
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
        assert main([], {"other": [one]}, tmp_path) == 1
        assert reason in capsys.readouterr().out

    failing = {"other": [broken, raising, errorless]}
    assert main([], failing | one_study(0.098), tmp_path) == 1
    printed = capsys.readouterr().out
    assert all(name in printed for name in ("broken", "raising", "errorless", "false alarms"))
