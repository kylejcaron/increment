"""The command that makes the simulated figures of the pages come out again."""

import importlib
import json
import pkgutil
import shutil
from collections import Counter
from types import SimpleNamespace

import pytest

import increment as incr
from validation import _tools
from validation import studies as study_modules
from validation.__main__ import main
from validation._report import (
    Figure,
    Measured,
    Section,
    Study,
    average,
    read,
    share,
    study,
    verdict,
)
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

    return {"guide": section(one)}


def section(*studies):
    """A topic of one section."""
    return (Section("Guide: is it right?", "We made up {runs} experiments.", studies),)


def row(shown="9.8%", right="5%", **more):
    """A figure that a reader is shown."""
    return Figure(
        "guide.md", "false alarms", shown, tried="Alarms?", right=right, verdict="too high", **more
    )


def cells(printed, first="Alarms?"):
    """The cells of the row that starts with these words."""
    lines = [line.split("|")[1:-1] for line in printed.splitlines() if line.startswith("|")]
    return next([cell.strip() for cell in line] for line in lines if line[0].strip() == first)


def test_the_command_fails_when_a_figure_moved(tmp_path, capsys):
    (tmp_path / "guide.md").write_text("false alarms came to 9.8% of experiments")
    assert main(["guide"], declared(alarms(), 0.101), tmp_path) == 0
    assert "The docs still print the right numbers (guide.md)." in capsys.readouterr().out
    assert main(["guide"], declared(alarms(), 0.13), tmp_path) == 1
    printed = capsys.readouterr().out
    assert "1 does not match" in printed and "still print" not in printed


@pytest.mark.parametrize(
    ("page", "value", "word"),
    [
        ("9.8%", 0.098, "too high"),
        ("9.8%", 0.13, "CHANGED, was 9.8%"),
        ("9.9%", 0.098, "not in docs"),
    ],
)
def test_a_row_gives_its_verdict_only_while_the_page_holds(tmp_path, capsys, page, value, word):
    (tmp_path / "guide.md").write_text(page)
    found = declared(row(), value)
    code = main(["guide"], found, tmp_path)
    printed = capsys.readouterr().out
    assert cells(printed)[1::2] == ["5%", word]
    assert code == (0 if word == "too high" else 1)
    assert ("Needs a look:" in printed) == (word != "too high")


@pytest.mark.parametrize(
    ("figure", "measured", "got"),
    [
        (row(), Measured(0.0972, 0.0054), "9.7%"),
        (row("+17.6%", "+20%"), Measured(0.1694, 0.0058), "+16.9%"),
        (row("99 of 100", "all"), Measured(0.9914, 0.00016), "99.140 of 100"),
        (row("99 of 100", "99%"), Measured(0.9914, 0.00016), "99.140%"),
        (row("half", "50%", value=0.5, rounding=0.1), Measured(0.52, 0.03), "52%"),
        (
            row("1,000", "0.001 or less", value=0.001, kind="at most"),
            Measured(0.00062, 0.00008),
            "0.00062",
        ),
        (row("user 3,500", "3,500", value=3500, rounding=50), Measured(3512.4, 54.0), "3,512"),
    ],
)
def test_what_we_got_reads_in_the_unit_beside_it(tmp_path, capsys, figure, measured, got):
    (tmp_path / "guide.md").write_text("9.8% +17.6% 99 of 100 1,000 user 3,500 half")
    found = declared(figure, measured.value, measured.error)
    main(["guide"], found, tmp_path)
    assert cells(capsys.readouterr().out)[2] == got


def test_a_section_says_what_was_run_and_closes_with_what_was_measured(tmp_path, capsys):
    (tmp_path / "guide.md").write_text("9.8% and 0.42")

    @study(runs=3_000, figures={"alarms": row(), "found it": Figure("guide.md", "found", "0.42")})
    def one(runs, rng):
        return {"alarms": Measured(0.098, 0.009), "found it": Measured(0.417, 0.009)}

    asked = Section("Guide: is it right?", "We made up {runs} of them.", (one,), "In {found it}.")
    main(["guide", "--runs", "300"], {"guide": (asked,)}, tmp_path)
    printed = capsys.readouterr().out
    assert "We made up 300 of them." in printed and "In 41.7%." in printed
    assert cells(printed)[2] == "9.8% ± 0.9"  # the noise of a run smaller than the study's own
    assert cells(printed, "What we tried")[3] == "Full run says"
    assert len([line for line in printed.splitlines() if line.startswith("|")]) == 3


def test_a_moved_number_reads_in_one_unit_in_its_row_and_its_closing(tmp_path, capsys):
    (tmp_path / "guide.md").write_text("0.82")
    found = declared(row("0.82", "67%"), 0.6)
    asked = Section("Guide?", "Made up.", found["guide"][0].studies, "It found {it}.")
    assert main(["guide"], {"guide": (asked,)}, tmp_path) == 1
    printed = capsys.readouterr().out
    assert cells(printed)[2:] == ["60.0%", "CHANGED, was 82%"]
    assert "It found 60.0% (CHANGED, was 82%)." in printed
    (tmp_path / "guide.md").write_text("0.83")
    main(["guide"], {"guide": (asked,)}, tmp_path)
    assert "It found 60.0% (not in docs)." in capsys.readouterr().out


@pytest.mark.parametrize("given", [{"tried": "a?"}, {"tried": "a?", "right": "5%"}])
def test_a_row_is_declared_in_full_or_not_at_all(given):
    with pytest.raises(ValueError, match="or none"):
        Figure("guide.md", "false alarms", "9.8%", **given)


def _modules():
    for info in pkgutil.iter_modules(study_modules.__path__):
        module = importlib.import_module(f"{study_modules.__name__}.{info.name}")
        yield info.name, module


def test_every_study_is_in_exactly_one_section():
    wrong = []
    for name, module in _modules():
        held = Counter(s.name for section in module.SECTIONS for s in section.studies)
        studies = [value.name for value in vars(module).values() if isinstance(value, Study)]
        wrong += [f"{name}.{one}" for one in studies if held[one] != 1]
    assert wrong == []


def test_the_texts_of_a_section_can_be_filled_in():
    for _, module in _modules():
        for asked in module.SECTIONS:
            figures = Counter(key for one in asked.studies for key in one.figures)
            asked.how.format(runs="1")
            once = {key: "" for key, times in figures.items() if times == 1}
            asked.closing.format_map(once | {"runs": "1"})


@pytest.mark.parametrize("width", [60, 80])
def test_no_line_is_wider_than_the_terminal(tmp_path, capsys, monkeypatch, width):
    monkeypatch.setenv("COLUMNS", str(width))
    claim = (
        "the share of experiments with equal arms in which a finding is made after every "
        "look at the data"
    )
    (tmp_path / "guide.md").write_text("it is right half of the time")
    figure = Figure(
        "guide.md", claim, "half", value=0.5, rounding=0.1,
        tried=claim.capitalize(), right="50%", verdict="right",
    )  # fmt: skip
    # 0.9 is a NO, so this run prints a Needs a look table as well.
    for argv, value in ((["--list"], 0.52), (["all"], 0.52), (["all"], 0.9)):
        found = declared(figure, value, 0.03)
        main(argv, found, tmp_path)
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
    assert main(["guide", "--runs", "30000"], {"guide": section(sized)}, tmp_path) == 0
    assert "3,000" in capsys.readouterr().err


def test_a_section_is_printed_before_the_next_one_runs(tmp_path, capsys):
    (tmp_path / "guide.md").write_text("9.8%")
    done = declared(row())

    @study(runs=400, figures={"c": Figure("guide.md", "stopped", "9.8%")})
    def stopped(runs, rng):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        main(["all"], done | {"long": section(stopped)}, tmp_path)
    assert cells(capsys.readouterr().out)[2] == "9.8%"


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
        assert main(["all"], {"other": section(one)}, tmp_path) == 1
        assert reason in claims(capsys.readouterr().out)

    failing = {"other": section(broken, raising, errorless)} | declared(row())
    assert main(["all"], failing, tmp_path) == 1
    printed = capsys.readouterr().out
    assert all(name in printed for name in ("broken", "raising", "errorless"))
    assert cells(printed)[2] == "9.8%"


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
    assert main(["targeting", "--runs", "2"], {"targeting": section(targeting.curse)}) == 1
    assert "2 do not match" in capsys.readouterr().out


def test_a_targeting_case_without_an_interval_is_not_passed_over(monkeypatch, capsys):
    """Of six cases of two runs, the second shows no group's interval; the others hold."""
    calls = iter(range(12))

    def checked(*args, **kwargs):
        lower, upper = (None, None) if next(calls) in (2, 3) else (-1.0, 1.0)
        group = SimpleNamespace(effect_lower=lower, effect_upper=upper)
        return SimpleNamespace(finding="not confirmed", groups=[group])

    monkeypatch.setattr(incr.targeting, "validate", checked)
    assert main(["targeting", "--runs", "2"], {"targeting": section(targeting.skewed_nulls)}) == 1
    assert "2 do not match" in capsys.readouterr().out  # its lowest and highest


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


def test_a_number_the_package_does_not_give_is_a_mismatch(monkeypatch, capsys):
    package = _tools.package

    def missing(name, case):
        got = package(name, case)
        return {**got, "difference": None} if name == "plain" else got

    monkeypatch.setattr(_tools, "package", missing)
    monkeypatch.setenv("COLUMNS", "200")
    assert main([]) == 1
    assert "NO" in capsys.readouterr().out
