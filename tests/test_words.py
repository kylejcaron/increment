"""What `incr.explain` says of a code: a sentence for every one that a result or a refusal holds."""

import subprocess
import sys
from importlib import import_module
from itertools import combinations
from pathlib import Path

import pytest

import increment as incr
from increment import _units, cells, errors, sample_ratio, words
from increment.result import COLUMNS, KEYS

DOCS = Path(__file__).parents[1] / "docs"
TABLES = {
    "columns": words.COLUMNS,
    "reasons": cells.REASONS,
    "notes": cells.NOTES,
    "methods": cells.METHODS,
    "decisions": cells.DECISION_REASONS,
    "arm sizes": sample_ratio.REASONS,
    "findings": words.FINDINGS,
    "other findings": words.ELSEWHERE,
    "verdicts": words.VERDICTS,
    "refusals": errors.CODES,
}
# Codes that two tables hold, each checked by eye to be true of both.
SHARED = {"unobserved_response", "not_representable", "unbalanced", "allocation_not_declared"}
SHARED |= {"too_few_units", "unsupported_schedule"}  # a refusal of `draw`, and the note of a plan


def test_every_code_of_a_result_or_refusal_has_a_sentence():
    codes = {*cells.FINDINGS, *cells.VERDICTS, *sample_ratio.FINDINGS}.union(*TABLES.values())
    for code in codes:
        said = incr.explain(code)
        assert said[0].isupper() or not said[0].isalpha()
        assert said.endswith(".")
    assert words.ADVICE.keys() <= codes


def test_every_column_is_known_and_the_page_says_the_same_of_it():
    assert {*KEYS, *COLUMNS} <= words.COLUMNS.keys()
    page = (DOCS / "api.md").read_text(encoding="utf-8").split("## The words in a result")[1]
    rows = [line.strip("| ").split(" | ") for line in page.splitlines() if line.startswith("| ")]
    said = {word: text.replace("`", "") for names, text in rows[1:] for word in names.split(", ")}
    assert "`p_value`" in said
    for word, text in said.items():
        assert words.COLUMNS[word.strip("`")] == text


def test_the_advice_on_uneven_gaps_opens_with_what_every_call_takes():
    """`covariate_missing='indicator'` is refused for looks, by day and where units chose."""
    said = incr.explain("covariate_gaps_differ_by_arm")
    assert said.index("eave out covariate=") < said.index("'indicator'")


@pytest.mark.parametrize("option", ["missing=", "covariate_missing="])
def test_a_gap_is_explained_with_the_options_that_give_it_a_meaning(option):
    assert f" {option}" in incr.explain("missing_values")


def test_a_code_with_two_meanings_is_known_to_have_them():
    twice = {
        code
        for one, other in combinations(TABLES.values(), 2)
        for code in one.keys() & other.keys()
    }
    assert twice == SHARED


@pytest.mark.parametrize(
    ("code", "says"), [("invalid_schedule", "schedule"), ("delivered_other_arm", "another arm")]
)
def test_the_codes_of_a_schedule_and_of_two_experiments_are_known_too(code, says):
    assert says in incr.explain(code)


@pytest.mark.parametrize("code", ["nonpositive_means", "of my own", None])
def test_an_unknown_code_is_refused_with_the_near_ones(code):
    with pytest.raises(incr.InvalidArgument) as refused:
        incr.explain(code)
    assert (refused.value.code, refused.value.field) == ("invalid_option", "code")
    if code == "nonpositive_means":
        assert refused.value.allowed[0] == "nonpositive_mean"
        assert "incr.explain('nonpositive_mean')" in refused.value.route


# Codes of a unit that the core has too, and whose core sentence, which is the one given, was
# checked by eye to be true of the unit's answer. One that is not gets a name of its own.
SAME = {
    "increment.heterogeneity.answers": {"no_scale"},
    "increment.observational.targeting.validate": {
        "too_few_units",
        "too_few_clusters",
        "not_representable",
    },
    "increment.overlap": {
        "no_units",
        "no_values",
        "too_few_units",
        "zero_variance",
        "not_representable",
        "nonpositive_mean",
        "unreliable_lift",
    },
    "increment.sitewide": {"no_values", "too_few_units", "zero_variance"},
}


@pytest.mark.parametrize("module", _units.VOCABULARIES)
def test_the_reasons_of_a_unit_are_known(module):
    reasons, core = import_module(module).REASONS, words._vocabulary()
    assert reasons
    for code, text in reasons.items():
        assert incr.explain(code)[1:].startswith((core.get(code) or text)[1:])
    if module == "increment.health":  # it repeats those of the arm sizes, in their words
        core = core | sample_ratio.REASONS
    assert {code for code in reasons.keys() & core.keys() if reasons[code] != core[code]} == (
        SAME.get(module, set())
    )


def test_a_code_of_two_units_means_one_thing():
    found = {}
    for module in _units.VOCABULARIES:
        for code, text in import_module(module).REASONS.items():
            if code not in words._vocabulary():
                assert found.setdefault(code, text) == text


@pytest.mark.integration
def test_only_a_code_the_core_does_not_have_loads_a_unit():
    code = "import sys, increment as incr; incr.explain('few_clusters'); print(*sys.modules)"
    ran = subprocess.run(
        [sys.executable, "-c", code], cwd=DOCS.parent, capture_output=True, text=True, check=True
    )
    assert not {*_units.VOCABULARIES} & {*ran.stdout.split()}
