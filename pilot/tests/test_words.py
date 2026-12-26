"""What `incr.explain` says of a code: a sentence for every one that a result or a refusal holds."""

from itertools import combinations

import incr
import pytest
from incr import cells, errors, sample_ratio, words

TABLES = {
    "reasons": cells.REASONS,
    "notes": cells.NOTES,
    "methods": cells.METHODS,
    "decisions": cells.DECISION_REASONS,
    "arm sizes": sample_ratio.REASONS,
    "findings": words.FINDINGS,
    "verdicts": words.VERDICTS,
    "refusals": errors.CODES,
}
# Codes that two tables hold, each checked by eye to be true of both.
SHARED = {"unobserved_response", "not_representable", "unbalanced", "allocation_not_declared"}
SHARED |= {"too_few_units"}


def test_every_code_of_a_result_or_refusal_has_a_sentence():
    codes = {*cells.FINDINGS, *cells.VERDICTS, *sample_ratio.FINDINGS}.union(*TABLES.values())
    for code in codes:
        said = incr.explain(code)
        assert said[0].isupper() or not said[0].isalpha()
        assert said.endswith(".")
    assert words.ADVICE.keys() <= codes


def test_a_code_with_two_meanings_is_known_to_have_them():
    twice = {
        code
        for one, other in combinations(TABLES.values(), 2)
        for code in one.keys() & other.keys()
    }
    assert twice == SHARED


@pytest.mark.parametrize("code", ["nonpositive_means", "of my own", None, 7, ""])
def test_an_unknown_code_is_refused_with_the_near_ones(code):
    with pytest.raises(incr.InvalidArgument) as refused:
        incr.explain(code)
    assert (refused.value.code, refused.value.field) == ("invalid_option", "code")
    if code == "nonpositive_means":
        assert refused.value.allowed[0] == "nonpositive_mean"
        assert "incr.explain('nonpositive_mean')" in refused.value.route
