"""One case per compared call of the saved references that are judged by the plain adapter.

The implementation is ``incr``, or the module named by ``INCR_IMPL_<unit>``; ``plain_support``
holds the translation, each other unit's ``_support`` where its script differs, and
``compare_support`` the rules.
"""

import pytest

from . import (
    bayes_support,
    conversion_exact_support,
    cuped_support,
    custom_comparisons_support,
    days_support,
    decisions_support,
    encouragement_support,
    plain_support,
    quantile_support,
    segments_support,
    switchback_support,
    winsor_support,
)
from . import compare_support as shared

UNITS = {
    module.UNIT.name: module.UNIT
    for module in (
        plain_support,
        decisions_support,
        winsor_support,
        conversion_exact_support,
        quantile_support,
        segments_support,
        cuped_support,
        days_support,
        encouragement_support,
        custom_comparisons_support,
        bayes_support,
        switchback_support,
    )
}


def _reference(name):
    try:
        return UNITS[name].reference()
    except RuntimeError as error:
        raise pytest.fail.Exception(str(error), pytrace=False) from None


@pytest.mark.parametrize("name", UNITS)
def test_refusals_use_few_codes(name):
    reference = _reference(name)
    codes = set().union(*(reference.run(call).codes for call in reference.compared_calls()))
    assert len(codes) <= shared.MOST_CODES, sorted(codes)


@pytest.mark.parametrize(
    ("name", "call"),
    [(name, call) for name, unit in UNITS.items() for call in unit.compared_calls()],
)
def test_call_matches_saved_reference(name, call):
    outcome = _reference(name).run(call)
    if outcome.mismatches:
        differ = f"{name} {call}: {outcome.mismatched} of {outcome.compared} compared fields differ"
        pytest.fail(f"{differ}\n{outcome.failure()}", pytrace=False)
