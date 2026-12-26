"""One case per compared call of the saved plain reference, run on the implementation.

The implementation is ``incr``, or the module named by ``INCR_IMPL_plain``; ``plain_support``
holds the translation and ``compare_support`` the rules.
"""

import pytest

from . import compare_support as shared
from .plain_support import UNIT


def _reference():
    try:
        return UNIT.reference()
    except RuntimeError as error:
        raise pytest.fail.Exception(str(error), pytrace=False) from None


def test_refusals_use_few_codes():
    reference = _reference()
    codes = set().union(*(reference.run(call).codes for call in reference.compared_calls()))
    assert len(codes) <= shared.MOST_CODES, sorted(codes)


@pytest.mark.parametrize("call", UNIT.compared_calls())
def test_call_matches_saved_reference(call):
    outcome = _reference().run(call)
    if outcome.mismatches:
        differ = f"{call}: {outcome.mismatched} of {outcome.compared} compared fields differ"
        pytest.fail(f"{differ}\n{outcome.failure()}", pytrace=False)
