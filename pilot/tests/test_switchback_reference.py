"""One case per compared call of the saved switchback reference, run on the implementation.

The implementation is the module named by ``INCR_SWITCHBACK`` (default ``incr.switchback``);
``switchback_support`` runs the unedited reference script against it and holds the rules.
"""

import pytest

from . import switchback_support as support


def _reference():
    try:
        return support.reference()
    except RuntimeError as error:
        raise pytest.fail.Exception(str(error), pytrace=False) from None


def test_refusals_use_at_most_thirty_codes():
    reference = _reference()
    codes = set().union(*(reference.run(call).codes for call in support.compared_calls()))
    assert len(codes) <= 30, sorted(codes)


@pytest.mark.parametrize("call", support.compared_calls())
def test_call_matches_saved_reference(call):
    outcome = _reference().run(call)
    assert outcome.compared, f"{call}: nothing was compared"
    if outcome.mismatches:
        differ = f"{call}: {outcome.mismatched} of {outcome.compared} compared fields differ"
        pytest.fail(f"{differ}\n{outcome.failure()}", pytrace=False)
