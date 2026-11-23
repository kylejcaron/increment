"""Separate tail checks for the reported-error working likelihood."""

from calibration.historical_sampling import _check_cell


def test_balanced_total_miss_rate_does_not_excuse_a_bad_tail():
    # Both pairs miss jointly 10% of the time, but the second pair is not calibrated.
    symmetric = _check_cell(below=1000, above=1000, unavailable=0)
    asymmetric = _check_cell(below=800, above=1200, unavailable=0)
    assert symmetric.qualified
    assert not asymmetric.qualified


def test_one_unavailable_attempt_blocks_profile_qualification():
    assert not _check_cell(below=1000, above=1000, unavailable=1).qualified
