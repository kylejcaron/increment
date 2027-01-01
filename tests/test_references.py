"""Every saved reference number is the package's number, in every case of its method."""

import pytest

from validation import _tools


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
