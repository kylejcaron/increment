"""The conditional simulator uses each arm's own count in both variance terms."""

import numpy as np
import pytest

from calibration.historical_randomized_sampling import _conditional_pair


def test_unequal_counts_set_both_native_variance_contributions() -> None:
    nc, nt = 160, 240
    rng = np.random.default_rng(49117)
    error, reported_se = _conditional_pair(rng, nc=nc, nt=nt, attempts=20_000)
    # Normal/chi-square laws give E[reported_SE²] = Var(error) = 1/nc + 1/nt.
    expected = 1 / nc + 1 / nt
    assert float(np.mean(np.square(reported_se))) == pytest.approx(expected, abs=0.00005)
    assert float(np.var(error, ddof=1)) == pytest.approx(expected, abs=0.0005)
