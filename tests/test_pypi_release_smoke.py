"""How long the check of a published release waits for PyPI."""

from subprocess import CalledProcessError

import pytest

from scripts.pypi_release_smoke import PATIENCE, PAUSE, retry

pytestmark = pytest.mark.tooling


@pytest.mark.parametrize("failures, installed", [(0, True), (2, True), (PATIENCE, False)])
def test_an_install_is_tried_until_pypi_serves_it_or_the_time_is_over(failures, installed):
    now, tries = [0.0], []

    def install():
        tries.append(now[0])
        if len(tries) <= failures:
            raise CalledProcessError(1, "uv pip install")

    def sleep(seconds):
        now[0] += seconds

    if installed:
        retry(install, clock=lambda: now[0], sleep=sleep)
        assert len(tries) == failures + 1
    else:
        with pytest.raises(CalledProcessError):
            retry(install, clock=lambda: now[0], sleep=sleep)
        assert PATIENCE - PAUSE <= now[0] <= PATIENCE
