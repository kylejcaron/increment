"""One experiment on one page: the readout first, then the tabs that rest on it.

`show` puts it in a notebook and `html` into one file that opens anywhere and fetches nothing. It
computes nothing either: every number is one that `incr.analyze`, `incr.health`,
`incr.heterogeneity` or `incr.overlap.scan` gives.
"""

from typing import TYPE_CHECKING

# First: it names a missing extra before any other module needs it.
from increment.dashboard.tables import table

from increment.dashboard.shell import Shown, html, show  # isort: skip
from increment.errors import removed

__all__ = ["Shown", "html", "show", "table"]


def __dir__() -> list[str]:
    """What a notebook completes: no import of this file."""
    return sorted(__all__)


if not TYPE_CHECKING:
    __getattr__ = removed(__name__)
