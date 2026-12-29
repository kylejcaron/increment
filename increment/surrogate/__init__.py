"""The surrogate index: what a long-term outcome is expected to be, from short-term behaviour.

`fit` learns it from past users whose long-term outcome is known, and `scored` takes a column that
holds a model's prediction of your own.
"""

from increment.surrogate.index import Index, fit, scored
from increment.surrogate.past import check
from increment.surrogate.record import IndexCheck

__all__ = ["Index", "IndexCheck", "check", "fit", "scored"]


def __dir__() -> list[str]:
    """What a notebook completes: no import of this file."""
    return sorted(__all__)
