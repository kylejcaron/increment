"""Posterior of a programme's experiments, and its track record over saved results."""

from increment.program.answers import TrackRecord, record

__all__ = ["TrackRecord", "record"]


def __dir__() -> list[str]:
    """What a notebook completes: no import of this file."""
    return sorted(__all__)
