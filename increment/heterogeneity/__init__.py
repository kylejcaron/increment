"""Whether an effect differs between segments, on the result of `incr.analyze(..., by=...)`.

`test` asks whether it does and draws noisy segments toward the others, `contrast` compares two
segments and `rollout` picks those worth rolling out to. Before an experiment, `Pair` sizes a
comparison of two segments and `test_power` says how often `test` would find a difference.
"""

from increment.heterogeneity.answers import Answer, Contrast, contrast, rollout, test
from increment.heterogeneity.sizing import Pair, test_power

__all__ = ["Answer", "Contrast", "Pair", "contrast", "rollout", "test", "test_power"]


def __dir__() -> list[str]:
    """What a notebook completes: no import of this file."""
    return sorted(__all__)
