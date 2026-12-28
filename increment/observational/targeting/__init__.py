"""For whom does it work best: a model of the effect, its check on other units, a rule from it.

`fit` says how the effect varies, `validate` whether units ranked by that model do gain more among
units it never saw, and `rule` whom to treat and what that gains against treating nobody, or
everybody. Every number is in the metric's own units.
"""

from increment.observational.targeting.fit import Fit, fit
from increment.observational.targeting.rule import Rule, rule
from increment.observational.targeting.validate import Validation, validate

__all__ = ["Fit", "Rule", "Validation", "fit", "rule", "validate"]


def __dir__() -> list[str]:
    """What a notebook completes: no import of this file."""
    return sorted(__all__)
