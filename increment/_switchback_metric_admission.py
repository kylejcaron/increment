"""Shared declaration-level admission for switchback metrics."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NoReturn, Protocol

from increment._switchback_refusals import SWITCHBACK_IDENTIFICATION, SWITCHBACK_METRIC
from increment.compatibility import _conservative_divide
from increment.errors import refuse

if TYPE_CHECKING:
    from increment._literals import Alternative, Role
    from increment._metric_specs import MetricSpec
    from increment._study import SwitchbackStudyEnvelope
    from increment.estimation.decision_types import ContrastDecisionProcedure
    from increment.semantics.assignment import SwitchbackAssignment
    from increment.semantics.models import AnalysisPlan

type Reject = Callable[..., NoReturn]


class CupedMethodFields(Protocol):
    """The CUPED fields that both declarations.Method and semantics.MethodSpec carry."""

    @property
    def name(self) -> str: ...

    @property
    def variance_reduction(self) -> str: ...

    @property
    def conversion_inference(self) -> str: ...

    @property
    def covariates(self) -> Sequence[Any] | None: ...

    @property
    def procedure(self) -> object: ...


def refuse_switchback_metric(*, message: str, **context: object) -> NoReturn:
    refuse(SWITCHBACK_METRIC, message=message, **context)


_MAX_PRIMARIES = 3
MAX_UNITS = 40
MAX_CYCLES = 56
_BASE_ALPHAS = (0.01, 0.05, 0.10)
_LEVEL_DIVISORS = (1, 2, 4, 6)


def refuse_multi_arm_design(*, message: str, **context: object) -> NoReturn:
    refuse(
        SWITCHBACK_IDENTIFICATION,
        message=message,
        reason="multi_arm_design_not_evaluated",
        **context,
    )


@dataclass(frozen=True)
class MultiArmDesign:
    """One admitted frontier cell of the multi-arm admission table.

    A row admits a design whose units and cycles reach its minimum. Above the grid maxima it
    admits only when its anchor passed (``unbounded``); shared-block rows stay within the unit
    maximum either way.
    """

    control_count: int
    treatment_counts: tuple[int, ...]
    periods_per_cycle: int
    grain: str
    alternative: str
    alpha: float
    min_units: int
    min_cycles: int
    unbounded: bool

    def admits(self, units: int, cycles: int) -> bool:
        if units < self.min_units or cycles < self.min_cycles:
            return False
        if (self.grain == "shared_block" or not self.unbounded) and units > MAX_UNITS:
            return False
        return self.unbounded or cycles <= MAX_CYCLES


def _design(
    periods_per_cycle: int,
    control_count: int,
    treatment_counts: tuple[int, ...],
    grain: str,
    alternative: str,
    level: str,
    min_units: int,
    min_cycles: int,
    unbounded: bool,  # noqa: FBT001
) -> MultiArmDesign:
    """Build one row; ``level`` is the protocol key ``"<alpha>/<n>"`` (``"<alpha>"`` for n = 1)."""
    base, _, divisor = level.partition("/")
    return MultiArmDesign(
        control_count=control_count,
        treatment_counts=treatment_counts,
        periods_per_cycle=periods_per_cycle,
        grain=grain,
        alternative=alternative,
        alpha=_conservative_divide(float(base), int(divisor or 1)),
        min_units=min_units,
        min_cycles=min_cycles,
        unbounded=unbounded,
    )


EVALUATED_LEVELS = tuple(
    _conservative_divide(alpha, n) for alpha in _BASE_ALPHAS for n in _LEVEL_DIVISORS
)

# Transcribed from calibration/protocols/switchback_multiple_arms.admission.md ("Admitted
# frontier"): one row per minimal admitted cell. ``unbounded`` is the anchor verdict.
MULTI_ARM_ADMISSION: tuple[MultiArmDesign, ...] = (
    _design(6, 2, (2, 2), "unit_cycle", "two-sided", "0.01", 40, 14, True),
    _design(6, 2, (2, 2), "unit_cycle", "two-sided", "0.01/2", 4, 14, True),
    _design(6, 2, (2, 2), "unit_cycle", "two-sided", "0.01/4", 4, 56, True),
    _design(6, 2, (2, 2), "unit_cycle", "two-sided", "0.01/6", 4, 14, True),
    _design(6, 2, (2, 2), "unit_cycle", "two-sided", "0.05", 4, 14, True),
    _design(6, 2, (2, 2), "unit_cycle", "two-sided", "0.05/2", 4, 14, True),
    _design(6, 2, (2, 2), "unit_cycle", "two-sided", "0.05/4", 4, 14, True),
    _design(6, 2, (2, 2), "unit_cycle", "two-sided", "0.05/6", 4, 14, True),
    _design(6, 2, (2, 2), "unit_cycle", "two-sided", "0.10", 4, 14, True),
    _design(6, 2, (2, 2), "unit_cycle", "two-sided", "0.10/2", 4, 14, True),
    _design(6, 2, (2, 2), "unit_cycle", "two-sided", "0.10/4", 4, 14, True),
    _design(6, 2, (2, 2), "unit_cycle", "two-sided", "0.10/6", 4, 14, True),
    _design(6, 2, (2, 2), "unit_cycle", "greater", "0.01", 4, 14, True),
    _design(6, 2, (2, 2), "unit_cycle", "greater", "0.01/2", 4, 14, True),
    _design(6, 2, (2, 2), "unit_cycle", "greater", "0.01/4", 4, 28, True),
    _design(6, 2, (2, 2), "unit_cycle", "greater", "0.01/4", 10, 14, True),
    _design(6, 2, (2, 2), "unit_cycle", "greater", "0.01/6", 4, 28, True),
    _design(6, 2, (2, 2), "unit_cycle", "greater", "0.01/6", 10, 14, True),
    _design(6, 2, (2, 2), "unit_cycle", "greater", "0.05", 4, 14, True),
    _design(6, 2, (2, 2), "unit_cycle", "greater", "0.05/2", 4, 56, True),
    _design(6, 2, (2, 2), "unit_cycle", "greater", "0.05/2", 40, 14, True),
    _design(6, 2, (2, 2), "unit_cycle", "greater", "0.05/4", 4, 14, True),
    _design(6, 2, (2, 2), "unit_cycle", "greater", "0.05/6", 4, 14, True),
    _design(6, 2, (2, 2), "unit_cycle", "greater", "0.10", 4, 28, True),
    _design(6, 2, (2, 2), "unit_cycle", "greater", "0.10", 40, 14, True),
    _design(6, 2, (2, 2), "unit_cycle", "greater", "0.10/2", 4, 14, True),
    _design(6, 2, (2, 2), "unit_cycle", "greater", "0.10/4", 4, 56, True),
    _design(6, 2, (2, 2), "unit_cycle", "greater", "0.10/4", 40, 14, True),
    _design(6, 2, (2, 2), "unit_cycle", "greater", "0.10/6", 4, 14, True),
    _design(6, 2, (2, 2), "unit_cycle", "less", "0.01", 4, 14, True),
    _design(6, 2, (2, 2), "unit_cycle", "less", "0.01/2", 4, 14, True),
    _design(6, 2, (2, 2), "unit_cycle", "less", "0.01/4", 4, 14, True),
    _design(6, 2, (2, 2), "unit_cycle", "less", "0.01/6", 4, 14, True),
    _design(6, 2, (2, 2), "unit_cycle", "less", "0.05", 40, 14, True),
    _design(6, 2, (2, 2), "unit_cycle", "less", "0.05/2", 40, 14, True),
    _design(6, 2, (2, 2), "unit_cycle", "less", "0.05/4", 4, 14, True),
    _design(6, 2, (2, 2), "unit_cycle", "less", "0.05/6", 4, 14, True),
    _design(6, 2, (2, 2), "unit_cycle", "less", "0.10", 40, 14, True),
    _design(6, 2, (2, 2), "unit_cycle", "less", "0.10/2", 40, 14, True),
    _design(6, 2, (2, 2), "unit_cycle", "less", "0.10/4", 40, 14, True),
    _design(6, 2, (2, 2), "unit_cycle", "less", "0.10/6", 4, 14, True),
    _design(6, 2, (2, 2), "shared_block", "two-sided", "0.01", 4, 14, True),
    _design(6, 2, (2, 2), "shared_block", "two-sided", "0.01/2", 4, 14, True),
    _design(6, 2, (2, 2), "shared_block", "two-sided", "0.01/4", 4, 56, True),
    _design(6, 2, (2, 2), "shared_block", "two-sided", "0.01/4", 40, 14, True),
    _design(6, 2, (2, 2), "shared_block", "two-sided", "0.01/6", 4, 14, True),
    _design(6, 2, (2, 2), "shared_block", "two-sided", "0.05", 4, 28, True),
    _design(6, 2, (2, 2), "shared_block", "two-sided", "0.05", 10, 14, True),
    _design(6, 2, (2, 2), "shared_block", "two-sided", "0.05/2", 4, 28, True),
    _design(6, 2, (2, 2), "shared_block", "two-sided", "0.05/2", 10, 14, True),
    _design(6, 2, (2, 2), "shared_block", "two-sided", "0.05/4", 4, 14, True),
    _design(6, 2, (2, 2), "shared_block", "two-sided", "0.05/6", 4, 14, True),
    _design(6, 2, (2, 2), "shared_block", "two-sided", "0.10", 4, 14, True),
    _design(6, 2, (2, 2), "shared_block", "two-sided", "0.10/2", 4, 28, True),
    _design(6, 2, (2, 2), "shared_block", "two-sided", "0.10/2", 10, 14, True),
    _design(6, 2, (2, 2), "shared_block", "two-sided", "0.10/4", 4, 28, True),
    _design(6, 2, (2, 2), "shared_block", "two-sided", "0.10/4", 10, 14, True),
    _design(6, 2, (2, 2), "shared_block", "two-sided", "0.10/6", 4, 14, True),
    _design(6, 2, (2, 2), "shared_block", "greater", "0.01", 4, 14, True),
    _design(6, 2, (2, 2), "shared_block", "greater", "0.01/2", 4, 14, True),
    _design(6, 2, (2, 2), "shared_block", "greater", "0.01/4", 4, 56, True),
    _design(6, 2, (2, 2), "shared_block", "greater", "0.01/6", 4, 14, True),
    _design(6, 2, (2, 2), "shared_block", "greater", "0.05", 4, 56, True),
    _design(6, 2, (2, 2), "shared_block", "greater", "0.05", 10, 14, True),
    _design(6, 2, (2, 2), "shared_block", "greater", "0.05/2", 4, 14, True),
    _design(6, 2, (2, 2), "shared_block", "greater", "0.05/4", 4, 14, True),
    _design(6, 2, (2, 2), "shared_block", "greater", "0.05/6", 4, 14, True),
    _design(6, 2, (2, 2), "shared_block", "greater", "0.10", 4, 56, True),
    _design(6, 2, (2, 2), "shared_block", "greater", "0.10", 10, 28, True),
    _design(6, 2, (2, 2), "shared_block", "greater", "0.10/2", 4, 56, True),
    _design(6, 2, (2, 2), "shared_block", "greater", "0.10/2", 10, 14, True),
    _design(6, 2, (2, 2), "shared_block", "greater", "0.10/4", 4, 14, True),
    _design(6, 2, (2, 2), "shared_block", "greater", "0.10/6", 4, 14, True),
    _design(6, 2, (2, 2), "shared_block", "less", "0.01", 4, 14, False),
    _design(6, 2, (2, 2), "shared_block", "less", "0.01/2", 4, 14, True),
    _design(6, 2, (2, 2), "shared_block", "less", "0.01/4", 4, 14, True),
    _design(6, 2, (2, 2), "shared_block", "less", "0.01/6", 4, 14, True),
    _design(6, 2, (2, 2), "shared_block", "less", "0.05", 4, 14, True),
    _design(6, 2, (2, 2), "shared_block", "less", "0.05/2", 10, 14, True),
    _design(6, 2, (2, 2), "shared_block", "less", "0.05/4", 4, 14, True),
    _design(6, 2, (2, 2), "shared_block", "less", "0.05/6", 4, 14, False),
    _design(6, 2, (2, 2), "shared_block", "less", "0.10", 4, 14, True),
    _design(6, 2, (2, 2), "shared_block", "less", "0.10/2", 4, 14, True),
    _design(6, 2, (2, 2), "shared_block", "less", "0.10/4", 10, 14, True),
    _design(6, 2, (2, 2), "shared_block", "less", "0.10/6", 10, 14, True),
    _design(4, 2, (1, 1), "unit_cycle", "two-sided", "0.01", 4, 14, True),
    _design(4, 2, (1, 1), "unit_cycle", "two-sided", "0.01/2", 4, 56, True),
    _design(4, 2, (1, 1), "unit_cycle", "two-sided", "0.01/2", 40, 14, True),
    _design(4, 2, (1, 1), "unit_cycle", "two-sided", "0.01/4", 10, 56, True),
    _design(4, 2, (1, 1), "unit_cycle", "two-sided", "0.01/4", 40, 14, True),
    _design(4, 2, (1, 1), "unit_cycle", "two-sided", "0.01/6", 4, 14, True),
    _design(4, 2, (1, 1), "unit_cycle", "two-sided", "0.05", 4, 14, True),
    _design(4, 2, (1, 1), "unit_cycle", "two-sided", "0.05/2", 4, 14, True),
    _design(4, 2, (1, 1), "unit_cycle", "two-sided", "0.05/4", 4, 14, True),
    _design(4, 2, (1, 1), "unit_cycle", "two-sided", "0.05/6", 4, 14, True),
    _design(4, 2, (1, 1), "unit_cycle", "two-sided", "0.10", 4, 14, True),
    _design(4, 2, (1, 1), "unit_cycle", "two-sided", "0.10/2", 4, 14, True),
    _design(4, 2, (1, 1), "unit_cycle", "two-sided", "0.10/4", 4, 14, True),
    _design(4, 2, (1, 1), "unit_cycle", "two-sided", "0.10/6", 4, 14, True),
    _design(4, 2, (1, 1), "unit_cycle", "greater", "0.01", 4, 14, True),
    _design(4, 2, (1, 1), "unit_cycle", "greater", "0.01/2", 4, 14, True),
    _design(4, 2, (1, 1), "unit_cycle", "greater", "0.01/4", 4, 14, True),
    _design(4, 2, (1, 1), "unit_cycle", "greater", "0.01/6", 4, 14, True),
    _design(4, 2, (1, 1), "unit_cycle", "greater", "0.05", 4, 14, True),
    _design(4, 2, (1, 1), "unit_cycle", "greater", "0.05/2", 4, 14, True),
    _design(4, 2, (1, 1), "unit_cycle", "greater", "0.05/4", 4, 14, True),
    _design(4, 2, (1, 1), "unit_cycle", "greater", "0.05/6", 4, 14, True),
    _design(4, 2, (1, 1), "unit_cycle", "greater", "0.10", 4, 14, True),
    _design(4, 2, (1, 1), "unit_cycle", "greater", "0.10/2", 4, 14, True),
    _design(4, 2, (1, 1), "unit_cycle", "greater", "0.10/4", 4, 14, True),
    _design(4, 2, (1, 1), "unit_cycle", "greater", "0.10/6", 4, 14, False),
    _design(4, 2, (1, 1), "unit_cycle", "less", "0.01", 4, 14, True),
    _design(4, 2, (1, 1), "unit_cycle", "less", "0.01/2", 4, 14, False),
    _design(4, 2, (1, 1), "unit_cycle", "less", "0.01/4", 4, 14, True),
    _design(4, 2, (1, 1), "unit_cycle", "less", "0.01/6", 4, 14, True),
    _design(4, 2, (1, 1), "unit_cycle", "less", "0.05", 4, 28, True),
    _design(4, 2, (1, 1), "unit_cycle", "less", "0.05", 40, 14, True),
    _design(4, 2, (1, 1), "unit_cycle", "less", "0.05/2", 4, 14, False),
    _design(4, 2, (1, 1), "unit_cycle", "less", "0.05/4", 4, 14, True),
    _design(4, 2, (1, 1), "unit_cycle", "less", "0.05/6", 4, 14, False),
    _design(4, 2, (1, 1), "unit_cycle", "less", "0.10", 4, 14, True),
    _design(4, 2, (1, 1), "unit_cycle", "less", "0.10/2", 4, 28, True),
    _design(4, 2, (1, 1), "unit_cycle", "less", "0.10/2", 40, 14, True),
    _design(4, 2, (1, 1), "unit_cycle", "less", "0.10/4", 4, 14, False),
    _design(4, 2, (1, 1), "unit_cycle", "less", "0.10/6", 4, 14, True),
    _design(4, 2, (1, 1), "shared_block", "two-sided", "0.01", 4, 56, True),
    _design(4, 2, (1, 1), "shared_block", "two-sided", "0.01/2", 4, 56, True),
    _design(4, 2, (1, 1), "shared_block", "two-sided", "0.01/4", 4, 56, True),
    _design(4, 2, (1, 1), "shared_block", "two-sided", "0.01/6", 4, 56, True),
    _design(4, 2, (1, 1), "shared_block", "two-sided", "0.05", 4, 56, True),
    _design(4, 2, (1, 1), "shared_block", "two-sided", "0.05/2", 4, 56, True),
    _design(4, 2, (1, 1), "shared_block", "two-sided", "0.05/4", 4, 56, True),
    _design(4, 2, (1, 1), "shared_block", "two-sided", "0.05/6", 40, 56, True),
    _design(4, 2, (1, 1), "shared_block", "two-sided", "0.10", 4, 56, True),
    _design(4, 2, (1, 1), "shared_block", "two-sided", "0.10/2", 4, 56, True),
    _design(4, 2, (1, 1), "shared_block", "two-sided", "0.10/4", 4, 56, True),
    _design(4, 2, (1, 1), "shared_block", "two-sided", "0.10/6", 4, 56, True),
    _design(4, 2, (1, 1), "shared_block", "greater", "0.01", 4, 14, True),
    _design(4, 2, (1, 1), "shared_block", "greater", "0.01/2", 4, 14, True),
    _design(4, 2, (1, 1), "shared_block", "greater", "0.01/4", 4, 14, True),
    _design(4, 2, (1, 1), "shared_block", "greater", "0.01/6", 4, 14, True),
    _design(4, 2, (1, 1), "shared_block", "greater", "0.05", 4, 14, True),
    _design(4, 2, (1, 1), "shared_block", "greater", "0.05/2", 4, 14, True),
    _design(4, 2, (1, 1), "shared_block", "greater", "0.05/4", 4, 14, True),
    _design(4, 2, (1, 1), "shared_block", "greater", "0.05/6", 4, 14, True),
    _design(4, 2, (1, 1), "shared_block", "greater", "0.10", 4, 14, False),
    _design(4, 2, (1, 1), "shared_block", "greater", "0.10/2", 4, 14, True),
    _design(4, 2, (1, 1), "shared_block", "greater", "0.10/4", 4, 14, True),
    _design(4, 2, (1, 1), "shared_block", "greater", "0.10/6", 4, 14, True),
    _design(4, 2, (1, 1), "shared_block", "less", "0.01", 4, 14, True),
    _design(4, 2, (1, 1), "shared_block", "less", "0.01/2", 4, 56, True),
    _design(4, 2, (1, 1), "shared_block", "less", "0.01/4", 4, 56, True),
    _design(4, 2, (1, 1), "shared_block", "less", "0.01/6", 4, 14, True),
    _design(4, 2, (1, 1), "shared_block", "less", "0.05", 4, 28, True),
    _design(4, 2, (1, 1), "shared_block", "less", "0.05", 10, 14, True),
    _design(4, 2, (1, 1), "shared_block", "less", "0.05/2", 4, 14, True),
    _design(4, 2, (1, 1), "shared_block", "less", "0.05/4", 4, 14, True),
    _design(4, 2, (1, 1), "shared_block", "less", "0.05/6", 4, 14, True),
    _design(4, 2, (1, 1), "shared_block", "less", "0.10", 4, 14, True),
    _design(4, 2, (1, 1), "shared_block", "less", "0.10/2", 4, 28, True),
    _design(4, 2, (1, 1), "shared_block", "less", "0.10/2", 10, 14, True),
    _design(4, 2, (1, 1), "shared_block", "less", "0.10/4", 4, 14, True),
    _design(4, 2, (1, 1), "shared_block", "less", "0.10/6", 4, 14, True),
    _design(3, 1, (1, 1), "unit_cycle", "two-sided", "0.01", 4, 14, True),
    _design(3, 1, (1, 1), "unit_cycle", "two-sided", "0.01/2", 4, 14, True),
    _design(3, 1, (1, 1), "unit_cycle", "two-sided", "0.01/4", 4, 14, True),
    _design(3, 1, (1, 1), "unit_cycle", "two-sided", "0.01/6", 4, 14, True),
    _design(3, 1, (1, 1), "unit_cycle", "two-sided", "0.05", 4, 14, True),
    _design(3, 1, (1, 1), "unit_cycle", "two-sided", "0.05/2", 4, 56, True),
    _design(3, 1, (1, 1), "unit_cycle", "two-sided", "0.05/2", 40, 14, True),
    _design(3, 1, (1, 1), "unit_cycle", "two-sided", "0.05/4", 4, 14, True),
    _design(3, 1, (1, 1), "unit_cycle", "two-sided", "0.05/6", 4, 14, True),
    _design(3, 1, (1, 1), "unit_cycle", "two-sided", "0.10", 4, 14, True),
    _design(3, 1, (1, 1), "unit_cycle", "two-sided", "0.10/2", 4, 14, True),
    _design(3, 1, (1, 1), "unit_cycle", "two-sided", "0.10/4", 4, 56, True),
    _design(3, 1, (1, 1), "unit_cycle", "two-sided", "0.10/4", 40, 14, True),
    _design(3, 1, (1, 1), "unit_cycle", "two-sided", "0.10/6", 4, 14, True),
    _design(3, 1, (1, 1), "unit_cycle", "greater", "0.01", 4, 14, True),
    _design(3, 1, (1, 1), "unit_cycle", "greater", "0.01/2", 4, 14, True),
    _design(3, 1, (1, 1), "unit_cycle", "greater", "0.01/4", 4, 14, True),
    _design(3, 1, (1, 1), "unit_cycle", "greater", "0.01/6", 4, 14, True),
    _design(3, 1, (1, 1), "unit_cycle", "greater", "0.05", 4, 14, True),
    _design(3, 1, (1, 1), "unit_cycle", "greater", "0.05/2", 4, 14, True),
    _design(3, 1, (1, 1), "unit_cycle", "greater", "0.05/4", 4, 56, True),
    _design(3, 1, (1, 1), "unit_cycle", "greater", "0.05/4", 40, 14, True),
    _design(3, 1, (1, 1), "unit_cycle", "greater", "0.05/6", 4, 14, True),
    _design(3, 1, (1, 1), "unit_cycle", "greater", "0.10", 4, 14, True),
    _design(3, 1, (1, 1), "unit_cycle", "greater", "0.10/2", 4, 14, True),
    _design(3, 1, (1, 1), "unit_cycle", "greater", "0.10/4", 4, 14, True),
    _design(3, 1, (1, 1), "unit_cycle", "greater", "0.10/6", 4, 14, True),
    _design(3, 1, (1, 1), "unit_cycle", "less", "0.01", 40, 14, True),
    _design(3, 1, (1, 1), "unit_cycle", "less", "0.01/2", 4, 14, True),
    _design(3, 1, (1, 1), "unit_cycle", "less", "0.01/4", 4, 14, True),
    _design(3, 1, (1, 1), "unit_cycle", "less", "0.01/6", 4, 14, True),
    _design(3, 1, (1, 1), "unit_cycle", "less", "0.05", 4, 28, True),
    _design(3, 1, (1, 1), "unit_cycle", "less", "0.05/2", 4, 14, True),
    _design(3, 1, (1, 1), "unit_cycle", "less", "0.05/4", 4, 14, True),
    _design(3, 1, (1, 1), "unit_cycle", "less", "0.05/6", 4, 14, True),
    _design(3, 1, (1, 1), "unit_cycle", "less", "0.10", 4, 28, True),
    _design(3, 1, (1, 1), "unit_cycle", "less", "0.10/2", 4, 28, True),
    _design(3, 1, (1, 1), "unit_cycle", "less", "0.10/4", 4, 14, True),
    _design(3, 1, (1, 1), "unit_cycle", "less", "0.10/6", 4, 14, True),
    _design(3, 1, (1, 1), "shared_block", "two-sided", "0.01", 4, 14, True),
    _design(3, 1, (1, 1), "shared_block", "two-sided", "0.01/2", 4, 14, True),
    _design(3, 1, (1, 1), "shared_block", "two-sided", "0.01/4", 4, 14, True),
    _design(3, 1, (1, 1), "shared_block", "two-sided", "0.01/6", 4, 14, True),
    _design(3, 1, (1, 1), "shared_block", "two-sided", "0.05", 4, 14, True),
    _design(3, 1, (1, 1), "shared_block", "two-sided", "0.05/2", 4, 14, True),
    _design(3, 1, (1, 1), "shared_block", "two-sided", "0.05/4", 4, 14, True),
    _design(3, 1, (1, 1), "shared_block", "two-sided", "0.05/6", 4, 14, True),
    _design(3, 1, (1, 1), "shared_block", "two-sided", "0.10", 4, 14, True),
    _design(3, 1, (1, 1), "shared_block", "two-sided", "0.10/2", 4, 14, True),
    _design(3, 1, (1, 1), "shared_block", "two-sided", "0.10/4", 4, 14, True),
    _design(3, 1, (1, 1), "shared_block", "two-sided", "0.10/6", 4, 14, True),
    _design(3, 1, (1, 1), "shared_block", "greater", "0.01", 4, 14, True),
    _design(3, 1, (1, 1), "shared_block", "greater", "0.01/2", 40, 14, True),
    _design(3, 1, (1, 1), "shared_block", "greater", "0.01/4", 4, 14, True),
    _design(3, 1, (1, 1), "shared_block", "greater", "0.01/6", 4, 28, True),
    _design(3, 1, (1, 1), "shared_block", "greater", "0.05", 4, 14, True),
    _design(3, 1, (1, 1), "shared_block", "greater", "0.05/2", 4, 56, True),
    _design(3, 1, (1, 1), "shared_block", "greater", "0.05/2", 40, 14, True),
    _design(3, 1, (1, 1), "shared_block", "greater", "0.05/4", 4, 14, True),
    _design(3, 1, (1, 1), "shared_block", "greater", "0.05/6", 4, 28, True),
    _design(3, 1, (1, 1), "shared_block", "greater", "0.05/6", 40, 14, True),
    _design(3, 1, (1, 1), "shared_block", "greater", "0.10", 4, 14, True),
    _design(3, 1, (1, 1), "shared_block", "greater", "0.10/2", 4, 14, True),
    _design(3, 1, (1, 1), "shared_block", "greater", "0.10/4", 4, 56, True),
    _design(3, 1, (1, 1), "shared_block", "greater", "0.10/4", 40, 14, True),
    _design(3, 1, (1, 1), "shared_block", "greater", "0.10/6", 4, 14, True),
    _design(3, 1, (1, 1), "shared_block", "less", "0.01", 10, 28, True),
    _design(3, 1, (1, 1), "shared_block", "less", "0.01/2", 4, 28, True),
    _design(3, 1, (1, 1), "shared_block", "less", "0.01/4", 4, 14, True),
    _design(3, 1, (1, 1), "shared_block", "less", "0.01/6", 4, 14, True),
    _design(3, 1, (1, 1), "shared_block", "less", "0.05", 4, 14, True),
    _design(3, 1, (1, 1), "shared_block", "less", "0.05/2", 4, 28, True),
    _design(3, 1, (1, 1), "shared_block", "less", "0.05/4", 4, 28, True),
    _design(3, 1, (1, 1), "shared_block", "less", "0.05/6", 4, 28, True),
    _design(3, 1, (1, 1), "shared_block", "less", "0.10", 4, 14, True),
    _design(3, 1, (1, 1), "shared_block", "less", "0.10/2", 4, 14, True),
    _design(3, 1, (1, 1), "shared_block", "less", "0.10/4", 4, 28, True),
    _design(3, 1, (1, 1), "shared_block", "less", "0.10/6", 4, 28, True),
)


def _within_ulp(level: float, reference: float) -> bool:
    return abs(level - reference) <= math.ulp(reference)


def _nearest_admitted(
    table: Sequence[MultiArmDesign],
    *,
    control_count: int,
    treatment_counts: tuple[int, ...],
    periods_per_cycle: int,
    grain: str,
    alternative: str,
    level: float,
    units: int,
    cycles: int,
) -> MultiArmDesign | None:
    """The admitted cell nearest the requested design, or None when no row can admit one.

    Candidates share the schedule, grain, alternative and compiled level, and their own
    minimum cell must be admitted; the nearest is the smallest shortfall from that cell.
    """
    candidates = [
        row
        for row in table
        if (row.control_count, row.treatment_counts, row.periods_per_cycle, row.grain)
        == (control_count, treatment_counts, periods_per_cycle, grain)
        and row.alternative == alternative
        and _within_ulp(level, row.alpha)
        and row.admits(row.min_units, row.min_cycles)
    ]
    if not candidates:
        return None
    return min(
        candidates,
        key=lambda row: max(row.min_units - units, row.min_cycles - cycles, 0),
    )


def _refuse_excess_primaries(primaries: Sequence[str]) -> None:
    """Refuse more than ``_MAX_PRIMARIES`` primary metrics before any level is read."""
    if len(primaries) > _MAX_PRIMARIES:
        refuse_multi_arm_design(
            message=(
                f"at most {_MAX_PRIMARIES} primary metrics can be evaluated for a multi-arm "
                f"design; got {len(primaries)}"
            ),
            metric=primaries,
            nearest_admitted=None,
        )


def admit_multi_arm_design(
    assignment: SwitchbackAssignment,
    *,
    control: str,
    units: int,
    cycles: int,
    metric_tests: Mapping[str, tuple[Alternative, float, Role]],
    table: Sequence[MultiArmDesign] | None = None,
) -> None:
    """Refuse unless every metric's (alternative, compiled level) is admitted for this design.

    Each metric is judged on its compiled level under one rule, so a primary's level is already
    split per arm. More than three primary metrics refuse before any level is read.
    """
    if table is None:
        table = MULTI_ARM_ADMISSION
    sequence = assignment.sequence
    if sequence.scheme != "fixed_count":
        refuse_multi_arm_design(
            message="multi-arm admission covers fixed-count switchback schedules only",
            metric=None,
            nearest_admitted=None,
        )
    treated = sequence.treated_periods
    if isinstance(treated, dict):
        treatment_counts = tuple(sorted(n for arm, n in treated.items() if arm != control))
    else:
        treatment_counts = (treated,)
    periods = assignment.periods_per_cycle
    control_count = periods - sum(treatment_counts)
    grain = sequence.independence_unit
    primaries = tuple(name for name, (_, _, role) in metric_tests.items() if role == "primary")
    _refuse_excess_primaries(primaries)
    for name, (alternative, level, _role) in metric_tests.items():
        admitted = any(
            (row.control_count, row.treatment_counts, row.periods_per_cycle, row.grain)
            == (control_count, treatment_counts, periods, grain)
            and row.alternative == alternative
            and _within_ulp(level, row.alpha)
            and row.admits(units, cycles)
            for row in table
        )
        evaluated = any(_within_ulp(level, reference) for reference in EVALUATED_LEVELS)
        if not (admitted and evaluated):
            refuse_multi_arm_design(
                message=(
                    f"metric {name!r} is not evaluated for this multi-arm design: its "
                    "alternative, level, or sample size is outside the admission table"
                ),
                metric=name,
                nearest_admitted=_nearest_admitted(
                    table,
                    control_count=control_count,
                    treatment_counts=treatment_counts,
                    periods_per_cycle=periods,
                    grain=grain,
                    alternative=alternative,
                    level=level,
                    units=units,
                    cycles=cycles,
                ),
            )


_WAREHOUSE_CUPED_FORM = (
    "decision_method: {name: cuped, variance_reduction: cuped, "
    "covariates: [{name: <column>, kind: continuous}]}"
)


def _admit_multi_arm_registration(
    study: SwitchbackStudyEnvelope,
    procedures: Mapping[str, ContrastDecisionProcedure],
    *,
    control: str,
    treatments: tuple[str, ...],
    plan: AnalysisPlan | None = None,
) -> None:
    """Refuse a several-arm registration the committed multi-arm admission table does not cover.

    Runs before any frame or table is read. The plan-level limits (at most three primary
    metrics, and a plan alpha at a base level) hold whenever several arms are declared. The
    design is judged only when the study declares its units; a registration without them is
    checked against the plan-level limits alone.
    """
    if len(treatments) < 2:
        return
    primaries = [name for name, procedure in procedures.items() if procedure.role == "primary"]
    _refuse_excess_primaries(primaries)
    if plan is not None and plan.alpha not in _BASE_ALPHAS:
        refuse_multi_arm_design(
            message=f"a multi-arm design admits plan alpha {_BASE_ALPHAS}; got {plan.alpha}",
            metric=None,
            nearest_admitted=None,
        )
    roster = study.observation_design
    if roster is None or roster.units is None:
        return
    admit_multi_arm_design(
        study.assignment,
        control=control,
        units=len(roster.units),
        cycles=roster.cycles,
        metric_tests={name: (p.alternative, p.alpha, p.role) for name, p in procedures.items()},
    )


def _warehouse_reject(*, message: str, field: str, **context: object) -> NoReturn:
    """Reject on the warehouse route, where CUPED is declared as YAML under decision_method."""
    if context.get("reason") != "cuped_requires_mean":
        message = f"Declare the switchback adjustment as {_WAREHOUSE_CUPED_FORM}."
    refuse_switchback_metric(
        message=message,
        field="decision_method.covariates" if field == "covariates" else field,
        **context,
    )


def _is_binding(covariate: Any) -> bool:
    """Only CupedCovariateBinding declares a property field, so its presence marks a binding."""
    return "property" in type(covariate).model_fields


def forecast_column_for(
    metric_name: str,
    metric_type: str | None,
    method: CupedMethodFields | None,
    reject: Reject,
) -> str | None:
    """Return the forecast column a CUPED method adjusts by, or None when not CUPED.

    Shared by the dataframe and warehouse routes so both admit the same forecast contract.
    ``reject`` receives the shared field name ``covariates`` and maps it to its route's key.
    """
    if method is None or method.variance_reduction != "cuped":
        return None
    if metric_type != "mean":
        reject(
            message=f"CUPED on this switchback requires a mean, not {metric_type!r}.",
            metric=metric_name,
            field="decision_method",
            reason="cuped_requires_mean",
        )
    if (
        method.name != "cuped"
        or method.conversion_inference != "auto"
        or method.procedure is not None
    ):
        reject(
            message="Declare the switchback adjustment with Method.cuped(covariates='column').",
            metric=metric_name,
            field="decision_method",
            reason="ignored_metric_option",
        )
    covariates = method.covariates
    if (
        not covariates
        or len(covariates) != 1
        or covariates[0].kind != "continuous"
        or covariates[0].missing != "refuse"
        or _is_binding(covariates[0])
    ):
        reject(
            message="Declare one complete numeric forecast column for switchback CUPED.",
            metric=metric_name,
            field="covariates",
            reason="invalid_forecast_declaration",
        )
    return covariates[0].name


def forecast_column(spec: MetricSpec, reject: Reject) -> str | None:
    """Dataframe route: refuse learner options on mean CUPED, then apply the shared contract."""
    method = spec.decision_method
    if (
        method is not None
        and method.variance_reduction == "cuped"
        and spec.type == "mean"
        and (
            method.propensity_learner is not None
            or method.outcome_learner is not None
            or method.folds is not None
        )
    ):
        reject(
            message="Declare the switchback adjustment with Method.cuped(covariates='column').",
            metric=spec.name,
            field="decision_method",
            reason="ignored_metric_option",
        )
    return forecast_column_for(spec.name, spec.type, method, reject)


def _warehouse_forecast_columns(
    entries: tuple[Any, ...], metrics: tuple[Any, ...]
) -> dict[str, str]:
    """Return CUPED forecast columns read from plan entries on the warehouse route."""
    metric_types = {metric.name: metric.type for metric in metrics}
    forecasts: dict[str, str] = {}
    for entry in entries:
        if isinstance(entry, str) or getattr(entry, "decision_method", None) is None:
            continue
        column = forecast_column_for(
            entry.metric,
            metric_types.get(entry.metric),
            entry.decision_method,
            _warehouse_reject,
        )
        if column is not None:
            forecasts[entry.metric] = column
    return forecasts


def _refuse_unmatched_forecast_relation(
    forecasts: dict[str, str], *, warehouse_forecasts: bool | None
) -> None:
    """The declaration's ``forecasts`` relation must exist exactly when a plan entry uses CUPED."""
    if warehouse_forecasts is None:
        return
    if forecasts and not warehouse_forecasts:
        refuse_switchback_metric(
            message="CUPED on this warehouse switchback requires a forecasts relation on the design",
            field="design.forecasts",
            reason="pre_assignment_forecasts_required",
        )
    if warehouse_forecasts and not forecasts:
        refuse_switchback_metric(
            message=f"a forecasts relation requires a plan entry with {_WAREHOUSE_CUPED_FORM}",
            field="design.forecasts",
            reason="unused_forecasts",
        )


def treatment_arm_count(assignment: SwitchbackAssignment) -> int:
    """Treatment arms the assignment declares: the per-arm mapping's size, or one."""
    treated = getattr(assignment.sequence, "treated_periods", None)
    return len(treated) if isinstance(treated, dict) else 1


def validate_switchback_metric_admission(
    metrics: Iterable[Any],
    plan: Any,
    *,
    schedule: Any = None,
    pre_assignment_forecasts: Any = None,
    warehouse_forecasts: bool | None = None,
    assignment: SwitchbackAssignment | None = None,
    fact_columns: Iterable[tuple[str, str | None]] = (),
    treatment_arms: int = 1,
) -> dict[str, str]:
    """Reject unsupported metric, plan, and forecast declarations for switchbacks.

    ``warehouse_forecasts`` is None on the dataframe route. On the warehouse route it says
    whether the declaration carries a ``forecasts`` relation, and CUPED is read from plan entries.
    ``assignment`` is None on the dataframe route. ``fact_columns`` pairs each warehouse fact
    with its value column; a fact with no column is an occurrence fact, which a calendar counts.
    """
    calendar = assignment is not None and assignment.calendar is not None
    occurrence_facts = frozenset(name for name, column in fact_columns if column is None)
    metrics = tuple(metrics)
    unsupported = [
        metric.name for metric in metrics if metric.type not in ("mean", "conversion", "ratio")
    ]
    if unsupported:
        refuse_switchback_metric(
            message=(
                "switchback metrics must be a mean, a conversion or a ratio; "
                f"unsupported metrics: {unsupported!r}"
            ),
            metrics=unsupported,
            reason="unsupported_metric_type",
        )
    if schedule is not None:
        schedule.validate_metrics(metrics)

    entries = () if plan is None else (*plan.primaries, *(plan.secondaries or ()), *plan.guardrails)
    for entry in entries:
        if isinstance(entry, str):
            continue
        if getattr(entry, "covariates", ()) or getattr(entry, "wants_cuped_multicovariate", False):
            refuse_switchback_metric(
                message=(
                    "switchback plans cannot use cuped_multicovariate or per-metric covariates; "
                    "use from_unit_summary, from_unit_panel, definitions, or a covariate "
                    "artifact for independent-unit randomized inference"
                ),
                field="covariates",
                reason="cuped_linear_construction_unsupported",
            )

    forecasts: dict[str, str] = {}
    for metric in metrics:
        measures = (metric.numerator, metric.denominator) if metric.type == "ratio" else (metric,)
        for measure in measures:
            if getattr(measure, "filters", ()):
                refuse_switchback_metric(
                    message=f"switchback metric {metric.name!r} declares measure filters that switchback aggregation does not apply",
                    metric=metric.name,
                    field="filters",
                    reason="unsupported_measure",
                )
            aggregation = getattr(measure, "aggregation", None)
            occurrence = calendar and getattr(measure, "fact", None) in occurrence_facts
            if occurrence and aggregation not in (None, "count"):
                refuse_switchback_metric(
                    message=f"switchback metric {metric.name!r} counts calendar occurrences, so it supports only aggregation='count'",
                    metric=metric.name,
                    field="aggregation",
                    reason="unsupported_measure",
                    route="declare aggregation: count",
                )
            if aggregation is not None and aggregation != "sum" and not occurrence:
                refuse_switchback_metric(
                    message=f"switchback metric {metric.name!r} declares aggregation={aggregation!r}, which switchback aggregation does not reproduce",
                    metric=metric.name,
                    field="aggregation",
                    reason="unsupported_measure",
                    route="declare aggregation: sum",
                )
        if getattr(metric, "winsorization", None) is not None:
            refuse_switchback_metric(
                message=f"switchback metric {metric.name!r} declares winsorization, which switchback aggregation does not apply",
                metric=metric.name,
                field="winsorization",
                reason="ignored_metric_option",
            )
        missing = getattr(metric, "missing", "error")
        if missing != "error" and not (schedule is not None and missing == "zero"):
            refuse_switchback_metric(
                message=f"switchback metric {metric.name!r} declares missing={missing!r}, which switchback aggregation does not apply",
                metric=metric.name,
                field="missing",
                policy=missing,
                reason="ignored_metric_option",
            )
        methods = (
            () if getattr(metric, "decision_method", None) is None else (metric.decision_method,)
        ) + tuple(getattr(metric, "sensitivity_methods", ()))
        if any(
            getattr(method, "variance_reduction", None) == "cuped_multicovariate"
            for method in methods
        ):
            refuse_switchback_metric(
                message=(
                    f"switchback metric {metric.name!r} cannot use cuped_multicovariate; "
                    "use from_unit_summary, from_unit_panel, definitions, or a covariate "
                    "artifact for independent-unit randomized inference"
                ),
                metric=metric.name,
                field="covariates",
                reason="cuped_linear_construction_unsupported",
            )
        column = (
            None
            if warehouse_forecasts is not None
            else forecast_column(metric, refuse_switchback_metric)
        )
        if column is not None:
            forecasts[metric.name] = column
        unsupported_method = getattr(metric, "decision_method", None) is not None and column is None
        if warehouse_forecasts is not None and getattr(metric, "decision_method", None) is not None:
            unsupported_method = True
        if unsupported_method or getattr(metric, "sensitivity_methods", ()):
            field = "decision_method" if unsupported_method else "sensitivity_methods"
            refuse_switchback_metric(
                message=f"switchback metric {metric.name!r} declares {field}, which switchback procedures do not apply",
                metric=metric.name,
                field=field,
                reason="ignored_metric_option",
            )
        if getattr(metric, "prior", None) is not None:
            refuse_switchback_metric(
                message=f"switchback metric {metric.name!r} declares prior, which switchback procedures do not apply",
                metric=metric.name,
                field="prior",
                reason="ignored_metric_option",
            )
    if warehouse_forecasts is not None:
        forecasts.update(_warehouse_forecast_columns(entries, metrics))
    elif pre_assignment_forecasts is not None and not forecasts:
        refuse_switchback_metric(
            message="A forecast frame requires a mean with Method.cuped(covariates='column').",
            field="pre_assignment_forecasts",
            reason="unused_forecasts",
        )
    if treatment_arms > 1:
        for metric in metrics:
            if metric.type == "ratio" or metric.name in forecasts:
                refuse_multi_arm_design(
                    message=(
                        f"metric {metric.name!r} is a ratio or forecast-adjusted metric; "
                        "a multi-arm switchback cannot evaluate it"
                    ),
                    metric=metric.name,
                    nearest_admitted=None,
                )
    _refuse_unmatched_forecast_relation(forecasts, warehouse_forecasts=warehouse_forecasts)
    if any(getattr(metric, "window_days", None) is not None for metric in metrics):
        refuse_switchback_metric(
            message="switchback metrics do not support window_days",
            field="window_days",
            reason="unsupported_metric_option",
        )
    return forecasts
