from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

from increment.declarations import (
    ADJUSTMENTS,
    EstimatorRef,
    MomentsSpec,
    UnitRowsSpec,
    register,
    register_implementation,
    unregister_estimator,
)
from increment.estimators.registry import load


@contextmanager
def registered_adjustment(name: str, fn: Callable[..., Any]) -> Iterator[None]:
    """Register and fully remove one test plugin, including its estimator ref."""
    ADJUSTMENTS.register(name, fn)
    try:
        yield
    finally:
        ADJUSTMENTS.unregister(name)


@contextmanager
def registered_estimand_alias(name: str, estimand: str, base_estimator_id: str) -> Iterator[None]:
    """Register *name* as a selector declared with *estimand*, relabelling a registered base's rows."""
    estimator_id = f"observational.{name}"
    base = load(base_estimator_id)

    def estimate(inputs: Any, metric: Any, design: Any, **kwargs: Any) -> list[Any]:
        return [
            row.model_copy(update={"method": name})
            for row in base(inputs, metric, design, **kwargs)
        ]

    register(
        EstimatorRef(
            estimator_id,
            "",
            "",
            "panel",
            estimand,
            name,
            ((MomentsSpec("total"), UnitRowsSpec(covariates="design")),),
        )
    )
    register_implementation(estimator_id, estimate)
    try:
        yield
    finally:
        unregister_estimator(estimator_id)
