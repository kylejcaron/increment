"""increment - A/B testing querying and stats engine."""
# The TYPE_CHECKING imports below provide signatures for the lazy root exports.

import importlib
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from increment._binding import ExperimentReader
    from increment._frame_switchback_observations import SwitchbackObservationSchedule
    from increment._frame_switchback_schedule import draw_switchback_schedule
    from increment._run import RunResult, run
    from increment.builders import (
        from_definitions,
        from_frame,
        from_moments,
        from_switchback_frame,
        from_unit_day_artifact,
    )
    from increment.declarations import Method
    from increment.errors import UnverifiedWarehouseWarning
    from increment.evidence import EvidenceProvider
    from increment.frame import MetricSpec
    from increment.kernel.contracts import View
    from increment.kernel.experiment import Experiment, SourceReference
    from increment.kernel.resolver import Runnable, runnable
    from increment.result_envelope import render
    from increment.semantics.design import (
        AdjustmentSet,
        Design,
        Encouragement,
        ExclusionRestriction,
        IdentificationGate,
        Observational,
        Randomized,
        UptakeSpec,
    )
    from increment.semantics.loader import load as load_definitions
    from increment.semantics.models import (
        AnalysisPlan,
        CupedCovariate,
        CupedCovariateBinding,
        Definitions,
        ExperimentMetric,
        InferenceSpec,
        MethodSpec,
        Metric,
        MultiplicitySpec,
        Winsorization,
    )
    from increment.semantics.models import Experiment as ExperimentDefinition

try:
    __version__ = version("increment")
except PackageNotFoundError:  # pragma: no cover - source tree without an install
    __version__ = "0.0.0.dev0"

__all__ = [
    "Experiment",
    "ExperimentDefinition",
    "ExperimentReader",
    "SourceReference",
    "View",
    "RunResult",
    "run",
    "render",
    "from_frame",
    "from_definitions",
    "load_definitions",
    "from_unit_day_artifact",
    "from_switchback_frame",
    "draw_switchback_schedule",
    "SwitchbackObservationSchedule",
    "from_moments",
    "Runnable",
    "runnable",
    "Definitions",
    "Metric",
    "MetricSpec",
    "CupedCovariate",
    "CupedCovariateBinding",
    "Winsorization",
    "Design",
    "Randomized",
    "Observational",
    "Encouragement",
    "UptakeSpec",
    "ExclusionRestriction",
    "AdjustmentSet",
    "IdentificationGate",
    "AnalysisPlan",
    "MultiplicitySpec",
    "ExperimentMetric",
    "InferenceSpec",
    "Method",
    "MethodSpec",
    "__version__",
    "EvidenceProvider",
    "UnverifiedWarehouseWarning",
]

_LAZY_IMPORTS = {
    "RunResult": ("increment._run", "RunResult"),
    "run": ("increment._run", "run"),
    "Experiment": ("increment.kernel.experiment", "Experiment"),
    "SourceReference": ("increment.kernel.experiment", "SourceReference"),
    "ExperimentReader": ("increment._binding", "ExperimentReader"),
    "View": ("increment.kernel.contracts", "View"),
    "from_frame": ("increment.builders", "from_frame"),
    "render": ("increment.result_envelope", "render"),
    "from_definitions": ("increment.builders", "from_definitions"),
    "load_definitions": ("increment.semantics.loader", "load"),
    "from_unit_day_artifact": ("increment.builders", "from_unit_day_artifact"),
    "from_switchback_frame": ("increment.builders", "from_switchback_frame"),
    "draw_switchback_schedule": (
        "increment._frame_switchback_schedule",
        "draw_switchback_schedule",
    ),
    "SwitchbackObservationSchedule": (
        "increment._frame_switchback_observations",
        "SwitchbackObservationSchedule",
    ),
    "from_moments": ("increment.builders", "from_moments"),
    "Runnable": ("increment.kernel.resolver", "Runnable"),
    "runnable": ("increment.kernel.resolver", "runnable"),
    "MetricSpec": ("increment.frame", "MetricSpec"),
    "CupedCovariate": ("increment.semantics.models", "CupedCovariate"),
    "CupedCovariateBinding": ("increment.semantics.models", "CupedCovariateBinding"),
    "MethodSpec": ("increment.semantics.models", "MethodSpec"),
    "Design": ("increment.semantics.design", "Design"),
    "Randomized": ("increment.semantics.design", "Randomized"),
    "Observational": ("increment.semantics.design", "Observational"),
    "Encouragement": ("increment.semantics.design", "Encouragement"),
    "UptakeSpec": ("increment.semantics.design", "UptakeSpec"),
    "ExclusionRestriction": ("increment.semantics.design", "ExclusionRestriction"),
    "AdjustmentSet": ("increment.semantics.design", "AdjustmentSet"),
    "IdentificationGate": ("increment.semantics.design", "IdentificationGate"),
    "Method": ("increment.estimation.engine", "Method"),
    "Definitions": ("increment.semantics.models", "Definitions"),
    "ExperimentDefinition": ("increment.semantics.models", "Experiment"),
    "ExperimentMetric": ("increment.semantics.models", "ExperimentMetric"),
    "Metric": ("increment.semantics.models", "Metric"),
    "Winsorization": ("increment.semantics.models", "Winsorization"),
    "AnalysisPlan": ("increment.semantics.models", "AnalysisPlan"),
    "MultiplicitySpec": ("increment.semantics.models", "MultiplicitySpec"),
    "InferenceSpec": ("increment.semantics.models", "InferenceSpec"),
    "EvidenceProvider": ("increment.evidence", "EvidenceProvider"),
    "UnverifiedWarehouseWarning": ("increment.errors", "UnverifiedWarehouseWarning"),
}

# Public submodules load only when imported; attribute access before that names the import.
_SUBMODULES = frozenset(
    {
        "artifacts",
        "assignment",
        "dashboard",
        "digest",
        "errors",
        "estimators",
        "evidence",
        "overlap",
        "power",
        "query",
        "results",
        "simulate",
        "store",
        "tables",
        "workflows",
    }
)


def __getattr__(name: str) -> Any:
    try:
        module_name, attr_name = _LAZY_IMPORTS[name]
    except KeyError:
        message = f"module {__name__!r} has no attribute {name!r}"
        if name in _SUBMODULES:
            message += f"; import the submodule first: from {__name__}.{name} import ..."
        raise AttributeError(message) from None
    value = getattr(importlib.import_module(module_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(__all__)
