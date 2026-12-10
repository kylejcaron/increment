from __future__ import annotations

import dataclasses
import hashlib
import reprlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, cast

from pydantic import BaseModel

from increment._canonical import (
    CanonicalJSONError,
    CanonicalNumberError,
    canonical_json_bytes,
    canonical_json_loads,
)
from increment._evidence_types import EvidenceScope
from increment._source_types import (
    EvidenceCapabilities,
    ScalarEvidenceDeclaration,
    effective_capabilities,
)
from increment.errors import CodedError, _thaw
from increment.kernel.contracts import (
    AnalysisRequest,
    ImplementationRef,
    Registration,
    View,
    _refuse,
    contract_hash,
    declared_breakouts,
)

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

    from increment.declarations import Learner
    from increment.kernel.ports import ResultsStorePort

type DeclarationValue = (
    None
    | bool
    | int
    | float
    | str
    | Fraction
    | Callable[[], Learner]
    | BaseModel
    | DataclassInstance
    | ResultsStorePort
    | list[DeclarationValue]
    | tuple[DeclarationValue, ...]
    | Mapping[str, DeclarationValue]
)
"""One recorded experiment declaration value.

Models and dataclasses are frozen into mappings and lists into tuples at construction.
Learner factories and Fractions stay as given; a learner factory makes the experiment
non-portable, and a results store as a request option is refused at run.
"""

_DISPLAY = reprlib.Repr(maxlist=5, maxstring=48)


@dataclass(frozen=True, slots=True)
class SourceReference:
    """A named, portable reference to evidence and its recorded declarations."""

    name: str
    uri: str
    expected_digest: str | None = None
    schema: Mapping[str, str] | None = None
    capabilities: EvidenceCapabilities | None = None
    declaration_version: int = 1

    def __post_init__(self) -> None:
        if not self.name or not self.uri or self.declaration_version < 1:
            _refuse("kernel.request.invalid", field="source name, URI, or declaration version")
        if self.schema is not None:
            object.__setattr__(self, "schema", MappingProxyType(dict(sorted(self.schema.items()))))
        if self.capabilities is not None:
            object.__setattr__(self, "capabilities", effective_capabilities(self.capabilities))
        if self.capabilities is not None and self.capabilities.scalar is not None:
            scalar = self.capabilities.scalar
            frozen = dataclasses.replace(
                scalar,
                bindings=(
                    None
                    if scalar.bindings is None
                    else MappingProxyType(
                        {name: tuple(bindings) for name, bindings in scalar.bindings.items()}
                    )
                ),
            )
            object.__setattr__(
                self, "capabilities", dataclasses.replace(self.capabilities, scalar=frozen)
            )

    def canonical_payload(self) -> dict[str, object]:
        return {
            "name": self.name,
            "uri": self.uri,
            "expected_digest": self.expected_digest,
            "schema": None if self.schema is None else dict(self.schema),
            "capabilities": _capability_payload(self.capabilities),
            "declaration_version": self.declaration_version,
        }

    def identity_payload(self) -> dict[str, object]:
        """The canonical payload without recorded column types, which never change an analysis."""
        return {**self.canonical_payload(), "schema": None}

    def __reduce__(self) -> tuple[type[SourceReference], tuple[object, ...]]:
        capabilities = self.capabilities
        if capabilities is not None and capabilities.scalar is not None:
            bindings = capabilities.scalar.bindings
            scalar = dataclasses.replace(
                capabilities.scalar, bindings=None if bindings is None else dict(bindings)
            )
            capabilities = dataclasses.replace(capabilities, scalar=scalar)
        return type(self), (
            self.name,
            self.uri,
            self.expected_digest,
            None if self.schema is None else dict(self.schema),
            capabilities,
            self.declaration_version,
        )

    @classmethod
    def from_payload(cls, payload: Mapping[str, object]) -> SourceReference:
        raw_capabilities = payload.get("capabilities")
        expected_digest = payload.get("expected_digest")
        schema = payload.get("schema")
        return cls(
            name=str(payload["name"]),
            uri=str(payload["uri"]),
            expected_digest=expected_digest if isinstance(expected_digest, str) else None,
            schema=cast(Mapping[str, str], schema) if isinstance(schema, Mapping) else None,
            capabilities=(
                _capabilities_from_payload(cast(Mapping[str, object], raw_capabilities))
                if isinstance(raw_capabilities, Mapping)
                else None
            ),
            declaration_version=int(cast(int, payload.get("declaration_version", 1))),
        )


def _json_value(value: Any) -> Any:
    if callable(value):
        _refuse("kernel.method.implementation_ref_missing", field="callable")
    if isinstance(value, Fraction):
        return str(value)
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: _json_value(getattr(value, field.name))
            for field in dataclasses.fields(value)
        }
    if isinstance(value, Mapping):
        return {
            str(key): _json_value(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (set, frozenset)):
        return sorted((_json_value(item) for item in value), key=canonical_json_bytes)
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    return value


def _serialization_model(value: Any) -> Any:
    """Normalize immutable containers without changing declared model fields."""
    if callable(value):
        return value
    if isinstance(value, BaseModel):
        return type(value).model_construct(
            _fields_set=value.model_fields_set,
            **{
                name: _serialization_model(getattr(value, name))
                for name in type(value).model_fields
            },
        )
    if isinstance(value, Mapping):
        return {key: _serialization_model(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return tuple(_serialization_model(item) for item in value)
    return value


def _contains_runtime_callable(value: Any) -> bool:
    if callable(value):
        return True
    if isinstance(value, BaseModel):
        return any(
            _contains_runtime_callable(getattr(value, name)) for name in type(value).model_fields
        )
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return any(
            _contains_runtime_callable(getattr(value, field.name))
            for field in dataclasses.fields(value)
        )
    if isinstance(value, Mapping):
        return any(_contains_runtime_callable(item) for item in value.values())
    if isinstance(value, (tuple, list)):
        return any(_contains_runtime_callable(item) for item in value)
    return False


def _freeze(value: Any) -> Any:
    if callable(value):
        return value
    if isinstance(value, BaseModel):
        fields = _serialization_model(value).model_dump(mode="python")
        # Python-mode dumps can still turn a callable BaseModel factory into a dict.
        # Keep runtime-bearing branches; honor serializers on portable branches.
        for name in fields:
            raw = getattr(value, name, None)
            if _contains_runtime_callable(raw):
                fields[name] = raw
        return _freeze(fields)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _freeze(
            {field.name: getattr(value, field.name) for field in dataclasses.fields(value)}
        )
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value


def _hashable(value: object) -> object:
    """A hashable stand-in that is equal whenever the values compare equal."""
    if isinstance(value, Mapping):
        return frozenset((key, _hashable(item)) for key, item in value.items())
    if isinstance(value, (tuple, list)):
        return tuple(_hashable(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(_hashable(item) for item in value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return tuple(
            _hashable(getattr(value, field.name))
            for field in dataclasses.fields(value)
            if field.compare
        )
    return value


def _canonical_refusal_field(exc: CanonicalJSONError, *, writer: bool = False) -> str:
    """The rule a canonical JSON value broke, worded for the refusal line."""
    if exc.code == "artifact.digest.nonfinite":
        return "numbers must be finite"
    if isinstance(exc, CanonicalNumberError):
        if writer:
            return "integers must have magnitude below 2^53; pass a float for larger values"
        return (
            "integers of magnitude 2^53 or more must be written the way their float prints "
            "(e.g. 10000000000000000)"
        )
    if exc.code == "artifact.digest.recanonicalize":
        return "JSON keys must be unique"
    return "JSON must be canonical"


_UNPORTABLE_IDENTITY_CODES = frozenset(
    {"kernel.method.implementation_ref_missing", "kernel.request.invalid"}
)


def _encoded(payload: Callable[[], dict[str, object]], *, portable: bool = True) -> str:
    try:
        return canonical_json_bytes(payload()).decode("utf-8")
    except CanonicalNumberError as exc:
        _refuse("kernel.request.invalid", field=_canonical_refusal_field(exc, writer=True))
    except (TypeError, ValueError) as exc:
        if portable:
            raise CodedError(
                "Experiment contains values that cannot be represented portably",
                code="kernel.method.implementation_ref_missing",
                context={"field": "callable"},
            ) from exc
        raise


def _capability_payload(value: EvidenceCapabilities | None) -> dict[str, object] | None:
    if value is None:
        return None
    payload = _json_value(value)
    defaults = effective_capabilities(
        dataclasses.replace(
            value,
            value_scale_overrides=None,
            fixed_triggered=None,
            windowed_breakout_quantiles=None,
            temporal_quantiles=None,
            temporal_clusters=None,
            dimensioned_daily_metrics=None,
        )
    )
    for name in (
        "value_scale_overrides",
        "fixed_triggered",
        "windowed_breakout_quantiles",
        "temporal_quantiles",
        "temporal_clusters",
        "dimensioned_daily_metrics",
    ):
        if getattr(value, name) is None or getattr(value, name) == getattr(defaults, name):
            del payload[name]
    # Unset route values preserve declarations recorded before the field existed.
    if value.grain_route is None:
        del payload["grain_route"]
    if not value.snapshot_required_metrics:
        del payload["snapshot_required_metrics"]
    if not value.roster_required_metrics:
        del payload["roster_required_metrics"]
    return payload


def _capabilities_from_payload(payload: Mapping[str, object]) -> EvidenceCapabilities:
    values: dict[str, Any] = dict(payload)
    for name in ("grains", "operations", "count_grains", "populations", "sql_grains"):
        values[name] = frozenset(values.get(name, ()))
    if values.get("available_covariates") is not None:
        values["available_covariates"] = frozenset(values["available_covariates"])
    values["breakouts"] = tuple(values.get("breakouts", ()))
    values["snapshot_required_metrics"] = tuple(values.get("snapshot_required_metrics", ()))
    values["roster_required_metrics"] = tuple(values.get("roster_required_metrics", ()))
    scalar = values.get("scalar")
    if isinstance(scalar, Mapping):
        scalar_values = dict(scalar)
        for name in ("anonymous_metrics", "covariate_grains"):
            if scalar_values.get(name) is not None:
                scalar_values[name] = frozenset(scalar_values[name])
        for name in ("recipe_configs",):
            scalar_values[name] = tuple(scalar_values.get(name, ()))
        scalar_values["bindings"] = scalar_values.get("bindings")
        from pydantic import TypeAdapter

        from increment._analysis_config import ResolvedMetricConfig
        from increment.semantics.models import CupedCovariate, CupedCovariateBinding

        scalar_values["recipe_configs"] = TypeAdapter(
            tuple[ResolvedMetricConfig, ...]
        ).validate_python(scalar_values["recipe_configs"])
        if scalar_values["bindings"] is not None:
            scalar_values["bindings"] = TypeAdapter(
                dict[str, tuple[CupedCovariateBinding | CupedCovariate, ...]]
            ).validate_python(scalar_values["bindings"])
        values["scalar"] = ScalarEvidenceDeclaration(**scalar_values)
    return EvidenceCapabilities(**values)


@dataclass(frozen=True, slots=True)
class Experiment:
    """Immutable, serializable description of an analysis and its data sources."""

    experiment_id: str
    design: Mapping[str, object]
    metrics: Mapping[str, object]
    registration: Registration
    source_refs: tuple[SourceReference, ...]
    views: tuple[View, ...]
    implementation_refs: Mapping[tuple[str, str], ImplementationRef] = dataclasses.field(
        default_factory=dict
    )
    package_version: str = "0"
    analysis_context: Mapping[str, DeclarationValue] = dataclasses.field(default_factory=dict)
    operations: Mapping[str, str] = dataclasses.field(default_factory=dict)
    request_options: Mapping[str, DeclarationValue] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        views = tuple(self.views)
        operations = dict(self.operations)
        migrated_operations: set[str] = set()
        normalized_views = []
        for view in views:
            legacy_hash = view.hash()
            operation = operations.get(legacy_hash)
            expected = {"daily": "run_daily", "asof": "run_asof"}.get(view.view)
            if expected is not None and operation == expected:
                view = view.model_copy(update={"values": True})
                migrated_operations.add(legacy_hash)
            normalized_views.append(view)
        for legacy_hash in migrated_operations:
            operations.pop(legacy_hash)
        views = tuple(normalized_views)
        object.__setattr__(self, "views", views)
        object.__setattr__(self, "operations", MappingProxyType(operations))
        if "capture" in self.request_options:
            _refuse("kernel.request.capture_not_supported")
        if "population" in self.request_options:
            _refuse("kernel.request.population_scope_only")
        if not self.experiment_id or not self.source_refs or not self.views:
            _refuse("kernel.request.invalid", field="experiment id, source references, or scopes")
        names = tuple(source.name for source in self.source_refs)
        if len(set(names)) != len(names):
            _refuse("kernel.request.invalid", field="duplicate source reference names")
        view_hashes = tuple(view.hash() for view in views)
        if len(set(view_hashes)) != len(view_hashes):
            _refuse("kernel.request.invalid", field="duplicate experiment scopes")
        object.__setattr__(self, "design", _freeze(self.design))
        object.__setattr__(self, "metrics", _freeze(self.metrics))
        object.__setattr__(self, "source_refs", tuple(self.source_refs))
        object.__setattr__(
            self, "implementation_refs", MappingProxyType(dict(self.implementation_refs))
        )
        object.__setattr__(self, "analysis_context", _freeze(self.analysis_context))
        object.__setattr__(self, "request_options", _freeze(self.request_options))

    def __reduce__(self) -> tuple[type[Experiment], tuple[object, ...]]:
        """Rebuild from plain containers; typed values such as views stay typed."""
        return type(self), tuple(
            _thaw(getattr(self, field.name)) for field in dataclasses.fields(self)
        )

    def __hash__(self) -> int:
        """Hash the compared fields; ``hash()`` may separate values that compare equal."""
        return hash(_hashable(self))

    def canonical_payload(self) -> dict[str, object]:
        return {
            "schema_version": 1,
            "experiment_id": self.experiment_id,
            "design": _json_value(self.design),
            "metrics": _json_value(self.metrics),
            "registration": self.registration.canonical_payload(),
            "source_refs": [item.canonical_payload() for item in self.source_refs],
            "scopes": [item.canonical_payload() for item in self.views],
            "implementation_refs": [
                {
                    "method_instance_id": key[0],
                    "learner_role": key[1],
                    "implementation": value.canonical_payload(),
                }
                for key, value in sorted(self.implementation_refs.items())
            ],
            "package_version": self.package_version,
            "analysis_context": _json_value(self.analysis_context),
            "operations": dict(self.operations),
            "request_options": _json_value(self.request_options),
        }

    def to_json(self, *, portable: bool = True) -> str:
        return _encoded(self.canonical_payload, portable=portable)

    @classmethod
    def from_json(cls, value: str | bytes) -> Experiment:
        try:
            payload = canonical_json_loads(value)
        except CanonicalJSONError as exc:
            _refuse("kernel.request.invalid", field=_canonical_refusal_field(exc))
        if not isinstance(payload, dict) or payload.get("schema_version") != 1:
            _refuse("kernel.request.invalid", field="unsupported experiment format")
        design = payload.get("design")
        if isinstance(design, Mapping):
            from increment.semantics.design import _refuse_unsupported_design_mechanism

            _refuse_unsupported_design_mechanism(design.get("mechanism"))
        analysis_context = payload.get("analysis_context", {})
        if isinstance(analysis_context, Mapping):
            from increment._runnability import refuse_recorded_margin_less_guardrail

            refuse_recorded_margin_less_guardrail(analysis_context, design)
        implementations = {
            (
                str(item["method_instance_id"]),
                str(item["learner_role"]),
            ): ImplementationRef.from_payload(item["implementation"])
            for item in payload.get("implementation_refs", ())
        }
        views = tuple(View.from_payload(item) for item in payload["scopes"])
        operations = payload.get("operations", {})
        return cls(
            experiment_id=str(payload["experiment_id"]),
            design=payload["design"],
            metrics=payload["metrics"],
            registration=Registration.from_payload(payload["registration"]),
            source_refs=tuple(
                SourceReference.from_payload(item) for item in payload["source_refs"]
            ),
            views=views,
            implementation_refs=implementations,
            package_version=str(payload["package_version"]),
            analysis_context=analysis_context,
            operations=operations,
            request_options=payload.get("request_options", {}),
        )

    def with_views(self, *views: View) -> Experiment:
        """Return this declaration with ``views`` added after its declared views."""
        hashes = tuple(view.hash() for view in (*self.views, *views))
        if not views or len(set(hashes)) != len(hashes):
            _refuse("kernel.request.invalid", field="empty or duplicate experiment scopes")
        return dataclasses.replace(self, views=(*self.views, *views))

    def __repr__(self) -> str:
        """One bounded line: the experiment, its design, metrics, views and identity prefix."""
        try:
            identity = self.hash()[:12]
        except CodedError as refusal:
            if refusal.code not in _UNPORTABLE_IDENTITY_CODES:
                raise
            identity = "not portable"
        design = self.design.get("mechanism", self.design.get("kind"))
        return (
            f"Experiment(experiment_id={_DISPLAY.repr(self.experiment_id)}, "
            f"design={_DISPLAY.repr(design)}, metrics={_DISPLAY.repr(list(self.metrics))}, "
            f"views={len(self.views)}, hash={identity!r})"
        )

    def hash(self) -> str:
        """Identity of the declared analysis; recorded column types do not change it."""
        return hashlib.sha256(_encoded(self._identity_payload).encode("utf-8")).hexdigest()

    def _identity_payload(self) -> dict[str, object]:
        return {
            **self.canonical_payload(),
            "source_refs": [item.identity_payload() for item in self.source_refs],
        }

    def provides(self) -> frozenset[str]:
        return frozenset(
            f"{source.name}.{name}" for source in self.source_refs for name in (source.schema or {})
        )

    def compile(self) -> tuple[EvidenceScope, tuple[AnalysisRequest, ...]]:
        from pydantic import TypeAdapter

        from increment.declarations import thaw
        from increment.semantics.models import Metric

        metrics = TypeAdapter(tuple[Metric, ...]).validate_python(
            thaw(tuple(self.metrics.values()))
        )
        selections = tuple(tuple(view.metrics) or metrics for view in self.views)
        breakouts = tuple(
            declared_breakouts(self.source_refs, view, self.analysis_context) for view in self.views
        )
        source = self.source_refs[0].name
        populations = tuple(dict.fromkeys(view.population for view in self.views))
        inventory = EvidenceScope(
            metrics=tuple(
                {metric.name: metric for selection in selections for metric in selection}.values()
            ),
            population=populations[0],
            populations=populations,
            breakouts=tuple(
                dict.fromkeys(identity for selection in breakouts for identity in selection)
            ),
        )
        requests = tuple(
            AnalysisRequest.from_requests(
                (
                    EvidenceScope(
                        metrics=selection,
                        population=view.population,
                        grain=view.grain,
                        breakouts=resolved_breakouts,
                    ),
                ),
                scope=view,
                registration_hash=self.registration.registration_hash,
                source_ref=source,
            )
            for view, selection, resolved_breakouts in zip(
                self.views, selections, breakouts, strict=True
            )
        )
        return inventory, requests

    @property
    def analysis_spec_hash(self) -> str:
        from increment._runnability import scope_operation

        return contract_hash(
            "analysis_spec",
            {
                "experiment_id": self.experiment_id,
                "design": _json_value(self.design),
                "metrics": _json_value(self.metrics),
                "registration_hash": self.registration.registration_hash,
                "source_refs": [item.identity_payload() for item in self.source_refs],
                "scopes": [item.canonical_payload() for item in self.views],
                "operations": {view.hash(): scope_operation(self, view) for view in self.views},
                "request_options": _json_value(self.request_options),
            },
        )

    @property
    def execution_identity_hash(self) -> str:
        return contract_hash(
            "execution_identity",
            {
                "analysis_spec_hash": self.analysis_spec_hash,
                "implementations": [
                    {
                        "method_instance_id": key[0],
                        "learner_role": key[1],
                        "implementation": value.canonical_payload(),
                    }
                    for key, value in sorted(self.implementation_refs.items())
                ],
                "package_version": self.package_version,
            },
        )
