"""The shape that every export refusal shares."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import ClassVar


class ExportError(ValueError):
    """A selected definition cannot be exported without changing its meaning."""

    product: ClassVar[str]
    target: ClassVar[str]

    def __init__(self, code: str, metric: str | None, requirement: str) -> None:
        super().__init__(code, metric, requirement)

    @property
    def code(self) -> str:
        """Return the cause of the refusal."""
        return self.args[0]

    @property
    def context(self) -> Mapping[str, str | None]:
        """Return the metric, requirement, and target of the refusal."""
        return MappingProxyType(
            {"metric": self.args[1], "requirement": self.args[2], "target": self.target}
        )

    def __str__(self) -> str:
        _, metric, requirement = self.args
        subject = f"metric {metric!r}" if metric is not None else "the selection"
        return f"{self.product} cannot export {subject}: {requirement}"
