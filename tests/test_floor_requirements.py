"""Floor requirement check: extra-gated requirements are evaluated for the extras installed."""

from __future__ import annotations

from importlib import metadata
from types import SimpleNamespace

import pytest

from scripts import floor_requirements

pytestmark = pytest.mark.tooling


def _project_metadata(
    monkeypatch: pytest.MonkeyPatch,
    requires: dict[str, list[str]],
    installed: dict[str, str],
) -> None:
    """Expose project distributions with the given ``requires`` and installed versions."""

    def distribution(name: str) -> SimpleNamespace:
        if name not in requires:
            raise metadata.PackageNotFoundError(name)
        return SimpleNamespace(version="1.0.0", requires=requires[name])

    def version(name: str) -> str:
        if name not in installed:
            raise metadata.PackageNotFoundError(name)
        return installed[name]

    monkeypatch.setattr(
        floor_requirements,
        "metadata",
        SimpleNamespace(
            distribution=distribution,
            version=version,
            PackageNotFoundError=metadata.PackageNotFoundError,
        ),
    )


def test_violated_requirement_gated_on_selected_extra_is_reported(monkeypatch):
    _project_metadata(
        monkeypatch,
        {"increment": ['duckdb>=1.4; extra == "demo"']},
        {"duckdb": "1.3.1"},
    )

    assert len(floor_requirements.find_conflicts(("demo",))) == 1


def test_requirement_gated_on_unselected_extra_is_not_evaluated(monkeypatch):
    _project_metadata(
        monkeypatch,
        {"increment": ['duckdb>=1.4; extra == "demo"']},
        {"duckdb": "1.3.1"},
    )

    assert floor_requirements.find_conflicts(("tables",)) == []


def test_satisfied_requirement_gated_on_selected_extra_is_not_reported(monkeypatch):
    _project_metadata(
        monkeypatch,
        {"increment": ['duckdb>=1.4; extra == "demo"']},
        {"duckdb": "1.4.3"},
    )

    assert floor_requirements.find_conflicts(("demo",)) == []


def test_requirement_gated_on_extra_pulled_in_by_selected_extra_is_reported(monkeypatch):
    _project_metadata(
        monkeypatch,
        {
            "increment": [
                'increment[warehouse]; extra == "demo"',
                'sqlglot>=30.14,<30.18; extra == "warehouse"',
            ]
        },
        {"sqlglot": "30.18.0"},
    )

    assert len(floor_requirements.find_conflicts(("demo",))) == 1


def test_self_extra_is_not_activated_without_the_extra_that_pulls_it_in(monkeypatch):
    _project_metadata(
        monkeypatch,
        {
            "increment": [
                'increment[warehouse]; extra == "demo"',
                'sqlglot>=30.14,<30.18; extra == "warehouse"',
            ]
        },
        {"sqlglot": "30.18.0"},
    )

    assert floor_requirements.find_conflicts(("tables",)) == []


def test_violated_unconditional_requirement_is_reported_without_extras(monkeypatch):
    _project_metadata(monkeypatch, {"increment": ["pydantic>=2.14"]}, {"pydantic": "2.13.0"})

    assert len(floor_requirements.find_conflicts()) == 1
