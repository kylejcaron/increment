"""Verify dependency floors in the interpreter that executes the probe."""

from __future__ import annotations

import email
import json
import os
import re
import subprocess
import sys
import tempfile
import tomllib
import zipfile
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import Version

pytestmark = [pytest.mark.slow, pytest.mark.integration]

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
FLOOR_PYTHONS = ("3.12", "3.13", "3.14")
DOCUMENTED_CORE_PYTHONS = ("3.12", "3.13", "3.14", "3.15")

# Runs inside the floor session's environment and reports the installed version of
# each distribution named in FLOOR_PROBE_NAMES, so the test can compare them to the pins.
PROBE_SOURCE = """\
import importlib.metadata as metadata
import json
import os
import sys

names = json.loads(os.environ["FLOOR_PROBE_NAMES"])
report = {
    "python": list(sys.version_info[:2]),
    "versions": {name: metadata.version(name) for name in names},
}
print("FLOOR_PROBE=" + json.dumps(report))
"""


@pytest.mark.parametrize("python", FLOOR_PYTHONS)
def test_floor_session_environment_installs_exact_floor_pins(tmp_path, python):
    import noxfile

    pins = [Requirement(pin) for pin in noxfile._floor_pins(python, noxfile.FAST_FLOOR_EXTRAS)]
    names = sorted({pin.name for pin in pins})
    probe = tmp_path / "test_probe_floor_versions.py"
    probe.write_text(
        f"def test_report_versions():\n    exec(compile({PROBE_SOURCE!r}, 'probe', 'exec'), {{}})\n"
    )
    # Nested environments are disposable, not test output; keep them outside tmp_path
    # so full-suite evidence does not archive duplicate package installations.
    with tempfile.TemporaryDirectory(prefix="increment-floor-envs-") as envdir:
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "nox",
                "--envdir",
                envdir,
                "-s",
                f"tests_floor-{python}",
                "--",
                str(probe),
                "-s",
                "-q",
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
            env={**os.environ, "FLOOR_PROBE_NAMES": json.dumps(names)},
        )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    reports = [
        json.loads(line.removeprefix("FLOOR_PROBE="))
        for line in result.stdout.splitlines()
        if line.startswith("FLOOR_PROBE=")
    ]
    assert len(reports) == 1, output
    assert reports[0]["python"] == [int(part) for part in python.split(".")]
    for pin in pins:
        (specifier,) = pin.specifier
        assert specifier.operator == "==", pin
        assert reports[0]["versions"][pin.name] == specifier.version, output


def _pyyaml_floor_for(pyyaml_minima: dict[str, str], python: str) -> str:
    """PyYAML floor for ``python``; an "and newer" row carries forward."""
    documented = [key for key in pyyaml_minima if Version(key) <= Version(python)]
    return pyyaml_minima[max(documented, key=Version)]


def _built_requirements(tmp_path: Path, project: Path) -> list[Requirement]:
    """Build a wheel of ``project`` and return its Requires-Dist entries."""
    out = tmp_path / project.name
    subprocess.run(
        ["uv", "build", "--wheel", "--out-dir", str(out), str(project)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    (wheel,) = out.glob("*.whl")
    with zipfile.ZipFile(wheel) as archive:
        (metadata_name,) = (
            name for name in archive.namelist() if name.endswith(".dist-info/METADATA")
        )
        metadata = email.message_from_bytes(archive.read(metadata_name))
    return [Requirement(raw) for raw in metadata.get_all("Requires-Dist", [])]


def _documented_core_minima() -> tuple[dict[str, str], dict[str, str]]:
    """Return the core floors in docs/api.md: (package -> version, PyYAML python -> version)."""
    row = next(
        line
        for line in (REPO_ROOT / "docs/api.md").read_text().splitlines()
        if line.startswith("| Core |")
    )
    general, _, pyyaml = row.partition(";")
    minima = {
        name.lower(): version
        for name, version in re.findall(r"([A-Za-z]+) (\d+(?:\.\d+)+)", general)
    }
    pyyaml_minima = {
        python: version
        for version, python in re.findall(r"(\d+\.\d+\.\d+) on (?:Python )?(3\.\d+)", pyyaml)
    }
    return minima, pyyaml_minima


def _applies(requirement: Requirement, python: str) -> bool:
    if requirement.marker is None:
        return True
    return requirement.marker.evaluate({"python_version": python, "extra": ""})


def test_documented_core_minima_satisfy_built_wheel_requirements(tmp_path):
    requirements = _built_requirements(tmp_path, REPO_ROOT)
    minima, pyyaml_minima = _documented_core_minima()
    assert minima and pyyaml_minima, "docs/api.md core row lost its floors"
    failures = []
    for python in DOCUMENTED_CORE_PYTHONS:
        floors = {**minima, "pyyaml": _pyyaml_floor_for(pyyaml_minima, python)}
        for name, version in floors.items():
            matches = [
                requirement
                for requirement in requirements
                if canonicalize_name(requirement.name) == name and _applies(requirement, python)
            ]
            if not matches:
                failures.append(f"Python {python}: no core requirement for documented {name}")
            for requirement in matches:
                bounds = [spec.version for spec in requirement.specifier if spec.operator == ">="]
                if [Version(version)] != [Version(bound) for bound in bounds]:
                    failures.append(
                        f"Python {python}: documented {name} {version} is not the "
                        f"lower bound of {requirement}"
                    )
    assert failures == []


def _project_dependencies() -> list[tuple[Requirement, str]]:
    """Return (requirement, extra) pairs for core and optional project dependencies."""
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())["project"]
    dependencies = [(Requirement(raw), "") for raw in project["dependencies"]]
    dependencies.extend(
        (Requirement(raw), extra)
        for extra, requirements in project["optional-dependencies"].items()
        for raw in requirements
    )
    return dependencies


def test_floor_pins_satisfy_project_dependency_constraints():
    import noxfile

    dependencies = _project_dependencies()
    for python_version in noxfile.PYTHON_VERSIONS:
        floors = [
            *noxfile.COMMON_FLOORS,
            *noxfile.FLOOR_PINS[python_version],
            noxfile.IBIS_FLOORS[python_version],
            *noxfile.TABLE_FLOORS[python_version],
            *noxfile.DASHBOARD_FLOORS[python_version],
        ]
        for raw_floor in floors:
            floor = Requirement(raw_floor)
            floor_version = next(spec.version for spec in floor.specifier if spec.operator == "==")
            candidates = [
                requirement
                for requirement, extra in dependencies
                if requirement.name == floor.name
                and (
                    requirement.marker is None
                    or requirement.marker.evaluate(
                        {"python_version": python_version, "extra": extra}
                    )
                )
            ]
            assert candidates, f"{raw_floor} has no project requirement for Python {python_version}"
            assert all(floor_version in candidate.specifier for candidate in candidates), (
                f"{raw_floor} does not satisfy project constraints for Python {python_version}"
            )


@pytest.mark.parametrize(
    ("project_name", "pins_attribute"),
    [("duckdb", "DUCKDB_FLOORS"), ("ibis-framework", "IBIS_FLOORS")],
)
def test_interpreter_pin_is_lower_bound_of_project_requirements(project_name, pins_attribute):
    import noxfile

    pins = getattr(noxfile, pins_attribute)
    dependencies = _project_dependencies()
    for python_version in noxfile.PYTHON_VERSIONS:
        (pin_spec,) = Requirement(pins[python_version]).specifier
        candidates = [
            requirement
            for requirement, _ in dependencies
            if canonicalize_name(requirement.name) == project_name
            and _applies(requirement, python_version)
        ]
        assert candidates, f"no {project_name} requirement for Python {python_version}"
        for candidate in candidates:
            bounds = [
                Version(spec.version) for spec in candidate.specifier if spec.operator == ">="
            ]
            assert bounds == [Version(pin_spec.version)], (
                f"Python {python_version}: {candidate} lower bound differs from {pin_spec}"
            )


def test_core_floor_pins_exclude_floors_outside_core_dependencies(monkeypatch):
    """A floor added only for an optional extra must not reach the core-only install."""
    import noxfile

    python_version = noxfile.PYTHON_VERSIONS[0]
    monkeypatch.setitem(
        noxfile.FLOOR_PINS,
        python_version,
        (*noxfile.FLOOR_PINS[python_version], "polars==1.40.0"),
    )

    core_names = {Requirement(pin).name for pin in noxfile._core_floor_pins(python_version)}

    assert "polars" not in core_names
    assert core_names <= noxfile._core_dependency_names()
    assert {"pydantic", "pyarrow", "pyyaml"} <= core_names


def test_core_floor_pins_survive_name_spelling_differences(monkeypatch):
    """Floor names that differ only in case or separators must still reach the core install."""
    import noxfile

    python_version = noxfile.PYTHON_VERSIONS[0]
    respelled = tuple(pin.replace("pyyaml", "PyYAML") for pin in noxfile.FLOOR_PINS[python_version])
    monkeypatch.setitem(noxfile.FLOOR_PINS, python_version, respelled)

    core_names = {
        canonicalize_name(Requirement(pin).name) for pin in noxfile._core_floor_pins(python_version)
    }
    floor_names = {canonicalize_name(Requirement(pin).name) for pin in respelled}

    assert core_names == floor_names & noxfile._core_dependency_names()
