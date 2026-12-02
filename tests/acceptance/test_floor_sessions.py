"""Verify dependency floors in the interpreter that executes the probe."""

from __future__ import annotations

import email
import json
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

pytestmark = [pytest.mark.slow, pytest.mark.integration]

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
FLOOR_PYTHONS = ("3.12", "3.13", "3.14")
DOCUMENTED_CORE_PYTHONS = ("3.12", "3.13", "3.14", "3.15")

# Runs inside the floor session's environment. Reports every installed
# distribution's unconditional requirement that the installed version violates,
# which is the consistency property `uv pip check` verifies.
PROBE_SOURCE = """\
import importlib.metadata as metadata
import json
import sys

import duckdb
import numpy
from packaging.requirements import Requirement

environment = {"python_version": f"{sys.version_info[0]}.{sys.version_info[1]}", "extra": ""}
conflicts = []
for dist in metadata.distributions():
    if dist.metadata["Name"] not in ("increment", "increment-metrics"):
        continue
    for raw in dist.requires or ():
        requirement = Requirement(raw)
        if requirement.marker is not None and not requirement.marker.evaluate(environment):
            continue
        try:
            installed = metadata.version(requirement.name)
        except metadata.PackageNotFoundError:
            continue
        if not requirement.specifier.contains(installed, prereleases=True):
            conflicts.append(f"{dist.name} {dist.version} requires {raw}; installed {installed}")
versions = {
    name: metadata.version(name)
    for name in ("increment-metrics", "pyyaml", "pydantic", "narwhals")
}
report = {
    "python": list(sys.version_info[:2]),
    "duckdb": duckdb.__version__,
    "numpy": numpy.__version__,
    "versions": versions,
    "conflicts": conflicts,
}
print("FLOOR_PROBE=" + json.dumps(report))
"""


@pytest.mark.parametrize("python", FLOOR_PYTHONS)
def test_floor_session_environment_satisfies_installed_requirements(tmp_path, python):
    import noxfile

    pins = [
        noxfile.DUCKDB_FLOORS[python],
        next(pin for pin in noxfile.FLOOR_PINS[python] if pin.startswith("numpy==")),
    ]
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
        requirement = Requirement(pin)
        assert reports[0][requirement.name] in requirement.specifier, output
    assert reports[0]["conflicts"] == [], output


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
        for name, version in re.findall(r"([A-Za-z]+) (\d+\.\d+\.\d+)", general)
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
        floors = dict(minima)
        if python in pyyaml_minima:
            floors["pyyaml"] = pyyaml_minima[python]
        for name, version in floors.items():
            for requirement in requirements:
                if canonicalize_name(requirement.name) != name or not _applies(requirement, python):
                    continue
                if version not in requirement.specifier:
                    failures.append(f"Python {python}: {name} {version} not in {requirement}")
    assert failures == []


def test_floor_pins_satisfy_project_dependency_constraints():
    import noxfile

    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())["project"]
    dependencies = [(Requirement(raw), "") for raw in project["dependencies"]]
    dependencies.extend(
        (Requirement(raw), extra)
        for extra, requirements in project["optional-dependencies"].items()
        for raw in requirements
    )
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
