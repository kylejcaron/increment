"""Verify that installed project distributions satisfy their requirements for the selected extras.

Floor sessions install the direct-dependency floors into the same environment as the
dev group. `uv pip check` reports every distribution in that environment, so a dev tool
pinned to a newer packaging would fail a floor session for reasons outside the
published floors. This check covers only the project's own distributions, for the base
install and each extra the floor session installed.
"""

from __future__ import annotations

import sys
from collections.abc import Iterable
from importlib import metadata

from packaging.requirements import Requirement

PROJECT_DISTRIBUTIONS = ("increment", "increment-metrics")


def _applies(requirement: Requirement, extras: tuple[str, ...]) -> bool:
    """Return whether the requirement applies to the base install or a selected extra."""
    if requirement.marker is None:
        return True
    return any(requirement.marker.evaluate({"extra": extra}) for extra in ("", *extras))


def find_conflicts(extras: Iterable[str] = ()) -> list[str]:
    """Return one line per requirement the installed version violates, for the selected extras."""
    selected = tuple(extras)
    conflicts: list[str] = []
    for name in PROJECT_DISTRIBUTIONS:
        try:
            dist = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            continue
        for raw in dist.requires or ():
            requirement = Requirement(raw)
            if not _applies(requirement, selected):
                continue
            try:
                installed = metadata.version(requirement.name)
            except metadata.PackageNotFoundError:
                continue
            if not requirement.specifier.contains(installed, prereleases=True):
                conflicts.append(f"{name} {dist.version} requires {raw}; installed {installed}")
    return conflicts


def main(argv: list[str] | None = None) -> int:
    """Check the extras named in ``argv`` (default: command-line arguments)."""
    conflicts = find_conflicts(sys.argv[1:] if argv is None else argv)
    for line in conflicts:
        print(line, file=sys.stderr)
    return 1 if conflicts else 0


if __name__ == "__main__":
    raise SystemExit(main())
