"""Verify that installed project distributions satisfy their unconditional requirements.

Floor sessions install the direct-dependency floors into the same environment as the
dev group. `uv pip check` reports every distribution in that environment, so a dev tool
pinned to a newer packaging would fail a floor session for reasons outside the
published floors. This check covers only the project's own distributions.
"""

from __future__ import annotations

import sys
from importlib import metadata

from packaging.requirements import Requirement

PROJECT_DISTRIBUTIONS = ("increment", "increment-metrics")


def find_conflicts() -> list[str]:
    """Return one line per unconditional requirement that the installed version violates."""
    conflicts: list[str] = []
    for name in PROJECT_DISTRIBUTIONS:
        try:
            dist = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            continue
        for raw in dist.requires or ():
            requirement = Requirement(raw)
            if requirement.marker is not None and not requirement.marker.evaluate({"extra": ""}):
                continue
            try:
                installed = metadata.version(requirement.name)
            except metadata.PackageNotFoundError:
                continue
            if not requirement.specifier.contains(installed, prereleases=True):
                conflicts.append(f"{name} {dist.version} requires {raw}; installed {installed}")
    return conflicts


def main() -> int:
    conflicts = find_conflicts()
    for line in conflicts:
        print(line, file=sys.stderr)
    return 1 if conflicts else 0


if __name__ == "__main__":
    raise SystemExit(main())
