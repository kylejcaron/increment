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
from packaging.utils import canonicalize_name

PROJECT_DISTRIBUTIONS = ("increment", "increment-metrics")


def _applies(requirement: Requirement, extras: set[str]) -> bool:
    """Return whether the requirement applies to the base install or an active extra."""
    if requirement.marker is None:
        return True
    return any(requirement.marker.evaluate({"extra": extra}) for extra in ("", *extras))


def _installed_project_distributions() -> dict[str, metadata.Distribution]:
    dists: dict[str, metadata.Distribution] = {}
    for name in PROJECT_DISTRIBUTIONS:
        try:
            dists[name] = metadata.distribution(name)
        except metadata.PackageNotFoundError:
            continue
    return dists


def _active_extras(
    dists: dict[str, metadata.Distribution], extras: set[str]
) -> dict[str, set[str]]:
    """Return the extras active on each project distribution.

    The selected extras activate on ``increment``. A project requirement that names
    its own distribution with extras (``increment[warehouse]; extra == "demo"``)
    activates those extras too, so their requirements are checked as well.
    """
    active: dict[str, set[str]] = {name: set() for name in PROJECT_DISTRIBUTIONS}
    active["increment"] = set(extras)
    changed = True
    while changed:
        changed = False
        for name, dist in dists.items():
            for raw in dist.requires or ():
                requirement = Requirement(raw)
                target = canonicalize_name(requirement.name)
                if target not in active or not _applies(requirement, active[name]):
                    continue
                if not requirement.extras <= active[target]:
                    active[target] |= requirement.extras
                    changed = True
    return active


def find_conflicts(extras: Iterable[str] = ()) -> list[str]:
    """Return one line per requirement the installed version violates, for the selected extras."""
    dists = _installed_project_distributions()
    active = _active_extras(dists, set(extras))
    conflicts: list[str] = []
    for name, dist in dists.items():
        for raw in dist.requires or ():
            requirement = Requirement(raw)
            if not _applies(requirement, active[name]):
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
