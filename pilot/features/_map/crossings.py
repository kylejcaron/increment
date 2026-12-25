"""The names units have in files, and the imports that cross between units.

Used by render.py. `check` refuses to render when today's files import across
two units outside the core and the tables in text.py do not say so.
"""

import text

Pair = tuple[str, str]
NEEDED = {(unit, other) for unit, others, _, _ in text.NEEDS for other in others}
SMALLER = {(unit, other) for unit, uses in text.SMALLER for others, _ in uses for other in others}


def part_files(unit: str, files: list[str]) -> dict[str, list[str]]:
    """Files of each part of a split unit, covering its files exactly once."""
    parts = dict(text.SPLITS)[unit]
    out: dict[str, list[str]] = {}
    for label, names in parts:
        out[label] = [
            f
            for name in names or []
            for f in (files if name.endswith("/") else [name])
            if f.startswith(name)
        ]
    named = {f for part in out.values() for f in part}
    for label, names in parts:
        if names is None:
            out[label] = [f for f in files if f not in named]
    assert sorted(f for part in out.values() for f in part) == sorted(files), unit
    return out


def names_in_files(buckets: dict) -> dict[str, str]:
    """For each file a unit owns, the unit's name here, or its name in files when it is split."""
    out = {}
    for bucket, info in buckets.items():
        if bucket.startswith("u:"):
            out.update((f, bucket[2:]) for f, _ in info["files"])
    for name, _, sources, _ in text.FILE_NAMES:
        for unit, labels in sources.items():
            parts = part_files(unit, [f for f, _ in buckets["u:" + unit]["files"]])
            out.update((f, name) for label in labels for f in parts[label])
    return out


def parent(name: str) -> str:
    """The unit of the first table that a name in files belongs to."""
    return next((next(iter(s)) for file, _, s, _ in text.FILE_NAMES if file == name), name)


def other_units(unit: str) -> list[str]:
    """Units outside the core and outside `unit` that its main result needs."""
    out = [b for a, others, _, _ in text.NEEDS if parent(a) == unit for b in others]
    return [b for b in dict.fromkeys(out) if parent(b) != unit]


def imports_between(graph: dict[str, dict[str, str]], names: dict[str, str]) -> set[Pair]:
    """Pairs of units (importer, imported) with an import that runs, dropped units left out."""
    prefix = len("increment/")
    pairs = set()
    for path, edges in graph.items():
        for target, kind in edges.items():
            pair = names.get(path[prefix:]), names.get(target[prefix:])
            if kind != "type" and None not in pair and pair[0] != pair[1]:
                pairs.add(pair)
    return {p for p in pairs if not text.DROPPED & set(p)}


def check(graph: dict[str, dict[str, str]], buckets: dict) -> set[Pair]:
    """The imports between units, after checking that text.py's order tables account for them."""
    names = names_in_files(buckets)
    core = {unit for unit, _, _ in text.CORE}
    pairs = imports_between(graph, names)
    outside = {p for p in pairs if not core & set(p)}
    assert outside <= NEEDED | SMALLER, f"not in text.py: {outside - NEEDED - SMALLER}"
    assert SMALLER <= outside, f"no such import: {SMALLER - outside}"
    assert not NEEDED & SMALLER, NEEDED & SMALLER
    ordered = [unit for unit, _, _ in text.SIDE_BY_SIDE] + [unit for unit, _, _, _ in text.NEEDS]
    assert sorted(ordered) == sorted(set(names.values()) - core - text.DROPPED)
    return pairs
