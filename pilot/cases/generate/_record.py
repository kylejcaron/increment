"""What every reference script under ``pilot/cases/generate/`` shares: recording and comparing.

A reference script holds public calls on today's package and saves what they return. This
module registers the calls, records each call's result or refusal, reduces every value to
exact JSON leaves under stable field paths, loads and saves the output, compares a fresh run
with a saved one, and provides the command line. It knows nothing about any one feature.

A unit's script defines ``CALLS, call = registry()``, its inputs, one function per call under
``@call("group.name", "what it exercises")``, and ends with
``sys.exit(main(sys.argv[1:], CALLS, __doc__))``. That gives it:

    python <unit>_old.py write <path>      record every call's public output
    python <unit>_old.py compare <path>    recompute and print every difference; exit 1 if any
    python <unit>_old.py list              print the call ids and what each exercises

A path ending in ``.xz`` is written and read compressed. ``compare`` accepts
``--ignore-digests`` to skip fields whose saved and current values are both opaque content
digests (``sha256:...`` or a 64-hex string). The package directory in use is printed on
stderr and never recorded.
"""

from __future__ import annotations

import dataclasses
import enum
import json
import lzma
import re
import sys
import warnings
from collections.abc import Callable, Mapping
from datetime import date, datetime, timedelta
from decimal import Decimal
from fractions import Fraction
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa

Calls = dict[str, tuple[str, Callable[[], Any]]]

# --------------------------------------------------------------------------------------
# Normalisation: every user-readable value becomes a JSON leaf with an exact encoding.
# --------------------------------------------------------------------------------------

# Prose, not a label or a number: wording is free to change, so it is recorded as present/absent.
_PROSE_KEYS = frozenset({"message", "failure_message"})
# Fields that differ between two runs of identical code: a random run identifier and a clock.
# ``package_version`` follows the git commit of the checkout, not the behaviour of the code.
_VARYING_KEYS = frozenset({"run_id", "created_at", "package_version"})
_DIGEST = re.compile(r"^(sha256:)?[0-9a-f]{64}$")
_UNKNOWN_TYPES: set[str] = set()


def _float(value: float) -> str:
    return f"float:{value!r}"


def norm(value: Any) -> Any:
    """Reduce a returned object to nested dicts and lists of exact JSON leaves."""
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return _float(value)
    if isinstance(value, str):
        if value[:1] in "{[":
            try:
                parsed = json.loads(value)
            except ValueError:
                return value
            return {"$json": norm(parsed)}
        return value
    if isinstance(value, enum.Enum):
        return norm(value.value)
    if isinstance(value, np.generic):
        return norm(value.item())
    if isinstance(value, np.ndarray):
        return {"$ndarray": [norm(item) for item in value.tolist()], "$dtype": str(value.dtype)}
    if isinstance(value, Fraction):
        return f"fraction:{value.numerator}/{value.denominator}"
    if isinstance(value, Decimal):
        return f"decimal:{value}"
    if isinstance(value, datetime):
        return f"datetime:{value.isoformat()}"
    if isinstance(value, date):
        return f"date:{value.isoformat()}"
    if isinstance(value, timedelta):
        return f"timedelta:{value.total_seconds()!r}"
    if isinstance(value, bytes):
        return f"bytes:{value.hex()}"
    if isinstance(value, pl.DataFrame):
        return _rows(value.columns, value.to_dicts())
    if isinstance(value, pd.DataFrame):
        return _rows(list(value.columns), value.to_dict("records"))
    if isinstance(value, pa.Table):
        return _rows(value.column_names, value.to_pylist())
    if isinstance(value, Mapping):
        return _mapping(value.items())
    if isinstance(value, (list, tuple)):
        return [norm(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted((norm(item) for item in value), key=lambda item: json.dumps(item))
    fields = getattr(type(value), "model_fields", None)
    if fields is not None:
        names = [*fields, *getattr(type(value), "model_computed_fields", {})]
        return {"$type": type(value).__name__, **_mapping((n, getattr(value, n)) for n in names)}
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        pairs = ((f.name, getattr(value, f.name)) for f in dataclasses.fields(value))
        return {"$type": type(value).__name__, **_mapping(pairs)}
    _UNKNOWN_TYPES.add(type(value).__qualname__)
    return f"<{type(value).__name__}>"


def _key(key: Any) -> str:
    if isinstance(key, str):
        return key
    if isinstance(key, tuple):
        return "(" + ",".join(_key(part) for part in key) + ")"
    return repr(key)


def _mapping(items: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in items:
        name = _key(key)
        if name in _VARYING_KEYS:
            continue
        if _DIGEST.match(name):
            # A digest used as a key stays a leaf, so paths do not move when a digest does.
            out[f"$digest_key{sum(k.startswith('$digest_key') for k in out)}"] = {
                "$key": name,
                "$value": norm(value),
            }
        elif name in _PROSE_KEYS:
            out[name] = None if value is None else "<prose present>"
        else:
            out[name] = norm(value)
    return out


def _rows(columns: list[str], rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {"$columns": list(columns), "$rows": [_mapping(row.items()) for row in rows]}


def flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    """Flatten nested dicts and lists to ``path -> leaf``; an empty container is its own leaf."""
    flat: dict[str, Any] = {}
    if isinstance(value, dict):
        if not value:
            flat[prefix or "$"] = "{}"
        for key in sorted(value):
            flat.update(flatten(value[key], f"{prefix}.{key}" if prefix else key))
    elif isinstance(value, list):
        if not value:
            flat[prefix or "$"] = "[]"
        for index, item in enumerate(value):
            flat.update(flatten(item, f"{prefix}[{index}]"))
    else:
        flat[prefix or "$"] = value
    return flat


def raised(error: BaseException) -> dict[str, Any]:
    """An error as recorded: its class, and its code and context when it carries them."""
    out: dict[str, Any] = {"class": type(error).__name__}
    code = getattr(error, "code", None)
    if isinstance(code, str):
        out["code"] = code
    context = getattr(error, "context", None)
    if isinstance(context, Mapping):
        out["context"] = _mapping(context.items())
    return out


def attempt(thunk: Callable[[], Any]) -> Any:
    """A sub-result of a call: its normalised value, or the error it raised."""
    try:
        return norm(thunk())
    except Exception as error:
        return {"$raised": raised(error)}


# --------------------------------------------------------------------------------------
# Calls: registering, recording
# --------------------------------------------------------------------------------------


def registry() -> tuple[
    Calls, Callable[[str, str], Callable[[Callable[[], Any]], Callable[[], Any]]]
]:
    """A script's own table of calls and the decorator that fills it.

    The table belongs to the script, not to this module, so a script may be loaded more than
    once in one process.
    """
    calls: Calls = {}

    def call(call_id: str, about: str) -> Callable[[Callable[[], Any]], Callable[[], Any]]:
        def register(function: Callable[[], Any]) -> Callable[[], Any]:
            assert call_id not in calls, call_id
            calls[call_id] = (about, function)
            return function

        return register

    return calls, call


def record(function: Callable[[], Any]) -> dict[str, Any]:
    """One call as saved: its flattened result and the coded warnings today's package emitted."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = attempt(function)
    coded = sorted(
        {
            (type(item.message).__name__, str(getattr(item.message, "code", "")))
            for item in caught
            if type(item.message).__module__.startswith("increment")
        }
    )
    return flatten({"result": result, "warnings": [list(item) for item in coded]})


def snapshot(calls: Calls) -> dict[str, dict[str, Any]]:
    """Every registered call, recorded."""
    return {call_id: record(function) for call_id, (_, function) in calls.items()}


# --------------------------------------------------------------------------------------
# Saved files, comparison and the command line
# --------------------------------------------------------------------------------------


def _open(path: str, mode: str) -> Any:
    opener = lzma.open if path.endswith(".xz") else open
    return opener(path, mode, encoding="utf-8")


def load(path: str) -> dict[str, dict[str, Any]]:
    """The calls of a saved file."""
    with _open(path, "rt") as handle:
        return json.load(handle)["calls"]


def save(path: str, current: dict[str, dict[str, Any]]) -> None:
    """Write recorded calls; the text is the same whether or not the path is compressed."""
    with _open(path, "wt") as handle:
        json.dump({"calls": current}, handle, indent=0, sort_keys=True, allow_nan=False)
        handle.write("\n")


def differences(
    saved: dict[str, dict[str, Any]], current: dict[str, dict[str, Any]], *, ignore_digests: bool
) -> list[tuple[str, str, Any, Any]]:
    """Every (call, field, saved, current) that differs; a side without the field is ``<absent>``."""
    absent = "<absent>"
    out = []
    # What would be saved, so a text enum equals its text and 1 does not equal True.
    current = json.loads(json.dumps(current, allow_nan=False))
    for call_id in sorted(saved.keys() | current.keys()):
        if call_id not in saved or call_id not in current:
            out.append(
                (
                    call_id,
                    "<call>",
                    "<present>" if call_id in saved else absent,
                    "<present>" if call_id in current else absent,
                )
            )
            continue
        old, new = saved[call_id], current[call_id]
        for field in sorted(old.keys() | new.keys()):
            before, after = old.get(field, absent), new.get(field, absent)
            if type(before) is type(after) and before == after:  # 1 and True differ
                continue
            if (
                ignore_digests
                and isinstance(before, str)
                and isinstance(after, str)
                and _DIGEST.match(before)
                and _DIGEST.match(after)
            ):
                continue
            out.append((call_id, field, before, after))
    return out


def main(argv: list[str], calls: Calls, usage: str | None) -> int:
    """``write <path>``, ``compare <path>`` or ``list`` over a script's calls; the exit status."""
    flags = {arg for arg in argv if arg.startswith("--")}
    args = [arg for arg in argv if not arg.startswith("--")]
    if args == ["list"]:
        for call_id, (about, _) in calls.items():
            print(f"{call_id}\t{about}")
        return 0
    if len(args) != 2 or args[0] not in ("write", "compare") or flags - {"--ignore-digests"}:
        print(usage, file=sys.stderr)
        return 2
    mode, path = args
    import increment

    print(f"increment imported from {increment.__path__[0]}", file=sys.stderr)
    current = snapshot(calls)
    if _UNKNOWN_TYPES:
        print(f"note: types recorded by name only: {sorted(_UNKNOWN_TYPES)}", file=sys.stderr)
    if mode == "write":
        save(path, current)
        fields = sum(len(call) for call in current.values())
        print(f"wrote {len(current)} calls, {fields} fields to {path}")
        return 0
    found = differences(load(path), current, ignore_digests="--ignore-digests" in flags)
    for call_id, field, before, after in found:
        print(f"{call_id}\t{field}\tsaved={json.dumps(before)}\tcurrent={json.dumps(after)}")
    changed = len({call_id for call_id, *_ in found})
    print(f"{len(found)} differences in {changed} of {len(current)} calls")
    return 1 if found else 0
