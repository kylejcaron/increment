"""The comparison with today's package that every unit shares: loading, rules, tally and report.

A unit's file, ``<unit>_support.py``, defines ``UNIT``, a :class:`Unit`: the adapter that answers
what the reference script imports from today's package, the row key, the compared columns, what is
outside the comparison, the allowed differences and the tolerances. No expected value lives in
either file: each comes from the saved output or, for random inputs, from today's package.

    cd pilot && <python> tests/compare_support.py <unit> [--json PATH] [--scorecard] [CALL ...]
"""

import builtins
import copy
import functools
import importlib
import importlib.util
import json
import lzma
import math
import os
import pickle
import re
import statistics
import sys
import time
import types
import warnings
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from operator import attrgetter
from pathlib import Path

PILOT = Path(__file__).parents[1]
GENERATE = PILOT / "cases/generate"
REFUSED = ".$raised.class"
MOST_CODES = 30
# Today's class of a refusal -> the classes that may answer it. Any other class is an error that
# escaped today's package: the outcome is then free, and tallied.
REFUSALS = {
    "InvalidRequestError": ("InvalidArgument", "InvalidData", "OutOfRange"),
    "ValidationError": (
        "InvalidArgument",
        "InvalidData",
        "OutOfRange",
    ),  # today's unwrapped form
    "CapabilityError": ("Unsupported",),
}
# Saved fields left out wherever they occur, by any part of their path, as the recorder's lanes ask.
UNCHECKED = {
    "snapshot_id": "drawn at random on every run",
    "source_snapshot_id": "drawn at random, or a digest of one that is",
    "artifact_id": "drawn at random on every run",
    "generation_id": "drawn at random on every run",
    "run_id": "drawn at random on every run",
    "effective_modes": "keyed by random artifact ids on the warehouse paths",
    "identity_hash": "moves with a custom learner's address and with every publication",
    "numpy_version": "names the library installed, not a behaviour",
    "note": "prose",
    "display": "prose",
    "effect_interpretation": "prose",
    "state_reason": "prose",
    "qualification": "prose",
    "weight_definition": "prose",
    "assumptions": "prose",
    "population": "prose",
    "context": "the named values of a refusal or a warning, with its reason, route and wording",
    "message": "prose, saved only as present or absent",
    "failure_message": "prose, saved only as present or absent",
}


class LeftOut(Exception):
    """The script asked for something the spec leaves out by design."""

    def __init__(self, what: str) -> None:
        super().__init__(what)
        self.code = what


class NotExpressible(Exception):
    """The script used an option the surface cannot express."""

    def __init__(self, option: str) -> None:
        super().__init__(option)
        self.code = option


MARKERS = (LeftOut.__name__, NotExpressible.__name__)
FREE = "<free>"  # in an expected row: today says nothing about this column


def leave_out(what: str, *args: object, **kwargs: object) -> None:
    raise LeftOut(what)


class Record:
    """One call in today's vocabulary: its name, its keywords and, for a declaration, the object."""

    def __init__(self, build, called: str, kwargs: dict) -> None:
        self._build, self.called, self.kwargs = build, called, kwargs
        self.built = build(called, kwargs)

    def model_copy(self, *, update: Mapping) -> "Record":
        return Record(self._build, self.called, {**self.kwargs, **update})

    def __getattr__(self, name: str) -> object:
        if name.startswith("__"):
            raise AttributeError(name)
        return self.kwargs.get(name) if self.built is None else getattr(self.built, name)


class Option:
    """A name of today's package without a counterpart of its own; calling it records the call."""

    def __init__(self, called: str) -> None:
        self.called = called

    def __getattr__(self, name: str) -> "Option":
        return Option(f"{self.called}.{name}")

    def __call__(self, *args: object, **kwargs: object) -> Record:
        return Record(lambda *_: None, self.called, {**dict(enumerate(args)), **kwargs})


def unwrap(value: object) -> object:
    """The surface's own objects in place of the records; an unbuilt record is not expressible."""
    if isinstance(value, Record):
        if value.built is None:
            raise NotExpressible(value.called)
        return value.built
    if isinstance(value, Mapping):
        return {key: unwrap(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(map(unwrap, value))
    return value


class Today:
    """What a script imports from today's package, answered by the implementation: a unit extends it."""

    def __init__(self, impl: types.ModuleType) -> None:
        self.impl = impl
        self.errors: list[Exception] = []  # what the implementation raised since the last call
        self.warned: list[Warning] = []  # the reliability warnings its main call emitted
        self.analyses: list = []  # what its main call returned, in the unit's own form

    def clear(self) -> None:
        for kept in (self.errors, self.warned, self.analyses):
            kept.clear()

    def attempt(self, function, *args: object, **kwargs: object) -> object:
        """Call the implementation, keeping what it raises and what its main call warns of."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                return function(*args, **kwargs)
            except Exception as error:
                self.errors.append(error)
                raise
            finally:
                emitted = [item.message for item in caught if function is self.impl.analyze]
                self.warned += [m for m in emitted if type(m).__name__ == "ReliabilityWarning"]


@dataclass
class Outcome:
    """One comparison: fields compared, every mismatch, and the saved fields outside it."""

    compared: int = 0
    mismatches: list[tuple[str, object, object, int]] = field(default_factory=list)
    allowed: list[tuple[str, str]] = field(default_factory=list)  # field, the ruling that allows it
    inexpressible: dict[str, str] = field(default_factory=dict)  # sub-case -> option
    left_out: Counter = field(default_factory=Counter)  # by design, by category
    not_compared: Counter = field(default_factory=Counter)  # by category
    raised: list[str] = field(default_factory=list)
    codes: set[str] = field(default_factory=set)  # of the refusals the implementation raised
    refusal: str | None = None  # the code of the first of them
    named: list[str] = field(default_factory=list)  # sub-cases under a unit's named exemption

    @property
    def mismatched(self) -> int:
        return sum(count for *_, count in self.mismatches)

    def differ(self, name: str, saved: object, new: object, fields: int = 1) -> None:
        self.mismatches.append((name, saved, new, fields))

    def check(self, name: str, saved: object, new: object, *, equal: bool | None = None) -> None:
        """Count one comparison, and keep it when the two sides are not equal."""
        self.compared += 1
        if not (saved == new if equal is None else equal):
            self.differ(name, saved, new)

    def failure(self, limit: int = 25) -> str:
        """The mismatches as lines of field, saved and new, with what the implementation raised."""
        lines = [
            f"{name}: saved={saved!r} new={new!r}" + (f" ({count} fields)" if count > 1 else "")
            for name, saved, new, count in self.mismatches[:limit]
        ]
        lines += [f"... and {len(self.mismatches) - limit} more"] * (len(self.mismatches) > limit)
        raised = list(dict.fromkeys(self.raised))[:5]
        return "\n".join([*lines, *(f"the implementation raised: {error}" for error in raised)])

    def counts(self) -> dict[str, int]:
        return {
            "compared": self.compared,
            "matched": self.compared - self.mismatched,
            "mismatched": self.mismatched,
            "not_expressible": len(self.inexpressible),
            "left_out": sum(self.left_out.values()),
            "not_compared": sum(self.not_compared.values()),
        }


def is_null(value: object) -> bool:
    return value is None or value in ("float:nan", "datetime:NaT")


def number(value: object) -> float | None:
    if isinstance(value, str) and value.startswith("float:"):
        return float(value[6:])
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def same(saved: object, new: object, kind: str | None = None, rel_tol: float = 1e-9) -> bool:
    """Null only with null, floats within ``rel_tol`` or 1e-12 near zero, the rest exact."""
    if is_null(saved) or is_null(new):
        return is_null(saved) and is_null(new)
    one, other = number(saved), number(new)
    if kind == "label" or one is None or other is None:
        return type(saved) is type(new) and saved == new
    if kind == "count" or (kind is None and isinstance(saved, int)):
        return one == other
    return math.isclose(one, other, rel_tol=rel_tol, abs_tol=1e-12)


def _facts(error: Exception) -> tuple:
    """What must survive a copy of a refusal; a value is held to its type unless it is a scalar."""
    value = error.value
    scalar = repr(value) if isinstance(value, (str, int, float, bool, type(None))) else None
    return (
        type(error),
        error.code,
        error.field,
        error.reason,
        error.route,
        type(value),
        scalar,
    )


def refusal_defects(error: Exception) -> list[str]:
    """What one error of the implementation lacks: an IncrError with a field, that survives."""
    if not isinstance(error, importlib.import_module("incr.errors").IncrError):
        named = type(error).__name__ in sum(REFUSALS.values(), ())
        return ["is not an incr.errors.IncrError"] * named
    found = [] if isinstance(error.field, str) and error.field else [f"field is {error.field!r}"]
    if not (isinstance(error.route, str) and error.route.strip()):
        found.append(f"no way forward: route is {error.route!r}")
    clones = {
        "pickle": lambda kept: pickle.loads(pickle.dumps(kept)),
        "deepcopy": copy.deepcopy,
    }
    for name, clone in clones.items():
        try:
            survived = _facts(clone(error)) == _facts(error)
        except Exception:
            survived = False
        found += [f"code, field, value, reason and route do not survive {name}"] * (not survived)
    return found


def outside(*entries: tuple[str, bool, str]) -> list[tuple[re.Pattern, bool, str]]:
    """Patterns of saved fields outside a comparison: pattern, left out by design, category."""
    return [(re.compile(pattern), by_design, category) for pattern, by_design, category in entries]


def imported(script: types.ModuleType, name: str) -> object:
    """A name of today's package as the script itself would import it: real, or a stand-in."""
    return eval(f"__import__('increment').{name}", vars(script))


def heard(function, kept: list) -> object:
    """Call a function, keeping today's warnings it emits and emitting them again for the caller."""
    caught = []
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            return function()
    finally:
        kept += [w.message for w in caught if type(w.message).__module__.startswith("increment")]
        for item in caught:
            warnings.warn(item.message, stacklevel=2)


def load_script(name: str, today: Today | None = None) -> types.ModuleType:
    """A reference script as a module: on today's package, or on stand-ins for its imports.

    A script that imports another reference script gets it loaded the same way.
    """
    path = GENERATE / f"{name}.py"
    module = types.ModuleType(name)
    module.__file__ = str(path)
    if importlib.util.find_spec("increment") is None:
        sys.path.append(str(PILOT.parent))

    def stand_in(wanted: str, *args: object, **kwargs: object) -> object:
        if today is not None and wanted.split(".")[0] == "increment":
            return today
        if wanted.endswith("_old") and (GENERATE / f"{wanted}.py").exists():
            return load_script(wanted, today)
        return __import__(wanted, *args, **kwargs)

    module.__builtins__ = {**vars(builtins), "__import__": stand_in}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        exec(compile(path.read_text(), str(path), "exec"), vars(module))
    return module


class Unit:
    """One unit's comparison. The attributes are its declarations; the methods named ``check_``,
    ``expected`` and ``example`` are what it may add. The rest is the same for every unit."""

    name: str  # cases/generate/<name>_old.py, cases/<name>_old.json.xz
    module: str  # what is judged, unless the environment variable names another
    variable: str = ""  # default INCR_IMPL_<name>
    promises: Sequence[str] = ("analyze",)  # names the module must have before anything is judged
    adapter: type[Today]
    key: Sequence[str]  # the columns that identify a row
    columns: Mapping[str, str]  # compared column -> number, count or label
    rows = re.compile(r"^(.*\.readout)\.\$rows\[(\d+)\]\.(.+)$")  # site, row number, column
    derived = re.compile(r"(?!)")  # saved columns of a row that a hook compares in another form
    steps: Sequence[str] = ("run",)  # sub-steps of a case whose refusal is the case's refusal
    refusals: Mapping[
        str, Sequence[str]
    ] = {}  # today's class, or its code -> classes, over REFUSALS
    outside: Sequence[tuple[re.Pattern, bool, str]] = ()
    skipped: Mapping[str, str] = {}  # saved call -> why none of it is compared
    allowed: Mapping[
        str, Mapping[str, str]
    ] = {}  # call -> pattern of ``field -> new value`` -> the ruling
    labels: str = ""  # the ruling behind ``respelled``
    tolerance: Mapping[str, float] = {}  # call -> relative tolerance in place of 1e-9

    # What a unit may add.

    def expected(self, saved: Mapping, site: str, rows: dict[int, dict]) -> dict[int, dict]:
        """The saved rows of one table under the names of the new surface."""
        return rows

    def check_table(
        self, out: Outcome, saved: Mapping, new: Mapping, site: str, rows: Mapping
    ) -> None:
        """Compare what comes with a table besides its rows; ``rows`` are the saved ones."""

    def outside_of(self, saved: Mapping, key: str) -> tuple | None:
        """The entry of ``outside`` that takes a saved field out of the comparison, if any."""
        return next((entry for entry in self.outside if entry[0].search(key)), None)

    def check_row(self, out: Outcome, name: str, saved: Mapping, new: Mapping) -> None:
        """Compare what a row carries besides its columns."""

    def check_call(self, out: Outcome, saved: Mapping, new: Mapping, live: tuple | None) -> None:
        """Compare what a call gives besides its fields; ``live`` is today's own warnings and runs."""

    def example(self, rows: int) -> Callable[[], object]:
        """The unit's first documented example on ``rows`` rows of input, ready to be timed."""
        raise NotImplementedError

    # Loading.

    @functools.cached_property
    def saved(self) -> dict[str, dict]:
        with lzma.open(PILOT / f"cases/{self.name}_old.json.xz", "rt", encoding="utf-8") as handle:
            return json.load(handle)["calls"]

    def compared_calls(self) -> list[str]:
        """The saved calls inside the comparison, read without the implementation."""
        return [call for call in self.saved if call not in self.skipped]

    @functools.cached_property
    def judged(self) -> str:
        """The name of the module under test."""
        return os.environ.get(self.variable or f"INCR_IMPL_{self.name}", self.module)

    @functools.cached_property
    def implementation(self) -> types.ModuleType:
        """The module under test; one clear error when it cannot be imported or is not there yet."""
        hint = f"(set {self.variable or f'INCR_IMPL_{self.name}'} to choose another)"
        try:
            module = importlib.import_module(self.judged)
        except Exception as error:
            message = f"cannot import the {self.name} implementation {self.judged!r} {hint}"
            raise RuntimeError(f"{message}: {error!r}") from error
        for name in self.promises:
            try:
                attrgetter(name)(module)
            except AttributeError:
                message = f"the {self.name} implementation {self.judged!r} has no {name!r} yet"
                raise RuntimeError(f"{message} {hint}") from None
        return module

    @functools.cached_property
    def today(self) -> Today:
        """The stand-ins for today's package, over the implementation."""
        return self.adapter(self.implementation)

    @functools.cached_property
    def script(self) -> types.ModuleType:
        """The reference script on stand-ins for the implementation."""
        return load_script(f"{self.name}_old", self.today)

    @functools.cached_property
    def today_script(self) -> types.ModuleType:
        """The reference script on today's package."""
        return load_script(f"{self.name}_old")

    # Running and comparing.

    def reference(self) -> "Unit":
        """This unit, once its implementation is known to be there."""
        assert self.script
        return self

    def run(self, call: str) -> Outcome:
        """Run one saved call on the implementation and compare it with its saved output."""
        return self.judge(self.saved[call], self.script.CALLS[call][1], call)

    def live(self, recipe, *args: object) -> tuple[dict, Outcome]:
        """Run ``recipe(script, *args)`` on today's package and on the implementation; compare."""
        script, warned, runs = self.today_script, [], []
        run = script.run
        script.run = lambda *given, **options: runs.append(run(*given, **options)) or runs[-1]
        try:
            want = script.record(lambda: heard(lambda: recipe(script, *args), warned))
        finally:
            script.run = run
        return want, self.judge(want, lambda: recipe(self.script, *args), live=(warned, runs))

    def judge(
        self,
        saved: Mapping,
        function,
        call: str = "",
        live: tuple[list, list] | None = None,
    ) -> Outcome:
        """Record a function of the script on the implementation and compare it with saved output."""
        self.today.clear()
        new = self.script.record(function)
        out = self.compare(saved, new, call, live)
        errors = self.today.errors
        out.raised = [repr(error)[:300] for error in errors]
        codes = [error.code for error in errors if hasattr(error, "code")]
        out.codes, out.refusal = set(codes), next(iter(codes), None)
        for error in errors:
            for defect in refusal_defects(error):
                out.check(f"refusal {error!r}"[:200], "a refusal as the spec asks", defect)
        return out

    def compare(
        self, saved: Mapping, new: Mapping, call: str = "", live: tuple | None = None
    ) -> Outcome:
        """Compare one recorded call, saved against new, field by field."""
        out, tolerance = Outcome(), self.tolerance.get(call, 1e-9)
        found, apart = self._tables(new), set()  # the tables outside the comparison
        for site, rows in self._tables(saved).items():
            if self.outside_of(saved, site):
                apart.add(site)
                continue
            self._compare_rows(out, saved, new, site, rows, found.get(site), tolerance)
        self.check_call(out, saved, new, live)
        for key, value in saved.items():
            row = self.rows.match(key)
            if key.startswith("warnings") or (
                row
                and row[1] not in apart
                and (row[3] in self.columns or self.derived.match(row[3]))
            ):
                continue
            where = self.outside_of(saved, key)
            if where is not None:
                (out.left_out if where[1] else out.not_compared)[where[2]] += 1
            elif varies := UNCHECKED.keys() & re.split(r"[.\[]", key):
                out.not_compared["varies or is prose: " + min(varies)] += 1
            elif key.endswith(REFUSED) and self._answers(saved, key) is None:
                # Not a refusal of today's package but an error escaping it: the outcome is free.
                did = self._raised(new, key)
                if not self._marked(out, new, did):
                    now = f"raised {did[1]}" if did else "returned"
                    out.not_compared[f"today raised {value} (uncoded), new {now}"] += 1
            elif key.endswith(REFUSED) or key not in new:
                self._missing(out, saved, new, key)
            else:
                equal = same(value, new[key], rel_tol=tolerance)
                out.check(key, value, new[key], equal=equal)
        self._allow(out, call)
        return out

    def _allow(self, out: Outcome, call: str) -> None:
        """Take the differences a ruling allows off the mismatches; one that no longer occurs is one."""
        for pattern, ruling in self.allowed.get(call, {}).items():
            hits = [
                item for item in out.mismatches if re.search(pattern, f"{item[0]} -> {item[2]}")
            ]
            self.waive(out, hits, ruling)
            if not hits:
                out.check(pattern, f"differs: {ruling}", "no longer differs")

    @staticmethod
    def waive(out: Outcome, hits: Sequence[tuple], ruling: str) -> None:
        """Count these mismatches as allowed by a ruling, and not as compared."""
        out.mismatches = [item for item in out.mismatches if item not in hits]
        out.compared -= sum(count for *_, count in hits)
        out.allowed += [(name, ruling) for name, *_ in hits]

    def _answers(self, saved: Mapping, key: str) -> Sequence[str] | None:
        """The classes that may answer today's refusal at a field, by its code, then its class."""
        answers = {**REFUSALS, **self.refusals}
        code = saved.get(key.removesuffix("class") + "code")
        return answers.get(code) or answers.get(saved[key])

    def _tables(self, flat: Mapping) -> dict[str, dict[int, dict]]:
        """The rows of every table: site -> row number -> column -> value."""
        tables: dict[str, dict[int, dict]] = {}
        for key, value in flat.items():
            if found := self.rows.match(key):
                tables.setdefault(found[1], {}).setdefault(int(found[2]), {})[found[3]] = value
        return tables

    def _raised(self, new: Mapping, path: str) -> tuple[str, str] | None:
        """The nearest sub-case at or around a field where the new output raised: path and class."""
        while True:
            for where in (path, *(f"{path}.{step}" for step in self.steps)):
                if (raised := new.get(where + REFUSED)) is not None:
                    return where, raised
            cut = max(path.rfind("."), path.rfind("["))
            if cut <= 0:
                return None
            path = path[:cut]

    @staticmethod
    def _marked(out: Outcome, new: Mapping, raised: tuple | None, fields: int = 1) -> bool:
        """Count fields under a marker of the stand-ins: not expressible, or left out by design."""
        if raised is None or raised[1] not in MARKERS:
            return False
        what = new.get(f"{raised[0]}.$raised.code")
        if raised[1] == LeftOut.__name__:
            out.left_out[what] += fields
        else:
            out.inexpressible[raised[0]] = what
            out.not_compared["not expressible"] += fields
        return True

    def _missing(
        self, out: Outcome, saved: Mapping, new: Mapping, key: str, fields: int = 1
    ) -> None:
        """A compared field the new output lacks: not expressible there, or a mismatch."""
        raised = self._raised(new, key)
        if self._marked(out, new, raised, fields):
            return
        out.compared += fields
        value = saved.get(key, "<rows>")
        if key.endswith(REFUSED):
            if raised is None:
                where = key.removesuffix(REFUSED)
                got = {k: v for k, v in new.items() if k.startswith(where) and "$raised" not in k}
                out.differ(key, value, f"<no refusal: {str(got)[:120]}>")
            elif raised[1] not in self._answers(saved, key):
                out.differ(key, value, raised[1])
        else:
            got = f"<raised {raised[1]} at {raised[0]}>" if raised else "<missing>"
            out.differ(key, value, got, fields)

    def surplus(self, new: Mapping) -> str | None:
        """The ruling that allows a new row where today has none."""

    def met(self, row: Mapping, new: Mapping) -> Mapping:
        """An expected row once the new one is known: what the two cannot be compared on is free."""
        return row

    def respelled(self, key: tuple) -> tuple:
        """The key under the labels a ruling gives, where today's label is another."""
        return key

    def _keys(self, row: Mapping) -> tuple:
        return tuple(None if is_null(row.get(name)) else row[name] for name in self.key)

    def _compare_rows(
        self,
        out: Outcome,
        saved: Mapping,
        new: Mapping,
        site: str,
        rows: dict,
        found: dict | None,
        tolerance: float,
    ) -> None:
        """One table: the number of rows, then each saved row against the row with its key."""
        if found is None:
            self._missing(out, saved, new, site, 1 + len(rows) * len(self.columns))
            return
        self.check_table(out, saved, new, site, rows)
        rows = self.expected(saved, site, rows)
        keyed = {self._keys(row): row for row in found.values()}
        start = f"{site}.$columns["
        listed = {value for key, value in new.items() if key.startswith(start)}
        spare = set(keyed) - {self._keys(row) for row in rows.values()}
        ruled = {key for key in spare if len(found) > len(rows) and self.surplus(keyed[key])}
        out.allowed += [(f"{site}{list(key)}", self.surplus(keyed[key])) for key in ruled]
        out.check(f"{site}: number of rows", len(rows), len(found) - len(ruled))
        for row in rows.values():
            key = self._keys(row)
            name, match = (
                f"{site}[{'|'.join(str(part) for part in key if part is not None)}]",
                keyed.get(key),
            )
            if match is None and (other := self.respelled(key)) in keyed:
                match, row = (
                    keyed[other],
                    {**row, **dict(zip(self.key, other, strict=True))},
                )
                out.allowed.append((name, self.labels))
            if match is None:
                out.compared += len(self.columns)
                out.differ(name, "<row>", "<no row with this key>", len(self.columns))
                continue
            row = self.met(row, match)
            for column, kind in self.columns.items():
                saved_value, new_value = row.get(column), match.get(column, "<missing>")
                if new_value == "<missing>" and column in listed:
                    new_value = None  # the script records only the values that are set
                if saved_value == FREE:
                    out.not_compared[f"today says nothing: {column}"] += 1
                    continue
                if new_value == "<missing>" and column not in row:
                    new_value = None  # a column neither side has is null for every row
                equal = same(saved_value, new_value, kind, tolerance)
                out.check(f"{name}.{column}", saved_value, new_value, equal=equal)
            self.check_row(out, name, row, match)

    # Reporting.

    def summary(self, calls: list[str] | None = None) -> dict:
        """Every compared call run and compared: per-call counts, totals and mismatches."""
        self.reference()
        totals, per_call = Outcome(), {}
        for call in calls or self.compared_calls():
            out = self.run(call)
            per_call[call] = out.counts()
            totals.compared += out.compared
            totals.mismatches += [(f"{call}\t{name}", *rest) for name, *rest in out.mismatches]
            totals.allowed += [(f"{call}\t{name}", ruling) for name, ruling in out.allowed]
            totals.inexpressible |= {f"{call}:{at}": what for at, what in out.inexpressible.items()}
            totals.left_out += out.left_out
            totals.not_compared += out.not_compared
            totals.codes |= out.codes
            totals.named += [f"{call}:{site}" for site in out.named]
        return {
            "implementation": self.judged,
            "calls": per_call,
            "totals": {"calls": len(per_call), **totals.counts()},
            "left_out_by_design": dict(totals.left_out),
            "not_compared": dict(totals.not_compared),
            "not_expressible": totals.inexpressible,
            "refusal_codes": sorted(totals.codes),
            "named_exemptions": totals.named,
            "allowed": dict(totals.allowed),
            "mismatches": [
                {"field": name, "saved": saved, "new": new, "fields": count}
                for name, saved, new, count in totals.mismatches
            ],
        }

    def scorecard(self) -> dict[str, object]:
        """The columns of a default result, and the median seconds of the example at both sizes."""
        columns = list(self.example(1_000)().to_frame(backend="polars").columns)
        seconds = {}
        for rows, repeats in ((1_000, 7), (1_000_000, 3)):
            timed, taken = self.example(rows), []
            for _ in range(repeats):
                start = time.perf_counter()
                timed()
                taken.append(time.perf_counter() - start)
            seconds[f"{rows:,} rows"] = round(statistics.median(taken), 4)
        return {
            "default_columns": {"count": len(columns), "names": columns},
            "seconds": seconds,
        }


def main(argv: list[str]) -> int:
    """Print a unit's summary, write it with ``--json PATH``; exit 1 when anything mismatches."""
    path = argv.pop(argv.index("--json") + 1) if "--json" in argv else None
    name, *calls = [arg for arg in argv if arg not in ("--json", "--scorecard")]
    unit = importlib.import_module(f"{__package__}.{name}_support").UNIT
    try:
        report = unit.summary(calls)
    except RuntimeError as error:
        print(error, file=sys.stderr)
        return 1
    if "--scorecard" in argv:
        report |= unit.scorecard()
    names = list(Outcome().counts())
    print(f"{'call':46}" + "".join(f"{name:>16}" for name in names))
    for call, counts in [*report["calls"].items(), ("TOTAL", report["totals"])]:
        print(f"{call:46}" + "".join(f"{counts[name]:>16}" for name in names))
    print(f"calls: {report['totals']['calls']}, implementation: {report['implementation']}")
    titles = ("left_out_by_design", "not_compared", "not_expressible", "allowed")
    for title in (*titles, "default_columns", "seconds"):
        for index, (key, value) in enumerate(report.get(title, {}).items()):
            print(*[f"{title}:"] * (not index), f"  {key}: {value}", sep="\n")
    codes = report["refusal_codes"]
    print(f"refusal codes: {len(codes)} (at most {MOST_CODES} allowed): {' '.join(codes)}")
    print(f"named exemptions: {report['named_exemptions']}")
    print(f"mismatches: {len(report['mismatches'])}")
    for item in report["mismatches"]:
        print(f"  {item['field']}\tsaved={item['saved']!r}\tnew={item['new']!r}")
    if path:
        Path(path).write_text(json.dumps(report, indent=1, default=str) + "\n")
    return 1 if report["mismatches"] else 0


if __name__ == "__main__":
    # Run as a file, this folder is no package, and the repository's own ``tests`` shadows it.
    package = types.ModuleType("comparison")
    package.__path__ = [str(Path(__file__).parent)]
    sys.modules["comparison"] = package
    sys.path.insert(0, str(PILOT))
    sys.exit(importlib.import_module("comparison.compare_support").main(sys.argv[1:]))
