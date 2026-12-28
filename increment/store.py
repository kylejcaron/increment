"""The results of many experiments kept together, in a folder or in a warehouse.

What is kept of a run is the text `Result.save` writes, with one key more, `run`: its names, when it
was kept, and what a person decided on it. In a folder that is a file `incr.load` opens too; in a
warehouse it is a table of one row, because making a table fails, in every warehouse, when its name
is taken.
"""

from collections.abc import Iterator
from dataclasses import dataclass, fields, replace
from datetime import UTC, date, datetime, time
from hashlib import sha256
from os import PathLike, link
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, NoReturn
from urllib.parse import quote, unquote
from uuid import uuid4

from increment.cells import Day
from increment.errors import SHOWN, check_choice, check_text, hidden, refuse, removed
from increment.result import Result, made_of, rows_with, text_of
from increment.spec import parse_file
from increment.stored import fitting
from increment.tables import as_frame

# The default history: the keys, then the visitors and means beside the effect. With metric and arm
# that is twelve columns with `run` and `saved`; treatment, confidence and reason are in full detail.
HISTORY = (
    "metric",
    "segment",
    "date",
    "estimand",
    "arm",
    "control",
    "n_control",
    "n_treatment",
    "effect",
    "effect_lower",
    "effect_upper",
    "scale",
    "finding",
)

LONGEST = 255  # characters of a file's name


@dataclass(frozen=True, slots=True, kw_only=True)
class StoredRun:
    """One kept result: a row of `Store.runs`."""

    experiment: str
    run: str
    saved: datetime
    verdict: str  # what the result itself concluded, and the reasons for it
    reasons: str | None
    decided: str | None  # what a person made of it, in their words
    decided_by: str | None
    result: Result


class Store:
    """The results of many experiments, each run under its experiment and a name of its own.

    `place` is a folder, or an Ibis connection to a warehouse; there, `schema` is a schema that
    exists, or `catalog.schema`, and the connection's own when left out. A kept run never changes.
    """

    def __init__(self, place: object, *, schema: str | None = None) -> None:
        if schema is not None:
            check_text("schema", schema, "a schema of the warehouse")
        if isinstance(place, str | PathLike):
            if schema is not None:
                refuse(
                    "conflicting_option",
                    field="schema",
                    value=schema,
                    route="without schema=",
                    reason="a folder has none",
                )
            self._place = _Folder(Path(place))
        elif callable(getattr(place, "create_table", None)):
            self._place = _Warehouse(place, schema)
        else:
            route = "incr.Store('<a folder>') or incr.Store(<an Ibis connection>)"
            refuse("invalid_option", field="place", value=place, route=route)

    def save(
        self,
        result: Result,
        experiment: str,
        *,
        run: str | None = None,
        decided: str | None = None,
        decided_by: str | None = None,
    ) -> str:
        """Keep a result and return the run's name: `run`, or one made of the time in UTC.

        A name that is taken is refused, also when two people save at the same moment. `decided` is
        what you made of the result, in your words, and `decided_by` who did. In a warehouse this
        creates one table; nothing else in incr writes there.
        """
        if not isinstance(result, Result):
            refuse("invalid_option", field="result", value=result, route="what incr.analyze gave")
        _check_names(experiment=experiment)
        _check_names(optional=True, run=run, decided=decided, decided_by=decided_by)
        if decided_by is not None and decided is None:
            route = "decided='<what was decided>' or without decided_by="
            refuse("missing_option", field="decided", value=None, route=route)
        now = datetime.now(UTC)
        run = run or f"{now:%Y-%m-%d %H%M%S.%f} {uuid4().hex[:6]}"  # two may save at one tick
        kept = {"experiment": experiment, "run": run, "saved": now.isoformat()}
        kept |= {"decided": decided, "decided_by": decided_by}
        self._place.add(experiment, run, text_of(result, run=kept))
        return run

    def load(
        self,
        experiment: str,
        *,
        run: str | None = None,
        before: str | date | datetime | None = None,
    ) -> Result:
        """The result kept last, or last `before` a day or a moment, or the one named `run`.

        A day begins at midnight UTC, and a moment without a zone is in UTC.
        """
        _check_names(experiment=experiment)
        _check_names(optional=True, run=run)
        if run is not None and before is not None:
            route = "without before= or without run="
            refuse("conflicting_option", field="before", value=before, route=route)
        if run is not None:
            found = self._read(experiment, run)
            return found[0].result if found else self._refuse_run(experiment, run)
        found = self._all(experiment)
        if before is not None:
            end = _moment(before)
            first = found[0].saved
            found = [one for one in found if one.saved < end]
            if not found:
                route = f"before=<a moment after {first.isoformat()}, when the first was saved>"
                refuse("unknown_run", field="before", value=before, route=route)
        return found[-1].result

    def runs(self, experiment: str | None = None, *, backend: str | None = None) -> Any:
        """A dataframe with a row per run of an experiment, or of all, in the order saved."""
        _check_names(optional=True, experiment=experiment)
        names = [one.name for one in fields(StoredRun) if one.name != "result"]
        return as_frame(self._read(experiment), names, backend, of=StoredRun)

    def history(
        self,
        experiment: str,
        *,
        metric: str | None = None,
        arm: object = None,
        segment: object = None,
        date: Day | None = None,
        estimand: str | None = None,
        detail: str = "default",
        backend: str | None = None,
    ) -> Any:
        """A dataframe of the rows with these keys in every run of an experiment, in the order saved.

        Its columns are those of `Result.to_frame` after `run` and `saved`, the first two; a run
        without such a row is left out.
        """
        _check_names(experiment=experiment)
        runs = self._all(experiment)
        rows = [
            replace(row, extra={**row.extra, "run": one.run, "saved": one.saved})
            for one in runs
            for row in one.result.rows
        ]
        keys = {"metric": metric, "arm": arm, "segment": segment, "date": date}
        rows = rows_with(rows, "store.history", **keys, estimand=estimand)
        check_choice("detail", detail, ("default", "full"))
        shown = replace(runs[-1].result, rows=tuple(rows))
        names = shown.columns("full")
        if detail == "default":
            names = [name for name in names if name in HISTORY and name not in shown.unfilled]
        names = ["run", "saved", *names]
        return as_frame(rows, names, backend or runs[-1].result.backend)

    def _read(self, experiment: str | None = None, run: str | None = None) -> list[StoredRun]:
        """The runs with these names, those saved first ahead."""
        return sorted(map(_run, self._place.read(experiment, run)), key=lambda r: (r.saved, r.run))

    def _all(self, experiment: str) -> list[StoredRun]:
        """The runs of an experiment, which must have one."""
        found = self._read(experiment)
        if not found:
            names = dict.fromkeys(one.experiment for one in self._read())
            _refuse_unknown("experiment", experiment, tuple(names))
        return found

    def _refuse_run(self, experiment: str, run: str) -> NoReturn:
        _refuse_unknown("run", run, tuple(one.run for one in self._all(experiment)))


def _check_names(*, optional: bool = False, **names: object) -> None:
    """Refuse anything but text that a file can hold; None too, unless it means "left out"."""
    for field, value in names.items():
        if value is None and optional:
            continue
        check_text(field, value, "text of your own")
        try:
            value.encode()
        except UnicodeEncodeError:
            reason, route = "it holds half a character", f"{field}='<text of your own>'"
            refuse("invalid_option", field=field, value=hidden(value), route=route, reason=reason)


def _refuse_unknown(field: str, value: str, have: tuple[str, ...]) -> NoReturn:
    route = f"{field}=<one that store.runs() lists>" if have else "store.save(result, ...) first"
    allowed = have if len(have) <= SHOWN else None
    refuse("unknown_run", field=field, value=value, allowed=allowed, route=route)


def _refuse_taken(experiment: str, run: str, empty: Path | None = None) -> NoReturn:
    if empty is not None:
        reason = "a save of this name is running, or stopped before it wrote its file"
        route = f"delete {empty.name!r} if no save is running, or run='<another name>'"
    else:
        reason = f"{experiment!r} has a run of this name, and a kept run never changes"
        route = "run='<another name>' or without run="
    refuse("duplicate_run", field="run", value=run, route=route, reason=reason)


def _refuse_old(place: str, new: str) -> NoReturn:
    """Runs of 0.1 are not read, and must not pass for no runs at all."""
    from increment._moved import STAY

    reason = "it holds runs that increment 0.1 saved, which this release does not read"
    route = f"{new} for new runs, or {STAY} in another environment to read these"
    refuse("stale_artifact", field="place", value=place, route=route, reason=reason)


def _is_empty(path: Path) -> bool:
    try:
        return path.stat().st_size == 0
    except OSError:
        return False


def _moment(before: object) -> datetime:
    """The start of a day, or a moment, with its zone."""
    try:
        moment = datetime.fromisoformat(before) if isinstance(before, str) else before
    except ValueError:
        moment = None
    if isinstance(moment, date) and not isinstance(moment, datetime):
        moment = datetime.combine(moment, time())
    if not isinstance(moment, datetime):
        refuse("invalid_option", field="before", value=before, route="before='2025-03-01'")
    return moment if moment.tzinfo else moment.replace(tzinfo=UTC)


class Kept(NamedTuple):
    """What a place gives back of one run."""

    experiment: str
    run: str
    written: str | bytes
    source: str  # the file or the table, for a refusal


def _run(kept: Kept) -> StoredRun:
    """A run from its text, checked as `incr.load` checks a file."""
    saved = parse_file(kept.written, kept.source)
    result = made_of(saved, kept.source)
    try:
        when = datetime.fromisoformat(saved["run"]["saved"]).astimezone(UTC)
        found = StoredRun(
            verdict=result.decision.verdict,
            reasons=", ".join(result.decision.reasons) or None,
            result=result,
            **(saved["run"] | {"saved": when}),
        )
    except (KeyError, TypeError, ValueError):
        reason = "it lacks what a store writes beside a result"
        route = "the file moved elsewhere, or its result kept with store.save"
        refuse("unreadable", field="path", value=kept.source, route=route, reason=reason)
    if (found.experiment, found.run) != (kept.experiment, kept.run):
        reason = f"it holds run {found.run!r} of {found.experiment!r}"
        route = f"the name it was kept under, {_file_name(found.experiment, found.run)!r}"
        refuse("unreadable", field="path", value=kept.source, route=route, reason=reason)
    return found


def _file_name(experiment: str, run: str) -> str:
    """The file of a run. Capitals are escaped too: some disks take `A` and `a` for one name."""
    names = (
        "".join(f"%{ord(c):X}" if "A" <= c <= "Z" else quote(c, safe=" ") for c in name)
        for name in (experiment, run)
    )
    return "@".join(names) + ".json"


class _Folder:
    """A file per run, `<experiment>@<run>.json`, with what a file's name cannot hold escaped."""

    def __init__(self, path: Path) -> None:
        if any(path.glob("[0-9a-f]" * 64 + ".parquet")):
            _refuse_old(str(path), "incr.Store('<another folder>')")
        self.path = path

    def add(self, experiment: str, run: str, text: str) -> None:
        name = _file_name(experiment, run)
        if len(name) > LONGEST:
            allowed = f"at most {LONGEST} characters for {name!r}"
            route = "a shorter experiment= or run="
            refuse("out_of_range", field="run", value=run, allowed=allowed, route=route)
        try:
            self.path.mkdir(parents=True, exist_ok=True)
            added = self._put(name, text)
        except OSError as failed:
            route = "incr.Store('<a folder you can write to>')"
            reason = failed.strerror or str(failed)
            refuse(
                "invalid_option", field="place", value=str(self.path), route=route, reason=reason
            )
        if not added:
            held = self.path / name
            _refuse_taken(experiment, run, held if _is_empty(held) else None)

    def _put(self, name: str, text: str) -> bool:
        """Make a file; False when its name is taken."""
        target, written = self.path / name, self.path / f".{uuid4().hex}"
        try:
            # Written whole under another name first: a link fails when its name is taken.
            written.write_text(text, encoding="utf-8")
            try:
                link(written, target)
            except FileExistsError:
                raise
            except OSError:  # a disk without hard links: an empty file takes the name first
                target.touch(exist_ok=False)
                try:
                    written.replace(target)
                except OSError:
                    target.unlink()
                    raise
        except FileExistsError:
            return False
        finally:
            written.unlink(missing_ok=True)
        return True

    def read(self, experiment: str | None, run: str | None) -> Iterator[Kept]:
        for path in self.path.glob("*@*.json"):
            names = tuple(map(unquote, path.name.removesuffix(".json").split("@")))
            if len(names) == 2 and experiment in (None, names[0]) and run in (None, names[1]):
                text = path.read_bytes()
                # Empty: a save that is running or stopped before it wrote, and holds no run.
                if text:
                    yield Kept(*names, text, str(path))


class _Warehouse:
    """A table per run, of one row, named after digests of the two names."""

    PREFIX, DIGITS = "incr_run_", (16, 32)  # 58 characters in all; PostgreSQL holds 63
    TOGETHER = 100  # tables that one statement reads
    POSTGRES = 63  # bytes of a name; it cuts a longer one, so two schemas could become one

    def __init__(self, con: object, schema: str | None) -> None:
        if schema and getattr(con, "name", None) == "postgres":
            if max(len(part.encode()) for part in schema.split(".")) > self.POSTGRES:
                allowed = f"at most {self.POSTGRES} bytes a name"
                route = "schema='<a shorter name>'"
                refuse("out_of_range", field="schema", value=schema, allowed=allowed, route=route)
        self.con, self.place = con, schema
        catalog, _, name = (schema or "").rpartition(".")
        self.catalog, self.schema = catalog or None, name or None

    def _name(self, *names: str) -> str:
        """The table of an experiment and a run, or how those of an experiment begin."""
        digests = (sha256(name.encode()).hexdigest() for name in names)
        return self.PREFIX + "_".join(
            digest[:kept] for digest, kept in zip(digests, self.DIGITS, strict=False)
        )

    def _new(self, name: str) -> tuple[str, str | None]:
        """A table's name and place for `create_table`, which in two of Ibis's warehouses takes
        `catalog.schema` for the name of a schema.
        """
        if self.catalog and self.con.name == "bigquery":
            return f"{self.place}.{name}", None
        if (
            self.catalog
            and self.con.name == "postgres"
            and self.catalog == self.con.current_catalog
        ):
            return name, self.schema
        return name, self.place

    def add(self, experiment: str, run: str, text: str) -> None:
        import pyarrow as pa

        row = pa.table({"experiment": [experiment], "run": [run], "file": [text]})
        name = self._name(experiment, run)
        made, place = self._new(name)
        with fitting(self.con):
            try:
                self.con.create_table(made, obj=row, database=place, overwrite=False)
            except Exception:
                catalog = {"catalog": self.catalog} if self.catalog else {}
                if self.schema and self.schema not in self.con.list_databases(**catalog):
                    route = f"con.create_database({self.schema!r}) first, or without schema="
                    reason = "the warehouse lists no such schema"
                    place = self.place
                    refuse(
                        "invalid_option", field="schema", value=place, route=route, reason=reason
                    )
                if name in self.con.list_tables(database=self.place):
                    _refuse_taken(experiment, run)
                raise

    def read(self, experiment: str | None, run: str | None) -> Iterator[Kept]:
        import ibis

        names = [name for name in (experiment, run) if name is not None]
        begins = self._name(*names)
        with fitting(self.con):
            tables = self.con.list_tables(database=self.place)
        found = [name for name in tables if name.startswith(begins)]
        if not any(name.startswith(self.PREFIX) for name in tables):
            if any(name.startswith("increment_run_") for name in tables):
                _refuse_old(self.place or "the connection's own schema", "a first store.save(...)")
        place = {"catalog": self.catalog, "database": self.schema}
        kinds = dict.fromkeys(("experiment", "run", "file"), "string")
        for at in range(0, len(found), self.TOGETHER):
            tables = [ibis.table(kinds, name=n, **place) for n in found[at : at + self.TOGETHER]]
            together = ibis.union(*tables) if len(tables) > 1 else tables[0]
            for one in self.con.to_pyarrow(together).to_pylist():
                source = self._name(one["experiment"], one["run"])
                yield Kept(one["experiment"], one["run"], one["file"], source)


if not TYPE_CHECKING:
    __getattr__ = removed(__name__)
