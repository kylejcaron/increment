"""Snapshot of what the experiment dashboard of ``increment`` prepares and prints.

Saved at commit 1c259b6eb (tag ``answer-key-2026-12-25``) as ``pilot/cases/dashboard_old.json.xz``;
a path ending in ``.xz`` is written and read compressed. Recording, comparing and the command
line are shared with the other reference scripts: ``_record.py`` beside this file.

    python dashboard_old.py write <path.json>      record every call's public output
    python dashboard_old.py compare <path>         recompute and print every difference; exit 1 if any
    python dashboard_old.py list                   print the call ids and what each exercises

``compare`` accepts ``--ignore-digests`` to skip fields whose saved and current values are
both opaque content digests (``sha256:...`` or a 64-hex string).

The answer key is the data each view is given and the facts it prints, not the pixels. A call
records the prepared snapshot as data, and every rendered section or exported page as its text
content: one entry per block of text, with markup, styles, scripts and attributes left out
(kept are ``title`` tooltips, which hold exact values, and the attributes naming the metric,
saved results and status a row or button stands for). Text drawn inside a chart is kept
apart under ``chart``. The preparation time is replaced by ``<computed_at>``. Numbers are saved at
ten significant digits, except in the calls marked ``exact``: see ``settle``.

Only public entry points are imported: ``increment``, ``increment.dashboard``,
``increment.workflows``, ``increment.artifacts``, ``increment.overlap`` and ``increment.results``.
Inputs are literal or seeded; warehouses are in-memory DuckDB databases or files in a temporary
directory. The interaction calls run the guide's own example, ``examples/interaction_discovery.py``,
found beside the package in use.

Run it with the working directory (or ``PYTHONPATH``) at the checkout to measure; the
package directory in use is printed on stderr and never recorded.
"""

from __future__ import annotations

import contextlib
import csv
import dataclasses
import datetime as dt
import functools
import hashlib
import importlib.util
import io
import json
import math
import random
import re
import sys
import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
from html.parser import HTMLParser
from pathlib import Path
from tempfile import TemporaryDirectory, gettempdir
from typing import Any

import ibis
import pandas as pd

import increment
from increment import from_definitions, from_frame, from_moments, from_switchback_frame
from increment.artifacts import SourceSnapshotEvidence
from increment.dashboard import (
    MIDNIGHT,
    DashboardCharts,
    DashboardConfig,
    DashboardLayout,
    DashboardPalette,
    DashboardPrint,
    DashboardTheme,
    DashboardTypography,
    dashboard_html,
    dashboard_styles,
    group_data_csv,
    load_explore,
    prepare_dashboard,
    readout_csv,
    render_dashboard,
    render_details,
    render_explore,
    render_header,
    render_health,
    render_metric_details,
    render_results,
)
from increment.errors import IncrementWarning
from increment.results import BreakoutEstimates, LiftEstimates
from increment.workflows import capture_sequential, export_moments

# The script is also executed from other directories, where its own is not on the path.
# The comparison tests read ``norm``, ``flatten`` and ``record`` from this module.
sys.path.append(str(Path(__file__).parent))
from _record import attempt, flatten, main, norm, raised, record, registry  # noqa: F401

CALLS, _register = registry()

_LONG_NUMBER = re.compile(r"-?\d*\.\d{11,}(?:[eE][+-]?\d+)?")


def _ten_digits(number: str) -> str:
    rounded = float(f"{float(number):.10g}")
    return repr(rounded) if math.isfinite(rounded) else number


def settle(value: Any) -> Any:
    """A normalised value with every number, also inside text, at ten significant digits.

    The warehouse adds up rows in an order that changes from run to run, and the dashboard shows
    unrounded results, so two runs of the same code differ in the last digits.
    """
    if isinstance(value, dict):
        return {key: settle(item) for key, item in value.items()}
    if isinstance(value, list):
        return [settle(item) for item in value]
    if isinstance(value, str):
        if value.startswith("float:"):
            return f"float:{_ten_digits(value[6:])}"
        return _LONG_NUMBER.sub(lambda found: _ten_digits(found.group()), value)
    return value


def settled(value: Any) -> Any:
    return settle(norm(value))


def call(call_id: str, about: str, *, exact: bool = False) -> Callable[[Any], Any]:
    """Register a call; its numbers are saved at ten significant digits unless ``exact``."""

    def register(function: Callable[[], Any]) -> Callable[[], Any]:
        _register(call_id, about)(function if exact else lambda: settled(function()))
        return function

    return register


# --------------------------------------------------------------------------------------
# Recording: text content of markup, exported pages, CSV downloads, prepared snapshots
# --------------------------------------------------------------------------------------

# Elements that flow inside a line of text; every other element starts a new block.
_INLINE = frozenset(
    "a abbr b bdi code em i kbd mark s small span strong sub sup time tspan u var".split()
)
_MARKUP = re.compile(r"<[A-Za-z!/]")
# Attributes that hold facts, not presentation: exact values shown on hover, and which metric
# and which saved results a row or button stands for.
_KEPT_ATTRIBUTES = {
    "title": "title",
    "data-inc-metric": "metric",
    "data-inc-result-refs": "results",
    "data-result-refs": "results",
    "data-metric": "metric",
    "data-inc-status": "status",
}
_PAGE_DATA = re.compile(r'<script type="application/json" id="dashboard-data">(.*?)</script>', re.S)
COMPUTED_AT = "<computed_at>"


class _Text(HTMLParser):
    """Collects the text of a fragment block by block; chart text separately."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.text: list[str] = []
        self.chart: list[str] = []
        self._run: list[str] = []
        self._hidden = 0
        self._svg = 0

    def _end_block(self) -> None:
        line = " ".join("".join(self._run).split())
        self._run = []
        if line:
            (self.chart if self._svg else self.text).append(line)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in ("style", "script"):
            self._hidden += 1
            return
        if tag not in _INLINE:
            self._end_block()
        if tag == "svg":
            self._svg += 1
        for name, value in attrs:
            if name in _KEPT_ATTRIBUTES and value:
                (self.chart if self._svg else self.text).append(
                    f"{_KEPT_ATTRIBUTES[name]}: {value}"
                )

    def handle_endtag(self, tag: str) -> None:
        if tag in ("style", "script"):
            self._hidden -= 1
            return
        if tag not in _INLINE:
            self._end_block()
        if tag == "svg":
            self._svg -= 1

    def handle_data(self, data: str) -> None:
        if not self._hidden:
            self._run.append(data)


def html_text(fragment: Any) -> Any:
    """The text content of a rendered fragment: its blocks in order, chart text apart."""
    parser = _Text()
    parser.feed(getattr(fragment, "text", fragment))
    parser.close()
    parser._end_block()
    return {"text": parser.text, **({"chart": parser.chart} if parser.chart else {})}


def scrubber(snapshot: Any) -> Callable[[str], str]:
    """Replaces the two spellings of a snapshot's preparation time, which is a clock reading."""
    moment = snapshot.computed_at
    spellings = (moment.isoformat(), moment.strftime("%Y-%m-%d %H:%M UTC"))

    def scrub(text: str) -> str:
        for spelling in spellings:
            text = text.replace(spelling, COMPUTED_AT)
        return text

    return scrub


def section(snapshot: Any, rendered: Any) -> Any:
    """One rendered section as text."""
    return html_text(scrubber(snapshot)(rendered.text))


def csv_rows(data: bytes, snapshot: Any = None) -> dict[str, Any]:
    """A CSV download as its header and rows; every cell stays the exported text."""
    text = data.decode("utf-8")
    if snapshot is not None:
        text = scrubber(snapshot)(text)
    reader = csv.DictReader(io.StringIO(text, newline=""))
    return {"$columns": list(reader.fieldnames or ()), "$rows": [dict(row) for row in reader]}


def digest(value: Any) -> str:
    """A content digest of a recordable value, for parts too large to save whole."""
    text = json.dumps(settled(value), sort_keys=True, allow_nan=False)
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def page_payload(page: str) -> dict[str, Any]:
    """The data an exported page embeds for its tabs."""
    found = _PAGE_DATA.search(page)
    assert found is not None, "the exported page embeds one data block"
    return json.loads(found.group(1))


def _leaf(value: Any, scrub: Callable[[str], str]) -> Any:
    if isinstance(value, Mapping):
        # The order of ``referenceViews`` follows a set and changes with the hash seed.
        return {
            key: sorted(item) if key == "referenceViews" else _leaf(item, scrub)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_leaf(item, scrub) for item in value]
    if isinstance(value, str):
        value = scrub(value)
        return html_text(value) if _MARKUP.search(value) else value
    return value


def _references(found: Mapping[str, Any], scrub: Callable[[str], str], *, whole: bool) -> Any:
    """The per-result evidence a page carries; when not ``whole``, digests per Explore view."""

    def result(key: str) -> dict[str, Any]:
        item = found["results"][key]
        return {
            **{name: value for name, value in item.items() if not name.endswith(("Html", "Json"))},
            "reading": html_text(scrub(item["readingHtml"])),
            "record": slim(norm(scrub(item["recordJson"]))),
        }

    def group(key: str) -> dict[str, Any]:
        item = found["groups"][key]
        return {
            "preview": html_text(scrub(item["previewHtml"])),
            "record": slim(norm(scrub(item["recordJson"]))),
        }

    rest = {
        name: _leaf(value, scrub)
        for name, value in found.items()
        if name not in ("results", "groups", "views")
    }
    if whole:
        return {
            **rest,
            "results": {key: result(key) for key in found["results"]},
            "groups": {key: group(key) for key in found["groups"]},
            "views": found["views"],
        }
    kept = [key for view, keys in found["views"].items() if '"explore"' not in view for key in keys]
    kept = list(dict.fromkeys(kept))
    groups = list(dict.fromkeys(g for key in kept for g in found["results"][key]["groupIds"]))
    return {
        **rest,
        "result_count": len(found["results"]),
        "group_count": len(found["groups"]),
        "results": {key: result(key) for key in kept},
        "groups": {key: group(key) for key in groups},
        "views": {
            view: keys
            if '"explore"' not in view
            else {"count": len(keys), "digest": digest([result(key) for key in keys])}
            for view, keys in found["views"].items()
        },
    }


def _tabs(payload: Mapping[str, Any], scrub: Callable[[str], str], *, whole: bool) -> Any:
    out: dict[str, Any] = {}
    for name, value in payload.items():
        if name == "theme":
            out["theme_name"] = value["name"]
        elif name == "references":
            out[name] = _references(value, scrub, whole=whole)
        elif name == "readoutCsv":
            out[name] = csv_rows(scrub(value).encode("utf-8"))
        elif name == "metrics":
            out[name] = [
                {
                    **_leaf({k: v for k, v in metric.items() if k != "csv"}, scrub),
                    **(
                        {"csv": csv_rows(scrub(metric["csv"]).encode("utf-8"))}
                        if metric.get("csv")
                        else {}
                    ),
                }
                for metric in value
            ]
        elif name == "populationViews":
            out[name] = {key: _tabs(view, scrub, whole=whole) for key, view in value.items()}
        else:
            out[name] = _leaf(value, scrub)
    return out


def page_record(experiment: Any, snapshot: Any, *, whole: bool = True) -> Any:
    """Everything the exported four-tab page shows, per tab and per captured choice.

    With ``whole=False`` the per-result evidence of the Explore views is saved as one digest
    per view; that of Readout and Overview stays whole.
    """
    page = dashboard_html(experiment, snapshot=snapshot)
    return _tabs(page_payload(page), scrubber(snapshot), whole=whole)


def frame(collection: Any) -> Any:
    """A result collection as its flat rows."""
    return collection.to_frame(backend="polars")


def _cell(value: Any) -> Any:
    """A nested evidence cell (JSON text) as a digest; a view repeats it on every row."""
    if isinstance(value, str) and value[:1] in "[{" and len(value) > 2:
        return digest(value)
    return value


def filled(collection: Any) -> Any:
    """A result collection as its flat rows, for large views.

    Empty cells are left out and nested evidence is digested; ``frame`` keeps both whole.
    With two or more rows, ``same`` holds the cells every row shares and ``rows`` the rest.
    """
    rows = [
        {name: _cell(value) for name, value in row.items() if value is not None}
        for row in frame(collection).to_dicts()
    ]
    if len(rows) < 2:
        return {"rows": rows}
    same = {
        name: value
        for name, value in rows[0].items()
        if all(
            name in row and type(row[name]) is type(value) and row[name] == value for row in rows
        )
    }
    return {
        "same": same,
        "rows": [{name: value for name, value in row.items() if name not in same} for row in rows],
    }


def explore_key(key: Sequence[Any]) -> str:
    population, view, metric, complete, breakout = key
    scope = "whole" if breakout is None else f"{breakout[0]}.{breakout[1]}"
    return f"{population}/{view}/{metric or '*'}/{'completed' if complete else 'open'}/{scope}"


def _refusal(pair: Any) -> Any:
    """A retained (code, reason) refusal: the code, and that a reason is present."""
    return None if pair is None else {"code": pair[0], "message": pair[1]}


def _overview(overview: Any) -> Any:
    if overview is None:
        return None
    return {
        "exploratory": filled(LiftEstimates(overview.exploratory)),
        "segments": {
            f"{source}.{name}": filled(BreakoutEstimates(rows))
            for (source, name), rows in overview.segments.items()
        },
        "family_size": overview.family_size,
        "family_q": overview.family_q,
        "family_refusal": None
        if overview.family_refusal is None
        else raised(overview.family_refusal),
        "refusals": [
            {"metric": metric, "place": place, **raised(error)}
            for metric, place, error in overview.refusals
        ],
        "exclusions": [
            {"source": item.source_snapshot_id, "cell": item.cell, "reason": item.reason}
            for item in overview.exclusions
        ],
    }


def slim(value: Any) -> Any:
    """A normalised value whose long number lists (bootstrap draws) are a count and a digest.

    ``snapshot_id`` is a random identifier of each capture and is left out.
    """
    if isinstance(value, dict):
        return {key: slim(item) for key, item in value.items() if key != "snapshot_id"}
    if isinstance(value, list):
        if len(value) > 100 and all(
            isinstance(item, str) and item[:6] == "float:" for item in value
        ):
            return {"$count": len(value), "$digest": digest(value)}
        return [slim(item) for item in value]
    return value


def readout_rows(snapshot: Any) -> Any:
    """The headline rows as prepared."""
    return slim(norm(snapshot.readout_rows))


def groups(snapshot: Any) -> list[Any]:
    """Observed group data by metric, population and arm.

    The snapshot holds these rows in the order its source returned them, which can change with
    the order the warehouse visits its rows in; that order is not recorded.
    """
    order = {metric.name: index for index, metric in enumerate(snapshot.metrics)}
    return sorted(
        snapshot.group_data,
        key=lambda row: (order.get(row.metric, len(order)), row.analysis_population, row.group_id),
    )


def snapshot_record(snapshot: Any) -> dict[str, Any]:
    """The prepared snapshot as data: what every view is given."""
    config = snapshot.config
    return {
        "experiment_name": snapshot.experiment_name,
        "binding_fingerprint": snapshot.binding_fingerprint,
        "title": snapshot.title,
        "description": snapshot.description,
        "start": snapshot.start,
        "end": snapshot.end,
        "control_group": snapshot.control_group,
        "treatment_group": snapshot.treatment_group,
        "primary_metric": snapshot.primary_metric,
        "metrics": snapshot.metrics,
        "exploratory_metrics": [metric.name for metric in snapshot.exploratory_metrics],
        "offered_metrics": [metric.name for metric in snapshot.offered_metrics],
        "breakouts": snapshot.breakouts,
        "config": {
            "expected_allocation": config.expected_allocation,
            "title": config.title,
            "source_label": config.source_label,
            "provenance": config.provenance,
            "metric_units": config.metric_units,
            "theme": config.theme.name,
            "exploratory_metrics": config.exploratory_metrics,
        },
        "computed_at_offset": snapshot.computed_at.utcoffset(),
        "prepare_warnings": warned(snapshot),
        "readout_rows": readout_rows(snapshot),
        "display_rows_same": tuple(snapshot.display_readout_rows) == tuple(snapshot.readout_rows),
        "estimates": {
            population: filled(collection)
            for population, collection in snapshot.population_collections.items()
        },
        "allocation": snapshot.allocation,
        "allocation_refusal": _refusal(snapshot.allocation_refusal),
        "allocation_history": snapshot.allocation_history,
        "allocation_history_refusal": _refusal(snapshot.allocation_history_refusal),
        "triggered_allocation": snapshot.triggered_allocation,
        "triggered_allocation_refusal": _refusal(snapshot.triggered_allocation_refusal),
        "triggered_allocation_history": snapshot.triggered_allocation_history,
        "triggered_allocation_history_refusal": _refusal(
            snapshot.triggered_allocation_history_refusal
        ),
        "group_data": groups(snapshot),
        "health": snapshot.health,
        "overviews": {name: _overview(item) for name, item in snapshot.overviews.items()},
        "overview_is_default": snapshot.overview
        is snapshot.overviews.get(next(reversed(snapshot.overviews), None)),
        "explore": {
            explore_key(key): {"rows": len(capture.rows)}
            if capture.refusal is None
            else {"refused": raised(capture.refusal)}
            for key, capture in snapshot.explore.items()
        },
        "view_multiplicity": snapshot.view_multiplicity,
        "interactions": snapshot.interactions,
        "interaction_source_unverified": snapshot.interaction_source_unverified,
    }


VIEWS = ("cumulative_lift", "cumulative_values", "daily_values", "segments")


def explore_record(
    experiment: Any, snapshot: Any, *, keep: Callable[[Sequence[Any]], bool] = lambda key: True
) -> dict[str, Any]:
    """Every captured Explore view ``load_explore`` serves: its filled cells, or its refusal.

    ``columns`` holds each kind of view's full column list once; a cell absent from a row is
    empty in that view.
    """
    out: dict[str, Any] = {}
    columns: dict[str, list[str]] = {}

    def load(key: Sequence[Any]) -> Any:
        population, view, metric, complete, breakout = key
        loaded = load_explore(
            experiment,
            snapshot=snapshot,
            metric=metric,
            view=view,
            completed_windows_only=complete,
            breakout=breakout,
            population=population,
        )
        columns.setdefault(type(loaded).__name__, frame(loaded).columns)
        return filled(loaded)

    for key in snapshot.explore:
        if key[1] in VIEWS and keep(key):
            out[explore_key(key)] = attempt(lambda: load(key))  # noqa: B023
    return {"columns": columns, "views": out}


def sections_record(snapshot: Any, *, populations: Sequence[str | None] = (None,)) -> Any:
    """The standalone section renderers, as text."""
    out: dict[str, Any] = {
        "health": attempt(lambda: section(snapshot, render_health(snapshot))),
        "results": attempt(lambda: section(snapshot, render_results(snapshot))),
        "details": attempt(lambda: section(snapshot, render_details(snapshot))),
    }
    for population in populations:
        label = population or "default"
        out[f"header:{label}"] = attempt(
            lambda p=population: section(snapshot, render_header(snapshot, population=p))
        )
        for metric in (*snapshot.metrics, *snapshot.exploratory_metrics):
            out[f"metric:{metric.name}:{label}"] = attempt(
                lambda m=metric.name, p=population: section(
                    snapshot, render_metric_details(snapshot, metric=m, population=p)
                )
            )
    return out


def downloads_record(snapshot: Any) -> Any:
    """The two CSV downloads: the readout, and group data for all metrics and for each one."""
    return {
        "readout": attempt(lambda: csv_rows(readout_csv(snapshot))),
        "group_data": attempt(lambda: csv_rows(group_data_csv(snapshot), snapshot)),
        **{
            f"group_data:{metric.name}": attempt(
                lambda m=metric.name: csv_rows(group_data_csv(snapshot, metric=m), snapshot)
            )
            for metric in snapshot.metrics
        },
    }


# --------------------------------------------------------------------------------------
# Warehouses: definitions written as a file and bound to an in-memory database
# --------------------------------------------------------------------------------------


@contextlib.contextmanager
def bound(
    definitions: Mapping[str, Any] | str,
    tables: Mapping[str, Any],
    name: str,
    **options: Any,
) -> Iterator[tuple[Any, Any, Any]]:
    """Bind one experiment of ``definitions`` over ``tables``; closes reader and database."""
    con = ibis.duckdb.connect(threads=1)
    try:
        for table, rows in tables.items():
            con.create_table(table, rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows))
        with TemporaryDirectory() as directory:
            text = definitions if isinstance(definitions, str) else json.dumps(definitions)
            Path(directory, "definitions.yaml").write_text(text)
            experiment, reader = from_definitions(directory, con, experiment_name=name, **options)
            try:
                yield experiment, reader, con
            finally:
                reader.close()
    finally:
        con.disconnect()


# The coded warnings each preparation emitted, kept with the snapshot itself. The snapshot is
# held alongside them so its id cannot be reused by another object while the entry lives, and
# a lookup answers only for that same object. A snapshot is often prepared once and read by
# several calls, so its warnings are saved with it, not with the first call.
_WARNED: dict[int, tuple[Any, list[list[str]]]] = {}


def coded(caught: Sequence[Any]) -> list[list[str]]:
    """The (class, code) of each warning from today's package, as ``_record`` saves them."""
    found = {
        (type(item.message).__name__, str(getattr(item.message, "code", "")))
        for item in caught
        if type(item.message).__module__.startswith("increment")
    }
    return [list(item) for item in sorted(found)]


def keep_warnings(snapshot: Any, caught: Sequence[Any]) -> None:
    _WARNED[id(snapshot)] = (snapshot, coded(caught))


def warned(snapshot: Any) -> list[list[str]]:
    """The warnings recorded for this snapshot; a snapshot never recorded is an error."""
    entry = _WARNED.get(id(snapshot))
    if entry is None or entry[0] is not snapshot:
        raise LookupError("snapshot was not prepared through a recording path")
    return entry[1]


def prepare(experiment: Any, reader: Any, configuration: Any, **options: Any) -> Any:
    """``prepare_dashboard`` with its coded warnings kept beside the snapshot."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        snapshot = prepare_dashboard(experiment, reader, config=configuration, **options)
    keep_warnings(snapshot, caught)
    return snapshot


def prepared(
    definitions: Mapping[str, Any] | str,
    tables: Mapping[str, Any],
    name: str,
    config: Any,
    *,
    before: Callable[[Any, Any, Any], Any] | None = None,
    **options: Any,
) -> tuple[Any, Any]:
    """The experiment and its prepared snapshot; the source is closed before returning."""
    with bound(definitions, tables, name, **options) as (experiment, reader, con):
        if before is not None:
            before(experiment, reader, con)
        return experiment, prepare(experiment, reader, config)


EVEN = {"control": 1, "treatment": 1}


def config(allocation: Mapping[str, float] = EVEN, **options: Any) -> Any:
    return DashboardConfig(expected_allocation=allocation, **options)


# The guide's example, as written there.
GUIDE_DEFINITIONS = """\
dialect: duckdb
fact_sources:
  - name: demo_events
    sql: SELECT * FROM demo_events
    timestamp_column: ts
    entities: [user_id]
    facts:
      - {name: page_view, column: null}
      - {name: purchase, column: revenue}
exposures:
  - {name: enrolled, fact: page_view}
metrics:
  - {name: revenue, type: mean, entity: user_id, fact: purchase, aggregation: sum, window_days: 1}
experiments:
  - name: demo
    exposure: enrolled
    unit: user_id
    start: 2025-01-01
    end: 2025-01-01
    observation_end: 2025-01-02
    control_group: control
    allocation: {control: 1, treatment: 1}
    plan: {primary: revenue}
"""


def guide_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for i in range(40):
        for event in ["page_view", "purchase"]:
            rows.append(
                {
                    "user_id": f"u{i}",
                    "group_id": "control" if i < 20 else "treatment",
                    "experiment_id": "demo",
                    "ts": dt.datetime(2025, 1, 1, 12, 1 if event == "purchase" else 0),
                    "event": event,
                    "revenue": float(1 + i % 5 + (i >= 20)) if event == "purchase" else None,
                }
            )
    rows.append(
        {
            "user_id": "background",
            "group_id": None,
            "experiment_id": None,
            "ts": dt.datetime(2025, 1, 3, 12),
            "event": "purchase",
            "revenue": 1.0,
        }
    )
    return rows


@functools.cache
def guide() -> tuple[Any, Any]:
    return prepared(
        GUIDE_DEFINITIONS,
        {"demo_events": guide_rows()},
        "demo",
        config(source_label="Synthetic example", metric_units={"revenue": "USD"}),
    )


# The shop: one event table of 240 users serving several experiments.
DAY = dt.timedelta(days=1)
SHOP_START = dt.datetime(2025, 1, 1)
CHECKOUT_PAGE = [{"property": "page", "op": "equals", "values": ["/checkout"]}]
USER = {"entity": "user_id", "preferred_direction": "increase"}
SHOP_METRICS: dict[str, dict[str, Any]] = {
    "conversion": {
        **USER,
        "type": "conversion",
        "fact": "purchase",
        "window_days": 2,
        "description": "Purchased within two days",
    },
    "revenue": {**USER, "type": "mean", "fact": "purchase", "aggregation": "sum", "window_days": 2},
    "order_value": {
        **USER,
        "type": "ratio",
        "numerator": {"fact": "purchase", "aggregation": "sum", "window_days": 2},
        "denominator": {"fact": "purchase", "aggregation": "count", "window_days": 2},
    },
    "returned": {**USER, "type": "retention", "fact": "visit", "threshold_days": [1, 3]},
    "latency": {
        **USER,
        "type": "ratio",
        "preferred_direction": "decrease",
        "description": "Mean checkout page load (lower is better)",
        "numerator": {
            "fact": "page_load",
            "aggregation": "sum",
            "window_days": 2,
            "filters": CHECKOUT_PAGE,
        },
        "denominator": {
            "fact": "page_load",
            "aggregation": "count",
            "window_days": 2,
            "filters": CHECKOUT_PAGE,
        },
    },
    "orders": {
        **USER,
        "type": "mean",
        "fact": "purchase",
        "aggregation": "count",
        "window_days": 2,
    },
    "median_revenue": {
        **USER,
        "type": "quantile",
        "fact": "purchase",
        "aggregation": "sum",
        "quantile": 0.5,
        "window_days": 2,
    },
    "page_loads": {
        **USER,
        "type": "mean",
        "fact": "page_load",
        "aggregation": "count",
        "window_days": None,
    },
    "total_revenue": {
        "preferred_direction": "increase",
        "type": "total",
        "fact": "purchase",
        "aggregation": "sum",
    },
}
SHOP_WINDOW = {
    "unit": "user_id",
    "start": "2025-01-01",
    "end": "2025-01-03",
    "observation_end": "2025-01-06",
}
SHOP_CUTOFF = dt.datetime(2025, 1, 7, tzinfo=dt.UTC)
SHOP_ARMS = {
    "control_group": "control",
    "allocation": {"control": 0.5, "treatment": 0.5},
    "allocation_scheme": "independent",
}
COUNTRY = {"property": "country", "source": "events"}
PLAN = {"property": "plan", "source": "events"}


def quarters(value: float) -> float:
    """A positive amount in quarters, so that sums of it and of its square are exact in any order.

    Today's warehouse sums follow the order its engine visits rows in, which changes from run to
    run; amounts in cents would differ in their last digits between two runs.
    """
    return max(1, round(value * 4)) / 4


def shop_rows(users: int = 240, seed: int = 20261225) -> list[dict[str, Any]]:
    """Seeded events: exposures for each shop experiment, then purchases, visits and page loads."""
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    for index in range(users):
        user = f"u{index:03d}"
        static = {
            "user_id": user,
            "country": rng.choices(["US", "CA"], [3, 2])[0],
            "plan": rng.choices(["free", "pro"], [3, 1])[0],
        }

        def add(
            ts: dt.datetime,
            event: str,
            value: float | None = None,
            *,
            experiment: str | None = None,
            group: str | None = None,
            page: str | None = None,
            static: dict[str, Any] = static,
        ) -> None:
            rows.append(
                {
                    **static,
                    "group_id": group,
                    "experiment_id": experiment,
                    "ts": ts,
                    "event": event,
                    "value": value,
                    "page": page,
                }
            )

        treated = rng.random() < 0.5
        arm = "treatment" if treated else "control"
        start = SHOP_START + dt.timedelta(days=rng.randrange(3), hours=rng.randrange(1, 20))
        for experiment in ("checkout", "plain", "kinds", "priced"):
            add(start, "enroll", experiment=experiment, group=arm)
        add(start, "enroll", experiment="renamed", group="candidate" if index % 4 else "baseline")
        add(start, "enroll", experiment="three_arm", group=("control", "a", "b")[index % 3])
        add(start, "assign", experiment="express", group=arm)
        if rng.random() < 0.6:
            add(
                start + dt.timedelta(hours=rng.randrange(1, 30)),
                "reach",
                experiment="express",
                group=arm,
            )
        if rng.random() < (0.55 if treated else 0.35):
            for _ in range(rng.choice([1, 1, 2])):
                add(
                    start + dt.timedelta(hours=rng.randrange(1, 40)),
                    "purchase",
                    quarters(rng.lognormvariate(3.0, 0.6) * (1.1 if treated else 1.0)),
                )
        for day in (1, 2, 3):
            if rng.random() < 0.4:
                add(start + day * DAY + dt.timedelta(minutes=5), "visit")
        for _ in range(rng.randrange(1, 4)):
            add(
                start + dt.timedelta(hours=rng.randrange(1, 40)),
                "page_load",
                float(rng.randrange(200, 900) - (40 if treated else 0)),
                page=rng.choice(["/checkout", "/checkout", "/home"]),
            )
    # Later events of every fact show the feeds were loaded through the observation end.
    for event in ("purchase", "visit", "page_load", "enroll", "assign", "reach"):
        rows.append(
            {
                "user_id": "background",
                "country": "US",
                "plan": "free",
                "group_id": None,
                "experiment_id": None,
                "ts": dt.datetime(2025, 1, 12, 12),
                "event": event,
                "value": 1.0,
                "page": "/home",
            }
        )
    return rows


def plan_metrics(plan: Mapping[str, Any]) -> list[str]:
    """The metric names a plan declares, in role order."""
    primary = plan.get("primary", ())
    entries = [
        *([primary] if isinstance(primary, (str, Mapping)) else primary),
        *plan.get("secondaries", ()),
        *plan.get("guardrails", ()),
    ]
    return [entry if isinstance(entry, str) else entry["metric"] for entry in entries]


def shop_definitions(
    *experiments: Mapping[str, Any], offer: Sequence[str] = (), **changed: Any
) -> dict[str, Any]:
    """The shop's saved definitions: the experiments, their metrics and those in ``offer``.

    Every saved metric an experiment does not declare is offered to its dashboard and read
    with it, so only the named ones are saved.
    """
    names = dict.fromkeys(
        [*(name for item in experiments for name in plan_metrics(item["plan"])), *offer]
    )
    return {
        "dialect": "duckdb",
        "fact_sources": [
            {
                "name": "events",
                "sql": "SELECT * FROM events",
                "timestamp_column": "ts",
                "entities": ["user_id"],
                "facts": [
                    {"name": "enroll", "column": None},
                    {"name": "assign", "column": None},
                    {"name": "reach", "column": None},
                    {"name": "purchase", "column": "value"},
                    {"name": "visit", "column": None},
                    {"name": "page_load", "column": "value"},
                ],
                "properties": [
                    {"name": "country", "column": "country", "dtype": "string", "as_of": "static"},
                    {"name": "plan", "column": "plan", "dtype": "string", "as_of": "static"},
                    {"name": "page", "column": "page", "dtype": "string", "as_of": "event_time"},
                ],
            }
        ],
        "exposures": [
            {"name": "enrolled", "fact": "enroll"},
            {"name": "assigned", "fact": "assign"},
            {"name": "reached", "fact": "reach"},
        ],
        "metrics": [{"name": name, **SHOP_METRICS[name]} for name in names],
        "experiments": list(experiments),
        **changed,
    }


def shop_experiment(name: str, plan: Mapping[str, Any], **declared: Any) -> dict[str, Any]:
    return {
        **SHOP_WINDOW,
        **SHOP_ARMS,
        "name": name,
        "exposure": "enrolled",
        "plan": dict(plan),
        **declared,
    }


CHECKOUT = shop_experiment(
    "checkout",
    {
        "view_multiplicity": {"correction": "bonferroni"},
        "primary": "conversion",
        "secondaries": ["revenue", "order_value"],
        "guardrails": [
            {"metric": "returned", "margin": 0.02},
            {"metric": "latency", "margin": 0.05},
        ],
    },
    description="A one-page checkout raises conversion.",
    breakouts=[COUNTRY, PLAN],
)
EXPRESS = shop_experiment(
    "express",
    {"primary": "conversion", "secondaries": ["revenue"]},
    exposure="assigned",
    trigger="reached",
    breakouts=[COUNTRY],
)
PLAIN = shop_experiment("plain", {"primary": "revenue"})


def shop(
    experiment: Mapping[str, Any],
    configuration: Any = None,
    *,
    offer: Sequence[str] = (),
    **options: Any,
) -> tuple[Any, Any]:
    """Prepare one shop experiment; ``offer`` names saved metrics it does not declare."""
    return prepared(
        shop_definitions(experiment, offer=offer),
        {"events": shop_rows()},
        experiment["name"],
        config() if configuration is None else configuration,
        **options,
    )


@functools.cache
def checkout() -> tuple[Any, Any]:
    return shop(
        CHECKOUT,
        config(
            title="Checkout redesign",
            source_label="Seeded shop",
            provenance={"Seed": "20261225", "Definitions": "shop"},
            metric_units={
                "revenue": "USD",
                "order_value": "USD",
                "latency": "ms",
                "orders": "count",
            },
            exploratory_metrics=("orders",),
        ),
        offer=("orders", "median_revenue", "total_revenue"),
    )


def cutoff_evidence() -> Any:
    """The event-time cutoff a triggered population is read up to."""
    return SourceSnapshotEvidence(observation_cutoff_ts=SHOP_CUTOFF)


@functools.cache
def express() -> tuple[Any, Any]:
    return shop(
        EXPRESS,
        config(metric_units={"revenue": "USD"}),
        source_snapshot_evidence=cutoff_evidence(),
    )


@functools.cache
def plain() -> tuple[Any, Any]:
    return shop(PLAIN)


# The lab: a small roster with outcomes given unit by unit, for directed data.
LAB_START = dt.datetime(2025, 3, 3)
UNIT = {"entity": "unit_id", "preferred_direction": "increase"}
LAB_METRICS: dict[str, dict[str, Any]] = {
    "spend": {**UNIT, "type": "mean", "fact": "purchase", "aggregation": "sum", "window_days": 2},
    "bought": {**UNIT, "type": "conversion", "fact": "purchase", "window_days": 2},
    "came_back": {**UNIT, "type": "retention", "fact": "visit", "threshold_days": [1, 2]},
    "spend_per_session": {
        **UNIT,
        "type": "ratio",
        "numerator": {"fact": "purchase", "aggregation": "sum", "window_days": 2},
        "denominator": {"fact": "session", "aggregation": "sum", "window_days": 2},
    },
    "typical_spend": {
        **UNIT,
        "type": "quantile",
        "fact": "purchase",
        "aggregation": "sum",
        "quantile": 0.5,
        "window_days": 2,
    },
    "errors": {
        **UNIT,
        "preferred_direction": "decrease",
        "type": "mean",
        "fact": "error",
        "aggregation": "sum",
        "window_days": 2,
    },
    "sessions": {**UNIT, "type": "mean", "fact": "session", "aggregation": "sum", "window_days": 2},
}
LAB_FACTS = ("purchase", "visit", "session", "error")


def lab_rows(
    arms: Mapping[str, Sequence[Any]],
    *,
    enrolled_over: int = 2,
    segments: Sequence[str] = ("north", "south"),
    order: Callable[[list[dict[str, Any]]], list[dict[str, Any]]] = lambda rows: rows,
) -> dict[str, list[dict[str, Any]]]:
    """Roster and events for units whose outcomes are given per arm, one entry per unit.

    An entry is a purchase value (``None`` for no purchase) or a mapping of fact name to value;
    ``"day"`` in a mapping moves the unit's enrollment day. Every unit not told otherwise has one
    session and no visit or error.
    """
    enrolled, events = [], []
    for arm, entries in arms.items():
        for index, entry in enumerate(entries):
            given = dict(entry) if isinstance(entry, Mapping) else {"purchase": entry}
            unit = f"{arm}-{index:03d}"
            start = LAB_START + dt.timedelta(days=given.pop("day", index % enrolled_over), hours=9)
            segment = given.pop("segment", segments[index % len(segments)])
            enrolled.append({"unit_id": unit, "group_id": arm, "ts": start, "segment": segment})
            given.setdefault("session", 1.0)
            for fact, value in given.items():
                if value is not None:
                    events.append(
                        {
                            "unit_id": unit,
                            "event": fact,
                            "value": value,
                            "ts": start + dt.timedelta(hours=30 if fact == "visit" else 6),
                            "segment": segment,
                        }
                    )
    for fact in LAB_FACTS:  # each feed is loaded well past the windows
        events.append(
            {
                "unit_id": "nobody",
                "event": fact,
                "value": 1.0,
                "ts": LAB_START + 20 * DAY,
                "segment": segments[0],
            }
        )
    return {"enrolled": enrolled, "events": order(events)}


def lab_definitions(
    plan: Mapping[str, Any],
    *,
    name: str = "lab",
    offer: Sequence[str] = (),
    metrics: Mapping[str, Mapping[str, Any]] | None = None,
    facts: Mapping[str, Any] | None = None,
    **declared: Any,
) -> dict[str, Any]:
    """Saved definitions for one lab experiment; ``metrics`` changes or adds metric settings."""
    saved = {**LAB_METRICS, **(metrics or {})}
    names = dict.fromkeys([*plan_metrics(plan), *offer])
    arms = declared.pop("arms", ("control", "treatment"))
    return {
        "dialect": "duckdb",
        "fact_sources": [
            {
                "name": "events",
                "sql": "SELECT * FROM events",
                "timestamp_column": "ts",
                "entities": ["unit_id"],
                "facts": [
                    {"name": fact, "column": "value", **(facts or {}).get(fact, {})}
                    for fact in LAB_FACTS
                ],
                "properties": [
                    {"name": "segment", "column": "segment", "dtype": "string", "as_of": "static"}
                ],
            }
        ],
        "exposures": [{"name": "rostered", "sql": "SELECT unit_id, ts, group_id FROM enrolled"}],
        "metrics": [{"name": metric, **saved[metric]} for metric in names],
        "experiments": [
            {
                "name": name,
                "exposure": "rostered",
                "unit": "unit_id",
                "start": "2025-03-03",
                "end": "2025-03-04",
                "observation_end": "2025-03-08",
                "control_group": arms[0],
                "allocation": {arm: 1 / len(arms) for arm in arms},
                "allocation_scheme": "independent",
                "plan": dict(plan),
                **declared,
            }
        ],
    }


def spread(n: int, low: float, high: float, *, none_every: int = 0) -> list[float | None]:
    """``n`` evenly spaced purchase values; every ``none_every``-th unit buys nothing."""
    values: list[float | None] = [
        quarters(low + (high - low) * i / max(n - 1, 1)) for i in range(n)
    ]
    if none_every:
        values[::none_every] = [None] * len(values[::none_every])
    return values


def lab(
    plan: Mapping[str, Any],
    units: Mapping[str, Sequence[Any]],
    configuration: Any = None,
    *,
    rows: Mapping[str, Any] | None = None,
    options: Mapping[str, Any] | None = None,
    before: Callable[[Any, Any, Any], Any] | None = None,
    **declared: Any,
) -> tuple[Any, Any]:
    """Prepare one lab experiment over the given per-unit outcomes."""
    names = tuple(declared.get("arms", ("control", "treatment")))
    return prepared(
        lab_definitions(plan, **declared),
        lab_rows(units, **(rows or {})),
        declared.get("name", "lab"),
        config(dict.fromkeys(names, 1)) if configuration is None else configuration,
        before=before,
        **(options or {}),
    )


TWENTY = {"control": spread(20, 2.0, 21.0, none_every=4), "treatment": spread(20, 4.0, 27.0)}
EVERYONE_BUYS = {"control": spread(24, 2.0, 21.0), "treatment": spread(24, 4.0, 27.0)}


def summary(experiment: Any, snapshot: Any) -> dict[str, Any]:
    """A small dashboard whole: prepared data, loaded views, the page, sections and downloads.

    The page's per-result evidence for Explore views is saved as digests; ``doc.guide_dashboard``
    saves one page with all of it.
    """
    return {
        "snapshot": attempt(lambda: snapshot_record(snapshot)),
        "explore": attempt(lambda: explore_record(experiment, snapshot)),
        "page": attempt(lambda: page_record(experiment, snapshot, whole=False)),
        "sections": sections_record(snapshot),
        "downloads": downloads_record(snapshot),
    }


def brief(experiment: Any, snapshot: Any) -> dict[str, Any]:
    """What a variant changes: the prepared data, the page without Explore evidence, downloads."""
    return {
        "snapshot": attempt(lambda: snapshot_record(snapshot)),
        "page": attempt(lambda: page_record(experiment, snapshot, whole=False)),
        "readout_csv": attempt(lambda: csv_rows(readout_csv(snapshot))),
    }


def facts(experiment: Any, snapshot: Any) -> dict[str, Any]:
    """The headline of a variant: its rows and allocation, and the sections that print them."""
    return {
        "prepare_warnings": warned(snapshot),
        "readout_rows": readout_rows(snapshot),
        "allocation": snapshot.allocation,
        "allocation_refusal": _refusal(snapshot.allocation_refusal),
        "group_data": groups(snapshot),
        "header": attempt(lambda: section(snapshot, render_header(snapshot))),
        "results": attempt(lambda: section(snapshot, render_results(snapshot))),
        "health": attempt(lambda: section(snapshot, render_health(snapshot))),
    }


def refusal(error: BaseException) -> dict[str, Any]:
    """A recorded error; the temporary directory a definitions error names is left out."""

    def scrub(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: scrub(item) for key, item in value.items()}
        if isinstance(value, list):
            return [scrub(item) for item in value]
        if isinstance(value, str):
            return re.sub(rf"{re.escape(gettempdir())}/[^/\s]+", "<definitions>", value)
        return value

    return {"$raised": scrub(raised(error))}


def tried(build: Callable[[], tuple[Any, Any]], read: Callable[[Any, Any], Any] = brief) -> Any:
    """Prepare and read; a refused binding or preparation is recorded as ``prepare``."""
    try:
        experiment, snapshot = build()
    except Exception as error:
        return {"prepare": refusal(error)}
    return read(experiment, snapshot)


def explore_sections(experiment: Any, snapshot: Any, keys: Sequence[Sequence[Any]]) -> Any:
    """``render_explore`` for the given captured views, as text."""

    def one(key: Sequence[Any]) -> Any:
        population, view, metric, complete, breakout = key
        data = load_explore(
            experiment,
            snapshot=snapshot,
            metric=metric,
            view=view,
            completed_windows_only=complete,
            breakout=breakout,
            population=population,
        )
        return section(
            snapshot,
            render_explore(
                snapshot, data, metric=metric, view=view, completed_windows_only=complete
            ),
        )

    return {explore_key(key): attempt(lambda k=key: one(k)) for key in keys}


def theme_tokens(styles: Any) -> dict[str, Any]:
    """The custom properties a theme sets for light and dark; the packaged stylesheet is left out."""
    text = getattr(styles, "text", styles)
    head = text.split("<style>", 1)[-1].split("\n", 1)[0]
    light, _, dark = head.partition("@media not print")

    def declared(block: str) -> dict[str, str]:
        body = block[block.index("{") + 1 :] if "{" in block else block
        pairs = (item.split(":", 1) for item in body.replace("}", ";").split(";") if ":" in item)
        return {name.strip(): value.strip() for name, value in pairs}

    return {"light": declared(light), "dark": declared(dark[dark.rindex("{") :] if dark else "")}


# --------------------------------------------------------------------------------------
# The guide and the reference page, as written there
# --------------------------------------------------------------------------------------

TEMPORAL = (
    ("cumulative_lift", False),
    ("cumulative_lift", True),
    ("cumulative_values", False),
    ("cumulative_values", True),
    ("daily_values", False),
)


def temporal_keys(
    population: str, metric: str | None, breakout: tuple[str | None, str] | None = None
) -> list[tuple[Any, ...]]:
    return [(population, view, metric, complete, breakout) for view, complete in TEMPORAL]


@call("doc.guide_prepare", "Guide 1: prepare the synthetic example; the snapshot and its views")
def _() -> Any:
    experiment, snapshot = guide()
    return {
        "snapshot": snapshot_record(snapshot),
        "explore": explore_record(experiment, snapshot),
        "columns": frame(snapshot.readout_collection).columns,
    }


@call("doc.guide_dashboard", "Guide 2: render_dashboard on the snapshot; the page tab by tab")
def _() -> Any:
    experiment, snapshot = guide()
    widget = render_dashboard(experiment, snapshot=snapshot).widget
    shown = _tabs(page_payload(widget.document), scrubber(snapshot), whole=True)
    return {
        "page": shown,
        "selected": widget.exploratory_metrics,
        "status": widget.status,
        "export_same": flatten(norm(shown)) == flatten(norm(page_record(experiment, snapshot))),
    }


@call("doc.guide_sections", "Reference: each renderer function on the guide's snapshot")
def _() -> Any:
    experiment, snapshot = guide()
    return {
        **sections_record(snapshot, populations=(None, "assigned")),
        "explore": explore_sections(
            experiment,
            snapshot,
            [*temporal_keys("assigned", None), *temporal_keys("assigned", "revenue")],
        ),
        "segments": attempt(
            lambda: section(
                snapshot,
                render_explore(
                    snapshot,
                    load_explore(experiment, snapshot=snapshot, metric=None, view="segments"),
                    metric=None,
                    view="segments",
                ),
            )
        ),
        "styles": theme_tokens(dashboard_styles()),
        "styles_default_same": dashboard_styles().text == dashboard_styles(theme=MIDNIGHT).text,
    }


@call("doc.guide_export", "Guide 5: the readout CSV and the group-data CSVs of the snapshot")
def _() -> Any:
    _, snapshot = guide()
    return downloads_record(snapshot)


def editorial() -> Any:
    """The reference page's theme example."""
    replace = dataclasses.replace
    return replace(
        MIDNIGHT,
        name="Editorial",
        light=replace(MIDNIGHT.light, accent="#9b4d18", canvas="#fff7ed"),
        dark=replace(MIDNIGHT.dark, accent="#ffb66b", canvas="#152923"),
        typography=replace(MIDNIGHT.typography, heading_font="Arial, sans-serif"),
        layout=replace(MIDNIGHT.layout, page_padding=28, radius=10),
        charts=replace(MIDNIGHT.charts, forest_width=333),
        printing=replace(MIDNIGHT.printing, min_font_size_pt=9),
    )


@call("doc.theme_preset", "Reference: the Editorial theme replaces categories of MIDNIGHT")
def _() -> Any:
    theme = editorial()
    configuration = config(theme=theme)
    experiment, snapshot = prepared(
        GUIDE_DEFINITIONS, {"demo_events": guide_rows()}, "demo", configuration
    )
    page = dashboard_html(experiment, snapshot=snapshot)
    _, plain_snapshot = guide()
    return {
        "theme": theme,
        "midnight": MIDNIGHT,
        "midnight_unchanged": MIDNIGHT == DashboardTheme(),
        "config_theme": configuration.theme.name,
        "styles": theme_tokens(dashboard_styles(theme=theme)),
        "page_theme": page_payload(page)["theme"],
        "page_tokens": theme_tokens(
            page[page.index(":root{--inc-dashboard-theme") :].split("</style>", 1)[0]
        ),
        "rows_same_as_default": norm(snapshot.readout_rows) == norm(plain_snapshot.readout_rows),
    }


# --------------------------------------------------------------------------------------
# One rich fixed-horizon experiment: every role, two breakouts, offered and added metrics
# --------------------------------------------------------------------------------------


@call("rich.snapshot", "Five metrics in three roles, two breakouts, three offered metrics: data")
def _() -> Any:
    _, snapshot = checkout()
    return snapshot_record(snapshot)


@call("rich.explore", "Every captured view of the rich experiment: whole, by country, by plan")
def _() -> Any:
    experiment, snapshot = checkout()
    return explore_record(experiment, snapshot)


@call("rich.page", "The exported page of the rich experiment; Explore evidence as digests")
def _() -> Any:
    experiment, snapshot = checkout()
    return page_record(experiment, snapshot, whole=False)


@call("rich.sections", "Section renderers on the rich experiment, with breakout and segment views")
def _() -> Any:
    experiment, snapshot = checkout()
    country, plan = ("events", "country"), ("events", "plan")
    return {
        **sections_record(snapshot),
        "explore": explore_sections(
            experiment,
            snapshot,
            [
                *temporal_keys("assigned", None),
                *temporal_keys("assigned", "latency"),
                *temporal_keys("assigned", "conversion", country),
                *temporal_keys("assigned", "returned", plan),
                *temporal_keys("assigned", "orders"),
                ("assigned", "daily_values", "median_revenue", False, None),
                ("assigned", "segments", None, False, country),
                ("assigned", "segments", "revenue", False, plan),
                ("assigned", "segments", "orders", False, country),
                ("assigned", "segments", "median_revenue", False, country),
            ],
        ),
    }


@call("rich.downloads", "CSV downloads of the rich experiment: readout, all groups, each metric")
def _() -> Any:
    _, snapshot = checkout()
    return downloads_record(snapshot)


# --------------------------------------------------------------------------------------
# Populations: a declared trigger captures assigned and triggered together
# --------------------------------------------------------------------------------------

POPULATIONS = (None, "assigned", "triggered")


@call("population.snapshot", "Declared trigger: both populations' estimates, groups, allocation")
def _() -> Any:
    _, snapshot = express()
    return snapshot_record(snapshot)


@call("population.explore", "Declared trigger: every captured view of both populations")
def _() -> Any:
    experiment, snapshot = express()
    return explore_record(experiment, snapshot)


@call("population.page", "Declared trigger: the page opens on Triggered and embeds Assigned")
def _() -> Any:
    experiment, snapshot = express()
    return page_record(experiment, snapshot, whole=False)


@call("population.sections", "Declared trigger: header and metric details for each population")
def _() -> Any:
    experiment, snapshot = express()
    country = ("events", "country")
    return {
        **sections_record(snapshot, populations=POPULATIONS),
        "explore": explore_sections(
            experiment,
            snapshot,
            [
                *temporal_keys("triggered", None),
                *temporal_keys("assigned", "conversion"),
                ("triggered", "daily_values", "revenue", False, country),
                ("triggered", "segments", None, False, country),
                ("assigned", "segments", "conversion", False, country),
            ],
        ),
    }


@call("population.downloads", "Declared trigger: downloads carry both populations' group rows")
def _() -> Any:
    _, snapshot = express()
    return downloads_record(snapshot)


@call("population.needs_cutoff", "Declared trigger without an event-time cutoff is refused")
def _() -> Any:
    return tried(lambda: shop(EXPRESS))


@call("population.not_captured", "Asking a no-trigger snapshot for Triggered is refused per call")
def _() -> Any:
    experiment, snapshot = plain()
    return {
        "header": attempt(lambda: render_header(snapshot, population="triggered")),
        "metric": attempt(
            lambda: render_metric_details(snapshot, metric="revenue", population="triggered")
        ),
        "explore": attempt(
            lambda: load_explore(
                experiment,
                snapshot=snapshot,
                metric=None,
                view="daily_values",
                population="triggered",
            )
        ),
        "header_assigned": attempt(
            lambda: section(snapshot, render_header(snapshot, population="assigned"))
        ),
        "header_unknown": attempt(lambda: render_header(snapshot, population="everyone")),
    }


# --------------------------------------------------------------------------------------
# Each metric kind as the primary metric, read whole
# --------------------------------------------------------------------------------------


def mixed(n: int = 24) -> dict[str, list[dict[str, Any]]]:
    """Units with purchases, visits, sessions and errors that differ by arm."""

    def unit(index: int, *, treated: bool) -> dict[str, Any]:
        buys = index % (5 if treated else 3) != 0
        return {
            "purchase": round(4.0 + (index * 7) % 11 + (2.5 if treated else 0.0), 2)
            if buys
            else None,
            "visit": 1.0 if index % (2 if treated else 3) == 0 else None,
            "session": 1.0 + index % 4,
            "error": float((index + (0 if treated else 1)) % 3),
        }

    return {
        "control": [unit(index, treated=False) for index in range(n)],
        "treatment": [unit(index, treated=True) for index in range(n)],
    }


for _name, _metric in (
    ("mean", "spend"),
    ("conversion", "bought"),
    ("retention", "came_back"),
    ("ratio", "spend_per_session"),
    ("quantile", "typical_spend"),
):

    @call(f"kind.{_name}", f"A {_name} primary read whole: data, views, page, sections, downloads")
    def _(metric: str = _metric) -> Any:
        units = mixed() if metric != "typical_spend" else EVERYONE_BUYS
        return tried(lambda: lab({"primary": metric}, units), summary)


# --------------------------------------------------------------------------------------
# Roles and plan settings the readout shows
# --------------------------------------------------------------------------------------


def steady(n: int = 30) -> dict[str, list[dict[str, Any]]]:
    """Arms whose sessions barely differ and whose spend rises a little under treatment."""
    return {
        "control": [{"purchase": 5.0 + i % 5, "session": 3.0 + i % 3} for i in range(n)],
        "treatment": [{"purchase": 6.0 + i % 5, "session": 3.0 + (i + 1) % 3} for i in range(n)],
    }


def harmed(n: int = 30) -> dict[str, list[dict[str, Any]]]:
    """Treatment loses sessions and gains errors: both guardrails are wholly adverse."""
    return {
        "control": [
            {"purchase": 5.0 + i % 5, "session": 3.0 + i % 3, "error": 1.0 + i % 2}
            for i in range(n)
        ],
        "treatment": [
            {"purchase": 6.0 + i % 5, "session": 1.0 + i % 2, "error": 3.0 + i % 3}
            for i in range(n)
        ],
    }


@call("role.guardrail_passes", "A relative-margin guardrail whose safety test passes")
def _() -> Any:
    plan = {"primary": "spend", "guardrails": [{"metric": "sessions", "margin": 0.5}]}
    return tried(lambda: lab(plan, steady()))


@call("role.guardrail_margin_edge", "Relative margins on each side of the observed bound")
def _() -> Any:
    def one(margin: float) -> Any:
        plan = {"primary": "spend", "guardrails": [{"metric": "sessions", "margin": margin}]}
        return tried(lambda: lab(plan, steady()), facts)

    return {f"margin={margin}": one(margin) for margin in (0.06, 0.08)}


@call("role.guardrail_adverse", "Adverse guardrails: a decrease metric and an absolute margin")
def _() -> Any:
    plan = {
        "primary": "spend",
        "guardrails": [
            {"metric": "errors", "margin": 0.05},
            {"metric": "sessions", "margin_abs": 0.25},
        ],
    }
    return tried(lambda: lab(plan, harmed()))


@call("role.guardrail_absolute_passes", "An absolute-margin guardrail whose safety test passes")
def _() -> Any:
    plan = {"primary": "spend", "guardrails": [{"metric": "sessions", "margin_abs": 1.0}]}
    return tried(lambda: lab(plan, steady()), facts)


def family_units(n: int = 40) -> dict[str, list[dict[str, Any]]]:
    return {
        "control": [
            {
                "purchase": (5.0 + i % 5) if i % 2 else None,
                "session": 3.0 + i % 3,
                "visit": 1.0 if i % 4 == 0 else None,
            }
            for i in range(n)
        ],
        "treatment": [
            {
                "purchase": (6.0 + i % 5) if i % 5 else None,
                "session": 3.2 + i % 3,
                "visit": 1.0 if i % 2 == 0 else None,
            }
            for i in range(n)
        ],
    }


FAMILY = {"primary": "spend", "secondaries": ["bought", "sessions", "came_back"]}


@call("role.secondaries_family", "Three secondaries as one discovery family at the default q")
def _() -> Any:
    return tried(lambda: lab(FAMILY, family_units()))


@call("role.secondaries_q", "The family at q of 0.01 and 0.99, and q outside (0, 1)")
def _() -> Any:
    return {
        f"q={q}": tried(lambda q=q: lab({**FAMILY, "q": q}, family_units()), facts)
        for q in (0.01, 0.99, 0.0, 1.0)
    }


@call("role.alpha", "Plan alpha from 1e-17 to 0.999: displayed levels; alpha outside (0, 1)")
def _() -> Any:
    return {
        f"alpha={alpha!r}": tried(
            lambda a=alpha: lab({"primary": "spend", "alpha": a}, TWENTY), facts
        )
        for alpha in (0.1, 1 / 60, 1e-9, 1e-17, 0.999, 0.0, 1.0)
    }


@call("role.alternative", "A one-sided primary on its favorable side, and on the other side")
def _() -> Any:
    return {
        side: tried(lambda s=side: lab({"primary": "spend", "alternative": s}, TWENTY))
        for side in ("greater", "less")
    }


@call("role.decrease_primary", "A primary whose favorable direction is a decrease")
def _() -> Any:
    return {
        "two-sided": tried(lambda: lab({"primary": "errors"}, harmed())),
        "less": tried(lambda: lab({"primary": "errors", "alternative": "less"}, harmed()), facts),
    }


@call("role.sensitivity_method", "A conversion with a second method: two rows for one metric")
def _() -> Any:
    plan = {
        "primary": {
            "metric": "bought",
            "decision_method": {"name": "unadjusted"},
            "sensitivity_methods": [{"name": "exact", "conversion_inference": "finite_sample"}],
        }
    }
    return tried(lambda: lab(plan, mixed()))


@call("role.prior", "Informative priors on the primary: a log-lift Normal and a relative Normal")
def _() -> Any:
    relative = {
        "type": "relative_lift",
        "distribution": {"type": "normal", "mu": 0.0, "sigma": 0.1},
    }
    return {
        "log_lift": tried(
            lambda: lab(
                {"primary": {"metric": "spend", "prior": {"mu": 0.0, "sigma": 0.1}}}, TWENTY
            )
        ),
        "relative": tried(
            lambda: lab({"primary": {"metric": "spend", "prior": relative}}, TWENTY), facts
        ),
    }


@call("role.winsorized", "A winsorized mean: group data before the transform, views refused")
def _() -> Any:
    capped = {"spend": {**LAB_METRICS["spend"], "winsorization": {"upper_value": 15.0}}}
    return tried(lambda: lab({"primary": "spend"}, TWENTY, metrics=capped), summary)


def with_history(n: int = 24) -> dict[str, list[dict[str, Any]]]:
    """The lab roster with a purchase three days before enrollment for every unit."""
    tables = lab_rows(mixed(n))
    for row in list(tables["enrolled"]):
        index = int(row["unit_id"].rsplit("-", 1)[1])
        tables["events"].append(
            {
                "unit_id": row["unit_id"],
                "event": "purchase",
                "value": 3.0 + (index * 7) % 11,
                "ts": row["ts"] - 3 * DAY,
                "segment": row["segment"],
            }
        )
    return tables


@call("role.cuped", "CUPED as the decision method: adjusted rows, group data before adjustment")
def _() -> Any:
    plan = {
        "primary": {
            "metric": "spend",
            "decision_method": {"name": "cuped", "variance_reduction": "cuped"},
            "sensitivity_methods": [{"name": "unadjusted"}],
        }
    }
    return tried(
        lambda: prepared(lab_definitions(plan, n_pre_periods=7), with_history(), "lab", config())
    )


# --------------------------------------------------------------------------------------
# DashboardConfig: every option
# --------------------------------------------------------------------------------------


@call("option.allocation_normalized", "Weights 1:1, 0.5:0.5 and 50:50 name the same even split")
def _() -> Any:
    out = {}
    for label, weights in (
        ("1:1", {"control": 1, "treatment": 1}),
        ("0.5:0.5", {"control": 0.5, "treatment": 0.5}),
        ("50:50", {"treatment": 50, "control": 50}),
    ):
        out[label] = tried(lambda w=weights: lab({"primary": "spend"}, TWENTY, config(w)), facts)
    return out


def uneven() -> dict[str, list[float | None]]:
    return {"baseline": spread(10, 2, 11), "candidate": spread(30, 3, 14)}


UNEVEN = {"arms": ("baseline", "candidate"), "allocation": {"baseline": 0.25, "candidate": 0.75}}


@call("option.allocation_unequal_renamed", "Renamed arms at 1:3, configured to match")
def _() -> Any:
    return tried(
        lambda: lab(
            {"primary": "spend"}, uneven(), config({"candidate": 3, "baseline": 1}), **UNEVEN
        ),
        summary,
    )


@call("option.allocation_differs_from_design", "Configured 1:1 against a declared and observed 1:3")
def _() -> Any:
    return tried(
        lambda: lab(
            {"primary": "spend"}, uneven(), config({"candidate": 1, "baseline": 1}), **UNEVEN
        )
    )


@call("option.allocation_mismatch", "Observed 10:90 against a declared and configured even split")
def _() -> Any:
    units = {"control": spread(10, 2, 11), "treatment": spread(90, 3, 14)}
    return tried(lambda: lab({"primary": "spend"}, units))


@call(
    "option.allocation_weight_range",
    "Weights at the ends of what is accepted, and outside",
    exact=True,
)
def _() -> Any:
    def made(control: Any, treatment: Any = 1) -> Any:
        return attempt(
            lambda: config({"control": control, "treatment": treatment}).expected_allocation
        )

    return {
        "tiny": made(5e-324),
        "huge": made(1.7976931348623157e308),
        "integer": made(3, 7),
        "zero": made(0),
        "negative": made(-1),
        "infinite": made(float("inf")),
        "nan": made(float("nan")),
        "bool": made(True),
        "text": made("1"),
        "none": made(None),
        "huge_int": made(10**400),
        "prepared_tiny": tried(
            lambda: lab({"primary": "spend"}, TWENTY, config({"control": 5e-324, "treatment": 1})),
            facts,
        ),
        "prepared_both_huge": tried(
            lambda: lab(
                {"primary": "spend"},
                TWENTY,
                config({"control": 1.7976931348623157e308, "treatment": 1.7976931348623157e308}),
            ),
            facts,
        ),
    }


@call("option.labels", "Title, source label and provenance, set and left at their defaults")
def _() -> Any:
    def shown(configuration: Any) -> Any:
        def read(experiment: Any, snapshot: Any) -> Any:
            page = page_record(experiment, snapshot, whole=False)
            return {
                "title": snapshot.title,
                "header": section(snapshot, render_header(snapshot)),
                "details": section(snapshot, render_details(snapshot)),
                "page": {key: page[key] for key in ("title", "meta", "provenance", "description")},
                "report_context": page["report"]["context"],
            }

        return tried(lambda: lab({"primary": "spend"}, TWENTY, configuration), read)

    return {
        "defaults": shown(config()),
        "set": shown(
            config(
                title="Spend test",
                source_label="Lab roster",
                provenance={"Owner": "growth", "Ticket": "", "=cmd": "+1"},
            )
        ),
        "described": tried(
            lambda: lab({"primary": "spend"}, TWENTY, description="Does the nudge raise spend?"),
            lambda experiment, snapshot: {
                "description": snapshot.description,
                "header": section(snapshot, render_header(snapshot)),
            },
        ),
    }


UNITS_PLAN = {
    "primary": "spend",
    "secondaries": ["sessions", "errors", "bought", "spend_per_session"],
}


@call("option.metric_units", "Unit labels: USD, count, a suffix, a percent ratio, a conversion")
def _() -> Any:
    units = {
        "spend": "USD",
        "sessions": "count",
        "errors": "ms",
        "bought": "orders",
        "spend_per_session": "%",
    }

    def read(experiment: Any, snapshot: Any) -> Any:
        return {
            "sections": sections_record(snapshot),
            "group_data": csv_rows(group_data_csv(snapshot), snapshot),
            "explore": explore_sections(
                experiment,
                snapshot,
                [
                    ("assigned", "cumulative_values", None, False, None),
                    *temporal_keys("assigned", "errors"),
                ],
            ),
            "page_metrics": page_record(experiment, snapshot, whole=False)["metrics"],
        }

    return tried(lambda: lab(UNITS_PLAN, mixed(), config(metric_units=units)), read)


@call("option.exploratory_metrics", "Offered metrics shown: none, and all in a chosen order")
def _() -> Any:
    offer = ("bought", "sessions")

    def read(experiment: Any, snapshot: Any) -> Any:
        page = page_record(experiment, snapshot, whole=False)
        return {
            "offered": [metric.name for metric in snapshot.offered_metrics],
            "shown": [metric.name for metric in snapshot.exploratory_metrics],
            "overview": _overview(snapshot.overview),
            "explore_keys": [explore_key(key) for key in snapshot.explore],
            "page_exploratory": page["exploratory"],
            "page_overview": page["overview"],
            "page_metric_keys": [metric["key"] for metric in page["metrics"]],
            "metric_details": {
                metric.name: attempt(
                    lambda m=metric.name: section(
                        snapshot, render_metric_details(snapshot, metric=m)
                    )
                )
                for metric in snapshot.exploratory_metrics
            },
            "units": dict(snapshot.config.metric_units),
        }

    def shown(*names: str, **options: Any) -> Any:
        return tried(
            lambda: lab(
                {"primary": "spend"},
                mixed(),
                config(exploratory_metrics=names, **options),
                offer=offer,
            ),
            read,
        )

    return {
        "none_with_unit_for_unshown": shown(metric_units={"bought": "orders"}),
        "all_reordered": shown("sessions", "bought"),
    }


@call("option.exploratory_explore", "An added metric's own views and details, loaded and rendered")
def _() -> Any:
    def read(experiment: Any, snapshot: Any) -> Any:
        keep = lambda key: key[2] == "sessions"  # noqa: E731
        return {
            "explore": explore_record(experiment, snapshot, keep=keep),
            "sections": explore_sections(
                experiment, snapshot, temporal_keys("assigned", "sessions")
            ),
            "group_csv": attempt(lambda: group_data_csv(snapshot, metric="sessions")),
            "all_group_csv_metrics": sorted(
                {row["metric"] for row in csv_rows(group_data_csv(snapshot))["$rows"]}
            ),
            "readout_csv_metrics": [
                row["metric"] for row in csv_rows(readout_csv(snapshot))["$rows"]
            ],
        }

    return tried(
        lambda: lab(
            {"primary": "spend"},
            mixed(),
            config(exploratory_metrics=("sessions",)),
            offer=("sessions",),
        ),
        read,
    )


# --------------------------------------------------------------------------------------
# Explore: loading captured views
# --------------------------------------------------------------------------------------


@call("explore.backends", "A loaded view as a polars, pandas and pyarrow frame")
def _() -> Any:
    experiment, snapshot = guide()
    out: dict[str, Any] = {}
    for view in ("cumulative_lift", "daily_values", "segments"):
        loaded = load_explore(experiment, snapshot=snapshot, metric=None, view=view)
        for backend in ("polars", "pandas", "pyarrow"):
            out[f"{view}:{backend}"] = attempt(lambda b=backend, d=loaded: d.to_frame(backend=b))
        out[f"{view}:type"] = type(loaded).__name__
    return out


@call("explore.fresh_copies", "Each load returns a fresh collection; changing one changes nothing")
def _() -> Any:
    experiment, snapshot = guide()

    def load() -> Any:
        return load_explore(experiment, snapshot=snapshot, metric="revenue", view="cumulative_lift")

    first = load()
    return {
        "loaded": len(first),
        "clear": attempt(first.clear),
        "append": attempt(lambda: first.append(first[0])),
        "after": len(load()),
        "distinct_objects": load() is not first,
        "snapshot_rows": len(
            snapshot.explore[("assigned", "cumulative_lift", "revenue", False, None)].rows
        ),
    }


@call(
    "explore.refusals", "load_explore and the renderers refuse requests the snapshot cannot serve"
)
def _() -> Any:
    experiment, snapshot = checkout()
    country = ("events", "country")

    def load(**request: Any) -> Any:
        request.setdefault("metric", None)
        request.setdefault("view", "cumulative_lift")
        return attempt(lambda: len(load_explore(experiment, snapshot=snapshot, **request)))

    def rendered(view: str, **request: Any) -> Any:
        data = load_explore(experiment, snapshot=snapshot, metric=None, view="daily_values")
        return attempt(lambda: render_explore(snapshot, data, view=view, **request).text[:0])

    return {
        "unknown_view": load(view="weekly"),
        "view_not_text": load(view=3),
        "overview_view": load(view="overview_whole"),
        "unknown_metric": load(metric="nope"),
        "report_only_metric": load(metric="total_revenue"),
        "offered_unshown_metric": load(metric="median_revenue"),
        "completed_daily": load(view="daily_values", completed_windows_only=True),
        "completed_segments": load(view="segments", completed_windows_only=True, breakout=country),
        "segments_without_choice": load(view="segments"),
        "segments_undeclared": load(view="segments", breakout=("events", "page")),
        "segments_other_source": load(view="segments", breakout=("users", "country")),
        "segments_source_omitted": load(view="segments", breakout=(None, "country")),
        "temporal_undeclared": load(view="daily_values", breakout=("events", "page")),
        "breakout_not_a_pair": load(view="daily_values", breakout="country"),
        "population_not_captured": load(population="triggered"),
        "population_unknown": load(population="everyone"),
        "render_unknown_metric": rendered("daily_values", metric="nope"),
        "render_unknown_view": rendered("weekly", metric=None),
        "metric_details_unknown": attempt(lambda: render_metric_details(snapshot, metric="nope")),
        "metric_details_none": attempt(lambda: render_metric_details(snapshot, metric=None)),
        "group_csv_unknown": attempt(lambda: group_data_csv(snapshot, metric="nope")),
        "group_csv_added": attempt(lambda: len(group_data_csv(snapshot, metric="orders"))),
        "empty_snapshot": attempt(
            lambda: load_explore(
                experiment,
                snapshot=dataclasses.replace(snapshot, explore={}),
                metric=None,
                view="daily_values",
            )
        ),
    }


@call("explore.no_breakouts", "Segments of an experiment that declares no breakouts are empty")
def _() -> Any:
    experiment, snapshot = plain()

    def segments(**request: Any) -> Any:
        return attempt(
            lambda: frame(load_explore(experiment, snapshot=snapshot, view="segments", **request))
        )

    return {
        "breakouts": snapshot.breakouts,
        "all": segments(metric=None),
        "one": segments(metric="revenue"),
        "with_choice": segments(metric=None, breakout=("events", "country")),
        "rendered": attempt(
            lambda: section(
                snapshot,
                render_explore(
                    snapshot,
                    load_explore(experiment, snapshot=snapshot, metric=None, view="segments"),
                    metric=None,
                    view="segments",
                ),
            )
        ),
        "page_scopes": page_record(experiment, snapshot, whole=False)["scopes"],
    }


@call("explore.other_experiment", "A snapshot read with an experiment it was not prepared from")
def _() -> Any:
    experiment, snapshot = lab({"primary": "spend"}, TWENTY)

    def against(definitions: Mapping[str, Any], name: str = "lab") -> Any:
        with bound(definitions, lab_rows(TWENTY), name) as (other, _, _):
            return {
                "load": attempt(
                    lambda: len(
                        load_explore(other, snapshot=snapshot, metric=None, view="daily_values")
                    )
                ),
                "page": attempt(
                    lambda: len(page_payload(dashboard_html(other, snapshot=snapshot)))
                ),
                "widget": attempt(lambda: render_dashboard(other, snapshot=snapshot).widget.status),
            }

    plan = {"primary": "spend"}
    capped = {"spend": {**LAB_METRICS["spend"], "window_days": 3}}
    return {
        "same_definitions_rebound": against(lab_definitions(plan)),
        "description_changed": against(lab_definitions(plan, description="changed")),
        "metric_window_changed": against(lab_definitions(plan, metrics=capped)),
        "plan_changed": against(lab_definitions({**plan, "alpha": 0.1})),
        "undeclared_metric_saved": against(lab_definitions(plan, offer=("bought",))),
        "other_name": against(lab_definitions(plan, name="other"), "other"),
        "not_an_experiment": {
            "load": attempt(
                lambda: load_explore(None, snapshot=snapshot, metric=None, view="daily_values")
            ),
            "page": attempt(lambda: dashboard_html(None, snapshot=snapshot)),
        },
        "frame_experiment": _with_frame(
            lambda other: attempt(
                lambda: load_explore(other, snapshot=snapshot, metric=None, view="daily_values")
            )
        ),
    }


def summary_frame() -> Any:
    return pd.DataFrame(
        {
            "unit": ["c0", "c1", "t0", "t1"],
            "group": ["control", "control", "treatment", "treatment"],
            "revenue": [1.0, 2.0, 3.0, 4.0],
        }
    )


def panel_frame() -> Any:
    rows = summary_frame().to_dict("records")
    return pd.DataFrame(
        [{**row, "date": day} for row in rows for day in ("2025-01-01", "2025-01-02")]
    )


FRAME = {"unit": "unit", "group": "group", "control": "control", "metrics": {"revenue": "mean"}}


def _with_frame(read: Callable[[Any], Any]) -> Any:
    experiment, reader = from_frame(summary_frame(), shape="summary", **FRAME)
    with reader:
        return read(experiment)


# --------------------------------------------------------------------------------------
# State between calls
# --------------------------------------------------------------------------------------


@call("state.added_metrics", "The widget shows, adds, refuses and removes added metrics in turn")
def _() -> Any:
    experiment, snapshot = checkout()
    widget = render_dashboard(experiment, snapshot=snapshot).widget
    scrub = scrubber(snapshot)

    def state() -> dict[str, Any]:
        page = _tabs(page_payload(widget.document), scrub, whole=False)
        return {
            "status": re.sub(r"^.*\((.*)\)$", r"\1", widget.status),
            "selected": list(widget.exploratory_metrics),
            "exploratory": page["exploratory"],
            "metric_keys": [metric["key"] for metric in page["metrics"]],
            "overview": page["overview"],
            "readout_csv": digest(page["readoutCsv"]),
            "results": digest(page["results"]),
        }

    steps: dict[str, Any] = {"0:opened": state()}
    for label, names in (
        ("1:two", ["orders", "median_revenue"]),
        ("2:not_offered", ["orders", "total_revenue"]),
        ("3:repeated", ["orders", "orders"]),
        ("4:same_again", ["orders", "median_revenue"]),
        ("5:none", []),
        ("6:declared", ["conversion"]),
    ):
        widget.exploratory_metrics = names
        steps[label] = state()
    return steps


def sequence_units(n: int = 60) -> dict[str, list[dict[str, Any]]]:
    """Four enrollment days; the arms buy alike on the first day and apart on later days."""
    return {
        "control": [
            {"purchase": 5.0 + i % 4 if i % 5 == 0 else None, "day": i % 4} for i in range(n)
        ],
        "treatment": [
            {
                "purchase": 7.0 + i % 4 if (i % 8 == 0 if i % 4 == 0 else i % 6 != 0) else None,
                "day": i % 4,
            }
            for i in range(n)
        ],
    }


def carried(state: Any) -> dict[str, Any]:
    """What a sequential capture hands to the next one."""
    return {
        "prefix_id": state.prefix_id,
        "parent_id": state.parent_id,
        "ancestors": len(state.ancestors),
        "finalized": state.finalized,
        "reveal_cursor": state.reveal_cursor,
        "frozen": state.frozen,
        "assignment_counts": state.assignment_counts,
        "population": state.population,
        "records": len(state.records),
    }


def looked(experiment: Any, reader: Any) -> dict[str, Any]:
    """One look of a monitored experiment through the dashboard."""
    snapshot = prepare(experiment, reader, config())
    return {
        **facts(experiment, snapshot),
        "explore": {
            explore_key(key): {"rows": len(capture.rows)}
            if capture.refusal is None
            else {"refused": raised(capture.refusal)}
            for key, capture in snapshot.explore.items()
        },
        "lift": attempt(
            lambda: filled(
                load_explore(experiment, snapshot=snapshot, metric=None, view="cumulative_lift")
            )
        ),
        "page": attempt(
            lambda: {
                key: value
                for key, value in page_record(experiment, snapshot, whole=False).items()
                if key
                in ("meta", "primary", "report", "wholeExperiment", "metrics", "healthStatus")
            }
        ),
    }


def monitored(
    plan: Mapping[str, Any],
    days: Sequence[int],
    *,
    freeze: Mapping[int, Sequence[str]] | None = None,
    then: Callable[[Any, Any, Any, Any], Any] | None = None,
) -> Any:
    """Capture finalized prefixes day by day, preparing a dashboard after each capture."""
    definitions = lab_definitions(plan, end="2025-03-06", observation_end="2025-03-10")
    out: dict[str, Any] = {}
    try:
        with bound(definitions, lab_rows(sequence_units()), "lab") as (experiment, reader, con):
            out["before_capture"] = attempt(lambda: looked(experiment, reader))
            state = None
            for day in days:
                try:
                    state = capture_sequential(
                        experiment,
                        reader,
                        finalized=True,
                        as_of=dt.date(2025, 3, day),
                        previous=state,
                        freeze=tuple((freeze or {}).get(day, ())),
                    )
                except Exception as error:
                    out[f"day{day}"] = {"capture": refusal(error)}
                    continue
                out[f"day{day}"] = {
                    "carried": carried(state),
                    "look": attempt(lambda: looked(experiment, reader)),
                }
            if then is not None:
                out["then"] = then(experiment, reader, con, state)
    except Exception as error:
        out["bind"] = refusal(error)
    return out


def out_of_turn(experiment: Any, reader: Any, con: Any, state: Any) -> Any:
    """Captures that must not continue the chain, then a change to revealed outcomes."""

    def capture(**request: Any) -> Any:
        request.setdefault("finalized", True)
        return attempt(lambda: carried(capture_sequential(experiment, reader, **request)))

    out = {
        "earlier_day": capture(as_of=dt.date(2025, 3, 5), previous=state),
        "not_finalized": capture(as_of=dt.date(2025, 3, 10), previous=state, finalized=False),
        "no_horizon": capture(previous=state),
        "unknown_freeze": capture(as_of=dt.date(2025, 3, 10), previous=state, freeze=("nope",)),
    }
    con.raw_sql("DELETE FROM events WHERE event = 'purchase' AND unit_id = 'treatment-002'")
    out["after_outcomes_changed"] = capture(as_of=dt.date(2025, 3, 10), previous=state)
    out["look_after_refusal"] = attempt(lambda: looked(experiment, reader)["readout_rows"])
    return out


@call("state.sequential_conversion", "Registered exact monitoring: four looks, one past the end")
def _() -> Any:
    plan = {"primary": "bought", "inference": {"kind": "always_valid"}}
    return monitored(plan, (5, 6, 7, 9), then=out_of_turn)


@call(
    "state.sequential_mean", "Registered asymptotic monitoring: looks, a frozen secondary, refusals"
)
def _() -> Any:
    plan = {"primary": "spend", "secondaries": ["bought"], "inference": {"kind": "asymptotic_mean"}}
    return monitored(plan, (5, 6, 7, 9), freeze={6: ("bought",)}, then=out_of_turn)


@call(
    "state.sequential_added_and_segments", "A registered plan with an offered metric and a breakout"
)
def _() -> Any:
    plan = {"primary": "spend", "inference": {"kind": "asymptotic_mean"}}
    definitions = lab_definitions(
        plan,
        end="2025-03-06",
        observation_end="2025-03-10",
        offer=("sessions",),
        breakouts=[{"property": "segment", "source": "events"}],
    )

    def read(experiment: Any, snapshot: Any) -> Any:
        return {
            "snapshot": snapshot_record(snapshot),
            "explore": explore_record(experiment, snapshot),
            "page": page_record(experiment, snapshot, whole=False),
        }

    return tried(
        lambda: prepared(
            definitions,
            lab_rows(sequence_units()),
            "lab",
            config(exploratory_metrics=("sessions",)),
            before=lambda experiment, reader, _: capture_sequential(
                experiment, reader, finalized=True, as_of=dt.date(2025, 3, 9)
            ),
        ),
        read,
    )


@call(
    "state.reprepare", "A snapshot keeps its data when the source changes; preparing again does not"
)
def _() -> Any:
    with bound(lab_definitions({"primary": "spend"}), lab_rows(TWENTY), "lab") as (
        experiment,
        reader,
        con,
    ):
        first = prepare(experiment, reader, config())
        csv_before = readout_csv(first), group_data_csv(first)
        con.raw_sql("UPDATE events SET value = value * 2 WHERE event = 'purchase'")
        loaded = load_explore(experiment, snapshot=first, metric=None, view="cumulative_values")
        stale = prepare(experiment, reader, config())
        run_rows = attempt(lambda: frame(increment.run(experiment, reader).readout()))
        return {
            "first": facts(experiment, first),
            "first_downloads_unchanged": csv_before == (readout_csv(first), group_data_csv(first)),
            "first_view_after_change": filled(loaded),
            "second": facts(experiment, stale),
            "second_is_new_object": stale is not first,
            "fingerprint_same": stale.binding_fingerprint == first.binding_fingerprint,
            "reader_still_runs": run_rows,
            "closed_reader": _closed(experiment, reader),
        }


def _closed(experiment: Any, reader: Any) -> Any:
    reader.close()
    return attempt(lambda: prepare_dashboard(experiment, reader, config=config()))


@call(
    "state.warning_filters", "Ratio cautions become one summary; the caller's filters still apply"
)
def _() -> Any:
    definitions, tables = (
        shop_definitions(shop_experiment("priced", {"primary": "order_value"})),
        {"events": shop_rows()},
    )

    def under(action: str) -> Any:
        with bound(definitions, tables, "priced") as (experiment, reader, _):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                warnings.simplefilter(action, category=IncrementWarning)
                try:
                    snapshot = prepare_dashboard(experiment, reader, config=config())
                except Exception as error:
                    return {"prepare": refusal(error), "warnings": coded(caught)}
            cautions = [item.message for item in caught if getattr(item.message, "code", "")]
            return {
                "warnings": coded(caught),
                "count": len(caught),
                "contexts": [getattr(item, "context", None) for item in cautions],
                "rows": len(snapshot.readout_rows),
                "results": section(snapshot, render_results(snapshot)),
            }

    return {action: under(action) for action in ("always", "ignore", "error")}


# --------------------------------------------------------------------------------------
# Results with a number missing, and reliability warnings
# --------------------------------------------------------------------------------------


@call(
    "missing.no_variance", "Every unit of an arm has the same value: no estimate, with its reason"
)
def _() -> Any:
    return tried(
        lambda: lab({"primary": "spend"}, {"control": [5.0] * 10, "treatment": [6.0] * 10})
    )


@call(
    "missing.zero_control", "Control never buys: no relative lift for the mean, a set for the rate"
)
def _() -> Any:
    plan = {"primary": "spend", "secondaries": ["bought"]}
    units = {"control": [None] * 10, "treatment": spread(10, 1, 5)}
    return tried(lambda: lab(plan, units), summary)


@call("missing.one_unit_per_arm", "One unit in each arm: the estimate is unavailable")
def _() -> Any:
    return tried(lambda: lab({"primary": "spend"}, {"control": [3.0], "treatment": [4.0]}))


@call("missing.no_events", "No unit has any event of the metric's fact")
def _() -> Any:
    units = {"control": [None] * 8, "treatment": [None] * 8}
    return tried(lambda: lab({"primary": "spend", "secondaries": ["bought", "came_back"]}, units))


@call("missing.quantile_at_zero", "A median of zero in control: the quantile primary is refused")
def _() -> Any:
    return {
        "primary": tried(lambda: lab({"primary": "typical_spend"}, mixed()), facts),
        "secondary": tried(
            lambda: lab({"primary": "spend", "secondaries": ["typical_spend"]}, mixed())
        ),
    }


@call("missing.immature_windows", "Late enrollees whose windows are not finished are excluded")
def _() -> Any:
    def unit(index: int, *, treated: bool) -> dict[str, Any]:
        return {
            "purchase": 3.0 + index + treated,
            "day": index % 5,
            "visit": 1.0 if index % (3 if treated else 2) else None,
        }

    units = {
        "control": [unit(i, treated=False) for i in range(20)],
        "treatment": [unit(i, treated=True) for i in range(20)],
    }
    plan = {"primary": "spend", "secondaries": ["came_back"]}
    return tried(lambda: lab(plan, units, end="2025-03-07", observation_end="2025-03-07"), summary)


@call("missing.still_running", "No end date and no observation end: the window is open")
def _() -> Any:
    return tried(lambda: lab({"primary": "spend"}, TWENTY, end=None, observation_end=None))


@call("missing.allocation_not_declared", "No declared allocation: the assignment check is not run")
def _() -> Any:
    return {
        "neither": tried(
            lambda: lab({"primary": "spend"}, TWENTY, allocation=None, allocation_scheme=None)
        ),
        "no_scheme": tried(
            lambda: lab({"primary": "spend"}, TWENTY, allocation_scheme=None), facts
        ),
        "no_weights": tried(lambda: lab({"primary": "spend"}, TWENTY, allocation=None), facts),
        "blocked_scheme": tried(
            lambda: lab({"primary": "spend"}, TWENTY, allocation_scheme="blocked"), facts
        ),
    }


@call("missing.null_fact_values", "NULL fact values under each declared missing-value policy")
def _() -> Any:
    units = {
        "control": spread(12, 2.0, 13.0),
        "treatment": spread(12, 4.0, 15.0),
    }

    def nulled(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {**row, "value": None}
            if row["event"] == "purchase" and row["unit_id"].endswith(("003", "007"))
            else row
            for row in rows
        ]

    def under(policy: str | None) -> Any:
        facts_declared = {} if policy is None else {"purchase": {"missing": policy}}
        return tried(
            lambda: lab(
                {"primary": "spend", "secondaries": ["bought"]},
                units,
                rows={"order": nulled},
                facts=facts_declared,
            ),
            facts,
        )

    return {str(policy): under(policy) for policy in (None, "zero", "skip")}


@call(
    "missing.one_empty_segment", "A segment present in one arm only, and a single-segment breakout"
)
def _() -> Any:
    one_sided = {
        "control": [{"purchase": 3.0 + i, "segment": "north"} for i in range(12)],
        "treatment": [
            {"purchase": 4.0 + i, "segment": "north" if i % 2 else "south"} for i in range(12)
        ],
    }
    breakout = [{"property": "segment", "source": "events"}]

    def read(experiment: Any, snapshot: Any) -> Any:
        return {
            "snapshot": snapshot_record(snapshot),
            "explore": explore_record(experiment, snapshot),
            "page": page_record(experiment, snapshot, whole=False),
            "segments": explore_sections(
                experiment, snapshot, [("assigned", "segments", None, False, ("events", "segment"))]
            ),
        }

    return {
        "one_sided": tried(lambda: lab({"primary": "spend"}, one_sided, breakouts=breakout), read),
        "single_segment": tried(
            lambda: lab(
                {"primary": "spend"}, TWENTY, breakouts=breakout, rows={"segments": ("only",)}
            ),
            read,
        ),
    }


@call("missing.breakout_source_omitted", "A breakout declared without its source resolves to one")
def _() -> Any:
    def read(experiment: Any, snapshot: Any) -> Any:
        def segments(choice: Any) -> Any:
            return attempt(
                lambda: filled(
                    load_explore(
                        experiment, snapshot=snapshot, metric=None, view="segments", breakout=choice
                    )
                )
            )

        return {
            "breakouts": snapshot.breakouts,
            "explore_keys": [explore_key(key) for key in snapshot.explore],
            "by_none": segments((None, "segment")),
            "by_source": segments(("events", "segment")),
            "page_scopes": page_record(experiment, snapshot, whole=False)["scopes"],
        }

    return tried(
        lambda: lab({"primary": "spend"}, TWENTY, breakouts=[{"property": "segment"}]), read
    )


# --------------------------------------------------------------------------------------
# Refusals: declarations
# --------------------------------------------------------------------------------------


@call("refuse.declarations", "Experiments the dashboard does not present, refused before reads")
def _() -> Any:
    three = {"control": spread(9, 1, 5), "a": spread(9, 2, 6), "b": spread(9, 3, 7)}
    arms = ("control", "a", "b")
    uptake = {"mechanism": "encouragement", "uptake": {"fact": "visit"}}
    adjusted = {
        "mechanism": "observational",
        "covariates": [{"property": "segment", "source": "events"}],
    }
    return {
        "two_primaries": tried(lambda: lab({"primary": ["spend", "bought"]}, TWENTY)),
        "no_primary": tried(lambda: lab({"secondaries": ["spend", "bought"]}, TWENTY)),
        "guardrail_only": tried(
            lambda: lab({"guardrails": [{"metric": "sessions", "margin": 0.1}]}, TWENTY)
        ),
        "three_arms_two_configured": tried(
            lambda: lab({"primary": "spend"}, three, config({"control": 1, "a": 1}), arms=arms)
        ),
        "three_arms_configured": attempt(lambda: config({"control": 1, "a": 1, "b": 1})),
        "encouragement": tried(lambda: lab({"primary": "spend"}, TWENTY, design=uptake)),
        "observational": tried(
            lambda: lab({"primary": "spend"}, TWENTY, design=adjusted, allocation_scheme=None)
        ),
        "unregistered_sequential": tried(
            lambda: lab({"primary": "bought", "inference": {"kind": "always_valid"}}, TWENTY)
        ),
        "sequential_scheme_unsupported": tried(
            lambda: lab(
                {"primary": "bought", "inference": {"kind": "always_valid"}},
                TWENTY,
                allocation_scheme="blocked",
            )
        ),
        "control_not_configured": tried(
            lambda: lab({"primary": "spend"}, TWENTY, config({"a": 1, "treatment": 1}))
        ),
        "treatment_named_otherwise": tried(
            lambda: lab({"primary": "spend"}, TWENTY, config({"control": 1, "variant": 1}))
        ),
        "no_treatment_units": tried(
            lambda: lab({"primary": "spend"}, {"control": spread(10, 1, 5), "treatment": []})
        ),
        "three_arms_allocation_undeclared": tried(
            lambda: lab(
                {"primary": "spend"},
                three,
                config({"control": 1, "a": 1}),
                arms=arms,
                allocation=None,
                allocation_scheme=None,
            )
        ),
        "treatment_named_otherwise_allocation_undeclared": tried(
            lambda: lab(
                {"primary": "spend"},
                TWENTY,
                config({"control": 1, "variant": 1}),
                allocation=None,
                allocation_scheme=None,
            )
        ),
        "unknown_experiment": tried(
            lambda: prepared(
                lab_definitions({"primary": "spend"}), lab_rows(TWENTY), "other", config()
            )
        ),
    }


# --------------------------------------------------------------------------------------
# Refusals: configuration values and argument types
# --------------------------------------------------------------------------------------


@call("refuse.config", "DashboardConfig refuses unusable values when it is built")
def _() -> Any:
    def made(**options: Any) -> Any:
        options.setdefault("expected_allocation", EVEN)

        def build() -> Any:
            built = DashboardConfig(**options)
            return {
                key: getattr(built, key)
                for key in (
                    "title",
                    "source_label",
                    "provenance",
                    "metric_units",
                    "exploratory_metrics",
                )
            }

        return attempt(build)

    return {
        "minimal": made(),
        "allocation_not_mapping": made(expected_allocation=[("control", 1), ("treatment", 1)]),
        "allocation_none": made(expected_allocation=None),
        "allocation_one_arm": made(expected_allocation={"control": 1}),
        "allocation_three_arms": made(expected_allocation={"control": 1, "a": 1, "b": 1}),
        "allocation_empty": made(expected_allocation={}),
        "allocation_empty_label": made(expected_allocation={"": 1, "treatment": 1}),
        "allocation_blank_label": made(expected_allocation={"  ": 1, "treatment": 1}),
        "allocation_label_not_text": made(expected_allocation={0: 1, 1: 1}),
        "title_empty": made(title=""),
        "title_blank": made(title="   "),
        "title_not_text": made(title=7),
        "source_label_not_text": made(source_label=7),
        "provenance_not_mapping": made(provenance=["Owner", "growth"]),
        "provenance_empty_label": made(provenance={"": "growth"}),
        "provenance_label_not_text": made(provenance={3: "growth"}),
        "provenance_value_not_text": made(provenance={"Seed": 7}),
        "provenance_empty_value": made(provenance={"Seed": ""}),
        "units_not_mapping": made(metric_units=["revenue", "USD"]),
        "units_empty_name": made(metric_units={"": "USD"}),
        "units_name_not_text": made(metric_units={3: "USD"}),
        "units_empty_label": made(metric_units={"revenue": " "}),
        "units_label_not_text": made(metric_units={"revenue": 3}),
        "theme_not_a_theme": made(theme="Midnight"),
        "theme_none": made(theme=None),
        "theme_mapping": made(theme={"name": "Midnight"}),
        "exploratory_text": made(exploratory_metrics="orders"),
        "exploratory_list": made(exploratory_metrics=["orders", "visits"]),
        "exploratory_repeated": made(exploratory_metrics=("orders", "orders")),
        "exploratory_empty_name": made(exploratory_metrics=("orders", "")),
        "exploratory_not_text": made(exploratory_metrics=(1, 2)),
        "exploratory_none": made(exploratory_metrics=None),
        "frozen": attempt(lambda: setattr(config(), "title", "changed")),
        "allocation_frozen": attempt(
            lambda: config().expected_allocation.__setitem__("control", 2)  # type: ignore[attr-defined]
        ),
    }


@call("refuse.config_against_experiment", "Configuration that names what the experiment lacks")
def _() -> Any:
    def refused(**options: Any) -> Any:
        offer = options.pop("offer", ("sessions", "total_spend"))
        totals = {"total_spend": {"type": "total", "fact": "purchase", "aggregation": "sum"}}
        return tried(
            lambda: lab(
                {"primary": "spend"}, TWENTY, config(**options), offer=offer, metrics=totals
            ),
            lambda experiment, snapshot: {
                "offered": [metric.name for metric in snapshot.offered_metrics],
                "shown": [metric.name for metric in snapshot.exploratory_metrics],
            },
        )

    return {
        "accepted": refused(exploratory_metrics=("sessions",), metric_units={"sessions": "count"}),
        "unit_for_unknown_metric": refused(metric_units={"nope": "USD"}),
        "unit_for_report_only_metric": refused(metric_units={"total_spend": "USD"}),
        "exploratory_unknown": refused(exploratory_metrics=("nope",)),
        "exploratory_report_only": refused(exploratory_metrics=("total_spend",)),
        "exploratory_declared": refused(exploratory_metrics=("spend",)),
        "exploratory_when_none_offered": refused(exploratory_metrics=("sessions",), offer=()),
    }


@call("refuse.theme", "Theme categories refuse unusable colors, fonts and sizes")
def _() -> Any:
    def made(build: Callable[[], Any]) -> Any:
        return attempt(lambda: dataclasses.asdict(build()))

    return {
        "palette_default": made(DashboardPalette),
        "color_short_hex": made(lambda: DashboardPalette(accent="#abc")),
        "color_with_alpha": made(lambda: DashboardPalette(accent="#11223344")),
        "color_four_digits": made(lambda: DashboardPalette(accent="#abcd")),
        "color_named": made(lambda: DashboardPalette(accent="red")),
        "color_five_digits": made(lambda: DashboardPalette(accent="#12345")),
        "color_trailing_newline": made(lambda: DashboardPalette(accent="#123456\n")),
        "color_rule": made(lambda: DashboardPalette(accent="#fff;}body{display:none")),
        "color_not_text": made(lambda: DashboardPalette(text=0)),
        "font_stack": made(lambda: DashboardTypography(body_font="'Fira Sans', Arial ,serif")),
        "font_with_rule": made(lambda: DashboardTypography(body_font="Arial;}*{color:red")),
        "font_empty": made(lambda: DashboardTypography(heading_font="")),
        "font_padded": made(lambda: DashboardTypography(mono_font="  Menlo  ")),
        "font_not_text": made(lambda: DashboardTypography(mono_font=None)),  # type: ignore[arg-type]
        "size_one": made(lambda: DashboardTypography(body_size=1)),
        "size_below_one": made(lambda: DashboardTypography(body_size=0.99)),
        "size_fraction": made(lambda: DashboardTypography(interval_size=11.5)),
        "size_text": made(lambda: DashboardTypography(table_size="14")),  # type: ignore[arg-type]
        "size_bool": made(lambda: DashboardTypography(value_size=True)),
        "size_infinite": made(lambda: DashboardTypography(value_size=float("inf"))),
        "size_nan": made(lambda: DashboardTypography(value_size=float("nan"))),
        "size_huge_int": made(lambda: DashboardTypography(value_size=10**400)),
        "layout_zero_padding": made(
            lambda: DashboardLayout(page_padding=0, radius=0, cell_padding_x=0, cell_padding_y=0)
        ),
        "layout_negative_padding": made(lambda: DashboardLayout(page_padding=-1)),
        "layout_width_one": made(lambda: DashboardLayout(dashboard_width=1, section_width=1)),
        "layout_width_zero": made(lambda: DashboardLayout(section_width=0)),
        "layout_fraction": made(lambda: DashboardLayout(radius=2.5)),
        "charts_one": made(lambda: DashboardCharts(forest_width=1, forest_height=1)),
        "charts_zero": made(lambda: DashboardCharts(time_height=0)),
        "charts_fraction": made(lambda: DashboardCharts(time_width=560.5)),  # type: ignore[arg-type]
        "charts_whole_float": made(lambda: DashboardCharts(time_width=560.0)),  # type: ignore[arg-type]
        "print_one": made(lambda: DashboardPrint(min_font_size_pt=1)),
        "print_below_one": made(lambda: DashboardPrint(min_font_size_pt=0.5)),
        "print_large": made(lambda: DashboardPrint(min_font_size_pt=72)),
        "theme_empty_name": made(lambda: DashboardTheme(name=" ")),
        "theme_name_not_text": made(lambda: DashboardTheme(name=3)),  # type: ignore[arg-type]
        "theme_light_wrong_type": made(lambda: DashboardTheme(light="#ffffff")),  # type: ignore[arg-type]
        "theme_dark_wrong_type": made(lambda: DashboardTheme(dark=DashboardLayout())),  # type: ignore[arg-type]
        "theme_typography_wrong_type": made(lambda: DashboardTheme(typography={})),  # type: ignore[arg-type]
        "theme_layout_wrong_type": made(lambda: DashboardTheme(layout=None)),  # type: ignore[arg-type]
        "theme_charts_wrong_type": made(lambda: DashboardTheme(charts=DashboardPrint())),  # type: ignore[arg-type]
        "theme_printing_wrong_type": made(lambda: DashboardTheme(printing=8)),  # type: ignore[arg-type]
        "styles_not_a_theme": attempt(lambda: dashboard_styles(theme="Midnight")),  # type: ignore[arg-type]
        "styles_fraction_tokens": attempt(
            lambda: theme_tokens(
                dashboard_styles(
                    theme=dataclasses.replace(
                        MIDNIGHT,
                        typography=DashboardTypography(body_size=15.5),
                        printing=DashboardPrint(min_font_size_pt=7.5),
                    )
                )
            )["light"]
        ),
        "midnight_frozen": attempt(lambda: setattr(MIDNIGHT, "name", "Noon")),
    }


@call("refuse.argument_types", "Wrong argument types to the public functions, recorded as raised")
def _() -> Any:
    experiment, snapshot = guide()
    with bound(GUIDE_DEFINITIONS, {"demo_events": guide_rows()}, "demo") as (bound_to, reader, _):
        prepares = {
            "config_none": attempt(lambda: prepare_dashboard(bound_to, reader, config=None)),
            "config_mapping": attempt(
                lambda: prepare_dashboard(bound_to, reader, config={"expected_allocation": EVEN})
            ),
            "config_missing": attempt(lambda: prepare_dashboard(bound_to, reader)),  # type: ignore[call-arg]
            "config_positional": attempt(lambda: prepare_dashboard(bound_to, reader, config())),  # type: ignore[misc]
            "reader_none": attempt(lambda: prepare_dashboard(bound_to, None, config=config())),
            "experiment_none": attempt(lambda: prepare_dashboard(None, reader, config=config())),
            "swapped": attempt(lambda: prepare_dashboard(reader, bound_to, config=config())),
            "interactions_not_an_attachment": attempt(
                lambda: prepare_dashboard(bound_to, reader, config=config(), interactions="scan")
            ),
        }
    return {
        **prepares,
        "snapshot_none": {
            "page": attempt(lambda: dashboard_html(experiment, snapshot=None)),
            "widget": attempt(lambda: render_dashboard(experiment, snapshot=None)),
            "header": attempt(lambda: render_header(None)),
            "health": attempt(lambda: render_health(None)),
            "results": attempt(lambda: render_results(None)),
            "details": attempt(lambda: render_details(None)),
            "readout_csv": attempt(lambda: readout_csv(None)),
            "group_data_csv": attempt(lambda: group_data_csv(None)),
            "load": attempt(
                lambda: load_explore(experiment, snapshot=None, metric=None, view="daily_values")
            ),
        },
        "snapshot_positional": attempt(lambda: dashboard_html(experiment, snapshot)),  # type: ignore[misc]
        "metric_not_text": attempt(lambda: render_metric_details(snapshot, metric=3)),
        "explore_data_none": attempt(
            lambda: render_explore(snapshot, None, metric=None, view="daily_values")
        ),
        "explore_data_of_another_view": attempt(
            lambda: (
                len(
                    render_explore(
                        snapshot,
                        load_explore(
                            experiment, snapshot=snapshot, metric=None, view="cumulative_lift"
                        ),
                        metric=None,
                        view="daily_values",
                    ).text
                )
                > 0
            )
        ),
    }


@call("refuse.hand_built_snapshot", "A snapshot changed by hand must stay consistent")
def _() -> Any:
    _, snapshot = plain()
    _, both = express()
    change = dataclasses.replace
    group = snapshot.group_data[0]

    def checked(**changes: Any) -> Any:
        return attempt(lambda: type(change(snapshot, **changes)).__name__)

    def grouped(**changes: Any) -> Any:
        return checked(group_data=(change(group, **changes), *snapshot.group_data[1:]))

    return {
        "unchanged": checked(),
        "title": checked(title="Renamed by hand"),
        "allocation_and_refusal": checked(allocation_refusal=("x.y", "both present")),
        "neither_allocation_nor_refusal": checked(allocation=None),
        "history_and_its_refusal": checked(allocation_history_refusal=("x.y", "refused")),
        "triggered_history_and_its_refusal": attempt(
            lambda: (
                type(change(both, triggered_allocation_history_refusal=("x.y", "refused"))).__name__
            )
        ),
        "rows_without_estimates": checked(readout_rows=()),
        "estimates_without_rows": checked(estimates=()),
        "group_missing": checked(group_data=snapshot.group_data[:1]),
        "group_repeated": checked(group_data=(*snapshot.group_data, group)),
        "group_of_one_population_only": attempt(
            lambda: (
                type(
                    change(
                        both,
                        group_data=tuple(
                            row for row in both.group_data if row.analysis_population == "assigned"
                        ),
                    )
                ).__name__
            )
        ),
        "group_unknown_source_kind": grouped(source_kind="spreadsheet"),
        "group_empty_reason": grouped(unavailable={**group.unavailable, "numerator": " "}),
        "group_negative_count": grouped(event_count=-1),
        "group_count_not_integer": grouped(eligible_units=20.0),
        "group_count_bool": grouped(eligible_units=True),
        "group_retained_exceeds_eligible": grouped(retained_units=group.eligible_units + 1),
        "group_assigned_missing": grouped(assigned_units=None),
        "group_exclusion_missing": grouped(excluded_other=None),
        "group_exclusions_do_not_add_up": grouped(excluded_other=1),
        "group_retained_without_prefix": grouped(source_kind="retained_checkpoint"),
        "group_retained_with_prefix": grouped(
            source_kind="retained_checkpoint",
            prefix_id="by-hand",
            assigned_units=None,
            unavailable={**group.unavailable, "assigned_units": "not retained"},
        ),
        "group_value_infinite": grouped(observed_value=float("inf")),
        "group_value_nan": grouped(sum_value=float("nan")),
        "group_value_missing_without_reason": grouped(observed_value=None),
        "group_value_missing_with_reason": grouped(
            observed_value=None, unavailable={**group.unavailable, "observed_value": "by hand"}
        ),
        "group_window_missing_without_reason": grouped(window_end_days=None),
        "frozen": attempt(lambda: setattr(snapshot, "title", "changed")),
        "rows_frozen": attempt(lambda: snapshot.readout_rows[0].__setitem__("lift", 0.0)),  # type: ignore[index]
        "explore_frozen": attempt(lambda: snapshot.explore.clear()),  # type: ignore[attr-defined]
    }


# --------------------------------------------------------------------------------------
# Each public way data comes in
# --------------------------------------------------------------------------------------


def _moment_rows() -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    experiment, reader = from_frame(summary_frame(), shape="summary", **FRAME)
    with reader, TemporaryDirectory() as directory:
        path = Path(directory, "moments.parquet")
        export_moments(experiment, reader, path)
        return pq.read_table(path).to_pylist()


def _switchback() -> tuple[Any, Any]:
    from increment import Randomized
    from increment.estimators import (
        IndependentBernoulliOrder,
        SwitchbackAssignment,
        SwitchbackWindow,
    )

    rows = [
        {
            "unit": f"u{unit}",
            "cycle": cycle,
            "period": period,
            "step": 0,
            "group": ("control", "treatment")[(period + unit + cycle) % 2],
            "revenue": 10.0 + unit + cycle + period + 2 * ((period + unit + cycle) % 2),
        }
        for unit in range(6)
        for cycle in range(4)
        for period in range(2)
    ]
    return from_switchback_frame(
        pd.DataFrame(rows),
        unit="unit",
        cycle="cycle",
        period="period",
        step="step",
        group="group",
        metrics={"revenue": "mean"},
        identification=Randomized(
            control_group="control", allocation={"control": 0.5, "treatment": 0.5}
        ),
        assignment=SwitchbackAssignment(
            sequence=IndependentBernoulliOrder(probability_ct=0.5),
            window=SwitchbackWindow(
                washout_steps=0, observation_steps=1, carryover_order=0, burnout_steps=0
            ),
        ),
    )


def _refused_ingress(build: Callable[[], tuple[Any, Any]]) -> Any:
    try:
        experiment, reader = build()
    except Exception as error:
        return {"bind": refusal(error)}
    with reader:
        return attempt(
            lambda: type(prepare_dashboard(experiment, reader, config=config())).__name__
        )


@call("ingress.frames", "Summary and panel frames in pandas, polars and pyarrow are refused")
def _() -> Any:
    import polars as pl
    import pyarrow as pa

    out = {}
    for library, convert in (
        ("pandas", lambda data: data),
        ("polars", pl.from_pandas),
        ("pyarrow", pa.Table.from_pandas),
    ):
        out[f"summary:{library}"] = _refused_ingress(
            lambda c=convert: from_frame(c(summary_frame()), shape="summary", **FRAME)
        )
        out[f"panel:{library}"] = _refused_ingress(
            lambda c=convert: from_frame(c(panel_frame()), shape="panel", date="date", **FRAME)
        )
    return out


@call("ingress.moments_and_switchback", "Portable moments and a switchback panel are refused")
def _() -> Any:
    return {
        "moments": _refused_ingress(
            lambda: from_moments(_moment_rows(), control="control", metrics={"revenue": "mean"})
        ),
        "switchback": _refused_ingress(_switchback),
    }


@call(
    "ingress.unit_day_artifact",
    "An adopted unit-day artifact is refused, with and without a primary",
)
def _() -> Any:
    from increment.artifacts import (
        WarehouseArtifactStore,
        artifact_context,
        publish_unit_day_artifact,
    )

    def adopted(plan: Mapping[str, Any]) -> Any:
        with bound(lab_definitions(plan), lab_rows(TWENTY), "lab") as (experiment, reader, con):
            con.raw_sql("CREATE SCHEMA IF NOT EXISTS artifacts")
            store = WarehouseArtifactStore(con, schema_name="artifacts")
            context = artifact_context(experiment, reader)
            reference = publish_unit_day_artifact(experiment, reader, store)
            return _refused_ingress(
                lambda: increment.from_unit_day_artifact(store, reference, expected_context=context)
            )

    return {
        "with_primary": attempt(lambda: adopted({"primary": "spend"})),
        "without_primary": attempt(lambda: adopted({"secondaries": ["spend"]})),
    }


@call("ingress.definitions_tables", "The same rows loaded from pandas, polars and pyarrow tables")
def _() -> Any:
    import polars as pl
    import pyarrow as pa

    tables = lab_rows(TWENTY)
    out: dict[str, Any] = {}
    reference = None
    for library, convert in (
        ("pandas", pd.DataFrame),
        ("polars", pl.DataFrame),
        ("pyarrow", pa.Table.from_pylist),
    ):
        try:
            con = ibis.duckdb.connect(threads=1)
            for name, rows in tables.items():
                con.create_table(name, convert(rows))
            with TemporaryDirectory() as directory:
                Path(directory, "definitions.yaml").write_text(
                    json.dumps(lab_definitions({"primary": "spend"}))
                )
                experiment, reader = from_definitions(directory, con, experiment_name="lab")
                with reader:
                    snapshot = prepare(experiment, reader, config())
            con.disconnect()
        except Exception as error:
            out[library] = {"prepare": refusal(error)}
            continue
        rows = flatten(settled(facts(experiment, snapshot)))
        if reference is None:
            reference = rows
            out[library] = facts(experiment, snapshot)
        else:
            out[library] = {
                "differs_from_pandas": sorted(
                    key
                    for key in rows.keys() | reference.keys()
                    if rows.get(key) != reference.get(key)
                )
            }
    return out


# --------------------------------------------------------------------------------------
# Numeric edges and input order
# --------------------------------------------------------------------------------------


def edge(
    units: Mapping[str, Sequence[Any]], plan: Mapping[str, Any] | None = None, **options: Any
) -> Any:
    def read(experiment: Any, snapshot: Any) -> Any:
        return {
            **facts(experiment, snapshot),
            "group_csv": attempt(lambda: csv_rows(group_data_csv(snapshot), snapshot)),
            "readout_csv": attempt(lambda: csv_rows(readout_csv(snapshot))),
            "values": attempt(
                lambda: filled(
                    load_explore(
                        experiment, snapshot=snapshot, metric=None, view="cumulative_values"
                    )
                )
            ),
            "metric": attempt(
                lambda: section(
                    snapshot, render_metric_details(snapshot, metric=snapshot.primary_metric)
                )
            ),
        }

    return tried(lambda: lab(plan or {"primary": "spend"}, units, **options), read)


@call("edge.integers_above_2_53", "Neighbouring integer values above 2**53", exact=True)
def _() -> Any:
    base = 2**53
    return edge(
        {
            "control": [base + 1 + i % 3 for i in range(12)],
            "treatment": [base + 2 + i % 3 for i in range(12)],
        }
    )


@call("edge.large_offset", "Small differences on a large common offset", exact=True)
def _() -> Any:
    return edge(
        {
            "control": [1e12 + (i % 5) * 0.25 for i in range(20)],
            "treatment": [1e12 + 0.5 + (i % 5) * 0.25 for i in range(20)],
        }
    )


@call("edge.near_overflow", "Values near the largest finite float", exact=True)
def _() -> Any:
    return {
        "1e308": edge({"control": [1e308] * 6 + [5e307] * 6, "treatment": [1e308] * 12}),
        "1e154": edge(
            {
                "control": [1e154 + i * 1e152 for i in range(12)],
                "treatment": [1.2e154 + i * 1e152 for i in range(12)],
            }
        ),
    }


@call("edge.decimals", "Fact values stored as DECIMAL, and tiny and negative values", exact=True)
def _() -> Any:
    from decimal import Decimal

    cents = {
        "control": [Decimal("0.10") * (i + 1) for i in range(12)],
        "treatment": [Decimal("0.10") * (i + 2) + Decimal("0.01") for i in range(12)],
    }

    def exact(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [{**row, "value": Decimal(str(row["value"]))} for row in rows]

    return {
        "decimal_column": edge(cents, rows={"order": exact}),
        "tiny": edge(
            {
                "control": [1e-300 * (i + 1) for i in range(12)],
                "treatment": [2e-300 * (i + 1) for i in range(12)],
            }
        ),
        "negative_mean": edge(
            {
                "control": [-5.0 + i % 3 for i in range(12)],
                "treatment": [-4.0 + i % 3 for i in range(12)],
            }
        ),
    }


@call("edge.row_order", "The same events in reversed and shuffled order give the same dashboard")
def _() -> Any:
    def ordered(order: Callable[[list[dict[str, Any]]], list[dict[str, Any]]]) -> dict[str, Any]:
        experiment, snapshot = lab(
            {"primary": "spend", "secondaries": ["spend_per_session"]},
            mixed(),
            rows={"order": order},
        )
        return flatten(
            settled(
                {
                    "rows": snapshot.readout_rows,
                    "groups": groups(snapshot),
                    "explore": explore_record(experiment, snapshot),
                }
            )
        )

    def shuffled(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        rows = list(rows)
        random.Random(7).shuffle(rows)
        return rows

    first = ordered(lambda rows: rows)

    def differs(other: dict[str, Any]) -> list[str]:
        return sorted(
            key for key in first.keys() | other.keys() if first.get(key) != other.get(key)
        )

    return {
        "fields": len(first),
        "reversed_differs": differs(ordered(lambda rows: rows[::-1])),
        "shuffled_differs": differs(ordered(shuffled)),
    }


@call("edge.spreadsheet_formulas", "Labels that look like formulas are neutralised in the CSVs")
def _() -> Any:
    arms = ("=control", "+treatment")
    units = {"=control": spread(12, 2, 13), "+treatment": spread(12, 4, 15)}
    renamed = {"@spend": {**LAB_METRICS["spend"], "description": "-1+1 \t=cmd"}}

    def read(experiment: Any, snapshot: Any) -> Any:
        return {
            "readout_csv": csv_rows(readout_csv(snapshot)),
            "group_csv": csv_rows(group_data_csv(snapshot), snapshot),
            "results": section(snapshot, render_results(snapshot)),
            "page_title": page_record(experiment, snapshot, whole=False)["title"],
        }

    return tried(
        lambda: lab(
            {"primary": "@spend"},
            units,
            config(dict.fromkeys(arms, 1), title="=SUM(A1)", metric_units={"@spend": "=USD"}),
            arms=arms,
            name="=lab",
            metrics=renamed,
            description="<script>alert(1)</script> & </script>",
        ),
        read,
    )


# --------------------------------------------------------------------------------------
# With other units: the interaction view of overlapping experiments
# --------------------------------------------------------------------------------------


@functools.cache
def interaction_example() -> Any:
    """The guide's interaction example, loaded from beside the package in use."""
    path = Path(increment.__path__[0]).parent / "examples" / "interaction_discovery.py"
    spec = importlib.util.spec_from_file_location("dashboard_old_interaction_example", path)
    assert spec is not None and spec.loader is not None, path
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _without_run_digests(value: Any) -> Any:
    """Leaves out the digests taken over unrounded sums, which differ between two runs."""
    if isinstance(value, dict):
        return {k: _without_run_digests(v) for k, v in value.items() if k != "evidence_sha256"}
    if isinstance(value, list):
        return [_without_run_digests(item) for item in value]
    if isinstance(value, str):
        return re.sub(r"duckdb-history-v1:[0-9a-f]{64}", "duckdb-history-v1:<digest>", value)
    return value


def interaction_record(experiment: Any, snapshot: Any) -> Any:
    """What an attached interaction report adds to the snapshot and to the page."""
    page = page_record(experiment, snapshot, whole=False)
    scan = snapshot.interactions
    return _without_run_digests(
        norm(
            {
                "prepare_warnings": warned(snapshot),
                "unverified": snapshot.interaction_source_unverified,
                "scan": None
                if scan is None
                else {
                    "coverage": scan.coverage,
                    "no_candidates": scan.no_candidates,
                    "rows": scan.rows,
                    "relative_rows": scan.relative_rows,
                    "details": len(scan.details),
                    "combinations": len(scan.combinations),
                    "family_size": scan.plan.family_size,
                    "adjustment_size": scan.plan.adjustment_size,
                    "alpha": scan.plan.scope.alpha,
                    "cutoff": scan.plan.scope.cutoff,
                    "metrics": [metric.name for metric in scan.plan.metrics],
                },
                "readout_rows": readout_rows(snapshot),
                "page": {
                    key: page.get(key)
                    for key in (
                        "interactions",
                        "healthStatus",
                        "health",
                        "provenance",
                        "report",
                        "primary",
                    )
                },
                "page_assigned_interactions": page.get("populationViews", {})
                .get("assigned", {})
                .get("interactions"),
                "details": section(snapshot, render_details(snapshot)),
                "health": section(snapshot, render_health(snapshot)),
                "readout_csv_columns": csv_rows(readout_csv(snapshot))["$columns"],
            }
        )
    )


def discovered(**options: Any) -> Any:
    example = interaction_example()
    try:
        with (
            TemporaryDirectory() as directory,
            example.open_example(Path(directory), **options) as opened,
            warnings.catch_warnings(record=True) as caught,
        ):
            warnings.simplefilter("always")
            snapshot = opened.prepare()
            keep_warnings(snapshot, caught)
            experiment = opened.experiment
    except Exception as error:
        return {"prepare": refusal(error)}
    return interaction_record(experiment, snapshot)


@call("doc.interactions", "Guide: the interaction example, pairs only, for the focal experiment")
def _() -> Any:
    return discovered(combinations=False)


@call("doc.interaction_combinations", "Guide: the interaction example with --combinations")
def _() -> Any:
    return discovered(combinations=True)


@call("combo.interactions_missing_archive", "Interaction example with one original archive missing")
def _() -> Any:
    return discovered(combinations=False, missing_archive=True)


@call(
    "combo.interactions_registered", "A registered pair scan with a trigger; then one pair missing"
)
def _() -> Any:
    example = interaction_example()

    def shown(opened: Any, **options: Any) -> Any:
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                snapshot = opened.prepare(**options)
        except Exception as error:
            return {"prepare": refusal(error)}
        keep_warnings(snapshot, caught)
        return interaction_record(opened.source.experiment, snapshot)

    with (
        TemporaryDirectory() as directory,
        example.open_registered_example(Path(directory), triggered=True) as opened,
    ):
        kept = dict(list(opened.evidence_by_study.items())[1:])
        return {
            "second_metric_replayed": shown(opened, show_second_metric=True, replay_pairs=True),
            "pair_missing_inventory_not_observed": shown(
                dataclasses.replace(opened, evidence_by_study=kept, observed_inventory=None)
            ),
        }


# --------------------------------------------------------------------------------------
# Directed cases: behaviours the calls above reach through one input, or not at all
# --------------------------------------------------------------------------------------


def changed_exposure(
    definitions: dict[str, Any], sql: str, entities: Sequence[str] = ("unit_id",)
) -> dict[str, Any]:
    definitions["exposures"] = [{"name": "rostered", "sql": sql}]
    definitions["fact_sources"][0]["entities"] = list(entities)
    return definitions


def clustered(
    plan: Mapping[str, Any], units: Mapping[str, Sequence[Any]], per_store: int = 3
) -> tuple[Any, Any]:
    """A lab experiment whose units are randomized by store."""
    tables = lab_rows(units)
    for table in tables.values():
        for row in table:
            index = row["unit_id"].rsplit("-", 1)[-1]
            row["store_id"] = (
                f"{row['unit_id'].split('-')[0]}-s{int(index) // per_store}"
                if index.isdigit()
                else "none"
            )
    definitions = changed_exposure(
        lab_definitions(plan, cluster="store_id"),
        "SELECT unit_id, store_id, ts, group_id FROM enrolled",
    )
    return prepared(definitions, tables, "lab", config())


@call("directed.cluster_randomized", "Units randomized in clusters: clusters tested, no history")
def _() -> Any:
    return tried(lambda: clustered({"primary": "spend"}, mixed()), summary)


@call(
    "directed.cluster_set_geometries", "Clustered relative sets: one-sided, and control near zero"
)
def _() -> Any:
    around_zero = {
        "control": [(-1.0) ** i * (1.0 + i % 4) + 0.3 for i in range(24)],
        "treatment": [2.0 + i % 4 for i in range(24)],
    }
    below_zero = {
        "control": [-6.0 - i % 4 for i in range(24)],
        "treatment": [-3.0 - i % 4 for i in range(24)],
    }
    guarded = {"primary": "bought", "guardrails": [{"metric": "spend", "margin": 0.1}]}
    return {
        "greater": tried(
            lambda: clustered({"primary": "spend", "alternative": "greater"}, mixed()), facts
        ),
        "control_around_zero": tried(lambda: clustered({"primary": "spend"}, around_zero), facts),
        "control_below_zero": tried(lambda: clustered({"primary": "spend"}, below_zero), facts),
        "guardrail_below_zero": tried(lambda: clustered(guarded, below_zero), facts),
        "guardrail_ratio": tried(
            lambda: clustered(
                {
                    "primary": "spend",
                    "guardrails": [{"metric": "spend_per_session", "margin": 0.1}],
                },
                mixed(),
            ),
            facts,
        ),
    }


@call("directed.unassigned_and_mixed_units", "Units without an arm and in two arms, excluded")
def _() -> Any:
    def build(policy: str) -> Callable[[], tuple[Any, Any]]:
        tables = lab_rows(TWENTY)
        first = tables["enrolled"][0]
        tables["enrolled"] += [
            {**first, "group_id": "treatment"},
            {**first, "unit_id": "nobody-1", "group_id": None},
            {**first, "unit_id": "nobody-2", "group_id": None},
        ]
        return lambda: prepared(
            lab_definitions({"primary": "spend"}),
            tables,
            "lab",
            config(),
            on_mixed_assignment=policy,
        )

    return {
        "exclude": tried(build("exclude"), brief),
        "warn": tried(build("warn"), facts),
        "error": tried(build("error"), facts),
    }


@call("directed.one_property_two_sources", "One property declared as a breakout from two sources")
def _() -> Any:
    tables = lab_rows(TWENTY)
    tables["profiles"] = [
        {
            "unit_id": row["unit_id"],
            "event": "profile",
            "ts": row["ts"],
            "segment": row["segment"][::-1],
        }
        for row in tables["enrolled"]
    ]
    definitions = lab_definitions(
        {"primary": "spend"},
        breakouts=[
            {"property": "segment", "source": "events"},
            {"property": "segment", "source": "profiles"},
        ],
    )
    definitions["fact_sources"].append(
        {
            "name": "profiles",
            "sql": "SELECT * FROM profiles",
            "timestamp_column": "ts",
            "entities": ["unit_id"],
            "facts": [{"name": "profile", "column": None}],
            "properties": [
                {"name": "segment", "column": "segment", "dtype": "string", "as_of": "static"}
            ],
        }
    )

    def read(experiment: Any, snapshot: Any) -> Any:
        page = page_record(experiment, snapshot, whole=False)
        return {
            "breakouts": snapshot.breakouts,
            "segments": {
                source: attempt(
                    lambda s=source: filled(
                        load_explore(
                            experiment,
                            snapshot=snapshot,
                            metric=None,
                            view="segments",
                            breakout=(s, "segment"),
                        )
                    )
                )
                for source in ("events", "profiles")
            },
            "scopes": page["scopes"],
            "overview": page["overview"],
            "explore_scopes": sorted(page["explore"]),
        }

    return tried(lambda: prepared(definitions, tables, "lab", config()), read)


@call(
    "directed.quantile_beside_mean", "A quantile secondary: joint reads refused, each metric alone"
)
def _() -> Any:
    def read(experiment: Any, snapshot: Any) -> Any:
        return {
            "snapshot": snapshot_record(snapshot),
            "sections": sections_record(snapshot),
            "explore": explore_sections(experiment, snapshot, temporal_keys("assigned", None)),
            "page": page_record(experiment, snapshot, whole=False),
        }

    return tried(
        lambda: lab({"primary": "spend", "secondaries": ["typical_spend"]}, EVERYONE_BUYS), read
    )


@call(
    "directed.added_quantile", "An added quantile metric: outside the family, or its read refused"
)
def _() -> Any:
    def read(experiment: Any, snapshot: Any) -> Any:
        page = page_record(experiment, snapshot, whole=False)
        return {
            "overview": _overview(snapshot.overview),
            "details": section(snapshot, render_metric_details(snapshot, metric="typical_spend")),
            "page_overview": page["overview"],
            "page_metrics": page["metrics"],
            "results": section(snapshot, render_results(snapshot)),
        }

    def added(units: Mapping[str, Any]) -> Any:
        return tried(
            lambda: lab(
                {"primary": "spend"},
                units,
                config(exploratory_metrics=("typical_spend",)),
                offer=("typical_spend",),
                breakouts=[{"property": "segment", "source": "events"}],
            ),
            read,
        )

    return {"estimable": added(EVERYONE_BUYS), "median_zero": added(mixed())}


@call("directed.prior_with_segments", "A secondary with an informative prior beside segments")
def _() -> Any:
    plan = {
        "primary": "spend",
        "secondaries": [{"metric": "bought", "prior": {"mu": 0.0, "sigma": 0.2}}],
    }
    return tried(
        lambda: lab(plan, mixed(), breakouts=[{"property": "segment", "source": "events"}]), brief
    )


@call("directed.ratio_event_average", "A ratio of per-unit event averages, and unwindowed operands")
def _() -> Any:
    average = {
        "spend_per_session": {
            **UNIT,
            "type": "ratio",
            "numerator": {"fact": "purchase", "aggregation": "avg_event", "window_days": 2},
            "denominator": {"fact": "session", "aggregation": "avg_event", "window_days": 2},
        }
    }
    unwindowed = {
        "spend_per_session": {
            **UNIT,
            "type": "ratio",
            "numerator": {"fact": "purchase", "aggregation": "sum", "window_days": None},
            "denominator": {"fact": "session", "aggregation": "count", "window_days": None},
        }
    }
    return {
        label: tried(
            lambda m=metrics: lab({"primary": "spend_per_session"}, mixed(), metrics=m),
            lambda experiment, snapshot: {
                **facts(experiment, snapshot),
                "metric": section(
                    snapshot, render_metric_details(snapshot, metric="spend_per_session")
                ),
            },
        )
        for label, metrics in (("event_average", average), ("unwindowed", unwindowed))
    }


@call("directed.metric_windows", "Open-ended retention and an unwindowed mean in metric details")
def _() -> Any:
    metrics = {
        "came_back": {**LAB_METRICS["came_back"], "threshold_days": 1},
        "sessions": {**LAB_METRICS["sessions"], "window_days": None},
    }
    return tried(
        lambda: lab(
            {"primary": "came_back", "secondaries": ["sessions"]}, mixed(), metrics=metrics
        ),
        lambda experiment, snapshot: {
            **facts(experiment, snapshot),
            "metrics": {
                name: section(snapshot, render_metric_details(snapshot, metric=name))
                for name in ("came_back", "sessions")
            },
        },
    )


@call("directed.reversed_ratio", "Ratios whose control value is negative or near zero")
def _() -> Any:
    def refunds(shift: float) -> dict[str, list[dict[str, Any]]]:
        return {
            "control": [
                {"purchase": -4.0 + i % 3 + shift, "session": 1.0 + i % 2} for i in range(20)
            ],
            "treatment": [
                {"purchase": -2.0 + i % 3 + shift, "session": 1.0 + i % 2} for i in range(20)
            ],
        }

    guarded = {"primary": "spend", "guardrails": [{"metric": "spend_per_session", "margin": 0.1}]}
    return {
        "negative_primary": tried(lambda: lab({"primary": "spend_per_session"}, refunds(0.0))),
        "negative_guardrail": tried(lambda: lab(guarded, refunds(0.0)), facts),
        "near_zero_primary": tried(lambda: lab({"primary": "spend_per_session"}, refunds(3.1))),
    }


@call("directed.margin_on_discovery", "Margins on a primary and a secondary: required improvement")
def _() -> Any:
    return {
        "primary_relative": tried(
            lambda: lab({"primary": {"metric": "spend", "margin": 0.1}}, steady()), brief
        ),
        "secondary_absolute": tried(
            lambda: lab(
                {"primary": "spend", "secondaries": [{"metric": "sessions", "margin_abs": 0.5}]},
                steady(),
            ),
            facts,
        ),
    }


@call("directed.percentile_winsorized", "A mean capped at a pooled percentile")
def _() -> Any:
    capped = {"spend": {**LAB_METRICS["spend"], "winsorization": {"upper_percentile": 0.9}}}
    return tried(lambda: lab({"primary": "spend"}, TWENTY, metrics=capped), brief)


@call("directed.set_geometries", "One-sided rate bounds and relative sets that are not intervals")
def _() -> Any:
    crossing = {
        "control": [-1.0, 1.4, -0.6, 1.1, -0.9, 0.7, 1.3, -0.8],
        "treatment": [2.0, 3.1, 2.4, 1.9, 2.8, 3.3, 2.1, 2.6],
    }
    return {
        "conversion_greater": tried(
            lambda: lab({"primary": "bought", "alternative": "greater"}, mixed()), brief
        ),
        "control_near_zero": tried(lambda: lab({"primary": "spend"}, crossing), brief),
        "both_near_zero": tried(
            lambda: lab(
                {"primary": "spend"},
                {"control": crossing["control"], "treatment": crossing["control"][::-1]},
            ),
            brief,
        ),
    }


@call("directed.hand_built_sparse", "A snapshot stripped of health, overview and history, rendered")
def _() -> Any:
    experiment, snapshot = plain()
    sparse = dataclasses.replace(
        snapshot,
        health=None,
        overview=None,
        overviews={},
        allocation_history=(),
        readout_collection=None,
    )
    return {
        "page": attempt(lambda: page_record(experiment, sparse, whole=False)),
        "sections": sections_record(sparse),
        "csv": attempt(lambda: csv_rows(readout_csv(sparse))),
    }


@call("directed.methods_differ_by_metric", "Views of several metrics whose methods differ")
def _() -> Any:
    plan = {
        "primary": {
            "metric": "spend",
            "decision_method": {"name": "cuped", "variance_reduction": "cuped"},
        },
        "secondaries": ["bought"],
    }
    return tried(
        lambda: prepared(lab_definitions(plan, n_pre_periods=7), with_history(), "lab", config()),
        lambda experiment, snapshot: {
            "rows": snapshot.readout_rows,
            "explore": explore_sections(
                experiment,
                snapshot,
                [*temporal_keys("assigned", None), *temporal_keys("assigned", "spend")],
            ),
            "whole": page_record(experiment, snapshot, whole=False)["wholeExperiment"],
        },
    )


@call("directed.wide_first_date", "Two-date series whose noisy first date leaves the usual range")
def _() -> Any:
    """Six values per series; a series needs four before values out of range are pointed out."""
    noisy = {"control": [8.0, 12.0, 9.0, 14.0], "treatment": [14.0, 10.0, 25.0, 18.0]}
    units = {
        arm: [
            *({"purchase": value, "day": 0} for value in noisy[arm]),
            *({"purchase": base + i % 3, "day": 1} for i in range(30)),
        ]
        for arm, base in (("control", 20.0), ("treatment", 22.0))
    }
    short = {"spend": {**LAB_METRICS["spend"], "window_days": 1}}

    def read(experiment: Any, snapshot: Any) -> Any:
        keep = lambda key: key[1] == "cumulative_lift" and key[2] is None  # noqa: E731
        page = page_record(experiment, snapshot, whole=False)
        return {
            "views": explore_record(experiment, snapshot, keep=keep)["views"],
            "page_explore": page["explore"],
            "page_whole": page["wholeExperiment"],
        }

    return tried(
        lambda: lab({"primary": "spend"}, units, metrics=short, observation_end="2025-03-05"), read
    )


@call("directed.nothing_matured", "No unit's metric window has finished by the cutoff")
def _() -> Any:
    late = {"spend": {**LAB_METRICS["spend"], "window_days": 30}}
    return tried(lambda: lab({"primary": "spend"}, TWENTY, metrics=late), brief)


@call("directed.flat_segment", "A segment whose outcomes never vary has no estimate")
def _() -> Any:
    units = {
        "control": [
            {"purchase": 5.0 if i % 2 else 3.0 + i, "segment": "flat" if i % 2 else "north"}
            for i in range(16)
        ],
        "treatment": [
            {"purchase": 5.0 if i % 2 else 4.0 + i, "segment": "flat" if i % 2 else "north"}
            for i in range(16)
        ],
    }
    breakout = ("events", "segment")
    return tried(
        lambda: lab(
            {"primary": "spend"}, units, breakouts=[{"property": "segment", "source": "events"}]
        ),
        lambda experiment, snapshot: {
            "overview": _overview(snapshot.overview),
            "page": page_record(experiment, snapshot, whole=False)["overview"],
            "segments": explore_sections(
                experiment, snapshot, [("assigned", "segments", None, False, breakout)]
            ),
            "temporal": explore_sections(
                experiment, snapshot, temporal_keys("assigned", None, breakout)
            ),
        },
    )


@call(
    "directed.wrong_design_experiment",
    "load_explore given a switchback or encouragement experiment",
)
def _() -> Any:
    _, snapshot = guide()

    def load(experiment: Any) -> Any:
        return attempt(
            lambda: load_explore(experiment, snapshot=snapshot, metric=None, view="daily_values")
        )

    experiment, reader = _switchback()
    reader.close()
    uptake = {"mechanism": "encouragement", "uptake": {"fact": "visit"}}
    with bound(lab_definitions({"primary": "spend"}, design=uptake), lab_rows(TWENTY), "lab") as (
        encouraged,
        _reader,
        _con,
    ):
        return {"switchback": load(experiment), "encouragement": load(encouraged)}


@call(
    "directed.sequential_ratio_and_caps", "Monitored ratio and capped mean, and an empty first look"
)
def _() -> Any:
    capped = {
        "spend": {**LAB_METRICS["spend"], "winsorization": {"lower_value": 0.0, "upper_value": 9.0}}
    }
    units = sequence_units()
    late = {
        "control": units["control"],
        "treatment": [{**unit, "day": 3} for unit in units["treatment"]],
    }

    def captured(
        plan: Mapping[str, Any], people: Mapping[str, Any], day: int, **options: Any
    ) -> Any:
        definitions = lab_definitions(
            plan, end="2025-03-06", observation_end="2025-03-10", **options
        )
        return tried(
            lambda: prepared(
                definitions,
                lab_rows(people),
                "lab",
                config(),
                before=lambda experiment, reader, _: capture_sequential(
                    experiment, reader, finalized=True, as_of=dt.date(2025, 3, day)
                ),
            ),
            lambda experiment, snapshot: {
                **facts(experiment, snapshot),
                "metric": section(
                    snapshot, render_metric_details(snapshot, metric=snapshot.primary_metric)
                ),
            },
        )

    def refunded(shift: float) -> dict[str, list[dict[str, Any]]]:
        return {
            "control": [{"purchase": -6.0 - i % 4, "day": i % 4} for i in range(60)],
            "treatment": [{"purchase": shift - i % 4, "day": i % 4} for i in range(60)],
        }

    monitored_plan = {"kind": "asymptotic_mean"}
    guarded = {
        "primary": "sessions",
        "guardrails": [{"metric": "spend", "margin": 0.1}],
        "inference": monitored_plan,
    }
    return {
        "control_below_zero": captured(
            {"primary": "spend", "inference": monitored_plan}, refunded(-3.0), 9
        ),
        "control_below_zero_worse": captured(
            {"primary": "spend", "inference": monitored_plan}, refunded(-12.0), 9
        ),
        "guardrail_below_zero": captured(guarded, refunded(-3.0), 9),
        "ratio": captured({"primary": "spend_per_session", "inference": monitored_plan}, units, 9),
        "capped_mean": captured(
            {"primary": "spend", "inference": monitored_plan}, units, 9, metrics=capped
        ),
        "treatment_not_started": captured(
            {"primary": "spend", "inference": monitored_plan}, late, 5
        ),
        "exact_treatment_not_started": captured(
            {"primary": "bought", "inference": {"kind": "always_valid"}}, late, 5
        ),
    }


@call("directed.sequential_triggered", "A monitored plan with a trigger: feed certified or not")
def _() -> Any:
    plan = {"primary": "revenue", "inference": {"kind": "asymptotic_mean"}}
    experiment = shop_experiment("express", plan, exposure="assigned", trigger="reached")
    certified = SourceSnapshotEvidence(
        observation_cutoff_ts=SHOP_CUTOFF, complete_through_by_feed={"events": SHOP_CUTOFF}
    )

    def read(experiment: Any, snapshot: Any) -> Any:
        return {
            **facts(experiment, snapshot),
            "triggered_allocation": snapshot.triggered_allocation,
            "estimates": {
                population: filled(rows)
                for population, rows in snapshot.population_collections.items()
            },
            "page_populations": page_record(experiment, snapshot, whole=False)["populationOptions"],
        }

    def monitored_through(day: int, evidence: Any) -> Any:
        return tried(
            lambda: shop(
                experiment,
                source_snapshot_evidence=evidence,
                before=lambda experiment, reader, _: capture_sequential(
                    experiment, reader, finalized=True, as_of=dt.date(2025, 1, day)
                ),
            ),
            read,
        )

    return {
        "certified": monitored_through(6, certified),
        "feed_not_certified": monitored_through(6, cutoff_evidence()),
    }


@call("directed.triggered_mismatch", "Treatment reaches the trigger more often than control")
def _() -> Any:
    rows = [
        row
        for row in shop_rows()
        if row["event"] != "reach" or row["group_id"] != "control" or row["user_id"][-1] in "05"
    ]
    experiment = shop_experiment(
        "express", {"primary": "revenue"}, exposure="assigned", trigger="reached"
    )
    return tried(
        lambda: prepared(
            shop_definitions(experiment),
            {"events": rows},
            "express",
            config(),
            source_snapshot_evidence=cutoff_evidence(),
        ),
        lambda experiment, snapshot: {
            "triggered_allocation": snapshot.triggered_allocation,
            **facts(experiment, snapshot),
            "page": page_record(experiment, snapshot, whole=False),
        },
    )


@call("directed.hand_built_empty", "A snapshot with no headline rows at all, rendered")
def _() -> Any:
    experiment, snapshot = plain()
    empty = dataclasses.replace(
        snapshot,
        estimates=(),
        readout_rows=(),
        readout_collection=None,
        population_estimates={},
        population_collections={},
        overview=None,
        overviews={},
        explore={},
    )
    return {
        "page": attempt(lambda: page_record(experiment, empty, whole=False)),
        "sections": sections_record(empty),
        "header_assigned": attempt(
            lambda: section(empty, render_header(empty, population="assigned"))
        ),
        "csv": downloads_record(empty),
        "added_metric": _stripped_added_metric(),
    }


def _stripped_added_metric() -> Any:
    """An added metric's details when the overview, or only its own cells, are gone."""
    _, snapshot = checkout()
    without = dataclasses.replace(snapshot, overview=None, overviews={})
    unread = dataclasses.replace(snapshot, explore={})
    return {
        "no_overview": attempt(
            lambda: section(without, render_metric_details(without, metric="orders"))
        ),
        "no_views": attempt(
            lambda: section(unread, render_metric_details(unread, metric="orders"))
        ),
    }


@call("directed.empty_view_rendered", "render_explore given a view with every row filtered out")
def _() -> Any:
    experiment, snapshot = checkout()
    country = ("events", "country")

    def rendered(view: str, breakout: Any = None) -> Any:
        loaded = load_explore(
            experiment, snapshot=snapshot, metric=None, view=view, breakout=breakout
        ).filter(lambda row: False)
        return section(snapshot, render_explore(snapshot, loaded, metric=None, view=view))

    return {
        "cumulative_lift": attempt(lambda: rendered("cumulative_lift")),
        "daily_values": attempt(lambda: rendered("daily_values")),
        "segments": attempt(lambda: rendered("segments", country)),
    }


@call("directed.incomplete_family", "A secondary without an estimate leaves its family incomplete")
def _() -> Any:
    units = {
        arm: [{**unit, "session": 2.0 if arm == "control" else 3.0} for unit in people]
        for arm, people in family_units().items()
    }
    return tried(lambda: lab({"primary": "spend", "secondaries": ["bought", "sessions"]}, units))


@call(
    "directed.group_totals_unavailable", "Group totals past the float range, and a zero denominator"
)
def _() -> Any:
    def grouped(experiment: Any, snapshot: Any) -> Any:
        return {
            **facts(experiment, snapshot),
            "metric": section(
                snapshot, render_metric_details(snapshot, metric=snapshot.primary_metric)
            ),
            "group_csv": csv_rows(group_data_csv(snapshot), snapshot),
        }

    huge = {
        "control": [1e307 * (1 + i / 50) for i in range(24)],
        "treatment": [1.2e307 * (1 + i / 50) for i in range(24)],
    }
    no_sessions = {
        "control": [{"purchase": 2.0 + i % 3, "session": 0.0} for i in range(12)],
        "treatment": [{"purchase": 3.0 + i % 3, "session": 1.0 + i % 2} for i in range(12)],
    }
    return {
        "median_of_huge_values": tried(lambda: lab({"primary": "typical_spend"}, huge), grouped),
        "zero_denominator": tried(
            lambda: lab({"primary": "spend_per_session"}, no_sessions), grouped
        ),
    }


@call("directed.conversion_decrease", "A rate that should fall, tested one-sided for a decrease")
def _() -> Any:
    fewer = {"bought": {**LAB_METRICS["bought"], "preferred_direction": "decrease"}}
    swapped = {"control": mixed()["treatment"], "treatment": mixed()["control"]}
    return tried(
        lambda: lab({"primary": "bought", "alternative": "less"}, swapped, metrics=fewer), brief
    )


@call("directed.guardrail_without_margin", "A guardrail with no margin, and margins at their edge")
def _() -> Any:
    def one(guardrail: Any) -> Any:
        return tried(lambda: lab({"primary": "spend", "guardrails": [guardrail]}, steady()), facts)

    return {
        "no_margin": one("sessions"),
        "margin_zero": one({"metric": "sessions", "margin": 0.0}),
        "margin_one": one({"metric": "sessions", "margin": 1.0}),
        "margin_below_one": one({"metric": "sessions", "margin": 0.999}),
    }


@call("directed.direction_not_declared", "Metrics that declare no preferred direction, or neutral")
def _() -> Any:
    def one(**changed: Any) -> Any:
        metric = {k: v for k, v in LAB_METRICS["spend"].items() if k != "preferred_direction"}
        return tried(
            lambda: lab({"primary": "spend"}, TWENTY, metrics={"spend": {**metric, **changed}}),
            lambda experiment, snapshot: {
                **facts(experiment, snapshot),
                "metric": section(snapshot, render_metric_details(snapshot, metric="spend")),
                "page_primary": page_record(experiment, snapshot, whole=False)["primary"],
            },
        )

    return {"omitted": one(), "neutral": one(preferred_direction="neutral")}


@call(
    "directed.interactions_of_another_reader",
    "An interaction attachment used with another focal reader",
)
def _() -> Any:
    example = interaction_example()
    with TemporaryDirectory() as directory:
        with example.open_example(Path(directory, "a"), combinations=False) as opened:
            from increment.overlap import prepare_interactions

            attached = prepare_interactions(
                opened.experiment, opened.reader, history=opened.history, cutoff=opened.cutoff
            )
            with example.open_example(
                Path(directory, "b"), focal="quick_filters", combinations=False
            ) as other:
                return tried(
                    lambda: (
                        other.experiment,
                        prepare(
                            other.experiment, other.reader, other.config, interactions=attached
                        ),
                    ),
                    interaction_record,
                )


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:], CALLS, __doc__))
