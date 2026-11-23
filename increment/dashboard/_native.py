"""Native CoefTable rendering with explicit metric identity.

The browser needs to know which declared metric a row label belongs to, and the rendered label
cannot say: estimand, population and scale qualifiers are appended to it, humanised labels can
repeat, and a metric name may be hostile text. The renderer therefore pairs each row label with
the original model key *before* HTML exists and emits the key as ``data-inc-metric`` on a span
inside the label cell. Nothing downstream recovers a key from label text.

Everything that touches CoefTable internals lives here: the label formatter and the collapsible
transform that ``CoefTable.as_raw_html`` applies, and the Forest/column adjustments the
dashboard needs. ``_html`` sees only the functions below.
"""

from __future__ import annotations

import html
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields, replace
from typing import TYPE_CHECKING, Any, Literal

import coeftable as ct
import narwhals as nw
import pandas as pd
from coeftable.collapsible import make_collapsible
from coeftable.frame import SPLIT_JOINER
from coeftable.labels import ROW_LABEL
from great_tables import loc, style

from increment.dashboard._format import guardrail_text
from increment.dashboard._theme import coeftable_theme
from increment.tables import readout_table

if TYPE_CHECKING:
    from coeftable.spec import Cell, Footer, Prepared, Scan
    from great_tables import GT
    from great_tables._gt_data import FormatFn, FormatterSkipElement

    from increment.dashboard._theme import DashboardTheme

__all__ = [
    "append_diagnostics",
    "native_html",
    "readout_native",
    "resize_forest",
    "row_metrics",
]

METRIC_ATTRIBUTE = "data-inc-metric"


def row_metrics(table: ct.CoefTable, keys: Sequence[object]) -> dict[str, str]:
    """Map each row label of ``table`` to the one model key it stands for.

    ``keys[i]`` is the original metric key of the table's ``i``-th input row. A label shared by
    rows of different metrics would make one cell stand for two metrics, so it gets no identity
    rather than an arbitrary one.
    """
    assert table.rows is not None
    labels = nw.from_native(table.data, eager_only=True)[table.rows].to_list()
    assert len(labels) == len(keys), "metric keys must align with the table's input rows"
    metrics: dict[str, str | None] = {}
    for label, key in zip(labels, keys, strict=True):
        label, key = str(label), str(key)
        metrics[label] = key if metrics.get(label, key) == key else None
    return {label: key for label, key in metrics.items() if key is not None}


def row_references(
    table: ct.CoefTable, keys: Sequence[Sequence[str]]
) -> dict[str, tuple[str, ...]]:
    """Retain every result represented by a native row, including split methods."""
    assert table.rows is not None
    labels = nw.from_native(table.data, eager_only=True)[table.rows].to_list()
    assert len(labels) == len(keys), "result references must align with input rows"
    references: dict[str, list[str]] = {}
    for label, identities in zip(labels, keys, strict=True):
        references.setdefault(str(label), []).extend(identities)
    return {label: tuple(dict.fromkeys(values)) for label, values in references.items()}


def _metric_label(
    metrics: Mapping[str, str],
    guardrails: Mapping[str, str],
    labels: Mapping[str, str],
    references: Mapping[str, Sequence[str]],
) -> FormatFn:
    """The row-label formatter, wrapping each identified label in its metric key."""
    formatter = ROW_LABEL.html
    assert formatter is not None

    def to_html(text: Any) -> str | FormatterSkipElement:
        raw = html.unescape(text) if isinstance(text, str) and text else None
        display = html.escape(labels[raw]) if raw is not None and raw in labels else text
        label = formatter(display)
        # Row keys reach the formatter entity-escaped (blank on a repeated key).
        key = metrics.get(raw) if raw is not None else None
        if key is None or not isinstance(label, str) or not label:
            return label
        boundary = guardrails.get(html.unescape(text), "")
        note = (
            '<small class="inc-dashboard-guardrail">'
            '<span class="inc-dashboard-guardrail-label">Guardrail</span>'
            f"{html.escape(boundary.removeprefix('Guardrail'))}</small>"
            if boundary
            else ""
        )
        identities = html.escape(json.dumps(references.get(raw, ())), quote=True)
        return (
            f'<span {METRIC_ATTRIBUTE}="{html.escape(key, quote=True)}" '
            f'data-inc-result-refs="{identities}">{label}</span>{note}'
        )

    return to_html


def _native_gt(table: ct.CoefTable) -> GT:
    """Keep native body colors in the active dashboard palette."""
    return (
        table.gt()
        .tab_options(table_background_color="inherit")
        .tab_style(style=style.text(color=table.theme.text), locations=loc.body())
    )


def native_html(
    table: ct.CoefTable,
    metrics: Mapping[str, str],
    *,
    labels: Mapping[str, str] | None = None,
    references: Mapping[str, Sequence[str]] | None = None,
) -> str:
    """``table`` as an HTML fragment whose identified row labels carry ``data-inc-metric``."""
    rendered = _native_gt(table)
    html_columns = [
        column.label
        for column in table.columns
        if isinstance(column, ct.Passthrough)
        and (column.label, column.column)
        in {("Diagnostics", "_uncertainty_diagnostics"), ("Trajectory", "Trajectory")}
    ]
    if html_columns:
        if table.split_columns is not None:
            splits = nw.from_native(table.data, eager_only=True)[table.split_columns].unique()
            html_columns = [
                label if split is None else f"{split}{SPLIT_JOINER}{label}"
                for split in splits.to_list()
                for label in html_columns
            ]
        # Generated HTML already escapes data; do not reinterpret it as units or Markdown.
        rendered = rendered.fmt(lambda value: value, columns=html_columns)
    if table.rows is not None and (metrics or labels):
        rows = nw.from_native(table.data, eager_only=True)
        guardrails = {
            str(row[table.rows]): guardrail_text(row) for row in rows.iter_rows(named=True)
        }
        rendered = rendered.fmt(
            _metric_label(metrics, guardrails, labels or {}, references or {}), columns=table.rows
        )
    markup = rendered.as_raw_html()
    return make_collapsible(markup) if table.collapsible_groups else markup


def readout_native(
    rows: Sequence[dict[str, Any]], **options: Any
) -> tuple[ct.CoefTable, dict[str, str]]:
    """``readout_table`` for ``rows`` plus the identity of each label it renders.

    ``rows`` are readout row mappings; ``options`` pass through to ``readout_table``.
    """
    table = readout_table(list(rows), **options)
    _mark_lift_caveats(table)
    return table, row_metrics(table, [row["metric"] for row in rows])


def append_diagnostics(table: ct.CoefTable) -> None:
    """Append captured, row-specific disclosures as a native HTML column."""
    data = nw.from_native(table.data, eager_only=True)
    column = "_uncertainty_diagnostics"
    if column in data.columns and any(data[column].to_list()):
        table.columns = (*table.columns, ct.Passthrough("Diagnostics", column))


def _mark_lift_caveats(table: ct.CoefTable) -> None:
    """Bind caveat footnotes to the estimate they qualify."""
    data = nw.from_native(table.data, eager_only=True)
    if "__result_markers" not in data.columns:
        return
    markers = data["__result_markers"].to_list()
    if not any(markers):
        return
    absolute_rows = (
        [scale == "absolute" for scale in data["value_scale"].to_list()]
        if "value_scale" in data.columns
        else [False] * len(markers)
    )

    def marked(column: ct.Estimate) -> ct.Estimate:
        absolute = column.label == "Lift (absolute)"

        class CaveatMarkedEstimate(ct.Estimate):
            def cell(self, ctx: Any) -> str:
                rendered = super().cell(ctx)
                marker = markers[ctx.index]
                if marker and absolute_rows[ctx.index] == absolute:
                    return f"{rendered}<sup>{html.escape(marker)}</sup>"
                return rendered

        return CaveatMarkedEstimate(
            **{field.name: getattr(column, field.name) for field in fields(column)}
        )

    table.columns = tuple(
        marked(column)
        if isinstance(column, ct.Estimate) and column.label in {"Lift %", "Lift (absolute)"}
        else column
        for column in table.columns
    )


def resize_forest(table: ct.CoefTable, *, width: int, height: int) -> None:
    """Give every Forest column the theme's chart size."""
    table.columns = tuple(
        replace(column, width=width, height=height) if isinstance(column, ct.Forest) else column
        for column in table.columns
    )


type InteractionTone = Literal["favorable", "unfavorable", "neutral", "detected"]


@dataclass(frozen=True, slots=True)
class InteractionNativeRow:
    """An identified row with stored numbers and an escaped label fragment."""

    key: str
    label_html: str
    estimate: float | None
    lower: float | None
    upper: float | None
    status: str
    tone: InteractionTone
    suffix: str
    conditioning: str | None = None


@dataclass(frozen=True)
class _InteractionEstimate(ct.Estimate):
    suffixes: tuple[str, ...] = ()
    compact_rows: tuple[InteractionNativeRow, ...] = ()

    def cell(self, ctx: Cell) -> str:
        if self.compact_rows:
            return self._compact_cell(ctx)
        if suffix := self.suffixes[ctx.index]:
            return ct.Estimate.cell(
                replace(self, fmt=lambda value: f"{self.fmt(value)}{suffix}"), ctx
            )
        return super().cell(ctx)

    def _compact_cell(self, ctx: Cell) -> str:
        row = self.compact_rows[ctx.index]
        if row.estimate is None:
            return html.escape(row.status)
        point = self.fmt(row.estimate)
        detail = (
            f"Interval: {self.fmt(row.lower)} to {self.fmt(row.upper)}"
            if row.lower is not None and row.upper is not None
            else "No interval"
        )
        if row.status:
            detail += f". {row.status}"
        return (
            f'<span class="inc-combination-point inc-interaction-{row.tone}" tabindex="0" '
            f'aria-label="{html.escape(f"{point}. {detail}", quote=True)}" '
            f'data-inc-interval="{html.escape(detail, quote=True)}">{html.escape(point)}</span>'
        )


@dataclass(frozen=True)
class _InteractionForest(ct.Forest):
    tones: tuple[InteractionTone, ...] = ()

    def prepare(self, scan: Scan) -> Prepared:
        # Only the plot uses normalized coordinates; Estimate displays the stored numbers.
        source = ct.Estimate(self.of, "plot_point", ci=("plot_lower", "plot_upper"))
        return super().prepare(replace(scan, columns=(source,)))

    def cell(self, ctx: Cell) -> str:
        tone = self.tones[ctx.index]
        theme = replace(ctx.theme, neutral=ctx.theme.muted) if tone == "neutral" else ctx.theme
        role = "neutral" if tone == "detected" else tone
        return _decorative_svg(super().cell(replace(ctx, theme=theme, color_rule=lambda *_: role)))

    def footer(self, ctx: Footer) -> str | None:
        markup = super().footer(ctx)
        return _decorative_svg(markup) if markup is not None else None


def _decorative_svg(markup: str) -> str:
    return markup.replace("<svg ", '<svg aria-hidden="true" focusable="false" ', 1)


def interaction_native(
    rows: Sequence[InteractionNativeRow],
    *,
    row_heading: str,
    estimate_heading: str,
    extent: float,
    number: Callable[[float], str],
    axis_number: Callable[[float], str],
    theme: DashboardTheme,
    assignment_columns: tuple[str, ...] = (),
) -> str:
    """Render stored points and bounds on the same zero-centered metric axis."""
    state_keys = tuple(f"assignment_{i}" for i in range(len(assignment_columns)))
    assignment = {
        key: [
            _assignment_dot(name, row.conditioning[index]) if row.conditioning is not None else ""
            for row in rows
        ]
        for index, (key, name) in enumerate(zip(state_keys, assignment_columns, strict=True))
    }
    points, lower, upper = (
        [getattr(row, field) for row in rows] for field in ("estimate", "lower", "upper")
    )
    plotted_points = [point / extent if point is not None else None for point in points]
    # A point with no interval is a marker, not a bar with two open ends.
    data = pd.DataFrame(
        {
            **assignment,
            "row_key": [row.key for row in rows],
            "point": points,
            "lower": lower,
            "upper": upper,
            "plot_point": plotted_points,
            "plot_lower": [
                bound / extent if bound is not None else point
                for bound, point in zip(lower, plotted_points, strict=True)
            ],
            "plot_upper": [
                bound / extent if bound is not None else point
                for bound, point in zip(upper, plotted_points, strict=True)
            ],
            "status": [
                f'<span class="inc-interaction-{row.tone}">{html.escape(row.status)}</span>'
                for row in rows
            ],
        }
    )
    estimate = _InteractionEstimate(
        estimate_heading,
        "point",
        ci=("lower", "upper"),
        fmt=number,
        ci_style=ct.CIStyle(layout="value_only" if state_keys else "stacked"),
        compact_rows=tuple(rows) if state_keys else (),
        suffixes=tuple(row.suffix for row in rows),
    )
    forest = _InteractionForest(
        "Interval plot",
        of=estimate.label,
        ylim=(-1.0, 1.0),
        width=theme.charts.segment_forest_width,
        height=28 if state_keys else theme.charts.segment_forest_height,
        axis_fmt=lambda tick: axis_number(tick * extent),
        tones=tuple(row.tone for row in rows),
    )
    table = ct.CoefTable(
        data,
        rows="row_key",
        columns=(
            (*[ct.Passthrough(key, key) for key in state_keys], forest, estimate)
            if state_keys
            else (estimate, forest, ct.Passthrough("Status", "status"))
        ),
        theme=coeftable_theme(theme),
    )
    if state_keys:
        return (
            _native_gt(table)
            .cols_hide(columns="row_key")
            .cols_label(
                cases={
                    **{
                        key: html.escape(label)
                        for key, label in zip(state_keys, assignment_columns, strict=True)
                    },
                    forest.label: "Effect",
                }
            )
            .fmt(lambda value: value, columns=[*state_keys, forest.label, estimate.label])
            .as_raw_html()
        )
    labels = {row.key: row.label_html for row in rows}
    return (
        _native_gt(table)
        .cols_label(row_key=row_heading)
        .fmt(lambda key: labels.get(key, ""), columns="row_key")
        .fmt(lambda value: value, columns=["Status", "Interval plot", estimate.label])
        .as_raw_html()
    )


def _assignment_dot(experiment: str, bit: str) -> str:
    on = bit == "1"
    label = html.escape(f"{experiment} {'on' if on else 'off'}", quote=True)
    return (
        f'<span class="inc-assignment-dot" role="img" aria-label="{label}" title="{label}" '
        f'data-inc-assignment="{bit}">'
        f"{'●' if on else '○'}</span>"
    )
