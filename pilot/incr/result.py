"""The rows of an analysis, as estimates, dictionaries or a dataframe."""

from collections.abc import Iterator
from dataclasses import dataclass
from importlib.util import find_spec

import narwhals as nw

from incr.errors import InvalidArgument
from incr.estimate import Estimate, Interval

BACKENDS = ("polars", "pandas", "pyarrow")
DEFAULT = ("metric", "segment", "arm", "n_control", "n_treatment", "control", "treatment")
DEFAULT += ("lift", "lift_lower", "lift_upper", "p_value", "reason")
FULL = (*DEFAULT, "control_arm", "diff", "diff_lower", "diff_upper", "diff_se", "diff_df", "level")
COLUMNS = {"default": DEFAULT, "full": FULL}
# Columns whose type is fixed; segment, arm and control_arm take the type of the data's labels.
TYPES = dict.fromkeys(FULL, nw.Float64) | dict.fromkeys(("metric", "reason"), nw.String)
TYPES |= dict.fromkeys(("n_control", "n_treatment"), nw.Int64)
LABELS = ("segment", "arm", "control_arm")


def _check_option(field: str, value: object, allowed: tuple[str, ...]) -> None:
    """Refuse a value that is not one of the options."""
    if value not in allowed:
        route = f"pass {field} as one of {', '.join(allowed)}"
        raise InvalidArgument(
            "invalid_option",
            field=field,
            value=value,
            allowed=allowed,
            route=route,
            reason=f"{field} must be one of the options",
        )


def _flat(row: Estimate) -> dict:
    """One estimate as a dictionary of every column, in column order."""
    lift = row.lift_interval or Interval(None, None, None)
    diff = row.diff_interval or Interval(None, None, None)
    return {
        "metric": row.metric,
        "segment": row.segment,
        "arm": row.arm,
        "n_control": row.n_control,
        "n_treatment": row.n_treatment,
        "control": row.control_level,
        "treatment": row.treatment_level,
        "lift": row.lift,
        "lift_lower": lift.lower,
        "lift_upper": lift.upper,
        "p_value": row.p_value,
        "reason": row.reason,
        "control_arm": row.control,
        "diff": row.diff,
        "diff_lower": diff.lower,
        "diff_upper": diff.upper,
        "diff_se": row.diff_se,
        "diff_df": row.diff_df,
        "level": diff.level,
    }


@dataclass(frozen=True, slots=True)
class Result:
    """The estimates of an analysis: one row per metric, segment and non-control arm."""

    rows: tuple[Estimate, ...]
    backend: str | None = None

    def __iter__(self) -> Iterator[Estimate]:
        """The rows in order."""
        return iter(self.rows)

    def __len__(self) -> int:
        """The number of rows."""
        return len(self.rows)

    def to_dicts(self, detail: str = "default") -> list[dict]:
        """One dictionary per row, keyed by column name; detail is "default" or "full"."""
        _check_option("detail", detail, tuple(COLUMNS))
        flat = map(_flat, self.rows)
        return [{name: row[name] for name in COLUMNS[detail]} for row in flat]

    def to_frame(self, detail: str = "default", backend: str | None = None) -> object:
        """A dataframe of the rows, in the analyzed data's library unless a backend is named."""
        rows = self.to_dicts(detail)
        backend = backend or self.backend or next(filter(find_spec, BACKENDS), None)
        _check_option("backend", backend, BACKENDS)
        columns = {name: [row[name] for row in rows] for name in COLUMNS[detail]}
        # A column holds one type, so labels of several types are written as text.
        mixed = [name for name in LABELS if len({type(v) for v in columns.get(name, ())}) > 1]
        columns |= {name: list(map(str, columns[name])) for name in mixed}
        frame = nw.from_dict(columns, backend=backend)
        typed = [nw.col(name).cast(TYPES[name]) for name in columns if name not in LABELS]
        return frame.with_columns(typed).to_native()
