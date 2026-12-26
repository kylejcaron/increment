"""The adapter of the saved calls with a statistic of the user's own: ``run(comparisons=)`` as
``incr.custom``. The script's classes run unchanged; their rows are compared under today's names."""

import datetime
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import astuple, dataclass
from numbers import Real

import narwhals.stable.v2 as nw
import pyarrow as pa

from . import plain_support as plain
from . import today_support as today
from .compare_support import FREE, LeftOut, NotExpressible, Outcome, outside
from .days_support import Days
from .plain_support import _calls as calls
from .plain_support import as_day
from .today_support import Bound, Ran

GRAINS = {"run": "total", "daily": "daily", "asof": "asof"}
NUMBERS = ("estimate", "p_value", "lower", "upper", "level")
SKIPPED_CALLS = {
    **calls("unit: warehouse", "ingress.warehouse_days"),
    **calls("unit: store", "guide.store_builtins_only"),
    **calls(
        "today only: the answers and rows as objects",
        "options.result_holders module.results_from_rows state.result_round_trips",
    ),
}


@dataclass(frozen=True)
class ComparisonResult:
    estimate: object = None
    p_value: object = None
    lower: object = None
    upper: object = None
    level: object = None

    def __post_init__(self) -> None:
        """Today turns each number into a float; what is no number is refused by the call here."""
        for name, value in vars(self).items():
            if isinstance(value, Real) and not isinstance(value, bool):
                object.__setattr__(self, name, float(value))


@dataclass(frozen=True)
class ComparisonUnavailable:
    reason: object


class Named:
    """The class's name, until the class or the instance gives another."""

    def __get__(self, one: object, owner: type) -> str:
        return owner.__name__


class UnitComparison:
    grains = frozenset(GRAINS.values())
    name = Named()

    def answers(self, units: Mapping, control: str, order: Sequence[str], *, ever: bool) -> object:
        """The class asked as today asks it: a frame of text ids, arms in the order declared."""
        value = (units["value"] != 0) * 1.0 if ever else units["value"]
        texts = {
            f"{name}_id": pa.array(map(str, units[of]), pa.string()) for name, of in IDS.items()
        }
        frame = nw.from_native(pa.table({**texts, "value": value}), eager_only=True)
        there = set(map(str, units["arm"])) - {control}
        arms = [arm for arm in order if arm in there] or sorted(there)
        given = self.evaluate(frame, control=control, treatments=tuple(arms))
        return {arm: answer(one) for arm, one in given.items()} if type(given) is dict else given


_EVER = "CORE.md: a conversion by day is ever, however many days have a 1"
ALLOWED = {
    "directed.conversion_on_several_days": {r"\$raised": _EVER},
    "options.result_values": {r"^result\.mapping\.": "reports/custom.md: a dict is an answer"},
}
IDS = {"unit": "unit", "group": "arm"}


class PairwiseComparison(UnitComparison):
    def evaluate(self, units: nw.DataFrame, *, control: str, treatments: Sequence[str]) -> dict:
        def values(arm: str) -> object:
            return units.filter(nw.col("group_id") == arm)["value"].to_numpy().copy()

        return {arm: self.compare(values(arm), values(control)) for arm in treatments}


def answer(given: object) -> object:
    if isinstance(given, ComparisonUnavailable):
        return {"reason": given.reason}
    if not isinstance(given, ComparisonResult):
        return given
    named = zip(
        ("estimate", "p_value", "lower", "upper", "confidence"), astuple(given), strict=True
    )
    return {name: value for name, value in named if value is not None}


class Comparisons(list):
    def __getattr__(self, name: str) -> object:
        raise AttributeError(name) if name.startswith("__") else LeftOut(f"today only: {name}")


class Read(Ran):
    def to_frame(self, **options: object) -> object:
        frame = nw.from_native(super().to_frame(**options))
        return frame.with_columns(nw.col("date").alias("ds")).to_native()


class Today(plain.Today):
    ComparisonResult, ComparisonUnavailable = ComparisonResult, ComparisonUnavailable
    UnitComparison, PairwiseComparison = UnitComparison, PairwiseComparison
    InvalidRequestError = property(lambda self: self.impl.IncrError)

    def bound(self, source: Callable, metrics: object, frame: object, plan: object, **of) -> tuple:
        bound, reader = super().bound(source, metrics, frame, plan, **of)

        def custom(built: list, trend: str | None) -> object:
            data, keywords = source(built)
            words = {} if trend is None else {"trend": trend}
            try:
                return self.attempt(self.impl.analyze, data, **keywords, **words)
            except self.impl.IncrError as refused:
                refused.context = {"reason": ""}  # the script reads it, and it is not compared
                raise

        bound.custom, bound.daily = custom, "date" in source([])[1]
        bound.specs = {one.name: one.given for one in self.specs(metrics, frame)}
        design = source([])[1].get("design")
        bound.order = [str(arm) for arm in getattr(design, "allocation", None) or ()]
        return bound, reader

    def run(self, bound: Bound, reader: Bound, *, comparisons=None, **given: object) -> Ran:
        if given.pop("capture", None) is not None:
            raise LeftOut("unit: sequential")
        if given.get("run_id") == "":
            raise NotExpressible("run(run_id=<empty>)")
        ran = Read(super().run(bound, reader, **given).parts)
        ran.comparisons = Comparisons()
        if comparisons is None:
            return ran
        asked = comparisons if isinstance(comparisons, Mapping) else {}
        whole = asked and all(
            isinstance(items, (list, tuple)) and items for items in asked.values()
        )
        if not whole or not set(asked) <= set(given.get("metrics") or bound.names):
            raise NotExpressible(
                "run(comparisons=): a choice that is no list of statistics by metric"
            )
        found = [
            row
            for view in given.get("views") or bound.views
            if view.view != "breakout" and not view.segment
            for row in self.compared(bound, asked, view)
        ]
        if not found:
            raise NotExpressible("run(comparisons=): no view that the statistic is for")
        ran.comparisons.extend(found)
        return ran

    def compared(self, bound: Bound, asked: Mapping, view: today.View) -> list[dict]:
        """The rows of one view, under today's names."""
        grain, built = GRAINS[view.view], []
        for metric, items in asked.items():
            spec = bound.specs[metric]
            kind = spec.get("type", "mean")
            if kind not in ("mean", "conversion"):
                raise NotExpressible(f"a statistic of a {kind}")
            words = {
                "missing": plain.MISSING.get(spec.get("missing", "error"), spec.get("missing"))
            }
            if spec.get("window_days") is not None:
                words["days"] = spec["window_days"]
            ever = bound.daily and kind == "conversion"
            for item in items:
                grains = getattr(item, "grains", None)
                named = isinstance(getattr(item, "name", None), str) and item.name
                known = isinstance(grains, (set, frozenset)) and grains <= {*GRAINS.values()}
                if not (named and known and isinstance(item, UnitComparison)):
                    raise NotExpressible("a statistic that is none of today's classes")
                if grain in item.grains:
                    ask = lambda units, control, item=item, ever=ever: item.answers(  # noqa: E731
                        units, control, bound.order, ever=ever
                    )
                    column = spec.get("value_column") or metric
                    name = f"{metric}|{item.name}"
                    words |= {"takes": "units", "name": name}
                    built.append(self.attempt(self.impl.custom, column, ask, **words))
        rows = bound.custom(built, view.trend).rows if built else ()
        order = [one.name for one in built]
        rows = sorted(rows, key=lambda row: order.index(row.metric))
        return [today_row(row, grain) for row in rows]


class Compared(dict):
    def __getattr__(self, name: str) -> object:
        if name in self or name.startswith("__"):
            return self[name]
        raise LeftOut(f"today only: {name}")


def today_row(row: object, grain: str) -> Compared:
    metric, _, comparison = row.metric.partition("|")
    out = {"metric": metric, "comparison": comparison, "view": grain, "segment": None}
    lost = row.reason in ("no_units", "no_values")
    known = {"not_finite": "non_finite_result", "not_stated": None, None: None}
    empty = "empty_arm" if row.n_control else "empty_control"
    why = empty if lost else known.get(row.reason, "author_unavailable")
    numbers = (row.effect, row.p_value, row.effect_lower, row.effect_upper, row.confidence)
    numbers = [None if one is None else float(one) for one in numbers]  # as given, NumPy's too
    ds = row.date and datetime.datetime.combine(row.date, datetime.time())
    return Compared(
        out,
        **{"population": "assigned", "ds": ds, "control": row.control_arm, "treatment": row.arm},
        **{"n_control": row.n_control, "n_treatment": row.n_treatment},
        **dict(zip(NUMBERS, numbers, strict=True)),
        **{
            "unavailable_reason": why,
            "detail": row.reason if why == "author_unavailable" else None,
        },
    )


BRIEF = re.compile(  # a row on one line, as the script writes it where a call is about order
    r"(?P<metric>.*?) \| (?P<comparison>.*?) \| (?P<view>\w+) \| segment=(?P<segment>.*?) \| "
    r"(?P<population>\w+) \| ds=(?P<ds>.*?) \| (?P<treatment>.*?) \| "
    r"n=(?P<n_control>\w+)/(?P<n_treatment>\w+) \| estimate=(?P<estimate>\S+) \| "
    r"p=(?P<p_value>\S+) \| interval=\[(?P<lower>\S+), (?P<upper>\S+)\]@(?P<level>\S+) \| "
    r"(?P<unavailable_reason>\w+) \| detail=(?P<detail>.*)",
    re.DOTALL,
)


def spelled_out(flat: Mapping) -> dict:
    """The recorded fields, with each row that is written on one line as its fields."""
    out = {}
    for key, value in flat.items():
        found = BRIEF.fullmatch(value) if isinstance(value, str) else None
        for name, text in found.groupdict().items() if found else ():
            text = re.sub(r"^np\.\w+\((.*)\)$", r"\1", text)
            number = f"float:{text}" if name in NUMBERS or name.startswith("n_") else text
            out[f"{key}.{name}"] = None if text == "None" else number
        if not found:
            out[key] = value
    return out


class Custom(Days):
    name, adapter, skipped, allowed = "custom_comparisons", Today, SKIPPED_CALLS, ALLOWED
    key = ("metric", "comparison", "view", "treatment", "ds")
    columns = {
        **dict.fromkeys(NUMBERS, "number"),
        **dict.fromkeys(("n_control", "n_treatment"), "count"),
        **dict.fromkeys(("unavailable_reason", "detail"), "label"),
    }
    rows = re.compile(rf"^(.*)\[(\d+)\]\.({'|'.join(BRIEF.groupindex)}|control)$")
    outside = [
        *outside(
            (r"\.(seen|units|calls)\b", True, "what a class is handed"),
            (r"\.(returned\b.*|asked\[\d+\]|code)$", False, "refusal code and context"),
            (r"\.survives\.", True, "today only: a copy of a refusal"),
            (r"\.cause\b", False, "the error under a refusal"),
            (
                r"\.(builtin_days\b.*|name|seen_order_equal)$",
                False,
                "how today spells or orders it",
            ),
            (r"calls_so_far$|\.(first|second|third|fourth|fifth)\w*\b", True, "how often it asks"),
            (r"^result\.(closed_reader|not_a_reader)\b", True, "today only: an open reader"),
            (r"^result\.daily_both\b", True, "today only: a view of two columns"),
            (r"\]\.(metric|comparison|view|segment|population|ds|treatment)$", False, "a key"),
            (r"\]\.(\$type|notes|multiplicity_status|view_hash)$", False, "other column"),
        ),
        *Days.outside,
    ]

    def compare(self, saved: Mapping, new: Mapping, *more: object) -> Outcome:
        return super().compare(spelled_out(saved), spelled_out(new), *more)

    def expected(self, saved: Mapping, site: str, rows: dict[int, dict]) -> dict[int, dict]:
        """Without the rows by segment or under a trigger, to which today gives no numbers."""
        kept = {}
        for index, row in rows.items():
            if row["view"] != "breakout" and row["population"] == "assigned":
                own = row["unavailable_reason"] == "author_unavailable"
                kept[index] = {**row, "detail": row.get("detail") if own else FREE}
        return kept

    def _keys(self, row: Mapping) -> tuple:
        return tuple(as_day(row.get(name)) if name == "ds" else row.get(name) for name in self.key)

    def met(self, row: Mapping, new: Mapping) -> Mapping:
        return row

    def surplus(self, new: Mapping) -> None:
        """No row is there that today does not have."""

    def check_table(self, *_: object) -> None:
        """No verdict and no notes: a statistic of one's own decides nothing."""

    def check_row(self, *_: object) -> None:
        """Its reason is a column here."""


UNIT = Custom()
