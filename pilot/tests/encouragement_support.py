"""The adapter of the encouragement's saved calls: the plain one with a column that says who took
the treatment up. A saved row is one effect: of being encouraged (``itt``), on uptake
(``compliance``) or on those the encouragement moved (``late``)."""

import re
from collections.abc import Callable, Mapping, Sequence

import narwhals as nw

from . import plain_support as plain
from . import today_support as today
from .compare_support import FREE, NotExpressible, number, outside
from .days_support import Days
from .plain_support import COLUMNS, finding
from .plain_support import _calls as calls
from .today_support import Bound, Declared, Ran, View

ESTIMANDS = {"itt": "itt", "compliance": "uptake", "late": "late"}
SKIPPED_CALLS = {
    **calls("source: moments file", "state.saved_moments state.saved_moments_sources"),
    **calls("unit: sequential", "advisory.monitoring"),
    **calls(
        "internal: a function a user no longer reaches",
        "directed.compliance_state estimator.estimate_compliance estimator.estimate_encouragement "
        "estimator.moments_edited estimator.sequential estimator.suppressed_late_rows "
        "directed.estimator_cluster directed.estimator_compliance_notes",
    ),
}


UPTAKE = "one row of uptake for an arm, segment or day, also where the metric has no value"
_LEVEL = "reports/encouragement.md: over clusters, a selected bound at the level it was tested at"
_NO_COUNTS = "a segment in which an arm has no value shows no counts"
_RATIO = "a ratio beside exclusion= is refused before the data, whichever effects are read"
_TYPED = "a number is a number, a number of days whole, and a statement says something"
_WHOLE_CALL = "the verdict is of all effects, also when a reader takes uptake alone"
ALLOWED = {
    "directed.cluster_family_one_sided": {r"\|late\]\.(effect|diff)_(lower|upper) ->": _LEVEL},
    "directed.segment_arms": {r"\|itt\]\.n_(control|treatment) -> None": _NO_COUNTS},
    "option.cluster": {
        r"^result\.ratio_itt_only\.": "a ratio over clusters works without it",
        r"^result\.breakout\.": plain.CLUSTERS,
    },
    "option.metric_kinds": {r"^result\.ratio_weak_first_stage\.": _RATIO},
    "refusal.values": {r"^result\.(covariate_constant|ratio_denominator_zero)\.": plain.ONE_ROW},
    "refusal.types": {
        r"^result\.one_sided_(number|text|none)\.": "one_sided is True or False, or left out",
        r"^result\.control_group_number\.": "an arm may be a number",
    },
    "missing.itt": {
        r"^result\.(control_unobserved\w*_in_family|one_unit_per_arm)\.": plain.ONE_ROW,
        r"^result\.constant_outcome\..*lift": "defects-today.md: an error that is only rounding",
    },
    "path.day_axis": {r"^result\.panel\.whole_window\.": "windows over the whole table work"},
    "option.views": {
        r"^result\.summary\.segmented_(compliance_only|run)\.": "uptake by segment works",
        r"^result\.panel\.completed\.notes": "a note of a near gate also by day",
    },
    "directed.asof_ratio": {r"^result\.default_weak\.": _RATIO},
    "directed.which_refusal_wins": {
        r"^result\.weak_and_ratio_late\.": _RATIO,
        r"^result\.clustered_ratio_and_exclusion\.": "a ratio over clusters works without it",
    },
    "option.min_first_stage_z": {r"^result\.(text|true)\.": _TYPED},
    "option.uptake_window_days": {r"^result\.declared\.(text|whole_float)": _TYPED},
    "option.uptake_fact": {r"^result\.declared_empty_fact\.": _TYPED},
    "option.exclusion_restriction": {r"^result\.blank\.": _TYPED},
    "advisory.small_clusters": {
        r"\.notes -> ": "the note names the metrics, not uptake beside them"
    },
    "reference.cohorts": {r"\.one_cohort_weak\.notes": "a note on gaps also at a weak first stage"},
    "notebook.monitor_fixed": {r"\.notes -> ": "a note of a near gate also by day"},
    "combo.decisions": {r"\.primary_compliance_only\.decision": _WHOLE_CALL},
    "guide.margins": {r"^result\.compliance_only\.decision": _WHOLE_CALL},
}


class Taken(Ran):
    """The rows of the effects asked for."""

    def __init__(self, parts: Mapping, wanted: Sequence[str] = tuple(ESTIMANDS)) -> None:
        super().__init__(parts)
        self.wanted = wanted

    def readout(self, view: View = today.OVERALL) -> "Taken":
        return Taken(super().readout(view).parts, self.wanted)

    def to_frame(self, **options: object) -> object:
        frame = nw.from_native(super().to_frame(**options))
        if "estimand" not in frame.columns:  # no encouragement: the effect of the arm
            frame = frame.with_columns(nw.lit("itt").alias("estimand"))
            return frame.filter(~nw.col("metric").is_null()).to_native()
        wanted = [ESTIMANDS[name] for name in self.wanted]
        return frame.filter(nw.col("estimand").is_in(wanted)).to_native()

    @property
    def metadata(self) -> dict:
        return {**super().metadata, "scope": {"by_source": None}}


class Today(plain.Today):
    def UptakeSpec(self, *, window_days: object = None, **given: object) -> Declared:
        days = {} if window_days is None else {"uptake_days": window_days}
        return self.part({"fact"}, given, lambda: {"uptake": given["fact"], **days})

    def ExclusionRestriction(self, **given: object) -> Declared:
        return self.part({"justification"}, given, lambda: {"exclusion": given["justification"]})

    def part(self, names: set, given: Mapping, build: Callable[[], dict]) -> Declared:
        """A part of the design as its words, refused as it is written."""
        if set(given) != names:
            raise NotExpressible("a design that lacks a part, or has one that does not exist")
        whole = {"uptake": "took_up"}
        made = lambda: self.attempt(self.impl.Encouragement, **whole | build())  # noqa: E731
        return Declared(lambda: (made(), build())[1], **given)

    def Encouragement(self, *, exclusion_restriction: object = None, **given: object) -> Declared:
        """Its parts as the words of ``incr.Encouragement``."""
        control, uptake = given.pop("control_group", None), given.pop("uptake", None)
        parts = [uptake, exclusion_restriction] if exclusion_restriction is not None else [uptake]
        known = {*plain.SHARES, "one_sided", "min_first_stage_z"}
        if control is None or set(given) - known or not all(isinstance(x, Declared) for x in parts):
            raise NotExpressible("a design that lacks a part, or has one that does not exist")

        def build() -> dict:
            words = {
                plain.SHARES.get(k, k): value for k, value in given.items() if value is not None
            }
            words = dict(item for part in parts for item in part.held.items()) | words
            design = self.attempt(self.impl.Encouragement, **words)
            self.attempt(self.impl.Spec, control=control, design=design)
            return words

        return Declared(build, control=control, encourages=True)

    def from_frame(self, frame: object, *, metrics=(), uptake=None, date=None, **given) -> tuple:
        """Bound without its exclusion statement; ``late`` is the same with it, bound when read."""
        design = given.get("design")
        encourages = isinstance(design, Declared) and "encourages" in design.given
        alone = encourages and not metrics  # uptake alone: some outcome has to be there
        if alone:
            metrics = [self.MetricSpec(name=uptake or design.held["uptake"], type="conversion")]

        def bind(*without: str) -> Bound:
            self.words = {"uptake": uptake} if uptake is not None else {}
            self.without = without if date is not None else (*without, "uptake_days")
            return super(Today, self).from_frame(frame, metrics=metrics, date=date, **given)[0]

        bound = bind("exclusion")
        bound.wanted = ("compliance",) if alone else tuple(ESTIMANDS)
        stated = encourages and "exclusion" in design.held
        bound.late = bind if stated else lambda: bound
        return bound, bound

    def design(self, control: object, design: object, cluster: object = None) -> dict:
        if control is not None or not getattr(design, "given", {}).get("encourages"):
            return super().design(control, design, cluster)
        words = {name: value for name, value in design.held.items() if name not in self.without}
        words |= self.words | ({} if cluster is None else {"cluster": cluster})
        made = self.attempt(self.impl.Encouragement, **words)
        return {"control": design.given["control"], "design": made}

    def run(self, bound: Bound, reader: Bound, *, estimands=None, **given: object) -> Taken:
        wanted = bound.wanted if estimands is None else tuple(estimands)
        views = given.get("views") or bound.views
        if estimands is None and all(view.values for view in views):
            wanted = ("itt",)  # the arms' own values
        if not wanted or not set(wanted) <= set(ESTIMANDS):
            raise NotExpressible("run(estimands=): a choice that is no set of the three effects")
        if bound.wanted == ("compliance",) != wanted:
            raise NotExpressible("run(estimands=): an effect on an outcome the call does not have")
        if "late" in wanted:
            declared, bound = bound.views, bound.late()
            bound.views = declared
        return Taken(super().run(bound, reader, **given).parts, wanted)


class Encouragement(Days):
    """An effect on takers is on its difference, an effect on uptake a difference of shares."""

    name, adapter, skipped, allowed = "encouragement", Today, SKIPPED_CALLS, ALLOWED
    key = (*Days.key, "estimand")
    table = re.compile(r"readout\.frame$")
    outside = [
        *outside(
            (r"^result\.\w+\.(bind|run)$", False, "at which step a refusal falls"),
            (
                r"\.(hash_and_equality|frozen|\w+_round_trip)\b",
                True,
                "today only: a design as a value",
            ),
            (r"\.(p_values|integrity\.)", True, "another view of the same rows"),
            (r"\.(moments|artifact\w*|definitions)\.", True, "unit: warehouse"),
        ),
        *Days.outside,
    ]

    def surplus(self, new: Mapping) -> str | None:
        if new.get("estimand") == "uptake":
            return UPTAKE
        lost = new.get("reason") in ("no_units", "no_values")
        return plain.ONE_ROW if lost else super().surplus(new)

    def expected(self, saved: Mapping, site: str, rows: dict[int, dict]) -> dict[int, dict]:
        known = self.known(rows)
        moved = {i: row for i, row in known.items() if row["estimand"] in ("compliance", "late")}
        out = super().expected(saved, site, {i: rows[i] for i in rows if i not in moved})
        for row in out.values():
            row["estimand"] = "itt"
            shown = ("control", "treatment", "n_control", "n_treatment")
            row |= {
                name: FREE for name in shown if row.get(name, FREE) is None
            }  # today leaves them out
        met: dict[tuple, int] = {}
        for index, row in moved.items():  # today has a row for each scale, here one has both
            made = taken(row)
            first = met.setdefault(self._keys(made), index)
            free = {name: value for name, value in made.items() if value != FREE}
            out[first] = made if first == index else {**out[first], **free}
        return out


def taken(row: Mapping) -> dict:
    """A saved row about takers or uptake. What today does not say of it is free."""
    late, relative = row["estimand"] == "late", row["value_scale"] == "relative"
    out = dict.fromkeys(COLUMNS, FREE)
    keys = ("arm", "segment", "dimension", "date", "control_arm")
    out |= {name: row[today.SAME[name]] for name in keys}
    out["sensitivity"] = row["method"] if row["method_role"] == "sensitivity" else None
    out |= {"metric": row["metric"] if late else None, "estimand": ESTIMANDS[row["estimand"]]}
    beside = ("control", "treatment", "n_control", "n_treatment") if row["lift"] is not None else ()
    out |= {name: given for name in beside if (given := row[today.SAME[name]]) is not None}
    if row["lift"] is None and row["dimension"] and not late:
        return out  # today loses it with a metric; here it is over everyone enrolled
    shown = {end: row[name] for end, name in {"": "lift", "_lower": "lb", "_upper": "ub"}.items()}
    if relative:
        out |= {f"lift{end}": value for end, value in shown.items()}
        if row["abs_diff"] is None:
            return out
        shown = {"": row["abs_diff"], "_lower": row["abs_lb"], "_upper": row["abs_ub"]}
    elif row["lift"] is not None:
        out["p_value"] = row["p_value"]
        if row["ds"]:
            out["finding"] = "monitoring"
        elif row["p_value"] is not None and number(row["null_lift"]) in (None, 0.0):
            effect = {f"effect{end}": value for end, value in shown.items()}
            out["finding"] = finding(row | {"abs_diff": row["lift"]}, effect)
    return out | {f"{of}{end}": value for of in ("diff", "effect") for end, value in shown.items()}


UNIT = Encouragement()
