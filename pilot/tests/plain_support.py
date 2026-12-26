"""The adapter of the plain comparison: today's calls in the surface of ``API.md``, and back.

``cases/generate/plain_old.py`` runs unedited: the names it imports from today's package are
answered here. The tables come first, today's word on the left. Then the declarations, the call
and what is read off a result; last, what a saved row says in the new names. The rules, the tally
and the report are ``compare_support``'s, and the implementation is ``incr`` itself, or the module
named by ``INCR_IMPL_plain``.
"""

import copy
import functools
import math
import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from numbers import Integral, Real
from types import SimpleNamespace

import narwhals as nw
import numpy as np
import polars as pl
from scipy.special import stdtr

from . import compare_support as shared
from .compare_support import (
    FREE,
    LeftOut,
    NotExpressible,
    Outcome,
    is_null,
    leave_out,
    number,
)

# Today's words and the new ones; a word not listed is passed on as it is.
BETTER = {"increase": "higher", "decrease": "lower", "neutral": None}
MISSING = {"error": "refuse"}
CORRECTION = {"bh": "fdr"}
LIMITS = {"upper_value": "cap", "lower_value": "floor"}  # winsorization
SHARES = {"allocation": "allocation", "allocation_scheme": "scheme"}  # Randomized
PLAN = {"alpha": "alpha", "alternative": "alternative", "q": "fdr"}  # AnalysisPlan
ROLES = {"primary": "primary", "guardrail": "guardrails", "secondary": "secondaries"}
GAPS = {"impute": "mean", "impute-indicator": "indicator"}  # CupedCovariate(missing=)
CATEGORIES = "$categories"  # columns the user casts to text, so that they are read as categories
BY = " adjusted by "  # joins a metric and the label of a sensitivity method, a metric of its own here
MARGINS = {"margin": "margin_lift", "margin_abs": "margin_diff"}  # ExperimentMetric
STATS = {
    "group_id": "arm",
    "var": "sd",
}  # rows of moments_from_summaries; var by its square root

# Codes behind a verdict. None, or a code of another family: it says why a cell has no number,
# which is the row's own reason.
REASONS = {
    "decision.primary.not_rejected": "primary_inconclusive",
    "decision.primary.adverse": "primary_worse",
    "decision.primary.not_evaluated": "primary_unavailable",
    "decision.primary.direction_unspecified": "direction_unspecified",
    "decision.primary.direction_not_established": "direction_not_established",
    "decision.guardrail.not_certified": "guardrail_inconclusive",
    "decision.guardrail.not_evaluated": "guardrail_unavailable",
    "integrity.failed": "allocation_mismatch",
    "integrity.not_checked_missing_declaration": "allocation_not_declared",
    "integrity.unsupported_assignment": "allocation_not_declared",
    "integrity.not_checked_missing_counts": "allocation_not_checked",
    "decision.evidence.unavailable": None,
}
# Without a primary today lists none of these; the API page lists an arm-size code whatever happens.
NO_PRIMARY = {"primary_unavailable", "allocation_not_declared", "allocation_mismatch"}
# Advisories of a row, by code and by the part of the context that has to be there; each is one note
# of the new result on its metric and arm.
ADVISORIES = {
    ("estimation.engine.small_total_clusters", ""): "few_clusters",
    ("estimation.cuped.covariate_imbalance", ""): "covariate_imbalance",
    ("estimation.engine.ratio_denominator_precision", ""): "imprecise_denominator",
    ("estimation.engine.ratio_denominator_skew", "context.arms."): "skewed_denominator",
    ("estimation.engine.ratio_denominator_skew", "context.unavailable_arms."): (
        "unchecked_denominator"
    ),
}
# Warnings, each a note on its metric; a warning counts where no row carries its advisory.
WARNINGS = {
    "frame.validation.metric_missing_differs_by_arm": "missing_differs_by_arm",
    "estimation.engine.small_total_clusters": "few_clusters",
    "estimation.engine.ratio_denominator_skew": "skewed_denominator",
}

NO_NOTE = {"estimation.cuped_linear.fit"}  # a regression's own numbers, on every row of one
# New notes that no row or warning a script records stands for; the first is the column ``thin``.
NEW_NOTES = {
    "small_days",
    *(
        "small_segments",
        "covariate_filled",
        "constant_covariate",
        "redundant_covariates",
    ),
    *("rare_category", "too_many_covariates", "missing_covariate"),
}

# Names and options that belong to a unit of their own.
UNITS = {
    "InferenceSpec": "unit: sequential",
    "Normal": "unit: bayes",
    "prior": "unit: bayes",
    "quantile": "unit: quantile",
    "inference": "unit: sequential",
    "compliance": "unit: encouragement",
    "from_switchback_frame": "unit: switchback",
    "from_definitions": "unit: warehouse",
    "from_unit_day_artifact": "unit: warehouse",
    "export_moments": "source: moments file",
    "health_check": "unit: srm_health",
    "Encouragement": "unit: encouragement",
    "ExclusionRestriction": "unit: encouragement",
    "UptakeSpec": "unit: encouragement",
    "Observational": "unit: observational",
    "AdjustmentSet": "unit: observational",
    "RelativeLiftPrior": "unit: bayes",
    "capture_sequential": "unit: sequential",
    "ParquetResultsStore": "unit: store",
    "DecisionLog": "unit: store",
    **dict.fromkeys(
        "planning_baseline required_sample_size achieved_power minimum_detectable_effect "
        "power_curve ArmPlanningProcedure Baseline PowerDesign".split(),
        "unit: planning",
    ),
}


def _calls(reason: str, names: str) -> dict[str, str]:
    return dict.fromkeys(names.split(), reason)


# Saved calls none of which is compared, each with a reason the spec allows.
SKIPPED_CALLS = {
    **_calls(
        "internal: a function a user no longer reaches",
        "lowlevel.estimate_lift_options lowlevel.estimate_lift_refusals lowlevel.infer_lift "
        "lowlevel.student_t_tails lowlevel.independent_mean lowlevel.arm_stats "
        "lowlevel.variance_functions",
    ),
    **_calls(
        "internal: impute, a helper that edits a table before the call",
        "doc.quickstart_impute impute.zeros_and_drop_null impute.pooled_mean impute.refusals "
        "directed.impute_outcome_role_backends",
    ),
    **_calls(
        "source: moments file",
        "paths.moments state.moments_round_trips state.moments_edited state.moments_redeclared "
        "directed.moments_rows_refused directed.moments_first_refusal",
    ),
    **_calls(
        "unit: warehouse",
        "paths.definitions paths.artifact triggered.definitions "
        "state.definitions_artifact_moments directed.metrics_left_out_of_the_plan "
        "directed.metrics_added_without_a_role",
    ),
    **_calls("unit: days", "combo.days"),
    **_calls("unit: planning", "combo.planning_baseline"),
    **_calls("today only: the experiment object", "combo.specification"),
    **_calls("today only: a results store", "combo.results_store"),
    **_calls("today only: a reader and its state", "run.reader_misuse"),
    **_calls("today only: views of a run", "run.views triggered.refused"),
    **_calls("today only: a rendered text", "render.text"),
    **_calls("today only: methods of a row", "render.row_methods"),
    **_calls(
        "today only: a copied result, which today refuses to read",
        "state.result_copies",
    ),
}

# The compared columns, in the names of a full-detail row.
COLUMNS = {
    **dict.fromkeys(
        "effect effect_lower effect_upper lift lift_lower lift_upper diff diff_lower diff_upper "
        "se df p_value confidence control treatment value value_lower value_upper".split(),
        "number",
    ),
    **dict.fromkeys(
        "n n_control n_treatment n_clusters successes_control successes_treatment".split(),
        "count",
    ),
    **dict.fromkeys(
        "metric arm segment dimension sensitivity thin control_arm role alternative scale selected "
        "finding".split(),
        "label",
    ),
}
# New column -> today's, where the value is the same.
SAME = {
    "metric": "metric",
    "arm": "group_id",
    "segment": "dimension_value",
    "dimension": "dimension",
    "date": "ds",
    "control_arm": "control_group",
    "alternative": "alternative",
    "selected": "discovery",
    "control": "mean_control",
    "treatment": "mean_treat",
    "lift": "lift",
    "lift_lower": "lb",
    "lift_upper": "ub",
    "diff": "abs_diff",
    "diff_lower": "abs_lb",
    "diff_upper": "abs_ub",
    "p_value": "p_value",
    "n_control": "n_control",
    "n_treatment": "n_treat",
    "n_clusters": "n_clusters",
}
TODAY = {today: name for name, today in SAME.items()}
ROW_METHODS = {
    *("require_lift", "rejection_side", "metric_rejection_side", "control_sign"),
    *("decision_available", "construction_cause", "reintervalize", "excludes"),
}
SHOWN = ("control", "treatment", "effect", "effect_lower", "effect_upper", "p_value")
EVERY = (*SHOWN, "lift", "lift_lower", "lift_upper", "diff", "diff_lower", "diff_upper")

BESIDE_THE_LIFT = (
    *(
        "effect",
        "effect_lower",
        "effect_upper",
        "diff",
        "diff_lower",
        "diff_upper",
        "se",
        "df",
    ),
    *(
        "p_value",
        "control",
        "treatment",
        "n_control",
        "n_treatment",
        "selected",
        "finding",
    ),
)

# A unit's id as the script and the random batch write it.
UNIT_ID = re.compile(r"\b(u\d{4,5}|(control|[abc])-\d+)\b")
# Today's declarations, echoed when a script records one.
ECHOES = {
    *(
        "MetricSpec",
        "AnalysisPlan",
        "Randomized",
        "ExperimentMetric",
        "Method",
        "MethodSpec",
    ),
    *("MultiplicitySpec", "Winsorization"),
}
OUTSIDE = shared.outside(
    (
        r"^result\.(definitions|artifact|moments_from_definitions)\b",
        True,
        "unit: warehouse",
    ),
    (r"\.rows\[", True, "the same rows as objects, read for levels and counts"),
    (
        r"\.(effects|cells|result_frame|metadata)\b",
        True,
        "another view of the same rows",
    ),
    (
        r"\.readout\.(families|collection|partial|populations|text)\b",
        True,
        "today only: a family",
    ),
    (r"\.program\.reason_codes", False, "reason codes, compared as a set"),
    (
        r"\.decisions\.(?!program\.status)",
        True,
        "verdicts per cell, compared as finding",
    ),
    (r"\.then\.\(unassigned\)$", True, "unassigned units, dropped before the call"),
    (
        r"\.then\.srm\.(?!observed|is_srm|\$raised\.class)",
        False,
        "other numbers of the arm check",
    ),
    (
        r"\.then(?!\.(srm\.|control$|treatment$|unit_counts\.))",
        True,
        "today only: other readings",
    ),
    (r"\.\$raised\.(code|context)", False, "refusal code and context"),
    (r"\.readout\.\$columns", False, "readout column list"),
    (r"\.readout\.\$rows\[", False, "other readout column"),
    (r"\.(warned|bind_warned)\b", False, "warnings, compared as notes"),
    (r"\.\$type$", False, "type name"),
    (r"^result\.\w+\[\d+\]", True, "rows of a moments file"),
)

# Today's code of a refusal -> the class that answers it, where today's class leaves a choice.
REFUSALS = {
    code: tuple(classes.split())
    for classes, codes in {
        "InvalidArgument": "frame.asof.day_axis_unorderable source.frame.constructor DefinitionError frame.duplicate_metric_name frame.metrics_empty_supply "
        "frame.metrics_entries_metricspec frame.metric.type_ratio_but frame.metric.missing_impute "
        "frame.metric.missing_drop_renamed frame.validation.metric_overlaps_column "
        "model.field.literal model.field.type plan.guardrail.direction "
        "plan.guardrail.margin_required plan.primary.alternative_direction "
        "query.fact_resolution.pass_exactly_one source.frame.control_invalid "
        "source.frame.metric_missing source.frame.ratio_same_column",
        "InvalidArgument InvalidData": "source.frame.control_missing source.frame.input_type "
        "source.frame.duplicate_columns",
        "InvalidArgument OutOfRange": "definition.winsorization.finite "
        "definition.metric_margin_implies_unrepresentable_null_lift "
        "design.allocation.invalid model.field.range "
        "model.field.nonfinite",
        "InvalidData": "family.evidence.incomplete frame.validation.group_label_collision "
        "frame.validation.group_label_reserved frame.validation.metric_value_missing "
        "estimation.encouragement.cluster.arm_needs_two readout.arms.no_treatment "
        "readout.roster.undeclared_observed_arms source.frame.cluster_labels "
        "source.frame.column_dtype source.frame.conversion_not_binary "
        "source.frame.duplicate_units source.frame.non_finite source.frame.null_identity "
        "source.frame.unassigned",
        "OutOfRange": "definition.retention.threshold_days_lower_bound_non_negative "
        "definition.retention.threshold_days_non_negative decision.arm_decision.one_sided_alpha "
        "decision.relative_decision.one_sided_nominal estimation.encouragement.alpha_eff_too "
        "estimation.armstats.arm_stats.group_summary_moment "
        "estimation.engine.ratio.negative_variance estimation.tails.unresolvable",
        "InvalidArgument Unsupported": "evidence.grain_unavailable",
        "Unsupported": "breakout.retention.completion breakout.retention.unbounded "
        "definition.retention.metric_window_days estimation.cuped.arm_no_covariate "
        "conversion_inference.finite_sample.metric_type "
        "conversion_inference.finite_sample.cuped "
        "estimation.binomial.finite_sample_unavailable frame.metric.winsorization_applies_type",
    }.items()
    for code in codes.split()
}

NO_BASE = "over clusters, a control mean at or below zero gives no lift, as it does by unit"
BY_SEGMENT = (
    "by segment or day, a mean at or below zero shows the difference, as it does without by="
)
LABELS = "CORE.md: one rule for labels, in every dataframe library"
ONE_ROW = "CORE.md: a row without an estimate reads its reason and refuses or hides no other"
NO_RATIO = ("zero_denominator", "nonpositive_denominator")
LEVEL = "$level"  # an expected row's confidence, as its own columns give it
AT_A_LEVEL = (
    "confidence",
    "finding",
    *(f"{of}_{end}" for of in ("effect", "lift", "diff") for end in ("lower", "upper")),
)
RULED = "$ruled"  # marks an expected row that a ruling, not today's package, gives
# Differences a ruling allows: call -> pattern of "field -> new value" -> the ruling.
ALLOWED = {
    "refuse.argument_types": {
        r"^result\.unit_none.* -> <no refusal": "API.md: unit is optional; each row is one unit",
    },
}


class Declared(Mapping):
    """One of today's declarations. A script may build it far from the call today refuses, so what
    the surface refuses in it is raised when it is used; recorded, it reads as that refusal."""

    def __init__(self, build: Callable[[], object], **given: object) -> None:
        self.given, self.refused, self.built = given, None, None
        try:
            self.built = build()
        except Exception as refused:
            self.refused = refused

    def __iter__(self) -> Iterator[str]:
        return iter(["$raised"] * (self.refused is not None))

    def __getitem__(self, key: str) -> dict:
        code = getattr(self.refused, "code", None)
        return {"class": type(self.refused).__name__, "code": code}

    def __bool__(self) -> bool:
        return True

    def __len__(self) -> int:
        """The rows of a summary, which one call counts."""
        return len(self.held)

    @property
    def held(self) -> object:
        if self.refused is not None:
            raise self.refused
        return self.built

    @property
    def name(self) -> object:
        return self.given["name"]

    def model_copy(self, *, update: Mapping) -> "Declared":
        return type(self)(**{**self.given, **update})

    def model_dump(self, **_: object) -> dict:
        """What a script hands on to a source outside this comparison."""
        return {}


def _numbers(given: Mapping) -> None:
    """Today reads "0.05" as a number; the new surface takes numbers only."""
    for name, value in given.items():
        if isinstance(value, str) and re.fullmatch(r"[\d.]+", value):
            raise NotExpressible(f"{name}=: a number as text")


def as_text(frame: object, names: Iterable[str]) -> object:
    """The frame with these columns cast to text, as the user marks a category."""
    frame = nw.from_native(frame)
    kinds = {name: frame.schema[name] for name in names if name in frame.columns}
    numbers = [name for name, kind in kinds.items() if kind.is_numeric()]
    return (
        frame.with_columns(nw.col(*numbers).cast(nw.String)).to_native()
        if numbers
        else (frame.to_native())
    )


def _listed(entries: object) -> list:
    return list(entries) if isinstance(entries, (list, tuple)) else [entries]


def _as_table(rows: list) -> pl.DataFrame:
    """Rows as a table. A column has one type, so rows that mix types cannot be passed as one."""
    if not all(isinstance(row, Mapping) for row in rows):
        raise NotExpressible("a summary row that is no mapping")
    table = {}
    for name in dict.fromkeys(name for row in rows for name in row):
        values = [row.get(name) for row in rows]
        kinds = {
            next(
                (kind for kind in (bool, str, Integral, Real) if isinstance(value, kind)),
                None,
            )
            for value in values
            if value is not None
        }
        if name in ("mean", "sd") and kinds <= {Integral, Real}:
            kinds = set()
            try:
                values = [value if value is None else float(value) for value in values]
            except OverflowError:
                raise NotExpressible("a whole number no float column can hold") from None
        if len(kinds) > 1:
            raise NotExpressible("a summary row whose value has another type than its column")
        table[name] = values
    return pl.DataFrame(table)


class Absent(type):
    """A class of today's package the adapter does not have; so are its constructors."""

    reason: str

    def __getattr__(cls, name: str) -> object:
        if name.startswith("__"):
            raise AttributeError(name)
        return lambda *_, **__: Declared(functools.partial(leave_out, cls.reason))


class Elsewhere(metaclass=Absent):
    """What such a class builds, also where a script extends it."""

    def __new__(cls, *_: object, **__: object) -> Declared:
        return Declared(functools.partial(leave_out, cls.reason))


class CupedCovariate(Declared):
    """A covariate with its kind and its rule for gaps."""

    def __init__(self, *, name=None, kind=None, missing: object = "refuse", **more: object):
        if any(value is not None for value in more.values()):
            super().__init__(functools.partial(leave_out, "unit: warehouse"), name=name)
            return
        if kind not in ("continuous", "categorical") or not isinstance(name, str) or not name:
            raise NotExpressible("a covariate without a name or a kind")
        words = {"name": name, "kind": kind, "missing": missing}
        super().__init__(lambda: words, **words)


class Method(Declared):
    """An estimator under a label of its own; ``held`` is its words on a metric."""

    portable = False  # ``MethodSpec``, which a plan's entry takes, is

    def __init__(
        self,
        *,
        name: object,
        conversion_inference: object = "auto",
        variance_reduction: object = "none",
        covariates: object = None,
        **more: object,
    ) -> None:
        def build() -> dict:
            if name in ("iptw", "aipw", "dml") or "procedure" in more:
                raise LeftOut("unit: observational")
            if conversion_inference not in ("auto", "finite_sample") or more:
                raise NotExpressible(f"Method({conversion_inference=}, {sorted(more)})")
            exact = {"method": "exact"} if conversion_inference == "finite_sample" else {}
            if variance_reduction == "none":
                return exact
            return exact | covariate_words(covariates, regression=variance_reduction != "cuped")

        super().__init__(build, name=name)

    @staticmethod
    def unadjusted(name: str = "naive", conversion_inference: object = "auto") -> "Method":
        return Method(name=name, conversion_inference=conversion_inference)

    @staticmethod
    def cuped(*, covariates: object = None, name: str = "cuped") -> "Method":
        return Method(name=name, variance_reduction="cuped", covariates=covariates)

    @staticmethod
    def cuped_multicovariate(
        *, covariates: object = None, name: str = "cuped_multicovariate"
    ) -> "Method":
        return Method(name=name, variance_reduction="cuped_multicovariate", covariates=covariates)


def as_method(given: object) -> object:
    return Method(**given) if type(given) is dict else given


class MethodSpec(Method):
    portable = True


def covariate_words(given: object, *, regression: bool) -> dict:
    """``covariate=`` and ``covariate_missing=``; the new surface picks the method by what it gets:
    one number is adjusted for by its slope, anything else by a regression."""
    entries = [
        CupedCovariate(name=one, kind="continuous") if isinstance(one, str) else one
        for one in _listed(given)
    ]
    entries = [CupedCovariate(**one) if type(one) is dict else one for one in entries]
    if not entries or not all(isinstance(one, CupedCovariate) for one in entries):
        raise NotExpressible("covariates=<no covariate>")
    held = [one.held for one in entries]
    rules = {one["missing"] for one in held}
    if len(rules) > 1:
        raise NotExpressible("a rule for gaps per covariate")
    marked = rules == {"impute-indicator"}
    one_number = len(held) == 1 and held[0]["kind"] == "continuous" and not marked
    if one_number == regression:
        raise NotExpressible("one number by regression, or several covariates by one slope")
    names, rule = [one["name"] for one in held], rules.pop()
    words = {"covariate": names[0] if len(names) == 1 else names}
    words["covariate_missing"] = GAPS.get(rule, rule)
    return words | {CATEGORIES: [one["name"] for one in held if one["kind"] == "categorical"]}


@dataclass(frozen=True)
class BreakoutIdentity:
    """A column to split by."""

    property: str
    source: object = None


@dataclass(frozen=True)
class Named:
    """A metric as a view names it."""

    name: str


@dataclass(frozen=True)
class View:
    """A reading of an experiment, in today's fields: over the whole window, by segment, by day."""

    view: str = "run"
    segment: tuple[BreakoutIdentity, ...] = ()  # none is all the declared columns
    metrics: tuple = ()
    population: str = "assigned"
    values: object = False
    time_basis: object = None
    through_day: object = None
    day_domain: object = None
    completion_policy: object = False
    grain: object = None

    def __post_init__(self) -> None:
        named = isinstance(self.segment, tuple) and all(
            isinstance(one, BreakoutIdentity) and one.source is None for one in self.segment
        )
        if not named:
            raise NotExpressible("a segment that is not a column of the table")
        if self.population not in ("assigned", "triggered"):
            raise NotExpressible(f"View(population={self.population!r})")
        if self.view in ("run", "breakout") and self.by_day:
            raise NotExpressible(f"a day's options on View(view={self.view!r})")

    @property
    def by_day(self) -> dict:
        """The options of a reading by day that are not left at their defaults."""
        names = (
            "values",
            "time_basis",
            "through_day",
            "day_domain",
            "completion_policy",
            "grain",
        )
        return {name: getattr(self, name) for name in names if getattr(self, name)}

    def model_copy(self, *, update: Mapping) -> "View":
        return replace(self, **update)

    @staticmethod
    def overall(**given: object) -> "View":
        return View(**given)

    @staticmethod
    def breakout(segment: tuple = (), **given: object) -> "View":
        return View("breakout", segment, **given)

    @staticmethod
    def daily(**given: object) -> "View":
        return View("daily", **given)

    @staticmethod
    def asof(**given: object) -> "View":
        return View("asof", **given)

    @property
    def trend(self) -> str | None:
        if self.view == "asof":
            return "completed" if self.completion_policy else "cumulative"
        return "daily" if self.view == "daily" else None

    def supported(self) -> None:
        if self.population == "triggered":
            raise LeftOut("unit: warehouse")
        if self.time_basis is not None:
            raise LeftOut("unit: warehouse")
        if others := set(self.by_day) - {"values", "completion_policy"}:
            raise NotExpressible(f"View.{self.view}({min(others)}=)")


OVERALL = View()


class Bound:
    """Today's experiment and reader at once: the analyses it can give, one per segment column."""

    def __init__(
        self,
        analyze: Callable,
        *,
        planned: bool,
        clustered: bool,
        names,
        columns=(),
        eager=True,
    ) -> None:
        self.analyze, self.names, self.columns = analyze, names, columns
        self.planned, self.clustered, self.views = planned, clustered, (OVERALL,)
        for column in (columns if eager else ()) or (
            None,
        ):  # so that a fault is refused where today binds
            analyze(names, by=column)

    @property
    def result(self) -> object:
        return self.analyze(self.names)

    def with_views(self, *views: View) -> "Bound":
        bound = copy.copy(self)
        bound.views = (*self.views, *views)
        for view in views:
            self.over(view)
        return bound

    def over(self, view: View) -> Sequence[str | None]:
        """The columns a view splits by; one call of the new surface splits by one."""
        view.supported()
        if view.view != "breakout" and not view.segment:
            return (None,)
        chosen = tuple(one.property for one in view.segment) or self.columns
        if not chosen or not set(chosen) <= set(self.columns) or len(set(chosen)) < len(chosen):
            raise NotExpressible("a view of a column that the experiment does not declare once")
        return chosen

    def __enter__(self) -> "Bound":
        return self

    def __exit__(self, *raised: object) -> None:
        """Nothing stays open."""

    close = __exit__

    def __getattr__(self, name: str) -> object:
        raise (AttributeError(name) if name.startswith("__") else LeftOut(f"today only: {name}"))


@dataclass
class Program:
    """Today's verdict on the experiment."""

    status: str
    reason_codes: list[str]


@dataclass
class Decisions:
    program: Program


class Row(dict):
    """One full-detail row; its values answer to today's names too."""

    binomial_set = None  # today's exact set as an object

    def __getattr__(self, name: str) -> object:
        if name == "lift":
            return SimpleNamespace(value=self[name], lb=self["lift_lower"], ub=self["lift_upper"])
        if name in ROW_METHODS:
            return functools.partial(leave_out, "today only: methods of a row")
        if name not in TODAY and name not in self:
            raise AttributeError(name)
        return self[TODAY.get(name, name)]

    def p_value(self) -> float | None:
        return self["p_value"]

    def stat_sig(self) -> None:
        """Compared as the row's finding, so no script's answer to it is."""


def by_arm(frame: nw.DataFrame) -> nw.DataFrame:
    """A row for each arm with its own value and interval, control's from its first comparison."""
    keys = [nw.col(name) for name in ("metric", "date", "segment", "dimension", "sensitivity")]
    sides = []
    for side, arm in (("control", "control_arm"), ("treatment", "arm")):
        given = {"arm": arm, "value": side, "n": f"n_{side}"}
        given |= {f"value_{end}": f"{side}_{end}" for end in ("lower", "upper")}
        sides.append(frame.select(*keys, *(nw.col(one).alias(name) for name, one in given.items())))
    key = [*("metric", "date", "segment", "dimension", "sensitivity"), "arm"]
    return nw.concat(sides, how="vertical").unique(subset=key, keep="first", maintain_order=True)


def told_apart(frame: nw.DataFrame, result: object) -> nw.DataFrame:
    """A metric of its own that stands for a method beside, back under its metric's name."""
    names = {row.metric: row.metric.split(BY) for row in result.rows if row.metric}
    parts = {"metric": {name: part[0] for name, part in names.items()}}
    parts["sensitivity"] = {name: part[1] if part[1:] else None for name, part in names.items()}
    return frame.with_columns(
        nw.col("metric")
        .replace_strict(list(words), list(words.values()), return_dtype=nw.String)
        .alias(name)
        for name, words in parts.items()
    )


class Ran:
    """Today's run result over the new ones, a list for each view: its rows, verdict and notes."""

    def __init__(self, parts: Mapping[View, list[tuple[str | None, object]]]) -> None:
        self.parts = parts

    def readout(self, view: View = OVERALL) -> "Ran":
        if view not in self.parts:
            raise NotExpressible("a readout of a view the run did not make")
        return type(self)({view: self.parts[view]})

    def __iter__(self) -> Iterable:
        return (Row(row) for row in pl.DataFrame(self.to_frame(backend="polars")).to_dicts())

    def __len__(self) -> int:
        return len(list(iter(self)))

    def to_frame(self, *, backend: str | None = None, columns: object = None) -> object:
        """The full-detail frame, with what today shows of a row beside it; for a view of the arms'
        own values, a row per arm."""
        if columns is not None:
            raise LeftOut("today only: a choice of columns")
        frames = [
            (by_arm if view.values else lambda frame: frame)(self.frame(column, result, backend))
            for view, listed in self.parts.items()
            for column, result in listed
        ]
        return (nw.concat(frames, how="diagonal") if len(frames) > 1 else frames[0]).to_native()

    @staticmethod
    def frame(column: str | None, result: object, backend: str | None) -> nw.DataFrame:
        """One result: the clusters of both arms added up, the split and its small segments."""
        frame = nw.from_native(result.to_frame(detail="full", backend=backend))
        clusters = nw.col("clusters_control") + nw.col("clusters_treatment")
        frame = frame.with_columns(clusters.alias("n_clusters"))
        by_day = "date" in frame.columns
        none = nw.lit(None, dtype=nw.String)
        if not by_day:
            frame = frame.with_columns(none.alias("date"))
        if column is None:
            names = ("segment", "dimension") if by_day else ("segment", "dimension", "thin")
            frame = frame.with_columns(*(none.alias(name) for name in names))
            if not by_day:
                return told_apart(frame, result)
        thin = nw.lit(False)
        for note in result.notes:
            if note.code == "small_days":
                days = nw.col("date").cast(nw.String).is_in(list(note.details["days"]))
                thin = thin | ((nw.col("metric") == note.metric) & days)
            if note.code == "small_segments":
                for segment, arms in note.details["units"].items():
                    keys = (nw.col("metric") == note.metric) & (nw.col("segment") == segment)
                    thin = thin | (keys & nw.col("arm").is_in(list(arms)))
        if column is not None:
            frame = frame.with_columns(nw.lit(column).alias("dimension"))
        return told_apart(frame.with_columns(thin.alias("thin")), result)

    @property
    def first(self) -> object:
        return next(iter(self.parts.values()))[0][1]

    @property
    def decisions(self) -> "Decisions":
        decision = self.first.decision
        return Decisions(Program(decision.verdict, list(decision.reasons)))

    @property
    def metadata(self) -> dict:
        parts = [part for listed in self.parts.values() for part in listed]
        notes = {"notes": set(), "segment_notes": set()}
        for column, result in parts:
            notes["notes" if column is None else "segment_notes"] |= {
                " ".join(filter(None, (note.code, (note.metric or "").split(BY)[0], note.arm)))
                for note in result.notes
                if note.code not in NEW_NOTES
            }
        return {name: sorted(given) for name, given in notes.items()}

    def __getattr__(self, name: str) -> object:
        raise (AttributeError(name) if name.startswith("__") else LeftOut(f"today only: {name}"))


class Today(shared.Today):
    """What the script imports from today's package, answered by the surface of ``API.md``."""

    IncrementWarning = UserWarning
    Method, MethodSpec = Method, MethodSpec
    View = View

    BreakoutIdentity = BreakoutIdentity

    @staticmethod
    def metrics(experiment: Bound, reader: object) -> list:
        return [Named(name) for name in experiment.names]

    def __getattr__(self, name: str) -> object:
        if name.startswith("__"):
            raise AttributeError(name)
        if name in (
            "workflows",
            "estimators",
            "tables",
            "errors",
            "impute",
        ):  # submodules
            return self
        if name == "CodedError":
            return self.impl.IncrError
        reason = UNITS.get(name, f"today only: {name}")
        if name[:1].isupper():
            return Absent(name, (Elsewhere,), {"reason": reason})
        return functools.partial(leave_out, reason)

    # Declarations.

    def CupedCovariate(self, *, missing: object = "refuse", **given: object) -> CupedCovariate:
        """A covariate, whose rule for gaps is refused as it is written."""
        words = {"covariate": "other", "covariate_missing": GAPS.get(missing, missing)}
        self.attempt(self.impl.mean, "value", **words)
        return CupedCovariate(missing=missing, **given)

    CupedCovariateBinding = CupedCovariate

    @functools.cached_property
    def MetricSpec(self) -> type[Declared]:
        """A metric without its role: built once here, so a fault in it is refused as it is written."""

        class MetricSpec(Declared):
            def __init__(spec, **given: object) -> None:
                super().__init__(lambda: self.metric(given), **given)

        return MetricSpec

    def metric(self, given: Mapping, *, method: object = None, **role: object) -> object:
        """``MetricSpec`` as ``incr.mean``, ``incr.ratio`` or ``incr.conversion``."""
        given = dict(given)
        declared = as_method(given.pop("decision_method", None))
        method = declared if method is None else method
        others = given.pop("sensitivity_methods", None) or ()
        labels = [getattr(one, "name", one) for one in (declared, *others)]
        if len(set(labels)) < len(labels):
            raise NotExpressible("two methods of one name on a metric")
        for other in others:
            other.held  # noqa: B018 -- a fault in it is refused as the metric is written
        name, kind = given.pop("name"), given.pop("type", "mean")
        for option in (kind, *given):
            if option in UNITS and given.get(option, option) is not None:
                raise LeftOut(UNITS[option])
        if kind not in ("mean", "ratio", "conversion", "retention"):
            raise NotExpressible(f"MetricSpec(type={kind!r})")
        if kind == "ratio":
            columns = given.pop("numerator", None), given.pop("denominator", None)
        else:
            columns = (given.pop("value_column", None) or name,)
        band = given.pop("threshold_days", None)
        if kind == "retention":
            columns = (*columns, tuple(band) if isinstance(band, list) else band)
        elif band is not None:
            given["threshold_days"] = band
        if (window := given.pop("window_days", None)) is not None:
            role["days"] = window
        if "preferred_direction" in given:
            better = given.pop("preferred_direction")
            role["better"] = BETTER.get(better, better)
        if "missing" in given:
            missing = given.pop("missing")
            role["missing"] = MISSING.get(missing, missing)
        limits = given.pop("winsorization", None)
        limits = limits.given if isinstance(limits, Declared) else limits
        if not isinstance(limits, (Mapping, type(None))):
            raise NotExpressible("winsorization=<not a mapping>")
        if limits is not None and all(value is None for value in limits.values()):
            raise NotExpressible("a cap without a limit, which is no cap given")
        for limit, value in (limits or {}).items():
            if limit not in LIMITS:
                raise NotExpressible("winsorization at a percentile of this table")
            role[LIMITS[limit]] = value
        method = as_method(method)
        words = (
            {"method": method} if isinstance(method, str) else dict(method.held if method else {})
        )
        role = {name: value for name, value in (words | role).items() if name != CATEGORIES}
        if given:
            raise NotExpressible(f"MetricSpec(type={kind!r}, {min(given)}=)")
        return self.attempt(getattr(self.impl, kind), *columns, name=name, **role)

    def ExperimentMetric(self, **given: object) -> Declared:
        """An entry of a plan: the metric's name with the margins that go on the metric itself."""

        def build() -> dict:
            for key in given:
                if key in UNITS:
                    raise LeftOut(UNITS[key])
            if "metric" not in given or set(given) - {
                "metric",
                "decision_method",
                *MARGINS,
            }:
                raise NotExpressible(f"ExperimentMetric({', '.join(sorted(given))})")
            method = given.get("decision_method")
            if method is not None and not getattr(method, "portable", False):
                raise NotExpressible("ExperimentMetric(decision_method=Method(...))")
            _numbers(given)
            margins = {MARGINS[key]: value for key, value in given.items() if key in MARGINS}
            if margins:  # "lower", under which a margin may be over 1
                guarded = {"role": "guardrail", "better": "lower", **margins}
                self.attempt(self.impl.mean, given["metric"], **guarded)
            return margins | ({} if method is None else {"decision": method})

        return Declared(build, **{"name": given.get("metric"), **given})

    def Winsorization(self, **limits: object) -> Declared:
        """The limits of a metric, refused as they are written."""
        built = Declared(lambda: self.metric({"name": "value", "winsorization": limits}), **limits)
        built.has_percentile = any(name.endswith("percentile") for name in limits)
        return built

    def MultiplicitySpec(self, **given: object) -> dict:
        """The correction over segments; refused as it is written, as today."""
        if given.get("correction") is None or given.get("q", 0) is None:
            raise NotExpressible("MultiplicitySpec without a correction, or with q=None")
        _numbers(given)
        words = {"segment_correction": CORRECTION.get(given["correction"], given["correction"])}
        words |= {"segment_fdr": given["q"]} if "q" in given else {}
        self.attempt(self.impl.Spec, **words)
        return words

    def AnalysisPlan(self, **given: object) -> Declared:
        """The plan's levels, side and corrections as keywords; its roles go on the metrics."""

        def build() -> dict:
            for key, value in given.items():
                if key in UNITS:
                    raise (value.refused if isinstance(value, Declared) else LeftOut(UNITS[key]))
                if key not in {
                    *PLAN,
                    "primary",
                    "secondaries",
                    "guardrails",
                    "view_multiplicity",
                }:
                    raise NotExpressible(f"AnalysisPlan({key}=)")
                if key in PLAN and value is None:
                    raise NotExpressible(f"AnalysisPlan({key}=None): None is a keyword not given")
            for role in ("primary", "secondaries", "guardrails"):
                self.entries(role, given.get(role, ()))
            _numbers(given)
            words = {PLAN[key]: value for key, value in given.items() if key in PLAN}
            for (
                key,
                value,
            ) in words.items():  # each alone: today's plan does not combine them
                self.attempt(self.impl.Spec, **{key: value})
            segments = given.get("view_multiplicity") or {}
            if isinstance(segments, str):
                raise NotExpressible("view_multiplicity=<text>")
            if "correction" in segments:
                segments = self.MultiplicitySpec(**segments)
            return words | segments

        return Declared(build, **given)

    def Randomized(self, *, control_group: object, **given: object) -> Declared:
        """The control, and the shares and the scheme for ``incr.Randomized``."""

        def build() -> dict:
            words = {SHARES[key]: value for key, value in given.items() if value is not None}
            design = self.attempt(self.impl.Randomized, **words)
            self.attempt(self.impl.Spec, control=control_group, design=design)
            return words

        return Declared(build, control=control_group)

    # The call.

    def entries(self, role: str, given: object) -> list:
        """The names and entries under one role; in the new words a metric says its own role."""
        if role == "guardrails" and given is None or role != "primary" and isinstance(given, str):
            raise NotExpressible(f"AnalysisPlan({role}=<not a list>)")
        listed = [] if given is None else _listed(given)
        entries = [self.ExperimentMetric(**e) if type(e) is dict else e for e in listed]
        for entry in entries:
            if isinstance(entry, str):
                continue
            if "metric" not in getattr(entry, "given", ()):
                raise NotExpressible(f"AnalysisPlan({role}=<neither a name nor an entry>)")
            entry.held  # noqa: B018 -- a fault in an entry is refused here
        return entries

    def roles(self, plan: Declared | None, names: list[str]) -> dict[str, dict]:
        """Metric -> its role and margins. A metric the plan does not name is a secondary."""
        if plan is None:
            return {}
        out: dict[str, dict] = {}
        for role, key in ROLES.items():
            for entry in self.entries(key, plan.given.get(key, ())):
                margins = entry.held if isinstance(entry, Declared) else {}
                name = entry.name if isinstance(entry, Declared) else entry
                if name in out:
                    raise NotExpressible("a plan that names one metric twice")
                if name not in names:
                    raise NotExpressible("a plan that names a metric the call does not have")
                out[name] = {"role": role, **margins}
        rest = [name for name in names if name not in out]
        if rest and plan.given.get("secondaries") is not None:
            raise NotExpressible("a plan that lists its secondaries and leaves a metric out")
        return out | dict.fromkeys(rest, {"role": "secondary"})

    def specs(self, metrics: object, frame: object) -> list:
        """The metrics as today's declarations; a bare name takes its kind from its column's type."""
        if isinstance(metrics, Declared):
            raise NotExpressible("metrics=<one metric, not a list>")
        if isinstance(metrics, Mapping):
            if not all(isinstance(kind, str) for kind in metrics.values()):
                raise NotExpressible("metrics={name: <not a type>}")
            return [self.MetricSpec(name=name, type=kind) for name, kind in metrics.items()]

        def one(entry: object) -> object:
            if isinstance(entry, dict):
                return self.MetricSpec(**entry)
            if not isinstance(entry, str):
                return entry
            schema = nw.from_native(frame).schema if frame is not None else {}
            if entry not in schema:
                return self.MetricSpec(name=entry)
            if schema[entry].is_integer():
                raise NotExpressible("a bare metric name over a column of whole numbers")
            boolean = schema[entry] == nw.Boolean
            return self.MetricSpec(name=entry, type="conversion" if boolean else "mean")

        if isinstance(metrics, str):
            return [one(metrics)]
        return [one(entry) for entry in metrics] if isinstance(metrics, (list, tuple)) else metrics

    def bound(
        self,
        source: Callable[[object], tuple[object, dict]],
        metrics: object,
        frame: object,
        plan: Declared | None,
        *,
        clustered: bool = False,
        columns: Sequence[str] = (),
    ) -> tuple[Bound, Bound]:
        """The analysis: ``source`` turns the metrics into the data and the keywords of its kind."""
        words = plan.held if plan is not None else {}
        whole = {name: value for name, value in words.items() if not name.startswith("segment_")}
        split = dict(words)
        if "fdr" in words and "segment_correction" not in words:
            split = {"segment_fdr": words["fdr"], **words}  # today one q serves both
        specs = self.specs(metrics, frame)
        listed = isinstance(specs, list)
        names = [spec.name for spec in specs if isinstance(spec, Declared)] if listed else []
        roles = self.roles(plan, names)

        made: dict[tuple, object] = {}

        def analyze(
            only: Iterable[str],
            *,
            decision=None,
            beside: object = None,
            by=None,
            trend=None,
        ) -> object:
            asked = (tuple(only), id(decision), id(beside), by, trend)
            if asked in made:
                return made[asked]
            built, chosen = specs, []
            if listed:
                chosen = [one for one in specs if not isinstance(one, Declared) or one.name in only]
                given = roles
                if by is not None and plan is None:  # so that a method beside is no family member
                    given = dict.fromkeys(names, {"role": "secondary"})
                built, chosen = self.with_methods(chosen, given, decision, beside)
            data, keywords = source(built)
            texts = {name for held in chosen for name in held.get(CATEGORIES, ())}
            data = as_text(data, texts) if texts else data
            given = whole if by is None else {**split, "by": by}
            if trend is not None:
                given = {**given, "trend": trend}
            made[asked] = self.attempt(self.impl.analyze, data, **keywords, **given)
            self.analyses.append(made[asked])
            return made[asked]

        of = {"planned": plan is not None, "clustered": clustered, "names": names}
        if any(
            isinstance(one, Declared) and one.given.get("type") == "quantile"
            for one in (specs if isinstance(specs, list) else ())
        ):
            of["eager"] = False  # it has no rows by segment, which is refused if a view asks
        bound = Bound(analyze, **of, columns=columns)
        return bound, bound

    def with_methods(
        self, specs: list, roles: Mapping, decision: object, beside: object
    ) -> tuple[list, list[Mapping]]:
        """Each metric with its deciding method, and once more for each method beside it: that is a
        metric without a role, under the same margin. Then what each method holds."""
        built, held = [], []
        for spec in specs:
            if not isinstance(spec, Declared):
                built.append(spec)
                continue
            role = dict(roles.get(spec.name, {}))
            entry = role.pop("decision", None) or spec.given.get("decision_method")
            deciding = as_method(entry if decision is None else decision)
            built.append(self.metric(spec.given, method=deciding, **role))
            held.append(getattr(deciding, "held", None) or {})
            others = spec.given.get("sensitivity_methods") if beside is None else beside
            labels = [getattr(one, "name", one) for one in (deciding, *(others or ()))]
            if len(set(labels)) < len(labels):
                raise NotExpressible("two methods of one name on a metric")
            for method in others or ():
                given = {"name": spec.name, "value_column": spec.name, **spec.given}
                if given.get("type") == "ratio":
                    del given["value_column"]
                given["name"] = f"{spec.name}{BY}{method.name}"
                margin = {name: value for name, value in role.items() if name != "role"}
                built.append(self.metric(given, method=method, **margin))
                held.append(method.held)
        return built, held

    def design(self, control: object, design: object, cluster: object = None) -> dict:
        """``control=`` or ``design=``, and ``cluster=``, as the keywords control and design."""
        if control is not None and design is not None:
            raise NotExpressible("control= beside a design that names it")
        shares = {}
        if design is not None:
            shares, control = design.held, design.given["control"]
        if cluster is not None:
            shares = {**shares, "cluster": cluster}
        words = {} if control is None else {"control": control}
        if shares:
            words["design"] = self.attempt(self.impl.Randomized, **shares)
        return words

    @staticmethod
    def label_only(experiment_id: object) -> None:
        """An experiment id labels today's outputs and nothing compared; an empty one is refused."""
        if experiment_id == "":
            raise NotExpressible("experiment_id=''")

    def from_frame(  # noqa: PLR0913
        self,
        frame: object,
        *,
        shape: str,
        unit: object,
        group: object,
        metrics: object,
        control: object = None,
        design: object = None,
        plan: object = None,
        cluster: object = None,
        on_unassigned: object = "error",
        exposure_date: object = None,
        experiment_id: object = None,
        intervention_grain: str | None = None,
        breakouts: object = None,
        uptake: object = None,
        date: object = None,
        observation_end: object = None,
    ) -> tuple[Bound, Bound]:
        """``from_frame(shape="summary")`` as the data and keywords of ``incr.analyze``."""
        if observation_end is not None:
            raise NotExpressible("observation_end=: drop the later rows")
        if breakouts is not None and len(set(breakouts)) < len(breakouts):
            raise NotExpressible("breakouts= that name one column twice")
        if uptake is not None:
            raise LeftOut("unit: encouragement")
        if shape not in ("summary", "panel") or (shape == "panel") != (date is not None):
            raise NotExpressible(f"shape={shape!r}")
        if intervention_grain is not None and cluster is None:
            raise NotExpressible("intervention_grain= without a cluster")
        self.label_only(experiment_id)
        keywords = {"arm": group, "unit": unit, **self.design(control, design, cluster)}
        if exposure_date is not None:
            keywords["exposed"] = exposure_date
        if date is not None:
            keywords["date"] = date
        if on_unassigned == "exclude":  # the user drops these rows, as the new refusal tells
            placed = [name for name in (group, exposure_date) if name is not None]
            assigned = nw.from_native(frame).drop_nulls(placed)
            frame = assigned.to_native()
        elif on_unassigned != "error":
            raise NotExpressible(f"on_unassigned={on_unassigned!r}")

        def source(built: object) -> tuple[object, dict]:
            return frame, {**keywords, "metrics": built}

        of = {"clustered": cluster is not None, "columns": tuple(breakouts or ())}
        return self.bound(source, metrics, frame, plan, **of)

    def moments_from_summaries(
        self,
        rows: Iterable,
        *,
        metrics: object,
        control: object,
        study_id: object = None,
        assignment_counts: object = None,
    ) -> Declared:
        """Rows of n, mean and variance, or counts, as the table ``Summary.from_stats`` reads."""

        def build() -> pl.DataFrame:
            if assignment_counts is not None:
                raise NotExpressible("assignment_counts= of a summary")
            if study_id is not None:
                raise NotExpressible("study_id=")
            if not isinstance(metrics, Mapping) or "ratio" in metrics.values():
                raise NotExpressible("metrics of a summary that are no name-to-type mapping")
            stats = _as_table([self.stats_row(row) for row in rows])
            self.from_stats(stats, metrics=metrics, control=control)
            return stats

        return Declared(build)

    @staticmethod
    def stats_row(row: object) -> object:
        if not isinstance(row, Mapping):
            return row
        out = {STATS.get(key, key): value for key, value in row.items()}
        if isinstance(variance := row.get("var"), Real):
            out["sd"] = math.copysign(math.sqrt(abs(variance)), variance)
        return out

    def from_stats(self, stats: pl.DataFrame, *, metrics: object, plan=None, **design) -> tuple:
        words = self.design(design.get("control"), design.get("design"))
        return self.bound(
            lambda built: (
                self.attempt(self.impl.Summary.from_stats, stats, metrics=built),
                words,
            ),
            metrics,
            None,
            plan,
        )

    def from_moments(
        self,
        rows: object,
        *,
        metrics: object,
        experiment_id: object = None,
        **options: object,
    ) -> tuple[Bound, Bound]:
        if not isinstance(rows, Declared):
            raise LeftOut("source: moments file")
        self.label_only(experiment_id)
        return self.from_stats(rows.held, metrics=metrics, **options)

    def run(  # noqa: PLR0913
        self,
        experiment: Bound,
        reader: Bound,
        *,
        metrics: object = None,
        decision_method: Declared | None = None,
        sensitivity_methods: object = None,
        exploratory_metrics: object = (),
        estimands: object = ("itt",),
        value_scale: object = None,
        population: object = "assigned",
        coherence: object = "captured",
        prior: object = None,
        run_id: object = None,
        views: object = None,
        results_store: object = None,
        comparisons: object = None,
        decision_log: object = None,
    ) -> Ran:
        """The analysis already made, or made again for the options that change it."""
        if prior is not None:
            raise LeftOut("unit: bayes")
        if comparisons is not None:
            raise LeftOut("unit: custom comparisons")
        if population == "triggered":
            raise LeftOut("unit: warehouse")
        for name, unlike in {
            "exploratory_metrics": bool(exploratory_metrics),
            "estimands": list(estimands) != ["itt"],
            "value_scale": value_scale is not None,
            "coherence": coherence not in ("captured", "live"),
        }.items():
            if unlike:
                raise NotExpressible(f"run({name}=)")
        chosen = experiment.views if views is None else views
        if not chosen or len(set(chosen)) < len(chosen) or not set(chosen) <= set(experiment.views):
            raise NotExpressible("run(views=): a choice that is no set of the declared views")
        parts = {}
        for view in chosen:
            only = (
                tuple(one.name for one in view.metrics)
                or metrics
                or (experiment.names if metrics is None else ())
            )
            known = set(only) <= set(experiment.names)
            if not only or len(only) != len(set(only)) or not known:
                raise NotExpressible("metrics=: a choice that is no set of the declared metrics")
            whole = set(only) == set(experiment.names)
            if view.view == "run" and experiment.planned and not whole:
                raise NotExpressible("metrics=: a part of a plan, at the whole plan's levels")
            over = experiment.over(view)
            methods = {"decision": decision_method, "beside": sensitivity_methods}
            made = [
                experiment.analyze(only, **methods, by=column, trend=view.trend) for column in over
            ]
            parts[view] = list(zip(over, made, strict=True))
        return Ran(parts)

    # The arm-size check.

    def unit_counts(self, experiment: Bound, reader: Bound) -> dict:
        if experiment.clustered:
            raise NotExpressible("unit counts of a clustered call, whose arm check counts clusters")
        counts = experiment.result.sample_ratio.counts
        if not counts:
            raise NotExpressible("unit counts a summary does not have")
        return dict(counts)

    def srm(self, experiment: Bound, reader: Bound, **options: object) -> dict:
        """Today refuses a check it cannot make; the new result says it was not made."""
        if options:
            raise LeftOut("unit: srm_health")
        found = experiment.result.sample_ratio
        if found.finding not in ("consistent", "mismatch"):
            raise LeftOut("an arm-size check that cannot be made")
        return {"observed": dict(found.counts), "is_srm": found.finding == "mismatch"}


# What a saved row says, in the new names.


def no_base(row: Mapping) -> bool:
    base, lift = number(row["mean_control"]), number(row["lift"])
    if (
        base is None and lift and row["abs_diff"]
    ):  # a ratio over clusters is saved without its arm values
        base = number(row["abs_diff"]) / lift
    return row["n_clusters"] is not None and base is not None and base <= 0


def without_lift(row: Mapping) -> Mapping | None:
    """Today's clustered row over a control mean at or below zero, as ``NO_BASE`` has it: no lift,
    the difference tested and shown. None for any other row."""
    if not no_base(row) or row["abs_diff"] is None:
        return None
    out = defaultdict(lambda: None, {**row, "lift": None, "lb": None, "ub": None, RULED: NO_BASE})
    if number(row["null_lift"]) != 0:  # a margin on a lift that is not there
        return out | {"p_value": "float:1.0", "stat_sig": False}
    if not number(row["abs_se"]):  # two constant arms, which are not tested by unit either
        return out | {"p_value": None, "stat_sig": None}
    if row["null_abs"] is None and row["p_value"] is not None:
        ratio = number(row["abs_diff"]) / number(row["abs_se"])
        tail = {"greater": ratio, "less": -ratio}.get(row["alternative"], abs(ratio))
        sides = 2 if row["alternative"] == "two-sided" else 1
        chance = sides * float(stdtr(number(row["abs_reference_df"]), -tail))
        out["p_value"] = f"float:{chance!r}"
        lower, upper = number(row["abs_lb"]), number(row["abs_ub"])
        higher = lower is not None and lower > 0 and row["alternative"] != "less"
        lowered = upper is not None and upper < 0 and row["alternative"] != "greater"
        out["stat_sig"] = higher or lowered
    return out


def chosen(rows: Mapping[int, Mapping]) -> set[int]:
    """The rows Benjamini and Hochberg's procedure selects among the secondaries."""
    tests = [(number(row["p_value"]), at) for at, row in rows.items() if row["family_q"]]
    tests = sorted((1.0 if p is None else p, at) for p, at in tests)
    cut = [p <= number(rows[at]["family_q"]) * k / len(tests) for k, (p, at) in enumerate(tests, 1)]
    return {at for _, at in tests[: max((k for k, below in enumerate(cut, 1) if below), default=0)]}


def as_day(given: object) -> object:
    """A day as recorded, whatever type its library gave it: a date, a number or a label."""
    if is_null(given) or not isinstance(given, str):
        return given if given is None or is_null(given) else str(given)
    given = re.sub(r"^(date|datetime):", "", given)
    if given.startswith("float:"):
        number_ = float(given[6:])
        return str(int(number_)) if number_.is_integer() else str(number_)
    return given[:10] if re.match(r"\d{4}-\d\d-\d\d", given) else given


def finding(row: Mapping, shown: Mapping) -> str | None:
    """The row's conclusion, from its test and the interval on its scale."""
    if shown["effect"] is None:
        return "unavailable"
    on_lift = number(row["null_lift"]) != 0  # a margin on the lift, on the difference, or none
    margin = on_lift or row["null_abs"] is not None
    if row["stat_sig"] is None or (on_lift and row["lift"] is None):
        return FREE  # an effect, and a test that today did not evaluate
    if no_base(row) and not row[RULED] and (on_lift or row["lift"] is None):
        return "inconclusive"  # today certifies no margin there, and settles no side without a lift
    if not row["stat_sig"] or row["discovery"] is False:
        return "inconclusive"  # a selected row whose interval still holds the null included
    if margin:
        return "no_worse"
    difference = number(row["abs_diff"])
    lower, upper = number(shown["effect_lower"]), number(shown["effect_upper"])
    if not (lower is not None and lower > 0) and not (upper is not None and upper < 0):
        return "inconclusive"  # rejected, but the interval does not settle the side
    higher = difference > 0  # not the lift's sign, which a control below zero turns round
    better = BETTER.get(row["preferred_direction"])
    if better is None:
        return "higher" if higher else "lower"
    return "better" if (better == "higher") == higher else "worse"


def new_row(row: Mapping, detail: Mapping) -> dict:
    """One saved row under the new names. ``detail`` is the same row saved as an object."""
    if "value" in row:  # one arm's own value, by day
        names = {"value": "value", "value_lower": "lb", "value_upper": "ub", "n": "n"}
        keys = ("metric", "arm", "segment", "dimension", "date")
        out = {name: row.get(SAME[name]) for name in keys} | {"sensitivity": None}
        return out | {name: row.get(today) for name, today in names.items()}
    out = {name: row.get(today) for name, today in SAME.items()}
    split = row["dimension"] is not None or row["ds"] is not None
    out["thin"] = bool(row["low_reliability"]) if split else None
    beside = row["method_role"] == "sensitivity"
    out["sensitivity"] = row["method"] if beside else None
    out["role"] = FREE if beside else row["role"]
    if row["role"] == "exploratory":  # by segment today hides the role a metric has
        out["role"] = None if row["dimension"] is None else FREE
    nothing = out["lift"] is None and out["diff"] is None
    scale = "diff" if row["null_abs"] is not None or out["lift"] is None else "lift"
    for end in ("", "_lower", "_upper"):
        out[f"effect{end}"] = None if nothing else out[f"{scale}{end}"]
    out["scale"] = FREE if nothing else scale
    on_diff = scale == "diff"
    level = number(row["abs_alpha"] if on_diff else detail.get("lift.alpha"))
    out["confidence"] = FREE if level is None else f"float:{1 - level!r}"
    out["se"] = row["abs_se"] if on_diff else detail.get("lift.log_se", FREE)
    out["df"] = row["abs_reference_df" if on_diff else "reference_df"]
    counted = [key for key in ("binomial_set", "delta_evidence") if f"{key}.x_c" in detail]
    for arm, count in {"control": "x_c", "treatment": "x_t"}.items():
        known = detail.get(f"{counted[0]}.{count}") if counted else FREE
        out[f"successes_{arm}"] = (
            known if row["metric_type"] in ("conversion", "retention") else None
        )
    out["finding"] = finding(row, out) if row["ds"] is None else "monitoring"
    if row["abs_diff"] is not None and row["mean_control"] is None and row["n_clusters"] is None:
        hidden = (
            "control",
            "treatment",
            "n_control",
            "n_treatment",
        )  # by today, of a regression
        out |= {name: FREE for name in hidden if out[name] is None}
    if row["excluded"] is not None:  # why a row is empty; its units are counted all the same here
        out |= {name: FREE for name in ("n_control", "n_treatment") if out[name] is None}
        out["thin"] = FREE
    out[LEVEL] = None if row["abs_alpha"] is None else 1 - number(row["abs_alpha"])
    return out


def limited(rows: Mapping) -> tuple[set[str], set[str]]:
    """The metrics whose cap or floor moved a value, by today's counts, and those with a count
    missing: a metric without limits, or a row that today left empty."""
    moved, silent = set(), set()
    for row in rows.values():
        ends = [f"{arm}_n_{end}" for arm in ("control", "treatment") for end in ("lower", "upper")]
        counts = [row.get(f"winsor_{name}") for name in ends]
        counts = [None if is_null(count) else number(count) for count in counts]
        silent |= {row["metric"]} if None in counts else set()
        moved |= {row["metric"]} if any(counts) else set()
    return moved, silent


def saved_notes(saved: Mapping, case: str, rows: Mapping) -> tuple[set[str], set[str]]:
    """The notes of a case: ``code metric arm`` from the advisories on its rows; ``code metric``
    from its warnings, which name no treatment arm, where no row carries them."""
    noted, warned = set(), set()
    for row in rows.values():
        for key, given in row.items():
            if start := re.fullmatch(r"(advisories\.\$json\[\d+\]\.)code", key):
                known = [
                    note
                    for (code, needs), note in ADVISORIES.items()
                    if code == given and any(name.startswith(start[1] + needs) for name in row)
                ]
                # Today repeats an advisory on the arm's other rows; its context names the metric.
                named = (row.get(f"{start[1]}context.{name}") for name in ("metric_name", "metric"))
                about = f"{next(filter(None, named), row['metric'])} {row['group_id']}"
                if given not in NO_NOTE:
                    noted.update(f"{note} {about}" for note in known or [given])
    for key, given in saved.items():
        if given in WARNINGS and re.match(re.escape(case) + r"(bind_)?warned\[\d+\]\.code$", key):
            about = key.removesuffix("code") + "context.metric"
            warned.add(f"{WARNINGS[given]} {saved.get(about) or saved[f'{about}_name']}")
    return noted, warned - {note.rpartition(" ")[0] for note in noted}


class Plain(shared.Unit):
    name, module, adapter = "plain", "incr", Today
    promises = (
        *("analyze", "mean", "ratio", "conversion", "Randomized", "Spec", "IncrError"),
        *(
            "Summary.from_stats",
            "Result.rows",
            "Result.decision",
            "Result.sample_ratio",
        ),
    )
    key = ("metric", "arm", "dimension", "segment", "date", "sensitivity")
    table = re.compile(
        r"readout(:[\w:]+)?(\.frame)?$"
    )  # where a case saves its rows, and its verdict
    program = "decisions.program"
    steps = ("bind", "run")
    columns, outside, skipped = COLUMNS, OUTSIDE, SKIPPED_CALLS
    refusals, allowed, labels = REFUSALS, ALLOWED, LABELS

    def expected(self, saved: Mapping, site: str, rows: dict[int, dict]) -> dict[int, dict]:
        details = self.details(saved, site)
        known, out = self.known(rows), {}
        ruled = {index: without_lift(row) or row for index, row in known.items()}
        moved = chosen(ruled) != chosen(known)  # then the secondaries' levels move with them
        for index, row in ruled.items():
            out[index] = new_row(row, details[index])
            why = row["excluded"] if row["ds"] is None else row["unavailable"]
            if (row["dimension"] or row["ds"]) and why == "nonpositive_mean":
                out[index] |= dict.fromkeys(BESIDE_THE_LIFT, FREE) | {RULED: BY_SEGMENT}
            if row is not known[index]:
                out[index][RULED] = NO_BASE
                if number(row["null_lift"]) != 0 or row["stat_sig"] is None:
                    out[index]["finding"] = "unavailable"
            if moved and row["family_q"]:
                fixed = (
                    "metric",
                    "arm",
                    *(name for name in EVERY if not name.endswith("er")),
                )
                out[index] |= {name: FREE for name in COLUMNS if name not in fixed}
                out[index].setdefault(RULED, f"selected together with such a row: {NO_BASE}")
        return out

    @staticmethod
    def known(rows: Mapping[int, Mapping]) -> dict[int, defaultdict]:
        """Saved rows with None for a null, which some scripts leave out."""
        return {
            index: defaultdict(lambda: None, {k: None if is_null(v) else v for k, v in row.items()})
            for index, row in rows.items()
        }

    def verdict_moves(self, saved: Mapping, case: str) -> bool:
        """Whether ``NO_BASE`` changes the finding of a primary or a guardrail of this case."""
        tables = {site: rows for site, rows in self._tables(saved).items() if site.startswith(case)}
        for site, rows in tables.items():
            if self.table.sub("", site) != case:
                continue
            for row in self.known(rows).values():
                ruled = without_lift(row)
                if ruled and row["role"] in ("primary", "guardrail"):
                    if number(row["null_lift"]) != 0:
                        return True
                    if finding(row, new_row(row, {})) != finding(ruled, new_row(ruled, {})):
                        return True
        return False

    def _keys(self, row: Mapping) -> tuple:
        return super()._keys({**row, "date": as_day(row.get("date"))})

    def surplus(self, new: Mapping) -> str | None:
        return None if new.get("sensitivity") is None else ONE_ROW

    def met(self, row: Mapping, new: Mapping) -> Mapping:
        """A method beside the deciding one is a metric without a role here: it is tested at the
        whole level, and by segment in a family of its own. Its bounds count at an equal level."""
        if "value" in row:
            return row
        if row["selected"] is None and new.get("selected") is False and row["effect"] is None:
            row = {
                **row,
                "selected": FREE,
            }  # it counts in its family, and is never selected
        level, new_level = row.get(LEVEL), number(new.get("confidence"))
        if row["sensitivity"] is None or level is None:
            return row
        free = {"selected": FREE} | ({"finding": FREE} if new.get("selected") is not None else {})
        if new_level is None or abs(level - new_level) > 1e-12:
            free |= dict.fromkeys(
                (*AT_A_LEVEL, "p_value"), FREE
            )  # an exact p-value knows its level
        return {**row, **free}

    def respelled(self, key: tuple) -> tuple:
        """``true`` for ``True``, ``1`` for ``1.0``, and a time without its empty fraction."""
        rule = re.compile(r"^(True|False)$|(?<=\d)\.0$|(?<=:\d\d)\.0+$")
        return tuple(
            rule.sub(lambda m: (m[1] or "").lower(), part) if isinstance(part, str) else part
            for part in key
        )

    def objects(self, site: str) -> str:
        """Where the rows of a table are saved as objects too."""
        return site.removesuffix("readout") + "rows["

    def details(self, saved: Mapping, site: str) -> dict[int, dict]:
        """What is saved of each row beside its frame: here, the same row as an object."""
        detail: dict[int, dict] = defaultdict(dict)
        start = self.objects(site)
        for key, value in saved.items():
            if key.startswith(start):
                index, _, name = key[len(start) :].partition("].")
                detail[int(index)][name] = value
        return detail

    def check_table(
        self, out: Outcome, saved: Mapping, new: Mapping, site: str, rows: Mapping
    ) -> None:
        """The verdict's reasons as a set, and the notes by code and metric."""
        case = self.table.sub("", site)
        program = f"{case}{self.program}."

        def values(start: str) -> list:
            return [value for key, value in new.items() if key.startswith(start)]

        if f"{program}status" in saved and not self.verdict_moves(saved, case):
            codes = [value for key, value in saved.items() if key.startswith(program + "reason_")]
            ours = [code for code in codes if code.startswith(("decision.", "integrity."))]
            want = {REASONS.get(code, code) for code in ours} - {None}
            got = set(values(program + "reason_codes["))
            split = all(row.get("dimension") is not None for row in rows.values())
            got -= {"incomplete_scope"} if split else set()  # a reading by segment decides nothing
            if all(row.get("role") != "primary" for row in rows.values()):
                want, got = want - NO_PRIMARY, got - NO_PRIMARY
            out.check(f"{case}decision.reasons", sorted(want), sorted(got, key=str))
        if not any(key.startswith(f"{case}metadata") for key in new):
            return  # a script that does not record the result's notes
        noted, warned = saved_notes(saved, case, rows)
        split = any(row.get("dimension") is not None for row in rows.values())
        given = values(f"{case}metadata.{'segment_' * split}notes[")
        given = {about if (about := note.rpartition(" ")[0]) in warned else note for note in given}
        moved, silent = limited(rows)
        noted |= {f"values_limited {name}" for name in moved}
        given -= {f"values_limited {name}" for name in silent - moved}
        out.check(f"{case}notes", sorted(noted | warned), sorted(given))

    def check_call(self, out: Outcome, saved: Mapping, new: Mapping, live: tuple | None) -> None:
        """No refusal names a unit of the data."""
        for error in self.today.errors:
            if named := UNIT_ID.search(f"{error} {getattr(error, 'value', None)!r}"):
                out.check(f"refusal {type(error).__name__}", "<no unit id>", named[0])

    def check_row(self, out: Outcome, name: str, saved: Mapping, new: Mapping) -> None:
        """A row has a reason when a number it shows, or its lift, is missing, and else has none."""
        if "value" in saved:  # one arm's own value has no reason
            return
        if ruling := saved.get(RULED):
            out.allowed.append((name, ruling))
            given = new.get("reason")
            if ruling == NO_BASE and saved["p_value"] is not None:
                out.check(f"{name}.reason", "nonpositive_mean", given)
            if ruling == BY_SEGMENT:
                words = ("nonpositive_mean", "zero_variance", *NO_RATIO)
                out.check(f"{name}.reason", "nonpositive_mean", given, equal=given in words)
            return
        reason = new.get("reason")
        if any(saved[column] == FREE for column in EVERY):
            return
        if saved["lift"] is None or any(saved[column] is None for column in SHOWN):
            given = isinstance(reason, str) and bool(reason)
            out.check(f"{name}.reason", "<a reason>", reason, equal=given)
        elif all(saved[column] is not None for column in EVERY):
            out.check(f"{name}.reason", None, reason, equal=is_null(reason))
        else:
            out.not_compared["reason of a bound missing on the scale not shown"] += 1

    def outside_of(self, saved: Mapping, key: str) -> tuple | None:
        """Besides the list: what a ruling moves, and the echo of a declaration the script wrote."""
        found = super().outside_of(saved, key)
        verdict = re.match(r"(.*?\.)(decisions\.)?program\.status$", key)
        if found is None and verdict and self.verdict_moves(saved, verdict[1]):
            return None, False, NO_BASE
        parts = re.split(r"(?=[.\[])", key)
        owners = ("".join(parts[:end]) for end in range(1, len(parts)))
        if found is None and any(saved.get(f"{owner}.$type") in ECHOES for owner in owners):
            return None, False, "echo of a declaration"
        return found

    def example(self, rows: int) -> Callable[[], object]:
        """Journey 1 of ``API.md``: a mean, a ratio and a conversion on one row per user."""
        rng, incr = np.random.default_rng(1), self.implementation
        orders = rng.poisson(1.2, rows)
        users = pl.DataFrame(
            {
                "variant": np.where(rng.random(rows) < 0.5, "treatment", "control"),
                "revenue": orders * rng.gamma(4.0, 3.4, rows),
                "orders": orders,
                "purchased": orders > 0,
            }
        )
        metrics = [
            incr.mean("revenue"),
            incr.ratio("revenue", "orders"),
            incr.conversion("purchased"),
        ]
        return functools.partial(
            incr.analyze, users, arm="variant", control="control", metrics=metrics
        )


UNIT = Plain()
