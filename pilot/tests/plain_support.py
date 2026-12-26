"""The adapter of the plain comparison: today's calls in the surface of ``API.md``, and back.

``cases/generate/plain_old.py`` runs unedited: the names it imports from today's package are
answered here. The tables come first, today's word on the left. Then the declarations, the call
and what is read off a result; last, what a saved row says in the new names. The rules, the tally
and the report are ``compare_support``'s, and the implementation is ``incr`` itself, or the module
named by ``INCR_IMPL_plain``.
"""

import functools
import math
import re
from collections.abc import Callable, Iterable, Iterator, Mapping
from numbers import Integral, Real

import narwhals as nw
import numpy as np
import polars as pl

from . import compare_support as shared
from .compare_support import FREE, LeftOut, NotExpressible, Outcome, is_null, leave_out, number

# Today's words and the new ones; a word not listed is passed on as it is.
BETTER = {"increase": "higher", "decrease": "lower", "neutral": None}
MISSING = {"error": "refuse"}
CORRECTION = {"bh": "fdr"}
LIMITS = {"upper_value": "cap", "lower_value": "floor"}  # winsorization
SHARES = {"allocation": "allocation", "allocation_scheme": "scheme"}  # Randomized
PLAN = {"alpha": "alpha", "alternative": "alternative", "q": "fdr"}  # AnalysisPlan
MARGINS = {"margin": "margin_lift", "margin_abs": "margin_diff"}  # ExperimentMetric
STATS = {"group_id": "arm", "var": "sd"}  # rows of moments_from_summaries; var by its square root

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
    "decision.evidence.unavailable": None,
}
# Without a primary today lists none of these; the API page lists an arm-size code whatever happens.
NO_PRIMARY = {"primary_unavailable", "allocation_not_declared", "allocation_mismatch"}
# Advisories of a row, by code and by the part of the context that has to be there; each is one note
# of the new result on its metric and arm.
ADVISORIES = {
    ("estimation.engine.small_total_clusters", ""): "few_clusters",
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

# Names and options that belong to a unit of their own.
UNITS = {
    "InferenceSpec": "unit: sequential",
    "CupedCovariate": "unit: cuped",
    "Normal": "unit: bayes",
    "prior": "unit: bayes",
    "quantile": "unit: quantile",
    "retention": "unit: days",
    "threshold_days": "unit: days",
    "window_days": "unit: days",
    "inference": "unit: sequential",
    "compliance": "unit: encouragement",
    "from_switchback_frame": "unit: switchback",
    "from_definitions": "unit: warehouse",
    "from_unit_day_artifact": "unit: warehouse",
    "export_moments": "source: moments file",
    "health_check": "unit: srm_health",
    "planning_baseline": "unit: planning",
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
    **_calls("unit: segments", "combo.segments"),
    **_calls("unit: days", "combo.days"),
    **_calls("unit: planning", "combo.planning_baseline"),
    **_calls("today only: the experiment object", "combo.specification"),
    **_calls("today only: a results store", "combo.results_store"),
    **_calls("today only: a reader and its state", "run.reader_misuse"),
    **_calls("today only: views of a run", "run.views triggered.refused"),
    **_calls("today only: a rendered text", "render.text"),
    **_calls("today only: methods of a row", "render.row_methods"),
    **_calls("today only: a copied result, which today refuses to read", "state.result_copies"),
}

# The compared columns, in the names of a full-detail row.
COLUMNS = {
    **dict.fromkeys(
        "effect effect_lower effect_upper lift lift_lower lift_upper diff diff_lower diff_upper "
        "se df p_value confidence control treatment".split(),
        "number",
    ),
    **dict.fromkeys(
        "n_control n_treatment n_clusters successes_control successes_treatment".split(), "count"
    ),
    **dict.fromkeys(
        "metric arm control_arm role alternative scale selected finding".split(), "label"
    ),
}
# New column -> today's, where the value is the same.
SAME = {
    "metric": "metric",
    "arm": "group_id",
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
SHOWN = ("control", "treatment", "effect", "effect_lower", "effect_upper", "p_value")
EVERY = (*SHOWN, "lift", "lift_lower", "lift_upper", "diff", "diff_lower", "diff_upper")

# A unit's id as the script and the random batch write it.
UNIT_ID = re.compile(r"\b(u\d{4,5}|(control|[abc])-\d+)\b")
# Today's declarations, echoed when a script records one.
ECHOES = {"MetricSpec", "AnalysisPlan", "Randomized", "ExperimentMetric", "Method", "MethodSpec"}
OUTSIDE = shared.outside(
    (r"^result\.(definitions|artifact|moments_from_definitions)\b", True, "unit: warehouse"),
    (r"\.rows\[", True, "the same rows as objects, read for levels and counts"),
    (r"\.(effects|cells|result_frame|metadata)\b", True, "another view of the same rows"),
    (r"\.decisions\.program\.reason_codes", False, "reason codes, compared as a set"),
    (r"\.decisions\.(?!program\.status)", True, "verdicts per cell, compared as finding"),
    (r"\.then\.\(unassigned\)$", True, "unassigned units, dropped before the call"),
    (r"\.then\.srm\.(?!observed|is_srm|\$raised\.class)", False, "other numbers of the arm check"),
    (r"\.then(?!\.(srm\.|control$|treatment$|unit_counts\.))", True, "today only: other readings"),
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
        "InvalidArgument": "DefinitionError frame.duplicate_metric_name frame.metrics_empty_supply "
        "frame.metrics_entries_metricspec frame.metric.type_ratio_but frame.metric.missing_impute "
        "frame.metric.missing_drop_renamed frame.validation.metric_overlaps_column "
        "model.field.literal model.field.type plan.guardrail.direction "
        "plan.guardrail.margin_required plan.primary.alternative_direction "
        "query.fact_resolution.pass_exactly_one source.frame.control_invalid "
        "source.frame.metric_missing source.frame.ratio_same_column",
        "InvalidArgument InvalidData": "source.frame.control_missing source.frame.input_type "
        "source.frame.duplicate_columns",
        "InvalidArgument OutOfRange": "design.allocation.invalid model.field.range "
        "model.field.nonfinite",
        "InvalidData": "family.evidence.incomplete frame.validation.group_label_collision "
        "frame.validation.group_label_reserved frame.validation.metric_value_missing "
        "estimation.encouragement.cluster.arm_needs_two readout.arms.no_treatment "
        "readout.roster.undeclared_observed_arms source.frame.cluster_labels "
        "source.frame.column_dtype source.frame.conversion_not_binary "
        "source.frame.duplicate_units source.frame.non_finite source.frame.null_identity "
        "source.frame.unassigned",
        "OutOfRange": "decision.arm_decision.one_sided_alpha "
        "decision.relative_decision.one_sided_nominal estimation.encouragement.alpha_eff_too "
        "estimation.armstats.arm_stats.group_summary_moment "
        "estimation.engine.ratio.negative_variance estimation.tails.unresolvable",
        "Unsupported": "conversion_inference.finite_sample.metric_type "
        "estimation.binomial.finite_sample_unavailable frame.metric.winsorization_applies_type",
    }.items()
    for code in codes.split()
}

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
            next((kind for kind in (bool, str, Integral, Real) if isinstance(value, kind)), None)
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


class Method:
    """``Method(name=)`` and ``Method.unadjusted``: the plain estimator under a label of its own."""

    def __new__(cls, *, name: str, **given: object) -> Declared:
        if name in ("iptw", "aipw", "dml"):
            return Declared(functools.partial(leave_out, "unit: observational"))
        return cls.unadjusted(name=name, **given)

    @staticmethod
    def unadjusted(name: str = "", conversion_inference: str = "auto") -> Declared:
        def build() -> str | None:
            if conversion_inference not in ("auto", "finite_sample"):
                raise NotExpressible(f"conversion_inference={conversion_inference!r}")
            return "exact" if conversion_inference == "finite_sample" else None

        return Declared(build, name=name)

    @staticmethod
    def cuped(**given: object) -> Declared:
        return Declared(functools.partial(leave_out, "unit: cuped"))


class Bound:
    """Today's experiment and reader at once: one analysis, run when it is bound."""

    def __init__(
        self, analyze: Callable[..., object], *, planned: bool, clustered: bool, names: list[str]
    ) -> None:
        self.analyze, self.names = analyze, names
        self.planned, self.clustered = planned, clustered
        self.result = analyze()

    def __enter__(self) -> "Bound":
        return self

    def __exit__(self, *raised: object) -> None:
        """Nothing stays open."""

    def __getattr__(self, name: str) -> object:
        raise AttributeError(name) if name.startswith("__") else LeftOut(f"today only: {name}")


class Ran:
    """Today's run result over the new one: its rows as a frame, its verdict and its notes."""

    def __init__(self, result: object) -> None:
        self._result = result

    def readout(self, view: object = None) -> "Ran":
        return self

    def __iter__(self) -> Iterable:
        return iter(self._result.rows)

    def to_frame(self, *, backend: str | None = None, columns: object = None) -> object:
        """The full-detail frame, with the clusters of both arms added up as today counts them."""
        if columns is not None:
            raise LeftOut("today only: a choice of columns")
        clusters = nw.col("clusters_control") + nw.col("clusters_treatment")
        frame = nw.from_native(self._result.to_frame(detail="full", backend=backend))
        return frame.with_columns(clusters.alias("n_clusters")).to_native()

    @property
    def decisions(self) -> dict:
        decision = self._result.decision
        return {"program": {"status": decision.verdict, "reason_codes": list(decision.reasons)}}

    @property
    def metadata(self) -> dict:
        notes = {" ".join(filter(None, (n.code, n.metric, n.arm))) for n in self._result.notes}
        return {"notes": sorted(notes)}

    def __getattr__(self, name: str) -> object:
        raise AttributeError(name) if name.startswith("__") else LeftOut(f"today only: {name}")


class Today(shared.Today):
    """What the script imports from today's package, answered by the surface of ``API.md``."""

    IncrementWarning = UserWarning
    Method = Method

    def __getattr__(self, name: str) -> object:
        if name.startswith("__"):
            raise AttributeError(name)
        if name in ("workflows", "estimators", "tables", "errors", "impute"):  # submodules
            return self
        if name == "CodedError":
            return self.impl.IncrError
        reason = UNITS.get(name, f"today only: {name}")
        if name[:1].isupper():
            return lambda *_, **__: Declared(functools.partial(leave_out, reason))
        return functools.partial(leave_out, reason)

    # Declarations.

    def MetricSpec(self, **given: object) -> Declared:
        """A metric without its role: built once here, so a fault in it is refused as it is written."""
        return Declared(lambda: self.metric(given), **given)

    def metric(self, given: Mapping, *, exact: bool = False, **role: object) -> object:
        """``MetricSpec`` as ``incr.mean``, ``incr.ratio`` or ``incr.conversion``."""
        given = dict(given)
        name, kind = given.pop("name"), given.pop("type", "mean")
        for option in (kind, *given):
            if option in UNITS and given.get(option, option) is not None:
                raise LeftOut(UNITS[option])
        if kind not in ("mean", "ratio", "conversion"):
            raise NotExpressible(f"MetricSpec(type={kind!r})")
        if kind == "ratio":
            columns = given.pop("numerator", None), given.pop("denominator", None)
        else:
            columns = (given.pop("value_column", None) or name,)
        if "preferred_direction" in given:
            better = given.pop("preferred_direction")
            role["better"] = BETTER.get(better, better)
        if "missing" in given:
            missing = given.pop("missing")
            role["missing"] = MISSING.get(missing, missing)
        for limit, value in given.pop("winsorization", {}).items():
            if limit not in LIMITS:
                raise NotExpressible("winsorization at a percentile of this table")
            role[LIMITS[limit]] = value
        if given.pop("sensitivity_methods", ()):
            raise NotExpressible("sensitivity_methods=")
        method = given.pop("decision_method", None)
        if exact or (method is not None and method.held == "exact"):
            role["method"] = "exact"
        if given:
            raise NotExpressible(f"MetricSpec(type={kind!r}, {min(given)}=)")
        return self.attempt(getattr(self.impl, kind), *columns, name=name, **role)

    def ExperimentMetric(self, **given: object) -> Declared:
        """An entry of a plan: the metric's name with the margins that go on the metric itself."""

        def build() -> dict:
            if extra := set(given) - {"metric", "decision_method", *MARGINS}:
                raise NotExpressible(f"ExperimentMetric({min(extra)}=)")
            if isinstance(given.get("decision_method"), Declared):
                raise NotExpressible("ExperimentMetric(decision_method=)")
            margins = {MARGINS[key]: value for key, value in given.items() if key in MARGINS}
            if margins:
                guarded = {"role": "guardrail", "better": "higher", **margins}
                self.attempt(self.impl.mean, given["metric"], **guarded)
            return margins

        return Declared(build, **{"name": given["metric"], **given})

    def MethodSpec(self, name: str) -> str:
        return name

    def MultiplicitySpec(self, correction: str, q: float | None = None) -> dict:
        words = {"segment_correction": CORRECTION.get(correction, correction)}
        return words if q is None else {**words, "segment_fdr": q}

    def AnalysisPlan(self, **given: object) -> Declared:
        """The plan's levels, side and corrections as keywords; its roles go on the metrics."""

        def build() -> dict:
            for key, value in given.items():
                if key in UNITS:
                    raise value.refused if isinstance(value, Declared) else LeftOut(UNITS[key])
                if key not in {*PLAN, "primary", "secondaries", "guardrails", "view_multiplicity"}:
                    raise NotExpressible(f"AnalysisPlan({key}=)")
                if key in PLAN and value is None:
                    raise NotExpressible(f"AnalysisPlan({key}=None): None is a keyword not given")
            words = {PLAN[key]: value for key, value in given.items() if key in PLAN}
            words |= given.get("view_multiplicity") or {}
            for key, value in words.items():  # each alone: today's plan does not combine them
                self.attempt(self.impl.Spec, **{key: value})
            return words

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

    @staticmethod
    def roles(plan: Declared | None, names: list[str]) -> dict[str, dict]:
        """Metric -> its role and margins. A metric the plan does not name is a secondary."""
        if plan is None:
            return {}
        out: dict[str, dict] = {}
        given = {"primary": plan.given.get("primary"), "guardrail": plan.given.get("guardrails")}
        given["secondary"] = plan.given.get("secondaries")
        for role, entries in given.items():
            for entry in _listed(entries) if entries is not None else ():
                margins = entry.held if isinstance(entry, Declared) else {}
                name = entry.name if isinstance(entry, Declared) else entry
                if name in out:
                    raise NotExpressible("a plan that names one metric twice")
                if name not in names:
                    raise NotExpressible("a plan that names a metric the call does not have")
                out[name] = {"role": role, **margins}
        rest = [name for name in names if name not in out]
        if rest and given["secondary"] is not None:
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
    ) -> tuple[Bound, Bound]:
        """The analysis: ``source`` turns the metrics into the data and the keywords of its kind."""
        words = plan.held if plan is not None else {}
        specs = self.specs(metrics, frame)
        listed = isinstance(specs, list)
        names = [spec.name for spec in specs if isinstance(spec, Declared)] if listed else []
        roles = self.roles(plan, names)

        def analyze(only: Iterable[str] = names, *, exact: bool = False) -> object:
            built = specs
            if listed:
                built = [
                    self.metric(spec.given, exact=exact, **roles.get(spec.name, {}))
                    if isinstance(spec, Declared)
                    else spec
                    for spec in specs
                    if not isinstance(spec, Declared) or spec.name in only
                ]
            data, keywords = source(built)
            result = self.attempt(self.impl.analyze, data, **keywords, **words)
            self.analyses.append(result)
            return result

        bound = Bound(analyze, planned=plan is not None, clustered=clustered, names=names)
        return bound, bound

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
        if shape == "panel" or date is not None or observation_end is not None:
            raise LeftOut("unit: days")
        if breakouts is not None:
            raise LeftOut("unit: segments")
        if uptake is not None:
            raise LeftOut("unit: encouragement")
        if shape != "summary":
            raise NotExpressible(f"shape={shape!r}")
        if intervention_grain is not None and cluster is None:
            raise NotExpressible("intervention_grain= without a cluster")
        self.label_only(experiment_id)
        keywords = {"arm": group, "unit": unit, **self.design(control, design, cluster)}
        if exposure_date is not None:
            keywords["exposed"] = exposure_date
        if on_unassigned == "exclude":  # the user drops these rows, as the new refusal tells
            assigned = nw.from_native(frame).filter(~nw.col(group).is_null())
            frame = assigned.to_native()
        elif on_unassigned != "error":
            raise NotExpressible(f"on_unassigned={on_unassigned!r}")

        def source(built: object) -> tuple[object, dict]:
            return frame, {**keywords, "metrics": built}

        return self.bound(source, metrics, frame, plan, clustered=cluster is not None)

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
            lambda built: (self.attempt(self.impl.Summary.from_stats, stats, metrics=built), words),
            metrics,
            None,
            plan,
        )

    def from_moments(
        self, rows: object, *, metrics: object, experiment_id: object = None, **options: object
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
        sensitivity_methods: object = (),
        exploratory_metrics: object = (),
        estimands: object = ("itt",),
        value_scale: object = None,
        population: object = "assigned",
        coherence: object = "captured",
        prior: object = None,
        run_id: object = None,
        views: object = None,
        results_store: object = None,
    ) -> Ran:
        """The analysis already made, or made again for the options that change it."""
        if prior is not None:
            raise LeftOut("unit: bayes")
        if population == "triggered":
            raise LeftOut("unit: warehouse")
        for name, unlike in {
            "sensitivity_methods": bool(sensitivity_methods),
            "exploratory_metrics": bool(exploratory_metrics),
            "estimands": list(estimands) != ["itt"],
            "value_scale": value_scale is not None,
            "coherence": coherence not in ("captured", "live"),
        }.items():
            if unlike:
                raise NotExpressible(f"run({name}=)")
        exact = decision_method is not None and decision_method.held == "exact"
        only = experiment.names if metrics is None else metrics
        if len(only) != len(set(only)) or not set(only) <= set(experiment.names) or not only:
            raise NotExpressible("run(metrics=): a choice that is no set of the declared metrics")
        if experiment.planned and set(only) != set(experiment.names):
            raise NotExpressible("run(metrics=): a part of a plan, at the whole plan's levels")
        whole = set(only) == set(experiment.names) and not exact
        return Ran(experiment.result if whole else experiment.analyze(only, exact=exact))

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


def finding(row: Mapping, shown: Mapping) -> str | None:
    """The row's conclusion, from its test and the interval on its scale."""
    if shown["effect"] is None:
        return "unavailable"
    on_lift = number(row["null_lift"]) != 0  # a margin on the lift, on the difference, or none
    margin = on_lift or row["null_abs"] is not None
    if row["stat_sig"] is None or (on_lift and row["lift"] is None):
        return FREE  # an effect, and a test that today did not evaluate
    if not row["stat_sig"] or row["discovery"] is False:
        return "inconclusive"  # a selected row whose interval still holds the null included
    if margin:
        return "no_worse"
    difference = number(row["abs_diff"])
    lower, upper = number(shown["effect_lower"]), number(shown["effect_upper"])
    if row["n_clusters"] is not None and row["lift"] is None:
        return "inconclusive"  # over clusters, a control of zero settles no side
    if lower is None and upper is None and shown["scale"] == "diff":
        lower = upper = difference  # constant arms: a difference without an interval
    if not (lower is not None and lower > 0) and not (upper is not None and upper < 0):
        return "inconclusive"  # rejected, but the interval does not settle the side
    higher = difference > 0  # not the lift's sign, which a control below zero turns round
    better = BETTER.get(row["preferred_direction"])
    if better is None:
        return "higher" if higher else "lower"
    return "better" if (better == "higher") == higher else "worse"


def new_row(row: Mapping, detail: Mapping) -> dict:
    """One saved row under the new names. ``detail`` is the same row saved as an object."""
    out = {name: row.get(today) for name, today in SAME.items()}
    out["role"] = None if row["role"] == "exploratory" else row["role"]
    nothing = out["lift"] is None and out["diff"] is None
    scale = "diff" if row["null_abs"] is not None or out["lift"] is None else "lift"
    for end in ("", "_lower", "_upper"):
        out[f"effect{end}"] = None if nothing else out[f"{scale}{end}"]
    out["scale"] = FREE if nothing else scale
    on_diff = scale == "diff"
    level = number(row["abs_alpha"] if on_diff else detail.get("lift.alpha"))
    out["confidence"] = FREE if level is None else f"float:{1 - level!r}"
    out["se"] = row["abs_se"] if on_diff else detail.get("lift.log_se")
    out["df"] = row["abs_reference_df" if on_diff else "reference_df"]
    counted = [key for key in ("binomial_set", "delta_evidence") if f"{key}.x_c" in detail]
    for arm, count in {"control": "x_c", "treatment": "x_t"}.items():
        known = detail.get(f"{counted[0]}.{count}") if counted else FREE
        out[f"successes_{arm}"] = known if row["metric_type"] == "conversion" else None
    out["finding"] = finding(row, out)
    return out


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
                about = f"{row[start[1] + 'context.metric_name']} {row['group_id']}"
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
        *("Summary.from_stats", "Result.rows", "Result.decision", "Result.sample_ratio"),
    )
    key = ("metric", "arm")
    steps = ("bind", "run")
    columns, outside, skipped = COLUMNS, OUTSIDE, SKIPPED_CALLS
    refusals, allowed = REFUSALS, ALLOWED

    def expected(self, saved: Mapping, site: str, rows: dict[int, dict]) -> dict[int, dict]:
        detail: dict[int, dict] = {index: {} for index in rows}
        start = site.removesuffix("readout") + "rows["
        for key, value in saved.items():
            if key.startswith(start):
                index, _, name = key[len(start) :].partition("].")
                detail[int(index)][name] = value
        return {
            index: new_row(
                {name: None if is_null(value) else value for name, value in row.items()},
                detail[index],
            )
            for index, row in rows.items()
        }

    def check_table(
        self, out: Outcome, saved: Mapping, new: Mapping, site: str, rows: Mapping
    ) -> None:
        """The verdict's reasons as a set, and the notes by code and metric."""
        case = site.removesuffix("readout")

        def values(of: Mapping, start: str) -> list:
            return [value for key, value in of.items() if key.startswith(case + start)]

        if f"{case}decisions.program.status" in saved:
            codes = values(saved, "decisions.program.reason_codes[")
            ours = [code for code in codes if code.startswith(("decision.", "integrity."))]
            want = {REASONS.get(code, code) for code in ours} - {None}
            got = set(values(new, "decisions.program.reason_codes["))
            if all(row["role"] != "primary" for row in rows.values()):
                want, got = want - NO_PRIMARY, got - NO_PRIMARY
            out.check(f"{case}decision.reasons", sorted(want), sorted(got, key=str))
        noted, warned = saved_notes(saved, case, rows)
        given = values(new, "metadata.notes[")
        given = {about if (about := note.rpartition(" ")[0]) in warned else note for note in given}
        out.check(f"{case}notes", sorted(noted | warned), sorted(given))

    def check_call(self, out: Outcome, saved: Mapping, new: Mapping, live: tuple | None) -> None:
        """No refusal names a unit of the data."""
        for error in self.today.errors:
            if named := UNIT_ID.search(f"{error} {getattr(error, 'value', None)!r}"):
                out.check(f"refusal {type(error).__name__}", "<no unit id>", named[0])

    def check_row(self, out: Outcome, name: str, saved: Mapping, new: Mapping) -> None:
        """A row has a reason when a number it shows, or its lift, is missing, and else has none."""
        reason = new.get("reason")
        if saved["lift"] is None or any(saved[column] is None for column in SHOWN):
            given = isinstance(reason, str) and bool(reason)
            out.check(f"{name}.reason", "<a reason>", reason, equal=given)
        elif all(saved[column] is not None for column in EVERY):
            out.check(f"{name}.reason", None, reason, equal=is_null(reason))
        else:
            out.not_compared["reason of a bound missing on the scale not shown"] += 1

    def outside_of(self, saved: Mapping, key: str) -> tuple | None:
        """A field of a recorded declaration is an echo of what the script wrote."""
        found = super().outside_of(saved, key)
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
