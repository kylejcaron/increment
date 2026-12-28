"""How the effect varies, on all units. Nothing here is checked on units the model did not see.

Section numbers are those of docs/development/methods/cate_targeting.md.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal

import numpy as np

from increment.cells import Effect, Note
from increment.design import label
from increment.errors import check_number, refuse
from increment.observational.targeting.evidence import fit_on
from increment.observational.targeting.model import EffectModel, Known
from increment.observational.targeting.options import declared, recipe_of
from increment.observational.targeting.sample import asked, scores_of
from increment.observational.targeting.validate import moved, skewed, told
from increment.sample_ratio import SampleRatio
from increment.spec import Spec
from increment.tables import Piece, Printed, as_frame, as_told


@dataclass(frozen=True, slots=True, kw_only=True)
class Change:
    """The average effect, or how the effect changes with one column of the model."""

    column: str  # "average effect", a covariate, or "<covariate>=<level>"
    change: float | None  # per standard deviation of a number; of a level, against the commonest
    change_lower: float | None = None
    change_upper: float | None = None
    confidence: float | None = None
    se: float | None = None
    per: float | None = None  # one standard deviation, in the covariate's units
    reason: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True, repr=False)
class Fit(Printed):
    """A model of the effect."""

    rows: tuple[Change, ...]
    metric: str
    control: str
    treatment: str
    n_control: int
    n_treatment: int
    clusters: int | None
    varies_p: float  # the test that the effect is the same for everybody
    arm_sizes: SampleRatio
    notes: tuple[Note, ...]
    backend: str | None  # the library the data came in
    _model: EffectModel = field(compare=False)
    _alpha: float = field(compare=False)

    def effect(
        self, unit: Mapping[str, object], other: Mapping[str, object] | None = None
    ) -> Effect:
        """The effect on units like `unit`, or how much it exceeds that on units like `other`."""
        loading = self._loading("unit", unit)
        if other is not None:
            loading = loading - self._loading("other", other)
        return self._model.effect(loading, self._alpha)

    def _loading(self, field_name: str, unit: Mapping[str, object]) -> np.ndarray:
        x, levels = {}, {}
        for term in self._model.predictor.terms:
            name = term.covariate
            if not isinstance(unit, Mapping) or name not in unit:
                route = f"{field_name}={{..., {name!r}: <its value>}}"
                refuse("missing_option", field=field_name, value=name, route=route)
            if term.levels:
                level, allowed = label(unit[name]), tuple(sorted(term.levels))
                if level not in term.levels:
                    route = f"{field_name}={{..., {name!r}: {allowed[0]!r}}}, or another it had"
                    reason = f"no unit of the fit had this {name!r}, so nothing is known of it"
                    value = unit[name]
                    given = {"field": field_name, "value": value, "allowed": allowed}
                    refuse("invalid_option", **given, route=route, reason=reason)
                x[name], levels[name] = np.zeros(1, dtype=np.int64), (level,)
            else:
                value = unit[name]
                value = float(value) if isinstance(value, bool | np.number | Decimal) else value
                x[name] = np.array([check_number(f"{field_name}[{name!r}]", value)])
        return self._model.loading(Known(x, levels))

    def predict(self, data: object) -> np.ndarray:
        """The predicted effect of each unit of a table with the covariates.

        A prediction of the units the model was fitted on flatters it: `validate` is the check. A
        level that no unit of the fit had counts as the commonest one, with a warning.
        """
        return scores_of(data, self._model.predictor)

    def to_frame(self, backend: str | None = None) -> object:
        """The rows as a dataframe."""
        return as_frame(self.rows, self._names(), backend or self.backend)

    def _names(self) -> list[str]:
        names = ["column", "change", "change_lower", "change_upper", "confidence", "se", "per"]
        return [*names, *(["reason"] if any(row.reason for row in self.rows) else [])]

    def _parts(self) -> list[Piece]:
        n = self.n_control + self.n_treatment
        over = "" if self.clusters is None else f" in {self.clusters} clusters"
        head = f"how the effect of {self.treatment!r} on {self.metric!r} varies, on {n} units{over}"
        said = "differs between units" if self.varies_p < self._alpha else "is not shown to differ"
        return [
            head,
            *as_told(self.rows, self._names()),
            f"the effect {said} by these columns taken together: p = {self.varies_p:.3g}",
            "a number's change is per standard deviation (per), a level's against the commonest",
            "not a ranking to act on: incr.targeting.validate checks it on units it never saw",
            *told(self.arm_sizes, self.notes),
        ]


def fit(
    data: object,
    spec: Spec | None = None,
    *,
    metric: str | None = None,
    vary_by: Sequence[str],
    adjust: Sequence[str] = (),
    **given: object,
) -> Fit:
    """How the effect on a metric varies with covariates known before the experiment.

    `data` and `spec`, or the keywords of `Spec`, are those of `incr.analyze`, with control and one
    other arm, drawn at random. The effect may vary with `vary_by`; `adjust` only narrows the error.
    Text is a category; a number has one slope, so for a bend give a column that you transformed.
    """
    recipe = recipe_of(vary_by, adjust)
    question = asked(data, declared(spec, metric, recipe, given, ranks=False), recipe)
    sample, alpha = question.sample, question.alpha
    model = fit_on(sample, recipe)
    rows, varies_p = _rows(model, alpha), model.varies()
    treated = int(np.count_nonzero(sample.treated))
    notes, name = moved(question), question.metric.name
    if skewed(sample, treated, len(sample.y) - treated):
        message = (
            "skewed values and arms of unequal size: where the effect is the same for all, it "
        )
        message += "is said to differ in about 10% of experiments at a level of 5%"
        notes = (*notes, Note("skewed_segments", message, name, details={"segments": {}}))
    return Fit(
        rows=rows,
        metric=name,
        control=question.arms[0],
        treatment=question.arms[1],
        n_control=len(sample.y) - treated,
        n_treatment=treated,
        clusters=int(sample.cluster.max()) + 1 if sample.clustered else None,
        varies_p=varies_p,
        arm_sizes=question.arm_sizes,
        notes=notes,
        backend=question.backend,
        _model=model,
        _alpha=alpha,
    )


def _rows(model: EffectModel, alpha: float) -> tuple[Change, ...]:
    """The average effect, then every column of the covariates it may vary with."""
    terms = model.predictor.terms
    per = [None if term.levels else term.spread for term in terms for _ in term.names]
    average, *rest = np.eye(len(model.b))
    loadings, rows = iter(rest), []
    for name, kept, spread in zip(model.names, model.kept, per, strict=True):
        if kept:
            rows.append(_row(name, model.effect(next(loadings), alpha, name), spread))
        else:
            rows.append(Change(column=name, change=None, per=spread, reason="redundant_covariates"))
    return (_row("average effect", model.effect(average, alpha), None), *rows)


def _row(name: str, one: Effect, per: float | None) -> Change:
    ends = {"change_lower": one.lower, "change_upper": one.upper, "confidence": one.confidence}
    return Change(column=name, change=one.point, **ends, se=one.se, per=per)
