"""How the effect varies, on all units. Nothing here is checked on units the model did not see.

Section numbers are those of pilot/features/cate_targeting/method.md.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal

import numpy as np

from incr.cells import Effect
from incr.design import label
from incr.errors import check_number, refuse
from incr.observational.targeting.model import Known, Model
from incr.observational.targeting.options import declared, recipe_of
from incr.observational.targeting.sample import asked, known_of
from incr.observational.targeting.scores import fit_on
from incr.spec import Spec
from incr.tables import aligned, as_frame, as_text


@dataclass(frozen=True, slots=True, kw_only=True)
class Change:
    """The average effect, or how the effect changes with one column of the model."""

    column: (
        str  # "average effect", a covariate, "<covariate> above <knot>" or "<covariate>=<level>"
    )
    change: (
        float | None
    )  # per standard deviation of a number; for a level, against the commonest one
    change_lower: float | None = None
    change_upper: float | None = None
    confidence: float | None = None
    se: float | None = None
    per: float | None = None  # one standard deviation, in the covariate's units
    reason: str | None = None


@dataclass(frozen=True, slots=True, repr=False)
class Fit:
    """A model of the effect."""

    rows: tuple[Change, ...]
    metric: str
    control: str
    treatment: str
    n_control: int
    n_treatment: int
    clusters: int | None
    varies_p: float  # the test that the effect is the same for everybody
    varies_statistic: float
    df: int  # of the intervals
    se_without_covariates: float  # of the average effect
    backend: str | None  # the library the data came in
    _model: Model = field(compare=False)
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
                x[name], levels[name] = np.zeros(1, dtype=np.int64), (label(unit[name]) or "",)
            else:
                value = unit[name]
                value = float(value) if isinstance(value, bool | np.number | Decimal) else value
                x[name] = np.array([check_number(f"{field_name}[{name!r}]", value)])
        return self._model.loading(Known(x, levels))

    def predict(self, data: object) -> np.ndarray:
        """The predicted effect of each unit of a table with the covariates.

        A prediction of the units the model was fitted on flatters it: `validate` is the check.
        """
        return self._model.predictor.predict(known_of(data, self._model.predictor))

    def to_frame(self, backend: str | None = None) -> object:
        """The rows as a dataframe."""
        return as_frame(self.rows, self._names(), backend or self.backend)

    def _names(self) -> list[str]:
        names = ["column", "change", "change_lower", "change_upper", "confidence", "se", "per"]
        return [*names, *(["reason"] if any(row.reason for row in self.rows) else [])]

    def __repr__(self) -> str:
        n = self.n_control + self.n_treatment
        over = "" if self.clusters is None else f" in {self.clusters} clusters"
        head = f"how the effect of {self.treatment!r} on {self.metric!r} varies, on {n} units{over}"
        said = "differs between units" if self.varies_p < self._alpha else "is not shown to differ"
        tail = [
            f"the effect {said} by these columns taken together: p = {self.varies_p:.3g}",
            "a number's change is per standard deviation (per), a level's against the commonest one",
            "not a ranking to act on: incr.targeting.validate checks it on units it never saw",
        ]
        return "\n".join([head, *aligned(as_text(self.rows, self._names())), *tail])


def fit(
    data: object,
    spec: Spec | None = None,
    *,
    metric: str | None = None,
    vary_by: Sequence[str],
    adjust: Sequence[str] = (),
    knots: Mapping[str, int | Sequence[float]] | None = None,
    weigh: str = "units",
    **given: object,
) -> Fit:
    """How the effect on a metric varies with covariates known before the experiment.

    `data` and `spec`, or the keywords of `Spec`, are those of `incr.analyze`, with control and one
    other arm, drawn at random. The effect may vary with `vary_by`; `adjust` only narrows the error.
    Text is a category. `knots` lets a number's slope bend: at so many quantiles, or at the values
    given. With clusters, `weigh="clusters"` counts each alike, whatever its size.
    """
    recipe = recipe_of(vary_by, adjust, knots)
    question = asked(data, declared(spec, metric, recipe, weigh, given, ranks=False), recipe, weigh)
    sample, alpha = question.sample, question.alpha
    model = fit_on(sample, question.recipe)
    treated = int(np.count_nonzero(sample.treated))
    return Fit(
        _rows(model, alpha),
        question.metric.name,
        *question.arms,
        len(sample.y) - treated,
        treated,
        None if sample.cluster is None else len(sample.groups()[0]),
        model.varies[2],
        model.varies[0],
        model.df,
        model.se_plain,
        question.backend,
        model,
        alpha,
    )


def _rows(model: Model, alpha: float) -> tuple[Change, ...]:
    """The average effect, then every column of the covariates it may vary with."""
    per = [
        None if term.levels else term.spread for term in model.predictor.terms for _ in term.names
    ]
    loadings = iter(np.eye(len(model.b)))
    rows = [_row("average effect", model.effect(next(loadings), alpha), None)]
    for name, kept, spread in zip(model.names, model.kept, per, strict=True):
        if kept:
            rows.append(_row(name, model.effect(next(loadings), alpha), spread))
        else:
            rows.append(Change(column=name, change=None, per=spread, reason="redundant_covariates"))
    return tuple(rows)


def _row(name: str, one: Effect, per: float | None) -> Change:
    ends = {"change_lower": one.lower, "change_upper": one.upper, "confidence": one.confidence}
    return Change(column=name, change=one.point, **ends, se=one.se, per=per)
