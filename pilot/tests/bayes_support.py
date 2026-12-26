"""The adapter of the saved calls with a prior: the plain one with the posterior beside each row.

Today a prior without its wrapper is on the log of the ratio; here it says so."""

from collections.abc import Mapping, Sequence

from . import plain_support as plain
from .compare_support import FREE, NotExpressible, number, outside
from .days_support import Days
from .plain_support import _calls as calls
from .today_support import Bound, Declared, Ran

BARE = "today only: a prior on bare numbers, or a posterior kept as fields"
SKIPPED_CALLS = {
    **calls(
        BARE,
        "directed.bimodal_shrinkage directed.frame_columns_read_back "
        "directed.mixture_validation directed.saved_state_queries guide.next_effect_prior "
        "guide.reference_declarations guide.reference_worked_update "
        "guide.reference_yaml_binding law.mixture_posterior law.normal_distribution "
        "law.normal_posterior law.payloads law.student_t_components query.small_tails "
        "query.thresholds state.collection_replay state.declared_prior_over_runs "
        "state.edited_rows state.envelope_replay state.moments_export state.recorded_queries "
        "state.row_replay",
    ),
    **calls("today only: a prior as a mapping", "refusal.metric_declaration"),
    **calls(
        "unit: warehouse",
        "ingress.artifact.breakout ingress.artifact.log_priors ingress.artifact.quantile "
        "ingress.artifact.relative_priors ingress.artifact.retention_breakout "
        "ingress.artifact.triggered_asof ingress.artifact.triggered_daily "
        "ingress.definitions.breakout ingress.definitions.declared_priors "
        "ingress.definitions.log_priors ingress.definitions.quantile "
        "ingress.definitions.relative_priors ingress.definitions.retention_breakout "
        "ingress.definitions.triggered_asof ingress.definitions.triggered_daily",
    ),
}
NORMALS = "$normals"  # marks a row whose prior today stands for by Normals
_ALONE = "reports/bayes.md: a posterior is found, or its own row lacks it; the run goes on"
ALLOWED = {
    "directed.failure_reaches_the_run": {
        r"^result\.(relative_center_unresolved|relative_far_modes|log_limit_overflows)\.": _ALONE
    },
    "refusal.cluster": {r"\.metric_prior_cleared_at_run\.": "a metric says its prior itself"},
}
SHOWN = ("posterior", "posterior_lower", "posterior_upper")
CHANCES = ("chance_higher", "chance_better", "chance_no_worse", "expected_loss")


class Today(plain.Today):
    def prior(self, kind: str, given: Mapping, names: Mapping) -> Declared:
        """One of the three shapes; ``on`` is said when the prior is used."""
        if set(given) - set(names) or len(given) < len(names):
            raise NotExpressible("a prior that lacks a part, or has one that does not exist")
        words = {names[name]: value for name, value in given.items()}

        def on(scale: str) -> object:
            return self.attempt(getattr(self.impl.bayes, kind), **words, on=scale)

        return Declared(lambda: (on("log_ratio"), on)[1], on=on)

    def Normal(self, **given: object) -> Declared:
        return self.prior("Normal", given, {"mu": "mean", "sigma": "sd"})

    def StudentTPrior(self, *, k: object = None, **given: object) -> Declared:
        if k is not None:
            raise NotExpressible("StudentTPrior(k=): it is one sum here, not k Normals")
        return self.prior("StudentT", given, {"nu": "df", "scale": "scale"})

    def MixturePrior(self, **given: object) -> Declared:
        names = {"weights": "weights", "means": "means", "sigmas": "sds"}
        return self.prior("Mixture", given, names)

    def RelativeLiftPrior(self, *, distribution: object = None, **more: object) -> Declared:
        if more or not isinstance(distribution, Declared) or set(distribution.given) != {"on"}:
            raise NotExpressible("a prior on the lift of no known shape")
        on = distribution.given["on"]
        return Declared(lambda: (on("lift"), lambda _: on("lift"))[1], on=on, lift=True)

    def metric(self, given: Mapping, **role: object) -> object:
        given = dict(given)
        own = given.pop("prior", None)
        prior = own if self.every is None else self.every
        if prior is not None:
            if not isinstance(prior, Declared):
                raise NotExpressible("prior=<none of today's shapes>")
            role["prior"] = prior.held("log_ratio")
        return super().metric(given, **role)

    def run(self, bound: Bound, reader: Bound, *, prior: object = None, **given: object) -> Ran:
        """One prior for a run is a prior on each of its metrics."""
        self.every = prior
        try:
            return super().run(bound, reader, **given)
        finally:
            self.every = None


class Bayes(Days):
    name, adapter, skipped, allowed = "bayes", Today, SKIPPED_CALLS, ALLOWED
    columns = {**Days.columns, **dict.fromkeys((*SHOWN, *CHANCES), "number")}
    outside = [
        *outside(
            (r"\.(posterior\[|table\[|lines\[)", True, "another view of the same rows"),
            (r"\.reads\[", True, "read from the rows, compared there"),
            (r"\.collection$", False, "type name"),
            (r"\.(declare|metric_spec|experiment_metric)\.(?!\$raised)", False, "echo of a prior"),
            (r"\.(update|frozen)\b", True, BARE),
            (r"\.warnings\[", False, "warnings, compared as notes"),
            (r"\.(plan|missing_drop|missing_impute)\.\$raised", False, "where a refusal falls"),
        ),
        *Days.outside,
    ]

    def objects(self, site: str) -> str:
        return site.removesuffix("frame") + "reads["

    def expected(self, saved: Mapping, site: str, rows: dict[int, dict]) -> dict[int, dict]:
        out, reads = super().expected(saved, site, rows), self.details(saved, site)
        for index, row in self.known(rows).items():
            out[index] |= posterior(row, reads[index])
            if sum(".$json.weights[" in name for name in row) > 10:
                out[index][NORMALS] = True
        return out

    def met(self, row: Mapping, new: Mapping) -> Mapping:
        """A Student-t on the log ratio, which today adds up from 80 Normals, is near its sum."""
        row, free = super().met(row, new), {}
        for name in (*SHOWN, *CHANCES):
            one, other = number(row[name]), number(new.get(name))
            within = 0.02 if row.get(NORMALS) else 1e-9  # today's own, for an end it searches
            near = None not in (one, other) and abs(one - other) < within
            if near or (row[name] is None and name not in new):  # no metric here has a prior
                free[name] = FREE
        return {**row, **free}


def posterior(row: Mapping, read: Mapping) -> dict:
    """The posterior of a saved row, with the chances a reader asked it for."""
    if not row["posterior_available"]:
        return dict.fromkeys((*SHOWN, *CHANCES))
    ends: Sequence = [row[f"posterior_{name}"] for name in ("estimate", "lb", "ub")]
    out = dict(zip(SHOWN, ends, strict=True)) | dict.fromkeys(CHANCES, FREE)
    out["chance_higher"] = read.get("chance_to_beat", FREE)
    margin = number(row["null_lift"]) != 0 or row["null_abs"] is not None
    if row["dimension"] or row["ds"]:  # today forgets there which side is good
        out["chance_no_worse" if margin else "chance_better"] = FREE
        return out
    if row["preferred_direction"] in (None, "neutral"):
        return out | dict.fromkeys(("chance_better", "expected_loss"))
    out["chance_no_worse" if margin else "chance_better"] = row["posterior_prob_favorable"]
    return out | {"expected_loss": read.get("risk_if_shipped_favorable", FREE)}


UNIT = Bayes()
