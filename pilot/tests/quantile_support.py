"""The adapter of the quantiles' saved calls: the plain one, with a quantile as a metric and the
solvers over a pilot's values.

``cases/generate/quantile_old.py`` records the rows as objects (``rows[i].row``), what a user reads
off them beside it, and in some calls the frame as well; both are compared. Today refuses a run in
which one arm has no answer: here that arm's row must say why.
"""

import functools
import re
from collections.abc import Iterator, Mapping
from decimal import Decimal

import numpy as np

from . import plain_support as plain
from . import today_support as today
from .compare_support import FREE, LeftOut, NotExpressible, Outcome, number, outside
from .plain_support import BETTER, MISSING
from .plain_support import _calls as calls
from .today_support import Declared

VIEW = "another view of the same rows"
SKIPPED_CALLS = {
    **calls(
        "internal: a function a user no longer reaches",
        "arm.bracket_ranks arm.facts arm.half_width arm.lift_from_rows arm.log_quantile_se "
        "directed.estimate_quantile_lift directed.finished_quantile_rows",
    ),
    **calls(
        "unit: warehouse",
        "path.agreement path.artifact path.definitions path.definitions.options "
        "path.definitions.values path.observational path.planning_baseline "
        "path.triggered_population directed.control_absent_on_definitions "
        "directed.definitions_aggregations",
    ),
    **calls("source: moments file", "path.moments.scalar_cube"),
    **calls("unit: bayes", "path.prior"),
    **calls("unit: days", "path.panel directed.panel_totals refuse.window_days"),
    **calls("unit: switchback", "path.switchback"),
    **calls(
        "unit: sequential",
        "directed.checkpoint_on_every_path state.checkpoint.mixed_catalog",
    ),
    **calls("unit: heterogeneity", "power.segment_pairwise"),
    **calls("today only: a frame of plans", "power.curve"),
    **calls(
        "today only: a baseline as a file or as fields",
        "guide.power_analysis.save_and_reload power.baseline state.baseline.edited_file "
        "state.baseline.save_restore_plan",
    ),
}
SHOWN = "API.md: a row shows the arms' quantiles, and its counts also where the lift is withheld"
ONE_ARM = "ruled: an arm without an answer costs its own row and not the run"
WRAPPED = "estimation.quantile.estimate_quantile.metric_arm"
WHY = {  # today's code behind a refused arm -> the reason on its row
    "estimation.quantile.too_small_bound": "too_few_for_quantile",
    "estimation.quantile.quantile_positive_log": "nonpositive_quantile",
    "estimation.quantile.degenerate_spread_order": "zero_variance",
    "estimation.tails.unresolvable": "not_representable",
}
_BILLIONS = "past 1e9 units, outside the engineering standard's range: off by 5 in 2e11"
_FIRST = "two faults, and the other is told first: the mean `pre` is adjusted for itself"
_MOST = "no arm of more than 1e12 units is planned (`closed_form.MOST_UNITS`); 2**41 is refused"
_WHOLE = "control's share of the units is 1313 and a rounding error: today counts 1314"
ALLOWED = {
    "power.achieved.sizes": {
        r"^result\.\w+\.n2199023255552\.value\..* -> <raised OutOfRange": _MOST
    },
    "power.design": {r"^result\.allocation_0\.95\.value\.(n_|power)": _WHOLE},
    "power.required.lift": {r"^result\.1e-05_billions_of_units\.value\.n_": _BILLIONS},
    "refuse.cuped": {r"^result\.beside_a_mean\.run\..* -> InvalidArgument$": _FIRST},
}
BY_ERROR = "power.quantile_size_at_delta_method_limit"
GONE = "gone: the smallest effect beside a size or a power"


class Pilot:
    """Today's quantile baseline: the values of control, and the new one made of them."""

    def __init__(self, today: "Today", built: object) -> None:
        self.today, self.built = today, built

    @property
    def pilot_values(self) -> tuple[float, ...]:
        return tuple(np.sort(self.built.values).tolist())

    def model_copy(self, *, update: Mapping) -> "Pilot":
        words = {"trigger_rate": "eligible", "quantile_q": "q"}
        echoed = {"metric_name", "mean", "var"}  # today reads none of them either
        if set(update) - {*words, *echoed}:
            raise NotExpressible(f"QuantileBaseline({min(set(update) - {*words, *echoed})}=)")
        given = {
            "q": self.built.q,
            "values": self.built.values,
            "eligible": self.built.eligible,
        }
        given |= {words[name]: value for name, value in update.items() if name in words}
        return Pilot(self.today, type(self.built)(**given))

    def __getattr__(self, name: str) -> object:
        raise (AttributeError(name) if name.startswith("__") else LeftOut(f"today only: {name}"))


class Unread:
    """A frame that today binds and only then refuses to read, such as one of control alone."""

    def __init__(self, refused: Exception) -> None:
        self.refused = refused


class Row(today.Row):
    """A row that also says in today's words why its lift is withheld."""

    @property
    def reason(self) -> str | None:
        withheld = self["reason"] == "unreliable_lift"
        return "delta_method_unreliable" if withheld else self["reason"]

    @property
    def failure_code(self) -> str | None:
        return "estimation.engine.lift_guard" if self["reason"] == "unreliable_lift" else None


class Ran(today.Ran):
    def __iter__(self) -> Iterator[Row]:
        return map(Row, super().__iter__())


class Today(plain.Today):
    """The plain stand-ins, with quantiles and what sizes them."""

    def metric(self, given: Mapping, *, method: object = None, **role: object) -> object:
        if given.get("type", "mean") != "quantile":
            if given.get("quantile") is not None:
                column = given.get("value_column") or given["name"]
                return self.attempt(self.impl.mean, column, q=given["quantile"])
            return super().metric(given, method=method, **role)
        given = {name: value for name, value in given.items() if name != "type"}
        name, q = given.pop("name"), given.pop("quantile", None)
        column = given.pop("value_column", None) or name
        if isinstance(q, (str, Decimal)):
            raise NotExpressible("quantile=: a number as text or a decimal")
        if given.pop("prior", None) is not None:
            raise LeftOut("unit: bayes")
        if given.pop("sensitivity_methods", None):
            raise NotExpressible("sensitivity_methods=")
        declared = given.pop("decision_method", None)
        method = declared if method is None else method
        held = method.held if isinstance(method, Declared) else {"method": method}
        if "covariate" in held:
            raise LeftOut("unit: cuped")
        for old, new, words in (
            ("preferred_direction", "better", BETTER),
            ("missing", "missing", MISSING),
        ):
            if old in given:
                value = given.pop(old)
                role[new] = words.get(value, value)
        if given.pop("winsorization", None) is not None:
            role["cap"] = 5.0
        for old in ("window_days", "threshold_days"):
            if given.pop(old, None) is not None:
                role["days"] = 7
        if held.get("method") is not None:
            role["method"] = "exact"
        if any(value is not None for value in given.values()):
            raise NotExpressible(f"MetricSpec(type='quantile', {min(given)}=)")
        return self.attempt(self.impl.quantile, column, q, name=name, **role)

    def from_frame(self, frame: object, **given: object) -> tuple:
        """The plain call, keeping the frame for a baseline."""
        try:
            bound = super().from_frame(frame, **given)
        except self.impl.IncrError as refused:
            if refused.code != "too_few_arms":
                raise
            bound = (Unread(refused),) * 2
        bound[0].source, bound[0].close = (frame, given), lambda: None
        return bound

    def run(self, experiment: object, reader: object, **options: object) -> object:
        if isinstance(experiment, Unread):
            raise experiment.refused
        return Ran(super().run(experiment, reader, **options).parts)

    # Sizing.

    @staticmethod
    def synthesise_metric(spec: Declared) -> Declared:
        return spec

    def planning_baseline(self, experiment: object, reader: object, name: str) -> Pilot:
        frame, given = experiment.source
        spec = next(one for one in self.specs(given["metrics"], frame) if one.name == name)
        if spec.given.get("type") != "quantile":
            raise LeftOut("unit: planning")
        control = given.get("control") or given["design"].given["control"]
        words = {"arm": given["group"], "control": control, "unit": given["unit"]}
        found = self.attempt(self.impl.Baseline.from_data, frame, spec.held, **words)
        return Pilot(self, found)

    @functools.cached_property
    def QuantileBaseline(self) -> type:
        class QuantileBaseline:
            @staticmethod
            def from_control_values(metric: Declared, values: object) -> Pilot:
                table = plain.pl.DataFrame({metric.name: np.asarray(values, dtype=float)})
                return Pilot(self, self.attempt(self.impl.Baseline.from_data, table, metric.held))

        return QuantileBaseline

    def Baseline(self, **given: object) -> object:
        raise LeftOut("unit: planning")

    def PowerDesign(self, **given: object) -> Declared:
        """The power and treatment's share, refused as they are written."""

        def build() -> dict:
            words = {"power": given["power"]} if "power" in given else {}
            if "allocation" in given:
                share = given["allocation"]
                words["allocation"] = {"control": 1.0 - share, "treatment": share}
            self.attempt(
                self.impl.sample_size,
                self.impl.Baseline.mean(1.0, 1.0),
                lift=1,
                **words,
            )
            return words

        return Declared(build)

    @functools.cached_property
    def ArmPlanningProcedure(self) -> type:
        class ArmPlanningProcedure:
            @staticmethod
            def standard(kind: str, **given: object) -> dict:
                return {"kind": kind, **given}

        return ArmPlanningProcedure

    def procedure(self, given: object, metric: object) -> tuple[tuple, dict]:
        """A procedure as a spec whose metrics share the level as it says, or as keywords."""
        given = dict(given or {"kind": "quantile"})
        if not isinstance(given.get("kind"), str) or given.pop("kind") != "quantile":
            raise LeftOut("unit: planning")
        if "inference" in given:
            raise LeftOut("unit: sequential")
        words = {name: given.pop(name) for name in ("alpha", "alternative") if name in given}
        if given.get("null_lift") == 0.0:
            del given["null_lift"]
        role, count = given.pop("role", "primary"), given.pop("comparisons", 1)
        if role == "secondary" and "secondaries" in given:
            count = given.pop("secondaries")
            words |= {"fdr": given.pop("q")} if "q" in given else {}
        elif role != "primary":
            raise NotExpressible(f"a quantile planned as {role}")
        if given:
            raise NotExpressible(f"ArmPlanningProcedure.standard('quantile', {min(given)}=)")
        if not count:
            raise NotExpressible("comparisons=0")
        if count == 1 and role == "primary":
            return (), words
        others = [self.impl.mean(f"other{at}", role=role) for at in range(count - 1)]
        spec = self.attempt(self.impl.Spec, metrics=[metric(role), *others], **words)
        return (spec,), {"metric": "sized"}

    def solve(self, solver: str, baseline: object, procedure: object, design: object, **asked):
        """One of the three questions, answered in today's fields."""
        if not isinstance(baseline, Pilot):
            raise LeftOut("unit: planning")
        if asked.pop("planned_looks", None) is not None:
            raise NotExpressible("planned_looks=")
        words = {} if design is None else dict(design.held)
        if solver == "power":
            words.pop("power", None)
        q = baseline.built.q
        spec, more = self.procedure(
            procedure, lambda role: self.impl.quantile("sized", q, role=role)
        )
        solve = getattr(self.impl, solver)
        plan = self.attempt(solve, baseline.built, *spec, **asked, **words, **more)
        some = plan.eligible_control is not None
        eligible = (
            plan.eligible_treatment,
            some and plan.eligible_control + plan.eligible_treatment,
        )
        effect = {"$raised": {"class": LeftOut.__name__, "code": GONE}}
        return {
            "n_per_arm": plan.n_treatment,
            "n_total": plan.n_total,
            "n_triggered_per_arm": eligible[0],
            "n_triggered_total": eligible[1] if some else None,
            "power": plan.power,
            "mde_relative": plan.lift if solver == "mde" else effect,
            "mde_unavailable_reason": None if solver == "mde" else effect,
            "set_by": plan.set_by,
        }

    def required_sample_size(self, lift, baseline, procedure=None, design=None, **more) -> dict:
        return self.solve("sample_size", baseline, procedure, design, lift=lift, **more)

    def achieved_power(self, n, lift, baseline, procedure=None, design=None, **more) -> dict:
        return self.solve("power", baseline, procedure, design, n_treatment=n, lift=lift, **more)

    def minimum_detectable_effect(self, n, baseline, procedure=None, design=None, **more) -> dict:
        return self.solve("mde", baseline, procedure, design, n_treatment=n, **more)


AS_OBJECT = {
    "lift": "value",
    "lb": "lb",
    "ub": "ub",
}  # frame column -> field of ``lift``


class Quantile(plain.Plain):
    name, adapter = "quantile", Today
    promises = (*plain.Plain.promises, "quantile", "sample_size", "power", "mde")
    rows = re.compile(r"^(.*\.(?:rows|readout(?=\.\$rows)))(?:\.\$rows)?\[(\d+)\]\.(?:row\.)?(.+)$")
    table = re.compile(r"(rows|readout)$")
    skipped, allowed = SKIPPED_CALLS, ALLOWED
    refusals = {
        **plain.REFUSALS,
        "UnsupportedRequestError": ("Unsupported",),
        **dict.fromkeys(
            "frame.metric.sets_quantile_but frame.metric.window_days_supported "
            "frame.metric.sets_threshold_days".split(),
            ("Unsupported",),
        ),
        # A quantile is no guardrail and takes no margin, so what a margin lacks is never asked.
        **dict.fromkeys(
            "plan.guardrail.margin_required plan.guardrail.direction "
            "definition.metric_margin_requires_direction".split(),
            ("Unsupported",),
        ),
    }
    outside = [
        *outside(
            (
                r"\.value\.(effective_var|expected_\w+|n_clusters_\w+)$",
                True,
                "other plan fields",
            ),
            (
                r"\.value\.(inference_\w+|numerical_\w+|planned_\w+)$",
                True,
                "other plan fields",
            ),
            (r"\.value\.power_(basis|lower|upper)$", True, "other plan fields"),
            (r"^result\.explicit_registration\b", True, "unit: sequential"),
            (r"\.unknown_reduction\b", True, "unit: cuped"),
            (r"\.arm_facts\b", True, "internal: a function a user no longer reaches"),
            (r"\.\$raised\.cause\.", False, "refusal code and context"),
            (
                r"\.(contexts|warnings)\b",
                False,
                "warnings, compared as what set a size",
            ),
            (r"\.(baseline|cells|result_frame|printed)\b", True, VIEW),
            (r"\.(rows|readout\.\$rows)\[", False, "other readout column"),
        ),
        *plain.OUTSIDE,
    ]

    def expected(self, saved: Mapping, site: str, rows: dict[int, dict]) -> dict[int, dict]:
        """Rows recorded as objects under the names a frame has, and what a quantile now shows."""
        if site.endswith("rows"):
            for row in rows.values():
                row |= {name: row.get(f"lift.{field}") for name, field in AS_OBJECT.items()}
                row |= {"control_group": FREE}
        ours = {i: row for i, row in rows.items() if row.get("abs_diff") is None}
        for row in ours.values():
            row["abs_diff"] = row["lift"]  # only its sign is read, and a quantile is above zero
        out = super().expected(saved, site, rows)
        for index, row in out.items():
            if index in ours:
                row |= {
                    "diff": None,
                    "control": FREE,
                    "treatment": FREE,
                    "note_ratio": rows[index].get("note_ratio"),
                }
                if row["lift"] is None:
                    row |= {"n_control": FREE, "n_treatment": FREE, "p_value": None}
        return out

    def details(self, saved: Mapping, site: str) -> dict[int, dict]:
        found = super().details(saved, self.table.sub("readout", site))
        return {
            index: {name.removeprefix("row."): value for name, value in row.items()}
            for index, row in found.items()
        }

    def check_table(
        self, out: Outcome, saved: Mapping, new: Mapping, site: str, rows: Mapping
    ) -> None:
        if site.endswith("rows"):  # once for a case that records its frame too
            super().check_table(out, saved, new, site, rows)

    def check_row(self, out: Outcome, name: str, saved: Mapping, new: Mapping) -> None:
        """How much ties widened the interval, which today says in words to two decimals."""
        super().check_row(out, name, saved, new)
        ratio, classical = (
            number(saved.get("note_ratio")),
            number(new.get("classical_se")),
        )
        if ratio is not None:
            wider = number(new["se"]) / classical if classical else float("nan")
            out.check(
                f"{name}.note_ratio",
                ratio,
                wider,
                equal=abs(wider - ratio) <= 0.005 + 1e-9,
            )

    def check_call(self, out: Outcome, saved: Mapping, new: Mapping, live: tuple | None) -> None:
        super().check_call(out, saved, new, live)
        for key in saved:
            why = None
            if key.endswith(".run.$raised.code"):
                why = arm_refused(saved, key.removesuffix("code"))
            if why:
                case = key.removesuffix("run.$raised.code")
                held = {
                    v for k, v in new.items() if re.match(re.escape(case) + r"rows\[.*reason$", k)
                }
                out.check(
                    f"{case}rows: a reason",
                    why,
                    sorted(filter(None, held)),
                    equal=why in held,
                )
                out.allowed.append((f"{case}run", ONE_ARM))
            elif key.endswith(".value.n_per_arm") and f"{(at := key[:-9])}set_by" in new:
                start = at.removesuffix("value.") + "warnings"
                warned = any(k.startswith(start) and v == BY_ERROR for k, v in saved.items())
                out.check(f"{at}set_by", "error" if warned else None, new[f"{at}set_by"])

    def outside_of(self, saved: Mapping, key: str) -> tuple | None:
        found = re.match(r"(.*\.run\.\$raised\.)", key)
        if found and arm_refused(saved, found[1]):
            return None, False, ONE_ARM
        return super().outside_of(saved, key)


def arm_refused(saved: Mapping, at: str) -> str | None:
    """The reason an arm's row must have where today refused the run for it; None where not."""
    code = saved.get(f"{at}code")
    return WHY.get(saved.get(f"{at}cause.code") if code == WRAPPED else code)


UNIT = Quantile()
