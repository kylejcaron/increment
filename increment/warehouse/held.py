"""What a set of definition files holds, by name, and whether it fits together.

Section numbers are those of docs/development/methods/warehouse_defs.md.
"""

import re
from collections.abc import Iterator, Mapping
from datetime import UTC, date, datetime, timedelta, timezone

from increment.errors import refuse
from increment.metrics import band_days
from increment.warehouse.files import SECTIONS, WINDOW_WORDS, Faults, Item

RESERVED = ("ts", "unit_id", "event", "experiment_id")
VALIDITY = ("valid_from", "valid_to")
REPORTS = ("total", "active")  # metrics of a period, without a value per unit
BOUNDARY = re.compile(r"UTC(?:([+-])(\d\d):(00|15|30|45))?")
BETTER = {"increase": "higher", "decrease": "lower", "neutral": None}
HOLDS = {  # what a filter's value must be, by the property's dtype
    "string": lambda one: isinstance(one, str),
    "int": lambda one: isinstance(one, int) and not isinstance(one, bool),
    "float": lambda one: isinstance(one, int | float) and not isinstance(one, bool),
    "bool": lambda one: isinstance(one, bool),
    "date": lambda one: isinstance(one, str) and is_day(one),
}


class Held:
    """The entries of a set of files by name, with what they mean together."""

    def __init__(self, found: Mapping[str, list[dict]], boundary: object) -> None:
        self.found, self.boundary = found, boundary
        self.sources, self.dims, self.logs, self.metrics, self.experiments = (
            {one["name"]: one for one in found[section]} for section in SECTIONS
        )
        self.facts = {
            fact["name"]: (source, fact)
            for source in found["fact_sources"]
            for fact in source["facts"]
        }

    def named(self, name: str | None) -> dict:
        """An experiment, by its name; the only one there is may go unnamed."""
        if name is None and len(self.experiments) == 1:
            return next(iter(self.experiments.values()))
        if name not in self.experiments:
            route = "one of the experiments defined"
            allowed = tuple(self.experiments)
            refuse("invalid_option", field="name", value=name, allowed=allowed, route=route)
        return self.experiments[name]

    def clock(self, one: Mapping) -> timedelta | None:
        """How far the clock of an experiment's days is ahead of UTC."""
        own = "day_boundary" in one["given"]
        return offset(one["day_boundary"] if own else self.boundary)

    # What the files say of each other (§2)

    def properties(self, source: Mapping) -> dict[str, dict]:
        """The properties of a source by name, those of the dimensions it joins included."""
        joined = [self.dims[name]["properties"] for name in source["dims"] if name in self.dims]
        return {one["name"]: one for part in (source["properties"], *joined) for one in part}

    def check(self, faults: Faults) -> None:
        """Every reference between the files, and every choice that could not be analysed."""
        for found in self.found.values():
            names = [one["name"] for one in found]
            for one in found:
                if names.count(one["name"]) > 1:
                    blame(faults, one, "another entry has this name")
        if offset(self.boundary) is None:
            faults.add(None, "day_boundary", "it must be UTC or a fixed offset such as UTC-05:00")
        for one in self.found["dim_sources"]:
            self._check_dim(one, faults)
        for one in self.found["fact_sources"]:
            self._check_source(one, faults)
        for one in self.found["metrics"]:
            for ref in facts_of(one):
                self._check_ref(one, ref, faults)
            self._check_metric(one, faults)
        for one in self.found["exposures"]:
            if (one["sql"] is None) == (one["fact"] is None):
                blame(faults, one, "it needs either sql or fact")
            elif one["sql"] is not None and one["filters"]:
                blame(faults, one, "filters apply to a fact, not to sql")
            elif one["fact"] is not None:
                self._check_ref(one, one, faults)
        for one in self.found["experiments"]:
            self._check_experiment(one, faults)

    def _check_dim(self, dim: dict, faults: Faults) -> None:
        names = [one["name"] for one in dim["properties"]]
        if len({*names}) < len(names):
            blame(faults, dim, "two of its properties share a name")
        validity = dim["validity"]
        plain = [one["name"] for one in dim["properties"] if one["as_of"] == "static"]
        if validity is None:
            if len(plain) < len(names):
                blame(faults, dim, "without validity every property is as_of: static")
            return
        if plain:
            blame(faults, dim, "with validity no property is as_of: static")
        given = {name for name in (*VALIDITY, "changed_at") if validity[name] is not None}
        if given not in ({*VALIDITY}, {"changed_at"}):
            blame(faults, dim, "validity must have valid_from and valid_to, or changed_at alone")
        elif validity["valid_from"] is not None and validity["valid_from"] == validity["valid_to"]:
            blame(faults, dim, "valid_from and valid_to are the same column")

    def _check_source(self, source: dict, faults: Faults) -> None:
        own, values = source["properties"], {one["column"] for one in source["facts"]}
        for name in source["dims"]:
            dim = self.dims.get(name)
            if dim is None:
                blame(faults, source, f"there is no dimension {name!r}")
            elif dim["entity"] not in source["entities"]:
                blame(faults, source, f"it lacks the entity {dim['entity']!r} of {name!r}")
            else:
                for one in dim["properties"]:
                    if one["name"] in (*RESERVED, *VALIDITY):
                        blame(faults, dim, f"the property name {one['name']!r} is reserved")
        joined = [p for n in source["dims"] if n in self.dims for p in self.dims[n]["properties"]]
        names = [one["name"] for one in (*own, *joined)]
        if len({*names}) < len(names):
            blame(faults, source, "two of its properties share a name")
        for one in own:
            renamed = one["name"] != one["column"]
            if one["name"] in RESERVED:
                blame(faults, source, f"the property name {one['name']!r} is reserved")
            if renamed and {one["name"], one["column"]} & values:
                blame(
                    faults,
                    source,
                    f"the property {one['name']!r} takes a column that a fact measures: its name and its column must be the same",
                )
            if one["column"] == source["timestamp_column"]:
                blame(faults, source, f"the property {one['name']!r} cannot be the time column")
        for name in (*(one["name"] for one in source["facts"]), *names):
            if name in self.sources and name != source["name"]:
                blame(faults, source, f"{name!r} is also the name of a source")
        facts = [one["name"] for part in self.found["fact_sources"] for one in part["facts"]]
        for one in source["facts"]:
            if facts.count(one["name"]) > 1:
                blame(faults, source, f"the fact {one['name']!r} is defined twice")

    def _check_ref(self, item: dict, ref: Mapping, faults: Faults) -> None:
        """A reference to a fact, with its filters and its aggregation."""
        if ref["fact"] not in self.facts:
            blame(faults, item, f"there is no fact {ref['fact']!r}")
            return
        source, fact = self.facts[ref["fact"]]
        if "aggregation" in ref and "aggregation" not in ref["given"] and fact["column"]:
            reason = f"the fact {ref['fact']!r} has the column {fact['column']!r}, so aggregation: "
            blame(faults, item, f"{reason}says what is made of it, such as sum or count")
        if ref.get("aggregation", "count") != "count" and fact["column"] is None:
            blame(faults, item, f"the fact {ref['fact']!r} has no column to aggregate")
        known = self.properties(source)
        for one in ref["filters"]:
            values, op = one["values"], one["op"]
            if (
                op == "between"
                and len(values) != 2
                or op not in ("in", "not_in", "between")
                and len(values) != 1
            ):
                blame(faults, item, f"the filter {op!r} has the wrong number of values")
            elif not values:
                blame(faults, item, f"the filter {op!r} has no values")
            elif op == "between" and not in_order(*values):
                blame(faults, item, "the values of the filter 'between' are not in order")
            if one["property"] not in known:
                blame(faults, item, f"{source['name']!r} has no property {one['property']!r}")
            elif not all(map(HOLDS[known[one["property"]]["dtype"]], values)):
                blame(faults, item, f"a value does not fit the property {one['property']!r}")

    def _check_metric(self, metric: dict, faults: Faults) -> None:
        kind = metric["type"]
        parts = facts_of(metric)
        daily = any(one.get("aggregation") == "avg_calendar_day" for one in parts)
        if daily and kind != "mean":
            blame(faults, metric, f"avg_calendar_day is for type: mean, not for type: {kind}")
        if kind == "ratio":
            top, bottom = (same(one) for one in parts)
            if top == bottom:
                blame(faults, metric, "its numerator and denominator are the same")
            # A key left out would set some days against every day since entry.
            without = [
                side
                for side, one in (("numerator", top), ("denominator", bottom))
                if one["window_days"] is None
            ]
            if len(without) == 1:
                (side,) = without
                blame(faults, metric, f"only one side has a window; give the {side} a window_days")
        elif kind in (*REPORTS, "retention") and metric["window_days"] is not None:
            blame(faults, metric, f"window_days does not go with type: {kind}")
        if kind == "retention" and band_days(metric["threshold_days"]) is None:
            blame(
                faults,
                metric,
                "threshold_days must be a day, such as 7, or a day and a later one, such as [7, 14]",
            )
        later = [one["window_days"] for one in parts if isinstance(one.get("window_days"), tuple)]
        if kind == "conversion" and later:
            blame(faults, metric, _conversion_window(later[0]))
        elif any(band_days(days) is None for days in later):
            blame(faults, metric, WINDOW_WORDS)
        if kind not in REPORTS:
            self._check_margin(metric, metric, faults)
            if metric["rollout_cost"] is not None and better(metric) != "higher":
                blame(faults, metric, "rollout_cost needs preferred_direction: increase")
        limits = metric.get("winsorization")
        if limits is not None:
            low, high = (
                {way: limits[f"{side}_{way}"] for way in ("percentile", "value")}
                for side in ("lower", "upper")
            )
            if all(one is None for one in (*low.values(), *high.values())):
                blame(faults, metric, "winsorization needs a limit")
            for side in (low, high):
                if None not in side.values():
                    blame(faults, metric, "winsorization has two limits on one side")
            for way in ("percentile", "value"):
                if None not in (low[way], high[way]) and low[way] >= high[way]:
                    blame(faults, metric, "winsorization's lower limit is not below the upper")

    @staticmethod
    def _check_margin(item: dict, metric: dict, faults: Faults) -> None:
        if item["margin"] is not None and item["margin_abs"] is not None:
            blame(faults, item, "it has two margins")
        elif (item["margin"] or item["margin_abs"]) and better(metric) is None:
            blame(faults, item, "a margin needs preferred_direction: increase or decrease")
        elif (item["margin"] or 0) >= 1 and better(metric) == "higher":
            blame(faults, item, "a margin of the whole value cannot be tested")

    def _check_experiment(self, one: dict, faults: Faults) -> None:
        def fault(reason: str) -> None:
            blame(faults, one, reason)

        for role in ("exposure", "trigger"):
            log = self.logs.get(one[role])
            if one[role] is not None and log is None:
                fault(f"there is no exposure {one[role]!r}")
            elif log is not None and log["fact"] in self.facts:
                self._check_unit(one, self.facts[log["fact"]][0], faults)
        if one["trigger"] is not None and one["trigger"] == one["exposure"]:
            fault("its trigger is its exposure")
        self._check_schedule(one, fault)
        self._check_plan(one, faults)
        shares = one["allocation"]
        if shares is not None and (one["control_group"] not in shares or len(shares) < 2):
            fault("allocation needs the share of every arm, control included")
        kind = (one["design"] or {}).get("mechanism")
        if kind == "encouragement":
            uptake = {**one["design"]["uptake"], "filters": ()}
            self._check_ref(one, uptake, faults)
            if uptake["fact"] in self.facts:
                self._check_unit(one, self.facts[uptake["fact"]][0], faults)
        if kind == "observational" and one["allocation_scheme"] is not None:
            fault("an observational design has no allocation_scheme")
        if one["cluster"] is None:
            if one["intervention_grain"] == "cluster":
                fault("intervention_grain: cluster needs a cluster")
        elif one["cluster"] == one["unit"]:
            fault("its cluster is its unit")
        elif one["breakouts"] or one["factors"]:
            fault("clusters have no breakouts and no factors")
        self._check_places(one, fault)

    def _check_unit(self, experiment: dict, source: dict, faults: Faults) -> None:
        if experiment["unit"] not in source["entities"]:
            reason = f"the source {source['name']!r} lacks its unit {experiment['unit']!r}"
            blame(faults, experiment, reason)

    def _check_schedule(self, one: dict, fault: object) -> None:
        edges = {name: one[name] for name in ("start", "end", "observation_end")}
        zoned = {value.tzinfo is not None for value in edges.values() if value is not None}
        offset = self.clock(one)
        if offset is None:
            if "day_boundary" in one["given"]:
                fault("day_boundary must be UTC or a fixed offset such as UTC-05:00")
            return
        if len(zoned) > 1:
            fault("start, end and observation_end must all have an offset, or none of them")
            return
        for name, value in edges.items():
            if value is None:
                continue
            clock = value if value.tzinfo is None else value.astimezone(timezone(offset))
            last = name != "start" and (clock.hour, clock.minute) == (23, 59)
            if (clock.hour, clock.minute, clock.second) != (0, 0, 0) and not last:
                fault(f"{name} must be a whole day, without a time of day")
        days = {name: local(value, offset) for name, value in edges.items() if value is not None}
        if "observation_end" in days and "end" not in days:
            fault("observation_end needs an end")
        if days.get("end", days["start"]) < days["start"]:
            fault("it ends before it starts")
        if "end" in days and days.get("observation_end", days["end"]) < days["end"]:
            fault("observation_end is before the end")

    def _check_plan(self, one: dict, faults: Faults) -> None:
        plan, names = one["plan"], []
        for _, given in roles(plan):
            name = given["metric"]
            names.append(name)
            metric = self.metrics.get(name)
            if metric is None:
                blame(faults, one, f"there is no metric {name!r}")
                continue
            if metric["type"] in REPORTS:
                blame(
                    faults,
                    one,
                    f"{name!r} has type: {metric['type']}, which gives no value per unit",
                )
                continue
            if metric["entity"] != one["unit"]:
                blame(
                    faults,
                    one,
                    f"{name!r} is per {metric['entity']!r}, not per its unit {one['unit']!r}",
                )
            for ref in facts_of(metric):
                if ref["fact"] in self.facts:
                    self._check_unit(one, self.facts[ref["fact"]][0], faults)
            self._check_margin({**given, "item": one["item"]}, metric, faults)
            for method in methods(given):
                self._check_method(one, metric, method, faults)
        if len({*names}) < len(names):
            blame(faults, one, "a metric has two places in its plan")
        spread = plan["view_multiplicity"]
        if spread and spread["correction"] != "bh" and spread["q"] is not None:
            blame(faults, one, "q goes with correction: bh")
        looks = plan["inference"]
        if looks is not None:
            exact = looks["kind"] == "always_valid"
            others = (
                ("expected_decision_sample_size", "adjustments") if exact else ("baseline_rate",)
            )
            for name in others:
                if looks[name]:
                    blame(faults, one, f"inference: {name} does not go with kind: {looks['kind']}")
            if not exact and looks["expected_decision_sample_size"] is None:
                reason = "inference: asymptotic_mean needs expected_decision_sample_size, about how"
                blame(
                    faults,
                    one,
                    f"{reason} many units there will be in control and one treatment arm together",
                )
            if len(looks["segments"]) > 1:
                blame(faults, one, "inference takes segments of one column")
        if plan["compliance"] is not None and looks is None:
            blame(faults, one, "compliance needs inference")

    def _check_method(self, one: dict, metric: dict, method: dict, faults: Faults) -> None:
        def fault(reason: str) -> None:
            blame(faults, one, f"the method {method['name']!r}: {reason}")

        kind, covariates = method["variance_reduction"], method["covariates"] or ()
        names = [covariate["name"] for covariate in covariates]
        if method["name"] in ("cuped", "cuped_multicovariate") and method["name"] != kind:
            fault("its name says another variance_reduction")
        if kind == "none" and covariates:
            fault("it takes no covariates")
        if kind != "none" and metric["type"] == "quantile":
            fault("a quantile has no mean to adjust, so no variance_reduction")
        if kind == "cuped" and method["covariates"] is not None:
            if [covariate["kind"] for covariate in covariates] != ["continuous"]:
                fault("it takes one continuous covariate")
            elif covariates[0]["missing"] == "impute-indicator":
                fault("a gap is filled by impute, zero or refuse")
        if kind == "cuped_multicovariate":
            if not covariates or len({*names}) < len(names):
                fault("it needs covariates, each once")
            if any(c["missing"] not in ("refuse", "impute-indicator") for c in covariates):
                fault("a gap is refused or kept with impute-indicator")
        if method["conversion_inference"] == "finite_sample":
            if kind != "none":
                fault("the finite-sample test takes no covariate")
            if metric["type"] not in ("conversion", "retention"):
                fault("finite_sample is for a conversion or a retention")
        before = kind == "cuped" and not covariates or any(c["measure"] for c in covariates)
        if before and not one["n_pre_periods"]:
            fault("it reads days before exposure, and n_pre_periods is 0")
        if one["cluster"] is not None and kind == "cuped" and one["n_pre_periods"]:
            fault("it does not go with a cluster")
        for covariate in covariates:
            reserved = ("unit_id", "group_id", "y", "y_den", "y_raw", "cluster_id", "experiment_id")
            if covariate["name"] in (*reserved, "metric", "x", "d", one["cluster"]):
                fault(f"the covariate name {covariate['name']!r} is reserved")
            self._check_covariate(one, covariate, fault, faults)

    def _check_covariate(self, one: dict, covariate: dict, fault: object, faults: Faults) -> None:
        measure = covariate["measure"]
        if measure is None and covariate["property"] is None and covariate["source"] is None:
            return  # named only; it is a property of that name
        if (measure is None) == (covariate["property"] is None):
            fault(f"the covariate {covariate['name']!r} needs either property or measure")
        elif measure is None:
            source = self.place(one, covariate, fault)
            if source is not None:
                self._check_trait(source, covariate["property"], covariate["kind"], fault)
        elif covariate["source"] is not None:
            fault(f"the covariate {covariate['name']!r} has a source, which goes with property")
        else:
            if covariate["kind"] != "continuous":
                fault(f"the covariate {covariate['name']!r} is measured, so it is kind: continuous")
            self._check_ref(one, measure, faults)
            if measure["fact"] in self.facts:
                self._check_unit(one, self.facts[measure["fact"]][0], faults)

    def _check_trait(self, source: dict, name: str, kind: str, fault: object) -> None:
        """A property as a covariate: known before exposure, and a number or a category."""
        held = self.properties(source)[name]
        if held["as_of"] == "event_time":
            fault(f"the property {name!r} can change after exposure")
        if held["dtype"] not in {"categorical": ("string",)}.get(kind, ("int", "float", "bool")):
            fault(f"the property {name!r} is not {kind}")

    def place(self, one: dict, sought: Mapping, fault: object) -> dict | None:
        """The one source of a property that has the experiment's unit."""
        name, source = sought["property"], sought["source"]
        found = [
            held
            for held in self.found["fact_sources"]
            if one["unit"] in held["entities"] and name in self.properties(held)
        ]
        if source is not None:
            found = [held for held in found if held["name"] == source]
        if len(found) != 1:
            many = "several sources have" if found else "no source has"
            fault(
                f"{many} the property {name!r} for its unit"
                + (", name its source" if found else "")
            )
            return None
        return found[0]

    def _check_places(self, one: dict, fault: object) -> None:
        """What rows are split by, factors, and the covariates of an observational design."""
        for word in ("breakouts", "factors"):
            seen = []
            for sought in one[word]:
                source = self.place(one, sought, fault)
                if source is None:
                    continue
                name = sought["property"]
                if (name, source["name"]) in seen:
                    fault(f"{word} name {name!r} twice")
                seen.append((name, source["name"]))
                held = self.properties(source)[name]
                if held["as_of"] == "event_time":
                    fault(f"the property {name!r} can change after exposure")
                if held["dtype"] not in ("string", "int", "bool"):
                    fault(f"the property {name!r} is no category")
                if word == "breakouts" and not sought["skip_missing"]:
                    self._check_carried(one, name, fault)
        if (one["design"] or {}).get("mechanism") == "observational":
            for sought in one["design"]["covariates"]:
                source = self.place(one, sought, fault)
                held = source and self.properties(source)[sought["property"]]
                if held and (held["as_of"] == "event_time" or held["dtype"] == "date"):
                    fault(f"the property {sought['property']!r} cannot be adjusted for")

    def _check_carried(self, one: dict, name: str, fault: object) -> None:
        for _, given in roles(one["plan"]):
            for ref in facts_of(self.metrics.get(given["metric"], {})):
                source = self.facts.get(ref["fact"], (None,))[0]
                if source and not (
                    name in self.properties(source) and one["unit"] in source["entities"]
                ):
                    fault(f"the source of {given['metric']!r} lacks the property {name!r}")


# Small readings of the values in a file


def blame(faults: Faults, item: Mapping, reason: str) -> None:
    held: Item = item["item"]
    faults.add(held.file, held.place, reason)


def facts_of(metric: Mapping) -> list[Mapping]:
    """The facts a metric reads."""
    if metric.get("type") == "ratio":
        return [metric["numerator"], metric["denominator"]]
    return [metric] if "fact" in metric else []


def roles(plan: Mapping) -> Iterator[tuple[str, dict]]:
    for role, name in (
        ("primary", "primary"),
        ("secondary", "secondaries"),
        ("guardrail", "guardrails"),
    ):
        for given in plan[name] or ():
            yield role, given


def methods(given: Mapping) -> list[dict]:
    return [*filter(None, [given["decision_method"]]), *given["sensitivity_methods"]]


def same(ref: Mapping) -> dict[str, object]:
    """A reference to a fact without the order of its filters."""
    filters = sorted(repr({k: v for k, v in one.items() if k != "given"}) for one in ref["filters"])
    days = ref["window_days"]
    if isinstance(days, tuple) and (pair := band_days(days)) and pair[0] == 0:
        days = pair[1]  # [0, w] is read and stored as w
    return {"filters": filters, "fact": ref["fact"], "aggregation": ref["aggregation"]} | {
        "window_days": days
    }


def better(metric: Mapping) -> str | None:
    """The good side, only where a file says it."""
    said = "preferred_direction" in metric["given"]
    return BETTER[metric["preferred_direction"]] if said else None


def _conversion_window(pair: tuple) -> str:
    """The route for a conversion's pair: window_days from day 0, retention from a later day."""
    window = band_days(pair)
    if window is None:
        return WINDOW_WORDS
    first, after = window
    if first > 0:
        return (
            f"a conversion from a later day on is type: retention with threshold_days: {list(pair)}"
        )
    return f"a conversion's window from the day of entry is window_days: {after}"


def in_order(low: object, high: object) -> bool:
    try:
        return low <= high
    except TypeError:
        return False


def offset(boundary: object) -> timedelta | None:
    """How far the clock of days is ahead of UTC; None for what is no fixed offset."""
    found = BOUNDARY.fullmatch(boundary) if isinstance(boundary, str) else None
    if found is None:
        return None
    sign, hours, minutes = found.groups()
    ahead = timedelta(hours=int(hours or 0), minutes=int(minutes or 0))
    return None if ahead > timedelta(hours=14) else -ahead if sign == "-" else ahead


def local(value: datetime, offset: timedelta) -> date:
    """The day of an edge: as written, or moved to the clock of days when it names an offset."""
    return value.date() if value.tzinfo is None else (value.astimezone(UTC) + offset).date()


def is_day(value: str) -> bool:
    try:
        date.fromisoformat(value)
    except ValueError:
        return False
    return True
