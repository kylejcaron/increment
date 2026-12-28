"""The assignment laws a user declares, each with the steps of a period (§1.2, §1.3, §2)."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, fields
from datetime import UTC, datetime, timedelta
from typing import ClassVar

from increment.design import label
from increment.errors import check_count, check_fraction, check_text, keep, refuse
from increment.switchback.types import Law

TREATMENT = "treatment"  # what a law that does not name its one treatment arm calls it


def chosen(declaration: object, *besides: str) -> list[str]:
    """The options that are not at their default, as they are written, without those `besides`."""
    given = ((one, getattr(declaration, one.name)) for one in fields(declaration) if one.repr)
    return [
        f"{one.name}={value!r}"
        for one, value in given
        if value != one.default and one.name not in besides
    ]


@dataclass(frozen=True, slots=True, kw_only=True)
class _Periods:
    """What every law says: who shares a draw, and which steps of a period count (§1.2)."""

    shared: bool  # True: one draw for every unit; False: each unit draws its own
    washout: int  # steps discarded at the start of a period
    observe: int  # steps after them
    carryover: int = 0  # of `observe`, further steps to discard
    burnout: int = 0  # steps at the end of a period, logged and never counted
    first_step: datetime | None = None  # when the first step begins; None: steps are numbered
    step_length: timedelta | None = None

    def __repr__(self) -> str:
        """The law as one writes it."""
        return f"{type(self).__name__}({', '.join(chosen(self))})"

    @property
    def steps(self) -> int:
        """Steps in one period."""
        return self.washout + self.observe + self.burnout

    @property
    def counted(self) -> range:
        """The steps whose values count."""
        start = self.washout
        return range(start + self.carryover, start + self.observe)

    def ends(self, cycles: int) -> datetime:
        """When the last cycle of a law with a calendar ends."""
        try:
            return self.first_step + self.step_length * (cycles * self.periods * self.steps)
        except OverflowError:
            reason = "the schedule would end after the year 9999"
            route = "cycles=<a smaller number> or a shorter step_length="
            refuse("out_of_range", field="cycles", value=cycles, route=route, reason=reason)

    def to_dict(self) -> dict[str, object]:
        """The law as plain data for `from_dict`."""
        given = {one.name: getattr(self, one.name) for one in fields(self)}
        given = {name: value for name, value in given.items() if value is not None}
        if self.first_step is not None:
            given["first_step"] = self.first_step.isoformat()
            given["step_length"] = self.step_length / timedelta(microseconds=1)
        return {name: dict(v) if isinstance(v, Mapping) else v for name, v in given.items()} | {
            "law": self.name
        }

    def _check_periods(self) -> None:
        if not isinstance(self.shared, bool):
            route = "shared=True or shared=False"
            refuse("invalid_option", field="shared", value=self.shared, route=route)
        for name, least in (("washout", 0), ("observe", 1), ("carryover", 0), ("burnout", 0)):
            keep(self, **{name: check_count(name, getattr(self, name), least)})
        if self.carryover >= self.observe:
            reason, route = "no step of a period would count", f"carryover=<below {self.observe}>"
            value = self.carryover
            refuse("out_of_range", field="carryover", value=value, route=route, reason=reason)
        if (self.first_step is None) != (self.step_length is None):
            absent = "first_step" if self.first_step is None else "step_length"
            route = "first_step= and step_length= together, or neither"
            refuse("missing_option", field=absent, value=None, route=route)
        if self.first_step is not None:
            keep(self, first_step=_instant(self.first_step))
            length = self.step_length
            if not isinstance(length, timedelta) or length <= timedelta(0):
                route = "step_length=timedelta(minutes=30)"
                refuse("invalid_option", field="step_length", value=length, route=route)


def _instant(given: object) -> datetime:
    """A date and time with a time zone, or its ISO text, in UTC."""
    try:
        found = datetime.fromisoformat(given) if isinstance(given, str) else given
        if isinstance(found, datetime) and found.utcoffset() is not None:
            return found.astimezone(UTC)
    except (ValueError, OverflowError):  # no such text, or no such instant in UTC
        pass
    route, reason = "first_step=datetime(2026, 3, 2, 8, tzinfo=UTC)", "it needs a time zone"
    refuse("invalid_option", field="first_step", value=given, route=route, reason=reason)


def _shares(name: str, given: Mapping, check: Callable[[str, object], float]) -> dict[str, float]:
    """The checked share of each treatment arm, in name order."""
    if not given:
        refuse("invalid_option", field=name, value=given, route=f"{name}={{'treatment': <share>}}")
    named_arms = {arm_label(name, arm): share for arm, share in given.items()}
    return {arm: check(name, named_arms[arm]) for arm in sorted(named_arms)}


def arm_label(field: str, arm: object) -> str:
    """An arm as the text a column of arms reads as: a whole number is one too."""
    text = label(arm)
    check_text(field, arm if text is None else text, "an arm's label")
    return text


@dataclass(frozen=True, slots=True, kw_only=True, repr=False)
class FixedCount(_Periods):
    """Every cycle has the same number of treated periods; which ones they are is drawn."""

    periods: int  # in a cycle: 3 or more
    treated: Mapping[str, int] = field(hash=False)  # treatment arm -> its periods in a cycle

    name: ClassVar[str] = "fixed_count"

    def __post_init__(self) -> None:
        self._check_periods()
        keep(self, periods=check_count("periods", self.periods, 3))
        if not isinstance(self.treated, Mapping):
            route = "treated={'treatment': 2}"
            refuse("invalid_option", field="treated", value=self.treated, route=route)
        keep(self, treated=_shares("treated", self.treated, check_count))
        total = sum(self.treated.values())
        if total >= self.periods:
            reason = f"{total} of {self.periods} periods are treated, and control needs one"
            route = f"periods=<above {total}> or treated=<fewer periods>"
            refuse("out_of_range", field="treated", value=total, route=route, reason=reason)


@dataclass(frozen=True, slots=True, kw_only=True, repr=False)
class Paired(_Periods):
    """Every cycle has two periods, control then treatment or the reverse."""

    probability: float = 0.5  # the chance that a cycle runs control first
    treatment: str | None = None
    # the treatment arm's label; None: the one the log has beside control, `TREATMENT` when drawn

    name: ClassVar[str] = "paired"
    periods: ClassVar[int] = 2

    def __post_init__(self) -> None:
        self._check_periods()
        keep(self, probability=check_fraction("probability", self.probability, 0.5))
        if self.treatment is not None:
            keep(self, treatment=arm_label("treatment", self.treatment))


@dataclass(frozen=True, slots=True, kw_only=True, repr=False)
class Coin(_Periods):
    """Every window draws its own arm; there are no cycles, so a window's number is its cycle."""

    probability: float | Mapping[str, float] = field(hash=False)
    # the chance that a window is treated, or treatment arm -> its chance

    name: ClassVar[str] = "coin"
    periods: ClassVar[int] = 1

    def __post_init__(self) -> None:
        self._check_periods()
        given = self.probability
        if not isinstance(given, Mapping):
            keep(self, probability=check_fraction("probability", given, 0.5))
            return
        shares = _shares("probability", given, lambda name, value: check_fraction(name, value, 0.2))
        keep(self, probability=shares)
        if sum(shares.values()) >= 1.0:
            reason, total = "control needs a chance of its own", sum(shares.values())
            route = "probability=<chances that add up to less than 1>"
            refuse("out_of_range", field="probability", value=total, route=route, reason=reason)


LAWS = {law.name: law for law in (FixedCount, Paired, Coin)}
Declared = FixedCount | Paired | Coin


def check_law(law: object) -> None:
    """Refuse anything but a law as a user declares it."""
    if type(law) not in LAWS.values():
        route = "law=incr.switchback.FixedCount(...), Paired(...) or Coin(...)"
        refuse("invalid_option", field="law", value=law, route=route)


def from_dict(saved: Mapping[str, object]) -> Declared:
    """The law `to_dict` described, checked again."""
    given = dict(saved)
    law = LAWS[given.pop("law")]
    if "step_length" in given:
        given["step_length"] = timedelta(microseconds=given["step_length"])
    return law(**given)


def named(law: Declared, control: str = "control", treatment: str | None = None) -> Law:
    """The law with its arms named; `treatment` names the arm of a law that does not itself."""
    if isinstance(law, FixedCount):
        shares = law.treated
    elif isinstance(law, Coin) and isinstance(law.probability, Mapping):
        shares = law.probability
    else:
        own = getattr(law, "treatment", None)
        shares = {own or treatment or TREATMENT: law.probability}
    if control in shares:
        reason = "the law has it as a treatment arm"
        refuse("conflicting_option", field="control", value=control, route=_OTHER, reason=reason)
    order = "shared_schedule" if law.shared else "independent_bernoulli_order"
    return Law(
        scheme={"coin": "bernoulli_window", "paired": order}.get(law.name, "fixed_count"),
        shared=law.shared,
        periods=law.periods,
        control=control,
        treatments=tuple(shares),
        probability_ct=law.probability if law.name == "paired" else None,
        treated_periods=shares if law.name == "fixed_count" else None,
        probability_treated=shares if law.name == "coin" else None,
    )


_OTHER = "control='<the control arm>'"


def names_its_arms(law: Declared) -> bool:
    """Whether the law says what its treatment arms are called."""
    if isinstance(law, Paired):
        return law.treatment is not None
    return isinstance(law, FixedCount) or isinstance(law.probability, Mapping)
