"""What a look has read, kept so that the next look can tell whether any of it changed.

The guarantee of a sequence of looks rests on two things only: the plan was fixed before the first
look, and units already read stay as they were, in the same places. Every look is given every unit, so
nothing else is carried on but the check of the arm sizes: users of one day who came after a look
would hide what it found (§5).
"""

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from itertools import pairwise
from typing import NamedTuple, NoReturn

import numpy as np

from increment.errors import refuse
from increment.sample_ratio import SampleRatio
from increment.spec import Spec

# Units behind each digest that is kept. A digest of one unit gives it away to whoever tries every id
# and outcome; one of a thousand leaves too many to try, and still says about where a change is.
BLOCK = 1000
DAY = re.compile(r"\d{4}-\d\d-\d\d")  # how a date, a time stamp or its text begins
KEPT = ("units", "frozen", "blocks", "arms", "digest")
# `frozen`: metric -> the units it keeps to; `arms`: the most evidence at any look so far that the
# arms are not of the planned sizes, and the units each had then


class Seen(NamedTuple):
    """The units of a look, in the order they arrived."""

    spec: Spec
    ids: Sequence[str]
    group: np.ndarray  # of each unit, a number for its arm and segment
    values: Sequence[np.ndarray]  # each column that a metric reads
    exposed: np.ndarray  # when each entered, which only a refusal says

    def _blocks(self, units: int) -> list[str]:
        """A digest of everything read of each block of the first units."""
        found = []
        for start, stop in pairwise(_ends(units)):
            block = hashlib.sha256(json.dumps(self.ids[start:stop]).encode())
            for column in (self.group, *self.values):
                block.update(column[start:stop].tobytes())
            found.append(block.hexdigest())
        return found

    def _sealed(self, *kept: object) -> dict[str, object]:
        """What is kept, with a digest of it and of the plan."""
        whole = json.dumps([self.spec.to_dict(), *kept], sort_keys=True)
        return dict(zip(KEPT, (*kept, hashlib.sha256(whole.encode()).hexdigest()), strict=True))

    def state(self, frozen: Mapping[str, int], sizes: SampleRatio) -> dict[str, object]:
        """What to save with a look: plain data, and nothing of a single unit."""
        units = len(self.ids)
        arms = {"evidence": sizes.log_e_value, "units": dict(sizes.tested), "reason": sizes.reason}
        return self._sealed(units, dict(frozen), self._blocks(units), arms)

    def check(self, before: Mapping[str, object]) -> None:
        """Refuse a table that does not begin with the units of an earlier look, unchanged (§5.3)."""
        try:
            units, _, blocks, _, _ = kept = [before[name] for name in KEPT]
            sealed = self._sealed(*kept[:-1])
        except (KeyError, TypeError, ValueError):
            _refuse_file("unreadable", "a damaged look", "what it keeps of its units is damaged")
        if sealed != before:
            reason = "the plan in it, or what it keeps of its units, is not what it was made with"
            _refuse_file("changed_look", "an edited look", reason)
        for (start, stop), old, new in zip(
            pairwise(_ends(units)), blocks, self._blocks(units), strict=True
        ):
            if old != new:
                _refuse_table(start + 1, stop, self.exposed)


def _ends(units: int) -> list[int]:
    """Where blocks begin and the last one ends, which takes in what does not fill one more."""
    return [0, *range(BLOCK, units - BLOCK + 1, BLOCK), units]


def _refuse_file(code: str, value: str, reason: str) -> NoReturn:
    route = "previous=<a look as incr saved it>"
    refuse(code, field="previous", value=value, route=route, reason=reason)


def _refuse_table(first: int, last: int, entered: np.ndarray) -> NoReturn:
    """Refuse by places in the order of arrival, and the dates there: no single unit is known, and no
    id is said.
    """
    route = (
        "previous=<an earlier look, to continue from there>, or data=<the table with what the look "
        "before read, uncorrected, and the new units after>, or, if the change has nothing to do "
        "with the results, the same plan without previous= (see incr.explain('changed_look'))"
    )
    details = {"first_unit": first, "last_unit": last}
    here, when = entered[first - 1 : last], ""
    days = [DAY.match(str(value)) for value in (*here[:1], *here[-1:])]
    if days and all(days):  # a number may be an id, and stays unsaid
        details |= {"first_day": days[0][0], "last_day": days[1][0]}
        one, other = days[0][0], days[1][0]
        when = f", who entered on {one}" if one == other else f", who entered {one} to {other}"
    reason = (
        f"of units {first} to {last} of the look before, by arrival{when}, one has changed or gone "
        "or another came between, as when the day of that look was not over"
    )
    value = "a changed table"
    refuse("changed_look", field="data", value=value, route=route, reason=reason, details=details)
