"""What a look has read, kept so that the next look can tell whether any of it changed.

The guarantee of a sequence of looks rests on two things only: the plan was fixed before the first
look, and units already read stay as they were, in the same places. Nothing else is kept: every look
is given every unit, so nothing is carried on from one to the next (§5).
"""

import base64
import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import NamedTuple, NoReturn
from zlib import crc32

import numpy as np

from incr.errors import refuse
from incr.spec import Spec

ODD = np.uint64(0x9E3779B97F4A7C15)  # mixes the bits of the values together
MARK = 3  # numbers of 32 bits kept of each unit: its id, where it belongs, its values
KEPT = ("units", "digest", "marks", "frozen")  # `frozen`: metric -> the units it keeps to
CHANGED = {
    "order": "a unit of the look before now comes later, after one that is new or has moved",
    "missing": "a unit of the look before is no longer in the data",
    "arm": "a unit of the look before now has another arm or segment",
    "values": "a unit of the look before now has another value of a metric or covariate",
}


class Seen(NamedTuple):
    """The units of a look, in the order they arrived."""

    spec: Spec
    ids: Sequence[str]
    group: np.ndarray  # of each unit, a number for its arm and segment
    values: Sequence[np.ndarray]  # each column that a metric reads

    def _digest(self, units: int, frozen: Mapping[str, int]) -> str:
        """A digest of the plan, of what is frozen and of everything read of the first units."""
        plan = json.dumps([self.spec.to_dict(), frozen], sort_keys=True)
        found = hashlib.sha256(json.dumps([plan, self.ids[:units]]).encode())
        for column in (self.group, *self.values):
            found.update(column[:units].tobytes())
        return found.hexdigest()

    def _marks(self) -> np.ndarray:
        """Three numbers per unit, which tell where a change is; that there is one, the digest does."""
        ids = np.fromiter(map(crc32, map(str.encode, self.ids)), np.uint32, len(self.ids))
        mixed = np.zeros(len(ids), dtype=np.uint64)
        for column in self.values:
            mixed = (mixed ^ column.view(np.uint64)) * ODD
            mixed ^= mixed >> np.uint64(32)
        return np.column_stack([ids, self.group.astype(np.uint32), mixed.astype(np.uint32)])

    def state(self, frozen: Mapping[str, int]) -> dict[str, object]:
        """What to save with a look: plain data."""
        marks = base64.b64encode(self._marks().astype("<u4").tobytes()).decode()
        units = len(self.ids)
        kept = units, self._digest(units, frozen), marks, dict(frozen)
        return dict(zip(KEPT, kept, strict=True))

    def check(self, before: Mapping[str, object]) -> None:
        """Refuse a table that does not begin with the units of an earlier look, unchanged (§5.3)."""
        try:
            units, digest, marks, frozen = (before[name] for name in KEPT)
            old = np.frombuffer(base64.b64decode(marks), "<u4").reshape(units, MARK)
        except (KeyError, TypeError, ValueError):  # a wrong length of the text is one too
            route = "previous=<a look as incr saved it>"
            reason = "what it keeps of the units it read is damaged"
            refuse(
                "unreadable", field="previous", value="a damaged look", route=route, reason=reason
            )
        if units <= len(self.ids) and self._digest(units, frozen) == digest:
            return
        new = self._marks()
        same = min(units, len(new))
        differs = np.flatnonzero((old[:same] != new[:same]).any(axis=1))
        if not len(differs) and same == units:
            route = "previous=<the look as incr saved it>"
            reason = "the plan in it, or what it keeps frozen, is not what it was made with"
            value = "an edited look"
            refuse("changed_look", field="previous", value=value, route=route, reason=reason)
        at = int(differs[0]) if len(differs) else same
        if at < len(new) and old[at, 0] == new[at, 0]:
            _refuse("arm" if old[at, 1] != new[at, 1] else "values", at)
        _refuse("order" if old[at, 0] in new[:, 0] else "missing", at)


def _refuse(changed: str, at: int) -> NoReturn:
    """Refuse by the unit's place in the order of arrival; its id stays unsaid."""
    route = "data=<the table as the look before read it, with the new units after>"
    route += " or a new sequence of looks, without previous="
    details = {"changed": changed, "unit_number": at + 1}
    value, reason = "a changed table", CHANGED[changed]
    refuse("changed_look", field="data", value=value, route=route, reason=reason, details=details)
