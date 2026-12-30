"""What every section draws from and leans on: the page, a note, a legend, a table to save."""

import csv
import dataclasses
import io
from base64 import b64encode
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import increment as incr
from increment.dashboard.charts import Line
from increment.dashboard.markup import Html, h, joined
from increment.dashboard.text import Words
from increment.dashboard.views import Views

ARM_TONES = 5  # colours for arms; a sixth takes the first again, with a broken line


class Section(NamedTuple):
    """A part of the page with a heading and a link to it."""

    title: str
    inside: Html


@dataclass(frozen=True, slots=True)
class Page:
    """What a section draws from."""

    views: Views
    words: Words
    about: Mapping[str, str]  # what the user says of the experiment
    parts: Sequence[str]  # the names of the sections it shows

    @property
    def first(self) -> incr.Result:
        return self.views.results[0]

    @property
    def several_arms(self) -> bool:
        return len(self.arms) > 2

    @property
    def arms(self) -> dict[str, str]:
        """Each arm and the class that colours it, control first."""
        rows = [row for one in self.views.results for row in one.rows]
        treated = dict.fromkeys(row.arm for row in rows)
        tones = {
            arm: f"arm{n % ARM_TONES + 1}{' again' if n >= ARM_TONES else ''}"
            for n, arm in enumerate(treated)
        }
        return dict.fromkeys((row.control_arm for row in rows[:1]), "control") | tones


def straddled(sizes: object) -> bool:
    """Whether a cluster may be in both arms, as nobody assigned it: such counts have no sum."""
    return sizes.clusters and sizes.reason == "observational"


def misfit(sizes: object) -> str:
    """What to do about arm sizes that do not fit, and when they did not if the totals now do."""
    if sizes.reason == "triggered":
        means = "The arms of the users the trigger picked do not fit the planned shares."
        return f"{means} {incr.explain('trigger_mismatch')}"
    when = f" They did not at one time: {sizes.plainest}." if sizes.then else ""
    return incr.explain("mismatch") + when


def plan_saved(views: Views, result: incr.Result) -> str:
    """When the plan was saved, as far as anything shows it."""
    saved = views.saved or result.provenance.get("plan_saved")
    return (
        f"{saved}; its file says so, which is no proof" if saved else "This page does not show it"
    )


def note(note: object) -> Html:
    """A caution, and what it is about."""
    where = [note.metric, note.segment and segment_name(note.segment), note.date, note.arm]
    about = ", ".join(str(one) for one in where if one is not None)
    return joined([h("strong", f"{about}: ") if about else None, f"{note.message}."])


def pick(label: object, key: str, value: object, *, on: bool = False) -> Html:
    """A button that chooses what the page shows; see `data-when` in the script."""
    given = {"type": "button", "data_set": f"{key}:{value}", "aria_pressed": str(on).lower()}
    return h("button", label, **given)


def segment_name(name: str | None) -> str:
    return {None: "All units", "__null__": "(missing)"}.get(name, name)


def legend(lines: Sequence[Line]) -> Html:
    keys = (h("span", line.name, class_=f"key {line.tone}") for line in lines)
    return h("p", *keys, class_="legend")


def download(result: incr.Result, name: str) -> Html:
    """A link that saves every column of a result, unrounded."""
    return csv_link(result.rows, name, result.columns("full"))


def csv_link(rows: Sequence[object], name: str, names: Sequence[str] | None = None) -> Html:
    names = names or [one.name for one in dataclasses.fields(rows[0])]
    held = io.StringIO()
    writer = csv.writer(held)
    writer.writerow(map(_safe, names))
    writer.writerows([_safe(getattr(row, name, None)) for name in names] for row in rows)
    data = b64encode(held.getvalue().encode()).decode()
    link = f"data:text/csv;charset=utf-8;base64,{data}"
    return h("p", h("a", "Save as CSV", href=link, download=f"{name}.csv"))


def _safe(value: object) -> object:
    """Text a spreadsheet would run as a formula, with an apostrophe before it."""
    risky = isinstance(value, str) and (value.lstrip()[:1] in {*"=+-@"} or value[:1] in {*"\t\r"})
    return f"'{value}" if risky else value
