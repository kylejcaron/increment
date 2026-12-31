"""What every section draws from: the page, its arm colours, and the helpers the sections share."""

import csv
import dataclasses
import io
from base64 import b64encode
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import increment as incr
from increment.dashboard.markup import Html, h, joined, listed
from increment.dashboard.text import Words
from increment.dashboard.views import Views

# The control's colour, then one per arm in order; a ninth arm takes the first colour again.
CONTROL = "#8170b1"
ARMS = ("#3776b9", "#17897c", "#c2415d", "#bd6a14", "#6f8f1e", "#b0479a", "#2f8f5b", "#a88412")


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
    def arms(self) -> dict[str, str]:
        """Each arm and its colour, control first."""
        rows = [row for one in self.views.results for row in one.rows]
        treated = dict.fromkeys(row.arm for row in rows)
        colours = {arm: ARMS[n % len(ARMS)] for n, arm in enumerate(treated)}
        return dict.fromkeys((row.control_arm for row in rows[:1]), CONTROL) | colours


def lacking(page: Page) -> Html | None:
    """The views that were refused, each with its reason and the way to it."""
    return listed(
        joined([h("strong", f"{'; '.join(one.views)}: "), f"{one.why}. ", h("code", one.route)])
        for one in page.views.missing
    )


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


def note(note: object) -> Html:
    """A caution, and what it is about."""
    where = [note.metric, note.segment and segment_name(note.segment), note.date, note.arm]
    about = ", ".join(str(one) for one in where if one is not None)
    return joined([h("strong", f"{about}: ") if about else None, f"{note.message}."])


def pick(label: object, key: str, value: object, *, on: bool = False) -> Html:
    """A button that chooses what the page shows; see `data-when` in the script."""
    given = {"type": "button", "data_set": f"{key}:{value}", "aria_pressed": str(on).lower()}
    return h("button", label, **given)


def choice(
    key: str, options: Mapping[object, str], on: object, *before: object, class_="segmented"
) -> Html:
    """The buttons for the values of a key, the one that is `on` pressed."""
    buttons = (pick(label, key, value, on=value == on) for value, label in options.items())
    return h("div", *before, *buttons, class_=class_)


def jump(
    page: Page, tab: str, label: str, class_: str, view: str | None = None, fold: str | None = None
) -> Html:
    """A control that opens a tab, and a view or fold in it, where the page has it; text otherwise."""
    if tab not in page.parts:
        return h("span", label, class_=class_)
    target = f"tab:{tab}" + (f" view:{view}" if view else "")
    return h("button", label, type="button", class_=class_, data_set=target, data_open=fold)


def segment_name(name: str | None) -> str:
    return {None: "All units", "__null__": "(missing)"}.get(name, name)


def csv_link(rows: Sequence[object], name: str, names: Sequence[str] | None = None) -> Html:
    """A link that saves these columns of the rows, or all, unrounded."""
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
