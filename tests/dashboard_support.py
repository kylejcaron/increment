"""The data and the reading of the dashboard tests: tables, specs and what a reader sees."""

import csv
import io
import re
from base64 import b64decode
from datetime import date, timedelta
from html.parser import HTMLParser

import polars as pl

import increment as incr

from .warehouse_support import connect

HALVES = incr.Randomized(allocation={"old": 0.5, "new": 0.5}, scheme="independent")
START = date(2025, 3, 1)
N = 400
VOID = {"br", "circle", "input", "line", "meta", "path", "wbr"}


def table(*, new: float = 1.1, refunds: int = 10, lost: str = "") -> pl.DataFrame:
    """200 units an arm: spend averages 10 under the old way and ten times `new` under the new."""
    spend = [(9.0, 11.0)[at % 2] * (new if at % 4 > 1 else 1.0) for at in range(N)]
    frame = pl.DataFrame(
        {
            "id": range(N),
            "arm": ["old", "old", "new", "new"] * (N // 4),
            "spend": spend,
            "refunded": [at // 4 < (refunds if at % 4 > 1 else 10) // 2 for at in range(N)],
            "country": [("us", "eu")[at // 4 % 2] for at in range(N)],
            "at": [START + timedelta(days=at // 100) for at in range(N)],
        }
    )
    return frame.filter(~((pl.col("country") == lost) & (pl.col("arm") == "new")))


def spec(**changes: object) -> incr.Spec:
    given = {
        "arm": "arm",
        "control": "old",
        "unit": "id",
        "exposed": "at",
        "design": HALVES,
        "metrics": [
            incr.mean("spend", role="primary", better="higher"),
            incr.conversion("refunded", role="guardrail", better="lower", margin_diff=0.08),
        ],
    }
    return incr.Spec(**given | changes)


def panel(days: int = 5) -> tuple[pl.DataFrame, incr.Spec]:
    """A row per unit and day, spend every day; the new arm enters two days after the old.

    After five days the old arm has spent 50 a unit and the new one 33.
    """
    frame = table().with_columns(
        at=pl.when(pl.col("arm") == "new").then(START + timedelta(days=2)).otherwise(START)
    )
    frame = frame.join(
        pl.DataFrame({"day": [START + timedelta(days=n) for n in range(days)]}), how="cross"
    )
    return frame, spec(date="day", metrics=[incr.mean("spend", role="primary", better="higher")])


def moved_table(arms: tuple[str, ...] = ("new", "dear")) -> pl.DataFrame:
    """The arms beside the old one, in each of which half took up."""
    old = table().filter(pl.col("arm") == "old")
    new = table(new=0.9).filter(pl.col("arm") == "new")
    others = [
        new.with_columns(arm=pl.lit(arm), id=pl.col("id") + N * at) for at, arm in enumerate(arms)
    ]
    return pl.concat([old, *others]).with_columns(
        took=(pl.col("arm") != "old") & (pl.col("id") % 8 < 4)
    )


def logged(users: pl.DataFrame, **given: object) -> incr.Exposures:
    """The units of a table as an exposure log, their spend as events an hour later."""
    con = connect()
    users = users.with_columns(at=pl.col("at").cast(pl.Datetime))
    con.create_table("users", users.to_arrow())
    orders = users.select("id", pl.col("at") + timedelta(hours=1), amount="spend")
    last = pl.lit(START + timedelta(days=5)).cast(pl.Datetime)  # someone else's, on the last day
    other = orders.head(1).with_columns(id=pl.lit(-1, orders["id"].dtype), at=last)
    con.create_table("orders", pl.concat([orders, other]).to_arrow())
    events = incr.measure.Events(con.table("orders"), time="at")
    return incr.Exposures(
        con.table("users"),
        unit="id",
        arm="arm",
        exposed="at",
        start=START,
        end=START + timedelta(days=3),
        observed_through=START + timedelta(days=5),
        measures={
            "spend": incr.measure.total(events, "amount", days=2),
            "back": incr.measure.occurred(events, band=1),
        },
        **given,
    )


class Reader(HTMLParser):
    """What a reader sees: the text of the header and of each tab, without any hidden block.

    The page holds every tab; a tab the reader has not opened is `hidden`, so its text is left out.
    """

    def __init__(self, page: str) -> None:
        super().__init__()
        self.page = page
        self.said: dict[str, str] = {}  # what a reader sees
        self.held: dict[str, str] = {}  # all of it, the hidden blocks too
        self.links: list[dict] = []
        self.tags: list[tuple[str, dict]] = []
        self.open: list[tuple[str, bool]] = []  # (tag, hidden) for every tag not yet closed
        self.section, self.skipped = "header", False
        self.feed(page)

    def handle_starttag(self, tag: str, attrs: list) -> None:
        given = dict(attrs)
        self.tags.append((tag, given))
        if tag == "a":
            self.links.append(given)
        if tag == "div" and given.get("role") == "tabpanel":
            self.section = given["id"].removeprefix("view-")
        if tag == "aside":
            self.section = "panel"
        if tag in ("style", "script"):
            self.skipped = True
        if tag not in VOID:
            self.open.append((tag, "hidden" in given))

    def handle_endtag(self, tag: str) -> None:
        if tag in ("style", "script"):
            self.skipped = False
        if tag not in VOID:
            while self.open and self.open.pop()[0] != tag:
                pass

    def handle_data(self, data: str) -> None:
        if self.skipped:
            return
        self.held[self.section] = _spaced(self.held.get(self.section, "") + " " + data)
        if not any(hidden for _, hidden in self.open):
            self.said[self.section] = _spaced(self.said.get(self.section, "") + " " + data)

    def table(self, name: str) -> list[dict]:
        """The rows of a table the page offers to save."""
        link = next(link for link in self.links if link.get("download") == f"{name}.csv")
        data = b64decode(link["href"].partition("base64,")[2]).decode()
        return list(csv.DictReader(io.StringIO(data)))


def _spaced(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def read(data: object, plan: incr.Spec | None = None, **options: object) -> Reader:
    return Reader(incr.dashboard.html(data, plan, **options))
