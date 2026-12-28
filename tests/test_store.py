"""`incr.Store`: results kept under an experiment's name, in a folder or in a warehouse."""

import errno
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import ibis
import narwhals as nw
import polars as pl
import pytest

import increment as incr

from .warehouse_support import connect, new_schema


def no_links(*names):
    """What `os.link` does on a disk without hard links."""
    raise OSError(errno.ENOTSUP, "Operation not supported")


METRICS = [incr.mean("y", role="primary", better="higher"), incr.mean("z")]
EACH = pytest.mark.parametrize("kind", ["folder", "sqlite", "schema"])  # a schema of DuckDB
PLACES = {  # how a schema of a warehouse is named
    "schema": lambda con, name: name,
    "catalog and schema": lambda con, name: f"{con.current_catalog}.{name}",
}
EACH_AND_CLOUD = pytest.mark.parametrize(
    "kind", ["folder", "sqlite", *(pytest.param(kind, marks=pytest.mark.cloud) for kind in PLACES)]
)


def result(shift=0.0, **options):
    """Arms of four units whose means are 10 and 12 + shift."""
    y = [9.0, 11.0, 8.0, 12.0, 11.0 + shift, 13.0 + shift, 10.0 + shift, 14.0 + shift]
    table = pl.DataFrame(
        {"arm": ["a"] * 4 + ["b"] * 4, "y": y, "z": y[::-1], "place": [*"uvuv"] * 2}
    )
    return incr.analyze(table, **{"arm": "arm", "control": "a", "metrics": METRICS, **options})


@pytest.fixture
def place(kind, tmp_path):
    """A folder or a connection, and the schema there."""
    if kind == "folder":
        yield tmp_path / "deep" / "results", None
        return
    con = ibis.sqlite.connect() if kind == "sqlite" else connect()
    yield con, PLACES[kind](con, new_schema(con)) if kind in PLACES else None
    con.disconnect()


@pytest.fixture
def store(place):
    return incr.Store(place[0], schema=place[1])


@EACH
def test_a_result_comes_back_by_name_as_the_last_and_as_the_last_before_a_moment(store):
    first, second, third = result(0.0), result(1.0), result(2.0)
    began = datetime.now(UTC)
    assert store.save(first, "checkout", run="one") == "one"
    generated = store.save(second, "checkout")
    store.save(third, "checkout", run="three")
    store.save(first, "promo", run="one")
    assert store.load("checkout") == third and store.load("promo") == first
    back = store.load("checkout", run=generated)
    assert back == second and back.provenance == second.provenance

    listed = store.runs("checkout", backend="polars")
    assert listed["run"].to_list() == ["one", generated, "three"]
    when = listed["saved"].to_list()
    assert began <= when[0] <= when[2] <= datetime.now(UTC)
    assert store.load("checkout", before=when[2]) == second
    tokyo = timezone(timedelta(hours=9))
    assert store.load("checkout", before=when[2].astimezone(tokyo)) == second
    assert store.load("checkout", before=(when[1].replace(tzinfo=None)).isoformat()) == first
    tomorrow = datetime.now(UTC).date() + timedelta(days=1)
    assert store.load("checkout", before=tomorrow) == third
    assert store.load("checkout", before=tomorrow.isoformat()) == third


@EACH_AND_CLOUD
def test_the_runs_say_what_was_concluded_and_what_was_decided_by_whom(store):
    empty = store.runs(backend="polars")
    kept = result()
    store.save(kept, "checkout", run="look")
    store.save(kept, "checkout", run="final", decided="shipped", decided_by="kyle")
    store.save(kept, "promo", run="look")
    listed = store.runs(backend="polars")
    assert len(empty) == 0 and empty.schema == listed.schema
    assert listed["experiment"].to_list() == ["checkout", "checkout", "promo"]
    assert set(listed["verdict"]) == {kept.decision.verdict}
    assert set(listed["reasons"]) == {", ".join(kept.decision.reasons)}
    assert listed["decided"].to_list() == [None, "shipped", None]
    assert listed["decided_by"].to_list() == [None, "kyle", None]
    assert len(store.runs("another")) == 0


@EACH
def test_history_is_one_row_of_every_run_that_has_it(store):
    for at in range(3):
        store.save(result(float(at)), "checkout", run=f"day {at}")
    store.save(result(9.0, metrics=METRICS[1:]), "checkout", run="z only")
    store.save(result(9.0), "promo")
    seen = store.history("checkout", metric="y")
    assert isinstance(seen, pl.DataFrame)  # the library the data came in
    assert seen["run"].to_list() == ["day 0", "day 1", "day 2"]
    assert seen["effect"].to_list() == pytest.approx([0.2, 0.3, 0.4])  # 12, 13 and 14 over 10
    assert seen.columns[:4] == ["run", "saved", "metric", "arm"] and len(seen.columns) == 12
    assert seen["saved"].is_sorted() and seen["saved"].dtype == pl.Datetime("us", "UTC")
    full = store.history("checkout", metric="y", arm="b", detail="full")
    assert full["treatment"].to_list() == pytest.approx([12.0, 13.0, 14.0])
    assert {"log_lift_se", "df", "p_value"} <= set(full.columns)
    assert len(store.history("checkout")) == 7


@pytest.mark.parametrize("kind", ["folder"])
def test_history_shows_how_many_visitors_each_run_had(store):
    store.save(result(), "checkout", run="small")
    big = pl.DataFrame(
        {
            "arm": ["a"] * 12 + ["b"] * 12,
            "y": [9.0, 11.0, 8.0, 12.0] * 3 + [11.0, 13.0, 10.0, 14.0] * 3,
        }
    )
    store.save(
        incr.analyze(big, arm="arm", control="a", metrics=METRICS[:1]), "checkout", run="big"
    )
    seen = store.history("checkout", metric="y", arm="b")
    assert seen["run"].to_list() == ["small", "big"]
    assert seen["n_control"].to_list() == [4, 12]
    assert seen["n_treatment"].to_list() == [4, 12]


@pytest.mark.parametrize("kind", ["folder"])
@pytest.mark.parametrize("backend", ["polars", "pandas", "pyarrow"])
def test_every_dataframe_library_gives_the_same_history(store, backend):
    store.save(result(by="place"), "checkout", run="one")
    store.save(result(1.0, by="place"), "checkout", run="two")
    found = nw.from_native(store.history("checkout", metric="y", segment="v", backend=backend))
    assert found["run"].to_list() == ["one", "two"]
    assert found["effect"].to_list() == pytest.approx([13.5 / 11.5 - 1, 14.5 / 11.5 - 1])
    assert nw.from_native(store.runs(backend=backend))["saved"].is_sorted()


@EACH
def test_a_name_that_is_taken_is_refused_and_the_kept_run_stays(store):
    first = result()
    store.save(first, "checkout", run="one")
    with pytest.raises(incr.InvalidArgument) as raised:
        store.save(result(5.0), "checkout", run="one")
    assert raised.value.code == "duplicate_run" and "run=" in raised.value.route
    assert store.load("checkout") == first and len(store.runs()) == 1


@pytest.mark.parametrize("links", [True, False])
def test_of_people_saving_a_name_at_the_same_moment_one_succeeds(tmp_path, monkeypatch, links):
    if not links:
        monkeypatch.setattr("increment.store.link", no_links)
    results = [result(float(at)) for at in range(8)]

    def save(kept):
        try:
            return incr.Store(tmp_path).save(kept, "checkout", run="one") and kept
        except incr.InvalidArgument as refused:
            return refused.code

    with ThreadPoolExecutor(8) as pool:
        outcomes = list(pool.map(save, results))
    assert outcomes.count("duplicate_run") == 7
    assert [incr.Store(tmp_path).load("checkout")] == [o for o in outcomes if o != "duplicate_run"]
    assert len(list(tmp_path.iterdir())) == 1


@pytest.mark.parametrize("step", ["mkdir", "touch", "replace"])
def test_a_folder_that_cannot_be_written_is_refused_and_nothing_is_left(
    tmp_path, monkeypatch, step
):
    def full(*args, **options):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr("increment.store.link", no_links)
    with monkeypatch.context() as broken, pytest.raises(incr.InvalidArgument) as raised:
        broken.setattr(Path, step, full)
        incr.Store(tmp_path).save(result(), "checkout", run="one")
    assert raised.value.field == "place" and "No space" in raised.value.reason
    assert not list(tmp_path.iterdir())
    assert incr.Store(tmp_path).save(result(), "checkout", run="one") == "one"


def test_a_save_interrupted_on_a_disk_without_links_hides_nothing(tmp_path, monkeypatch):
    store = incr.Store(tmp_path)
    store.save(result(), "checkout", run="one")

    def interrupted(*args, **options):
        raise KeyboardInterrupt

    monkeypatch.setattr("increment.store.link", no_links)
    with monkeypatch.context() as stopped, pytest.raises(KeyboardInterrupt):
        stopped.setattr(Path, "replace", interrupted)
        store.save(result(0.5), "checkout", run="two")
    assert (tmp_path / "checkout@two.json").read_bytes() == b""
    assert store.runs("checkout", backend="polars")["run"].to_list() == ["one"]
    assert store.load("checkout") == result()
    assert len(store.history("checkout", metric="y", arm="b")) == 1
    with pytest.raises(incr.InvalidArgument) as raised:
        store.save(result(), "checkout", run="two")
    assert raised.value.code == "duplicate_run" and "checkout@two.json" in raised.value.route


def test_two_saves_at_one_tick_of_the_clock_get_two_names(tmp_path, monkeypatch):
    class Stopped(datetime):
        @classmethod
        def now(cls, zone):
            return OFF

    monkeypatch.setattr("increment.store.datetime", Stopped)
    store = incr.Store(tmp_path)
    assert store.save(result(), "checkout") != store.save(result(), "checkout")


@pytest.mark.parametrize(
    ("kind", "name"),
    [("folder", None), ("folder", 7), ("folder", " "), ("folder", "\ud800"), ("sqlite", "\ud800")],
)
def test_a_name_that_is_no_text_is_refused_and_never_read_as_all_of_them(store, name):
    kept = result()
    store.save(kept, "checkout", run="one")
    calls = {
        "experiment": [store.load, store.history, lambda name: store.save(kept, name)],
        "run": [lambda name: store.load("checkout", run=name)],
    }
    calls["run"].append(lambda name: store.save(kept, "checkout", run=name))
    if name is None:  # left out: the last run, a name made here, and every experiment
        calls["run"] = []
    else:
        calls["experiment"].append(store.runs)
    for field, asked in calls.items():
        for call in asked:
            with pytest.raises(incr.InvalidArgument) as raised:
                call(name)
            assert (raised.value.code, raised.value.field) == ("invalid_option", field)
            str(raised.value).encode()
    assert len(store.runs()) == 1


@pytest.mark.integration
@pytest.mark.parametrize("created", [True, False])
def test_a_table_that_cannot_be_made_is_a_name_taken_only_if_it_is_there(created):
    class Other:
        """A connection on which another writer comes first, or that fails."""

        con = connect()

        def __getattr__(self, name):
            return getattr(self.con, name)

        def create_table(self, name, **options):
            if created:
                self.con.create_table(name, **options)
            raise RuntimeError("no table")

    with pytest.raises(incr.InvalidArgument if created else RuntimeError):
        incr.Store(Other()).save(result(), "checkout", run="one")


@EACH
def test_any_text_is_a_name(store):
    names = ["a/b", "../up", "a@b", "läuf 1", "50%", "Q1: über", ".hidden", "con.table"]
    for at, name in enumerate(names):
        store.save(result(float(at)), name, run=name)
    assert store.runs(backend="polars")["experiment"].to_list() == names
    for at, name in enumerate(names):
        assert store.load(name, run=name) == result(float(at))


@EACH
def test_names_that_differ_in_case_alone_are_two_names(store):
    names = ["Checkout", "checkout", "CHECKOUT"]
    for at, name in enumerate(names):
        store.save(result(float(at)), name, run="r1")
        store.save(result(float(at) + 5), name, run="R1")
    for at, name in enumerate(names):
        assert store.load(name, run="r1") == result(float(at))
        assert store.load(name) == store.load(name, run="R1") == result(float(at) + 5)
        assert len(store.runs(name)) == 2


def test_no_two_file_names_are_one_to_a_file_system_that_folds_case(tmp_path):
    names = ["Ab", "aB", "%41b", "%61b", "Ä", "ä", "A\u0308", "a\u0308", "K", "\u212a", "ß", "ss"]
    for name in names:
        incr.Store(tmp_path).save(result(), name, run="r")
    files = {unicodedata.normalize("NFKC", one.name).casefold() for one in tmp_path.iterdir()}
    assert len(files) == len(names)


@pytest.mark.parametrize("name", ["promo@one.json", "checkout@two.json"])
def test_a_file_under_another_name_is_refused(tmp_path, name):
    store = incr.Store(tmp_path)
    store.save(result(), "checkout", run="one")
    (tmp_path / "checkout@one.json").rename(tmp_path / name)
    with pytest.raises(incr.InvalidData) as raised:
        store.runs()
    assert raised.value.code == "unreadable" and "checkout@one.json" in raised.value.route


def test_a_file_of_a_store_is_a_saved_result_and_other_files_are_let_be(tmp_path):
    store, kept = incr.Store(str(tmp_path)), result()
    store.save(kept, "checkout", run="one")
    assert incr.load(tmp_path / "checkout@one.json") == kept
    (tmp_path / "notes.txt").write_text("not a run")
    kept.save(tmp_path / "mine.json")
    assert len(store.runs()) == 1 and store.load("checkout") == kept


@pytest.mark.parametrize("kind", ["sqlite", "schema"])
def test_runs_of_0_1_in_a_warehouse_are_told_until_there_is_one_of_this_release(place, store):
    con, schema = place
    old = pl.DataFrame({"payload": [b""]}).to_arrow()
    con.create_table("increment_run_" + "7de9fbc" * 7, old, database=schema)
    for read in (store.runs, lambda: store.load("checkout")):
        with pytest.raises(incr.StaleArtifact) as raised:
            read()
        assert 'pip install "increment<0.2"' in raised.value.route
    store.save(result(), "checkout")
    assert len(store.runs()) == 1


def test_a_look_continues_from_the_last_one_kept(tmp_path):
    n = 400
    users = pl.DataFrame({"id": range(n), "arm": [*"ab"] * (n // 2), "at": range(n)})
    users = users.with_columns(done=(pl.col("id") * 7 % 10 < 3 + 3 * (pl.col("arm") == "b")))
    spec = incr.Spec(
        arm="arm",
        control="a",
        unit="id",
        exposed="at",
        design=incr.Randomized(allocation={"a": 0.5, "b": 0.5}, scheme="independent"),
        metrics=[incr.conversion("done", role="primary", better="higher")],
        sequential=incr.Sequential(method="exact"),
    )
    store = incr.Store(tmp_path)
    store.save(incr.analyze(users.head(200), spec), "checkout")
    second = incr.analyze(users, previous=store.load("checkout"))
    store.save(second, "checkout")
    assert store.load("checkout") == second
    assert len(store.history("checkout", metric="done")) == 2


@pytest.mark.parametrize("damage", ["not json", "another release", "broken stamp"])
def test_a_damaged_run_is_refused_by_name_and_the_others_still_open(tmp_path, damage):
    store, kept = incr.Store(tmp_path), result()
    store.save(kept, "checkout", run="good")
    store.save(kept, "checkout", run="bad")
    path = tmp_path / "checkout@bad.json"
    if damage == "not json":
        path.write_bytes(b"\xff{")
    elif damage == "another release":
        path.write_text(path.read_text().replace('"format": 1', '"format": 0'))
    else:
        path.write_text(path.read_text().replace('"saved": "2', '"saved": "x'))
    error = incr.StaleArtifact if damage == "another release" else incr.InvalidData
    for read in (store.runs, lambda: store.load("checkout"), lambda: store.history("checkout")):
        with pytest.raises(error) as raised:
            read()
        assert raised.value.route
    assert store.load("checkout", run="good") == kept


POSTGRES = SimpleNamespace(name="postgres", create_table=print)  # it is not reached
OFF = datetime(2020, 1, 1, tzinfo=UTC)


@pytest.mark.parametrize(
    ("call", "code", "field"),
    [
        (lambda s: s.save("text", "x"), "invalid_option", "result"),
        (lambda s: s.save(result(), " "), "invalid_option", "experiment"),
        (lambda s: s.save(result(), "x", run=""), "invalid_option", "run"),
        (lambda s: s.save(result(), "x", run="r" * 300), "out_of_range", "run"),
        (lambda s: s.save(result(), "x", decided_by="kyle"), "missing_option", "decided"),
        (lambda s: s.load("chekout"), "unknown_run", "experiment"),
        (lambda s: s.load("checkout", run="two"), "unknown_run", "run"),
        (lambda s: s.load("checkout", before=OFF), "unknown_run", "before"),
        (lambda s: s.load("checkout", before=date(2020, 1, 1)), "unknown_run", "before"),
        (lambda s: s.load("checkout", before="soon"), "invalid_option", "before"),
        (lambda s: s.load("checkout", run="one", before=OFF), "conflicting_option", "before"),
        (lambda s: s.history("chekout"), "unknown_run", "experiment"),
        (lambda s: s.history("checkout", metric="q"), "unknown_metric", "metric"),
        (lambda s: s.history("checkout", metric="y", arm="c"), "invalid_option", "arm"),
        (lambda s: incr.Store(7), "invalid_option", "place"),
        (lambda s: incr.Store(__file__).save(result(), "x"), "invalid_option", "place"),
        (lambda s: incr.Store("x", schema="y"), "conflicting_option", "schema"),
        (lambda s: incr.Store(POSTGRES, schema="s" * 64), "out_of_range", "schema"),
        (
            lambda s: incr.Store(connect(), schema="none").save(result(), "x"),
            "invalid_option",
            "schema",
        ),
    ],
)
def test_what_cannot_be_done_is_refused_with_the_way_out(tmp_path, call, code, field):
    store = incr.Store(tmp_path)
    store.save(result(), "checkout", run="one")
    with pytest.raises(incr.IncrementError) as raised:
        call(store)
    assert (raised.value.code, raised.value.field) == (code, field) and raised.value.route
    assert len(store.runs()) == 1


def test_a_result_a_file_cannot_hold_leaves_nothing_behind(tmp_path):
    own = result(metrics=[incr.custom("y", lambda t, c: {"estimate": t.mean() - c.mean()})])
    with pytest.raises(incr.Unsupported):
        incr.Store(tmp_path).save(own, "checkout")
    assert not list(tmp_path.iterdir())


@EACH
@pytest.mark.parametrize("backend", ["polars", "pandas", "pyarrow"])
def test_history_of_runs_with_calendar_dates_and_with_day_numbers_shows_them_as_text(
    store, backend
):
    def by(day):
        rows = tuple(replace(row, date=day) for row in result().rows)
        return replace(result(), rows=rows)

    store.save(by(date(2025, 3, 1)), "checkout", run="calendar")
    store.save(by(1), "checkout", run="numbered")
    seen = nw.from_native(
        store.history("checkout", metric="y", arm="b", detail="full", backend=backend)
    )
    assert seen["run"].to_list() == ["calendar", "numbered"]
    assert seen["date"].to_list() == ["2025-03-01", "1"]
