"""What the test files share: one thread per process, the tier of a test, and the dataframe libraries."""

import os
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

for name in ("GIT_DIR", "GIT_COMMON_DIR", "GIT_INDEX_FILE", "GIT_PREFIX", "GIT_WORK_TREE"):
    os.environ.pop(name, None)  # a git hook sets them, and a test's own repository is another one

for limit in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "POLARS_MAX_THREADS",
):  # set before NumPy or Polars loads: pytest-xdist supplies the parallelism
    os.environ.setdefault(limit, "1")

import polars as pl  # noqa: E402
import pytest  # noqa: E402

from increment.cells import Test  # noqa: E402

Test.__test__ = False  # a level and a side, and no test of pytest's

# After an install without extras what runs are the tests of dataframes. That is so where DuckDB has no
# wheel yet, and it shows that no such analysis needs a package that a bare install does not bring.
HAS_WAREHOUSE = find_spec("ibis") is not None
NEEDS_EXTRAS = ("import ibis", "import yaml", "warehouse_support", "dashboard", "mark.tooling")
EVERY_UNIT = ("test_boundaries.py", "test_old_names.py")  # they also load `incr.warehouse`
collect_ignore = [
    file.name
    for file in ([] if HAS_WAREHOUSE else Path(__file__).parent.glob("test_*.py"))
    if file.name in EVERY_UNIT or any(word in file.read_text("utf-8") for word in NEEDS_EXTRAS)
]

# A test that is given a folder, a warehouse or its tables is an integration test, without a mark.
OUTSIDE = {"tmp_path", "tmp_path_factory", "con", "logs", "pilot", "stored", "store"}


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        if OUTSIDE & {*item.fixturenames}:
            item.add_marker(pytest.mark.integration)


def warehouse_support() -> object | None:
    return sys.modules.get(f"{__name__.rpartition('.')[0]}.warehouse_support")


def pytest_unconfigure() -> None:
    """Also after a failure or an interruption."""
    support = warehouse_support()
    if support is not None:
        support.drop_all()


@pytest.fixture(autouse=True)
def tier(request, monkeypatch):
    """Any other test that opens a warehouse or starts a process has to say so."""
    if not request.node.get_closest_marker("integration"):

        def refuse(*_, **__):
            pytest.fail("this test opens a warehouse or a process: mark it `integration`")

        if HAS_WAREHOUSE:
            monkeypatch.setattr("duckdb.connect", refuse)
        monkeypatch.setattr(subprocess.Popen, "__init__", refuse)
    support = warehouse_support()
    before = support.opened() if support else 0  # those of wider fixtures are open by now
    yield
    if support:
        support.close_since(before)


def as_pandas(table: pl.DataFrame) -> object:
    """A pandas table; a boolean column with gaps needs pandas' own type for it."""
    gaps = [one.name for one in table if one.dtype == pl.Boolean and one.null_count()]
    return table.to_pandas().astype(dict.fromkeys(gaps, "boolean"))


LIBRARIES = {
    "polars": lambda table: table,
    "pandas": as_pandas,
    "pyarrow": pl.DataFrame.to_arrow,
}


@pytest.fixture(params=LIBRARIES)
def library(request: pytest.FixtureRequest):
    """Turns a polars table into the same table in one of the libraries."""
    return LIBRARIES[request.param]
