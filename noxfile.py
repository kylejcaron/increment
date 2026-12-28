"""Checks that need an environment of their own; the others are in the Makefile."""

from pathlib import Path
from tempfile import TemporaryDirectory

import nox

nox.options.default_venv_backend = "uv"
nox.options.reuse_existing_virtualenvs = True

ROOT = Path(__file__).resolve().parent
# DuckDB has no wheel for 3.15 yet, so no session here asks for that version.
PYTHONS = ["3.12", "3.13", "3.14"]


def _sync(session: nox.Session, *groups: str) -> None:
    """The locked versions of `dev`, the extra `demo` and the named groups."""
    chosen = [f"--group={group}" for group in ("dev", *groups)]
    session.run_install(
        *("uv", "sync", "--locked", f"--python={session.python}", "--extra=demo", *chosen),
        env={"UV_PROJECT_ENVIRONMENT": session.virtualenv.location},
    )


def _lowest(session: nox.Session, *extras: str) -> str:
    """A file with the lowest versions that `pyproject.toml` allows for this Python."""
    # Not in `create_tmp()`: that moves the temporary folders of the tests into the checkout, whose
    # settings `ty` would then read.
    file = str(Path(session.virtualenv.location).resolve() / "lowest.txt")
    session.run_install(
        *("uv", "pip", "compile", "--quiet", "--no-sources", "pyproject.toml"),
        "--resolution=lowest-direct",
        *(f"--python-version={session.python}", f"--output-file={file}"),
        *(f"--extra={extra}" for extra in extras),
    )
    return file


@nox.session(python=PYTHONS)
def tests_floor(session: nox.Session) -> None:
    """Run the tests with the lowest versions allowed; arguments go to pytest."""
    _sync(session)
    session.install("-r", _lowest(session, "demo"))
    session.run("pytest", "-q", "-n", "auto", *session.posargs)


@nox.session(python=PYTHONS, reuse_venv=False)
def tests_core_floor(session: nox.Session) -> None:
    """Use the built wheel without extras, with the lowest versions allowed."""
    _smoke(session, "", "-r", _lowest(session))


@nox.session(python="3.12", reuse_venv=False)
def wheel_smoke(session: nox.Session) -> None:
    """Use the built wheel without extras; arguments go to `scripts/wheel_smoke.py`."""
    _smoke(session, "")


@nox.session(python="3.12", reuse_venv=False)
def wheel_smoke_demo(session: nox.Session) -> None:
    """Use the built wheel with the extra `demo`: a warehouse and a definitions file."""
    _smoke(session, "[demo]", flags=("--warehouse",))


def _smoke(session: nox.Session, extra: str, *installed: str, flags: tuple[str, ...] = ()) -> None:
    """Install the one wheel in `dist/` and use it from outside the checkout."""
    wheels = list((ROOT / "dist").glob("increment-*.whl"))
    if len(wheels) != 1:
        session.error(f"dist/ must hold one wheel and has {len(wheels)}: clear it and `uv build`")
    session.install(f"{wheels[0]}{extra}", "polars", *installed)
    with TemporaryDirectory(prefix="increment-wheel-smoke-") as outside, session.chdir(outside):
        session.run("python", str(ROOT / "scripts/wheel_smoke.py"), *flags, *session.posargs)


def _export_notebooks(session: nox.Session, folder: Path) -> None:
    """Run every notebook and write it as a page; one failing cell ends the session."""
    for notebook in sorted(Path("examples").glob("[!_]*.py")):
        page = str(folder / f"{notebook.stem}.html")
        session.run("marimo", "export", "html", str(notebook), "-o", page, "-f")


@nox.session(python="3.12")
def examples(session: nox.Session) -> None:
    """Run every notebook."""
    _sync(session)
    _export_notebooks(session, Path(session.create_tmp()))


@nox.session(python="3.12")
def docs(session: nox.Session) -> None:
    """Run every notebook and build the pages; a warning, such as a dead link, is an error."""
    _sync(session, "docs")
    _export_notebooks(session, Path("docs/examples"))
    session.run("mkdocs", "build", "--strict")
