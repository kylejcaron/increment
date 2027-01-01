"""The pages a user reads, the README and `docs/`: what they print, name and promise is so."""

import ast
import contextlib
import doctest
import inspect
import io
import re
import subprocess
import sys
from pathlib import Path
from typing import get_type_hints

import numpy as np
import polars as pl
import pytest
import yaml

import increment as incr
from increment import _units, errors
from increment.spec import KEYWORDS, Given

DOCS = Path(__file__).parents[1] / "docs"
API = DOCS / "api.md"
MOVING = DOCS / "moving.md"
README = DOCS.parent / "README.md"
QUICKSTART = DOCS / "guides/quickstart.md"
WAREHOUSE = DOCS / "guides/warehouse.md"
ALONE = [
    README,
    QUICKSTART,
    WAREHOUSE,
    API,
]  # their examples run as they stand, and need nothing before
PAGES = [README, API, *sorted((DOCS / "guides").glob("*.md")), MOVING]
READ = [
    README,
    *(page for page in sorted(DOCS.rglob("*.md")) if DOCS / "development" not in page.parents),
]
SITE = "https://getincrement.io/docs/"  # the website has the pages of `docs/` under this address
FENCED = re.compile(r"^```(\w+)\n(.*?)^```$", re.MULTILINE | re.DOTALL)
CODE = re.compile(r"`([^`\n]+)`")

every_page = pytest.mark.parametrize("page", PAGES, ids=lambda page: page.stem)
every_text = pytest.mark.parametrize(
    "page", READ, ids=lambda page: str(page.relative_to(DOCS.parent).with_suffix(""))
)


def examples(page: Path) -> list[tuple[str, str]]:
    """Each Python block with the text block right after it, or "" when none follows."""
    text = page.read_text(encoding="utf-8")
    blocks = [(found[1], found[2], found.span()) for found in FENCED.finditer(text)]
    if not blocks:
        return []
    found = []
    for (kind, code, (_, end)), (after, shown, (start, _)) in zip(
        blocks, [*blocks[1:], ("", "", (0, 0))], strict=True
    ):
        if kind == "python":
            answers = after == "text" and not text[end:start].strip()
            found.append((code, shown if answers else ""))
    return found


def printed(code: str, names: dict[str, object]) -> str:
    """What a Python prompt shows when the code is typed into it; a refusal ends the block."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        try:
            for statement in ast.parse(code).body:
                exec(compile(ast.Interactive([statement]), "<page>", "single"), names)
        except incr.IncrementError as refused:
            print(f"{type(refused).__name__}: {refused}")
    return out.getvalue()


@every_page
def test_examples_print_what_the_page_shows(page, tmp_path, monkeypatch):
    """In order, in one session; most guides start with the tables of `api.md`. `...` is left out."""
    monkeypatch.chdir(tmp_path)
    names: dict[str, object] = {}
    if page not in ALONE:
        printed(examples(API)[0][0], names)
    checker, wrong = doctest.OutputChecker(), []
    for code, shown in examples(page):
        got = printed(code, names)
        if not checker.check_output(shown, got, doctest.ELLIPSIS):
            asked = doctest.Example(code, shown)
            wrong.append(f"{code}\n{checker.output_difference(asked, got, doctest.REPORT_NDIFF)}")
    assert not wrong, "\n".join(wrong)


def test_a_type_checker_accepts_the_examples_and_finds_mistakes(tmp_path):
    """What a user's editor shows: nothing on the pages' code, and each of `MISTAKES`."""
    tables = examples(API)[0][0]
    refusal = re.compile(rf"^({'|'.join(n for n in incr.__all__ if n in vars(errors))}): ")
    for page in PAGES:
        code = [code for code, shown in examples(page) if not refusal.match(shown)]
        written = "\n".join(code if page in ALONE else [tables, *code])
        (tmp_path / f"page_{page.stem.replace('-', '_')}.py").write_text(written)
    (tmp_path / "accepted.py").write_text("\n".join([tables, *ACCEPTED]))
    (tmp_path / "mistakes.py").write_text("\n".join([tables, *MISTAKES]))
    # Inside a checkout, as under nox, `ty` would take its settings and files instead of these.
    (tmp_path / "ty.toml").write_text("[src]\nrespect-ignore-files = false\n")
    ty = [sys.executable, "-m", "ty", "check", "--output-format=concise", "--no-progress"]
    places = [
        f"--project={tmp_path}",
        f"--python={sys.prefix}",
        f"--extra-search-path={DOCS.parent}",
    ]
    ran = subprocess.run([*ty, *places], cwd=tmp_path, capture_output=True, text=True)
    found = re.findall(r"^(\S+\.py):(\d+):\d+: (.*)$", ran.stdout, re.MULTILINE)
    assert not [one for one in found if one[0] != "mistakes.py"], ran.stdout
    first = tables.count("\n") + 2
    seen = {int(line) - first for _, line, _ in found}
    assert seen == set(range(len(MISTAKES))), ran.stdout + ran.stderr


def test_the_keywords_a_type_checker_knows_are_those_of_a_spec():
    assert get_type_hints(Given).keys() == set(KEYWORDS)


ACCEPTED = [  # what the pages do not show, one line each
    "spec = incr.Spec(metrics=(incr.mean('revenue'),), arm='arm', control=True)",
    "spec = spec.replace(control=0, design=incr.Randomized(allocation={True: 1, False: 1}))",
    "incr.analyze(df, spec, sequential=None).to_frame().head()",
    "incr.analyze(df, spec, design=incr.Observational(adjust=['country'], method='aipw'))",
    "incr.Sequential(method='asymptotic', segments={'country': ['US', 'BR']})",
    "incr.mean('revenue', prior=incr.bayes.Mixture([0.5, 0.5], [0, 0], [0.1, 1]))",
    "incr.summarize(df, spec, by=['country'], unit='user_id').save('summary')",
    "incr.health.check(df, spec, by='country').to_frame().head()",
]
MISTAKES = [  # `ty` does not yet report an unknown keyword where a call takes those of a spec
    "incr.analyse(df)",
    "incr.switchback.Pared",
    "incr.mean('revenue', caps=3.0)",
    "incr.mean('revenue', prior='normal')",
    "incr.Spec(metrics=['revenue'])",
    "incr.Spec(metrics=[incr.mean('revenue')]).replace(arm=['arm'])",
    "incr.analyze(df, metrics=[incr.mean('revenue')], design='randomized')",
    "incr.summarize(df, metrics=['revenue'], arm='arm')",
    "incr.health.check(df, arm='arm', design='randomized')",
    "incr.analyze(df, metrics=[incr.mean('revenue')], confidence=0.9)",
]


def reached(name: str) -> object:
    """The value of a dotted name that starts at `incr`."""
    found: object = incr
    for part in name.split(".")[1:]:
        found = getattr(found, part)
    return found


@every_page
def test_names_and_keywords_in_the_text_exist(page):
    """The calls in sentences and tables are not run, so their names and keywords are looked up."""
    for code in CODE.findall(FENCED.sub("", page.read_text(encoding="utf-8"))):
        for name in re.findall(r"\bincr(?:\.[A-Za-z_]\w*)+", code):
            reached(name)
        with contextlib.suppress(SyntaxError):
            for call in (node for node in ast.walk(ast.parse(code)) if isinstance(node, ast.Call)):
                name = ast.unparse(call.func)
                if re.fullmatch(r"incr(\.\w+)+", name):
                    taken = {*inspect.signature(reached(name)).parameters}
                    taken |= set(KEYWORDS) if "given" in taken else set()  # those of a spec
                    assert {one.arg for one in call.keywords} <= taken, code


def test_every_moved_name_has_a_route():
    """Each row of `moving.md` names what a user writes now, or says it is not carried."""
    rows = [line.split("|")[1:-1] for line in MOVING.read_text(encoding="utf-8").splitlines()]
    moved = [[cell.strip() for cell in row] for row in rows if len(row) == 2 and row[0].strip()]
    assert moved
    for old, new in moved:
        if old != "0.1":
            assert new, old


def anchors(page: Path) -> set[str]:
    """The headings of a page, as GitHub and the website write them in an address."""
    titles = re.findall(
        r"^#+ (.*)$", FENCED.sub("", page.read_text(encoding="utf-8")), re.MULTILINE
    )
    return {re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-") for title in titles}


@every_text
def test_links_lead_somewhere(page):
    for target in re.findall(r"\]\(([^)\s]+)\)", page.read_text(encoding="utf-8")):
        name, _, anchor = target.partition("#")
        if name.startswith(SITE):
            name = name.removeprefix(SITE).strip("/") or "index"
            found = DOCS / f"{name}.md"
        elif "://" in name or name.endswith(".html"):  # `nox -s docs` writes the notebooks
            continue
        else:
            found = page.parent / name if name else page
        assert found.is_file(), target
        assert not anchor or anchor in anchors(found), target


def test_llms_txt_names_pages_that_exist():
    text = (DOCS / "llms.txt").read_text(encoding="utf-8")
    named = [name.strip("/") for name in re.findall(re.escape(SITE) + r"([^)]*)\)", text)]
    assert named
    assert [name for name in named if not (DOCS / f"{name}.md").is_file()] == []


def test_every_example_has_a_page_in_the_navigation():
    """The website and `nox -s docs` take the notebooks from there."""
    sections = yaml.safe_load((DOCS.parent / "mkdocs.yml").read_text(encoding="utf-8"))["nav"]
    listed = next(section["Examples"] for section in sections if "Examples" in section)
    pages = {Path(path).stem for entry in listed for path in entry.values()}
    assert pages == {book.stem for book in (DOCS.parent / "examples").glob("[!_]*.py")}


def public() -> dict[str, object]:
    """Every name a user can call, by its dotted name."""
    found = {f"incr.{name}": getattr(incr, name) for name in incr.__all__}
    for space in _units.NAMESPACES:
        area = getattr(incr, space)
        found |= {f"incr.{space}.{name}": getattr(area, name) for name in area.__all__}
    return found


@pytest.mark.parametrize("space", _units.NAMESPACES)
def test_an_area_shows_what_the_pages_name_and_what_that_returns(space):
    """In a notebook's completion, with none of the names that the file behind it imports."""
    area, text = getattr(incr, space), "\n".join(page.read_text("utf-8") for page in PAGES)
    named = set(re.findall(rf"\bincr\.{space}\.([A-Za-z]\w*)", text))
    calls = [getattr(area, name) for name in named if inspect.isfunction(getattr(area, name))]
    returned = {inspect.signature(call, eval_str=True).return_annotation for call in calls}
    returned = {one.__name__ for one in returned if one.__module__.startswith("increment.")}
    assert set(dir(area)) == set(area.__all__) == named | returned


NOTES = sorted((DOCS / "development/methods").glob("*.md"))
NOTES += [DOCS / f"{name}.md" for name in ("development/core", "development/later", "differences")]


@pytest.mark.parametrize("note", NOTES, ids=lambda note: note.parent.name + "/" + note.stem)
def test_the_files_a_note_names_exist(note):
    named = re.findall(r"`(increment/[\w/]+(?:\.py|/))", note.read_text(encoding="utf-8"))
    assert [name for name in named if not (DOCS.parent / name).exists()] == []


def test_every_public_call_is_on_a_page():
    text = "\n".join(page.read_text(encoding="utf-8") for page in PAGES)
    calls = {name for name, value in public().items() if inspect.isfunction(value)}
    assert not sorted(name for name in calls if name not in text)


@pytest.mark.parametrize("call", ["analyze", "mean", "ratio", "conversion", "retention"])
def test_every_keyword_of_the_main_calls_is_in_the_reference(call):
    text = API.read_text(encoding="utf-8")
    options = inspect.signature(getattr(incr, call)).parameters.values()
    keywords = [one.name for one in options if one.kind is one.KEYWORD_ONLY]
    assert not [name for name in keywords if f"`{name}`" not in text]


HALF = incr.Randomized(allocation={"control": 1, "treatment": 1})
INDEX = incr.surrogate.scored("y_180", outcome="y")
KINDS = {  # a column of "What combines": the metric of that kind
    "mean": lambda **given: incr.mean("y", **given),
    "ratio": lambda **given: incr.ratio("y", "w", **given),
    "conversion": lambda **given: incr.conversion("y", **given),
    "retention": lambda **given: incr.retention("y", (7, 14), **given),
    "quantile": lambda **given: incr.quantile("y", 0.9, **given),
    "custom": lambda **given: incr.custom("y", max, **given),
    "long_term": lambda **given: incr.long_term(INDEX, **given),
}
COMBINED = {  # a row, by how it begins: the options of the metric, and those of the call
    "`covariate=`": ({"covariate": "x"}, {}),
    '`role="primary"`': ({"role": "primary", "better": "lower"}, {}),
    '`role="guardrail"`': ({"role": "guardrail", "better": "lower", "margin_diff": 0.1}, {}),
    '`alternative="greater"`': ({}, {"alternative": "greater"}),
    "`cap=`": ({"cap": 3.0}, {}),
    "`days=`": ({"days": 7}, {}),
    "`prior=`": ({"prior": incr.bayes.Normal(0, 0.1)}, {}),
    "`by=`": ({}, {"by": "country"}),
    "`trend=`": ({}, {"trend": "daily", "date": "day", "exposed": "since", "unit": "user"}),
    "`Randomized(cluster=)`": ({}, {"design": incr.Randomized(cluster="store")}),
    '`Sequential(method="exact")`': (
        {},
        {"design": HALF, "sequential": incr.Sequential(method="exact")},
    ),
    '`Sequential(method="asymptotic")`': (
        {},
        {"design": HALF, "sequential": incr.Sequential(method="asymptotic", expected_units=600)},
    ),
    "`Encouragement(...)`": (
        {},
        {"design": incr.Encouragement(uptake="took", exclusion="nothing else")},
    ),
    "`Observational(...)`": ({}, {"design": incr.Observational(adjust=["age"])}),
    "`Interleaved(...)`": ({}, {"design": incr.Interleaved()}),
    "`Randomized(cluster=)` with looks": (
        {},
        {
            "design": incr.Randomized(cluster="store", allocation={"control": 1, "treatment": 1}),
            "sequential": incr.Sequential(method="asymptotic", expected_units=600),
        },
    ),
    "`prior=` with looks": (
        {"prior": incr.bayes.Normal(0, 0.1)},
        {"design": HALF, "sequential": incr.Sequential(method="asymptotic", expected_units=600)},
    ),
    "`covariate=` of several columns with looks": (
        {"covariate": ["x", "z"]},
        {"design": HALF, "sequential": incr.Sequential(method="asymptotic", expected_units=600)},
    ),
    '`margin_diff=` with `Sequential(method="exact")`': (
        {"role": "guardrail", "better": "lower", "margin_diff": 0.1},
        {"design": HALF, "sequential": incr.Sequential(method="exact")},
    ),
    "a switchback schedule": (
        {},
        {
            "design": incr.switchback.Schedule(
                incr.switchback.Coin(probability=0.5, shared=False, washout=0, observe=1),
                control="control",
            )
        },
    ),
}


def test_the_table_of_what_combines_is_what_a_spec_accepts():
    section = API.read_text(encoding="utf-8").split("## What combines", 1)[1].split("\n## ", 1)[0]
    lines = [line.strip("|").split("|") for line in section.splitlines() if line.startswith("|")]
    head, _, *rows = ([cell.strip() for cell in line] for line in lines)
    assert set(head[1:]) == KINDS.keys()
    assert len(rows) == len(COMBINED)
    for label, *cells in rows:
        names = [name for name in COMBINED if label.startswith(name)]
        of_metric, of_call = COMBINED[max(names, key=len)]
        for kind, said in zip(head[1:], cells, strict=True):
            try:
                incr.Spec(metrics=[KINDS[kind](**of_metric)], **of_call)
                found = "yes"
            except incr.Unsupported:
                found = "no"
            assert (label, kind, said) == (label, kind, found)


def test_heterogeneity_takes_no_result_with_looks():
    rng = np.random.default_rng(1)
    n = 400
    frame = pl.DataFrame(
        {
            "user": np.arange(n),
            "arm": rng.choice(["control", "treatment"], n),
            "y": rng.binomial(1, 0.3, n),
            "since": rng.integers(1, 6, n),
            "country": rng.choice(["us", "eu"], n),
        }
    )
    sequential = incr.Sequential(
        method="asymptotic", expected_units=600, segments={"country": ["us", "eu"]}
    )
    result = incr.analyze(
        frame,
        control="control",
        unit="user",
        arm="arm",
        exposed="since",
        by="country",
        metrics=[incr.conversion("y")],
        sequential=sequential,
        design=HALF,
    )
    for call in (incr.heterogeneity.test, incr.heterogeneity.rollout):
        with pytest.raises(incr.Unsupported) as refused:
            call(result)
        assert "without sequential=" in refused.value.route
