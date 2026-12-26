"""The pages a user reads, `API.md` and `guides/`: what they print, name and promise is so."""

import ast
import contextlib
import doctest
import inspect
import io
import re
from pathlib import Path

import incr
import pytest
from incr import _units
from incr.spec import KEYWORDS

PILOT = Path(__file__).parents[1]
API = PILOT / "API.md"
PAGES = [API, *sorted((PILOT / "guides").glob("*.md"))]
FENCED = re.compile(r"^```(\w+)\n(.*?)^```$", re.MULTILINE | re.DOTALL)
CODE = re.compile(r"`([^`\n]+)`")

# From Ibis, when it is loaded and when it reads.
pytestmark = pytest.mark.filterwarnings("ignore:fetch_arrow_table:DeprecationWarning")

every_page = pytest.mark.parametrize("page", PAGES, ids=lambda page: page.stem)


def examples(page: Path) -> list[tuple[str, str]]:
    """Each Python block with the text block right after it, or "" when none follows."""
    text = page.read_text(encoding="utf-8")
    blocks = [(found[1], found[2], found.span()) for found in FENCED.finditer(text)]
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
        except incr.IncrError as refused:
            print(f"{type(refused).__name__}: {refused}")
    return out.getvalue()


@every_page
def test_examples_print_what_the_page_shows(page, tmp_path, monkeypatch):
    """In order, in one session; a guide starts with the tables of `API.md`. `...` is left out."""
    monkeypatch.chdir(tmp_path)
    names: dict[str, object] = {}
    if page != API:
        printed(examples(API)[0][0], names)
    checker, wrong = doctest.OutputChecker(), []
    for code, shown in examples(page):
        got = printed(code, names)
        if not checker.check_output(shown, got, doctest.ELLIPSIS):
            asked = doctest.Example(code, shown)
            wrong.append(f"{code}\n{checker.output_difference(asked, got, doctest.REPORT_NDIFF)}")
    assert not wrong, "\n".join(wrong)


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


@every_page
def test_links_lead_somewhere(page):
    text = page.read_text(encoding="utf-8")
    titles = re.findall(r"^#+ (.*)$", FENCED.sub("", text), re.MULTILINE)
    anchors = {re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-") for title in titles}
    for target in re.findall(r"\]\(([^)]+)\)", text):
        if target.startswith("#"):
            assert target[1:] in anchors
        elif "://" not in target:
            assert (page.parent / target).is_file(), target


def public() -> dict[str, object]:
    """Every name a user can call, by its dotted name."""
    found = {f"incr.{name}": getattr(incr, name) for name in incr.__all__}
    for space in _units.NAMESPACES:
        module = getattr(incr, space)
        own = [name for name in vars(module) if name not in _units.FUNCTIONS and name[0] != "_"]
        names = getattr(module, "__all__", None) or [
            name for name in own if inspect.isfunction(getattr(module, name))
        ]
        for name in names:
            value = getattr(module, name)
            if getattr(value, "__module__", "").startswith(module.__name__):
                found[f"incr.{space}.{name}"] = value
    return found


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


HALF = incr.Randomized(allocation={"control": 1, "treatment": 1}, scheme="independent")
KINDS = {  # a column of "What combines": the metric of that kind
    "mean": lambda **given: incr.mean("y", **given),
    "ratio": lambda **given: incr.ratio("y", "w", **given),
    "conversion": lambda **given: incr.conversion("y", **given),
    "retention": lambda **given: incr.retention("y", (7, 14), **given),
    "quantile": lambda **given: incr.quantile("y", 0.9, **given),
    "custom": lambda **given: incr.custom("y", max, **given),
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
        of_metric, of_call = next(v for name, v in COMBINED.items() if label.startswith(name))
        for kind, said in zip(head[1:], cells, strict=True):
            try:
                incr.Spec(metrics=[KINDS[kind](**of_metric)], **of_call)
                found = "yes"
            except incr.Unsupported:
                found = "no"
            assert (label, kind, said) == (label, kind, found)
