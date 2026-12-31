"""Refuse Python comments that run long, and words in comments and docstrings that no user needs.

A block of comments has at most four lines. Prose names neither the tools of our own process nor
other products for A/B tests. Without arguments the whole repository is read.
"""

from __future__ import annotations

import ast
import re
import sys
import tokenize
from collections.abc import Iterator
from itertools import groupby
from pathlib import Path

LONGEST = 4
WORDS = re.compile(
    r"\b(?:kata|roborev|superpowers|TodoWrite|subagent"
    r"|eppo|statsig|optimizely|growthbook|launchdarkly|vwo|split\.io)\b",
    re.IGNORECASE,
)
FOLDERS = (
    "increment",
    "tests",
    "scripts",
    "integration",
    "docs",
    "examples",
    "validation",
    "noxfile.py",
)
DIRECTIVE = re.compile(r"#!|#.*coding[:=]|#\s*(?:noqa|type:|ruff:|fmt:)")


def audit(path: Path) -> Iterator[tuple[int, str]]:
    """Each line that breaks a rule, and which rule."""
    with tokenize.open(path) as file:
        source = file.read()
    tree = ast.parse(source, filename=str(path))
    comments = {
        token.start[0]: token.string
        for token in tokenize.generate_tokens(iter(source.splitlines(keepends=True)).__next__)
        if token.type == tokenize.COMMENT
    }
    lines = source.splitlines()
    alone = [
        line
        for line, text in comments.items()
        if lines[line - 1].lstrip().startswith("#") and not DIRECTIVE.match(text)
    ]
    for _, block in groupby(enumerate(alone), key=lambda one: one[1] - one[0]):
        first, *more = [line for _, line in block]
        if len(more) >= LONGEST:
            yield first, f"a comment of {len(more) + 1} lines; {LONGEST} are allowed"
    for line, text in comments.items():
        if word := WORDS.search(text):
            yield line, f"a comment says {word[0]!r}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            text = ast.get_docstring(node, clean=False) or ""
            for word in WORDS.finditer(text):
                line = node.body[0].lineno + text[: word.start()].count("\n")
                yield line, f"a docstring says {word[0]!r}"


def main(arguments: list[str]) -> int:
    roots = [Path(root) for root in arguments or FOLDERS]
    if missing := [str(root) for root in roots if not root.exists()]:
        print("not found, so not read:", *missing)
        return 1
    files = [file for root in roots for file in ([root] if root.is_file() else root.rglob("*.py"))]
    found = [f"{file}:{line}: {rule}" for file in sorted(files) for line, rule in audit(file)]
    print(*found, sep="\n", end="\n" if found else "")
    return bool(found)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
