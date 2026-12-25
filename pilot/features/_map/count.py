"""Count the lines of every .py file under increment/, as `wc -l` counts them.

usage: count.py OUT.json

Also records the lines that carry code (not blank, not only a comment).
"""

import io
import json
import sys
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
NOT_CODE = {
    tokenize.COMMENT,
    tokenize.NL,
    tokenize.NEWLINE,
    tokenize.INDENT,
    tokenize.DEDENT,
    tokenize.ENDMARKER,
    tokenize.ENCODING,
}


def code_lines(text: str) -> int:
    """Lines carrying at least one token that is not a comment or whitespace."""
    lines: set[int] = set()
    for tok in tokenize.generate_tokens(io.StringIO(text).readline):
        if tok.type not in NOT_CODE:
            lines.update(range(tok.start[0], tok.end[0] + 1))
    return len(lines)


def physical_lines(path: Path) -> int:
    """Lines of a file as `wc -l` counts them, plus an unterminated last line."""
    raw = path.read_bytes()
    return raw.count(b"\n") + (1 if raw and not raw.endswith(b"\n") else 0)


def count() -> dict[str, dict[str, int]]:
    """Physical and code lines of each file, keyed by its path from the repository root."""
    out = {}
    for path in sorted((ROOT / "increment").rglob("*.py")):
        out[path.relative_to(ROOT).as_posix()] = {
            "lines": physical_lines(path),
            "code": code_lines(path.read_text(encoding="utf-8")),
        }
    return out


def main(out: Path) -> None:
    lines = count()
    out.write_text(json.dumps(lines, indent=1, sort_keys=True))
    print(f"files {len(lines)}")
    print(f"physical lines {sum(v['lines'] for v in lines.values())}")
    print(f"non-blank non-comment lines {sum(v['code'] for v in lines.values())}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
