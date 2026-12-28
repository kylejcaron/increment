"""The check of comments and docstrings that `make lint` runs."""

import pytest

from scripts.audit_verbosity import main

pytestmark = pytest.mark.tooling

FOUR = "# one\n# two\n# three\n# four\n"


@pytest.mark.parametrize(
    ("source", "lines"),
    [
        pytest.param(f"{FOUR}x = 1\n{FOUR}", [], id="four-lines"),
        pytest.param(f"x = 1\n{FOUR}# five\n", [2], id="five-lines"),
        pytest.param(
            f"if x:\n    # a\n    #\n    # c\n    # d\n    # e\n    x()\n{FOUR}", [2], id="indented"
        ),
        pytest.param(f"#!/usr/bin/env python\n{FOUR}", [], id="shebang"),
        pytest.param("x = 1  # kata asked for it\n", [1], id="word"),
        pytest.param('x = "kata"\n', [], id="no-prose"),
        pytest.param('def f():\n    """Do it.\n\n    For roborev.\n    """\n', [4], id="docstring"),
        pytest.param("# the katana of amplitude\n", [], id="part-of-a-word"),
    ],
)
def test_lines_that_break_a_rule(source, lines, tmp_path, capsys):
    (tmp_path / "a.py").write_text(source)
    assert main([str(tmp_path)]) == bool(lines)
    shown = capsys.readouterr().out.splitlines()
    assert [int(line.split(":")[1]) for line in shown] == lines


def test_a_file_that_is_no_python_is_not_passed_over(tmp_path):
    (tmp_path / "a.py").write_text("def broken(:\n")
    with pytest.raises(SyntaxError):
        main([str(tmp_path)])


def test_a_missing_path_is_not_taken_for_a_clean_one(tmp_path, capsys):
    (tmp_path / "a.py").write_text("x = 1\n")
    assert main([str(tmp_path / "a.py"), str(tmp_path / "gone")])
    assert "gone" in capsys.readouterr().out
