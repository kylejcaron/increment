"""The table of effects: its groups, what stands for a bar, open ends and the missing package."""

import importlib
import re
import sys
from dataclasses import replace

import pytest

import increment as incr
from increment.dashboard import tables
from increment.dashboard.text import Words

from .dashboard_support import spec, table


def analysed() -> tuple[incr.Result, Words]:
    result = incr.analyze(table(), spec())
    return result, Words({metric.name: metric for metric in result.spec.metrics or ()}, {})


def seen(page: str) -> str:
    """The text of a table, with what its bars say to a pointer or a screen reader."""
    labelled = re.sub(r'<div role="img" aria-label="([^"]*)"[^>]*>', r"\1 ", page)
    shown = re.sub(r"<style.*?</style>|<svg.*?</svg>|<[^>]+>", " ", labelled, flags=re.S)
    return " ".join(shown.split())


def test_a_reader_sees_each_group_with_its_effects_findings_and_the_guardrails_margin():
    result, words = analysed()
    said = seen(tables.results(words, result))
    found = ["PRIMARY", "Spend", "+10.0%", "Improvement detected", "GUARDRAILS", "Refunded"]
    found += ["no more than an 8 pp increase", "Guardrail passed"]
    at = [said.index(one) for one in found]
    assert at == sorted(at)


def test_a_row_off_the_shared_axis_says_what_it_found():
    result, words = analysed()
    lift, off = result.rows[0], replace(result.rows[1], scale="diff")
    beside = tables.results(words, replace(result, rows=(lift, off)))
    assert "Guardrail passed" in seen(beside)
    assert 'aria-label="Guardrail passed"' not in beside
    alone = tables.results(words, replace(result, rows=(off,)))
    assert 'aria-label="Guardrail passed"' in alone
    line = 'stroke="var(--guardrail'  # at the margin of a guardrail that has a bar
    assert line in alone and line not in beside


@pytest.mark.parametrize(
    ("lower", "upper", "shown"),
    [
        (0.008, 0.336, "[+0.8%, +33.6%]"),
        (0.079, None, "[+7.9%, ∞)"),
        (None, 0.007, "(−∞, +0.7%]"),
        (None, None, "–"),
    ],
)
def test_an_open_end_is_drawn_as_open(lower, upper, shown):
    result, words = analysed()
    row = replace(result.rows[0], effect_lower=lower, effect_upper=upper)
    assert tables.brackets(words, row) == shown


def test_a_row_without_an_effect_says_why():
    result, words = analysed()
    ends = {"effect": None, "effect_lower": None, "effect_upper": None}
    missing = replace(result.rows[0], **ends, finding="unavailable", reason="no data")
    said = seen(tables.results(words, replace(result, rows=(missing, result.rows[1]))))
    assert "no data Unavailable" in said


def test_missing_coeftable_names_the_extra(monkeypatch):
    monkeypatch.delitem(sys.modules, "increment.dashboard.tables")
    monkeypatch.setitem(sys.modules, "coeftable", None)
    with pytest.raises(ModuleNotFoundError, match=re.escape('pip install "increment[dashboard]"')):
        importlib.import_module("increment.dashboard.tables")
