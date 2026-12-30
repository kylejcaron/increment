"""The Readout table: group order, metric cells, open ends, escaping and the missing package."""

import importlib
import re
import sys
from dataclasses import replace
from datetime import date, timedelta

import polars as pl
import pytest

import increment as incr
from increment.dashboard import tables
from increment.dashboard.text import Words

START = date(2025, 3, 1)
N = 400


def frame(spend: str) -> pl.DataFrame:
    """Two arms of 200 units; the new arm spends ten percent more and refunds as often."""
    return pl.DataFrame(
        {
            "id": range(N),
            "arm": ["old", "old", "new", "new"] * (N // 4),
            spend: [(9.0, 11.0)[at % 2] * (1.1 if at % 4 > 1 else 1.0) for at in range(N)],
            "refunded": [at // 4 < 5 for at in range(N)],
            "at": [START + timedelta(days=at // 100) for at in range(N)],
        }
    )


def analysed(spend: str = "spend") -> tuple[incr.Result, Words]:
    spec = incr.Spec(
        arm="arm",
        control="old",
        unit="id",
        exposed="at",
        design=incr.Randomized(allocation={"old": 0.5, "new": 0.5}, scheme="independent"),
        metrics=[
            incr.mean(spend, role="primary", better="higher"),
            incr.conversion("refunded", role="guardrail", better="lower", margin_diff=0.08),
        ],
    )
    result = incr.analyze(frame(spend), spec)
    return result, Words({m.name: m for m in spec.metrics or ()}, {})


def test_a_reader_sees_each_group_with_its_effects_findings_and_the_guardrails_margin():
    result, words = analysed()
    shown = re.sub(r"<style.*?</style>|<[^>]+>", " ", tables.results(words, result), flags=re.S)
    said = " ".join(shown.split())
    found = ["PRIMARY", "Spend", "+10.0%", "Improvement detected", "GUARDRAILS", "Refunded"]
    at = [said.index(one) for one in found]
    assert at == sorted(at)
    assert "8 pp increase" in said[at[-1] :]
    assert "Guardrail passed" in said[at[-1] :]


def test_open_end_and_unavailable_row():
    result, words = analysed()
    row = result.rows[0]
    assert (
        tables.brackets(words, replace(row, effect_lower=0.008, effect_upper=0.336))
        == "[+0.8%, +33.6%]"
    )
    assert tables.brackets(words, replace(row, effect_upper=None)) == "[+7.9%, ∞)"
    assert (
        tables.brackets(words, replace(row, effect_lower=None, effect_upper=0.007)) == "(−∞, +0.7%]"
    )
    assert tables.brackets(words, replace(row, effect_lower=None, effect_upper=None)) == "–"
    assert tables.outcome(words, replace(row, finding="unavailable")) == "Unavailable"
    missing = replace(row, effect=None, effect_lower=None, effect_upper=None, reason="no data")
    assert "no data" in str(tables._result(words, missing, "#000"))
    assert "no data" not in str(tables._result(words, row, "#000"))


def test_metric_name_is_escaped():
    result, words = analysed(spend="<img src=x onerror=alert(1)>")
    page = str(tables.results(words, result))
    assert "<img" not in page
    assert "&lt;img" in page


def test_missing_coeftable_names_the_extra(monkeypatch):
    monkeypatch.delitem(sys.modules, "increment.dashboard.tables")
    monkeypatch.setitem(sys.modules, "coeftable", None)
    with pytest.raises(ModuleNotFoundError, match=re.escape('pip install "increment[dashboard]"')):
        importlib.import_module("increment.dashboard.tables")
