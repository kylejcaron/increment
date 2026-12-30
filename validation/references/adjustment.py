# /// script
# dependencies = ["doubleml==0.11.5", "numpy==2.5.5", "pandas==2.3.3",
#   "scikit-learn==1.10.0", "statsmodels==0.15.0"]
# ///
r"""Frozen numbers of the adjusted estimators, computed by DoubleML and statsmodels.

Units choose their arm with a known chance. dml is DoubleML's partially linear model, aipw its
interactive model with the ATE score, and iptw statsmodels' weighted least squares with HC0
errors. The learners are closed forms written here, and the folds follow section 9 of
docs/development/methods/observational.md. Run it from the repository root with
`uv run --python 3.12 validation/references/adjustment.py`; the block above pins the rest.
"""

import json
import zlib
from pathlib import Path

import doubleml as dml
import numpy as np
import pandas as pd
import statsmodels
import statsmodels.api as sm
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

OUT = Path(__file__).resolve().parents[2] / "tests" / "references" / "adjustment.json"
# The chance is always the first covariate: the learners of the chance read that column.
CASES = [
    {
        "name": "120 units in two arms with known chances, five folds",
        "seed": 20260402,
        "n": 120,
        "arm": None,
        "adjust": ["chance", "age", "past"],
        "folds": 5,
        "alpha": 0.05,
    },
    {
        "name": "three units in each arm, two folds, one covariate",
        "seed": 7,
        "n": 6,
        "arm": ["out"] * 3 + ["in"] * 3,
        "adjust": ["chance"],
        "folds": 2,
        "alpha": 0.05,
    },
    {
        "name": "alpha of one in a million",
        "seed": 11,
        "n": 40,
        "arm": None,
        "adjust": ["chance", "age", "past"],
        "folds": 5,
        "alpha": 1e-6,
    },
]


def draw(seed: int, n: int, arm: list[str] | None) -> dict[str, np.ndarray]:
    """Covariates, a known chance, an arm drawn from it and an outcome, all rounded first."""
    rng = np.random.default_rng(seed)
    age = np.round(rng.normal(40.0, 9.0, n), 2)
    past = np.round(rng.normal(0.0, 1.0, n), 2)
    # Between 0.05 and 0.95: every unit could have had either arm.
    logit = 0.6 * (age - 40.0) / 9.0 + 0.4 * past - 0.2
    chance = np.round(0.05 + 0.9 / (1 + np.exp(-logit)), 3)
    chose = rng.random(n) < chance if arm is None else np.asarray(arm) == "in"
    y = np.round(20.0 + 0.2 * age + 2.0 * past + 2.0 * chose + rng.normal(0.0, 2.0, n), 2)
    return {
        "id": np.array([f"u{i:03d}" for i in range(n)]),
        "arm": np.where(chose, "in", "out"),
        "y": y,
        "chance": chance,
        "age": age,
        "past": past,
    }


def folds_of(ids: np.ndarray, arm: np.ndarray, k: int) -> np.ndarray:
    """Rank by (CRC-32 of the text, text); then deal each arm's units to folds 0..k-1 in turn."""
    rank = sorted(range(len(ids)), key=lambda i: (zlib.crc32(ids[i].encode("utf-8")), ids[i]))
    fold = np.zeros(len(ids), dtype=int)
    for a in ("out", "in"):
        for j, i in enumerate(i for i in rank if arm[i] == a):
            fold[i] = j % k
    return fold


class Linear(RegressorMixin, BaseEstimator):
    """Least squares with an intercept; the test solves the same thing without scikit-learn."""

    def fit(self, x, y):
        self.b_ = np.linalg.lstsq(np.column_stack([np.ones(len(x)), x]), y, rcond=None)[0]
        return self

    def predict(self, x):
        return np.column_stack([np.ones(len(x)), x]) @ self.b_


class Chance(RegressorMixin, BaseEstimator):
    """The known chance of the arm, which is the first column."""

    def fit(self, x, d):
        return self

    def predict(self, x):
        return x[:, 0]


class ChanceClassifier(ClassifierMixin, BaseEstimator):
    """The known chance as probabilities of the two arms."""

    def fit(self, x, d):
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, x):
        return np.column_stack([1 - x[:, 0], x[:, 0]])

    def predict(self, x):  # cross_val_predict requires it; the score uses predict_proba
        return (x[:, 0] >= 0.5).astype(int)


def estimate(case: dict, data: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    adjust, k, alpha = case["adjust"], case["folds"], case["alpha"]
    y, arm, chance = data["y"], data["arm"], data["chance"]
    chose = arm == "in"
    fold = folds_of(data["id"], arm, k)
    splits = [(np.flatnonzero(fold != f), np.flatnonzero(fold == f)) for f in range(k)]

    frame = pd.DataFrame({"y": y, "d": chose.astype(float), **{c: data[c] for c in adjust}})
    units = dml.DoubleMLData(frame, y_col="y", d_cols="d", x_cols=adjust)
    plr = dml.DoubleMLPLR(units, Linear(), Chance(), n_folds=k, draw_sample_splitting=False)
    plr.set_sample_splitting(splits)
    plr.fit()
    irm = dml.DoubleMLIRM(
        units,
        ml_g=Linear(),
        ml_m=ChanceClassifier(),
        n_folds=k,
        score="ATE",
        normalize_ipw=True,
        draw_sample_splitting=False,
    )
    irm.set_sample_splitting(splits)
    irm.fit()
    for model in (plr, irm):
        for (train, test), (want_train, want_test) in zip(model.smpls[0], splits, strict=True):
            assert np.array_equal(train, want_train) and np.array_equal(test, want_test)

    weights = np.where(chose, 1.0 / chance, 1.0 / (1.0 - chance))
    design = np.column_stack([np.ones(len(y)), chose.astype(float)])
    wls = sm.WLS(y, design, weights=weights).fit(cov_type="HC0")
    dml_low, dml_high = plr.confint(level=1 - alpha).to_numpy()[0]
    iptw_low, iptw_high = wls.conf_int(alpha=alpha)[1]
    return {
        "dml": {
            "diff": float(plr.coef[0]),
            "diff_se": float(plr.se[0]),
            "lower": float(dml_low),
            "upper": float(dml_high),
        },
        "aipw": {"diff": float(irm.coef[0])},
        "iptw": {
            "diff": float(wls.params[1]),
            "diff_se": float(wls.bse[1]),
            "lower": float(iptw_low),
            "upper": float(iptw_high),
        },
    }


def case_result(case: dict) -> dict:
    data = draw(case["seed"], case["n"], case["arm"])
    columns = ["id", "arm", "y", *case["adjust"]]
    inputs = {name: data[name].tolist() for name in columns} | {"alpha": case["alpha"]}
    return {
        "name": case["name"],
        "adjust": case["adjust"],
        "folds": case["folds"],
        "inputs": inputs,
        "expected": estimate(case, data),
    }


def _members(mapping: dict, indent: int) -> list[str]:
    pad = " " * indent
    items = list(mapping.items())
    return [
        f"{pad}{json.dumps(key)}: {json.dumps(value)}{',' if i < len(items) - 1 else ''}"
        for i, (key, value) in enumerate(items)
    ]


def dump(out: dict) -> str:
    """JSON with each case's arrays on one line, as the R references write them."""
    lines = [
        "{",
        f'  "tool": {json.dumps(out["tool"])},',
        f'  "generator": {json.dumps(out["generator"])},',
        '  "cases": [',
    ]
    for c, case in enumerate(out["cases"]):
        lines += [
            "    {",
            f'      "name": {json.dumps(case["name"])},',
            f'      "adjust": {json.dumps(case["adjust"])},',
            f'      "folds": {case["folds"]},',
            '      "inputs": {',
            *_members(case["inputs"], 8),
            "      },",
            '      "expected": {',
            *_members(case["expected"], 8),
            "      }",
            "    }," if c < len(out["cases"]) - 1 else "    }",
        ]
    return "\n".join([*lines, "  ]", "}"]) + "\n"


out = {
    "tool": (
        f"doubleml {dml.__version__} (PLR, IRM with the ATE score), "
        f"statsmodels {statsmodels.__version__} (WLS, HC0)"
    ),
    "generator": "validation/references/adjustment.py",
    "cases": [case_result(case) for case in CASES],
}
OUT.write_text(dump(out))
print(f"wrote {OUT}")
