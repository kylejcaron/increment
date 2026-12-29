r"""Frozen numbers of the adjusted estimators, computed by DoubleML and statsmodels.

Units choose their arm with a known chance. dml is DoubleML's partially linear model, aipw its
interactive model with the ATE score, and iptw statsmodels' weighted least squares with HC0
errors. The learners are closed forms written here, and the folds follow section 9 of
docs/development/methods/observational.md.

Run from the repository's folder, with the versions the numbers were frozen with:

    uv run --python 3.12 --no-project --with doubleml==0.11.5 --with numpy==2.5.5 \
        --with pandas==2.3.3 --with scikit-learn==1.10.0 --with statsmodels==0.15.0 \
        validation/references/adjustment.py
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
FOLDS = 5
N = 120

rng = np.random.default_rng(20260402)
age = rng.normal(40.0, 9.0, N)
past = rng.normal(0.0, 1.0, N)
# Between 0.05 and 0.95: every unit could have had either arm.
chance = 0.05 + 0.9 / (1 + np.exp(-(0.6 * (age - 40.0) / 9.0 + 0.4 * past - 0.2)))
chose = rng.random(N) < chance
y = 20.0 + 0.2 * age + 2.0 * past + 2.0 * chose + rng.normal(0.0, 2.0, N)
ids = [f"u{i:03d}" for i in range(N)]
arm = np.where(chose, "in", "out")


def folds_of(ids: list[str], arm: np.ndarray, k: int) -> np.ndarray:
    """Rank by (CRC-32 of the text, text); then deal each arm's units to folds 0..k-1 in turn."""
    rank = sorted(range(len(ids)), key=lambda i: (zlib.crc32(ids[i].encode("utf-8")), ids[i]))
    fold = np.zeros(len(ids), dtype=int)
    for a in ("out", "in"):
        for j, i in enumerate(i for i in rank if arm[i] == a):
            fold[i] = j % k
    return fold


folds = folds_of(ids, arm, FOLDS)
splits = [(np.flatnonzero(folds != f), np.flatnonzero(folds == f)) for f in range(FOLDS)]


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


frame = pd.DataFrame({"y": y, "d": chose.astype(float), "chance": chance, "age": age, "past": past})
data = dml.DoubleMLData(frame, y_col="y", d_cols="d", x_cols=["chance", "age", "past"])
plr = dml.DoubleMLPLR(data, Linear(), Chance(), n_folds=FOLDS, draw_sample_splitting=False)
plr.set_sample_splitting(splits)
plr.fit()
irm = dml.DoubleMLIRM(
    data,
    ml_g=Linear(),
    ml_m=ChanceClassifier(),
    n_folds=FOLDS,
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
wls = sm.WLS(y, np.column_stack([np.ones(N), chose.astype(float)]), weights=weights).fit(
    cov_type="HC0"
)
print("aipw se, not compared (the note's residual centring differs):", float(irm.se[0]))

out = {
    "tool": (
        f"doubleml {dml.__version__} (PLR, IRM with the ATE score), "
        f"statsmodels {statsmodels.__version__} (WLS, HC0)"
    ),
    "generator": "validation/references/adjustment.py",
    "cases": [
        {
            "name": f"{N} units in two arms with known chances, five folds",
            "inputs": {
                "id": ids,
                "arm": arm.tolist(),
                "y": y.tolist(),
                "chance": chance.tolist(),
                "age": age.tolist(),
                "past": past.tolist(),
            },
            "expected": {
                "dml": {"diff": float(plr.coef[0]), "diff_se": float(plr.se[0])},
                "aipw": {"diff": float(irm.coef[0])},
                "iptw": {"diff": float(wls.params[1]), "diff_se": float(wls.bse[1])},
            },
        }
    ],
}
OUT.write_text(json.dumps(out, indent=2) + "\n")
print(f"wrote {OUT}")
