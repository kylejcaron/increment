# Pilot: a clean fixed-horizon core

## Question
Is `increment` large because of how it was written, or because of what it does? This pilot builds the slice every A/B library has, to the adopted engineering standard, as a small package `incr`, and runs it and today's `increment` on the same test cases.

## Scope
In: dataframes with one row per unit (pandas, Polars, PyArrow); two or more arms, each compared with a control; mean, ratio-of-means and conversion metrics; one pre-period covariate (CUPED); one breakdown column; planning (sample size, power, minimum detectable lift).
Out: warehouse, saved files, sequential tests, dashboard, multiplicity, priors, clusters, quantiles, exact finite-sample conversion inference, missing-value policies, anything else. Do not add an option, type or helper this page does not name.

Statistical conventions below follow today's package so results are comparable, with four stated departures: a one-sided interval is open (today's package reports a central interval at level 1 − 2·alpha); an adjusted metric reports adjusted levels (today's reports raw arm means); an unavailable row keeps every number that can still be computed; unequal planning allocations round as written below. The pilot also has no small-count guards: today's package withholds a lift whose log-scale standard error is large or when one arm is constant, refuses negative ratio denominators and, for conversion metrics, uses exact inference and planning at small counts; `incr` reports what the formulas below give. `incr` also declares an operating range (below) that today's package does not have. Whether to move to other conventions is a separate decision.

## Layout and owners
```
pilot/
  pytest.ini                 (exists)
  incr/errors.py             kernel lane   error classes; shared checks check_alpha, check_alternative
  incr/moments.py            kernel lane   Moments
  incr/estimate.py           kernel lane   Interval, Estimate, estimate_pair
  incr/planning.py           kernel lane   Baseline, Plan, sample_size, power, mde
  tests/test_kernel.py       kernel lane
  incr/metrics.py            public lane   Metric, mean, ratio, conversion
  incr/frame.py              public lane   Summary, summarize, estimate, analyze
  incr/result.py             public lane   Result
  incr/__init__.py           public lane   exports
  tests/test_api.py          public lane
  cases/*.json               cases lane
  cases/generate/            cases lane    reference generators
  tests/adapters.py          cases lane
  tests/test_cases.py        cases lane
```
A lane edits only its own files. Dependencies of `incr`: numpy, scipy, narwhals. Python 3.12+, frozen dataclasses with slots, type hints, one-line docstrings. No pydantic, no `Fraction`/`Decimal` in `incr`.

## Public names (exactly these, exported from `incr`)
Functions: `mean`, `ratio`, `conversion`, `summarize`, `estimate`, `analyze`, `sample_size`, `power`, `mde`.
Types: `Metric`, `Moments`, `Summary`, `Estimate`, `Interval`, `Result`, `Baseline`, `Plan`.
Errors: `IncrError`, `InvalidArgument`, `InvalidData`, `Unsupported`, `OutOfRange`, `InternalError`.

```python
mean(column, *, covariate=None, name=None) -> Metric
ratio(numerator, denominator, *, covariate=None, name=None) -> Metric
conversion(column, *, covariate=None, name=None) -> Metric        # bool or 0/1 column
summarize(data, *, arm, metrics, by=None, unit=None) -> Summary
estimate(summary, *, control, alpha=0.05, alternative="two-sided") -> Result
analyze(data, *, arm, control, metrics, by=None, unit=None, alpha=0.05, alternative="two-sided") -> Result
sample_size(baseline, *, lift, power=0.8, alpha=0.05, alternative="two-sided", allocation=0.5) -> Plan
power(baseline, *, lift, n_control, n_treatment=None, alpha=0.05, alternative="two-sided") -> Plan
mde(baseline, *, n_control, n_treatment=None, power=0.8, alpha=0.05, alternative="two-sided") -> Plan
```
`analyze(data, ...)` is `estimate(summarize(data, ...), ...)`. `alternative` is `"two-sided"`, `"greater"` or `"less"`. `Metric.name` defaults to the column (`"num/den"` for a ratio). `Metric` has `kind` (`"mean" | "ratio" | "conversion"`), `columns` (outcome, then denominator for a ratio, then covariate if any) and `adjusted` (bool).

`Moments(n, pivot, s1, s2)`: `n` units; for the metric's columns `z`, `s1 = Σ(z − pivot)` and `s2 = Σ(z − pivot)(z − pivot)ᵀ`, stored as tuples. `Moments.from_values(values, pivot=None)` takes an `(n, k)` array; `a + b` merges (re-pivoting if pivots differ); `.mean` and `.cov` (ddof 1) return numpy arrays. Never raw sums of squares about zero.

`Summary`: `metrics`, `by` (column name or None), `arms` (sorted labels), `segments` (sorted values, or `(None,)`), `moments` (mapping `(metric name, segment, arm) -> Moments`). Users may build one directly.

`Estimate` (one row, the only result row type): `metric`, `segment`, `arm`, `control`, `n_control`, `n_treatment`, `control_level`, `treatment_level`, `diff`, `diff_se`, `diff_df`, `diff_interval`, `lift`, `lift_interval`, `p_value`, `reason`. Numbers that cannot be computed are `None` and `reason` says why. `Interval(lower, upper, level)`; a one-sided interval has an infinite bound.

`Result`: `.rows` (tuple of `Estimate`), iterable, `len`, `.to_dicts(detail="default")`, `.to_frame(detail="default", backend=None)`. Default columns, in order: `metric, segment, arm, n_control, n_treatment, control, treatment, lift, lift_lower, lift_upper, p_value, reason` (`control`/`treatment` are the levels). `detail="full"` appends `control_arm, diff, diff_lower, diff_upper, diff_se, diff_df, level`. `backend` is `"polars"`, `"pandas"` or `"pyarrow"`; default: the library of the analyzed data, else the first of those installed.

One row per (metric, segment, non-control arm), ordered by metric as given, then segment, then arm. With `by`, each segment is analyzed on its own and no overall row is added.

## Kernel: `estimate_pair(control, treatment, *, kind, adjusted, alpha, alternative) -> Estimate`
Labels on the returned `Estimate` are filled by the caller (`dataclasses.replace`). Per arm `j`: `n_j`, mean vector `m_j`, covariance `S_j` (ddof 1), columns ordered y, [w], [x]. With several treatment arms, each (control, treatment) pair is estimated on its own; nothing is pooled across pairs.

Levels `L_j`:
- mean, conversion: `ȳ_j`. Ratio: `ȳ_j / w̄_j`. A conversion metric is a mean of 0/1 values.
- Adjusted: replace each of `ȳ_j` (and `w̄_j` for a ratio) by `v̄_j − θ_v (x̄_j − x̄_p)`, with `θ_v = (S_c[v,x]/n_c + S_t[v,x]/n_t) / (S_c[x,x]/n_c + S_t[x,x]/n_t)` and `x̄_p = (n_c x̄_c + n_t x̄_t)/(n_c + n_t)`. `θ_v` is held fixed; `x̄_p` moves with both arms' means.

Contrasts: absolute `D = L_t − L_c`; relative on the log scale `G = log(L_t / L_c)`. For a contrast `F`: `V_j = g_jᵀ S_j g_j / n_j` with `g_j = ∂F/∂m_j` (analytic), `V = V_c + V_t`, Student-t reference with `df = V² / (V_c²/(n_c−1) + V_t²/(n_t−1))`.
- Two-sided: `F ± t.isf(alpha/2, df)·√V`, level `1 − alpha`. `"greater"`: lower `F − t.isf(alpha, df)·√V`, upper `+inf`. `"less"`: mirrored.
- `diff`, `diff_se`, `diff_df`, `diff_interval` come from `D`. `lift = expm1(G)`; `lift_interval` is `expm1` of the interval for `G`.
- `p_value` tests the relative contrast, so it agrees with the lift interval: two-sided `2·t.sf(|G|/√V_G, df_G)`; `"greater"` `t.sf(G/√V_G, df_G)`; `"less"` `t.cdf(G/√V_G, df_G)`. When the lift is unavailable (`nonpositive_level`) it tests `D = 0` the same way with `V_D`, `df_D`.
- Tails only through `sf`, `isf`, `cdf`, `logsf`; never `1 − alpha`.

Unavailable (fields `None`, `reason` set; never raise for data found in a cell): either `n_j < 2` → `too_few_units` (levels and `diff` still reported when both arms have at least one unit and the levels are defined); a ratio denominator mean of 0 → `zero_denominator`; adjusted and the `θ` denominator is 0 → `constant_covariate`; `V_D = 0` → `zero_variance` (levels and `diff` still reported); `L_c ≤ 0` or `L_t ≤ 0` → `nonpositive_level` (absolute fields still reported, lift fields `None`); a level or sd outside the range below → `out_of_range`.
A variance part `V_j = g_jᵀ S_j g_j / n_j` that is not larger than `max(64, n_j)` machine epsilons times the sum of the absolute values of its terms `|g_a S_ab g_b| / n_j` is rounding noise and counts as exactly 0 (for example a ratio metric whose units all share one ratio); sums over `n_j` units can be off by `n_j` rounding steps.

## Planning (normal reference on the log ratio)
`Baseline.mean(mean, sd, *, rho=0.0)`, `Baseline.conversion(rate, *, rho=0.0)`, `Baseline.ratio(numerator_mean, denominator_mean, numerator_sd, denominator_sd, correlation, *, rho=0.0)`. `rho` is the correlation between the metric and its covariate.
Squared coefficient of variation per arm, with the treatment mean scaled by `1 + lift` and standard deviations unchanged: mean `cv² = sd²/mean²` (treatment: `sd²/(mean(1+lift))²`); conversion `cv² = (1 − p)/p` with `p_t = p(1 + lift)`. A ratio baseline is a mean baseline of the linearized ratio: mean `R = μ_y/μ_w`, sd `√(σ_y² − 2Rρσ_yσ_w + R²σ_w²)/μ_w`.
`se² = (1 − rho²)(cv_c²/n_c + cv_t²/n_t)`, `δ = log(1 + lift)`. Power: two-sided `Φ(|δ|/se − z_{α/2}) + Φ(−|δ|/se − z_{α/2})`; `"greater"` `Φ(δ/se − z_α)`; `"less"` `Φ(−δ/se − z_α)`.
`sample_size`: smallest integer `n_control` with `n_treatment = ceil(n_control · allocation/(1 − allocation))` whose power reaches the target (`allocation` is the treatment share). `mde`: the lift of smallest magnitude reaching the target (positive for two-sided and `"greater"`, negative for `"less"`), to 1e-6 relative. `n_treatment=None` means equal to `n_control`. `Plan(n_control, n_treatment, lift, power, alpha, alternative)`. Every call returns in milliseconds.

## Operating range and refusals
`alpha` in [1e-6, 0.5]; units per arm at most 1e9; `|level| ≤ 1e30`; sd 0 or in [1e-30, 1e30] (planning baselines need sd > 0); power target in [0.01, 0.9999]; `lift > −1` and `1e-6 ≤ |lift| ≤ 100`; `allocation` in [0.01, 0.99]. A declared value outside raises `OutOfRange`. Arm sizes are whole numbers.
`IncrError(code, *, field, value, allowed=None, route=None, reason=None)` is the base; the message is built from those fields and its wording is not a contract. Errors pickle. Codes: `InvalidArgument`: `unknown_column` (allowed = columns present), `unknown_control` (allowed = arms present), `invalid_option` (a bad `alternative`, `detail` or `backend`; a non-numeric `alpha` or a fractional arm size; `metrics` that is not a non-empty sequence of `Metric`; `by` equal to `arm`; a `Summary` with no moments for one of its metrics), `duplicate_metric_name`. `InvalidData`: `missing_values`, `not_numeric`, `not_binary`, `duplicate_units`, `too_few_arms`. `Unsupported`: `unsupported`. `OutOfRange`: `out_of_range`. Every refusal happens in `summarize` or at argument checking, before any estimate, and names in `route` the call that works. A broken internal invariant raises `InternalError` (no code).
Checks in `summarize`: columns exist (check existence before dtype); metric and covariate columns numeric or bool with no null, NaN or infinity; `arm` and `by` columns with no null or NaN; conversion columns bool or exactly 0/1; `unit` (if given) has no duplicates; at least two arms. No ordinary mistake may surface as a raw Python or dataframe-library exception.

## Cases (portable tables)
`cases/<family>.json` = `{"family", "source", "tolerance": {"rel": 1e-9}, "cases": [{"id", "input", "expected"}]}`; families `mean`, `ratio`, `conversion`, `cuped`, `planning`.
Runtime input: `{"arms": {label: {"y": [...], "w": [...], "x": [...]}}, "control", "metric": {"kind", "covariate": bool}, "alpha", "alternative"}`. Expected: `{arm: {"control_level", "treatment_level", "diff", "diff_se", "diff_df", "diff_lower", "diff_upper", "lift", "lift_lower", "lift_upper", "p_value", "reason"}}`, `null` where unavailable.
Planning input: `{"solve": "sample_size" | "power" | "mde", "baseline": {"kind", ...}, ...arguments}`. Expected: `n_control` and `n_treatment` (exact), or `power` (absolute 1e-9), or `lift` (relative 1e-6).
Expected values are computed without `incr` or `increment`: exact rational arithmetic for moments, the formulas on this page at 50 digits, quantiles from R or SciPy; Welch cases also straight from R `t.test`. A case's expected value is never edited to match an implementation.
`tests/adapters.py` exposes `run_runtime(input) -> dict` and `run_planning(input) -> dict` for the implementation named by the environment variable `IMPL` (`new`, the default, calls `incr`; `old` calls `increment` through its public API). `tests/test_cases.py` parametrizes over every case.

## Tests and budgets
- `tests/test_kernel.py`: properties with fixed seeds (arm swap negates `diff` and `G`; rescaling; a 1e9 offset leaves `diff_se` unchanged to 1e-9; merged moments equal pooled; row order irrelevant) and one row per unavailable reason.
- `tests/test_api.py`: one row per refusal code (class, code, field); pandas, Polars and PyArrow agree; a breakdown row equals `analyze` on the filtered frame; default and full frame columns; errors pickle (one loop).
- Rows of data through public calls. No tests of private functions, wording or exact bits.
- Source target: 2,500 lines in `incr/` (kernel lane 1,100, public lane 1,100). Tests and adapters: 900 lines. Helpers at most 20% of test lines. If a lane would pass its share, it stops and reports instead of cutting scope or adding structure.
- No new scripts outside `cases/generate/`, no CI changes, no edits outside `pilot/`.
- Speed: `analyze` on 1,000,000 rows and 10 metrics under 2 seconds; any planning call under 2 seconds.

Run from `pilot/`: `../.venv/bin/python -m pytest` (add `IMPL=old` to run today's package on the cases).
