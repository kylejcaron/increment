# Observational comparisons: the method

What today's package (`increment/`, tag `answer-key-2026-12-25`) computes when units chose their arm (`design=Observational(...)`): IPTW, AIPW and partially linear DML with a declared adjustment set, the confounded comparison beside them, and the omitted-confounder reading of a finished row. It is written so that it can be implemented without reading that code. The rules were checked by recomputing the saved calls of `pilot/cases/observational_old.json.xz` from raw inputs with scripts that follow this note only (`pilot/evidence/observational/method/`: `recompute.py` with `obs.py`, `rows.py`, `units.py`, `special.py`; report `../reports/method.md`). "Ran" means today's package was run and the result compared; "read" means the code says so and no call shows it.

**File keys.** Under `increment/`: `com` estimation/_adjust/common.py · `ovl` estimation/_adjust/overlap.py · `enc` estimation/_adjust/encoding.py · `ipw` estimation/_adjust/iptw.py · `aip` estimation/_adjust/aipw.py · `dml` estimation/_adjust/dml.py · `lrn` estimation/_adjust/learners.py · `vs` estimation/_adjust/value_scale.py · `wd` estimation/_adjust/weight_diagnostics.py · `cu` estimation/_adjust/clustered_unadjusted.py · `adj` estimation/adjust.py · `cf` estimation/crossfit.py · `sens` estimation/confounding.py · `obsr` readouts/_observational.py · `dsc` readouts/_design_scope.py · `req` _readout_request.py · `cfg` _analysis_config.py · `des` semantics/design.py · `inf` estimation/inference.py · `res` estimation/results.py · `arm` estimation/armstats.py · `fr` frame.py. Documents: `gobs` docs/guides/observational.md · `cm` docs/reference/causal-methods.md. Tests: `tadj` tests/estimation/test_adjust.py · `tacl` tests/estimation/test_adjust_cluster.py · `tcov` tests/estimation/test_adjust_cluster_coverage.py · `taip` tests/estimation/test_aipw.py · `tdml` tests/estimation/test_dml.py · `tabs` tests/estimation/test_abs_scale.py · `tlrn` tests/estimation/test_learner.py · `tora` tests/oracles/test_dml_oracle.py · `tsen` tests/test_confounding_sensitivity_public.py.

"Plain §x" and "Decisions §x" are sections of `docs/development/methods/plain.md` and `docs/development/methods/decisions.md`.

**Where the line is drawn.** In scope: everything from per-unit rows (arm, outcome, covariates, cluster) to finished rows; the clustered unadjusted comparison, whose clusters may hold both arms; `confounding_sensitivity`. Used, not restated: the unclustered unadjusted row (plain §3, §4.1); the finite-sample conversion row (`conversion-exact`); the plan (decisions §2 to §4); the reading of panels, definitions and artifacts (`days`, `warehouse`), except the rule for covariates (§1.1). Effect targeting shares pieces, named in §14.

**Notation.** Arm 0 is control; treatments `a = 1..J` in the order of their labels. `A_i` arm, `Y_i` outcome, `X_i` covariates, `N` units in the cohort. `S_a` the pair rows `A ∈ {0, a}`. `q_a(x)` the fitted chance of arm `a` against control on `S_a`; `p_a(x)` the marginal chance of arm `a`. `w_a = 1{A=a}/p_a`. `K` clusters. `fsum`, `F`, `rnd`, `Z`, `alpha_eff` as in plain, Notation.

**Where the documents and the code disagree** (code and saved outputs win):

| Document says | Code does | Evidence |
|---|---|---|
| "dataframe input still rejects spanning labels" (`cm:588-589`) | A dataframe under this design takes clusters that hold several arms | ran: `cluster.spanning` |
| In a catalog with other metrics, an unsupported ratio pairing warns and the rest returns (`cm:778-780`) | True of a sensitivity method. An adjusted *decision* on any ratio refuses the whole run at entry (`adj:650-671`) | ran: `plan.ratios` |
| Under clustering `chance_to_beat()`, `prob_beyond()`, `prob_favorable()` refuse (`cm:559`) | They return `None` | ran: `cluster.posterior` |
| "Zero additive variance carries `abs_se=None`" (`cm:201`) | A row with `zero_relative_variance` carries `abs_se = 0.0` and `abs_reference_kind = "normal"`, without bounds | ran: `edge.no_variance` (`constant_per_arm`) |
| `docs/api.md` promises `Observational(seed=)` | Nothing in this unit draws and no seed exists; folds are a hash of ids (§9) | read; ran: `folds.order` |

**Behaviour that looks like a defect** (reproduced, not fixed; each ran). Items 1 to 12 come from the reference report.

1. Uncoded errors: IPTW with outcomes at 1e306 or more (`ValueError`; AIPW and DML give `nonfinite_nuisance`); a published artifact whose covariate is named `x` (`IbisInputError`); decimal outcomes (`InvalidOperationError`); `prior=0.05` (`AttributeError`); `value_scale="absolute"` (`ValueError`); `Method(folds=2.5)` (`ValidationError`); a learner's own exception outside `missing="allow"`.
2. Decimal and pandas nullable covariates fail as `artifact.digest.json`.
3. `Method.unadjusted(name="iptw")` gives an unadjusted row labelled `iptw`.
4. `Method` accepts unknown fields and `folds=True`.
5. An infinite covariate counts as missing under `refuse`, `complete-case`, `impute-indicator` and `pattern`; only `allow` names it.
6. The unit id or the group column is accepted as a covariate; the run ends in an overlap refusal.
7. A warehouse covariate takes its latest row even when that row is null (§1.1).
8. One cluster per arm, unadjusted, answers with an encouragement code.
9. A breakout view passed to `run(views=)` and one registered on the experiment refuse with different codes (§7.3).
10. AIPW and DML on outcomes that are an exact linear function of a covariate report a standard error near 1e-9 where the truth is 0 (§11).
11. An unadjusted absolute row is refused although every relative one carries the same additive difference.
12. Posterior summaries under a cluster return `None` instead of refusing.
13. **A program under this design can never pass.** Arm sizes have no plan to compare with, the integrity status is `not_applicable`, and that adds the reason `integrity.not_applicable`, which blocks (decisions §4.3; ran: `plan.family` with a one-sided plan that every member wins).
14. **Row order depends on the method.** Adjusted rows list treatments by label; unclustered unadjusted rows list them by first appearance in the data (`dsc:614-899`; ran: `edge.row_order`).
15. **The fitted propensities come from a loosely converged solver.** Its default tolerance leaves coefficients about 1e-6 from the optimum, so estimates carry 5 to 6 correct digits of the method they name, and a unit exactly at the overlap bound falls inside or outside with the solver (§11).
16. **The covariance changes formula when one unit is trimmed.** The correction for fitting the propensity model is dropped for the whole cohort (§2.1).
17. **A shared prior under clusters is refused before the metric, scale or method it goes with is checked** (§7.2), and the last check of a request, one prior over two scales, comes after the arms are counted.
18. **A cluster layout can leave a fold without an arm in training** although every arm touches enough clusters; the run refuses instead of choosing another split (§9; ran: `directed.folds.training_without_an_arm`).

## 1. The data

### 1.1 Ways in

| Way in | Unit rows | Checked |
|---|---|---|
| `from_frame(shape="summary")` | the frame's rows, in its order (`fr:692-833`) | recomputed from the raw columns |
| `from_frame(shape="panel")` | per unit: exact sum of the outcome over days; covariates must not vary within a unit (`fr:2316-2381`); windowed and retention metrics refuse adjusted methods | rebuilt from the raw panel: 32,660 rows equal (`served.py`) |
| definitions, artifact | per unit: outcome after first exposure; each covariate by its `as_of` rule | rebuilt from the raw events: 45,840 rows equal |
| saved moments | none, so only the unadjusted comparison exists | plain §5.2 |

**A warehouse covariate.** Under `pre_exposure` look at the unit's rows of that source strictly before its first exposure, under `static` at all of them. Keep the rows at the latest instant; the value is the non-null one among them, and null when all of them are null. An older value is never used.

### 1.2 The declaration (`des:283-353`)

| Field | Default | Allowed |
|---|---|---|
| `control_group` | none, required | an arm label |
| `adjustment.covariates` | none, required | at least one name, no repeats |
| `adjustment.missing` | `refuse` | `refuse`, `impute-indicator`, `pattern`, `complete-case`, `allow` |
| `gate.overlap` | `refuse` | `refuse`, `trim` |
| `gate.min_propensity` | 0.01 | `0 < g < 0.5` |
| `gate.max_smd` | `None` (warn above 0.1) | finite, `>= 0` |
| `Method.name` | `iptw` (`cfg:206-209`) | `iptw`, `aipw`, `dml`, an unadjusted method |
| `Method.folds` | 5 | `aipw`, `dml` only; at least 2 |
| `Method.propensity_learner`, `outcome_learner` | §2.6 | a callable without arguments giving an object with `fit(X, d)`, `predict(X)`; no outcome learner for `iptw` |

### 1.3 Covariate columns (`com:507-562`)

- Numeric and Boolean columns become float64. Text, categorical and enum columns become codes of their sorted distinct labels (`enc:77-92`).
- An object column is numeric if every non-null value is a real number or Boolean, categorical if every one is text (`enc:57-74`); a mixture, lists or complex numbers refuse, and so does any other type. An object column with nothing but nulls counts as numeric (ran: `directed.covariate.object_columns`).
- `X` is one float matrix; a missing cell is NaN.

### 1.4 The cohort (`com:565-584`)

Per metric and method: every unit of control and of every treatment with a value of the metric, in input order. Missing outcomes follow plain §1.3 step 6. `origin` is the median of the finite outcomes; `u = Y - origin`.

### 1.5 What passes from reading to computing

| Field | Holds |
|---|---|
| `arm`, `y`, `ids` | arm code, outcome, unit id as text |
| `X`, `columns` | matrix; per column its name, labels if categorical, and whether it holds nulls the learner will see |
| `clusters` | labels as text, or none |
| `origin`, `population`, `notes` | §1.4; what was dropped (§2.4, §8); texts of §10 |

## 2. The variants

| Variant | Estimand | Independent unit | Estimates | Reference |
|---|---|---|---|---|
| IPTW | `ate`; `overlap_subpopulation_ate` once the gate trims | unit or cluster | Hájek means, propensities fitted on all rows | Normal |
| AIPW | the same | the same | cross-fitted augmented means | Normal |
| DML | `plr_slope` always | the same | cross-fitted partially linear slope | Normal |
| Unadjusted, unclustered | `itt` | unit | plain §3 | plain |
| Unadjusted, clustered, arms in different clusters | `itt` | cluster | ratio of totals | t, `min(K_c, K_t) - 1` |
| Unadjusted, clustered, some cluster holds both arms | `itt` | cluster | ratio of totals | Normal |

Assumptions stated by the documents: the named covariates account for every common cause, every unit could have had either arm, nuisance models converge fast enough, and clusters are independent (`cm:8-60`, `gobs:78-125`). None is checked beyond §2.4 and §2.5.

### 2.1 IPTW (`ipw:78-325`)

1. Per treatment `a`, fit `q_a` on `S_a` with label `1{A=a}`; predict for all `N` rows.
2. Marginal propensities (`com:777-804`). `J = 1`: `p_1 = q_1`, `p_0 = 1 - q_1`. Otherwise with `o_a = ln q_a - ln(1 - q_a)` and `T = ln(1 + Σ e^{o_a})` by `logaddexp`: `p_0 = e^{-T}`, `p_a = e^{o_a - T}`. If exactly one `q_a` is 1, that `p_a = 1`; if several are, all `p` of the row are NaN except `p_0 = 0`, and the gate rejects it.
3. Overlap gate (§2.4), then balance (§2.5) and cluster support (§2.7) per treatment.
4. `mu_a = Σ w_a Y / Σ w_a`, held as an anchor and a shift (§11). `tau_a = mu_a - mu_0`.
5. Influence of each mean: `phi_a = N·w_a·(Y - mu_a)/Σ w_a`.
6. **Correction for the fitted model** (`lrn:98-152`), only with the default learner, not under `pattern`, and with nothing trimmed. For each model `b`, with `Z` its standardised design with intercept on all rows, `s = Z·1{S_b}·(1{A=b} - q_b)` centred over all rows, and `H = (Σ_{S_b} q_b(1-q_b) Z Z' + diag(0, 2λ, ...))/N`, `λ = 1e-6`: `phi_a += s H⁺ g_a`, `g_a = -(1/N) Σ Z·phi_a·(1{a=b} - p_b)`, where `phi_a` on the right is the uncorrected one. `H⁺` is the Hermitian pseudo-inverse.
7. The contrast's influence is `phi_a - phi_0`. Its support is the whole cohort when step 6 ran, else `S_a`.

### 2.2 AIPW (`aip:46-187`)

Folds as §9. In every fold fit each `q_a` on the training rows of `S_a` and an outcome model `m_b` on the training rows of every arm `b = 0..J`; predict the held-out rows. After the gate (`com:1361-1410`), with residual `r = u - m_a`:

`mu_a = mean(m_a) + Σ w_a r / Σ w_a`, `psi_a = (m_a - mean(m_a)) + N·w_a·(r - Σ w_a r/Σ w_a)/Σ w_a`.

`tau_a = mu_a - mu_0`; the contrast's influence is `psi_a - psi_0` on the whole cohort. The control mean shown to §4 is `origin + mu_0`.

### 2.3 DML (`dml:75-255`)

Folds as §9. In every fold fit `q_a` as above and one outcome model `l_a` on the training rows of `S_a`, both arms together. On the kept rows of `S_a`, with `d = 1{A=a} - q_a` and `r = u - l_a`:

`theta = Σ d r / Σ d²`, `psi = d (r - theta d)`, influence `N·psi/Σ d²`, zero outside `S_a`.

A relative row divides by the augmented control mean of §2.2 for arm 0 over the whole cohort; its control outcome model is fitted after every other model (`com:933-1025`), so asking for a relative row never changes `theta`.

### 2.4 Overlap (`com:1052-1153`)

- `J = 1`: a unit is outside when `p_1 < g` or `p_1 > 1 - g`. `J > 1`: when any marginal propensity, control's included, is below `g` or NaN. At the bound it is inside (ran: `gate.min_propensity.threshold`, `directed.gate.three_arm_threshold`).
- `refuse`: one unit outside refuses the run. `trim`: drop them from every comparison at once, refuse if an arm is left empty, and set `population = "overlap e in [g, 1-g] (kept of total units)"` or `"overlap with every marginal arm propensity >= g (...)"`, with `g` printed as `:g`. Models are not refitted.
- `g > 1/(J+1)` puts every unit outside; there is no separate test.

### 2.5 Balance (`com:1185-1285`, `ovl:336-402`)

For each treatment and each column of the encoded cohort (encoding fitted on the whole kept cohort): weighted arm means with weights `w_a + w_0`; `SMD = (m_a - m_0)/√((v_a + v_0)/2)` with **unweighted** sample variances of the two arms. If that spread is 0: 0 when both arms hold the same single value, else infinite. `max_smd = None`: a warning when some `|SMD| > 0.1`. Otherwise `|SMD| > max_smd` refuses. Both are strict (ran: `directed.gate.advisory_threshold.at` and `.above`, `gate.max_smd.threshold`).

Under `allow` the columns are those of the imputed copy, plus every product of a missingness indicator with another covariate's column (`ovl:1090-1124`).

### 2.6 Default learners

- **Propensity** (`lrn:28-95`). Standardise each column by its mean and population SD (an SD of 0 becomes 1), add an intercept, and minimise `Σ ln(1 + e^{η}) - d'η + 1e-6·Σ_{j≥1} b_j²` with SciPy's `minimize(method="L-BFGS-B", jac=True)` from zeros with default options (`ftol = 2.2e-9`, `gtol = 1e-5`). Only non-finite coefficients refuse; `res.success` is not read.
- **Outcome** (`lrn:157-207`). The same standardisation; response centred on its mean; solve `(Z'Z + diag(0, 2e-6, ...)) b = Z'(y - ȳ)` with `numpy.linalg.solve`.

### 2.7 Clusters

- Every cluster is whole in folds and in the variance; it may hold any arms.
- Support per treatment (`ovl:271-286`): at least 2 clusters among the kept rows of `S_a`; when each of them holds one arm only, at least 2 per arm. Fewer than 40 warns.
- The variance is the sum over clusters of squared cluster totals of the centred influence, times `K/(K-1)` for the clusters of its own support.

### 2.8 The unadjusted comparison (`cu:18-367`)

Unclustered: the plain row, with the first part of its `note` saying that it is confounded. Clustered, in exact rationals: arm ratio `R = ΣH_k/ΣD_k` over the arm's clusters (`D` units, or the denominator), share `t_k = D_k/ΣD`, score `e_k = (H_k - R D_k)/ΣD`.

- **No cluster holds both arms.** `V_c`, `V_t = K/(K-1)·Σ e²` per arm; `var(a) = V_t + V_c`, `cov = -V_c`; relative reference t with `min(K_c, K_t) - 1` df; the additive interval uses Welch's df (plain §12.2).
- **Some cluster does** (`cu:47-105`). With shares `x_k`, `y_k` of two arms and `P` the clusters present in both, find weights `v` over `P` so that `Σ v_k e_k f_k` is unbiased for the covariance of the two arms' errors when clusters are independent, whatever each one's variance; they solve `v_k g_k + Σ_h v_h x_h y_h = 1`: `g_k = 1 - x_k - y_k`, `π` the `g_k` least in size, `s_k = π/g_k` (1 where `g_k = π`), `v_k = s_k/(π + Σ_P s x y)`. Apply it to (t,t), (c,c) and (t,c). Reference Normal.
- **It cannot be solved** when an arm has exactly two clusters of unequal share. Then all three moments use `K/(K-1)` over all clusters, and the note says so (ran: `directed.cluster.unadjusted_leverage.two_spanning_unequal`). Another singular layout was not found (read: `cu:102-103`).
- A negative variance makes the relative side `joint_covariance_indefinite` and the additive error null.

## 3. By kind of metric

| Kind | Adjusted methods | Unadjusted |
|---|---|---|
| mean, conversion | §2.1 to §2.3; a conversion is 0/1 with no further rule and no small-count test | plain; `conversion-exact` for small counts; clustered as a ratio |
| ratio | as the decision: the run refuses; as a sensitivity method: warns `skip_unsupported_metric`, the cell is a failed row | plain, or clustered |
| retention | like a conversion once the source gives one value per unit; a panel cannot | plain |
| quantile | the run refuses, whatever the method | refuses |
| capped (`lower_value`, `upper_value`) | applied to each unit's outcome first; the counts go on the row | the same |
| capped at percentiles | the run refuses, whatever the method | refuses |

**Encoding of categories** (`enc:189-299`). One indicator per level seen in that fit's training rows except the reference, the commonest of them (lowest label on ties). A level the fit never saw is scored as the reference and noted (§10). A null gives NaN in every column of the block. A categorical column that has nulls and only one level in training keeps one column, 0 or NaN. Each fit, and the balance table, has its own encoding.

**A learner's contract** (`ovl:942-1087`). Predictions are one-dimensional with one value per row, all finite, and propensities lie in `[0, 1]`. The object made by the factory is new for every model.

## 4. From estimate to row

### 4.1 The relative row (`com:1413-1614`)

`a = tau`, `c = mu_0`. With `num` the contrast's influence on its support `s` and `den` the control mean's on support `h`, each **centred over its own rows**, and `G` the clusters (or rows) of each:

`var(a) = f_s·Σ_G num_G²/N²`, `var(c) = f_h·Σ_G den_G²/N²`, `cov = √(f_s f_h)·Σ_G num_G den_G/N²`, `f = K/(K-1)`, or 1 without clusters.

The sums are exact integers; the square root is taken only when the supports have different numbers of clusters, rounded down to a multiple of `2^-64`. `h = s` for IPTW and AIPW; for DML `h` is the whole cohort. The five numbers go through the joint reference of plain §4.2, steps 2 to 6 with a Normal reference, then its set, geometry, interval and p-value (`res:3588-3641`, `res:3736-3793`). A squared statistic of 1600 or more gives `p = 5e-324`.

Without a representable reference the row keeps `tau/mu_0` as a point, `relative_unavailable_reason`, and the additive side from §4.3.

### 4.2 The additive side

`abs_diff = a`, `abs_se = √var(a)`, bounds `± Z(alpha_eff/2)·abs_se`. It stands beside every relative row.

### 4.3 An absolute row (`value_scale={metric: "absolute"}`)

`lift.value = tau`, `log_mean = tau`, `log_se = se` despite the names, `scale = "linear"`. `se = √(Σψ² - (Σψ)²/n)/n` over the support, or `√(K/(K-1)·Σ_G ψ_G²)/n` with clusters (`com:1288-1333`, `arm:2068-2190`); for DML the divisor is `Σ d²`. It works on influences divided by their largest size when their square would leave the floats. No control mean is computed for DML. A zero error refuses the run.

### 4.4 Test, level, selection

- Interval at `alpha_eff`, p-value by the same reference, verdict as plain §4.1 and §4.2. A margin in the metric's units is judged on the additive side; with clusters it has no p-value.
- Levels (`obsr:154-294`, decisions §3.2): a primary is split over primaries and enrolled treatment arms; a guardrail and an undeclared metric are not.
- Selection (`obsr:347-566`, decisions §3.3): the decision method's secondaries form one family over metrics and arms, sensitivity methods never do. A selected one-sided row is cut at `down(f/2)`, both ends, and then its far end opens (`res:3323-3330`, `res:3394-3459`), clustered or not. In the plain unit a clustered row is cut at `f`.
- A family member that cannot be estimated counts as in decisions §3.4 (ran: `plan.family.gaps`, `directed.family_member_without_treatment_values`).

### 4.5 A Normal prior (`vs:27-68`, `inf:219-335`)

Allowed without clusters, for one scale per shared prior and one kind of method. It never changes the sampling numbers; it adds `posterior_*`.

1. Relative row: refuse when `|mu_0| <= 4·se(mu_0)`, both as the floats the row is made from. Equality refuses (ran: `directed.prior.exactly_four_errors`, where the refusal carries `denominator == 4.0*se`).
2. The data are `r = tau/mu_0` with the error of `(num - r·den)/mu_0` by the formula of §4.3 over the support of `den` (§4.1); for an absolute row, `tau` and `se`. An unadjusted row updates its log ratio instead.
3. Precision-weighted mean and SD of the two Normals; interval at `alpha_eff`; `posterior_prob_favorable` needs a direction and a relative null.

### 4.6 Rows of a run

Estimated rows first, by metric, method (decision first), treatment (defect 14); then failed cells, ordered by the text of their cell key: alternative, estimand, arm, method, method role, metric, value scale. Sensitivity methods add rows with `method_role = "sensitivity"` that enter no family and no verdict.

### 4.7 Omitted confounding (`sens:181-346`)

For a row with `estimand` `ate` or `overlap_subpopulation_ate` on a conversion, relative, fixed: `r = 1 + lift`, threshold `t` (default 1). `B = √max(r/t, t/r)`, `E = B + √(B(B-1))`. The same for the end of the interval nearest `t`; `B = 1` when the interval reaches `t`, null when that end is missing. `B` is the bias factor each of the two marginal risks would need, `E` the smallest pair of equal risk ratios of a confounder with arm and outcome that gives it (after Ding and VanderWeele). Checks run in this order: a lift row, estimand, metric type known, binary, relative, fixed, threshold positive and finite, risk ratio positive.

## 5. State between calls

None of its own. A published artifact keeps unit rows and answers any method later with the numbers of its publication; after the source changes only the definitions route moves; a dropped generation refuses (ran: `state.artifact.sequence`). Exported moments keep no unit rows, so every adjusted method refuses on them.

## 6. Unavailable results

| Condition | What the row says | Ran |
|---|---|---|
| Joint numbers not finite, or beyond the floats | `relative_unavailable_reason = joint_covariance_unrepresentable`; additive side stays | `edge.outcome_scale`, `directed.cluster.far_apart_scales` |
| Rounded covariance not positive semidefinite | `joint_covariance_indefinite` | `directed.cluster.no_variance` |
| `var(a - r c) = 0` at the estimate | `zero_relative_variance`; the point stays | `edge.no_variance` |
| Control mean 0 | no lift, `point_unavailable_reason = zero_denominator`; the set stays | `scale.absolute.zero_baseline` |
| `a/c` beyond the floats | no lift, `point_unrepresentable`; set, p-value and additive side stay | `directed.cluster.far_apart_scales` |
| Control mean near 0 | disconnected set or the whole line, no interval; p-value stays | `scale.relative.weak_baseline` |
| Metric without a value in an arm | failed row `readout.cell.missing_metric_observations` | `edge.metric_gaps` |
| Sensitivity method on a ratio | failed row `readout.cell.unsupported_request` | `plan.ratios` |
| Unadjusted, an arm of one unit or two constant arms | plain §6.3 | `edge.arms`, `edge.no_variance` |

An estimator's refusal (§7.4) stops the whole run, for every metric and method in it. `result.effects` shows the additive interval, and says so, when the relative one has no end.

## 7. Refusals

Class letters: V `InvalidRequestError`, H `UnsupportedRequestError`, C `CapabilityError`, I `IdentificationError`. All ran unless marked read. Codes in §7.2 to §7.4 start with the prefix in the heading's row when they begin with a dot.

### 7.1 Declaring

| Condition | Class and code |
|---|---|
| unknown field; missing field; wrong type; not a listed word; no covariates | V `model.field.unknown`, `.missing`, `.type`, `.literal`, `.length` |
| `min_propensity` outside `(0, 0.5)`, NaN or infinite; `max_smd < 0` | V `model.field.range` |
| `max_smd` NaN or infinite | V `model.field.nonfinite` |
| a covariate twice | V `definition.adjustment_set.adjustmentset_covariates_contains` |
| `allocation_scheme=` on this design | V `design.allocation_scheme.incompatible` |
| `folds` or `outcome_learner` on `iptw`; `covariates` on an adjustment | V `estimation.engine.method.name_iptw_does`, `estimation.engine.method_covariates` |
| a learner that is not callable | V `model.field.type` |
| design fields other than the control and covariates in YAML | `DefinitionError` `definition.experiment.design_tuning_key_not_yaml` |
| any sequential plan | C `sequential.route.unsupported` |
| a relative margin on any metric | H `plan.observational.relative_margin` |
| clusters on a panel; exporting moments of clustered units | C `evidence.cluster_unavailable` |
| a switchback source | V `source.frame.switchback.identification` |

Binding refusals of frames (ids, arms, outcome values) are plain §7.1.

### 7.2 Asking for a run, before unit rows are read, in this order

The order was found by asking for every pair of single faults that fits in one request (`order.py`, 316 pairs, today's package): the earlier row won 307 times, and in the other nine the second fault changes which row applies (clusters turn 6 into its cluster code, a decision that is no adjustment skips 11). Twenty-four of the pairs are saved in `directed.order_of_refusals`.

| # | Condition | Class and code |
|---|---|---|
| 1 | a view other than the whole run in `views=` | `CodedError` `kernel.run.execution_unavailable` |
| 2 | a triggered population; `exploratory_metrics=` on a frame | V `kernel.request.population_scope_only`; C `facade.analysis.exploratory_metrics_source_limited` |
| 3 | an unknown metric in `metrics=` | V `facade.analysis_config.unknown_metric_declared` |
| 4 | `value_scale` as text or a list of names; as a list of pairs | bare `ValueError`; V `readout.value_scale_names` |
| 5 | `estimands=` naming `ate` or `plr_slope` | V `readout.estimands.unknown` |
| 6 | several CUPED covariates: on a capped metric; with clusters; else | H `estimation.engine.cuped_linear_winsorization`, `_cluster`, `_observational` |
| 7 | percentile caps; a quantile under a one-sided plan | C `readout.metric.percentile_winsorization`; H `readout.metric.quantile_alternative` |
| 8 | clusters with CUPED or any `variance_reduction`; clusters with a prior on a selected metric (`req:56-62`) | C `arm.adjustment.cluster_cuped`; C `arm.adjustment.cluster_prior` |
| 9 | `value_scale` naming a metric that is not selected | V `readout.value_scale.unknown_metric` |
| 10 | `estimands=` naming `late` (`itt` is accepted) | V `readout.assignment.estimands` |
| 11 | an adjusted decision on a ratio (`adj:650-671`) | H `estimation.adjust_common.supported_ratio_metric` |
| 12 | a scale that is neither word, or absolute on a ratio or quantile; absolute with a relative null (`adj:677-694`) | V `readout.value_scale.invalid`; V `readout.value_scale.null` |
| 13 | a quantile | H `readout.observational.quantile` |
| 14 | per metric: a relative-lift prior; a Student-t or mixture prior; a prior with adjusted and unadjusted methods; absolute with an unadjusted method (`adj:697-708`) | V `estimation.adjust.prior.type`; V `readout.observational.prior`; V `estimation.adjust.prior.method_scale`; V `readout.adjustment.absolute_unadjusted` |
| 15 | CUPED or an unknown method; `variance_reduction` on an adjustment | H `estimation.variance.registry.no_registered_available`; H `adjust.variance_reduction.unsupported` |
| 16 | saved moments with an adjusted method (order read) | C `evidence.covariate_unavailable` |
| 17 | no treatment arm | V `readout.arms.no_treatment` |
| 18 | one shared prior over relative and absolute metrics (`adj:579-625`) | V `estimation.adjust.prior_interpreted_call` |

### 7.3 Views registered on the experiment

A breakout: H `readout.view.observational`, or C `evidence.breakout_unavailable` when the source has days. Daily or as-of: C `evidence.grain_unavailable` without days, H `facade.analysis.observational_day_axis` with them.

### 7.4 Estimating, per metric and method, in this order

| # | Condition (threshold) | Class and code |
|---|---|---|
| 1 | a covariate that is absent; named like an outcome slot; varying within a panel unit | V `frame.frame_totals.unit_covariate_column`, `…unit_covariate_reserved`; V `frame.frame_panel.unit_covariate_varies` |
| 2 | a windowed or retention metric of a panel | C `source.frame.unit_frame_panel` |
| 3 | a covariate type outside §1.3 | V `estimation.adjust_common.covariate_dtype` |
| 4 | §8: a missing value under `refuse` | I `adjust.identification.missing_covariates` |
| 5 | `pattern` with `aipw`, `dml` | I `….pattern_requires_iptw` |
| 6 | a column with no value (`impute-indicator`, `allow`); an arm without complete cases; an infinity under `allow` | I `….covariate_fully_missing`; I `….complete_case_emptied_arm`; I `….allow_nonfinite_covariates` |
| 7 | `allow` with a default learner | I `….allow_requires_learner` |
| 8 | `N < 2k`; `k < 2`; an arm in fewer than `k` units or clusters; fewer than 2 clusters | V `estimation.adjust_common.needs_least_folds`; V `estimation.adjust_overlap.cross_fitting_needs`; V `….arm_unit_but`, `….arm_cluster_but`; V `….cluster_needs_two` |
| 9 | a training split without an arm | V `estimation.adjust_common.fold_training_split` |
| 10 | the `allow` probe raises; gives a non-finite value | I `….allow_probe_raised`; I `….allow_probe_nonfinite` |
| 11 | more than 20 patterns; a pattern with fewer than 30 rows of `S_a` | I `….pattern_cap_exceeded`; I `….pattern_below_floor` |
| 12 | a learner raises | I `….allow_fit_predict_raised` under `allow`, else its own error |
| 13 | a prediction of the wrong shape; not finite; a propensity outside `[0, 1]` | I `estimation.adjust.learner.prediction_shape`; I `….nonfinite_nuisance`; I `….propensity_out_of_range` |
| 14 | overlap (§2.4) | I `….overlap_gate_refused`; I `….overlap_trim_emptied_arm` |
| 15 | balance above `max_smd` | I `….balance_gate_exceeded` |
| 16 | cluster support (§2.7) | V `….cluster_needs_two`, `….cluster_arm_needs_two` |
| 17 | a prior and a control mean within 4 errors of 0 | V `estimation.adjust_common.statistically_indistinguishable_from` |
| 18 | an absolute row with a zero error | V `estimation.inference.degenerate_data_zero` |
| 19 | unadjusted: an arm in one cluster; a moment beyond the floats | V `estimation.encouragement.cluster.arm_needs_two`; V `estimation.armstats.arm_stats.group_summary_moment` |

Order with two faults, ran in `directed.order_of_refusals`: a missing value before folds, overlap and learners; an absent column and a bad type before missing values; folds before overlap; overlap before balance and cluster support; balance before cluster support and the prior.

**Read, not run** (an earlier check always answers first, or no public input reaches them): `…logisticpropensity_failed_converge` (a covariate whose sum overflows leaves the coefficients at zero and ends in 13; ran: `directed.learner.huge_covariates`), `…fold_would_train`, `…control_group_found`, `…dml_residualized_treatment`, `estimation.adjust.estimate_ate_every`, `estimation.adjust.no_decision_method`, `estimation.adjust.names_metrics_source`, `estimation.adjust.value_scale_*`, `…resolve_value_scales_null_*`, `…predict_called`, `estimation.inference.prior_excludes_cluster_robust_t`, and the shape checks of `_fold_ids`.

### 7.5 Sensitivity

`sensitivity.confounding.` + `risk_ratio_unavailable` (not a lift row; no usable lift), `estimand_unsupported`, `metric_type_unavailable`, `outcome_unsupported`, `scale_unsupported`, `sequential_unsupported` (H); `threshold_invalid`, `ratio_not_representable`, `parent_identity_unavailable` (V).

## 8. Missing covariates (`com:587-707`, `ovl:492-939`)

A cell counts as missing when it is null, NaN or infinite. With none missing every policy gives the same numbers.

1. **`refuse`**: refuses, naming columns and counts.
2. **`impute-indicator`**: a number becomes the mean of the known values over all arms, a category the commonest code (lowest on ties); one 0/1 column `{name}__missing` per incomplete column joins the covariates and the balance table.
3. **`pattern`**, IPTW only: one propensity model per distinct pattern of missing columns, on the columns that pattern has, trained on its rows of `S_a` and scored on all its rows; the pattern with nothing known uses its arm share. The table of balance uses policy 2.
4. **`complete-case`**: drops incomplete rows first; `population` says how many are left. It comes before any trimming.
5. **`allow`**: NaN goes to learners the user supplies. Before fitting, each is tried on 64 rows of standard Normals from `default_rng(0)`, as many columns as the encoded matrix can have, NaN at rows `j mod 3, +3, ...` of every incomplete column `j`, label `row mod 2`. Gates use the imputed copy (§2.5).

## 9. Random procedures

None. The probe above is seeded with 0 and only checks the learner. Results do not depend on row order beyond last digits (ran: `edge.row_order`).

**Folds** (`ovl:81-179`, `cf:112-222`), `k` of them, for units or whole clusters:

1. Rank ids by `(CRC-32 of the UTF-8 text, text)` (ran with ties and text beyond ASCII: `directed.folds.identities`). When every cluster has one unit, units are ranked by unit id.
2. Within each arm, deal the ids that hold only that arm to folds `0, 1, ..., k-1, 0, ...` in rank order.
3. Clusters with several arms follow in rank order. With `share[f, a]` the part of arm `a`'s units already in fold `f` and `part_a` the cluster's own part of arm `a`: among the folds that lack most of the cluster's arms, take the largest `Σ_a (1/k - share[f, a])·part_a`, the lowest fold on ties.

## 10. Reliability notes and diagnostics

| What | Condition | Where |
|---|---|---|
| `estimation.adjust_common.covariate_balance_advisory` | §2.5, some `\|SMD\| > 0.1` | warning |
| `estimation.adjust_common.unseen_level_advisory` | a level scored as a reference (§3): rows and fits, per level | warning, `note` |
| `estimation.engine.small_total_clusters` | fewer than 40 clusters in the comparison | warning |
| `estimation.adjust.skip_unsupported_metric` | an adjusted sensitivity method on a ratio | warning |
| `estimation.adjust.prior_absolute_scale_spans_metrics` | one shared prior over several absolute metrics | warning |
| `readouts.run.cell_refused` | a failed cell | warning |

**`note`**, joined by `"; "`: how missing values were treated; unseen levels; for IPTW whether the covariance includes the fitted model; for DML what its slope averages; clusters; the additive scale.

**Concentration of weights** (`wd:10-36`), IPTW and AIPW, per arm, over units or, summed first, clusters: with `v = w/max w`, the count of non-zero `v`, `ESS = (Σv)²/Σv²` capped at the count, largest share `1/Σv`. For DML and unadjusted rows: `readout.weight_diagnostics.not_applicable`.

## 11. Numerical care that changes outputs

Every estimate, influence and refusal number of the adjusted methods was reproduced to the last bit, because the scripts call the same SciPy, NumPy and BLAS routines in the same order. Over both parts of the proof 270,241 values were compared, 270,190 equal bit for bit, the largest relative difference 1.8e-13 (a clustered unadjusted ratio where one cluster holds nine tenths of both arms).

**The solver.** The propensity model is the one iterative step. Its tolerance is SciPy's default: relative decrease of the objective below 2.2e-9, or largest gradient entry below 1e-5. On the first saved cohort the coefficients stop 1e-6 from the optimum and probabilities 5e-7. Solving the same problem to 1e-13 by Newton's method moves 30,565 values in 133 calls: half of the calls by less than 2e-5 at their worst value, `method.iptw.mean` by 2e-5 in its p-value and `guide.adjustment_set` by 2e-4. It also changes outcomes at exact bounds: `gate.min_propensity.threshold` trims one more unit, `prior.threshold` no longer refuses, `edge.integers_above_2_53` warns. **So a rebuild that wants today's numbers must call the same solver with the same objective**; one that wants the method's exact answer must accept these moves. The comparison tolerance for anything downstream of a propensity is therefore 1e-12 with the same routine and about 1e-3 with another.

Each exact step was replaced by plain float64, one at a time, over every saved call. "Moves" means a relative difference above 1e-12 or a changed label.

| Step | Plain form tried | Saved calls that move | By how much |
|---|---|---|---|
| Difference of means summed at once from anchors and shifts (§2.1, §2.2) | `mu_a - mu_0` from two floats | `edge.outcome_offset`, `edge.integers_above_2_53`, `edge.no_variance`, `state.artifact.sequence` | all digits at offsets near 2^53; 1e-7 on a zero effect; 2e-12 on an interval's end near 0 |
| Weighted means about their first value | `Σ w r/Σ w` | 12 calls: those above, `directed.cluster.no_variance`, `edge.outcome_scale`, `covariate.*` | constant arms stop being constant; 3% of a p-value at outcomes of 1e-160; 2e-10 elsewhere |
| Outcomes taken about their median | about 0 | `edge.integers_above_2_53`, `edge.outcome_offset`, `edge.no_variance` | all digits at 2^53; 5e-7 on a zero effect |
| Ridge response about its mean | about 0 | `edge.outcome_offset`, `edge.integers_above_2_53`, `edge.no_variance`, `directed.cluster.no_variance`, `plan.family.gaps` | constant outcomes get an error of 1e-15 instead of 0, so unavailable cells turn into rows; one refusal disappears |
| Joint covariance in exact integers (§4.1) | float sums | `cluster.too_few`, `directed.cluster.unadjusted_leverage`, `edge.outcome_scale`, `directed.cluster.no_variance` | with two clusters the matrix has rank one and the set collapses to its limit; floats leave ±1e-17 and an end moves by 96%; at 1e-300 rows turn into refusals |
| Set and p-value from exact quadratics (plain §4.2) | floats | `edge.outcome_scale`, `plan.levels` | 4e-4 at 1e-160; 4e-11 at a level of 0.999999 |
| Exact difference and `log1p` of the plain row | floats | `edge.integers_above_2_53`, `edge.outcome_offset` | all digits at 2^53 |
| Log-form SE of the plain row | `√(var/(n mean²))` | `edge.outcome_scale` | 7e-9 at 1e-160 |
| Correctly rounded sums; near-flat update; conversion arms from counts; set ends; log-odds coupling; Student-t quantile by `scipy` or `ppf` | float, or the library | none | under 2e-13 |

The checks are live: a Student-t and Normal quantile off by 1e-12 is reported in 16 calls (and moves last digits in 48), a plain unit count off by one in 44, a unit counted once too often in the adjusted errors in 139, which is every call with an adjusted row except an absolute DML row alone, whose error holds no count.

**Saved values that are rounding noise around zero.** `edge.no_variance`, `linear_in_covariate`: the outcome is an exact linear function of the covariate, so AIPW and DML should report effect 0 with error 0. What is saved is the 1e-6 penalty and rounding: `abs_diff` -4.8e-10 and -3.6e-11, `abs_se` 5.0e-9 and 1.9e-9, `var_a` 2.5e-17 and 3.5e-18, `cov_ac` 4.0e-12 and -1.6e-12, and every lift, bound and p-value made from them. Compare them against `1e-7` of the control mean (3.1), not relatively. The small numbers of `edge.integers_above_2_53` and `edge.outcome_offset` (lifts near 3e-16) and those at scale 1e-300 are real.

**Library routines the last digits depend on:** SciPy `minimize(L-BFGS-B)`, `special.expit`, `logsumexp`-type `logaddexp` of NumPy, `stats.norm.isf`, `.sf`, `.logsf`; NumPy `linalg.solve`, `linalg.pinv`, matrix products (BLAS), pairwise `sum` and `mean`; `zlib.crc32`.

## 12. Published procedures

| Procedure | Source | Deviations |
|---|---|---|
| Ratio-normalised inverse weighting | Hájek (1971); Lunceford and Davidian (2004) for the correction of §2.1 step 6 | separate logits against a shared control coupled by their odds, not one multinomial fit |
| Augmented weighting | Robins, Rotnitzky and Zhao (1994) | the residual term is normalised by its own weights |
| Partially linear DML, pooled over folds ("DML2") | Chernozhukov et al. (2018) | several treatments each against control; the denominator of a relative row is AIPW's |
| Standardised difference | Austin (2009) | unweighted spread |
| Clustered influence, `K/(K-1)` | Liang and Zeger (1986) | the response correction of §2.8 is the package's own and exact, in the spirit of Bell and McCaffrey (2002) |
| Set for a ratio | Fieller (1954), plain §12.3 | Normal reference |
| E-value | Ding and VanderWeele (2016) | square root, because each arm's risk may be biased |
| Effective sample size | Kish (1965) | none |

The names are given from knowledge of the literature; the documents name few of them, and the formulas above are the contract.

## 13. Result fields

Filled beyond the plain row (plain §13). Every field was compared on every recomputed row, except the digests `family_id`, `source_snapshot_id` and `identity_hash`.

| Column | Meaning |
|---|---|
| `estimand`, `value_scale`, `scale` | §2; `relative` or `absolute`; `linear` on every adjusted row |
| `population` | who is left after §8.4 and §2.4, joined by `"; "` |
| `mean_control`, `mean_treat`, `n_control`, `n_treat` | null on adjusted rows; the plain values on unadjusted ones |
| `n_clusters`, `dof` | clusters of the row's support; `dof` only with the t reference of §2.8 |
| `relative_confidence_set`, `relative_unavailable_reason`, `abs_*` | §4.1, §4.2, §6 |
| `weight_definition`, `weight_grain`, `{control,treatment}_weight_{n,ess,max_share}` | §10 |
| `posterior_*` | §4.5 |
| `integrity_status` | `not_applicable` |
| `winsor_*` | cap bounds and how many units each moved, per arm |

`ConfoundingSensitivity` adds `threshold_risk_ratio`, `observed_risk_ratio`, `tipping_bias_factor`, `minimum_equal_association`, the same two for the interval, `interval_level`, `direction`, `assumptions` and the parent row's identity.

## 14. A proposed clean design

*The proposal from before the unit was built. The unit stands in `increment/observational/`. File names and line counts below are the proposal's.*

One unit, `increment/observational/`, also serving `incr.targeting`. The design leads, so `cells` is called once per metric.

**The smallest set of words**, with today's defaults:

```python
incr.Observational(
    adjust=["tenure_days", "plan_tier"],
    method="iptw",  # "aipw"; "dml", whose slope is not the average effect; "unadjusted"
    missing="refuse",  # "indicator", "pattern", "complete", "model" (your learners take NaN)
    min_overlap=0.01,  # the smallest fitted chance of an arm a unit may have
    trim=False,  # True: leave such units out, and say who is left
    max_imbalance=None,  # None: a note above 0.1; a number refuses above it
    folds=5,  # "aipw" and "dml" only
    propensity=None,
    outcome=None,  # a class or function without arguments giving fit, predict
    cluster=None,  # a column; its clusters may hold both arms
)
```

One method per call: today's sensitivity methods are a second call with `design=replace(...)`, so no row needs a method key and no row stands outside its family. `seed` leaves the design: nothing draws, and a seed without effect misleads. `incr.targeting.fit(..., seed=)` keeps its own.

| File | Holds | Lines (est.) |
|---|---|---|
| `__init__.py` | `check`, `needs`, `cells`; `sensitivity` | 170 |
| `encode.py` | category codes, encoding per fit, unseen levels, imputation, patterns (§3, §8) | 230 |
| `models.py` | the two default learners, the learner contract and probe, coupling, folds, the cross-fitting loop (§2.6, §9) | 380 |
| `estimate.py` | cohort, gates, three estimators, exact covariance, cells (§2, §4) | 430 |
| `clusters.py` | §2.8 | 130 |
| `targeting/` | its own note | its own |

About 1,340 lines against 7,613 today for the files named above; the scripts of this proof are 1,934 lines of method including the float variants.

**What targeting needs** (`cate.py`, `estimation/targeting.py`): from `encode.py` the column layout, `Encoding.fit/design`, the object-column rule, the null rule, and the record of unseen levels with its text; from `models.py` both default learners, the learner wrapper that encodes inside each fit, and the learner contract. Its splits are another rule: seeded shuffles within arms (`cf:225-330`), one outer split and `k` folds, and choice among candidates out of fold. Only the placing of clusters with several arms (`cf:192-222`) is shared. So `folds(ids, arms, k, clusters, seed=None)`: `None` ranks by hash as §9, a number shuffles.

**What the core lacks for this unit** (`core/pilot/incr`, as it stands):

1. `design.Observational` has `adjust` and `seed` only; it needs the words above. `spec.to_dict` cannot write a learner: store `"module:name"` and import it in the unit's `load`, or refuse to save such a spec.
2. `Needs.columns` exists but `reading._check_supported` refuses it. `Reading.values` must return the asked columns: numbers with NaN where missing **or infinite**, categories as text. `needs` returns `Needs(columns=adjust, values=True, moments=method == "unadjusted")`.
3. `reading._clusters` refuses a cluster in two arms (`split_cluster`); under this design it must pass, and `Units.cluster` carry it.
4. `compare._cluster_row` holds what §4.1 and §4.2 need but is private, takes its joint numbers from two separate arms and wants a t. It should be split so that a public `joint_row(known, joint, df, diff, test)` takes `(a, c, var_a, var_c, cov)`; `numerics.fieller_p_value` must accept `df=None` for the Normal.
5. `cells.REASONS` lacks a word for `joint_covariance_unrepresentable` and `_indefinite` (proposed `"unresolved_error"`), and one for a prior-free point beyond the floats.
6. `errors.CODES` lacks `no_overlap`, `unbalanced`, `bad_learner` and `too_few_units`; the rest map to `missing_values`, `too_few_clusters`, `invalid_option` and `unsupported`.
7. `_units.UNITS` needs `"observational"`; `_units.NAMESPACES` needs `"observational"` and `"targeting"`.
8. `ResultRow` keeps no metric kind; `sensitivity(result)` takes it from `result.spec.metrics` and the estimand from `extra`.

By the ruling that one metric never refuses the others (`docs/development/core.md`), rows 17 to 19 of §7.4 and an outcome beyond the floats become reasons on their own rows; overlap, balance, missing covariates and learners concern who is compared, so they refuse the call. Today all of them stop the run, so these calls are listed differences.

`Arms.unchecked = "observational"`, `Row.extra` (estimand, population, weights), `Note` and `Cell.cut` fit as they are; `plan.decide` blocks on `allocation_not_checked`, which is defect 13 kept. The unadjusted, unclustered method is `compare.cells` with one note added, exact conversion test included. The row's plain averages `control` and `treatment` should be filled for every method; today adjusted rows leave them null, so that is a listed difference.

## 15. Today's known-truth checks

Read, not run.

| Check | What it knows | Where |
|---|---|---|
| Hand-computed Hájek point and variances, 1e-12 | six units, fixed propensities, lift 15/13 | `tadj:202-225` |
| Hand-computed DML slope and error | four units, slope 3 | `tdml:182-200` |
| Hand-computed clustered score errors, 1e-12 | five units, three clusters | `tacl:392-420` |
| IPTW and AIPW do not depend on the outcome's origin | a 192-unit design with effect 1/2 and known error | `tadj:271-349` |
| DML against `doubleml` PLR, AIPW against its IRM, IPTW against `statsmodels` WLS-HC0, same nuisances | 500 units; points 1e-9; errors 1e-9, AIPW 1e-4 | `tora:78-126` |
| IPTW bias and coverage | lift 0.2, n 2000, 120 draws: coverage at least 0.88, bias under 0.02 | `tadj:1863-1888` |
| AIPW bias, coverage, error against spread, either model wrong, and DML's other target | lift 0.32, n 1500, 100 draws (coverage 400) | `taip:1071-1150` |
| DML bias and coverage | lift 0.2, n 800, 200 draws: 0.91 to 0.99 | `tdml:750-768` |
| Additive scale, all methods, either model wrong | effect 0.3, n 2000, 400 draws: SE/SD 0.90 to 1.10, coverage 0.92 to 0.98 | `tabs:1148-1190` |
| Clustered intervals cover where unclustered ones do not | effect 0, 80 clusters of 20, 400 draws: 0.92 to 0.99 against under 0.70 | `tcov:116-124` |
| `allow` with a capable learner recovers; an additive one is caught by the interaction rows | known missing-at-random design, lift 0.308, n 4000, 30 draws | `tadj:3062-3200` |
| Default learners track the truth | correlation above 0.97, 0.999 | `tlrn:14-28`, `tdml:29-37` |
| Marginal risk ratios, two and three arms, trimmed, clustered | exact risks by segment | `tsen:119-220` |
| Clustered unadjusted covariance against an exact oracle | rationals | `tacl:1505-1527` |
