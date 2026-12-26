# Adjusting for covariates (CUPED): the method

What today's package (`increment/`, tag `answer-key-2026-12-25`) computes when a metric is adjusted for values known before the experiment: one number, several numbers, categories, or a mixture. Written so that it can be implemented without reading that code. The rules were checked by recomputing the saved calls of `pilot/cases/cuped_old.json.xz` from raw inputs with scripts that follow this note only, in `pilot/evidence/cuped/method/`: `scalar.py` (§3.1, §3.2), `mixed.py` (§3.3 to §3.5), `cells.py` (§3.6), `absorb.py` (§3.7), `rows.py` (§4), `evidence.py` and `export.py` (§5.2), driven by `recompute.py` (readings), `direct.py` (estimator calls) and `extras.py` (what the saved calls cannot show). "Ran" means today's package gave the outcome in the saved call named; "read" means the code says so and no call shows it.

`plain` followed by a section means `pilot/features/plain/method.md`. Its rules are used, not repeated: exact sums and centred moments (plain §1.4), the ratio's error (plain §3.2), the unclustered row (plain §4.1), levels and margins (plain §4.3), selection (plain §4.4), row order (plain §4.6), the t quantile (plain §12.1).

**File keys.** Under `increment/`: `cup` estimation/cuped/scalar.py · `enc` estimation/cuped/encoding.py · `mc` estimation/cuped/multicovariate.py · `ci` estimation/cuped/inference.py · `cc` estimation/cuped/cells.py · `ct` estimation/cuped/types.py · `cev` _cuped_evidence.py · `eng` estimation/engine.py · `var` estimation/variance.py · `arm` estimation/armstats.py · `diag` estimation/diagnostics.py · `res` estimation/results.py · `abs` estimation/absorption.py · `abf` absorption.py · `fm` _frame_moments.py · `fv` _frame_validation.py · `fr` frame.py · `src` sources.py · `cfg` _analysis_config.py · `can` _canonical.py · `sm` semantics/models.py · `pas` readouts/_passes.py. Documents: `gcu` docs/guides/cuped.md · `gcp` docs/guides/cupac.md · `rvr` docs/reference/variance-reduction.md. Tests: §15.

**Where the line is drawn.** In scope: summary and panel dataframes, exported moments, fixed horizon, randomized arms. Other units, named only where a rule here feeds them: the same fits computed inside a warehouse (`warehouse_reader`); looks over time (`sequential`; it refits §3.1's slope at each look); effects on compliers (`encouragement` §2.4); planning's correlation (`planning` §1.3); segment selection (`segments`; §5.1 here says how a segment is fitted); posteriors (`bayes`; no mixed row has one); the balance test's use as a health check (`srm_health` §2.5, §2.6); the exact conversion test (`conversion_exact`; a conversion with a covariate never takes it).

**Notation.** `Y` outcome, `N` and `D` a ratio's numerator and denominator, `X` one covariate, `x` a row of `p` encoded columns. `M_Y`, `V_Y`, `C_YX` are an arm's mean, variance and covariance with divisor `n - 1` (plain §1.4). `A` arms, `n_a` units in arm `a`, `N_all` units in all arms fitted. `rnd`, `F`, `fsum`, `eps`, `T(p, v)`, `alpha_eff` as in plain.

**Where the documents and the code disagree** (code and saved outputs win):

| Document says | Code does | Evidence |
|---|---|---|
| `impute-indicator` "fills those values with the pooled observed mean and adds a missingness indicator" (`rvr:956-958`) | It fills them with 0 (`enc:202-287`). The effect, its error and its degrees of freedom are the same for any fill, because the indicator absorbs it; the slope vector and its anchor are not, and two things break (defects 3 and 4) | ran: `multi.missing_indicators`, `directed.constant_covariates_with_missing_values` |
| A changed recipe between looks refuses with `sequential.source.invalid` (`rvr:415-416`) | `sequential.continuation.rewrite` | ran: `sequence.refused_continuations` |
| Mixed CUPED by breakouts on a summary is "source limited" (capabilities-by-entry-point.md, row "Mixed-covariate CUPED × breakouts") | It fits every segment | ran: `combo.breakouts.summary` |
| "Fitted evidence reuses the saved QR fit" (`rvr:1261-1263`) | Replay reads neither the triangular factor nor the right-hand side; only their shapes are checked (`ct:238-304`, `ci:31-60`) | read; ran: `directed.fit_state_validation` |
| A request without evidence refuses with `facade.analysis_config.cuped_linear_moments` for mixed CUPED (`rvr:1255-1258`) | Only when binding. The same request at `run` gives `facade.analysis_config.cuped_linear_covariates`, also when the evidence is there and only the label differs (`pas:53-67`, `cfg:365-407`) | ran: `evidence.replay_methods.format_13.mixed_other_label` |
| The embedded plan "supplies the decision and sensitivity methods" on replay (`rvr:1287-1290`) | Not when a new plan is passed: every method is then dropped and the rows are unadjusted, without a word | ran: `evidence.replay_options.alpha_and_alternative` |

**Behaviour that looks like a defect** (reproduced, not fixed). The reference lane's report lists the first findings (uncoded errors for wrong argument types, codes that do not name a bad covariate value, unprotected evidence, confusing advisories); these are the ones that touch the method.

1. **A mixed ratio's degrees of freedom depend on the unit of the numerator.** The approximation adds the numerator's and denominator's parts as if both had the same variance (§3.5), so revenue in cents and in dollars give different intervals: `dof` 37.76, 36.49, 33.95 and p 0.0709, 0.0712, 0.0718 for a scale of 0.01, 1, 100. Estimate and error are unchanged (ran: `directed.ratio_screens.numerator_unit`).
2. **An adjusted denominator at or below zero stops the whole run** under one covariate (`estimation.variance.metric_group_log`), while the same data under several give a failed cell (ran: `directed.adjusted_means_that_cross_zero.denominator`, `.denominator_one_method`).
3. **A covariate with one observed value and gaps** fails `rank_deficiency` when the value is 4 and fits when it is 0, because the gaps are filled with 0 and the column repeats its indicator (ran: `directed.constant_covariates_with_missing_values.four:impute-indicator`, `.zero:impute-indicator`).
4. **The 0-fill loses digits** for a covariate far from zero: at an offset of 1e6 today's standard error is off by 1.7e-11 relative; a fill with the mean loses nothing (`extras.py`).
5. **Edited evidence replays silently** (§5.3).
6. **A file the package wrote cannot be read back** when a slope in it is infinite: `artifact.digest.nonfinite` (ran: `directed.export_edges.covariate_subnormal`).
7. **Mixed rows show no counts and no arm means** (`n_control`, `n_treat`, `mean_control`, `mean_treat` are null, §4.2), though a segment's row shows the counts.
8. **One covariate and a list of one covariate differ with three arms.** `cuped` fits each treatment against control, the mixed method all arms together (§3.1, §3.4), and their errors and degrees of freedom differ even with two arms.
9. **A covariance is rounded where the variances beside it are exact** (§3.2 step 4). When numerator and denominator are both almost lines in the covariate, the printed error is rounding: 6.6e-7, where the last bit of one product moves it to 1.2e-6 (ran: `directed.ratio_screens.both_follow_the_covariate_nearly`). Near this case 250 of 6,000 made-up ratios refuse the whole run, `estimation.engine.ratio.negative_variance`, though nothing is wrong with the data (`bound_search.py`, on this note's rules).
10. **A sensitivity cell stopped by a guard loses its reason**: `readout.cell.unsupported_request`, `no_estimate_returned`, where the decision cell says `estimation.engine.lift_guard`; it also loses its notes (ran: `unavailable.constant_covariate.outcome_is_constant`).
11. **`unavailable_cell_count` counts every failed cell of the arm** while `required_cell_count` and `available_cell_count` count decision cells, so 1 available and 2 unavailable make 2 required (ran: `scalar.missing_policy_per_method`).
12. **Outcomes with both signs near the float limit** give NaN in a mixed fit where the numbers exist (ran: `directed.mixed_extremes.outcome_cancelling_extremes`).
13. **`fit_predeclared_adjustment` fills a missing covariate with the mean** without being asked (ran: `combo.sequential_predeclared.fit_refusals.missing_covariate`).
14. **A covariate whose pooled squares pass the float range refuses the run**, also when each arm's are fine (ran: `directed.imbalance_statistic_past_float_range.covariate_square_past_float_range`).

15. **A lift past the float range takes its difference's test with it**: the row shows a good `abs_diff` and `abs_se`, and `failure_code = evidence.p_value.unavailable` (ran: `directed.lift_past_float_range.lift`).

## 1. The data

### 1.1 Ways in

| Way in | What this unit reads |
|---|---|
| `from_frame(shape="summary")` | one row per unit; the covariate columns stand beside the outcome |
| `from_frame(shape="panel")` | one row per unit and day; outcomes are summed per unit (plain §1.1), each covariate must be the same on all of a unit's rows (`fr:2377-2420`) |
| `from_moments` | §5.2 |
| definitions, artifacts | `warehouse_reader`; the covariate is the unit's total before exposure |

### 1.2 Covariates and methods

A covariate has a name (its column), a kind (`continuous` or `categorical`) and a missing-value policy, `refuse` by default (`sm:1889-1894`). A bare name is `continuous`, `refuse`. Two methods use covariates (`sm:2223-2257`):

| Method | Covariates | Policies |
|---|---|---|
| `Method.cuped` ("one covariate") | exactly one, continuous | `refuse`, `zero`, `impute` |
| `Method.cuped_multicovariate` ("mixed") | one or more, any kinds, names distinct | `refuse`, `impute-indicator` |

A metric has one decision method and any number of sensitivity methods, each with its own covariates and policies; labels must be distinct. `run(decision_method=)` and `run(sensitivity_methods=)` replace the metric's; `None` keeps them. A model's prediction (CUPAC) is a continuous covariate and nothing more (`gcp:126-140`; ran: `guide.cupac_dataframe`).

### 1.3 Reading a column

1. A fixed cap or floor clips the outcome first; the covariate is never clipped (ran: `combo.winsorization`).
2. A continuous column must be stored as a number, a Boolean (0 and 1) or a decimal; a column of objects is read value by value. Text, dates and categories refuse, numeric text included (`fv:789-826`). Null and NaN both mean missing.
3. A categorical value must be a string (`enc:290-300`); numbers and Booleans refuse when the fit runs. The missing level is a value of its own, never equal to any string.
4. Missing covariates are filled per method (§8), over all units, before a metric leaves out units without an outcome.
5. A metric then takes its units by plain §1.3 and §8, and each unit brings its covariates.

### 1.4 Moments with a covariate

Each arm's moments (plain §1.4) get four more numbers, from the same units: `ref_x = fsum(X)/n`, `cx1`, `cx2` and `cxy`, sums of residuals and of their products; a ratio adds `cxden`. Every sum is correctly rounded from float products, so row order never shows. Then `M_X = ref_x + cx1/n` and `C_YX = (cxy - (cy1/√n)(cx1/√n))/(n - 1)`; `V_X` likewise, not below 0.

## 2. The variants

| Asked for | Estimator | Error and reference | Row |
|---|---|---|---|
| one number | §3.1, each treatment with control | variance of the adjusted outcome per arm; Welch t | §4.1 |
| one number, a ratio | §3.2, one slope per component | delta method on adjusted moments; Welch t | §4.1 |
| several numbers, categories, gaps marked by an indicator | §3.3 to §3.5, all arms in one regression | HC2 with fitted slopes and fitted anchor; Bell-McCaffrey t | §4.2 |
| categories only, from an exported file | §3.6, the same regression on counted cells | the same numbers | §4.2 |
| a factor absorbed (`absorb_factor`) | §3.7 | clustered by level; t with levels - 2 | none |

## 3. The estimators

Mean and conversion follow §3.1 or §3.4 alike: a conversion is a 0/1 mean here. A ratio follows §3.2, or §3.4 with two outcomes.

### 3.1 One covariate, a mean

Inputs: the moments of control `c` and one treatment `t`.

1. **Slope** (`cup:404-447`). `theta = (Σ_a C_YX,a / n_a) / (Σ_a V_X,a / n_a)` over the arms with `V_X > 0`, added control first, in floats. No arm varies: no slope, code `estimation.cuped.covariate_zero_variance`. It is the slope that makes the variance of `M_Y,t - M_Y,c` adjusted by it smallest, with the moments taken as known. Before use, each arm must satisfy Cauchy-Schwarz: `|(n-1) C_YX| <= root · (1 + (4 + √n) eps)` with `root` the product of the roots of the two sums of squares; when one of them is 0, `|(n-1) C_YX| <= (4 + √n) eps` times the other (`arm:314-365`, codes in §7.2).
2. **Residual variance at a slope s** (`cup:287-333`). `q(s) = V_Y - 2 s C_YX + s² V_X`, exact over the stored floats, rounded once. A deficit up to `(4 + √n) eps (V_Y + 2|s C_YX| + s² V_X)` is 0; more refuses `estimation.cuped.cuped_adjusted_variance`.
3. **Adjusted mean and difference** (`cup:235-262`). `X̄ = Σ n_a M_X,a / Σ n_a` over the two arms; `mu_a = rnd(M_Y,a - theta (M_X,a - X̄))` and `diff = rnd((M_Y,t - theta M_X,t) - (M_Y,c - theta M_X,c))`, all exact until the last step. The anchor `X̄` cancels in the difference. `se_a = √q_a(theta) / √n_a`.
4. **Log ratio** (`eng:2935-2969`). `L` as in plain §3.1 from `diff` and `mu_c`. The anchor does not cancel here and is itself estimated, so each arm is read at its own slope (`cup:349-374`): with `j_t = 1/mu_t`, `j_c = -1/mu_c`, `n = n_t + n_c` and `k = j_t (n_c/n) - j_c (n_t/n)`,
   `s_t = theta k / j_t`, `s_c = -theta k / j_c`, `se_log,a = √q_a(s_a) / √n_a / mu_a`.
   With equal adjusted means both slopes are `theta`.

The error treats `theta` as fixed. It is fitted from the same outcomes; §15 says how much that costs in small samples.

### 3.2 One covariate, a ratio

1. **Two slopes** on the same `X`: `theta_N` from `N`, `theta_D` from `D`, each by §3.1 step 1 with its own check. Both adjusted components use the same `X̄` (`cup:491-560`).
2. **Points.** `R_a = N_a / D_a` from the exact adjusted components; `diff = rnd(R_t - R_c)`; `L` is the log of the exact cross ratio (plain §3.2).
3. **Slopes per projection** (`cup:571-637`). For the log ratio an arm's derivatives are `(1/N, 1/D)`; for the difference `(1/D, (N/D)/D)`. Write them `(a_t, b_t)` and `(a_c, b_c)`. Apply §3.1 step 4's formula to the numerator with `(j_t, j_c) = (a_t, -a_c)` and to the denominator with `(-b_t, b_c)`. When a denominator derivative is 0 (`N = 0` in the difference), use one slope on the numerator that carries both: `dot_t = a_t theta_N - b_t theta_D`, `dot_c = -a_c theta_N + b_c theta_D`, `kappa_t = -dot_t + (n_t/n)(dot_t + dot_c)`, `kappa_c = -dot_c + (n_c/n)(dot_t + dot_c)`; the numerator's slopes are `-kappa_t/a_t` and `kappa_c/a_c`, the denominator's 0.
4. **Moments at those slopes** (`cup:639-716`). `V_N` and `V_D` by §3.1 step 2; `cov = C_ND - s_D C_NX - s_N C_DX + s_N s_D V_X`, in floats, left to right, the last product taken in that order.
5. **Errors** by plain §3.2 with these five numbers (adjusted means in place of raw ones). Because `cov` is a sum of larger terms, the screens allow for its rounding: with `B = 4 [(V_N + M_N²)(V_D + M_D²) + s_D² V_N V_X + s_N² V_X V_D + (s_N s_D V_X)²]`, raw values inside (`cup:667-687`), and `r = (12 + √n) eps`: where a variance is not positive, `cov²` may reach `r²` times the larger of the raw product and `B`; else it may reach `(√(V_N V_D) + r √B)²`; and a negative quadratic with `q² <= (2ab r)² B` is 0 (`var:183-252`, `var:278-314`). Without `B` ordinary data refuse (ran: `directed.ratio_screens.both_follow_the_covariate_nearly`).

### 3.3 Several covariates: the columns

Covariates in declared order (`enc:90-199`). Each gives:

- **Continuous** (`enc:202-287`). Missing values become 0. A column that is then constant over all units is dropped. Otherwise one column, named as the covariate. For the arithmetic, subtract one value per arm (its first observed value) and divide by the largest size left; neither changes any result, and the subtracted values are put back when arm means are compared.
- **Categorical** (`enc:290-356`). Levels are sorted, the missing level last. The reference level is the most common, the first one on a tie. One level: dropped. Every level needs at least 2 units in every arm. Each other level gives a 0/1 column `name['level']`, or `name[<typed-missing>]`.
- **Indicators**, after all other columns: one 0/1 column per distinct pattern of gaps among the continuous covariates marked `impute-indicator`, named `missing[a,b]` after its owners; a pattern present in every unit gives none.

### 3.4 The regression

All arms are fitted together, each with its own intercept and one shared slope vector (`mc:895-1247`). A ratio is two outcomes `f` on the same design. Write it for rows that stand for `m` units each (a unit has `m = 1`; §3.6 uses the rest).

1. Centre `x` and each outcome within arms: `x̃ = x - x̄_a`, `ỹ = y - ȳ_a`. One unit of arm `a` has weight `w_a = 1/(n_a (n_a - 1))`.
2. `S = Σ m w x̃ x̃'`, `beta_f = S⁻¹ Σ m w x̃ ỹ_f`. With one column this is §3.1's slope over all arms. Solved by an orthogonal factorization of the columns scaled to unit length, never by inverting `S`.
3. **Rank.** A column with no spread within any arm refuses `rank_deficiency` with all such columns and no partners. Then pivoted QR of the scaled columns: a squared pivot at or below `p · eps` refuses, naming the next pivot's column and, as partners, those before it.
4. `anchor = Σ (n_a/N_all) x̄_a` and `mu_f,a = ȳ_f,a - beta_f'(x̄_a - anchor)`, residual `e = ỹ - x̃'beta`.
5. **Leverage** of one unit: `h = 1/n_a + w_a x̃'S⁻¹x̃`. Refuse `residual_df` when `N_all - A - p <= 0`, then `leverage` when the largest `h` reaches `1 - 1e-8`.
6. **Support.** Refuse `support_region` when any of these exceeds its bound, listing each that does, in this order (`mc:1160-1199`, `ci:20-24`): `p` 203; levels of one category 200; `p / min n_a` 0.20; largest `h` 0.45; for a ratio, the largest over arms of the raw denominator's relative error `√(V_D/n)/M_D` 0.15.

A ratio's arm with a raw denominator mean at or below 0 is taken out before the fit and fails alone; if it is control, or no treatment is left, nothing is fitted (`eng:3815-3860`).

### 3.5 Errors and degrees of freedom of a projection

A projection is a smooth function `g` of the adjusted means, with derivatives `J_f,a`:

| `g` | Derivatives |
|---|---|
| difference of means | `+1` at `t`, `-1` at `c` |
| log ratio of means | `1/mu_t`, `-1/mu_c` |
| log ratio of ratios | numerator `1/N_t`, `-1/N_c`; denominator `-1/D_t`, `1/D_c` |
| difference of ratios | numerator `1/D_t`, `-1/D_c`; denominator `-R_t/D_t`, `R_c/D_c` |

**Error** (`mc:313-364`). With `d_f = Σ_a J_f,a (x̄_a - anchor)`, each row has

- the weight of a unit's own deviation, `A_f = (J_f,a/n_a - w_a x̃'S⁻¹ d_f) / √(1 - h)`;
- `b = Σ_f [A_f e_f + (Σ_a J_f,a / N_all) x̃'beta_f]`, whose second part is the anchor's own error: it is 0 for differences of means and not for ratios.

`se² = Σ m b² + Σ A'CA`, with `C` the row's cross products of outcomes about its mean (0 for a unit). This is HC2: each residual is divided by `√(1 - h)`. The slopes' error is inside, through `S⁻¹d`.

**Degrees of freedom**, Bell and McCaffrey (`ci:253-265`, `ci:331-487`). Take the design `Z` (arm intercepts, then `x̃`) with weights `W`, `H = Z(Z'WZ)⁻¹Z'W`, and the diagonal `D_f` of `A_f`. `K_f = D_f (I - H)(I - H)' D_f`, and

`dof = (Σ_f tr K_f)² / Σ_f tr K_f²`,

over the outcomes the projection uses, with `J` in the metric's own units (defect 1). Never form `K` (`N_all` by `N_all`): with `q` the orthonormal rows of `√W Z`, `k = A + p`, `F = [q √w A, q A/√w]`, `s2 = Σ m A²`, `s4 = Σ m A⁴`, `G = Σ m F'F`, `G2 = Σ m A² F'F`, `U = Σ m w q'q` and `L = [[0, -I], [-I, U]]`: `tr K = s2 + tr(LG)`, `tr K² = s4 + 2 tr(L G2) + tr(LGLG)`. If both traces are 0 the value is 1.

**Interval**: `g ± T(alpha_eff/2, dof) se`; any part that is not finite refuses `nonfinite_projection` (`ct:81-94`).

### 3.6 Joint cells

With categories only, units with the same categories in the same arm share a design row. A table of cells holds, per arm and pattern: the count `m`, the outcome sums about the arm's mean, and the cross products `C` about the cell's own mean, all correctly rounded, each arm's outcome divided by a power of two above its Euclidean norm (`cc:31-147`). §3.4 and §3.5 on these rows give the per-unit answer: the saved pairs agree to 1.4e-14 (ran: `estimator.categorical_cells`).

**Merging** two tables of the same request (`ct:558-694`): add the counts; the new arm mean `r` is the exact total over the count, rounded; each part's cell mean is moved to `r`; `C = C_1 + C_2 + (m_1 m_2/(m_1 + m_2)) g g'` with `g` the difference of the two cell means. All exact until each number is rounded once. Refused `merge_precision` when rounding of the parts could show: `2^-49 √(n Σy²) > 2^-36 |Σy|`, with `Σy²` enlarged by its own rounding bound `gamma = 128 n u / (1 - 128 n u)` times the sizes added (`ct:697-750`). Merging three parts in another order agrees to 1e-14, not to the bit.

### 3.7 Absorbing a factor

`absorb_factor(rows, factor=, control=, pooling=)` takes moments per level and arm (`abf:116-205`, `abs:215-410`). Levels with fewer than 2 units in an arm are left out; at least 3 must stay. With `k` levels, `m_g` units and treated share per level:

- `s² = ` pooled within-cell variance; `tau_w` the within-level difference weighted by `n_t n_c / m_g`; level means less `tau_w` times the treated share give the between variance `b²` by moments, at least 0;
- `lambda_g = m_g b² / (s² + m_g b²)` (`partial`), 1 (`hard`) or 0 (`none`);
- least squares of `y` on an intercept and treatment after removing the share `lambda_g` of each level's mean, error clustered by level with factor `k/(k - 1)`, interval `T(alpha/2, k - 2)`.

The rebuild replaces it with the factor as a categorical covariate. They answer the same question with the same estimate when arms are balanced within levels, and different errors: the absorbed one lets the effect vary between levels and treats levels as a sample, the covariate treats levels as fixed and units as independent. Effects may still differ between these levels: the covariate's answer is about these stores, not about stores in general. The absorbed error is smaller in the table only because it is estimated from few levels: both methods return the same estimate, so both have the same true error, `√(2/n)` per arm here (0.0745, 0.0913, 0.1291), which the covariate's error is close to. From `directed.absorbed_factor_beside_a_categorical_covariate` (true effect 0.6, additive):

| Levels × units per arm | Effect: absorbed, covariate | Error: absorbed, covariate, unadjusted | Reference: absorbed, covariate |
|---|---|---|---|
| 45 × 8, levels differ | 0.51610, 0.51610 | 0.0660, 0.0737, 0.1511 | t(43), t(674) |
| 45 × 8, no difference | 0.51610, 0.51610 | 0.0660, 0.0737, 0.0733 | t(43), t(674) |
| 12 × 20 | 0.62516, 0.62516 | 0.0766, 0.0998, 0.1200 | t(10), t(467) |
| 12, unequal shares | 0.61066, 0.61066 (7e-6 apart) | 0.0871, 0.0970, 0.1323 | t(10), t(484) |
| 3 × 40 | 0.94724, 0.94724 | 0.0683, 0.1358, 0.1411 | t(1), t(236) |
| 2 × 40 | refuses, 0.65624 | none, 0.1566, 0.1802 | none, t(157) |
| 45, one level without treated units | 0.51836, fails `level_support` | 0.0675, none, 0.0984 | t(42), none |

Two things are lost: an error that allows the effect to vary by level (the design's `cluster=` is not the same thing: treatment is assigned within levels here), and dropping a level that lacks an arm instead of failing.

### 3.8 What the rebuild does otherwise

**Rare gaps.** An indicator of one or two units gives one of them a leverage of about 1/2 or 1 and is never made. Of the others one is left out when a unit has a leverage above 0.45 and more of it from the indicators than from the covariates themselves: the indicator that raises that unit's leverage the most by itself (the square of its row in the column less what the other columns explain of it, over the sum of these squares). Then the regression is fitted again. An outlier that also has a gap is therefore `high_leverage` and costs no indicator. The units stay: a number has the mean of the values in the fit, a category its most common level (the first by name on a tie). A category's gaps are one more indicator, shared with the numbers missing for the same units, and not a level that needs 2 units in every arm. The note `covariate_gap_filled` names the covariates whose gaps lost their indicator; `covariate_filled` counts the gaps, whatever became of them.

It is sound because the choice reads covariates and arms, never outcomes, and a fill that is the same rule in both arms leaves the comparison randomized. With equal arms the choice turns on the number of gaps alone, so nothing is biased. With unequal arms it turns on how many fell in the small one, which biases a little if units with a gap have other outcomes. Simulated, 20,000 tables a row, nominal miss 5% (Monte Carlo error 0.15 points), two covariates of which one has gaps at random; "shift" is how far the outcomes of units with a gap lie from the others, in standard deviations of the noise:

| Units | Chance of a gap | Shift | Misses: difference, lift | Bias | The same with every gap filled by the mean |
|---|---|---|---|---|---|
| 50, 50 | 2% | 5 | 4.9%, 4.9% | -0.001 | |
| 50, 50, a category | 2% | 5 | 4.7%, 4.8% | -0.004 | |
| 50, 50, skewed noise | 2% | 5 | 4.6%, 4.8% | 0.000 | |
| 1,000, 1,000 | 0.1% | 5 | 5.0%, 5.0% | 0.000 | |
| 30, 300 | 3% | 0 | 5.2%, 5.1% | 0.001 | |
| 30, 300 | 3% | 1 | 5.1%, 5.0% | -0.007 | |
| 30, 300 | 3% | 5 | 3.5%, 3.5% | -0.040 | 5.4%, 5.3%, bias -0.004 |
| 500, 10,000 | 0.2% | 5 | 4.8%, 4.9% | -0.002 | 5.1%, 5.1%, bias 0.000 |

**Leverage** above 0.45 without a gap at fault is `high_leverage`, and names the covariate in which the unit alone would weigh the most; `p / min n_a` above 0.20 is `too_many_covariates`. With no column left, all covariates being constant, there is nothing to bound: the row is the plain comparison, with these degrees of freedom, also for two units in an arm (simulated, 4,000 tables each: 0 to 4.8% misses with 2 units beside 2, 5 or 50). A secondary withheld for either counts as one that is not selected: leverage depends on the covariates and arms alone, so its withholding says nothing of the effect.

**Rounding.** An error is 0 when it is at most `64 eps` times what its terms would give if each unit's part were as large as the outcome and the explained part themselves (root mean squares, not centred). A difference that is as small beside an error of 0 is 0, and the row is `zero_variance`: without that the lift would still have the error of the anchor. The same holds for one covariate, where the variance comes from moments and is known only to about `8 eps` of its terms; noise below about 1e-7 of the outcome's spread therefore reads as none there. An effect without any noise keeps its lift. None of 3,000 tables with an exact outcome gave a finding, at scales 1e-6 to 1e9 and offsets to 1e10; noise of 1e-5 of the covariates' spread is still seen.

## 4. From estimate to row

### 4.1 One covariate

Plain §4.1 in full, with §3.1's or §3.2's numbers: the same guards in the same order (adjusted means not positive; an error of 0; `hypot >= 0.5`), Welch degrees of freedom on both scales, the near-flat update, the additive interval, the decision. Differences:

- `mean_control`, `mean_treat` are the raw means and `n_*` the raw counts.
- A ratio checks the raw denominators first (cell failure), then the adjusted ones (whole run, defect 2). The additive side is computed before the numerators are looked at, so a non-positive one withholds the lift only.
- A ratio's denominator note, and the rule that a withheld lift needs a precise denominator (plain §6.1), use the adjusted precision of §10.1.
- A selected conversion keeps this route; it never switches to the exact test.

### 4.2 Several covariates

One fit per metric and method, then one row per treatment (`eng:4152-4326`), at `alpha_eff`:

- `abs_diff`, `abs_se` (null when 0), `abs_lb`, `abs_ub` from the difference; `lift = expm1(g)`, `lb`, `ub`, `log_mean`, `log_se` from the log ratio; `reference_kind = "t"`, `reference_df = dof =` its own degrees of freedom, `abs_reference_df` the difference's.
- No guard on a noisy mean, no near-flat update, no counts, no means, `note` null.
- An adjusted mean at or below 0 leaves the difference: `scale = "linear"`, `relative_unavailable_reason = nonpositive_arm_mean`, the test on the difference (plain §6.1's rule for a withheld lift). A lift that no float holds is `relative_unrepresentable` and has no test. When the difference is unavailable too, the cell fails with the projection's code.
- A lift whose bound alone has no float keeps its point and test and loses `lb`, `ub`, `level`; `relative_error_code` says why.
- `log_se = 0`: `p_value` null with reason `estimation.results.lift.liftestimate_log_se`, `stat_sig` from the interval (`res:3000-3006`).
- A selected secondary's row is cut again from the same estimate, error and degrees of freedom.

### 4.3 Roles, levels, selection, order

As plain §4.3, plain §4.4 and plain §4.6, without change. Every method of a cell is a row; only the decision method's row is a member of a family.

## 5. State between calls

### 5.1 Segments and panels

A segment is fitted on its own units alone: its own slopes, levels, reference levels and support checks. One thing comes from outside: `impute` fills with the mean of the whole experiment (ran: `combo.breakouts.missing_in_one_segment_imputed`; filling with the segment's mean gives an error of 0.343 for 0.352). A segment whose fit refuses fails alone. The segment column cannot also be a covariate (`frame.validation.breakout_overlaps_metric`).

### 5.2 Exported evidence

**When** (`cev:974-1007`). A file stays in plain's format 12, the covariate's moments on its ordinary rows, while every metric has at most one distinct one-covariate request and no mixed one. Otherwise format 13: ordinary rows without covariate moments, and one evidence row (`record_kind = "cuped_evidence"`) per metric and distinct request: first the one-covariate ones, then those of categories only, then the rest. Two methods that differ only by label share one.

**Payload** (`cev:168-192`): canonical JSON of `version` 1, `kind`, `metric`, `method` (without its label), `population`, `trigger_name`, `breakout` null, `source_sha256`, `evidence`. Canonical means keys sorted by UTF-16 units, no spaces, `-0` as `0`, floats as JavaScript prints them (exponent form below 1e-6 and from 1e21) (`can:95-165`). `source_sha256` is the SHA-256 of the canonical JSON of the file's `source_identity`.

| Kind | Holds | Replay does |
|---|---|---|
| `scalar_moments` | §1.4's numbers per arm, the covariate's name and policy | §3.1 or §3.2 again |
| `categorical_cells` | §3.6's table | §3.4 and §3.5 again |
| `fitted_multicovariate` | the finished fit: identity, arms, withheld arms with their refusals, counts, layout, adjusted means, slopes, scatter of `x`, largest and total leverage; per projection its value, its error, and `s2, s4, G, G2, U` | takes values and errors as they are, forms `dof` from the reductions, repeats the support check of §3.4 step 6 on the saved numbers |

A fit's projections cover all ordered pairs of arms: the difference, the log ratio when both means are positive, and for a ratio its two scales when all four are (`ci:267-289`). In a file the columns are centred on arm means and divided by a power of two above their norm (`enc:79-87`), so numbers of a local fit and a saved one differ in representation, not in result.

**Reading.** A replayed metric that names no method takes the file's decision and sensitivity methods, unless a new plan is passed (table at the top). A request is matched by everything but its label; at `run` a mixed request must also carry a label the metric already has. Formats 10 and 11 name no covariate: their one set of moments serves any single request, whatever name or policy it states.

### 5.3 What a saved result must carry to refuse an edit

Checked today: shapes and types; arms and counts against the ordinary rows; that evidence names the same source, method and arms as its envelope. A digest of each payload is computed when it is read and compared with nothing (`cev:708`, `cev:805`). So these edits replay without a word:

| Edit | Standard error |
|---|---|
| one power-of-two exponent in the cells | 0.626 becomes 3.759 |
| the cells' cross products set to 0 | 0.626 becomes 0.157 |
| a fit's saved squares times 4 | 0.158 becomes 0.317 |
| a fit's adjusted mean | unchanged; the row disagrees with its own evidence |

(ran: `evidence.categorical_envelope_contents`, `evidence.fitted_envelope_contents`, `evidence.scalar_envelope_contents`.) No test of consistency can catch them: other data would give those numbers. What is needed is **one digest over everything a replay reads** (all rows and all evidence, as canonical text, not each payload alone, so that parts of two files cannot be combined), written when the file is saved, recomputed when it is read, and refused on a difference before any number is used. It protects against accidents and hand edits, not against someone who recomputes it; that would need a signature, and no one asked for one.

## 6. Unavailable results

Rows without a lift follow plain §6.1, plus §4.2's `relative_unrepresentable`. Failed cells (`failure_code`; `eng:3688-3709`), all others of the run standing:

| Code | When |
|---|---|
| `frame.validation.metric_covariate_column` | one covariate, `refuse`, a unit without a value, whatever the metric |
| `frame.validation.metric_covariate_impute_all_null` | `impute`, no value at all |
| `estimation.cuped.covariate_zero_variance` | no arm of the pair varies in `X` |
| `estimation.armstats.arm_stats.least_compute_metric`, `estimation.variance.ratio_moments_least_two_units` | an arm of one unit |
| `estimation.variance.ratio_moments_nonpositive_denominator_mean` | a ratio's raw denominator mean at or below 0, both methods |
| `estimation.engine.lift_guard` | plain §4.1's guards when the additive side is unavailable too |
| `estimation.cuped_linear.` + `missing_refused`, `level_support`, `rank_deficiency`, `residual_df`, `leverage`, `support_region`, `arm_counts`, `invalid_arms`, `nonfinite`, `nonpositive_component`, `nonfinite_projection` | §3.3 to §3.5; the whole metric fails for this method, every arm alike |

Context carries the numbers: `missing_refused` `name`; `level_support` `column`, `level`, `counts` by arm; `rank_deficiency` `columns`, `partners`; `support_region` `violations` as `(what, value, bound)`; `leverage` `row`, `leverage`. The recomputation compares them.

A failed decision cell stays in its family as a sure non-rejection (ran: `combo.multiplicity.decision_cell_unavailable`).

## 7. Refusals

### 7.1 Declaring and binding

| Code | When | Shown by |
|---|---|---|
| `definition.method.covariates` | §1.2's table broken | `refusal.declarations` |
| `estimation.engine.method_covariates` | the same, through `Method.` constructors | `multi.missing_policy.categorical:impute` |
| `estimation.engine.method_names_unique` | two methods, one label | `refusal.declarations` |
| `estimation.engine.method.name_without_variance`, `definition.method.methodspec_name_cuped` | a method named `cuped` that is not | `refusal.declarations` |
| `frame.metric.cuped_does_apply`, `frame.metric.cuped_linear_supported_metrics` | a quantile or retention metric | `refusal.declarations` |
| `frame.metric.declares_cuped_method` | one-covariate method without a covariate on a frame | `refusal.declarations` |
| `conversion_inference.finite_sample.cuped` | the exact test asked for beside a covariate | `refusal.declarations` |
| `definition.experiment.covariate_binding_exactly_one` | a definitions binding with both or neither source | `refusal.declarations` |
| `model.field.*` | a wrong field, type or word | `refusal.declarations` |
| `source.frame.metric_missing` | no such column | `refusal.columns` |
| `frame.validation.covariate_not_numeric` | §1.3 step 2; the unit, arm or date column too when it is text | `refusal.columns` |
| `facade.analysis_config.covariate_binding_conflict` | one name, two kinds, in one metric | `refusal.columns` |
| `source.frame.cluster_capability` | a covariate with clusters | `refusal.unsupported_options` |
| `frame.validation.from_unit_panel` | a covariate on a windowed or retention metric of a panel | `ingress.panel_rules` |
| `source.frame.switchback.metric` | a covariate in a switchback frame | `ingress.switchback_refuses` |
| `sequential.route.unsupported` and others | unit `sequential` | `refusal.unsupported_options` |

### 7.2 Running

| Code | When | Shown by |
|---|---|---|
| `frame.frame_panel.unit_covariate_varies` | a unit's covariate changes between days, missing counted as a value | `ingress.panel_rules` |
| `frame.moments.metric_type_conversion` | a panel's conversion sums past 1 | `ingress.panel_rules.conversion` |
| `estimation.cuped_linear.covariate_kind` | a category that is not text | `refusal.columns` |
| `estimation.armstats.arm_stats.partial_family_missing` | an infinite value of `X` | `refusal.values` |
| `estimation.armstats.arm_stats.cross_field_finite` | squares of `X` past the floats, in an arm or pooled | `refusal.values`, defect 14 |
| `estimation.armstats.arm_stats.group_summary_moment` | squares of the outcome past the floats | `edge.magnitudes` |
| `estimation.cuped.cuped_adjusted_variance` | §3.1 step 2 | `edge.magnitudes.outcome_1e-300` |
| `estimation.armstats.cross_moment_violates`, `.cross_moment_materially` | §3.1 step 1's check | `directed.moments_with_wrong_roles` |
| `estimation.variance.metric_group_log` | defect 2 | `directed.adjusted_means_that_cross_zero` |
| `estimation.variance.non_finite_moment` | an infinite slope in §3.1 step 2 | `directed.lift_past_float_range.lift_scalar` |
| `estimation.engine.cuped_linear_winsorization`, `readout.metric.percentile_winsorization` | a cap at a percentile, mixed or one covariate | `combo.winsorization` |
| `estimation.engine.cuped_linear_encouragement`, `.cuped_linear_observational`, `estimation.variance.registry.no_registered_available` | the design does not take the method | `refusal.unsupported_options` |
| `kernel.request.population_scope_only`, `readout.assignment.estimands`, `readout.randomized.value_scale` | rules of the request, not of the data | `refusal.unsupported_options` |

Read, not run: `estimation.variance.ratio_se_*` and `estimation.variance.ratio_variance.*` with adjusted moments past the floats (`var:516-761`).

### 7.3 Arrays passed to the estimators, in order

`mc:815-877`. `input_shape`; `invalid_arms` (fewer than 2, repeated, control absent, an arm unseen); `arm_counts` (an arm below 2); `outcome_components` (a mean needs `y`, a ratio both others and no `y`); `nonfinite` (the first bad row); `covariate_input` (names of values and kinds differ). Then per covariate `covariate_kind`, `input_shape`, `missing_refused`, `nonfinite`, `level_support`. Reading a fit: `invalid_alpha`, `invalid_scale`, `projection_arm`, `projection_kind`, `projection_unavailable`. All start with `estimation.cuped_linear.` (ran: `estimator.multicovariate_refusals`). One-covariate fits: `estimation.cuped.` + `pooled_theta_least` (one arm), `arm_no_covariate`, `ratio_arm_covariate_role`, `ratio_arm_no_denominator_cross`, `cuped_adjusted_variance_not_representable` (ran: `estimator.scalar_refusals`, `directed.scalar_extremes`).

### 7.4 Reading evidence, in order

1. File: `moments.format.mixed`, `moments.format.invalid`, `moments.format.unsupported_legacy` (below 10), `moments.plan.invalid`, `moments.rows.duplicate` as in plain §7.2; an unknown record kind `sequential.source.invalid`.
2. Every envelope (`cev:754-820`): text, JSON without a repeated key, an object, canonical bytes; `version` 1 (`moments.cuped_evidence.unsupported`); exactly §5.2's fields; a known `kind` (the same code); metric, population, trigger, digest well formed; the method a full, label-free identity that fits the kind.
3. Its contents: numbers where numbers belong; §3.6's table with consistent shapes, counts at least 0, distinct patterns and arms, levels that contain every pattern's values, symmetric cross products with a diagonal at least 0, exponents from -1073 to 1024, zeros where a cell is empty; a fit with the shapes its `p` and arms imply, a largest leverage below 1, and the same identity on both halves.
4. Against the file (`src:1113-1188`): the source digest; a metric with ordinary rows; one envelope per request (`moments.cuped_evidence.duplicate`); the same arms and counts.

All others are `moments.cuped_evidence.invalid`, 143 saved cases. Requests: `readout.scalar_method_evidence`, `facade.analysis_config.cuped_linear_moments`, `.cuped_linear_covariates`, `.cuped_scalar_moments` (two one-covariate requests on a file that names no covariate). At `run`: `estimation.cuped.arm_no_covariate`, `estimation.engine.x_role_declared`, `estimation.armstats.arm_stats.x_role_one`, `estimation.cuped_linear.invalid_evidence`, `artifact.digest.nonfinite` (defect 6). Exporting: `moments.cuped_evidence.empty_family` (one metric without rows beside others with some), `evidence.operation_unavailable` (none has any), `evidence.breakout_unavailable`, and any refusal of the fit itself.

### 7.5 Uncoded errors

`AttributeError` for `run(decision_method="cuped")`, `TypeError` for `covariates=3`, polars' `InvalidOperationError` for all-decimal outcomes, `ZeroDivisionError` for a log projection of a zero numerator, `ValueError` for cells with a covariate of another length and for a fit state with scale and offsets 0 (`refusal.argument_types`, `edge.integers_and_decimals`, `estimator.ratio_fit`, `directed.fit_state_validation`).

## 8. Missing data

An outcome's rules are plain §8's. A covariate's, per method:

The guide's table is `gcu:107-125`.

| Policy | Rule |
|---|---|
| `refuse` | any unit without a value fails the cell; units the metric leaves out count too for one covariate, only units in the fit for the mixed method |
| `zero` | 0 |
| `impute` | the mean of the observed values of all units (§1.3 step 4), from their exact sum, whatever their arm; `frame.validation.metric_covariate_missing_imputed` warns with counts by arm |
| `impute-indicator`, a number | 0 and a 0/1 column (§3.3) |
| `impute-indicator`, a category | a level of its own |

A panel's unit counts once (`fm:596-656`, `fv:1691-1805`). One value of a covariate on some days and none on others is a varying covariate.

## 9. Random procedures

None. Every number is a function of the rows; row order moves only a mixed fit's last digits (ran: `edge.row_order`, to 3e-15).

**Saved values that are rounding noise around zero.** They cannot be compared relatively and mean nothing:

- Mixed and one-covariate rows of outcomes that a covariate explains completely: `lb`, `ub`, `abs_lb`, `abs_ub`, `abs_se` near 1e-15 to 1e-17 and their `p_value`, in `edge.no_variance` (`outcome_linear_in_covariate`, `outcome_linear_with_effect`, `ratio_numerator_proportional_to_denominator`, `conversion_equals_binary_covariate`) and `unavailable.constant_covariate.covariate_is_the_outcome`. 41 values.
- Entries of `g`, `g2`, `u`, of scatter matrices and of factors that are 0 in exact arithmetic, in `estimator.multicovariate_components`, `directed.export_edges` and `evidence.export_format_13`: compared with the size of their matrix.
- `cx1`, `cy1`, `cden1` and `centered_means`, the remainders of centring.
- `abs_se` and its interval in `directed.ratio_screens.both_follow_the_covariate_nearly` (defect 9).

## 10. Reliability notes

### 10.1 A ratio's denominator

One covariate: the notes of plain §10 with the adjusted denominator's own relative error, which includes the anchor's (`cup:264-285`): for arm `a` of the pair with the other `b` and `w = n_a/n`, `hypot(√q_D(theta_D (1 - w_a))/√n_a, |theta_D| w_b √V_X,b/√n_b) / D_a`. The text says "of the CUPED-adjusted denominator mean". The skew note reads the raw denominator and appears once, not once per method. A mixed ratio has no such note; §3.4 step 6 refuses instead.

### 10.2 A covariate that differs between arms

Code `estimation.cuped.covariate_imbalance`, when `p < 0.001`. It blocks nothing.

- **One covariate** (`diag:477-526`, `eng:1277-1344`): Welch's t on `X` itself, after filling. Context: means, difference, error, statistic, `dof`, p, the slope(s), for a mean `adjustment_shift = theta · difference`, and arms where `X` is constant. A statistic past the floats is null with reason `past_float_range`, p 0, flagged. No note when both arms are constant, an arm has one unit, or a ratio's raw denominator is not positive.
- **Mixed** (`diag:544-598`, `ci:63-110`, `eng:1288-1311`): Hotelling's test on the encoded columns of the two arms, `T² = (n_t n_c/(n_t + n_c)) g' P⁻¹ g` with `P` the pooled covariance and `v = n_t + n_c - 2`; `T² (v - p + 1)/(p v)` against `F(p, v - p + 1)`. None when `v - p + 1 < 1` or the columns are collinear within these two arms (a squared Cholesky pivot of the correlation at or below `p · eps`). Context names the covariates that own a column.

### 10.3 The mixed fit

Every mixed cell with a fit carries `estimation.cuped_linear.fit`, severity "warning" though nothing is wrong: `n_min`, `p`, `max_leverage`, `mean_leverage`, `reference_df` (of the first treatment's difference), dropped covariates, owners of indicators. An arm withheld from the fit carries it too; two labels of one request show it once.

In the readout frame every row of an arm lists the notes of all its metrics and methods.

## 11. Numerical care that changes outputs

Each step was replaced by plain floats, one at a time, over all saved calls (`variants.sh`; a value "moves" when it leaves 1e-12 relative):

| Step made plain float | Values that move | Where |
|---|---|---|
| sums of residuals and products (plain §1.4) | 142 in 7 calls | `edge.no_variance` 69, `directed.ratio_screens` 29, `advisory.covariate_imbalance_threshold` 20 |
| means as `ref + c1/n` before combining (§3.1 step 3) | 86 in 5 | `edge.large_offsets` 60 |
| difference of two rounded adjusted means | 37 in 4 | `edge.large_offsets` 28 |
| adjusted means of the mixed fit rounded before a contrast | 39 in 4 | `edge.large_offsets` 21, `edge.integers_and_decimals` 15 |
| log of a rounded ratio | 125 in 31 | small lifts everywhere |
| the residual variance and the ratio's quadratic (§3.1 step 2, §3.2 step 5) | 52 in 3 | `directed.ratio_screens` 34, `edge.no_variance` 16 |
| the bound `B` left out (§3.2 step 5) | 1 in 1 | `directed.ratio_screens`: the run refuses |
| arm offsets of a covariate subtracted after scaling (§3.3) | 102 in 1 | `edge.large_offsets` |
| outcomes not centred on a value of their arm before averaging | 81 in 8 | `directed.export_edges` 27, `edge.large_offsets` 24 |
| the imputation mean from a running sum | 5 in 1 | `directed.export_edges` |
| the near-flat update (plain §4.1) | 1 in 1 | `unavailable.constant_covariate` |
| outcomes not scaled by a power of two | 0 | needed only at the edge of the floats (`extras.py`) |
| scipy's t quantile in place of plain §12.1's | 0 | needed for tails this unit's calls do not reach |
| `se_log` from a plain quotient | 0 | the same |

The comparison is live: a quantile off by 1e-12 moves 1,848 values in 76 calls, a count off by one 26,693 in 79.

Not float-replaceable, and needed: orthogonal factorization in §3.4 (inverting `S` squares its condition), and the reductions of §3.5 (`K` for 400,000 units does not fit in memory).

## 12. Published procedures

- **CUPED**: Deng, Xu, Kohavi and Walker (2013). Today's slope weights by `1/n_a`, not by `n_a - 1`; the two agree with equal arms or equal slopes per arm.
- **HC2**: MacKinnon and White (1985). **Degrees of freedom**: Bell and McCaffrey (2002), as in Imbens and Kolesár (2016), with a working model of independent, equal variances, here for the weighted fit and stacked over a ratio's two outcomes.
- **Welch-Satterthwaite**: plain §12.2. **Hotelling's T²**: textbook form, §10.2.
- **Bounds** 203, 200, 0.20, 0.45, 0.15 of §3.4: the region today's certification campaign covered (`ccl`), not theory.

## 13. Result fields

Plain §13 covers every column. This unit fills or empties: `method` (the label), `dof` (mixed rows only), `absolute_error_code`, `absolute_error_context`, `relative_error_code`, `relative_error_context` (mixed rows only), `relative_unavailable_reason` (`relative_unrepresentable` added), `n_control`, `n_treat`, `mean_control`, `mean_treat` (null on mixed rows), `advisories` (§10). Estimator objects: `theta`, `anchor`, `adjusted_means`, `covariance` (HC2 covariance of the adjusted means, outcome by arm), `layout`, `leverage_trace = A + p`.

## 14. A proposed clean design

*The proposal from before the unit was built. The unit stands in `incr/cuped/`. File names and line counts below are the proposal's.*

One unit, `incr/covariates.py`, for the word `covariate` beyond one number. One number, a ratio included, stays the core's (`compare.py`), because looks and compliers use its slope too.

**The word a user needs.** Today's API page can say everything here except `impute-indicator`. The smallest addition is a fourth value: **`covariate_missing="indicator"`**, "keep the units, and let a gap have an effect of its own". It serves one number (which then has two columns and goes to this unit), a list, and a category (a gap is a level). A policy per covariate is not needed: an indicator that marks nobody adds no column, so `"indicator"` and `"refuse"` give the same answer for a column without gaps. What is lost is refusing gaps in one column while marking them in another. For a list or a category, `"zero"` and `"mean"` fill numbers as they do for one; a category under either is a conflict to refuse. `covariate=["pre_revenue", "plan"]` and `covariate="plan"` need no other word: the data say what is a category (text, Boolean, category columns), so "a number stored as a category" is written by casting the column.

**What the unit defines**

| Function | Does |
|---|---|
| `check(spec)` | refuses clusters, sequential looks, an encouragement, an observational design, `quantile` and `custom` beside several covariates; a list with `method="exact"` is refused by `metrics.py` already |
| `needs(metric, spec, schema)` | `Needs(values=True, moments=True)`; moments serve the arm averages, the counts and the ratio's precision |
| `cells(reading, metric, spec)` | per segment: `columns`, `fit`, then one `Cell` per treatment |

Inside, four functions and one value:

```
columns(values, arm) -> Columns(x, names, dropped, gaps)        # §3.3, gaps filled with the mean
fit(columns, outcomes, arm) -> Fit                              # §3.4: slopes, means, leverage, residuals
Fit.project(jacobian) -> Estimate(point, se, df)                # §3.5, the core's own type
cut(diff, log, moments) -> Callable[[Test], Row]                # §4.2 from two Estimates
```

A row needs only the two `Estimate`s, so the saved result needs six numbers per cell and no fit: the evidence format (§5.2), its reductions, its layout, the 1,303 lines that write and check it, and the compact cell table disappear with moments files that carry fits. Edits are refused by the file: `spec.write_file` gains a `sha256` of the body's text and `read_file` compares it before using anything (`stale_artifact`); a saved `Summary` goes the same way (§5.3).

**What the core must have for its own one-covariate rows** (asked of `compare.py`, which has `slope`, `adjusted_difference`, `balance_note` and refuses the rest): the per-arm slopes of the log ratio (§3.1 step 4), the ratio's two slopes and its projections (§3.2), the adjusted denominator's precision (§10.1), and a residual variance that takes a slope per arm. `adjusted_difference` gives §3.1 step 3. Its variance forgives a deficit up to the ratio's noise floor where today's refuses past `(4 + √n) eps`; with it every saved value and refusal here stays the same. The bound `B` must stay: the stored moments are rounded already, so an exact covariance does not replace it (of 6,000 made-up ratios close to defect 9's case, today accepts 5,750 and an exact covariance without `B` refuses 3,705 of those).

**What the contract files lack**

- `cells.REASONS`: `constant_covariate`, `missing_covariate`, `too_many_covariates` (support, degrees of freedom, leverage), `redundant_covariates` (rank), `rare_category` (level support), `lift_beyond_floats`. All but the last are known before a test is cut, and belong with `NEVER_SELECTED`: a failed decision cell stays in its family today.
- `metrics.COVARIATE_MISSING`: the word `"indicator"`. `words` sends one covariate to the core; with `"indicator"`, or a category in the schema, it must send it here.
- `Reading.values`: how a missing category reads. Text arrays have no gap; `None` is needed, and `reading.py` must not refuse it under `"indicator"`.
- `Reading`: the fill of `"mean"` comes from the whole table (§5.1), which `reading.py` does; nothing to add.
- `Note` details hold numbers and names already: `covariate_imbalance` gets a list of names for several covariates; the fit's numbers go to `Row.extra` (`leverage`, `columns`), not to a warning on every row.
- `numerics`: nothing. Factorizations come from numpy and scipy.

**Changes from today to decide**

1. The dof of an adjusted ratio of several covariates in units that do not depend on the numerator's (defect 1). Taking each outcome relative to its own control mean before adding makes it invariant; it changes saved `dof` by a few units and intervals in the third digit.
2. Gaps filled with the mean, not 0: same estimates; a constant column with gaps then fits (defects 3, 4).
3. An adjusted denominator at or below 0, and an adjusted ratio whose variance rounding made negative, fail their cell, never the call (defects 2, 9).
4. Counts and arm averages on every row (defect 7).
5. `covariate=["x"]` equals `covariate="x"` (defect 8): one numeric covariate without `"indicator"` always goes to the core.
6. Absorbing a factor (§3.7) has no call of its own; the page should say that a store or country passed as a covariate treats stores as fixed, and that a level needs 2 units in every arm.
7. `scalar beside mixed` becomes two metrics with names, as API.md already shows for the unadjusted one.

**Size.** The note's own fit, projections, degrees of freedom, cells and rows take about 550 lines; the unit should take 350 to 400, the core's one-covariate rows about 150, against 5,855 lines today (dataframe half, evidence included).

## 15. Today's known-truth checks

Keys: `tcup` tests/estimation/test_cuped.py · `tlin` tests/estimation/test_cuped_linear.py · `tcmp` tests/estimation/test_cuped_compact.py · `tbm` tests/estimation/test_cuped_paired_bm.py · `tthe` tests/calibration/test_cuped_theta_uncertainty.py · `tcpc` tests/test_cupac.py · `tabc` tests/test_absorption_calibration.py · `ccl` calibration/cuped_linear.py · `cmc` calibration/comparative_cuped.py. None was run by this lane.

**Simulated against a known truth**

| Check | Truth and design | Holds |
|---|---|---|
| `tcup:165-177` | no effect, correlation 0.7, 10,000 per arm, one draw | lift within 0.01 of 0 |
| `tcup:179-195` | the same, 5,000 per arm | adjusted variance is `V_Y (1 - 0.49)` within 10% |
| `tcup:223-236` | lift 0.10, correlation 0.7, 1,000 per arm, 1,500 draws | 95% interval covers within 3 Monte Carlo errors |
| `tcup:326-350` | lift 0.05, arms of 100 and 900 with slopes -1 and 10, or both 0.7; arms of 500 with -1 and 10; 1,500 draws each | no bias, mean error within 5.5% of the spread, both intervals nominal, never 5% wider than unadjusted |
| `tthe:285-309` | lift 0.05, correlations 0.1 to 0.9, 20 to 2,000 per arm, 3,000 draws a cell | coverage and error as pinned, beside an interval that knows the true slope: 0.934 to 0.953 over all cells; at 20 and 50 per arm the reported error is up to 6% short of the spread, from 200 up at most 2.4% |
| `tcpc:115-141` | a prediction that is useful, shifted or useless; mean and ratio; 1,000 per arm, 1,500 draws | no bias, nominal coverage |
| `tcpc:155-176` | 20,000 per arm | width ratio `√(1 - rho²)` within 5% for a mean; a useless prediction costs at most 3% |
| `ccl` | the mixed fit inside its support region, designs registered in advance, 28,000 or 107,100 draws a statistic | lower bound of coverage at least 0.94 or 0.945 |
| `cmc` | one covariate beside ordinary regression on the same draws | comparison of widths, no gate |
| `tabc:110-289` | absorbed factor, effect fixed, 800 to 1,500 draws | coverage at least 0.92, no bias, gain grows with the share of variance between levels |

**Against an independent calculation**

| Check | Reference | Tolerance |
|---|---|---|
| `tcup:623-653` | the slope in exact rationals, and not the `n - 1` form | 1e-14 |
| `tcup:996-1048` | slope and difference in rationals at covariate offsets | 1e-9, 1e-6 |
| `tcup:1250-1311` | error of the ratio's two projections by numerical differentiation of the contrast | 1e-6 |
| `tlin:84-147`, `tcmp:105-155` | weighted regression, HC2 and degrees of freedom from dense matrices, 2 to 4 arms | error 1e-10, dof 1e-9 |
| `tlin:449-500`, `tcmp:157-200` | a ratio's log projection from stacked dense matrices | error 1e-10, dof 1e-9 |
| `tlin:227-247` | categories only equals the stratum differences weighted to the whole population | 1e-12 |
| `tlin:150-185` | slope, anchor and adjusted means equal one-covariate CUPED's with two arms | 1e-12 |
| `tlin:538-565` | Hotelling's statistic from the pooled scatter | 1e-10 |
| `tlin:1472-1530` | a ratio with a constant denominator equals the mean's fit, in any unit of the denominator | error 1e-12, dof 1e-9 |
| `tcmp:692-760` | joint cells equal per-unit rows, every projection | 1e-10 |
| `tbm:105-150` | degrees of freedom from dense matrices, unit order and scale | 1e-9 |

The constant-denominator check passes over defect 1: with a constant denominator its part of the sum is 0. A check that the new unit needs and today lacks: the dof of a ratio under a change of the numerator's unit.
