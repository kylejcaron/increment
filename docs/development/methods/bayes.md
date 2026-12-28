# Priors and posteriors beside a row: the method

What today's package (`increment/`, tag `answer-key-2026-12-25`) computes when a user gives a prior on the effect: the posterior it stores beside the row and the probabilities read from it; written so that it can be implemented without reading that code. Every rule cites `file:line`. The rules were checked by recomputing the saved calls of `pilot/cases/bayes_old.json.xz` with a script that follows this note (`pilot/evidence/bayes/method/recompute.py` with `bayes_math.py`, `declare.py`; report `pilot/evidence/bayes/reports/method.md`). "Ran" means today's package was run on that exact case and the saved call is named; "read" means the code was read only.

**File keys.** Under `increment/`: `pri` estimation/priors.py · `conj` estimation/_relative_conjugate.py · `rst` estimation/_relative_posterior.py · `proj` _posterior_projection.py · `inf` estimation/inference.py · `res` estimation/results.py · `eng` estimation/engine.py · `tails` estimation/_tails.py · `fh` estimation/_fixed_horizon.py · `tab` tables.py · `interp` _interpretation.py · `sm` semantics/models.py · `ms` _metric_specs.py · `cfg` _analysis_config.py · `exe` _execute.py · `pln` plan.py · `dec` decision.py · `ac` estimation/arm_contract.py · `route` estimation/conversion_route.py · `rsc` readouts/_randomized_scope.py · `dsc` readouts/_design_scope.py · `rrun` readouts/_run.py · `rwh` readouts/_whole_window.py · `renc` readouts/_encouragement.py · `sst` sequential_state.py · `bre` breakout/estimates.py · `day` _day_axis.py · `enc` estimation/encouragement.py · `adj` estimation/adjust.py · `acm` estimation/_adjust/common.py · `vs` estimation/_adjust/value_scale.py. Elsewhere: `dpg` docs/guides/priors-and-decisions.md · `drb` docs/reference/bayesian-results.md · `tmp` tests/estimation/test_mixture_prior.py · `trc` tests/estimation/test_relative_conjugate.py · `trp` tests/estimation/test_relative_posterior.py · `tsp` tests/estimation/test_sampling_posterior.py · `crv` calibration/relative_prior_validation.py. "Plain §" is `docs/development/methods/plain.md`, "Decisions §" is `docs/development/methods/decisions.md`.

**Where the line is drawn.** In scope: the four prior declarations, which of them a row gets, the update, the stored summary, the queries, what is saved and read back, and every refusal a prior causes. The sampling row (its estimate, standard error, level, side, null) belongs to the unit that made it: plain, conversion-exact, CUPED, quantile, segments, days, observational, encouragement. This note starts where that row ends. The predictive priors inside a sequential plan and the Beta priors of a bandit are other things with the same word.

**Notation.** `L`, `s` a row's log ratio and its standard error, before the near-flat update (plain §4.1); `x`, `s_r` the same on the relative scale (§2.1). A prior Normal has centre `m` and deviation `a`. `Φ`, `φ` the Normal distribution and density. `ε = 2^-52`, `ulp(v)` the spacing of floats at `v`, `F(v)` its exact rational value, `MAX` the largest float, `TINY` the smallest positive one. `tol(l, h) = 1e-9 + 1e-6·min(|l|, |h|)`, the last term 0 when 0 lies between (`conj:118-120`). `α*` is the total tail area of the interval (§4.1).

**Where the documents and the code disagree** (code and saved outputs win):

| Document says | Code does | Evidence |
|---|---|---|
| "Encouragement compliance and LATE can store a Normal update" (`drb:248`) | LATE does; `run` never hands the prior to the compliance row, so it has none (`renc:465-490`) | ran: `combo.encouragement` |
| "One failed query does not erase successful queries" (`drb:85-88`) | True of the accessors. But the probability at the null is computed while the posterior is stored (§4.2), and if it fails the whole posterior is unavailable | ran: `missing.query_unavailable.student_t_loss_nu_1` |
| "A numerical inability to construct a posterior preserves the sampling result and valid sibling metrics" (`drb:84-85`) | Only for a wrapped prior. An unwrapped one stops the run, with a code or without | ran: `directed.failure_reaches_the_run` |
| "`run(prior=None)` clears the declaration" (`drb:348`, `dpg:195`) | Under a sequential plan binding already refused; a switchback refuses `prior=None` itself | ran: `refusal.sequential.metric_prior_cleared_at_run`, `refusal.switchback.prior_none` |
| A declared prior is the metric's default (`drb:345-353`) | A moments file carries the priors it was exported with. Read back without `plan=`, the file's prior beats a different one declared on the metric, without a word | ran: `directed.moments_prior_precedence`, `state.moments_export` |
| "JSON and frame replay use that state" (`drb:96`) | In a frame an unwrapped Student-t or mixture is Python text, `StudentTPrior(nu=4.0, ...)`, which no reader accepts | ran: `directed.frame_columns_read_back` |
| The reason "distinguishes ... missing direction" (`drb:314-317`) | Segment and day rows say `favorable_direction_required` also when the metric declares a direction | ran: `ingress.summary.breakout`, `directed.segments_with_priors` |
| "An absolute-margin null does not supply a relative `prob_favorable()` answer" (`drb:309`) | A Welch row raises an error named for clusters; an exact conversion row returns null | ran: `option.margins.absolute_margin`, `directed.conversion_edges.absolute_margin` |
| "Observational requests refuse with `readout.observational.prior`" (`drb:243-246`) | An unwrapped Student-t or mixture does; a wrapped prior refuses with `estimation.adjust.prior.type` | ran: `combo.observational` |
| A percentile cap is not mentioned | It runs without a prior and refuses with one | ran: `combo.winsorized_mean` |

**Behaviour that looks like a defect** (reproduced, not fixed; each ran). The first eleven were found by the reference lane.

1. `run(prior=...)` given text, a number, a mapping or a tuple raises an uncoded `AttributeError` (`refusal.run_argument`).
2. 28 declaration errors are plain `ValidationError` without a code (§7.1).
3. A failed cell with a prior says "HC2/BM score statistics" are missing, for an unadjusted mean (§6).
4. `prob_favorable()` with an absolute margin: the table above.
5. The Python text of an unwrapped prior in frames: the table above.
6. `risk_if_shipped()` can return infinity on the log scale; the table reports the same query as unavailable (`directed.saved_state_queries`).
7. The unwrapped path does not catch its own numerical failures: uncoded `ValueError`, `RuntimeError` (§6.2).
8. `StudentTPrior(k=200)` and `StudentTPrior(scale=inf)` are accepted and refused later, as an invalid mixture (`option.student_t_k`, `option.student_t_scale`).
9. `Normal.precision` raises `OverflowError` or `ZeroDivisionError` at extreme deviations (`law.normal_distribution`).
10. Public accessors raise `_PosteriorNumericalError`, a private class.
11. A probability that rounds to one is the integer `1` for a wrapped Student-t and `1.0` elsewhere.
12. **One prior, three scales.** The same `Normal(0, 0.05)` is a prior on the log ratio (randomized rows, and `unadjusted` under an observational design), on the relative change (IPTW, AIPW, DML) or on the difference in the metric's own units (`value_scale="absolute"`, and the additive LATE). In `combo.encouragement` one call reads it as 5% for one row and as 0.05 revenue for the next, and pulls a LATE of 3.0 to 0.18. An observational design refuses such a mix (§7.2), an encouragement does not.
13. **A failing null probability voids the posterior** and an **unwrapped failure stops the run**: the table above. `Normal(mu=1000, sigma=0.01)` on two ordinary metrics gives no result at all.
14. **NaN for a certain loss.** On the log scale `risk_if_shipped()` returns NaN once `|centre|/deviation` passes about 1e4, because two logarithms that should be ordered round the other way (`pri:143-147`; `edge.law_extremes.se_1e-6`, `missing.relative_construction.log_scale_same_inputs`). The table calls it unavailable.
15. **Segment and day rows store no probability at the null** (table above): the update runs before the row learns its metric's direction (`bre:2484`, `bre:2496`). Their table columns, made later, have the favourable side.
16. **A failed segment or day drops its posterior record** (null, no reason); the same failure on a whole-window row says `False` with a reason (`bre:4222-4228`; `directed.segments_with_priors.failing`).
17. **A prior turns a result into a refusal** when the adjusted control mean is within four standard errors of 0: the whole call stops, where without a prior the row shows its confidence set (§7.2; `directed.adjusted_contrasts.weak_control`).
18. **A selected one-sided secondary** opens its sampling interval at one end; its posterior keeps both, at `α* = f`, where an unselected one has `α* = 2·alpha` (§4.1; `directed.selected_secondaries.greater`).
19. **The coverage test of the mixture posterior checks the sampling interval** (`tmp:781-803` reads `require_lift()`), so the package has no such check of an unwrapped posterior (§15) (read).

## 1. The data

### 1.1 What a row hands over

The unit reads no user data. Per row it takes: `L` and `s`, or the four counts of an exact conversion, or the joint numbers of an adjusted contrast (§3); the reason a lift is withheld; the test (level, side, null and its scale); the metric's favourable direction; and the prior that §1.3 picks.

### 1.2 Declarations

| Declaration (`pri`) | Fields, and what is accepted | Meaning |
|---|---|---|
| `Normal(mu, sigma)` (`pri:170-176`) | both finite, `sigma > 0`; numeric text is read | `N(m, a²)` |
| `StudentTPrior(nu, scale, k=80)` (`pri:273-304`) | `0 < nu <= 200`, `scale > 0` (infinity passes), whole `k >= 2` | Student-t centred at 0 |
| `MixturePrior(weights, means, sigmas)` (`pri:240-256`, `sm:2315-2347`) | equal lengths, at least one, all finite, weights and sigmas `> 0`, `|Σw - 1| <= 1e-9` (a running float sum); never normalised | `Σ w_j N(m_j, a_j²)` |
| `RelativeLiftPrior(distribution=)` (`pri:338-362`) | one of the three, or a mapping tagged `normal`, `student_t`, `normal_mixture`; `scale` must be finite here | the same law, on the relative change `r` itself |

"Wrapped" below means inside `RelativeLiftPrior`. As data (`pri:307-391`): a mapping with a `type` or a `distribution` key must be `{"type": "relative_lift", "distribution": {"type": ...}}`; an untagged one is unwrapped, and its keys say the family (`mu`/`sigma`, else `nu`/`scale`, else `weights`/`means`/`sigmas`). So `{"type": "normal", ...}` alone is refused.

### 1.3 Which prior a row gets

First that applies (`cfg:716-730`, `cfg:846-858`):

1. `run(prior=)`, for every metric of that call; `None` means no prior. Leaving it out is not `None`.
2. Moments read back without `plan=`: the prior the file's plan holds for the metric.
3. The plan entry's: `ExperimentMetric(prior=)`, in definitions only (a frame refuses it, §7.2).
4. `MetricSpec(prior=)`.

A metric or plan entry takes an unwrapped Normal or a wrapped prior, not an unwrapped Student-t or mixture (`ms:173-181`, `sm:2451-2461`). The declaration is never changed by a call (ran: `state.declared_prior_over_runs`, seven runs). No prior: no posterior column has a value; no flat prior is made up.

A prior never moves a sampling number: 402 frame rows were compared with the same row under another prior, all their other columns equal.

## 2. The variants: from likelihood to updated law

| Declared | Works on | Update | Stored `posterior_model` |
|---|---|---|---|
| unwrapped `Normal` | the row's own scale (§3) | §2.2 | `normal` |
| unwrapped mixture | the same | §2.3 | `mixture` |
| unwrapped Student-t | the same | §2.4, then §2.3 | `mixture` |
| wrapped `Normal`, mixture | `r` | §2.1, then the same updates and §2.5 | `normal`, `mixture` |
| wrapped Student-t | `r` | §2.1, §2.6 | `student_t_normal` |

The documents state (`drb:47-66`, `drb:110-123`): the estimate is Normal around the effect with a known standard error, which is an approximation; the law is not cut at -100%; no coverage is promised.

**2.1 The relative likelihood** (`inf:270-279`): `x = expm1(L)`, `s_r = exp(L)·s`. Unavailable (`construction`, `result_unrepresentable`) when either overflows, or `s_r` is not finite and positive. It takes `L` itself, not the published lift; the two agree to the last bits (§11).

**2.2 Normal with Normal** (`inf:219-246`). Let `(c1, d1)` be the centre and deviation with the smaller deviation (the prior on a tie), `(c2, d2)` the other, `ρ = d1/d2`, `h = 1 + ρ²`. If `ρ = 0` the answer is `(c1, d1)`. Else the deviation is `d1/hypot(1, ρ)` and the centre is `c1 + ρ·((ρ·(c2 - c1))/h)` when both centres are `>= 0` or both are `< 0`, else `c1/h + ρ·((ρ·c2)/h)`. This is precision weighting written so that nothing overflows or cancels.

**2.3 Mixture** (`pri:491-540`). Each component's centre and deviation as in §2.2 (same-sign test on the sign bit). Weights: `w'_j ∝ w_j · N(x; m_j, a_j² + s²)`. With `q_j = (x - m_j)²/(a_j² + s²)` as exact rationals and `q* = min q_j`: `ln w'_j = ln w_j - ln max(a_j, s) - ln hypot(1, ρ_j) - float((q_j - q*)/2)`; subtract the largest, `exp`, divide by the sum. A weight may underflow to 0 and keeps its place.

**2.4 An unwrapped Student-t is `k` Normals** (`pri:259-270`, `pri:297-304`). If `λ ~ Gamma(ν/2, rate ν/2)` and `θ | λ ~ N(0, scale²/λ)` then `θ` is Student-t. Take the `k` nodes `z_j` and weights of generalised Gauss-Laguerre quadrature with exponent `ν/2 - 1`; `w_j` is the weight over `Γ(ν/2)`, divided by the sum; `a_j = scale·√((ν/2)/z_j)`; `m_j = 0`. The result must itself pass §1.2's mixture checks: from about `k = 200` some weights underflow to 0 and it does not (`option.student_t_k`).

**2.5 The relative Normal is stored faithfully or not at all** (`conj:50-94`). After §2.2, for each component with a positive weight: `g = 16·max(ulp(x), ulp(m), ulp(centre), ulp(deviation))`. If `g <= min(1e-12·deviation, tol(centre, centre)/4)`, keep the pair. Else recompute both from exact rationals (centre `(x·a² + m·s²)/(a² + s²)` rounded; deviation the best of the float root and its two neighbours) and refuse (`construction`, `accuracy_unresolved`) when the centre misses by more than `1e-11` deviations or the deviation by more than `1e-11` of itself. This is what makes a posterior with `s_r` near 1e-9 unavailable: its median would be right and its probabilities wrong.

**2.6 The relative Student-t** is not expanded. Its density is `∝ exp(-(r-x)²/(2s_r²))·(1 + r²/(ν·scale²))^(-(ν+1)/2)`. With `v = ln(λ·s_r²/scale²)`, `g = 1/(1+e^v)`, `t = x/s_r`, `Q = ν·scale²/s_r²`:

- given `v`, `r ~ N(x·g, s_r²·g)`;
- `v` has log density `ν·v/2 - ln(1+e^-v)/2 - Q·e^v/2 - t²·(1-g)/2`, up to a constant.

Every query is the average over `v` of the Normal's own answer. `k` is kept and changes nothing (ran: `directed.construction_guards.student_t_k_ignored`). §12.2 gives today's integration, §14 a shorter one that gives the same numbers.

## 3. Each kind of row: which numbers are updated

| Row | Point and error | Scale stored | Cite |
|---|---|---|---|
| mean, ratio, dense conversion, quantile, one-number CUPED of a mean or ratio, capped mean with fixed limits, retention, each segment or day of these | `L`, `s = hypot(s_t, s_c)` of plain §3, §4.1, before the near-flat update | `log` | `inf:695-705`, `eng:2095-2109` |
| conversion tested exactly | **not the row's own**: `L`, `s` of plain §3.1 from its four counts | `log` | `eng:3608-3622`, `eng:3041-3083` |
| IPTW, AIPW, DML, relative | `r̂ = a/c`, `√(Va - 2r̂·Cov + r̂²·Vc)/|c|` from the row's joint reference; the row itself shows a confidence set and no such error | `linear` | `acm:1586-1606`, `vs:49-60` |
| the same, `value_scale="absolute"` | the additive difference and its error | `linear` | `inf:986-996` |
| encouragement, effect of assignment | as the first line | `log` | `enc:1766-1800` |
| encouragement, LATE, additive | the estimate and its error, in metric units | `linear` | `enc:1493-1503` |
| encouragement, LATE, relative | the log ratio and its error | `log` | `enc:1560-1568` |
| uptake (compliance) | no posterior in any run | | `renc:465-490` |
| several covariates, or a category (`cuped_multicovariate`) | none: §6 | | `eng:3712-3735` |

`linear` and unwrapped means the row's own units, whatever they are (defect 12). A wrapped prior stores `linear` and always means the relative change. Ran on all kinds: `family.*`, `combo.*`, `ingress.*`, `directed.adjusted_contrasts`, `directed.segments_with_priors`.

An exact conversion keeps its exact sampling row, and its posterior stands on the large-sample approximation beside it, whichever test the counts chose (ran: `missing.conversion_counts.dense`, whose counts of 120 in 400 are tested exactly). A row whose p-value alone was made exact (`route:287-323`) has its own `L` and `s`.

## 4. From law to row

### 4.1 The interval

`α*` is the row's own: `alpha` two-sided, `2·alpha` one-sided, the family's level `f` on a selected secondary or segment whatever its side (plain §4.4; `inf:294`; ran for secondaries: `directed.selected_secondaries`, where `f` is 0.0375 and 0.025. In the saved selected segments `f` equals `alpha`, so for them this is inferred from the row's own `alpha`, which every posterior equals). A primary's split level reaches the posterior the same way (`option.alpha`).

- centre: the median. Normal: `m'`; mixture: the 0.5 quantile.
- ends: the quantile at `α*/2` and the upper-tail quantile at `α*/2`, never `1 - α*/2` (`inf:296-305`). An unwrapped Normal: `m' ± Φ^-1·a'` with the finiteness checks of plain §12.1 (`tails:101-170`).
- on the `log` scale each is shown through `expm1`; an overflow or a result of exactly -1 refuses `estimation.tails.unresolvable` and stops the run (`tails:173-192`).
- `posterior_level = fsum(1, -α*)`, `posterior_alpha = α*`. Both ends are always shown, one-sided or not.

### 4.2 The stored probability at the null (`inf:319-337`)

`P(r < null)` when the metric should decrease, `P(r > null)` when it should increase, at `null_lift` (a relative margin with its sign, else 0), through `log1p` on the `log` scale. Null with a reason otherwise: `estimation.posterior.favorable_absolute_null` for a margin in metric units (first), `..._direction_required` without a direction, `..._direction_neutral` for a neutral one. Segment and day rows always read as without a direction (defect 15).

### 4.3 What a user reads (`proj:114-136`, `res:2383-2464`)

| Accessor | Answer |
|---|---|
| `chance_to_beat()` | `P(r > 0)` |
| `chance_to_beat_favorable()` | `P(r > 0)` or `P(r < 0)` by direction; null without one or neutral |
| `prob_favorable()` | §4.2 computed again from the law; null for a margin in units, but an error on a Welch or clustered row |
| `prob_beyond(h)` | `P(r > h)`; on `log` needs `h > -1` and uses `log1p(h)` |
| `prob_within(h)` | `P(-h <= r <= h)`, on `log` `P(ln(1-h) <= θ <= ln(1+h))`; `0 < h < 1`, on an absolute row `h > 0` |
| `risk_if_shipped()` | `E[(-r)+]`: the expected loss if the effect is negative; in relative units, on `log` of `e^θ - 1` |
| `risk_if_shipped_favorable()` | `E[(r)+]` for a metric that should decrease, else as above (a neutral one too); null without a direction |

All return null when no posterior is stored; the threshold is checked first. The favourable side comes from the direction, never from the test's side. Segment and day rows have none of these methods, only the table columns.

The readout table adds `posterior_chance_to_beat` and `posterior_risk_if_shipped`, on the favourable side when there is one, each with its own reason and context, and the same two again as JSON records `{operation, parameters, value, code, context}` (`tab:339-386`). There a value that is not finite becomes `result_unrepresentable` (`proj:155-156`).

### 4.4 The queries on each law

**Log scale and own units** (`pri:183-237`, `pri:405-488`). Mixture answers are weighted sums over components, not divided by `Σw`. The interval mass uses upper tails where the lower limit is above a component's mean. Quantiles by root search, §12.1. Expected parts, summed as logarithms: with `z = m'/a'`, on `linear` `E[(θ)+] = m'Φ(z) + a'φ(z)`, by the tail form `a'φ(z)·(1 - |z|·M(|z|))` when `z < 0`, `M(t) = √(π/2)·erfcx(t/√2)`; on `log` `E[(e^θ-1)+] = e^(m'+a'²/2)·Φ(z+a') - Φ(z)` and `E[(1-e^θ)+] = Φ(-z) - e^(m'+a'²/2)·Φ(-z-a')`.

**Relative scale, Normal and mixture** (`conj:149-439`). The same quantities from logarithms, divided by `Σw`; a standardised distance whose difference overflows is formed as `h/a' - m'/a'`; the mass of an interval narrower than `1e-3/max(1, |midpoint|)` deviations by three-point Gauss-Legendre (nodes at `±√(3/5)`), else a difference of like tails. A loss above `MAX` is unavailable. Quantiles: §12.1.

**Relative Student-t**: the relative Normal's formulas given `v`, averaged (§12.2).

### 4.5 In the printed text

`render(result, "full")` prints `{metric} posterior: estimate={percent, six digits}; chance_to_beat[_favorable]={value}`, or `... unavailable {code}: ...`, or `{metric} posterior unavailable {code}: {reason}` (`interp:1077-1101`). Absolute rows print the estimate as it is.

## 5. State between calls

A prior registers nothing and a run leaves nothing behind. Three things travel.

### 5.1 On the row (`res:918-942`, `res:1495`)

| Law | Stored |
|---|---|
| Normal | `posterior_latent_mean`, `posterior_latent_sd` |
| mixture | `posterior_components = {weights, means, sigmas}`, in declared order, zeros kept |
| relative Student-t | `posterior_student_t_state = {version: 1, likelihood_point: x, likelihood_se: s_r, prior: {nu, scale, k}}` |
| any wrapped prior | `posterior_relative_model = {version: 1, likelihood: "relative_normal", prior_scale: "relative", support: "real", summary: "median"}` |

`prior_spec` keeps the declaration, except an unwrapped Normal, which is found only in the run's metadata. In a frame these are canonical JSON text (sorted keys, `4.0` written `4`); in saved rows, objects. A frame leaves out `posterior_relative_model`, `posterior_student_t_state` and `posterior_prob_favorable_reason_code` when no row fills them.

**Reading back.** Accessors use the stored law; nothing is updated again and the summary is not recomputed (`res:996-1028`). The state is checked (`res:1034-1132`), code `estimation.results.lift.posterior_components_invalid`: equal non-empty lengths, finite, weights `>= 0`, sigmas `> 0`, `|fsum(w) - 1| <= 1e-9`; a model, a scale and five finite summary numbers when available, none of them when not; the model fits the declared family; a relative prior has its model and scale `linear`; a Student-t state repeats its declaration exactly. Frame text must be canonical JSON of an object. Changed but valid state is read as it stands (ran: `state.edited_rows`, 35 edits).

### 5.2 In a moments file

The file's decision plan holds each metric's prior. Without `plan=` it wins over a redeclared one; a metric the file has no prior for takes the redeclared one; with `plan=` only the redeclared ones count (ran: `directed.moments_prior_precedence`). A file from an older release can mark a metric as kept out of the secondary family because of its prior; the mark is dropped when `run(prior=None)` clears it (`rrun:404-429`) (read).

### 5.3 In a run's metadata and envelope

Each cell records availability, model, scale, the declared prior (also an unwrapped Normal), the state and the reason (`rsc:250-263`). An envelope may also hold **recorded queries**: `chance_to_beat`, `risk_if_shipped`, their `_favorable` forms, and `quantile` with one numeric `probability` strictly inside `(0, 1)`. They come back as saved, values and reasons, through JSON and Arrow, and replace the two default queries in tables; anything else is refused (§7.3). No public call makes one (ran: `state.recorded_queries`).

## 6. Unavailable results

`posterior_available` is null without a prior, true, or false with a code and a context. The sampling row stands in every case of §6.1.

### 6.1 The row stands, the posterior does not

| Code | When | Context | Cite |
|---|---|---|---|
| `estimation.engine.lift_guard` | the log ratio is withheld (plain §6.1), or would be by the counts of an exact conversion: a mean `<= 0`, no spread, or `s >= 0.5` | `metric`, `group_id`, `method`, `reason` = `non_positive_mean`, `zero_variance`, `delta_method_unreliable`, text | `eng:3101-3117`, `eng:3240` |
| `estimation.armstats.arm_stats.least_compute_metric` | an exact conversion with a one-unit arm | the same, `reason` the code | `eng:3085-3098` |
| `estimation.results.lift.t_posterior_sufficient_statistics` | a multicovariate CUPED row; and any whole-window cell that failed | `metric`, `group_id`, `reference_df` (null when failed), `missing` | `eng:3712-3735`, `rsc:561-599` |
| `estimation.posterior.numerical_unavailable` | a wrapped prior whose construction, summary or null probability cannot be computed | `operation`, `reason`, the query, and the law's parameters | `inf:478-498` |
| `readout.cell.missing_metric_observations` | a day filled in because nothing was seen on it; set also when no prior was given | none | `day:1303-1321` (read) |

`reason` of the numerical code: `accuracy_unresolved`, `result_unrepresentable`, `standardized_likelihood_unrepresentable` (`x/s_r` overflows), `quadrature_nonconvergence`. The row keeps `prior_spec`. Failed segments and days: defect 16.

### 6.2 Nothing stands

An unwrapped law that cannot be solved stops the run: `estimation.tails.unresolvable`, `estimation.priors.mixture.every_weight_mean` or `.every_weight` from an expansion (§2.4), or an uncoded `ValueError` (the root search has no sign change) or `RuntimeError` (it ran out of steps).

### 6.3 One query fails

The accessor raises `_PosteriorNumericalError` with the code and context above; the other queries work. In the table the value is null with its reason. Ran: `missing.query_unavailable`, `directed.saved_state_queries`.

## 7. Refusals

Class letters: I `InvalidRequestError`, C `CapabilityError`, U `UnsupportedRequestError`, Pn `_PosteriorNumericalError`, V! an uncoded Pydantic `ValidationError`. Kind: A wrong argument, B bad data, N unsupported, R out of range. V protects validity, H hygiene. Every row ran unless marked *read*.

### 7.1 Declaring

| Condition | Code | Class, kind, V/H | Cite | Saved call |
|---|---|---|---|---|
| a field missing, not a number, not finite, out of range, unknown, on an object or inside a wrapper | `model.field.missing`, `.type`, `.nonfinite`, `.range`, `.unknown` | I A or R H | `pri:170-176`, `sm:2362-2427` | `option.normal_mu_sigma`, `law.payloads` |
| the same inside an untagged mapping, a fractional `k`, writing to a field | none | V! | `pri:384-391` | `law.payloads.normal_sigma_zero`, `option.student_t_k.fractional` |
| `nu > 200`, unwrapped; wrapped as a mapping it is `model.field.range` | `estimation.priors.student_t.nu_exceeds_200` | I R V | `pri:290-294` | `option.student_t_nu` |
| a mixture: empty; lengths; not finite; a weight `<= 0`; a sigma `<= 0`; the sum, in this order | `estimation.priors.mixture.prior_needs_least`, `.weights_means_sigmas`, `.every_weight_mean`, `.every_weight`, `.every_sigma`, `.weights_sum` | I A V | `sm:2315-2347` | `directed.mixture_validation` |
| a tag other than `relative_lift`; a `distribution` without a tag | `model.field.literal`, `.missing` | I A V | `sm:2350-2364` | `law.payloads` |
| an unknown family inside the wrapper; not a family at all (a wrapper in a wrapper) | `model.field.literal`, `.type` | I A V | `sm:2406-2427` | `option.relative_wrapper` |
| an unwrapped Student-t or mixture on a metric; any object, or an extra key, on a plan entry | none | V! N H | `ms:173`, `sm:2451` | `refusal.metric_declaration` |

NaN is `.nonfinite` for a Normal and `.range` for a Student-t.

### 7.2 Binding and running

| # | Condition | Code | Class, kind, V/H | Cite | Saved call |
|---|---|---|---|---|---|
| 1 | binding: a prior on a plan entry of a dataframe or moments file | `plan.frame.override` | I N H | `dec:876-884` | `ingress.frame.plan_binding_prior` |
| 2 | binding: a margin in metric units on a metric that declares a wrapped prior | `plan.metric_priors_relative` | U N V | `pln:267-273` | `directed.declared_prior_absolute_margin` |
| 3 | binding: a declared prior under a sequential plan | `sequential.route.unsupported` | C N V | `pln:258-266` | `refusal.sequential` |
| 4 | a switchback, any `prior=`, `None` too | `readout.contrast.override` | C N V | `rwh:78-94` | `refusal.switchback` |
| 5 | `run(prior=)` under a sequential plan | `sequential.route.unsupported` | C N V | `sst:159` | `refusal.sequential` |
| 6 | `conversion_inference="finite_sample"` with a prior | `estimation.binomial.finite_sample_unavailable` | I N V | `route:136-158`, `eng:3554-3565` | `refusal.finite_sample_conversion` |
| 7 | a percentile cap with a prior | `readout.metric.percentile_winsorization` | C N V | `ac:661-681`, `eng:905-918` | `combo.winsorized_mean` |
| 8 | clusters with a prior, any design | `arm.adjustment.cluster_prior` | C N V | `eng:1069-1070`, `ac:614-615` | `refusal.cluster`, `directed.cluster_on_other_designs` |
| 9 | not a declaration: text, a number, a mapping; a class instead of an object | none (`AttributeError`); `readout.scope.request_not_canonical` | U A H | `dsc:455`, `dsc:466-469` | `refusal.run_argument` |
| 10 | observational: a wrapped prior | `estimation.adjust.prior.type` | I N V | `adj:380-383`, `adj:700-701` | `combo.observational` |
| 11 | observational: an unwrapped Student-t or mixture | `readout.observational.prior` | I N V | `adj:702-703` | `combo.observational` |
| 12 | observational: one prior for `unadjusted` and an adjusting method, of one metric, or of several when it is call-wide | `estimation.adjust.prior.method_scale` | I N V | `adj:394-442` | `directed.adjusted_contrasts.two_scales_*` |
| 13 | observational, relative: `|c| <= 4·se(c)` for the control mean | `estimation.adjust_common.statistically_indistinguishable_from` | I B V | `acm:1336-1357` | `directed.adjusted_contrasts.weak_control` |
| 14 | encouragement: anything but an unwrapped Normal | `estimation.adjust.prior.type` | I N V | `enc:741-744`, `enc:755-758` | `combo.encouragement` |
| 15 | an unwrapped law that cannot be computed | §6.2 | I R V, or uncoded | `tails:173-192`, `pri:415-440` | `directed.failure_reaches_the_run` |

**Order** (ran: `directed.first_refusal`, `directed.adjusted_contrasts`): 1 to 3 when binding; then 5, 6, 7, 8, 9. So a clustered finite-sample conversion with a prior is refused by code 6, not for its clusters; a clustered percentile cap by 7, and text as a prior on a clustered design by 8. 10 and 11 come before 12, 12 before 13. The place of 4 is its own: a switchback reaches none of the others.

`infer_lift` called directly (`inf:593-634`, `fh:97-134`): the lift guards, side, level, `dof <= 0`, a prior with `dof` (`estimation.inference.prior_excludes_cluster_robust_t`), a prior with `arm_ns` (`....prior_excludes_welch_reference`), then the nulls (ran: `refusal.cluster`, `option.law_settings`, `edge.law_extremes`). A standard error `<= 0` in `mixture_posterior`: `estimation.priors.standard_error`; in `normal_posterior`: `model.field.range` (ran: `law.*`). `infer_ate` refuses a wrapped or mixture prior with `estimation.adjust.prior.type` and any prior beside a joint reference (`inf:822-823`, `inf:863-865`) (read).

### 7.3 Reading

| Condition | Code | Class | Saved call |
|---|---|---|---|
| `prob_beyond(h)`, `h <= -1`, on `log` | `estimation.results.lift.threshold_representable_log` | I | `query.thresholds` |
| `prob_within(h)` outside `(0, 1)`; absolute: `h <= 0` | `....prob_within_threshold_unit_interval`, `....prob_within_threshold_positive` | I | `query.thresholds`, `directed.absolute_band` |
| a NaN threshold on a relative row; on a log row the answer is NaN | `estimation.posterior.invalid_request` | I | `query.thresholds` |
| `prob_favorable()` on a sequential row | `sequential.route.unsupported` | C | `combo.sequential_rows` |
| the same with a margin in units, Welch or clustered | `estimation.results.lift.p_value_cluster_robust_null_abs` | I | `option.margins` |
| a numerical failure | `estimation.posterior.numerical_unavailable` | Pn | `missing.query_unavailable` |
| `MixturePosterior.quantile`, `.isf` outside `(0, 1)`; a part on another scale than `linear`, `log` | `estimation.priors.mixture_posterior.probability`, `.tail_probability`, `.expected_negative_part_scale`, `.expected_positive_part_scale` | I | `law.mixture_posterior` |
| stored state that breaks §5.1 | `estimation.results.lift.posterior_components_invalid` | I | `state.edited_rows` |
| a Student-t state with an extra prior field or an infinite one; a recorded query with an unknown operation, wrong parameters, or a probability that is not a number inside `(0, 1)` | `estimation.posterior.invalid_request` | I | `state.edited_rows`, `state.recorded_queries` |

## 8. Missing data

This unit sees none: missing values were settled when the sampling row was made (plain §8). A posterior is conditional on the units that row used.

## 9. Random procedures

None. Every number is a function of the inputs.

## 10. Reliability notes and diagnostics

One warning: `analysis.run.override_replaces_declared`, once per run, when `run(prior=)` is given, `None` included, and differs from the prior declared on at least one metric read (`exe:234-262`). Equal declarations are silent, and so is a metric without one (ran: `state.declared_prior_over_runs`, `directed.override_equals_declaration`; in 9 places a run warns, in 78 it is rightly silent). There is no diagnostic of the prior itself: no conflict measure, no note that an interval's coverage changes.

## 11. Numerical care that changes outputs

Each step was replaced by plain float64, one at a time, over every recomputed row and query. "Moved" means more than 1e-12 relative, or a changed label.

| Step | Plain form tried | Saved calls that move | By how much |
|---|---|---|---|
| Update around the smaller deviation (§2.2) | `(x/s² + m/a²)/(1/s² + 1/a²)` | 9: `combo.encouragement`, `directed.design_metric_priors`, `query.thresholds`; six with deviations of 1e-300 or 1e300 | 5e-12 in a loss of 2e-27; 3e-9 in the mass of a band 1e-9 wide; a crash at the extremes |
| Exact quadratics in the weights (§2.3) | floats | 5: `directed.segments_with_priors`, `option.student_t_scale`, `edge.law_extreme_priors`, `law.mixture_posterior`, `directed.inversion_guards` | 4e-12 in medians, which is the root search's own tolerance; NaN or a crash past 1e150 |
| Faithful storage (§2.5) | keep the first pair | 4: `missing.relative_construction`, `option.normal_mu_sigma`, `state.row_replay`, `directed.failure_reaches_the_run` | an unavailable posterior becomes available; no available one moves |
| Twice the precision in `m'+a'²/2` | `m' + a'*a'/2` | none | |
| Losses as logarithms (§4.4) | the textbook formulas | 30 | 1e-12 to 1e-8 in ordinary losses, 5e-4 in one of 2e-14, all of one below 1e-16 |
| Direct upper tails | `1 - cdf` | 18 | probabilities below 1e-16 become 0 or 1e-16; 8e-6 in a limit at `α* = 1e-12`; 2e-11 in a chance of 1e-5 |
| Relative Normal's quantile from an exact sum with checks | `m' + a'·Φ^-1(p)` | 2: `directed.construction_guards`, `directed.inversion_guards` | last bits; a refusal becomes a number |
| Relative mixture's bisection (§12.1) | `brentq` on the cdf | 26 | up to 5e-8; 3e-3 on limits near 1e-12, inside the absolute 1e-9 it promises. **Today's value is a bisection midpoint, not the root** |
| `L` itself in §2.1 | `log1p` of the published lift | none | |
| Relative Student-t (§12.2) | one trapezoid sum (§14) | 4: `missing.query_unavailable`, `query.thresholds`, `directed.student_t_fallback_search`, `missing.relative_construction` | every number agrees to 1e-10 or 1e-6 relative; the four calls get numbers where today gives up |

**Compare new code with** `1e-10` on probabilities, `1e-9 + 1e-6·|value|` on quantiles of relative mixtures and Student-t laws, `1e-9` component deviations on quantiles of log mixtures, 1e-12 relative elsewhere. These are today's own solver tolerances (`conj:308`, `rst:877`, `pri:424`).

**Rounding noise about zero** in the saved output, whose true value is 0: `posterior_estimate` in `edge.law_extremes.no_effect.relative_student_t` (5.6e-18), `edge.law_extreme_priors.mixture_scales_apart.relative` (2.0e-210) and `.relative_wide_se` (-1.1e-210), `directed.inversion_guards.mixture_scales_400_decades_apart` (2.7e-210). Compare these with an absolute tolerance. Four accessors saved NaN for a loss of 0 (defect 14).

**Library routines the last digits depend on**: `special.log_ndtr`, `ndtri_exp`, `erfcx`, `roots_genlaguerre`, `gamma`, `logsumexp`; `stats.norm.cdf`, `.sf`, `.ppf`, `.isf`; `optimize.brentq`; `integrate.quad`; C `erf`, `exp`, `expm1`, `log1p`, `hypot`, `nextafter`.

## 12. Procedures step by step

The updates are textbook conjugacy (for the mixture, the weights are each component's marginal density of the data); the Student-t as a Gamma mixture of Normals is standard. The solvers below are the package's own, not published.

### 12.1 Quantiles

**Log mixture** (`pri:415-440`): bracket from the smallest `m'_j - 12a'_j` to the largest `m'_j + 12a'_j`; if the tail at an end is on the wrong side, move both ends out by 4 widths; `brentq` with `xtol = max(1e-9·min a'_j, TINY)` and its default relative tolerance. An upper-tail quantile searches the survival function.

**Relative Normal** (`conj:385-404`): for `p > 1/2` use the other tail at `1 - p`. `z = Φ^-1(p)`, `v` the float of the exact `m' + a'z`. Unavailable (`result_unrepresentable`) past `MAX`; `accuracy_unresolved` when `12ε·a'|z| + ulp(m') + ulp(v) > tol(v, v)` or `v` is not *accepted*.

**Accepted** (`conj:307-315`): `|tail(v) - p| <= min(1e-10, 1e-6·p)`; or the target lies between the two neighbouring floats: the sign test below, leaning up at the lower and down at the upper, is `<= 0 <=` and rises, and the neighbours are no further apart than `tol`.

**Sign test** (`conj:259-305`): the sign of `tail(v) - p·Σw`, from exact rational constants plus separate positive and negative sums of logarithms (`erf` for `|z| <= 1`, else the smaller tail). Leaning: every `z` is moved by `16ε|z| + ulp(z)` and one float; for a mixture each weight also gets an allowance of `δ = 64ε(1 + 3(ln MAX - ln TINY))` of itself plus `4·TINY`, times its largest `|Φ(z) - p|`. It is an estimate of error, not a proof.

**Relative mixture** (`conj:317-370`): `p > 1/2` as above. Bracket from the smallest `m'_j - a'_j·z` to the largest `m'_j + a'_j·z`, `z = -Φ^-1(p/2)`, ends rounded outward and kept finite. If even the lean toward success has the wrong sign: `result_unrepresentable`; if only the lean against it: `accuracy_unresolved`. Then halve, at most 2,200 times: **return the first midpoint** within `tol` of both ends that is accepted; if the two leans disagree there, step out by `tol/4` on each side, go on if both signs are then sure, else `accuracy_unresolved`; else keep the half with the root. A law flat at `p`, such as two far modes of equal weight, has no resolvable median and says so.

### 12.2 The relative Student-t today (`rst:319-593`)

1. **Set-up.** All in logarithms: `ln A = 2·ln|t| - ln 2`, `ln B = ln ν + 2(ln scale - ln s_r) - ln 2`. An infinite `t` is `standardized_likelihood_unrepresentable`.
2. **Modes.** With `u = e^v`, the density's slope is 0 where `-Q·u³ + (ν - 2Q)u² + (2ν + 1 - Q - t²)u + (ν + 1) = 0`. Isolate its positive roots and turning points by exact rational signs, bisect to `2^-75` relative (powers of two while the ends are more than 4 apart), and bracket their logarithms at 80 digits. More digits (160, 320, 640) are tried when brackets overlap, and an exact double root is handled apart; no saved call and none of 325 random laws needed either. The reference point is the highest mode.
3. **Floor of the integral.** With `K = 2Be^v + 2A·g(1-g)` at the mode and `δ = 1/√max(1, K)`: `ln Z* = ln 2δ - |slope|δ - (1/8 + e^δ·K/2)δ²/2`.
4. **Range.** Start at `min(0, ln((ν+1)/4) - ln(1 + 2A + 2B))` and `ln(ν+2) - ln 2B`; the mass left out on each side is bounded by the density over its slope there; move left by 4 or right by 2 until both together are at most `1e-24·Z*`.
5. **Sum.** Split at every bracket end, at `ln|x-h| - ln|h|` for a threshold `h` between 0 and `x`, and into pieces no longer than 1. On each, `quad` with absolute tolerance `min(1, goal)/pieces`, relative `3e-12`, 100 subdivisions; any warning is `quadrature_nonconvergence`. The normaliser's goal is `1e-14·Z*`. More than 16,384 pieces, or a normaliser smaller than its error or than `Z*`: `accuracy_unresolved`.
6. **A query** is the ratio of two such sums with an error bound that adds both errors, both omitted tails and `64ε`. It must be within `1e-10`; for probabilities up to 1e-4, and inside a root search, also `1e-6` of itself; for losses `1e-10 + 1e-6·value`. At most 16 rounds of a wider range and a tighter goal. Probabilities are cut at 1.
7. **A quantile** uses the smaller tail. Search variable: `(r - x)/s_r` when `scale >= s_r`, else `asinh(r/scale)`. Bracket from `min(0,x) - s_r·z` to `max(0,x) + s_r·z`, narrowed to `x ± s_r·z` when that brackets the root (`z = -Φ^-1(p/2)`); `brentq` to `8ε`. If the change of variable loses the bracket, take `x` itself. Then the tails at the root `± tol/4` must bracket `p`, or it is `accuracy_unresolved`.
8. **Accept** as in §12.1, with the query's error added. **If not, search again** around the first root in plain units and accept that, or give up.

Step 8's second search was in no saved call. It runs when the standard error is under about 1e-6 of the estimate and `scale < s_r`, because `asinh` then costs more digits than the tail allows: `directed.student_t_fallback_search` reaches it, the lost bracket of step 7, and a limit past `MAX`. Of 1,300 quantiles of 325 random laws, 239 used it and none failed (from the script that follows this note).

## 13. Result fields

`=` marks what recompute compares on every row it covers.

| Field | Meaning |
|---|---|
| `posterior_available`, `posterior_reason_code`, `posterior_reason_context` = | §6 (the text `display` and `missing` are wording) |
| `posterior_model`, `posterior_scale` = | §2, §3 |
| `posterior_estimate`, `posterior_lb`, `posterior_ub` = | median and equal-tail interval, on the shown scale |
| `posterior_level`, `posterior_alpha` = | `1 - α*`, `α*` |
| `posterior_prob_favorable`, `..._reason_code` = | §4.2 |
| `posterior_latent_mean`, `posterior_latent_sd`, `posterior_components`, `posterior_student_t_state`, `posterior_relative_model`, `prior_spec` = | §5.1 |
| `prior_shrunk` | false; a marker of old files |
| `posterior_chance_to_beat`, `posterior_risk_if_shipped`, each with `_reason_code`, `_reason_context` = | table only, §4.3 |
| `posterior_queries`, `posterior_query_{0,1}_{value, operation, parameters, code, context}` = | table only, the same two |
| a run cell's `posterior` = | §5.3 |

## 14. A proposed clean design

*The proposal from before the unit was built. The unit stands in `increment/bayes.py`. File names and line counts below are the proposal's.*

**One law.** All three families are finite mixtures of Normals once updated: one component, `K` components, or the nodes of a sum over `v` (§2.6). So one small type answers every query, and today's 1,355 lines of solvers become one sum. Checked: with `v` on an even grid of step 1/16 over where the density is within `e^-700` of its peak, weights the density divided by their sum, components `N(x·g, s_r²·g)` and `brentq` for quantiles, every saved relative Student-t number is reproduced to 1e-10 or 1e-6 relative, today's reference integrals (§15) to 5e-15, about 25 to 60 times faster. The sum converges that fast because the density is smooth and falls exponentially on both sides. It fails only where `s_r·√g` underflows (a scale of 1e-260).

| Module in `increment/bayes/` | Holds | Lines (est.) | Today |
|---|---|---|---|
| `__init__.py` | names; `check`, `add`, `load` | 40 | `cfg`, `exe`, the refusals |
| `priors.py` | `Normal`, `StudentT`, `Mixture`: checks, `kind`, `to_dict` | 170 | `pri` 1-391, `sm:2301-2461` |
| `laws.py` | the updates (§2.2 to §2.4, §2.6) and `Law(weights, means, sds)`: tails, band, quantile, loss | 260 | `pri` rest, `conj`, `rst` |
| `columns.py` | which point and error a row gives (§3), the columns, the reasons, reading a law back | 150 | `inf`, `eng`, `res`, `proj`, `tab` |

About 620 lines, for 2,060 of its own today and 243 shared; the one finished unit came to 1.8 times its estimate.

**The structure passed on:** `Likelihood(point, se, scale)`, `scale` in `log`, `lift`, `diff`, made from `(row, test)`; then `Law`.

**Columns** (`Row.extra`): `posterior`, `posterior_lower`, `posterior_upper`, `chance_better` as the API page says; and `expected_loss`, `chance_past_margin`, `posterior_reason`, `posterior_law` (JSON of the law or, for a Student-t, its four numbers). `incr.bayes.law(row)` returns the `Law` for any other question (`prob_beyond`, `prob_within`, quantiles), also from a loaded result. Without them a user loses today's risk, margin probability and thresholds.

**Is `add(row, metric, test)` enough?** Checked on every saved row.

| Row | Enough? |
|---|---|
| mean, ratio, dense conversion, quantile, CUPED on one number, segments, days, both sides, margins, several arms | yes: `lift.point`, `lift.se`, `test.spent()`, `test.null`, `metric.better`. `log1p(lift.point)` gives today's numbers |
| exact conversion | yes, but not from its effect (`Effect.se` is None): from `Row.successes` and `n_control`, `n_treatment`, by `compare.py`'s arm estimator. Its guard reasons come from there too, since `Row.reason` is about the exact row |
| a lift withheld | yes, from `Row.reason` |
| one-sided and selected | yes, given the **last** test: `spent()` is then the family's level |
| observational, relative | **no.** `Effect.se` is by contract the error of the log ratio; here it must be the delta-method error of the lift itself (§3) and a Fieller row has none |
| additive LATE | yes, with a prior stated `on="diff"`; a prior on the lift gives such a row no posterior and a reason (settled; defect 12) |
| several covariates or a category | **not from the metric**: `covariate="country"` is one name. Today declines; `add` needs to see it on the row |

**What the core lacks**, exactly:

1. Nobody calls `add`. `plan.settle` is the place, after the second cut, and it must keep the test it cut with: `again` is dropped today, and `_finished` gets the first one.
2. `Effect` needs a word for its error's scale (`se_scale`: `"log"` or `"lift"`), filled by the observational unit, or `add` cannot tell §3's first line from its third.
3. `Row.method` (or a field) must tell a multicovariate CUPED row from a one-number one.
4. `Row.reason` holds one reason; the posterior's own goes to `extra["posterior_reason"]`, which `result.py` must accept beside a row whose `reason` is None.
5. `_units.py` needs `"prior": "incr.bayes"` in `UNITS` and `"bayes"` in `NAMESPACES`; each prior carries `kind = "prior"` and its family inside `to_dict()`.
6. `Test.spent()` exists and is the right number. `check(spec)` suffices for refusals 3, 5 to 8, 12 and 14.

**Settled:** a prior is on the lift; `on="log_ratio"` and `on="diff"` on the prior keep today's two other scales. What led to it: (a) The API page had priors on the lift only. Today's unwrapped family on the log ratio (59 of the 117 saved calls use it, and it is what the guide calls existing declarations) then has no spelling; `incr.bayes.Normal(mean, sd, on="log_ratio")` keeps it, at about 60 lines (the `log` losses and the `k` nodes of §2.4). (b) Where today says `numerical_unavailable` and the sum has a number, the new answer is better but differs; the calls are in §11's last row. (c) A flat law (two far equal modes) should still give no median: give a quantile only when moving `p` by 1e-10 moves it by less than `1e-9 + 1e-6·|value|`.

## 15. Today's known-truth checks

| Check | What it knows | Where |
|---|---|---|
| Relative Student-t: tails, losses, median, extreme quantiles | independent integrals in `r` and high-precision identities, 4 laws by 6 numbers and about 20 more | `trp:50-206`, `trp:518-556` |
| The working model is self-consistent: truths drawn from the prior, 2,048 per family | uniform probability transform (DKW bound) and 95% inclusion, Normal, mixture, Student-t with 1 and 4 df | `trp:449-515` |
| Log mixture: quantiles, tails, losses | quadrature; rescaled densities at extreme scales | `tmp:241-261`, `tmp:306-349` |
| The `k`-node expansion | variance and density of the Student-t | `tmp:133-150` |
| A mixture's far tail when a weight nearly underflows | 400-digit inversion | `trc:277-294` |
| `s_r` equals the gradient of the ratio of raw means | algebra | `tsp:391-417` |
| Raw outcomes, 13 settings and fixed truths | six discrepancies found and kept as findings (`drb:114-119`) | `crv:1-40` |
| "Coverage of a mixture posterior" | the sampling interval instead (defect 19) | `tmp:781-817` |

They were read, not run. The first two are worth carrying over: `Law` can be tested against the same integrals.
