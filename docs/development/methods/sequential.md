# Looking while an experiment runs: the method

What today's package (`increment/`, tag `answer-key-2026-12-25`) does so that results may be read at any time: the plan fixed before the data, the order in which units are revealed, the two confidence sets that hold at every look, the family of secondaries, and what one look hands to the next. Written so that it can be implemented without reading that code. It cites `docs/development/methods/plain.md` ("plain") and `docs/development/methods/decisions.md` ("decisions") instead of repeating them.

Checked by recomputing the saved calls of `pilot/cases/sequential_old.json.xz` with scripts that follow this note and never import `increment` for a number: `pilot/evidence/sequential/method/recompute.py`, with `core.py` (sets and evidence), `declare.py` (registration), `reading.py` (records), `chain.py` (state), `rows.py` (family and rows), `verify.py` (reading a saved state). Report: `pilot/evidence/sequential/reports/method.md`. **ran** names a saved call that shows the rule; **read** means only the code was read.

**File keys.** Under `increment/`: `am` estimation/asymptotic_mean.py · `aj` estimation/asymptotic_joint.py · `ce` estimation/_certified.py · `sl` estimation/_sequential_likelihood.py · `si` estimation/_sequential_inversion.py · `sr` estimation/sequential_result.py · `rt` estimation/sequential_runtime.py · `pol` estimation/sequential.py · `fam` estimation/family.py · `res` estimation/results.py · `dia` estimation/diagnostics.py · `ss` semantics/sequential.py · `ra` semantics/rational.py · `sm` semantics/models.py · `st` sequential_state.py · `so` sequential_source.py · `fr` _frame_sequential.py · `cap` _source_sequential.py · `pa` _predeclared_adjustment.py · `qc` query/sequential_capture.py · `nat` query/native_source.py · `art` query/artifact_reader.py · `sc` readouts/_sequential_scope.py · `msc` readouts/_multiplicity_scope.py · `com` readouts/_common.py · `int` _interpretation.py · `evl` decide/evaluator.py · `pln` plan.py · `src` sources.py · `dw` decision_wire.py · `fp` _frame_panel.py · `cfg` _analysis_config.py · `fra` frame.py. Under `docs/`: `g` guides/sequential-inference.md · `r` reference/sequential-contracts.md · `rf` reference/result-fields.md · `fi` reference/family-inference.md.

**Where the line is drawn.** In scope: everything from a declared sequential plan and one finalized value per unit to the rows and the saved state. From other units, taken as given: the per-unit value (window, cap, missing policy: plain §1, the `days`, `winsor` and `cuped` notes), the per-unit table a warehouse or an artifact produces (its columns are listed in §1.3; how it is built is the warehouse's), roles, sides, margins and the program's verdict (decisions §2-§4), the arm-size check (`srm-health`), sizing (`sequential_sizing`). `estimation/_sequential_likelihood.py` and `_sequential_inversion.py` also hold exact Gaussian laws; every public route refuses them (`st:112-124`), so they are not described.

**Notation.** `c`, `t` control and treatment arm; `n_c`, `n_t` units revealed, `N = n_c + n_t` of that pair; `S` an arm's centred sum of squares or products; `r` a ratio treatment/control, `r0 = 1 + δ` with `δ` the null lift; `λ = 1/ρ²`; `α` the level of one cell; `q` the family's rate; `A` treatment arms, `L` segment values, `m` family members, `R` selected ones. `ln↓`, `ln↑` are the two ends of the enclosure of §12.1. All sums, sets and comparisons are in exact fractions unless a step says float.

**Where the documents and the code disagree** (code and saved outputs win):

| Document says | Code does | Evidence |
|---|---|---|
| Sets can be "empty" (`g:94`, `rf:1001-1004`, `r:414-416`) | never: the observed ratio is always inside. `D(r̂) = 0`, so the quadratic is not positive there; the exact set contains the maximum-likelihood ratio | derived in §2.2; no saved call has it |
| A saved envelope holds "a version-3 compiled plan" (`r:255-257`) | an asymptotic plan is written with `wire_version` 5; 3 and 5 are both read (`dw:345`) | ran: `state.moments_replay.envelope` |
| Once a reader's live state holds a freeze, a parent taken before it is refused (`r:241-245`) | only by a capture on a live panel, warehouse or artifact reader (`st:891-911`). A summary reader links the same stale parent and declares its freeze again | ran: `state.stale_parent_after_freeze.link_to_earlier_parent` against `state.panel_stale_parent.stale_parent_refused` |
| Such a parent refuses with `sequential.continuation.rewrite` (`r:241-245`) | a parent that froze the same cell at another look refuses with `sequential.freeze.dropped` (`so:1540-1544`) | ran: `directed.late_links.frozen_look_to_a_parent_frozen_earlier` |
| Assigned records "have the same identities with or without triggered commitment" (`r:762-764`) | declaring the trigger changes `registration_id` and `prefix_id` | ran: `state.triggered_looks.same_assigned_identity` |
| Attaching a triggered chain raises `continuation.legacy` (`r:756-760`) | from a definitions reader it raises `continuation.rewrite`, because the registrations differ first; the `legacy` branch (`so:1478-1482`) needs equal registrations | ran: `state.triggered_looks.attach_chain_to_assigned_only_parent`; the branch read |
| Use `family=False` for uptake beside segments (`fi:325-328`, `r:643-644`) | it registers and captures, but no call can read it: each way to name the estimand is refused | ran: `segments.declarations.with_compliance_separate`, `.breakout_with_estimands`, `.with_compliance_and_exclusion` |
| Floats bind their binary value, except `baseline_rate` and the uptake policy, which bind the typed decimal (`r:290-293`) | one more exception: the level a selected row may not pass is the typed decimal (`fam:554`), so a cell registered at the binary 0.05 is reissued at 1/20, a hair lower | ran: `auto.asymptotic_roles.all_roles` |
| "Missing members keep their budgets" (`fi:318-319`), in the section on segments | true of asymptotic Bonferroni; under exact Bonferroni each row also names a family (`family_procedure`, `family_axes = segment`) with no size, rate or selection | ran: `segments.views_and_corrections.exact` |

**Behaviour that looks like a defect** (reproduced, not fixed). Numbers 1 to 14 of `pilot/evidence/sequential/reports/reference.md` are not repeated. Found while proving this note:

1. **A set in two pieces becomes a bare point in `result.effects` of a segment or as-of view**: no ends, no level, no reason, no `disconnected` (`int:1808-1868` finds the retained result only on a whole-window row). The readout row beside it is right. ran: `route.segments.asymptotic`.
2. **A cell with no segment data can be a typo.** With a pandas nullable Boolean column the labels are `True` and `False`, so declared `true` and `false` stay empty for ever, silently. ran: `segments.label_kinds.nullable_boolean`.
3. **`finalized="yes"` is accepted**; any true value declares the outcomes final. ran: `refuse.argument_types`.
4. **A look's date may go backwards when linking.** A capture refuses an earlier date (`st:1110-1122`); `sequential_snapshot(previous=)` replaces the date without that check (`so:1603-1606`). read.
5. **`status = "empty"` and its branches** (`si:380-392`, `res:2656-2657`) are unreachable for public laws. New code can leave them out.

## 1. The data

### 1.1 What every source hands over

One record per unit, in reveal order: the unit id as text, the arm as text, the value of **every** registered metric together, the declared segment's value as text, and a small identity of the source. All modelled metrics must be there (`st:1156-1161`). The sequence is only valid if every unit's outcomes are final, the order does not depend on outcomes, and a value never changes after a look has read it; the caller asserts this (`finalized=True`), the package can check only the last (§5).

**Reveal order**: first exposure ascending, then the unit id **as text** (`fr:27-47`, `qc:289`). Integer ids of one day come as 0, 11, 16, 19, 3, 8: ran `directed.families_in_every_view.numeric_ids_reveal_as_text`. Row order never matters. Text exposures are ranked by the day-axis label rules (ISO dates, `d7`, numbers); a text that has no such order refuses `frame.asof.day_axis_unorderable`.

**A vector per unit**, by law: `(Y)`, `(Y, X)`, `(N, D)`, `(N, D, X)`, or a 0/1. A Boolean counts as 0/1, an integer stays exact above 2^53, a float is its exact binary value; NaN and infinities refuse (`st:946-957`).

### 1.2 Dataframes

| | Summary frame | Unit-day panel |
|---|---|---|
| A look | taken when the frame is bound; every row is final | `capture_sequential(..., finalized=True, as_of=d)` |
| Units in a look | every row with an arm | exposed long enough: days from exposure to `min(d, observation end)` at least `max(0, W-1)`, with `W` the longest window of any metric or uptake (`fr:352-361`) |
| Value | the column; `missing="zero"` fills 0; then `lower_value`/`upper_value` clip it (`fr:105-133`) | sum over days `0 <= day < window` (a retention: any activity in its band; an uptake: any), then the clip. Sums are plain §4's correctly rounded floats, and only then exact (`fr:366-418`) |
| Enrolled counts | all units, unassigned ones apart | units first exposed by `d`, mature or not (`fr:279-298`) |
| `source_identity` | names of the unit, group and uptake columns | `{"first_exposure": text of the exposure}` |
| Look's date | none | `min(d, observation end)` |

A predeclared adjustment stores the one number `Y - θ(X - x0)` (`fr:120-125`), a missing `X` counting as `x0`. A fitted one stores `X`; then a missing `X` is 0 under `"zero"`, and `"impute"` refuses, because the centre would come from data not yet revealed (`fr:84-102`).

### 1.3 Warehouse and artifact

Handed over per unit: `v`, `d` (denominator), `x` (pre-period total) per metric, the anchor instant, the arm, and the day the longest window closes. In: units whose anchor day `+ max(0, W-1)` is on or before `as_of` (`nat:2968-2975`, `nat:6206`). A unit without events has 0. The anchor must be exact to the microsecond (`qc:291-297`) and is written as UTC text `2025-01-01T00:00:00.000000Z`, a naive instant read as UTC (`qc:180-188`). `source_identity` is `{"first_exposure" or "first_trigger": that text, "source_recipe": digest of the definitions}`; the digest is the warehouse unit's.

### 1.4 Triggered units

A second sequence over the units that triggered, anchored and ordered at the first trigger: outcomes strictly after the trigger, the covariate from before assignment (`nat:2943-2966`, `nat:6195-6225`). Every feed must be certified complete through `as_of` (`qc:30-48`), and a new unit whose window had closed by the previous look refuses (`qc:299-304`). No uptake in it (`ss:498-534`).

## 2. The two methods

### 2.1 Which one

`InferenceSpec(kind="always_valid")`: conversions and retentions, any number of arms, no covariate; the claim holds at any sample size. `kind="asymptotic_mean"`: means, ratios, conversions, retentions, one treatment arm; an approximation that improves with units. A plan has one kind; only the uptake of an encouragement is exact inside an asymptotic plan.

**Assumptions the documents state** (`g:97-128`, `r:386-430`): units assigned independently at fixed shares; every unit's vector revealed whole, in an order that does not depend on outcomes; final values. Exact: 0/1 outcomes with one rate per arm. Asymptotic: independent, identically distributed units; moments of some order above 2; positive limiting variances; a positive control mean; for ratios, denominators bounded away from 0; for covariates, a value fixed before assignment. The unit of independence is the assigned unit; clusters refuse.

### 2.2 Asymptotic: boundary and set

With each arm's estimate `f_c`, `f_t` (§3) and `V(r) = v0 + 2 r v1 + r² v2` the variance of `D(r) = f_t - r f_c`:

`K = (1 + λ/N) · (ln↑(1 + N/λ) - 2 ln↓(a))` (`am:164-171`)

The set is every real `r` with `D(r)² <= K · V(r)`. Its quadratic is `A r² + B r + C <= 0` with `A = f_c² - K v2`, `B = -2 f_t f_c - 2 K v1`, `C = f_t² - K v0` (`aj:336-341`, `am:374`). Solved exactly (`am:131-161`), by case:

| Case | Set |
|---|---|
| `A = 0`, `B = 0` | everything if `C <= 0` |
| `A = 0` | a half line ending at `-C/B` |
| discriminant `< 0`, or `= 0` with `A < 0` | everything |
| `A > 0` | the interval between the roots |
| `A < 0` | everything outside the roots: two pieces; everything if the root enclosures touch |

Roots: `√disc` lies between `k/s` and `(k+1)/s` with `s = 2^max(0, 100 - bits//2)`, `k` the integer root of `disc·s²`, `bits` the bit length of numerator minus denominator; each end is taken on the outer side (`am:121-128`). **Equality cases ran**: `directed.set_on_its_boundary` (fractions chosen so that `A = 0`, `disc = 0`, and an end exactly on the null). An empty set cannot occur: at `r = f_t/f_c`, `D = 0 <= K V`; at `f_c = 0` the set is unbounded.

**Level.** `a = α` two-sided. One-sided and not in a family: `a = 2α`, refused when `2α >= 1` (`am:254-269`). One-sided in a family: `a = α`, so that the set and the evidence of §2.3 agree (`am:272-280`).

**One-sided set** (`am:283-329`): the two-sided set joined with the half line that side never rejects: for `greater`, all `r` with `D(r) <= 0`. That is `[r̂, ∞)` when `f_c > 0`, `(-∞, r̂]` when `f_c < 0`; with `f_c = 0`, everything if `f_t <= 0`, else nothing is joined. `less` mirrors it.

**Rejects**: `D(r0)² > K · V(r0)`, strictly, and `D(r0)` on the tested side (`am:107-118`).

**Readiness**, in this order (`am:350-360`, `aj:431-441`): `missing_arm` (an arm has no unit); `insufficient_arm_observations` (fewer than 2); `before_declared_start` (fewer than `start_count`); then §3's reasons. The set is then everything, unavailable, with that reason, and nothing is decided.

**ρ**, fixed at registration (`am:190-214`, `so:738`): solve `x - ln(1 + x) = -2 ln α` in floats by at most 80 halvings of `[0, 2T+2]`, `T` the right side; `ρ = √(x / expected units)`, a float kept as its exact binary value. `ln α` is `log(numerator) - log(denominator)`, or `log1p(-(1-α))` when `α > 1/2`. `α` is the cell's own level, **not** `2α` for a one-sided one. Default 5000 units, both arms together. It moves width, not validity.

### 2.3 Asymptotic: evidence for a family

`ln e = (D(r0)² / V(r0) / (1 + λ/N) - ln↑(1 + N/λ)) / 2`; minus infinity when the cell has no set by §2.2's reasons other than a tight level, or when `D(r0)` is not on the tested side (`am:217-251`). A ratio's is capped at `(s/(1 + λ/N) - ln↑(1 + N/λ))/2 - w`, with `s` the smaller of the arms' `mean_D² / var(mean_D)` and `w` the width of that logarithm's enclosure (`am:173-187`, `aj:395-415`): then evidence never passes a level at which the denominators are not resolved. It is an approximation, not an e-value; the frame leaves `sequential_log_e` empty for it.

### 2.4 Exact: evidence and set

Each arm has a Beta(a, b) prior: Beta(1, 1), or `baseline_rate = p` gives Beta(10p, 10(1-p)) (`so:792-804`), the same in both arms. With `s` successes and `f` failures:

`ln Q = Σ_arms [ln (a)_s + ln (b)_f - ln (a+b)_n]`, `(x)_k = x(x+1)...(x+k-1)` (`sl:578-585`)

`L(r)` = the largest likelihood of the data over the null rates (`sl:605-662`):

- side `equal`: `p_t = r p_c`. `r = 0`: 0 if `s_t > 0`, else control's own maximum. Otherwise `p_c = u`, the smaller root of `S - [S(1+r) + r f_t + f_c] u + r (n_c+n_t) u² = 0`, `S = s_c + s_t`: `u = 2S / (B + √(B² - 4 S r (n_c+n_t)))`, which has no cancellation; with no failure in either arm `u = min(1, 1/r)`.
- side `greater` (null `p_t <= r p_c`): the unrestricted maximum if `s_t/n_t <= r s_c/n_c`, else as `equal`. `less` mirrors it.

`e = Q / L`. A cell rejects when `ln e >= -ln α` at `r0`, for its own side. **Both tails of a two-sided set are compared with `1/α`, not `2/α`**: at the true ratio both are bounded by one martingale (`si:617-620`).

**The set** (`si:444-544`, `si:603-715`). Lower end (side `greater`; not computed for `less`) and upper end (side `less`; not for `greater`) separately:

1. No treatment success: the lower end is 0. No control success: no upper end.
2. Try `r = 0`. If it is not rejected, the lower end is 0.
3. Try `scale · 2^k`, `k = 0..31`, `scale = max(1, rate ratio)`, until both a rejected and an accepted ratio are known. None: `unresolved`, and that end is open. ran: `directed.exact_evidence_ties.upper_end_beyond_every_doubling`.
4. Halve until the two are within 1e-8. The end reported is the **rejected** ratio, so the set is never too narrow.
5. A ratio where `e` equals `1/α` counts as neither; the two quarter points beside it are tried, and if neither decides, `unresolved` (`si:523-529`).

`status`: `abstained` when an arm has no unit (the set is `[0, ∞)`), else `unresolved` if an end is, else `full-domain` for `[0, ∞)`, else `interval`. An `abstained` or `unresolved` row that does not reject decides nothing (`res:3140-3152`); one that rejects does.

**Precision.** Today refines each logarithm until its enclosure is narrower than 1e-10, 1e-20, then 1e-40 (`si:47`, `sl:550-575`). The script instead evaluates at 70 digits and calls a gap below 1e-50 a tie; every probe decision, bracket and end agrees. ran at an exact tie and 1e-40 to either side of it: `directed.exact_evidence_ties`.

## 3. The metric kinds

State per arm: `n`, the means, the centred scatter `S`. Variances divide by `n²`, **not** `n(n-1)` (`am:370-371`, `aj:300-306`).

| Kind and law | Unit vector | `f` per arm | `V` |
|---|---|---|---|
| mean, conversion, retention: `scalar_mean` | `Y` | mean | `v0 = S_t/n_t²`, `v2 = S_c/n_c²`, `v1 = 0` |
| with a covariate: `adjusted_mean` | `(Y, X)` | `mean_Y - θ (mean_X - x̄)` | below |
| ratio: `ratio_mean` | `(N, D)` | `mean_N / mean_D` | below, no covariate |
| ratio with a covariate: `adjusted_ratio_mean` | `(N, D, X)` | both parts adjusted, then divided | below |
| conversion, retention, exact: `bernoulli` | 0/1 | successes / units | none |

`θ_Y = Σ_a w_a S_YX,a / Σ_a w_a S_XX,a`, `w_a = 1/(n_a(n_a - 1))`, leaving out an arm with fewer than 2 units or a constant `X` (`aj:159-173`): plain's CUPED slope, refitted at every look. `x̄ = (n_c mean_X,c + n_t mean_X,t)/N`.

**Gradient** (`aj:186-243`). For each arm let `g` be the derivative of `f` in its own outcome means: `(1)`, or `(1/M_D, -f/M_D)` with `M_D` the (adjusted) denominator mean; and `φ = Σ g_y θ_y`. The derivatives of `D(r) = f_t - r f_c` are, in the vector's order:

- control's means: `(-r g_c ; (n_c/N) φ_t + r (n_t/N) φ_c)`
- treatment's means: `(g_t ; -(n_c/N) φ_t - r (n_t/N) φ_c)`

the last entry only with a covariate: `x̄` moves with both arms. `V(r) = Σ_a h_a(r)' S_a h_a(r) / n_a²`; collect the constant, cross and square terms as `v0`, `v1`, `v2`.

**Reasons after readiness**, first that holds: no arm's `X` varies → `zero_covariate_variance`; a denominator mean is 0 → `zero_denominator_mean`; a denominator is not positive, or `M_D² <= K · var(M_D)` → `denominator_near_zero`; an arm's own variance or `V(r0)` is 0 → `zero_arm_variance` (`aj:467-503`). `var(M_D)` uses the gradient `(0, 1, -θ_D n_other/N)` in its arm and `(0, 0, θ_D n_other/N)` in the other (`aj:203-214`). The strict test on `M_D` uses the same `K` as the set, so a wider level can make a row available: ran `threshold.ratio_denominators.near_zero_wide_alpha`.

A conversion's count is exact; everything else follows from it. A ratio's two parts come from the same units, and a missing part refuses.

## 4. From set to row

### 4.1 Numbers shown

`lift` is the float nearest to `f_t/f_c - 1` computed exactly; none when `f_c = 0`, when an arm is missing, or beyond the float range (`sr:376-411`). It is the plain (or adjusted) estimate, never the centre of the set. `sequential_lower`, `sequential_upper`: the first and last end of the set minus 1, as the nearest float not inside (`res:4158-4170`). `lb`, `ub` and `level = 1 - α` repeat them only when there is a lift, the set is one piece and has an end (`res:4173-4205`). There is no p-value, no standard error, no arm mean and, outside segment views, no count on the row; `p_value()` refuses.

`stat_sig` is §2's rejection at the row's level, `None` when an asymptotic set is unavailable (`res:2645-2658`). `rejection_side`, on the ratio: `greater` if every piece lies above `r0`, `less` if below, else `split`. On the metric's own scale it is turned round when control is negative: control's sign is known when `f_c² > K v2`; when it is not, the sign of `D(r0)` is used if the null is 0, or below 0 with `D(r0) > 0`, or above 0 with `D(r0) < 0`; else no side (`res:2758-2800`, `sr:496-518`). ran: `directed.direction_of_a_rejection`. The words `favorable` and `adverse` follow from decisions §4.1.

### 4.2 The level of a cell

Fixed at registration, exact, from the compiled plan's levels (`so:393-431`, `so:521-543`). `a_j` is metric `j`'s level: a primary's is its compiled level divided by `A`; a guardrail's, a secondary's and an unnamed metric's is undivided. Uptake: the policy's level over `A · L`.

| Rows | Level | Family |
|---|---|---|
| whole window, not a secondary | `a_j` | no |
| whole window, secondary (and uptake with `family=True`) | `min(a_j, q/m)`, `m = A · members` | e-BH at `q` |
| segments, exact, `bh` (the default) | `min(a_j, q/m)`, `m = metrics · A · L` | e-BH; `q` is the view's own when it names one, else the plan's |
| segments, exact, `bonferroni` | `a_j / L` | no |
| segments, asymptotic, `bonferroni` (the default) | `min(a_j, q/metrics) / L` | yes, each cell judged at its own level |
| segments, `none` (the default for an encouragement) | `a_j` | no |

ran with two metrics: `directed.two_metric_segments`; three arms: `directed.three_arm_segments`. An encouragement refuses a corrected segment view, so its uptake is never divided by `L` twice. Role, side and null come from the compiled procedure; a guardrail's margin is its null.

### 4.3 The family

Members: every registered family cell, seen or not (`fam:480-596`). e-BH is decisions §3.5 on the values `ln e`: §2.3 for an asymptotic cell, the lower end of §2.4's for an exact one; minus infinity for a missing arm, an unready cell, and a ratio whose denominators are not resolved at the plan's own `alpha`. `q R/m` is exact. **Selected rows are cut again** at `min(q R/m, alpha)`, `alpha` the typed decimal, from the same state (`rt:393-414`); the others stay at their registered level. So a selected row's level can be wider or narrower than registered, and its interval need not exclude the null. `family_threshold` is `q R/m`; `family_guarantee` is `finite_sample` only if every member is exact.

An asymptotic family whose cells are all segments is not e-BH: a cell is selected when it rejects at its own level, is not cut again, and has no threshold (`ss:374-390`, `fam:369-442`).

Each population and each as-of day selects anew. ran: `directed.families_in_every_view`.

### 4.4 Which rows

One per registered cell, sorted by metric, arm, estimand, segment; a missing arm still has its row. A segmented plan is read only by its segment view (`com:218`, `so:1223`), any other only without one. `metrics=` and `estimands=` hide rows after selection (`sc:374-382`): the family does not shrink. With a trigger declared, each assigned row has a triggered twin; without a triggered chain, or for uptake, it is an unavailable row (§6). As-of rows are the same rows, one set per look's date. Verdicts: decisions §4, with a segment, as-of or uptake row always `not_evaluated` (`evl:299-331`).

## 5. State between calls

### 5.1 The registration

Everything above that must not move: `source_id` (the experiment), `definitions_id`, control, per metric its law with `ρ`, `start_count = 2`, treatment share, or its priors, per cell its level, side, null and family, `q`, the longest window. Automatic, or written by hand (`SequentialRegistration`) within the plan's levels (`so:1123-1145`). `registration_id` is the digest of its JSON.

**Digest**: SHA-256 of JSON with sorted keys, separators `,` and `:`, UTF-8 (`st:246-255`). Fractions are text `n/d` or `n`. Defaults are written out, except `asymptotic_family` (present only as `"e_bh"`) and `population` (only `"triggered"`).

`definitions_id` digests `{metrics (by name), design, population, source_mapping, transformations}` (`so:196-230`). `transformations` are the frame's metric specs in an older shape (`so:115-193`): each method without its `covariates`, which move to `covariate`, `covariate_missing` (default `"impute"`; `"refuse"` is spelled `"error"`) and, for several, `covariates`; when that shape cannot say the spec, the specs as they are. `filtration_id` digests `{"binding": definitions_id, "reveal": "joint_units_v1"}`.

### 5.2 A look

`version` (2 dataframe, 3 warehouse and artifact), the registration and its id, `records` (unit id, arm, digest of `{unit, assignment, segments, values as fraction text, definitions, source_identity}`; `st:1183-1196`), one state per metric, arm and segment, the enrolled counts, the date, the freezes, the chain of earlier looks (id, number of records, states, freezes, counts), the triggered twin. States are updated one unit at a time, exactly: `δ = x - mean`, `mean += δ/n`, `S += (n-1)/n · δ δ'`.

`prefix_id` digests `{version, registration_id, records, states}` plus `zzz_assignment_counts` when known and `zzz_frozen` (ids of the frozen cells, by metric, arm, estimand, segment) when there are any (`st:1238-1254`). The date, the chain and the twin are not in it. Reading a file back checks all of it again (§7.5).

### 5.3 The next look

`previous` is the saved look; on a reader that already holds one, that one is the default. In order (`st:1068-1286`): same `version`; same registration; the date does not go backwards (compared only within one type; text by day-axis order; a naive and an aware instant refuse); then every record of `previous` must come first, unchanged. The first one that differs refuses, naming its position, unit and what changed: `assignment`, `values_or_definitions`, `order` (it comes later) or `missing` (`st:322-349`). One float step is enough: ran `directed.one_float_apart.outcome_at_the_next_float`. New units are added to the saved states. Nothing new and the same counts: the same look comes back.

`append=True` with raw records passes only the new units, and checks nothing about the old ones.

A look taken without its parent can be linked afterwards (`so:1495-1600`): the same tests, then a freeze made at this look is declared again on the proven chain. A freeze made at a look the parent does not contain refuses: ran `directed.late_links`.

### 5.4 Freezing

`freeze=[metric]` stops every cell of that metric that has units in both arms, at this look, in both populations (`st:1351-1512`). The frozen cell keeps its counts and states; its evidence never moves again; its family is selected anew at every look, so `discovery` and the cut level can still change. It is one more entry in the chain at the same number of records. Nothing left to freeze, or an unknown name, refuses `sequential.freeze.invalid`.

### 5.5 Files

The look's JSON (`snapshot_from_json`: duplicate keys refuse; unknown keys refuse), or the one-row table of `export_moments`: `experiment_id`, `record_kind = "sequential_checkpoint"`, `moments_format = 10` (9 is read), `assignment_counts`, the compiled plan, the look's JSON, the source identity (`src:528-641`). Fractions in JSON are text: a signed integer, a quotient, or a plain decimal, at most 4,096 digits a part; whole-number literals are read, floats and exponents refuse (`ra:102-191`). `"0.05"` is 1/20, not the float: a file edited that way fails its digest (ran: `directed.one_float_apart.alpha_as_decimal_text`), while `n/d` in other terms is the same number.

## 6. Unavailable results

| Row | Missing | Reason, and where | ran |
|---|---|---|---|
| asymptotic, not ready or not resolved | set is everything, `stat_sig` null, no `lb`/`ub`; the lift stays if the means give one | §2.2, §3; `note`, `bounds.reason` | `threshold.asymptotic_start_and_crossing`, `threshold.variance_and_means`, `threshold.adjusted_covariates`, `threshold.ratio_denominators` |
| lift | `lift`, `lb`, `ub`; the set and the decision stay | `sequential_point_reason`: `observed control mean is zero`; `missing arm in retained cell`; `relative point exceeds binary64 range`; `zero_covariate_variance`; `zero_denominator_mean` | `directed.point_beyond_binary64`, `threshold.exact_arms_and_events` |
| asymptotic set in two pieces | `lb`, `ub` only; read `sequential_components`; `effects[]` says `disconnected sequential confidence set` | none on the row | `directed.one_sided_set_shapes` |
| open end | `sequential_lower` or `_upper` null, `open_side` `lower` or `upper` | none | `auto.exact_one_sided` |
| exact, an arm without units | set `[0, ∞)`, `abstained`, `ln e` minus infinity | `missing retained cell` | `threshold.exact_arms_and_events.control_only` |
| exact, end not found | that end; decided only if it rejects | `unresolved`; cause `sequential.endpoint.unresolved` | `directed.exact_evidence_ties.upper_end_beyond_every_doubling_less` |
| exact, null impossible | `ln e` is infinite: rejects | `null likelihood is identically zero` | `manual.cell_null_lift.exact` |
| triggered row, uptake | every number | `readout.cell.unsupported_request`, reason `triggered_uptake_unsupported` | `route.triggered_uptake` |
| triggered row, look without a triggered chain | every number | same code, `triggered_chain_uncommitted` | `directed.uncommitted_triggered_parent.assigned_only_parent` |

A cell that decides nothing gives its cause and `decision.evidence.unavailable` to the verdict (`evl:480-505`).

## 7. Refusals

Codes without a dot-prefix below are `sequential.<code>`, class `CapabilityError`, except `registration.invalid` and `wire.rational_invalid`, class `InvalidRequestError` (`st:45-65`, `ss:15`, `ra:82-84`). **V** protects validity, **H** is input hygiene. Kinds: A wrong argument, D bad data, U unsupported, O out of range. "ran" gives the call; "read" means only read.

### 7.1 Declaring, without data

| Condition | Kind | Code | | ran |
|---|---|---|---|---|
| `baseline_rate` outside (0, 1) | O | `definition.inference.baseline_rate_domain`, `DefinitionError` | H | `option.baseline_rate` |
| `baseline_rate` with another kind or a registration (`sm:2595`) | A | `definition.inference.baseline_rate_route`, `DefinitionError` | H | `doc.bind_manual_registration.with_baseline_rate` |
| expected size, adjustments (`sm:2582-2586`) with the exact kind | A | `registration.invalid` | H | `option.expected_decision_sample_size.exact_route`, `auto.predeclared_adjustment.exact_route` |
| segments: not one column, no value, an empty, repeated or non-text value (`ss:300-335`) | A | `registration.invalid`; wrong types `model.field.type` | V | `segments.declarations` |
| segments with a written registration (`sm:2591`) | A | `registration.invalid` | H | `segments.declarations.with_manual_registration` |
| uptake policy with `family=True` beside segments (`ss:47`) | U | `compliance.segmented_family_unsupported` | V | `segments.declarations.with_compliance_family` |
| uptake policy without a sequential kind (`sm:2855`) | A | `registration.invalid` | H | `directed.sequential_refusals.compliance_without_sequential_inference` |
| uptake policy: level outside (0, 1), null below -1 (`ss:284-289`) | O | `registration.invalid` | V | `refuse.declarations` |
| a registration, field by field (`ss:88-130`, `ss:253-271`, `ss:363-371`, `ss:441-486`): priors not proper; `ρ <= 0`; a level or `q` outside (0, 1); no model or cell; duplicates; a cell of control or of no model; Bernoulli null below -1; exact and asymptotic outcomes together; more than one arm, or different shares, for asymptotic models; family levels summing above `q`; two segment columns; uptake and outcome swapped | A, O | `registration.invalid` | V | `manual.registration_fields`, `manual.beta_prior`, `manual.scalar_tuning`, `manual.asymptotic_laws`, `manual.cell_alpha`, `manual.cell_null_lift`, `manual.gaussian_priors` |
| an assumption flag set to anything but true; a side not one of three | A | `model.field.literal` | V | `manual.registration_fields.reveal_flags`, `manual.cell_alternative` |
| exact and asymptotic models under one exact or asymptotic policy | A | `registration.mixed_requires_asymptotic_mean` | V | `directed.mixed_policy_refusal` |
| a fraction: Boolean, NaN, infinity, zero denominator, too many digits, other spelling, JSON float | A | `wire.rational_invalid` | H | `wire.rational_grammar`, `directed.one_float_apart.alpha_as_a_float` |

### 7.2 Binding a plan to metrics, design and columns, in the order checked

| Condition | Kind | Code | | ran |
|---|---|---|---|---|
| design not randomized or encouragement (`so:674-679`, `so:840-845`) | U | `route.unsupported` | V | `directed.sequential_refusals.exact_observational`, `.asymptotic_observational` |
| assignment declared blocked, adaptive, by quota or fixed counts (`so:947-961`) | U | `route.unsupported` | V | `option.allocation_scheme` |
| no allocation (`so:326-350`) | A | `source.invalid` | V | `directed.declaration_edges.encouragement_without_allocation` |
| asymptotic with two or more treatment arms; no treatment arm (`so:353-356`) | U | `route.unsupported` | V | `auto.exact_three_arms.asymptotic_refused`, `option.allocation` |
| a mean or ratio under `always_valid` | U | `definition.inference.always_valid_metric_type`, `DefinitionError` | V | `refuse.declarations.mean_under_always_valid` |
| quantile (`st:91-96`) | U | `route.unsupported` | V | `directed.declared_shapes.quantile` |
| a percentile cap (`st:97-109`) | U | `transform.unpredictable` | V | `auto.fixed_winsorization.upper_percentile` |
| a covariate under the exact kind (`so:870-876`) | U | `transform.unpredictable` | V | `route.mixed_covariate_cuped.exact_route_scalar_cuped` |
| CUPED without a covariate the source holds (`so:274-281`); a predeclared one on a ratio (`so:263-270`); several or categorical | U | `route.unsupported`; at `run` `estimation.engine.cuped_linear_sequential`, `UnsupportedRequestError` | V | `directed.cuped_sources`, `auto.predeclared_adjustment.on_ratio`, `route.mixed_covariate_cuped` |
| an adjustment for no metric (`so:706-710`); fewer than 2 expected units; no metric (`so:712-715`) | A | `source.invalid` | H | `auto.predeclared_adjustment.unknown_metric`, `refuse.declarations.uptake_only_asymptotic` |
| a prior on a metric (`pln:259`) | U | `route.unsupported` | V | `refuse.declarations.prior_on_metric` |
| `margin_abs` on a guardrail | U | `decision.absolute_arm.procedures_fixed_inference`, `InvalidRequestError` | V | `option.guardrail_margin` |
| any margin with an encouragement (`pln:697-705`) | U | `plan.encouragement.margin`, `UnsupportedRequestError` | V | run by `two_faults.py`, not saved |
| BH on asymptotic views (`so:380-385`) | U | `route.unsupported` | V | `directed.two_metric_segments.asymptotic_bh` |
| BH or Bonferroni on an encouragement's segments (`pln:386`) | U | `plan.corrected_encouragement_breakout`, `UnsupportedRequestError` | V | `directed.two_metric_segments.segments_with_uptake_bonferroni` |
| uptake policy on a randomized design; a metric named `uptake` (`so:475-486`) | A | `source.invalid` | H | `refuse.declarations.compliance_on_randomized`, `directed.declaration_edges.outcome_named_uptake` |
| uptake declared one-sided, so control never takes it (`so:1086-1091`) | U | `route.unsupported` | V | `refuse.declarations.one_sided_encouragement_uptake` |
| uptake policy's level above the plan's (`st:226-227`) | A | `source.invalid` | V | `option.compliance_policy` |
| written registration: control, arms, shares, sides, nulls, metrics or laws differ from the plan's; a level above the role's (`so:964-990`, `so:1050-1145`); definitions or source differ (`so:1376-1383`, `so:1460-1467`) | A | `source.invalid`; a law that does not fit the metric `route.unsupported` | V | `registered.frame_mismatches`, `registered.panel_and_definitions` |
| a window longer than registered, or none (`so:1044-1047`) | U | `route.unsupported`; a panel's uptake `source.invalid` (`fr:239-246`) | V | `route.unbounded_windows`, `registered.panel_and_definitions.panel_window_too_short` |
| clusters (`fr:143-149`, `so:1384`) | U | `route.unsupported` | V | `refuse.declarations.clustered` |
| `missing="skip"` with nulls declared away (`so:1423`) | U | `route.unsupported` | V | `missing.outcome_policies` |
| summary frame: no exposure column | A | `source.frame.sequential_exposure_date`, `InvalidRequestError` | V | `refuse.columns_and_roles.no_exposure_role` |
| switchback; triggered view of a dataframe | U | `source.frame.switchback.plan`; `facade.analysis.trigger_unsupported`, `CapabilityError` | V | `route.switchback_refused`, `route.triggered.frame_panel` |

**Which wins** (`so:836-892`, `so:672-730`; pairs of faults run by `two_faults.py`, not saved): uptake family beside segments, design, scheme, allocation and arms, metric type, cap, covariate, the view's correction. All of these come before the frame's exposure column and before any value is looked at: a blocked scheme wins over a missing exposure column and over a null outcome. Plain §7.1's checks of values come after.

### 7.3 Taking a look

| Condition | Kind | Code | | ran |
|---|---|---|---|---|
| `run` on a panel, warehouse or artifact before a capture (`so:1663`) | A | `capture.required`, with the call to make | V | `state.panel_horizons.run_before_capture` |
| not `finalized`; no `as_of` or not a date; an `as_of` off a number axis (`so:1033-1041`, `fr:332-336`, `fp:279`) | A | `source.invalid` | V | `state.definitions_looks`, `state.panel_day_axes.date_horizon_on_integer_axis` |
| record: id or arm not text or empty; unknown arm; repeated unit; metrics missing or extra; a value not 0/1, not finite, of another type or length; a declared segment missing (`st:1142-1181`) | D | `source.invalid` | H | `manual.records`, `manual.segmented_records` |
| a covariate null under `impute` or `refuse` (`fr:93-102`) | D | `source.invalid` | V | `missing.outcome_policies.covariate_null` |
| warehouse: a finer instant than a microsecond | D | `source.invalid` | H | `directed.definitions_instants.sub_microsecond_exposure` |
| warehouse: segments or clusters (`qc:112-116`) | U | `route.unsupported` | V | `doc.yaml_inference.clustered` |
| units in two arms | D | `query.integrity.mixed_assignment_units`, `InvalidRequestError` | V | `state.definitions_late_rows.mixed_assignment_error` |
| artifact without the pre-period or trigger parts | D | `route.unsupported`, `source.invalid`, `artifact.extension.missing` | H | `route.cuped_artifact_without_extension`, `triggered.feeds_and_views` |
| trigger: a feed not certified through `as_of`; no evidence; trigger written as SQL (`nat:2907-2915`) | D | `source.invalid`; `source.native.trigger_evidence_required` | V | `triggered.feeds_and_views`, `directed.sequential_refusals.trigger_written_as_sql` |

### 7.4 Continuing

| Condition | Kind | Code | | ran |
|---|---|---|---|---|
| dataframe look continued by a warehouse (`st:1049-1058`) | U | `continuation.legacy` | V | `directed.proof_versions.records_then_warehouse` |
| warehouse look continued by a dataframe (`st:1059-1065`) | U | `continuation.rewrite` | V | `directed.proof_versions.warehouse_then_records` |
| any declaration changed: level, side, metric, name, missing policy, cap, share, tuning, kind (`st:971`, `so:1503`) | A | `continuation.rewrite` | V | `state.refuse_changed_declarations` |
| the date goes backwards; naive against aware | A | `continuation.rewrite` | V | `directed.reveal_labels`, `directed.sequential_refusals.naive_then_aware_cursor` |
| an earlier unit changed, moved, was renamed, reassigned, removed; a unit arrived inside the prefix | D | `continuation.rewrite`, with `position`, `unit_id`, `changed` | V | `state.refuse_rewritten_prefix`, `state.definitions_late_rows` |
| triggered: a unit whose window had closed by the last look | D | `continuation.rewrite` | V | `directed.uncommitted_triggered_parent.late_unit_on_a_closed_day` |
| a parent that does not continue a live freeze (`st:899-909`) | A | `continuation.rewrite` | V | `state.panel_stale_parent.stale_parent_refused` |
| a parent frozen differently; a freeze the parent lacks (`so:1540-1551`) | A | `freeze.dropped`; `continuation.rewrite` | V | `directed.late_links` |
| the triggered twin dropped, or added later (`st:832-844`, `so:1478-1486`) | A | `continuation.rewrite`; `continuation.legacy` | V | read |
| `append=True` without a parent | A | `source.invalid` | H | `state.raw_refusals.append_without_parent` |
| freeze: unknown metric; nothing to freeze (`st:1450-1504`) | A | `freeze.invalid` | V | `state.freeze_refusals` |

### 7.5 Reading a saved look or envelope, in order

Not JSON or a duplicate key → `source.invalid`; not an object, an older version, or an asymptotic family without its recorded rule → `continuation.legacy`; a missing, unknown or mistyped field → `model.field.*`. Then (`st:697-808`): populations; last chain entry is `parent_id`; registration digest; repeated unit; states sorted and unique; `prefix_id`; the first chain entry has no freeze; along the chain, equal counts keep states and every freeze and must add a freeze or change the counts, larger counts keep the freezes, counts never fall; each earlier id; each freeze belongs to this chain; every state's unit count equals the records'. All `source.invalid`, all V. ran: `state.refuse_edited_file`, `state.refuse_edited_chain`, `state.legacy_asymptotic_family`. Eight of these are only read, because an edit trips an earlier check first: a freeze in the first entry, a cell frozen twice, a prior freeze changed at an equal count, a freeze declared at another prefix, counts that fall, an earlier id that does not match, a changed roster or law of the states, a state count that differs from the records.

Envelope (`src:528-641`): kind and payload; format 9 or 10; one row; experiment id; the plan's own version (`dw:783`); the counts against the look's. ran: `state.moments_replay.edited`, `directed.sequential_refusals.envelope`. A look of another plan or experiment: `source.invalid` (`so:1692-1704`), ran `state.moments_adoption`.

### 7.6 Reading results

| Condition | Kind | Code | | ran |
|---|---|---|---|---|
| segments read whole, or as of (`com:218`, `so:1223`) | U | `route.unsupported` or `source.invalid`, by reader | V | `registered.segments_and_arms.segmented_read_whole_window`, `directed.two_metric_segments.segments_with_uptake`, `directed.sequential_refusals.asof_over_segments` |
| another column or correction than registered (`so:1022-1031`, `so:1148-1184`) | A | `route.unsupported`, `source.invalid` | V | `registered.segments_and_arms`, `directed.declaration_edges` |
| the effect on takers; no `estimands` with an encouragement (`so:1281-1290`) | U | `route.unsupported`; `identification.encouragement.exclusion_required` | V | `refuse.declarations.encouragement_late`, `segments.declarations.with_compliance_separate` |
| daily rows | U | `readout.inference.disjoint_slices`, `UnsupportedRequestError` | V | `view.registered_asof_and_daily` |
| absolute scale; a prior or method at `run` | U | `route.unsupported` | V | `view.run_options` |
| `q R/m` of a family rounds to 0 | O | `allocation.alpha.underflow`, `InvalidRequestError` | V | `directed.sequential_refusals.family_share_underflows` |
| an edited saved row: level, ends, evidence (`sr:75-94`, `sr:140-162`) | D | `source.invalid`, `estimation.sequential_*` | V | `wire.saved_results` |

Uncoded errors: the reference report's defects 2 to 4.

## 8. Missing data

A null outcome refuses at binding (plain §7.1) unless `missing="zero"`, which counts 0; leaving units out by outcome is refused as unpredictable. A null exposure or arm refuses, or leaves the unit out under `on_unassigned="exclude"`, before the order is made. A panel's absent days are 0 for a total and "not active" for a retention. Null covariate: §1.2. An unseen arm or segment value keeps its cell, empty; an undeclared segment value is in the records and in no cell. ran: `missing.outcome_policies`, `missing.units_groups_and_exposures`, `segments.label_kinds`, `manual.segmented_records`.

## 9. Random procedures

None. No option takes a seed.

## 10. Reliability notes and diagnostics

One advisory, `estimation.cuped.covariate_imbalance`, per adjusted cell whose set is available (`dia:601-636`, `rt:259-324`): `g = mean_X,t - mean_X,c`, `v = S_XX,t/n_t² + S_XX,c/n_c²`; given when `g² > K v` with the cell's own `ρ` and level 1/1000. Its fields: both means, `g`, `√v`, `g/√v`, `√K` as floats (roots of the exact fraction), `N`, `alpha = 0.001`, the arms whose `X` is constant. It is checked at the level the row reports, so a reissue can add it. It changes nothing. ran: `advisory.covariate_balance_and_integrity`. A family's rows also carry the arm-size status of the assigned counts (`srm-health`).

## 11. Numerical care that changes outputs

The script does one step in plain floats at a time (`floats.py`), over 146 saved calls:

| Step in floats | What moves |
|---|---|
| running mean and scatter | every asymptotic `prefix_id` (96 calls); overflow in 4 calls (`numeric.float_edges`, `numeric.frame_edges`, `directed.point_beyond_binary64`, `manual.records`) |
| states rounded once to floats about a float centre, as the core's `Moments` | shown numbers by less than 1e-12 in 37 calls; the 3 overflow calls fail; the equality cases of `directed.set_on_its_boundary` change shape |
| `ln` in `K` and thresholds | below 1e-12 in 72 calls; `directed.set_on_its_boundary` and `directed.exact_evidence_ties` change a verdict or a shape |
| all of `K` | below 1e-12 in 76 calls; `directed.set_on_its_boundary` changes shape |
| `ln e` of asymptotic cells | nothing, except 3 calls that overflow |
| the quadratic | `threshold.variance_and_means` by 3.8e-10, `advisory.covariate_balance_and_integrity` by 1.1e-12, 77 calls below; 4 calls fail |
| `ln (x)_k` by `lgamma`, or `ln L` in floats | only the tie in `directed.exact_evidence_ties` |
| ends not rounded outward | below 1e-12 in 104 calls; ends near 0 in `numeric.float_edges`, `numeric.frame_edges` entirely |
| `float(f_t/f_c) - 1` instead of `float(f_t/f_c - 1)` | lifts near 0 entirely in `numeric.float_edges`, `numeric.frame_edges`; 87 calls below 1e-12 |

So exact arithmetic decides verdicts only at equality and near float limits; it decides **every digest**. Ends of exact sets are dyadic multiples of the rate ratio, so they are bit-identical whenever each probe decides alike.

**Rounding noise around zero**: none. Lifts of 1e-16 to 1e-12 in `numeric.float_edges` (`integers_above_2**53`, `floats_above_2**53`, `large_offset`, `large_offset_tiny_spread`, `huge_integers`) and `numeric.frame_edges` (`integers_above_2**53`, `large_offset`), with their ends, are true differences of large numbers. A float implementation returns noise there: compare those absolutely, on the scale of 1.

## 12. Published procedures

**12.1 Enclosure of a logarithm** (`ce:223-313`). `ln x` for a fraction: 0 at `x = 1`; else with `lost = max(0, bits(denominator) - bits(|numerator - denominator|))`, work at `75 + ⌈lost/3⌉` decimal digits (75: 60 asked for and 15 to spare; `lost` restores what is lost near 1); divide rounding down and up; take the correctly rounded `ln` of each; step one unit in the last place outward. `-ln α` is used by its upper end, `ln(1 + N/λ)` by its upper end, so every rounding widens a set.

**12.2 The boundary** is Robbins' normal mixture (Robbins 1970; Howard and others 2021, `arXiv:1810.08240`) with the variance estimated, as in Waudby-Smith and others (`arXiv:2103.06476`). For `D/√V` with a Normal(0, ρ²) prior on the drift per unit, `e = (1 + Nρ²)^(-1/2) exp( z² Nρ²/(2(1 + Nρ²)) )`; `e >= 1/a` solved for `z²` is `K`. `ρ` minimizes the width at the expected `N`: with `x = Nρ²`, `x - ln(1+x) = -2 ln α`. The factor 2 of a one-sided level uses one tail of the symmetric boundary; crossing both tails at different looks is the part not covered (`r:435-440`).

**12.3 The covariate-adjusted and ratio forms** are the delta method on the same boundary: Lindon, Ham, Tingley and Bojinov (`arXiv:2210.08589`), Schmit and Miller (2022).

**12.4 The exact test** is a universal-inference e-value (Wasserman, Ramdas and Balakrishnan 2020) with a Beta mixture on top: `Q` is the chance the prior gave the observed sequence, `L` the best the null can do. `Q/L(θ)` at the true rates is a martingale from 1, so by Ville (1939) it ever reaches `1/α` with chance at most `α`. The prior weight 10 is a choice of the package (`calibration/bernoulli_prior.py`): the largest tried that keeps power when the declared rate is half the true one.

**12.5 e-BH**: Wang and Ramdas (`arXiv:2009.02824`), decisions §3.5. **Reissue** at `q R/m`: Xu, Wang and Ramdas (`arXiv:2203.12572`).

## 13. Result fields

Compared for every saved row, with every field of the retained result (`sequential_result`), state and chain.

| Field | Rule |
|---|---|
| `metric`, `group_id`, `estimand`, `analysis_population` | the cell; `itt` or `compliance`; `assigned` or `triggered` |
| `dimension`, `dimension_value`, `n_control`, `n_treat` | segment views only |
| `ds` | as-of views: the look's date |
| `role`, `multiplicity_status`, `metric_type`, `preferred_direction`, `method` | decisions §2, §4; `method` is `cuped` with any adjustment. Segment rows: `exploratory_family` when corrected, else `exploratory_unadjusted`. Uptake: `undeclared_plan`, or `declared_plan` inside the family |
| `inference`, `sequential_validity_regime`, `reference_kind` | `always_valid`, `finite_sample` or `asymptotic_mean`, `asymptotic_sequential`; always `sequential` |
| `alternative`, `null_lift` | the cell's side; the null as a float |
| `lift`, `lb`, `ub`, `open_side`, `level` | §4.1 |
| `sequential_lower`, `sequential_upper`, `sequential_components` | outward lift ends; asymptotic only: each piece as ratio fractions |
| `sequential_status` | `bounded`, `ray`, `disconnected`, `full`, `unavailable`; `interval`, `full-domain`, `abstained`, `unresolved` |
| `sequential_alpha` | the level the set was cut at, as a float |
| `sequential_log_e` | exact only: a float at or below `ln e`, within 1e-12; minus infinity or infinity as in §6 |
| `sequential_point_reason`, `note` | why there is no lift; the set's or the evidence's reason, else that |
| `stat_sig`, `decision_available`, `point_available`, `sampling_available`, `decision_scope_complete` | §4.1, §2.4, §6 |
| `discovery`, `family_procedure`, `_q`, `_size`, `_threshold`, `_nominal_alpha`, `_guarantee`, `_axes` | §4.3; `e_bh` or `bonferroni`; `metric, arm` and `segment` |
| `advisories` | §10 |
| `failure_code`, `failure_context`, `sampling_reason_code` | §6, unmonitored triggered rows |
| `effects[]` | the same lift and ends; `geometry = disconnected` and `intervals` for a set in pieces; an exact row lists its one interval |
| `decisions` | decisions §4 with §4.4 |

## 14. A proposed clean design

*The proposal from before the unit was built. The unit stands in `increment/sequential/`. File names and line counts below are the proposal's.*

**Two modules**, `increment/sequential/`, one unit with its sizing (sizing's lines are its own note's):

| Module | Does | Lines |
|---|---|---|
| `boundary.py` | `K`, `ρ`, evidence, readiness, the four laws as one gradient, the set, the one-sided join | 230 |
| `counts.py` | `Q`, `L`, the exact set | 150 |
| `look.py` | `check`, `needs`, `look`, `load`: order, digests, comparison with `previous`, family, rows | 330 |

About 710, against 10,301 in today's eighteen files of this scope [INFERENCE: the proof scripts `core.py` and `rows.py` hold §2-§4 in 904 lines, float variants included]. The private Gaussian laws, written registrations, their digests, the chain of ancestors, the wire formats and the second population go.

**Flow.** `look(reading, spec, previous) -> (rows, state)`. `Reading.units` gives ids, arms and exposure order; `Reading.values(metric, None)` the per-unit columns with missing values, `cap` and `floor` applied; `needs` answers `Needs(values=True)`, and with an encouragement also its uptake column.

**The state** (kind `look`): `spec` as `Spec.to_dict()`, `release`, `last` (latest exposure), `units` (count), `marks` (16 hex digits per unit: the start of SHA-256 over id, arm, segment and the exact values), `whole` (SHA-256 over them all), `shares` seen per arm. Every look receives every unit, so sums are recomputed: saving states, ancestors and fractions buys nothing. The next look checks the spec, that `last` has not gone back, and that its first `units` marks are the same; the first that differs gives its position, never the id. The value text is `float.hex()`, or the integer, so the rule is "the same number", as now.

**What the core has**: `quadratic_set` (`numerics.py`) returns float ends and is enough, as nothing else needs the fractions, but it raises when two pieces touch where today says everything; `up`, `down`, `nearest`, `exact`; `Moments` (rounding once moves shown numbers by less than 1e-12, §11); the slope in `compare.py`; `select`, roles, margins and `decide` in `plan.py`; `Sequential` with `method`, `expected_units`, `baseline_rate`, `segments`, `looks`.

**What it lacks**, exactly:

1. `numerics.log_bounds(value: Fraction, digits: int = 60) -> tuple[Fraction, Fraction]`, §12.1.
2. `analysis.analyze` has no branch that calls `look`, and `Result` no field for its state: `Result.state: object | None = None`, written by `spec.dump_value`, read by `spec.load_value` through `_units.find("look", "load")`. `UNITS` needs `"sequential"` and `"look"`.
3. `analyze(data, previous=look)` must take the spec from `look.spec` and refuse a different one. A new code `changed_look` (`InvalidData`): `field` is `spec`, `exposed` or `unit`; `details` the position and what changed (`arm`, `values`, `order`, `missing`).
4. A look returns rows, not cells, so the last step of `plan.settle` must be callable: `plan._finished(spec, metric, cell, row, test, lost)` without its `Cell`.
5. `plan.first_test(...)` counts `arms` with units and returns `share(...)`, a float rounded down. A look needs the **declared** arms, `min(a_j, q/m)` for a family cell, and `q R/m`, all as fractions: §4.2 in this unit, or a `Fraction` twin of `share`.
6. `cells.NEVER_MEMBER` takes an arm without units, or with one, out of its family. Here both stay in and are never selected.
7. `REASONS` has `no_units`, `too_few_units`, `zero_variance`, `zero_denominator`, `nonpositive_denominator`, `disconnected_interval`; missing are `denominator_near_zero`, `constant_covariate`, `interval_not_found`.
8. `Row.extra` gets `log_evidence`, `family_size`, `family_threshold`, and `pieces` as text for a set in two.
9. `Table.arrival` sorts ids by their own type, today by their text; `Reading.values` gives floats, today an integer above 2^53 stays exact. Two listed differences.
10. `spec._check_sequential` lacks: a quantile or custom metric, `prior`, `cluster`, `trend`, `missing="skip"`, `margin_diff`, two treatment arms under `"asymptotic"`, a mean, ratio or covariate under `"exact"`. They go in this unit's `check(spec)`.

**One listed departure from today** (decided after this note was proven): the large-sample method gives no verdict and no interval before 20 units in each arm; the row keeps its estimate, with the reason `too_few_units`. Looking after every unit from 2 units per arm raises false alarms up to 18% instead of 5%. It is a separate piece of code, off for the comparison with today.

**CORE.md's open points, settled.**

- *Which module leads under an encouragement*: this one. The effect of assignment is an ordinary sequential cell; uptake is a 0/1 metric that is always tested by the exact method, `apart` as the core has it (whole `alpha`, two-sided, decides nothing). The effect on takers has no sequential method: its row is left out and a note `late_not_sequential` says so. This unit reads only `design.uptake`; it imports nothing of the encouragement unit. Today's uptake policy (its own level, null, side, or a place in the family) has no option on the API page: listed as lost.
- *Format of the saved state*: above.
- *An adjustment fitted before the data*: no option. Today stores exactly `Y - θ(X - x0)`; a user who subtracts it in float64 and passes the column gets the same lift and ends to 3.6e-14 in 20 draws (`adjusted_column.py`). `x0` cancels at a null of 0 but shifts the lift when it is not the experiment's mean, which the user now sees. Fitting `θ` is the plain slope on earlier data.

**Also not on the API page, so lost unless added**: freezing a metric, reading assigned and triggered users in one call (two calls, two looks), as-of history of looks.

## 15. Today's known-truth checks

Tests that hold a number against something other than this code. The new unit needs their like; paths under `tests/`.

| Check | Test |
|---|---|
| `Q` sums to 1 over all outcomes and obeys the one-step recurrence, for 3 priors and n to 8; Beta(1,1) gives `1/((n+1) C(n,s))` | `estimation/test_sequential_proof_acceptance.py:104` |
| `e` for every pair of states to 4 looks equals an independent exact calculation, 3 sides, and rejects alike | `estimation/test_sequential_proof_acceptance.py:123` |
| all paths of 4 looks enumerated: chance of ever rejecting a true null at most α, at rates 1/2 and 1/1000 | `estimation/test_sequential_proof_acceptance.py:167` |
| 4,096 paths, shared control, two cells, stopping at the first discovery: mean `e` at most 1, false discovery rate at most `q`; also with one real effect, and with a frozen and a missing cell | `estimation/test_sequential_proof_acceptance.py:210`, `:243`, `:274` |
| the same through the public functions | `estimation/test_sequential_public_proof_acceptance.py:242`, `:320`, `:502` |
| the null maximum at an irrational root equals its closed form | `estimation/test_sequential_likelihood.py:475` |
| Beta(2,2) evidence contains the exact rational Bayes factor | `estimation/test_family.py:251` |
| a tie at `1/α` keeps an outer bracket | `estimation/test_sequential_inversion.py:324` |
| `ln` enclosure: exact at 1, reciprocal, narrows with precision | `estimation/test_sequential_proof_acceptance.py:400` |
| asymptotic set and evidence agree; a one-sided end equals the two-sided end at `2α` | `estimation/test_asymptotic_e_value_calibration.py:19`, `:87`; `estimation/test_asymptotic_mean.py:87` |
| mean of the one-sided asymptotic `e` at most 1 under the null; stopped family's false discovery rate, simulated | `estimation/test_asymptotic_e_value_calibration.py:118`, `:555` |
| the quadratic of `D² - K V` equals its definition exactly; an uncorrelated covariate gives the scalar set | `estimation/test_asymptotic_joint.py:824`, `:120` |
| time-uniform coverage of the three joint laws: 300 draws, 6 looks of 50 a side, upper bound on misses at most `α` plus a stated margin | `estimation/test_asymptotic_joint.py:909` (fast twin `:899`) |
| growing triggered cohort, 30 daily looks: rejections of a true null below `α`; peeking at the other population inflates the mean of `e` but not the crossing chance | `estimation/test_triggered_sequential_validity.py:96`, `:131` |
| fixed intervals read at every look do inflate; the mixture does not | `estimation/test_sequential_validity.py:424`, `:428` |
| states do not depend on order or on how the units were split over looks | `estimation/test_asymptotic_mean.py:427`; `estimation/test_sequential_likelihood.py:351` |
| `ρ` at run time equals the planner's | `estimation/test_asymptotic_mean_planning_equivalence.py:45` |

Outside the tests: `calibration/sequential.py` (coverage campaign) and `calibration/bernoulli_prior.py` (prior weight).
