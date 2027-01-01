# Assignment and bandit weights: the method

What 0.1 (tag `answer-key-2026-12-25`) does when it decides which arm a unit gets from its ID and a configuration, and when it turns results so far into bandit traffic weights, written so that it can be implemented without reading that code. Every rule cites `file:line`. The rules were checked by recomputing every saved call from raw inputs with code that follows this note only. "Ran" means 0.1 was run on that exact case; "read" means only its code was read. Saved calls are named in backticks.

**File keys**, files of 0.1; the first eleven under `increment/`. `init` assignment/__init__.py · `hash` assignment/_hash.py · `cfg` assignment/_config.py · `ev` assignment/_evaluate.py · `ty` assignment/_types.py · `ban` assignment/_bandit.py · `bw` estimation/_bandit_weights.py · `canon` _canonical.py · `err` errors.py · `osdk` _overlap_sdk.py · `ih` query/interaction_history.py · `proto` docs/reference/assignment-protocol-v1.md · `aguide` docs/guides/assign-experiments.md · `bguide` docs/guides/bandit-weights.md · `tban` tests/test_bandit_weights.py · `tsdk` tests/test_allocation_sdk.py · `vec` scripts/check_assignment_vectors.py

**Where the line is drawn.** In scope: the seven files of the unit (1,058 lines). Described only as far as results depend on them: the canonical JSON behind the bandit revision (`canon`; §5.2) and the error class (`err`; §7.4). Not described: `assignment/_archive.py` and the replay of decisions against a log (unit `overlap`), the persistent holdout comparison, the `AssignmentSpec` ledger, the JavaScript SDK, and what `run()` and the health checks do with bandit-assigned units (`combination.adaptive_run`).

**Notation.** A *bucket* is a draw in `0..9999`; `bps` are basis points, 10,000 to the whole. Bandit arms are `k = 1..K` in key order. For one metric, arm `k` has `n_k` results and either mean `m_k` and standard deviation `s_k`, or `y_k` successes. `B` is the bar. `N = Σ n_k`. `ε = 2^-52`. `F_k`, `S_k` are the chances that arm `k`'s true average is at or below, and above, a value; `Q_k(u)` has chance `u` below it, `Q'_k(u)` has chance `u` above it. `csum`, `psum` are the two float sums of §11.1.

**Behaviour that looks like a defect** (reproduced, not fixed; each ran on 0.1):

1. **A real difference can be read as rounding.** The allowance grows with the total count up to `1e-6` of the largest mean, and it is compared with the *pooled* spread, so one odd result beside very many equal ones disappears: 10^12 results at 1.0 beside a single 0.5 give 5000/5000, a thousand give 1318/8682 (`directed.flat_beside_one_result`, `directed.allowance_size`).
2. **An offset of 1e15 changes the weights** from 6112/1020/2868 to 3693/3693/2614 (`bandit.results.scale`).
3. **An arm steps from borrowed to own results at ten.** The same mean and spread give a chance of 0.448 with nine results and 0.999 with ten (`guide.bandit.ten_results`; documented, `bguide:336-342`).
4. **Flat data exactly at a number bar is not an even split.** Both arms show a chance of 0.5 of clearing, the weights are 4998/5002 (`bandit.results.flat`, sub-result `flat_at_a_number_bar`). A surprise more than a defect: the cheaper arm wins when it clears, and the arm with more results is the nearer one when neither does (§2.3).
5. **Which arm gets a leftover point can be decided by float rounding.** Three arms at 9333⅓, 333⅓, 333⅓ basis points: the first gets the point only because its float remainder ends one digit higher (`bandit.results.flat`, sub-result `flat_fee_beside_arms_that_vary`; §11.3).
6. **Text is judged by two rules.** An arm key must be exactly `str` without surrogates; a metric name may be a `str` subclass or hold a lone surrogate (`directed.metric_names`, `bandit.refuse.arms`).
7. **Types are read unevenly.** `compile_allocation` takes only `dict`, `list`, `str`, `int` and whole `float`, by exact type; `bandit_weights` takes any `Mapping` and any real number, but not a pandas `Series`, a pyarrow scalar or a 0-d array (`config.root`, `config.enrollment_bps`, `bandit.inputs.types`).
8. **Accepted where a refusal might be expected:** `protocol: 1.0`; a rate of `-0.0`; a holdout named like a *layered* experiment; a configuration with nothing to decide on; anything at all in a field that is not read (`mean` when `n` is 0, `sd` when `n` is below 2) and in metrics the goal does not name (`config.root`, `config.holdouts`, `bandit.results.none`).
9. **An arm left out of the call gets no weight and no error** (`guide.bandit.limits`; documented, `bguide:161-164`).
10. **The evaluator cannot be pickled, deep-copied or hashed** (`TypeError`), and `AllocationEvaluator(config)` builds an object that fails at the first `decide` with `AttributeError` (`evaluator.object`).

## 1. The data

### 1.1 Configuration

A decoded JSON object, never JSON text (`cfg:258-276`). Every object must be exactly a `dict`, every array exactly a `list` (`cfg:100`, `cfg:111`). All fields are required except the root's `holdouts`, which defaults to an empty array (`cfg:270`); `null` is not an omission.

| Object | Fields | Rules beyond the types |
|---|---|---|
| root | `protocol`, `revision`, `experiments`, `layers`, [`holdouts`] | `protocol` is 1; `revision` is text (§1.2). Empty arrays are fine |
| experiment | `key`, `enrollment_bps` 0..10000, `arms` | keys unique among experiments (`cfg:162-178`) |
| arm | `key`, `weight_bps` 1..10000 | at least two; keys unique within the experiment; weights total exactly 10,000 (`cfg:137-159`) |
| layer | `key`, `ranges` | key unique among layers **and** experiments; may be empty (`cfg:209-224`) |
| range | `experiment`, `start_bps`, `end_bps`, both 0..10000 | names a configured experiment that is in no other range of any layer; `start < end`; ranges of one layer do not overlap, touching is allowed (`cfg:181-206`) |
| holdout | `key`, `held_out_bps` 0..10000, `targets` | key not a holdout key, a layer key or a standalone experiment key; at least one target; each target is a layer or a standalone experiment, in at most one holdout and once in it (`cfg:227-255`) |

An experiment named by some range is *layered*; the others are *standalone*. The **decision targets** are the layers and the standalone experiments (`cfg:266-269`). Order inside any array never changes a decision.

### 1.2 Text and integers

- **Text** is exactly `str` (no subclass), not empty, and has no code point U+D800..U+DFFF (`cfg:22`, `cfg:79-80`). Nothing is trimmed, normalised or coerced. It governs every key, the revision, targets and unit IDs.
- **Hashed text** (unit IDs; experiment, layer and holdout keys; not arm keys or the revision) must encode to at most `2^32 - 1` UTF-8 bytes (`hash:10-14`).
- **An integer** is exactly `int`, or exactly `float` with a whole value; then it must lie in the field's range (`cfg:129-134`). So `5000.0` and `-0.0` pass, and `True`, `NaN`, NumPy integers and `Decimal` do not. It is stored as `int`.

### 1.3 The decision call

`decide(target, unit_id)` and `holdout_membership(holdout_key, unit_id)`: one unit per call; no table comes in or goes out (`ev:41-60`, `ev:62-81`).

### 1.4 Bandit input

`bandit_weights(arms, spec=None, *, minimize=None, maximize=None, require=None, **keywords)`; in 0.1 (`ban:213-219`) there was no `spec` and no keyword of one. `arms` that is a `Mapping` holds the sums, as below, and takes no `spec` and no keyword of one; a value that is neither a mapping nor a table (`None`, text, a number, a list, a tuple or a set) is refused after the goal (A1); anything else is read as a table (§1.5).

- `arms`: a `Mapping` of 2 to 50 arm keys (text of §1.2) to a `Mapping` of metric name to summary (`ban:106-125`). Arms are used in sorted key order (by code point, which is also UTF-8 byte order), whatever order they come in (`ban:118`).
- A **summary** is a `Mapping` with exactly the fields `n, successes` (*yes or no per unit*) or `n, mean` with or without `sd` (*a number per unit*) (`ban:128-141`). A metric is of one kind in all arms; the first arm in key order sets it (`ban:185-191`).
- The **goal** names one metric in `minimize` or `maximize`, exactly one of them given (`ban:77-81`). The **bar** is `require={metric: {"at_least" | "at_most": value}}`: one metric, not the goal's, one side (`ban:82-103`). A metric name is any nonempty `str`, subclass included.
- Only the metrics the goal and the bar name are read; every arm must report both (`ban:256-264`).

**Reading a number** (`ban:49-61`): not a `bool`; an instance of `numbers.Real` or `Decimal`; converted with `float()`, where an overflow or a signalling NaN is a refusal; then 0, or `1e-100 <= |x| <= 1e100`. **A count** is such a number with a whole value (`ban:64-67`), so `80.0`, `Decimal("80.0")` and `Fraction(160, 2)` are 80.

| Field | Read when | Domain |
|---|---|---|
| `n` | always | whole, 0..10^12 (`ban:147-151`) |
| `successes` | always | whole, 0..`n` (`ban:152-158`) |
| `mean` | `n >= 1`; else taken as 0.0 and never looked at | a number as above (`ban:159-161`) |
| `sd` | `n >= 2`; else taken as unknown and never looked at | a number as above, not negative; `-0.0` passes (`ban:162-173`) |
| bar value | always | a number as above (`ban:100-102`); for a yes or no metric also strictly between 0 and 1 (`ban:270-274`) |

With a mapping the caller computes the summaries. `sd` is meant with divisor `n - 1` (`bguide:106-107`); the formulas of §3.2 use `(n - 1) s²` as the sum of squares.

### 1.5 A table in place of the sums

Added after 0.1, as are `units` and the notes' `metric` and `arm` (§13): the rules are those of `increment/assignment/bandits.py`, checked against no saved call.

`arms` may be a table with a row per unit (in memory or in a warehouse) or a `Summary`, with `spec` and its keywords saying how to read it. The core's reader gives each arm's moments of the goal's and the bar's metric, so `missing=`, `cap=` and `floor=` act before the rule; a warehouse adds up in the warehouse. Then:

- A conversion is `n, successes`. A mean is `n`, the mean and the standard deviation with divisor `n - 1`, 0 with fewer than two values. An arm without a value has no results, `n = 0`. From here on the rules are those of a mapping.
- The arms are those of the table and those that only `design=`'s allocation names; its shares are not used. No arm is compared with another, so none needs to be the control.
- A goal or bar is `incr.mean` or `incr.conversion` without `covariate=`, `prior=`, `days=`, `method=` or a margin; `by=`, `trend=`, `sequential=`, `date=`, whole clusters and other designs are refused (`unsupported`), before data is read; so are `alpha=`, `alternative=`, `fdr=`, `segment_correction=` and `segment_fdr=` when declared, as a bandit tests no difference between arms. Other metrics of `metrics=` are not read. A `Summary` must hold each metric as the call declares it (`unknown_metric`) and be of neither clusters nor an encouragement; nor made with other `arm=`, `unit=` or `exposed=` than the call names (`conflicting_option`). In one from statistics, an arm with units and no row of the goal or the bar, or without the `sd` of two or more values, is `missing_values`.
- An arm the allocation lacks is `undeclared_arm`; fewer than 2 or more than 50 arms is `out_of_range`; an empty arm label is `invalid_option`.
- A mean's average and standard deviation are held to the sizes of §1.4, as a mapping's are: beyond `1e±100` is `out_of_range`, on `metrics`. Sums that the reader cannot hold at all it refuses first, as `not_representable`.
- The result also has `units`, those behind the sums (the triggered units where a source has a trigger), and `notes`: the reader's cautions about arm labels, about the units as a whole and about values left out or limited of the goal and the bar, as `incr.analyze` gives them.

## 2. The variants

### 2.1 A decision (`ev:62-124`)

`draw(stage, key, unit)` is the bucket of §9. In order:

1. If a holdout covers the target, compute the membership of §2.2. `held_out` ends the decision with that status.
2. Target is a layer: `b = draw("layer", layer key)`. The range with `start <= b < end` selects its experiment and `layer_bps = end - start`. No such range (a gap, or an empty layer): status `unallocated`. Target is an experiment: it is selected, with `layer_bps = 10000`.
3. `draw("enroll", experiment key) >= enrollment_bps`: status `not_enrolled`.
4. `b = draw("arm", experiment key)`. Arms are laid end to end from 0 in the order of their UTF-8 key bytes, each as wide as its weight (`cfg:151-159`); the arm holding `b` is `assigned`.

A rate of 0 lets nobody through its gate and 10,000 everybody. The gates use different stages in the hash, so they are independent draws; raising only the enrollment rate therefore keeps every earlier member and its arm (`guide.assign.ramp`).

### 2.2 Holdout membership (`ev:31-39`)

`held_out` when `draw("holdout", holdout key) < held_out_bps`, else `eligible`. `group_bps` is `held_out_bps` or `10000 - held_out_bps`. The key hashed is the holdout's, not the target's, so all targets of a holdout share one group per unit, and the membership inside a decision equals the one asked for directly.

### 2.3 Bandit weights: the chance of being the right pick (`bw:183-244`)

Each arm's true average on a metric gets a distribution (§3). Arms are treated as independent, and an arm's two metrics as unrelated (`bguide:354-357`). The goal metric's distributions are written `F_k, S_k, Q_k`, the bar metric's `F°_k, S°_k, Q°_k`.

| | no bar | bar `at_least B` | bar `at_most B` |
|---|---|---|---|
| `play_k`, chance of clearing | 1 | `S°_k(B)` | `F°_k(B)` |
| `miss_k` | 0 | `F°_k(B)` | `S°_k(B)` |

Both are computed as tails of their own, never as one minus the other (`bw:214-216`).

**Best among those that clear** (`bw:219-228`). With `u_i = (i + 0.5)/4000`, `i = 0..3999`, and `W_j = S_j` for `minimize`, `F_j` for `maximize`:

`right_k = play_k · (1/4000) Σ_i Π_{j≠k} ( miss_j + play_j · W_j(Q_k(u_i)) )`

Each factor is the chance that arm `j` is not both in play and better than `k`.

**Nobody clears** (`bw:232-243`), only with a bar. The pick is the arm nearest the bar:

`fall_k = miss_k · (1/4000) Σ_i Π_{j≠k} F°_j(q_i)`, `q_i = Q°_k(max(u_i · miss_k, 1e-300))` for `at_least`; `Π S°_j(q_i)`, `q_i = Q'°_k(max(u_i · miss_k, 1e-300))` for `at_most`.

If `Σ fall > 0`, `right_k += (Π_j miss_j) · fall_k / Σ fall`; the scaling takes out the grid's own error, since `Σ fall` would be `Π miss` exactly (`directed.fallback_total`). If it is 0 nothing is added.

**Shares** (`bw:172-180`). Arms whose results *as read* are equal (the summaries after the flat rule of §3.2; with a bar, on both metrics) all take the `right` value of the first of them in key order. Then `p_k = right_k / Σ right`. Equal arms so tie exactly (`directed.equal_arms_share`, `directed.equal_as_read`).

### 2.4 From chances to weights (`ban:199-210`)

`raw_k = 10000 · (0.10/K + 0.90 · p_k)`; `w_k = floor(raw_k)`; the `10000 - Σ w` leftover points go one each to the largest `raw_k - w_k`, a tie to the earlier key. The leftover count is 0 to `K`: all 50 equal arms floor to 199 in floats and each gets a point back (`bandit.arms.count`).

**Steered weights** (`steered`): the same rounding of `10000 · p_k` alone, with no even tenth in it. Then every arm at 0 is raised to 1, and each point comes from whichever arm is largest at that moment, the first on a tie. A caller that draws the even tenth first, with chance `even_bps` = 1000, and then draws the steered weights for the rest, gives each arm the chance `arms` states to within two basis points. The exception is the leaders: tied leaders share the points taken, and in total they are short by a further 0.9 or so of a basis point for each arm raised, on top of the rounding.

### 2.5 Groups by a property (`groups.py`, `spread.py`)

`find_groups` in `groups.py` makes the groups of a call with `vary_by=`; `_groups_of` in `bandits.py` calls it for a goal that is a yes or no or a number, with or without a bar. A property is a text column or a number column. A truth column is read as the texts `true` and `false`, in polars and in pandas alike, with or without a missing value, and its groups are named `member=false` and `member=true`. A text column is split one value against the rest. A number column is cut: at each value but the smallest when it has ten values or fewer (`FEW_VALUES` = 10), else at each of the nine deciles of the units with a value, repeats removed. Each cut is a value of the table, the lower of the two nearest to the decile, so a cut is never between two values. The cuts are made once, over the whole table. A unit with no value (missing, infinite, or not of the column's kind) is in neither side of a split, and a unit in no group gets the call's own weights, as does every unit of a table with no units yet, which has no group. A decimal property is read as the nearest float, from a dataframe and from a warehouse alike, so a unit at a cut is where its float puts it.

Steps 1 to 5 repeat until growing stops (step 5); then the sides join again (step 6).

**Results within the properties arms were handed out by.** A property is flagged when the table shows that arms were not handed out to its values alike, so that an arm given mostly to one kind of unit would otherwise be credited with that kind's results. The flag is made once per call, on the table's units, for each property in `vary_by`. Its values are binned as in the cuts above, with units that lack a value in a bin of their own. A Pearson chi-square test of independence between arm and bin is made at `FLAG` = 0.001. Bins and arms with no unit are left out of the test, and so is a bin whose expected count in the rarest arm is under `MIN_EXPECTED` = 5. When the test does not flag the property and more than two arms still have units, and any bin was left out of the test, the rarest arm's units leave the test and the test is made again. A flag at any round stands. A rare third arm could otherwise make the small bin leave, and one bin is no test.

**Cells and arms compared.** A cell is the units that share every flagged property's bin (`cells_of`). Within a set of units (the table, a group, or a side of a split), an arm is compared when it has enough raw results on every metric the call reads: `OWN` on a yes or no, `ENOUGH_NUMBERS` on a number. In a split's test, an arm is compared on a metric when it has enough on both sides. The counts are raw results, never the effective counts below.

**Leaving.** While more than two arms are compared and the kept cells hold under half of the set's units, the compared arm whose own cells hold the smallest share of the set's units leaves the comparison (the arm seen in the least of the set), ties going to the one with the fewest raw results. Two arms that entered together each bring nothing back alone, so the measure is the arm's own share, not what its leaving would bring back. An arm that has left is not compared, but its raw results stay. A bin in which a compared arm has no unit leaves with its cells, and this repeats until none does. When no cell is left, the compared arm with the fewest raw results leaves. The same holds on each side of a split's test.

**Weights.** Each compared arm gets a weight on each kept cell, starting at 1. For each flagged property in turn, the weights are scaled so that the arm's weighted share in each bin equals the set's share in that bin, counting every arm's units in the kept cells. This is iterative proportional fitting, as in raking (Deming and Stephan 1940). It runs at most `SWEEPS` = 10 rounds and stops when every share is within `SETTLED` = 1e-6 of its target. With one flagged property one round is exact. Where rounds have not settled after `SWEEPS`, the last round's weights are used.

**Estimates.** For an arm whose units carry weights `w`, `count = (Σw)²/Σw²` over its units is the effective count. A yes or no then has `n = count` and `s = m·count`, with `m = Σwy/Σw`, and step 3 applies to it. A number's mean is `m = Σwy/Σw` and the variance of that mean is `v = Σw²(y - m)²/(Σw)²`. Each side of a split is weighed on its own units, as a set. With no flagged property, every number is as steps 1 to 6 say.

1. **Splits of a group.** For each group and each property, a text property gives one split per value present, or one split when two values are present: the first value in sorted order against the other. A number property gives one split per cut: the units below the cut (`value < cut`) against those at or above it. A cut that leaves one side with no units is not tested. One value against the rest asks of each value what it does; a split for each pair of values would multiply the tests of step 5. Cuts at the values, or at nine deciles, bound the splits a number can give.

2. **Arms in the test.** A split is tested on a metric when at least two arms have enough results on each side: `OWN` = 10 for a yes or no metric, the count at which an arm is judged on its own, and `ENOUGH_NUMBERS` = 30 for a number. Thirty, and not fewer, because with fewer results a number's average is not yet near Normal, and the chi-square law of step 3 leans on that. An arm short of the count on either side is left out of that test, not out of the groups: its chance is not yet to be trusted, and the others are still compared.

3. **The statistic.** For each arm in the test, each side gets a mean and the variance of that mean:
   - Yes or no: `mean = (s + 1)/(n + 2)` and `variance = mean(1 - mean)/(n + 2)`. One yes and one no are added to each side (Agresti and Caffo 2000): a side with no yes, or no no, would otherwise have a variance of 0, and a thin side would look certain.
   - A number: the results are taken as deviations from the group's mean, which leaves their differences unchanged. Then `mean = s/n` and `variance = max((q - s·mean)/(n - 1), floor)`, where `q` is the sum of squares. `floor = 1e-12 × var` of the group's results on the metric (divisor `N`), so an arm with no spread on a side is tested at the floor, not at 0: a result with no spread would otherwise make that side certain. The variance of the side's average is `variance/n`.

   Where a property is flagged (see the paragraph above), a side is weighed instead: a yes or no takes `n = count` and `s = m·count`, so `mean = (m·count + 1)/(count + 2)` and `variance = mean(1 - mean)/(count + 2)`; a number takes its mean `m` and variance `max(v, floor/count)`, which is already the variance of the mean and is not divided by `n` again.

   A number's group is not tested on the metric when its results vary no more than rounding, `max|y| × min(n·ε, 1e-6)` with `ε` the float epsilon, or when its floor is 0: a difference that is only rounding would otherwise pass as real.

   With `d_k` the difference of the two sides' means and `v_k` the sum of their variances, `w_k = 1/v_k`, Cochran's Q is `Q = Σ w_k (d_k - d̄)²` with `d̄ = Σ w_k d_k / Σ w_k` (Cochran 1954). Each side keeps its own variance: a pooled one is wrong where the sides vary differently, and in the probes it made one test about four times too liberal. The chance is `P(χ² ≥ Q)` on `K - 1` degrees of freedom, `K` the arms in the test. The chi-square law is an approximation, since the variances are estimated. Where that underflows, the logarithm comes from Tricomi's U, which SciPy gives as `special.hyperu`: with `a = df/2` and `x = Q/2`, `log P = -x + a·log x - log Γ(a) + log U(1, a+1, x)`, since the upper incomplete gamma is `e^(-x) x^a U(1, a+1, x)`.

4. **The bar.** With a bar, step 3 runs on the bar's metric too. A split's chance is the smaller of its chances on the metrics, doubled when there are two metrics, and at most 1. A split tested on no metric has no chance. The doubling allows for the two metrics, as a Bonferroni factor does. The two statistics are not added: the two metrics of one unit are not independent, so their sum would not have the law of step 3.

5. **The best split.** Across all groups, properties and splits, the one with the smallest chance is chosen. A tie goes to the first in leaf order (left before right), then `vary_by` order, then value or cut order. Let `tested` be the number of splits that got a chance in this step. The split is kept when `chance × tested < LIMIT` = 0.01; in logarithms, `log chance + log tested < log 0.01`. The factor `tested` counts every split tested in the step, not only the chosen one, so that where nothing differs the chance that any of them passes is under the limit. The limit holds for one step of one update: nothing bounds the chance of a false group over all steps and updates, which is what the simulation measures. A kept split gives its group two sides: a text value's side and the others; a number's side below the cut and the side from it, each keeping the bounds the group has. Growing stops when no split passes, or when there are `MOST_GROUPS` = 20 groups, counted before joining (step 6). The strongest split is kept first, because the data favour it most; the others are tested again in the next round of steps 1 to 5.

6. **Joining.** Once growing has stopped (step 5), `_settle` walks the tree from the deepest split upward. The two sides of a split join into one group when both are still single groups, the same arm leads on each side, and that arm also leads the units of the group the join would make, by the same rule. A side's leader is the arm with the largest chance to be the right pick (section 2.3), taken over that side's own results of the arms with enough results there: `OWN` or `ENOUGH_NUMBERS` on the goal and, with a bar, on the bar too, whether or not the split was tested on both. The units of the group the join would make are led by the same rule, over the arms with enough results in them. That group is the split group's units, including any with no value of the split property, which are in neither side and go back into it when the sides join. A side with no such arm has no leader and does not join. Sides with one leader would get weights that point the same way, from fewer results each than the group they would make, so they join. Joining waits until growing has ended: a first split that changes no leading arm can still have, on one of its sides, a second split that does, and joined early the sides could not be split again. Example: with 1,400 of 2,000 and 180 of 200 yes on one side, and 20 of 200 and 260 of 2,000 on the other, the second arm has the higher yes rate on both sides (0.90 against 0.70; 0.13 against 0.10), and the first arm has the higher on the two together (0.645 against 0.20). Here the table shows that arms were handed out by plan, so each side is weighed over the plans as the set's units are, half each: A has 0.5·0.70 + 0.5·0.10 = 0.40, and B has 0.5·0.90 + 0.5·0.13 = 0.515. B leads both sides and the two together, so they join. The third condition still decides the joins that weighting leaves open: without a flagged property, the joined units are led on their raw results, and where their weights give another arm the lead, the sides stay apart. Repeat until no two such sides are left.

**What a result does not say.** A property that arms were once handed out by must stay in `vary_by`: without it the call cannot see the handing out, and the weights go back to the pooled ones. An arm with a few results at one value can lead everybody: with nine results of nine on one plan, and 300 of 2,000 on the other, it leads at 0.490 against 0.320 for the next arm, on an effective count of about 53. The effective count says how little such a result rests on.

An arm that left a comparison is judged on its raw results, as a call without `vary_by=` would judge it. Where its outcome moves over the values it was not seen at, a trend over weeks or an arm that entered last week, it is credited with its values' level.

The weights run at most `SWEEPS` = 10 rounds. Where they have not settled by then, the last round's weights are used, and they may not balance every bin.

A call's time grows with the cross of the flagged properties' bins, which is the count of cells. The measured numbers are in the limitations page.

A group's name lists each property with its values joined by `|`, the properties joined by ` & ` in the order of `vary_by`, such as `plan=free|team` or `os=app & plan=pro`. A number's condition shows as `visits<6`, `visits>=6`, or `6<=visits<9` when both bounds apply; `when` holds the same conditions. Each property that some unit lacks has a `missing_property` note with how many units lack it. A call with a flagged property has a `compared_within_property` note that names the properties, and `details["raw"]` and its sentence name the arms whose raw results stay as they come. Each group gets the weights of §2.3 and §2.4 on its own results, weighed over the flagged properties as above. Everybody's weights of the call (`w.arms`) are weighed the same way over all units; with no flagged property they are the pooled ones of §2.3 and §2.4. The cuts, the groups and the weights are computed from the units of the table and serve units that come later. `vary_by` is refused when it is empty or not a list of different names (`invalid_option`); when it names a column the table lacks (`unknown_column`) or a column the call reads as the arm, the unit, the goal or the bar (`conflicting_option`); when it names a date column (`unsupported`). It is also `unsupported` with a mapping of sums or a saved `Summary`, which hold no row for each unit; with a column of lists; and with a dataframe column whose values are of more than one kind (text, numbers or truth values), which is passed as text. `conditions.py` holds what a value is (`kind_of`), whether a unit meets a group's conditions (`meets`), and a group's name (`key_of`). `groups.py` finds the groups; `spread.py` holds the flag (`handed_out_by`), the cells (`cells_of`), and the weights (`weights_of`, `kept_cells`, `weigh`). `bandits.py` calls it from `_groups_of`; `_check_vary_by` and `_check_properties` refuse the names, and `for_unit` serves a unit its group.

## 3. The metric kinds

### 3.1 Yes or no per unit (`bw:54-75`)

`Beta(c + y, 1 - c + n - y)`, with `c = 1/2` for the goal's metric and `c = B` for the bar's: one imaginary result, worth `c` of a success. With no results the bar's metric gives a chance of clearing that reflects only the start.

### 3.2 A number per unit (`bw:83-154`)

**The start `c` and the pooled variance `v`**, over the arms with `n >= 1`:

| Step | Rule |
|---|---|
| no results in any arm | `c = 0` for the goal's metric, `B` for the bar's; `v = 1` (`bw:92-93`) |
| overall average | `a = m_1 + csum(n_k (m_k - m_1)) / N`, `m_1` the first such arm in key order (`bw:95-96`) |
| start | `c = a` for the goal's metric, `B` for the bar's (`bw:97`) |
| total squares | `SS = csum( (n_k - 1) s_k² + n_k (m_k - a)² )`, the first term 0 when `n_k = 1`; always about `a`, not about `B` (`bw:98-101`) |
| allowance | `tol = min(N ε, 1e-6) · max |m_k|` (`bw:78-80`, `bw:103`) |
| there is spread: `N >= 2` and `SS > (N - 1) tol²` | `v = SS / (N - 1)`; arms unchanged (`bw:104-105`) |
| flat (otherwise) | `g = a - c`. If `|g| <= tol` the level is `c` and `v = 1`; else the level is `a` and `v = g²`. Every arm with results now has mean = level and sd 0 (`bw:109-116`) |

For the goal's metric `c = a`, so a flat metric always gives level `a` and `v = 1`: arms with equal counts tie. An arm with no results keeps `n = 0`.

**The arm's distribution** is `centre + scale · t(df)` (`bw:130-152`):

| | `n >= 10`: its own results | `n < 10`: borrows |
|---|---|---|
| `df` | `n - 1` | `n + 2` |
| `centre` | `m` | `c + n (m - c)/(n + 1)` |
| `scale` | `max( max(s, 1e-6 √v)/√n , min(n ε, 1e-6)·|m| )` | `√( (v + (n-1)s²/2 + n (m-c)²/(2(n+1))) / ((1 + n/2)(n + 1)) )` |

At `n = 0` the right column is `c + √v · t(2)`; `s` counts as 0 where it is unknown.

### 3.3 The functions

| | Rate | Number, `z = (x - centre)/scale` |
|---|---|---|
| `F(x)` | `betainc(a, b, x)` | `stdtr(df, z)` |
| `S(x)` | `betaincc(a, b, x)` | `stdtr(df, -z)` |
| `Q(u)` | `betaincinv(a, b, u)` | `centre + scale · stdtrit(df, u)` |
| `Q'(u)` | `betainccinv(a, b, u)` | `centre - scale · stdtrit(df, u)` |

All from `scipy.special` (`bw:64-70`, `bw:147-152`).

## 4. From estimate to row

There is no interval, p-value, margin, level or relative effect: neither function tests anything. What is published is rounded as follows. Chances: `round(x, 4)`, Python's correctly rounded decimal rounding (`ban:290`, `ban:298`). Weights: whole basis points of §2.4, from the **unrounded** chances. Decisions carry only integers and text.

## 5. State between calls

Nothing is registered or stored by the package. The caller archives configurations and results.

### 5.1 The compiled configuration

`compile_allocation` copies every value it needs (`cfg:258-276`), so later edits to the configuration or to a returned record change nothing (`evaluator.snapshot`). Each decision returns a new plain `dict`. 0.1's object is a frozen dataclass around read-only mappings; its `repr` is `AllocationEvaluator()` and it equals another compiled from an equal configuration (`ev:25-29`, `evaluator.object`). Replaying means compiling the archived configuration and passing the same target and unit ID (`sequence.archive_replay`); a changed archive is not detected.

### 5.2 The bandit revision (`ban:294`, `canon:129-165`)

`"bandit-"` and the first 16 lower-case hex digits of SHA-256 over the UTF-8 bytes of

`[{"key":<k1>,"weight_bps":<w1>},{"key":<k2>,"weight_bps":<w2>},...]`

in key order, no spaces, weights in decimal, keys as JSON strings that escape only `"`, `\`, the five short forms `\b \t \n \f \r`, and other code points below U+0020 as `\u00xx` with lower-case hex. `/`, U+007F, U+2028 and everything above stay as they are (`directed.revision_escapes`). It is what Python's `json.dumps(arms, ensure_ascii=False, separators=(",", ":"))` writes. It names the weights and keys only: not the results, the goal or the chances (`bandit.revision`). `even_bps`, `steered` and `expected` are not in it, so records with equal `arms` share a revision. With groups (§2.5), the text hashed is one JSON object, `{"arms":…,"even_bps":…,"steered":…,"segments":[{"key":…,"when":…,"arms":…,"steered":…}]}`, in that key order and with the same escapes; `steered` is then in it as well.

## 6. Unavailable results

| Number | Null when | Reason recorded |
|---|---|---|
| `chance_clears_bar` (whole) | the call has no bar (`ban:286-287`) | none |
| `chance_clears_bar[arm]` | that arm has no results on the bar's metric (`ban:288-292`). Its chance still enters the weights | none |
| `membership` | no holdout covers the target (`ev:82-83`) | none |
| `experiment`, `layer_bps`, `enrollment_bps` | status `held_out` or `unallocated` | the status |
| `arm`, `arm_bps` | any status but `assigned` | the status |

## 7. Refusals

Every refusal is `InvalidRequestError` with a code and the context `field`, `reason` (`cfg:13-21`, `ban:17-24`). Each row ran in the saved call named, except the four marked **read**. Kind: A wrong argument, D bad data. "Valid" protects the meaning of the traffic split or of a chance; "input" is hygiene. None is of kind unsupported or out of range in 0.1; the rewrite may file the size and count limits (A1, A7, A9, A11, G7) under out of range.

### 7.1 Configuration: `allocation.invalid_config`, kind A

In the order they are found. Paths use `[i]`, `[j]` for positions from 0. "Text" and "integer a..b" are the tests of §1.2, with the reasons `must be a nonempty string of Unicode scalar values` and `must be an integer from a through b`. "Object" is three tests, found in this order: not a `dict` (`must be an object`); a required field absent, the first in the order of §1.1 (`is missing the X field`); any other field (`contains an unrecognized field`) (`cfg:97-107`). "Array" is `must be an array` (`cfg:110-113`).

| Row | `field` | Refused when; reason | Cite | Protects | Saved call |
|---|---|---|---|---|---|
| C1 | `config` | object | `cfg:259-261` | input | `config.root` |
| C4 | `protocol` | integer 1..1 | `cfg:262` | valid | `config.root` |
| C5 | `revision` | text | `cfg:263` | input | `config.root` |
| C6 | `experiments` | array | `cfg:164` | input | `config.experiments` |
| C7 | `experiments[i]` | object | `cfg:166` | input | `config.experiments` |
| C8 | `experiments[i].key` | text | `cfg:167` | input | `config.experiments` |
| C9 | same | seen before: `duplicates an experiment key` | `cfg:168-169` | valid | `config.experiments` |
| C10 | same | over 2^32-1 bytes: `must fit in a 32-bit UTF-8 byte length` | `cfg:122-126` | input | **read** |
| C11 | `experiments[i].enrollment_bps` | integer 0..10000 | `cfg:173` | valid | `config.enrollment_bps` |
| C12 | `experiments[i].arms` | array | `cfg:138` | input | `config.arms` |
| C13 | same | fewer than 2: `must contain at least two arms` | `cfg:139-140` | valid | `config.arm_count` |
| C14 | `experiments[i].arms[j]` | object | `cfg:144` | input | `config.arms` |
| C15 | `…arms[j].key` | text | `cfg:145` | input | `config.arms` |
| C16 | same | seen before: `duplicates an arm key` | `cfg:146-148` | valid | `config.arms` |
| C17 | `…arms[j].weight_bps` | integer 1..10000 | `cfg:149` | valid | `config.weight_bps` |
| C18 | `experiments[i].arms` | total not 10000: `must have weights totaling 10000 basis points` | `cfg:157-158` | valid | `config.weight_bps` |
| C19 | `layers` | array | `cfg:214` | input | `config.layers` |
| C20 | `layers[i]` | object | `cfg:216` | input | `config.layers` |
| C21 | `layers[i].key` | text | `cfg:217` | input | `config.layers` |
| C22 | same | a layer or experiment has it: `duplicates a layer or experiment key` | `cfg:218-219` | valid | `config.layers` |
| C23 | same | length, as C10 | `cfg:221` | input | **read** |
| C24 | `layers[i].ranges` | array | `cfg:185` | input | `config.layers` |
| C25 | `layers[i].ranges[j]` | object | `cfg:187` | input | `config.layers` |
| C26 | `…ranges[j].experiment` | text | `cfg:188` | input | `config.layers` |
| C27 | same | unknown: `must name a configured experiment` | `cfg:189-190` | valid | `config.layers` |
| C28 | same | in an earlier range: `already belongs to a layer range` | `cfg:191-192` | valid | `config.layers` |
| C29, C30 | `…ranges[j].start_bps`, `.end_bps` | integer 0..10000 | `cfg:193-194` | valid | `config.layers` |
| C31 | `layers[i].ranges[j]` | `start >= end`: `must start below its end` | `cfg:195-196` | valid | `config.layers` |
| C32 | `layers[i].ranges` | overlap, after all its ranges: `must not contain overlapping ranges` | `cfg:200-205` | valid | `config.layers` |
| C33 | `holdouts` | array (`null` too) | `cfg:232` | input | `config.holdouts` |
| C34 | `holdouts[i]` | object | `cfg:234` | input | `config.holdouts` |
| C35 | `holdouts[i].key` | text | `cfg:235` | input | `config.holdouts` |
| C36 | same | taken: `duplicates a holdout or decision target key` | `cfg:236-237` | valid | `config.holdouts` |
| C37 | `holdouts[i].targets` | array | `cfg:238` | input | `config.holdouts` |
| C38 | same | empty: `must contain at least one decision target` | `cfg:239-240` | input | `config.holdouts` |
| C39 | `holdouts[i].key` | length, as C10 | `cfg:243` | input | **read** |
| C40 | `holdouts[i].held_out_bps` | integer 0..10000 | `cfg:244` | valid | `config.holdouts` |
| C41 | `holdouts[i].targets[j]` | text | `cfg:248` | input | `config.holdouts` |
| C42 | same | unknown or layered: `must name a layer or a standalone experiment` | `cfg:249-250` | valid | `config.holdouts` |
| C43 | same | seen before: `already belongs to a holdout` | `cfg:251-252` | valid | `config.holdouts` |

### 7.2 Decisions, kind A (T) and D (U)

| Row | Code | `field` | Refused when; reason | Cite | Protects | Saved call |
|---|---|---|---|---|---|---|
| T1 | `allocation.invalid_target` | `target` | text | `ev:77` | input | `target.refusals` |
| T2 | same | same | unknown or layered: `must name a layer or a standalone experiment` | `ev:78-80` | valid | `target.refusals` |
| T3 | same | `holdout_key` | text | `ev:56` | input | `target.refusals` |
| T4 | same | same | unknown: `must name a configured holdout` | `ev:57-59` | valid | `target.refusals` |
| U1 | `allocation.invalid_unit` | `unit_id` | text | `cfg:88-90` | valid | `unit.refusals` |
| U2 | same | same | length, as C10 | `cfg:91-93` | input | **read** |

A direct request for a layered experiment is T2 because serving it would bypass the layer. No refusal repeats a unit ID (`proto:72`, `refusal.transport`).

### 7.3 Bandit weights: `bandit.invalid_goal` (G, kind A), `bandit.invalid_results` (A, kind D)

`{…}` is filled in. SIZE is `must be a finite number that is 0, or between 1e-100 and 1e100 in size`.

| Row | `field` | Refused when; reason | Cite | Protects | Saved call |
|---|---|---|---|---|---|
| G1 | `minimize` | both or neither given: `or maximize: give exactly one of minimize and maximize` | `ban:77-78` | input | `bandit.refuse.goal` |
| G2 | `minimize` or `maximize` | not nonempty `str`: `must be the name of a metric, as a nonempty string` | `ban:80-81` | input | `bandit.refuse.goal` |
| G3 | `require` | not a mapping of one: `must hold one metric and its bar, as {metric: {"at_least": bar}} or {metric: {"at_most": bar}}` | `ban:84-90` | input | `bandit.refuse.goal` |
| G4 | `require` | metric not nonempty `str`: `must name its metric with a nonempty string` | `ban:92-93` | input | `bandit.refuse.goal` |
| G5 | `require` | the goal's metric: `must name a metric other than the one to {minimize or maximize}` | `ban:94-95` | valid | `guide.bandit.refusal` |
| G6 | `require.{metric}` | not one side: `must be {"at_least": bar} or {"at_most": bar}` | `ban:96-98` | input | `bandit.refuse.goal` |
| G7 | `require.{metric}.{side}` | not a number of §1.4: SIZE | `ban:100-102` | input | `bandit.bar.values` |
| A1 | `arms` | not 2..50 arms: `must map each of 2 to 50 arm keys to that arm's results` | `ban:108-112` | valid | `bandit.refuse.arms` |
| A2 | `arms` | a key that is not text (§1.2): `must have keys that are nonempty strings of valid Unicode text` | `ban:113-117` | input | `bandit.refuse.arms` |
| A3 | `arms.{arm}` | not a mapping: `must map each metric name to the arm's results on it` | `ban:120-123` | input | `bandit.refuse.arms` |
| G8 | `minimize`, `maximize` or `require` | no arm has the metric: `must name a metric the arms report; none reports {metric}` | `ban:257-259` | input | `bandit.refuse.goal` |
| A4 | `arms.{arm}` | this arm lacks it: `must report {metric}, which the goal names` | `ban:260-263` | valid | `bandit.refuse.arms` |
| A5 | `arms.{arm}.{metric}` | not one of the two shapes: `must be {"n", "mean", "sd"} for a number per unit or {"n", "successes"} for yes or no per unit, with no other field` | `ban:128-141` | input | `bandit.refuse.results` |
| A6 | same | kind differs from the first arm's: `must be {a number, or yes or no} per unit, as in arm {first arm}` | `ban:185-191` | valid | `bandit.refuse.arms` |
| A7 | `….n` | not whole in 0..10^12: `must be a whole number from 0 through 1,000,000,000,000` | `ban:147-151` | input | `bandit.refuse.results` |
| A8 | `….successes` | not whole in 0..n: `must be a whole number from 0 through n` | `ban:153-157` | valid | `bandit.refuse.results` |
| A9 | `….mean` | `n >= 1` and not a number of §1.4: SIZE | `ban:159-161` | input | `bandit.refuse.results` |
| A10 | `….sd` | `n >= 2` and absent or `None`: `is required when n is 2 or more` | `ban:163-166` | valid | `bandit.refuse.results` |
| A11 | `….sd` | `n >= 2` and not such a number, or negative: `must be a finite number that is 0, or from 1e-100 through 1e100` | `ban:167-172` | input | `bandit.refuse.results` |
| G9 | `require.{metric}.{side}` | yes or no metric and bar not strictly inside 0..1: `must be above 0 and below 1 for a yes or no metric` | `ban:270-274` | valid | `bandit.bar.values` |

**Not coded.** A goal passed by position is taken as `spec`, and the call is refused with `missing_option` on `minimize`. A missing `arms`, or more than two arguments by position, is still Python's `TypeError` (`bandit.inputs.types`, `evaluator.object`). The saved calls hold no other uncoded error from these functions' arguments.

### 7.4 Two faults, and the error itself

The first test in reading order wins; nothing is collected. The protocol page says this order is not part of the protocol (`proto:72`); 0.1's results have it, and `config.first_refusal`, `refusal.order`, `bandit.refuse.order`, `directed.config_fault_order` and `directed.bandit_fault_order` pin it.

- **Configuration:** the root's shape, `protocol`, `revision`, then every experiment, every layer, every holdout in full before the next. Table order within each; the whole of an experiment's arms after its rate; a layer's overlap before the next layer; a holdout's targets array and its emptiness before its rate, its target names after it.
- **Decision:** the target before the unit ID.
- **Bandit:** the whole goal (G1..G7) before the arms; all arm keys before any arm; arms in key order, not the order given; G8 for the goal's metric, then the bar's; A4 the same way; then **all** shapes, then **all** kinds, then **all** values, each for the goal's metric in every arm before the bar's; within a summary `n`, `successes` or `mean`, `sd`; G9 last.

The error is a `ValueError`, its context cannot be edited, and code and context survive pickling and deep copying (`err:104-148`, `refusal.transport`).

## 8. Missing data

There are no rows. A metric an arm does not report refuses (A4). An arm with `n = 0` is used: it takes part in the weights through its start (§3.1, §3.2). An arm that is absent from the mapping does not exist for the call. Nothing is counted as zero.

## 9. Random procedures

None: no generator and no seed. The draw is a hash of the inputs (`hash:17-39`), so it is reproduced by

`frame = "increment.alloc.v1" + 0x00 + L(stage) + stage + L(key) + key + L(unit) + unit + u32(attempt)`

with `L(x)` the byte length of the UTF-8 text as `u32`, `u32` four bytes big-endian, `stage` one of `holdout`, `layer`, `enroll`, `arm`, and `attempt = 0, 1, ...`. `x` is the first four bytes of SHA-256(frame), big-endian. If `x < 4294960000` the bucket is `x mod 10000`; else try the next attempt. Running out of attempts is an internal error, never a decision (`hash:39`, read). The key is the holdout's, the layer's or the experiment's (for both `enroll` and `arm`). Check: `enroll`, `e`, `1285995` gives `fffffdd3`, rejected, then `cd1eda00`, bucket 1168 (`proto:41`; `vector.retry-crosses-enrollment`, `draws.retry`). A second rejection in a row (`attempt = 2`) has odds of 3 in 10^12 per draw and was only read.

## 10. Reliability notes and diagnostics

None. Neither function warns or attaches a note; the limits are prose in the guide (`bguide:315-362`).

## 11. Numerical care that changes outputs

There is no exact rational arithmetic to replace: the draw is integer arithmetic and the chances are float64 throughout. What matters is the form of a few steps, and the two roundings at the end, which turn a last-digit difference into a basis point and then into another revision. "Moves" counts saved calls that change when that one step is written the plain way (199 calls).

### 11.1 Sums

`csum` is Python's built-in `sum` on floats, which since 3.12 is Neumaier's compensated sum: `s = x_1, e = 0`; for each next `x`, `t = s + x`, `e += (s - t) + x` if `|s| >= |x|` else `(x - t) + s`, `s = t`; the result is `s + e`. `psum` is NumPy's pairwise sum (`.mean()` over the 4000 points, `.sum()` over arms).

### 11.2 Careful steps

| Step | Plain form | Moves | By how much |
|---|---|---|---|
| tails computed directly (§2.3, §3.3) | `S = 1 - F` | `directed.direct_tails` | one point between two arms |
| the factor `miss + play · W` | `1 - play (1 - W)` | `directed.direct_tails` | one point |
| average centred on `m_1` | `Σ n m / N` | `directed.large_offsets` | up to 170 points and 0.019 |
| equal arms share a value | each keeps its own | `directed.equal_arms_share`, `directed.equal_as_read` | one point |
| `csum` | plain running sum, or exact `fsum` | none | – |
| `psum` | plain running sum | none | – |
| `x²` as C `pow(x, 2)` | `x · x` | none, though the two differ in the last bit for about one value in 800 on this machine | – |
| the clamp at `1e-300` | none | none, and none can: where it binds `Π miss` is at most `1e-296`, so what it changes is added with no weight | – |
| `round(x, 4)` | `floor(1e4 x + 0.5)/1e4` | none | – |
| the grid of 4000 points | 40,000 points | 7 calls | one unit in the fourth decimal, one point |

The grid is part of the result, not an approximation to be improved: its error reaches about `1e-4` when one arm's average is known far better than another's.

### 11.3 Order of operations that decides a point

- `raw_k` is `10000 * (0.10 / K + 0.90 * p_k)` in that order, and the remainders are compared as floats. Done in exact arithmetic on the same `p_k`, `bandit.results.flat` (`flat_fee_beside_arms_that_vary`) moves a point from the first arm to the second.
- `p_k` is divided after equal arms have been given one value, and the arms multiply the others in key order.

### 11.4 Library routines

`stdtr`, `stdtrit`, `betainc`, `betaincc`, `betaincinv`, `betainccinv` of SciPy 1.18.1, which wrap Boost.Math; the quantiles come from an iterative solver (its own tolerance was not looked up; §11.5 measures it). Scaling every tail by `1 + 1e-12` moves one call, `directed.direct_tails`, which sits on the edge of a basis point; up to `1e-7` it is still the only one. Scaling every standard quantile by `1 + 1e-12` moves one call, `bandit.results.large_counts` (rates within 2e-11 of 1, where a float64 cannot place the quantile), and still only that one at `1e-9`. At `1e-7` a second call moves, `bandit.results.counts`. Any routine good to about nine digits therefore reproduces the rest. These two calls may differ on another platform or SciPy build (inferred; one machine was used).

### 11.5 How closely the quantiles invert the tails

The largest `|F(Q(u))/u - 1|` over the 4000 points, measured: t, `df` 2 to 10^12, 4e-15; beta, up to 100 results, 2e-12; 1000 successes in 1000, 2e-10; 0.7 of a billion, 5e-8; 10 failures in 10^12, 3e-5. The last two are the spacing of floats in `x`, not the solver (inferred).

## 12. Published procedures

0.1's code cites no source. The names below were supplied for this note, except the protocol page.

1. **The draw** (§9): the package's own `proto:24-41`. SHA-256 is FIPS 180-4. The domain text keeps these hashes apart from any other use; the length prefixes stop `("ab", "c")` and `("a", "bc")` colliding; the stage makes the gates independent. `4294960000 = 429496 · 10000` is the largest multiple of 10,000 up to `2^32`, so rejecting above it leaves exactly 429,496 words per bucket. Four bytes and a counter keep the arithmetic exact in JavaScript (inferred).
2. **Yes or no:** the conjugate Beta update. Start `Beta(1/2, 1/2)` is Jeffreys' prior; at the bar, `Beta(B, 1 - B)` has mean `B` and the weight of one result, so the start does not argue for either side.
3. **A number, `n < 10`:** the normal-inverse-gamma update (Gelman et al., *Bayesian Data Analysis*, 3.3; Murphy 2007) with prior mean `c`, one prior result, shape 1 and rate `v`: posterior mean `c + n(m-c)/(n+1)`, shape `1 + n/2`, rate `v + (n-1)s²/2 + n(m-c)²/(2(n+1))`; the average is then Student t with twice the shape as degrees of freedom and squared scale `rate/(shape · (n+1))`.
4. **A number, `n >= 10`:** the usual t for a mean, `m + s/√n · t(n-1)`, with two floors. `1e-6 √v` keeps a constant arm from having no width; `n ε |m|` is the most a mean of `n` values can be off by rounding. The cap `1e-6` starts to bind at 4.5 · 10^9 results (reason not given in the code).
5. **Traffic by chance of being best:** Thompson's rule (probability matching), as shares instead of draws, with one tenth split evenly so that no arm is starved (`ban:31-33`, `bguide:87-90`).
6. **The integral:** the midpoint rule on the probability scale, `∫ g(Q_k(u)) du`. A fixed grid makes equal inputs give equal outputs (`bw:195`); 4000 has no stated reason. The clamp `1e-300` keeps quantile calls above 0 (`bw:21-22`).
7. **Whole points:** largest remainders (Hamilton's method).
8. **The revision:** RFC 8785 canonical JSON of a list of two-field records. 16 hex digits has no stated reason.
9. **Cochran's Q** (§2.5, step 3): Cochran (1954), *The combination of estimates from different experiments*, *Biometrics* 10, 101-129. The statistic is the one `spread_of` in `pool.py` computes; its tail is taken on `K - 1` degrees of freedom.
10. **One yes and one no added to each side** (§2.5, step 3): Agresti and Caffo (2000), *Simple and effective confidence intervals for proportions and differences of proportions result from adding two successes and two failures*, *The American Statistician* 54(4), 280-288. They propose it for an interval of a difference of proportions; the note uses their estimate in a test over arms. This is not the prior of item 2.
11. **Raking** (§2.5, weights): Deming and Stephan (1940), *On a least squares adjustment of a sampled frequency table when the expected marginal totals are known*, *Annals of Mathematical Statistics* 11(4), 427-444. The weights are fitted by iterative proportional fitting of the same kind.

Limits: 50 arms because time grows with the square of the count (`bguide:358-360`); sizes `1e±100` so that squares neither overflow nor vanish (`ban:27-28`); 10^12 results, no stated reason.

**Known-truth checks in 0.1** (read, not run; one is to be kept): chances against adaptive quadrature cross-checked with 8,000,000 random draws, within 0.002 (`tban:37-178`, `tban:318-344`, `tban:347-352`); a billion results against the normal tail 0.6726 (`tban:573-582`); even splits by symmetry (`tban:131-185`); answers unchanged by units and offsets (`tban:547-570`); weights total 10,000 and keep the floor for generated inputs (`tban:623-635`). For decisions: the 104 published vectors (`tsdk:38`) and a separate implementation that checks the vectors themselves (`vec:1-28`).

## 13. Result fields

**Decision** (`ty:16-28`), in this order: `protocol` 1 · `revision` the configuration's · `target` as asked · `membership` the record below or null · `experiment` selected key · `arm` assigned key · `status` one of `held_out`, `unallocated`, `not_enrolled`, `assigned` · `layer_bps` width of the selected range, 10000 if standalone · `enrollment_bps` the experiment's rate · `arm_bps` the arm's weight. The three rates are each conditional on the gate before.

**Membership** (`ty:6-13`), in this order: `protocol` 1 · `revision` · `holdout` its key · `group` `held_out` or `eligible` · `group_bps` that group's probability.

**Bandit weights** (`ty:38-44`), in this order: `revision` §5.2 · `arms` list of `{key, weight_bps}` in key order, fit to pass as an experiment's `arms` · `chance_clears_bar` arm to `play_k`, 4 decimals, or null (§6) · `chance_right_pick` arm to `p_k`, 4 decimals; rounded, so it need not total 1 · `even_bps` 1000 · `steered` list of `{key, weight_bps}` from §2.4 · `expected` arm to its centre (§3), not rounded, or null without results · `notes` list of `{code, message, metric, arm, details}`, the reader's cautions about a table's values, empty from a mapping · `units`, only from a table or a `Summary`.
