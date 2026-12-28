# Logged-policy evaluation: the method

What today's package (`increment/`, tag `answer-key-2026-12-25`) computes when it compares two decision policies offline from decisions logged under one fixed policy, written so that it can be implemented without reading that code. Every rule cites `file:line`. The rules were checked by recomputing every saved call of `pilot/cases/logged_policy_old.json.xz` from raw inputs with a script that follows this note only (`pilot/evidence/logged_policy/method/recompute.py` with `notebased.py`; report `pilot/evidence/logged_policy/reports/method.md`). "Ran" below means today's package was run on that exact case; "read" means the code was read and no case reaches it.

**File keys.** Under `increment/`: `est` logged_policy/estimator.py · `tr` logged_policy/trace.py · `pol` logged_policy/policy.py · `rf` logged_policy/_refusals.py · `init` logged_policy/__init__.py · `idn` _identity.py · `tails` estimation/_tails.py · `tq` estimation/_student_t.py · `err` errors.py · `comp` compatibility.py · `sim` simulate/bandit_loggers.py. Documents: `guide` docs/guides/logged-policy.md · `refdoc` docs/reference/causal-methods.md · `cap` docs/reference/capabilities-by-entry-point.md. Today's tests, cited in §15 only: `tcal` tests/logged_policy/test_calibration.py · `test` tests/logged_policy/test_estimator.py · `tadp` tests/calibration/test_logged_policy_adaptive.py · `tess` tests/calibration/test_logged_policy_ess_floor.py.

**Where the line is drawn.** In scope: the five files of `logged_policy/` (1,576 lines). Described only as far as this feature's results depend on them, because they belong to shared code or another unit: the unit-id text rule (`idn`), the critical value and interval helpers (`tails`, `tq`), the translation of a bad field value into a coded refusal (`err`), and the simulators that make the guide's data (`sim`, the `simulate` unit; §9).

**Notation.** `n` units `i`, horizon `T`, decisions `t = 1..T`. Record `(i,t)` holds the chosen action `A_it`, its logged propensity `p_it`, the reward `Y_it`, the stored context `H_it`, the ordered candidate actions `K` and the admitted logging law `l_it(a)` over `K`. A policy `pi` gives `pi(a | H)`. `F(x)` is the exact rational value of a float. `SUM(v)` is the float64 sum of a vector as NumPy takes it (§11.1); `fsum` is the correctly rounded sum; `log`, `exp`, `sqrt` are the C library's. `t_q(tail, nu)` is the upper-tail Student-t quantile of §12.2.

**Where the documents and the code disagree** (code and saved outputs win):

| Document says | Code does | Evidence |
|---|---|---|
| A zero logging probability is allowed where both evaluated policies assign zero (`guide:66-69`, `refdoc:1137`) | A record's own propensity must be strictly below 1 (`tr:213-216`), so a law that gives one action probability 1 and the others 0 can never be admitted: its chosen action is logged at 1.0. Zero support works only when at least two candidates stay positive | ran: saved `threshold.propensity_floor_unchosen.zero` (`propensity_out_of_range`), `doc.zero_support` (three candidates, accepted) |
| Propensities must be "the exact values recorded at decision time"; the trace "does not infer, normalize, clip, or trim them" (`refdoc:1136`, `guide:63-65`) | The logged propensity need only match the supplied law within a relative `1e-9` (`tr:44`, `tr:380-382`); the weights then use the logged value, not the law's | ran: saved `threshold.propensity_match.within_5e-10`, `directed.propensity_match_other_values` |
| "Frame unit IDs may be strings or integers" (`refdoc:1232`) | Any value with a text form is accepted and becomes that text: floats (`"1.0"`, `"2.5"`), booleans (`"True"`), UUIDs, bytes (the text `b'a'`), integers above `2**64` (`tr:460-471`, `idn:37-67`) | ran: saved `refuse.columns.unit_id.pandas_object.float_ids`, `.bytes_ids`, `.uuid_ids`, `.true_and_one` |
| "The records constructor continues to require string IDs" (`refdoc:1235`) | Bytes and an enumeration member whose value is text are read as text in every text field (§1.1) | ran: saved `directed.lax_field_values.unit_id` |
| A trace instance "is always ordered ..., has exactly `horizon` closed rewards per unit" because "the model validator re-checks every structural admission rule" (`tr:399-402`) | `model_copy(update=...)` skips the validator; such a copy reaches the estimator and fails there with NumPy's `ValueError` (§6) | ran: saved `state.trace_saved_and_read_back.copy_with_shorter_horizon`, `.copy_with_fewer_records` |
| NumPy "bool, integer, half and single float, datetime, timedelta and void scalars normalize to Python values" in a context (`pol:58-60`) | Every NumPy scalar whose `.item()` is not a NumPy scalar is replaced by that item and judged again: NumPy text becomes text, a complex scalar becomes a Python `complex` and is refused under that name | ran: saved `refuse.declarations.context.numpy_scalars`, `.numpy_complex` |

**Behaviour that looks like a defect** (reproduced, not fixed; each ran on today's package):

1. **A logger that always plays one action cannot be admitted.** First row of the table above.
2. **The same missing reward gets two codes by column type.** `None` in an object column or a polars null is `open_reward`; in a pandas float column it arrives as NaN and is `reward_nonfinite` (saved `refuse.columns.cells.reward_none_object`, `.reward_none_float_column`).
3. **A pandas frame with inferred types silently gives another trace.** A null context value arrives as NaN and is stored; nothing is refused. Nullable and Arrow-backed pandas frames refuse the same data with `context_value_unsupported` (`NAType`) (saved `frame.libraries`).
4. **A result whose maximum weight is infinite does not survive JSON.** The dump writes `null`; reading it back refuses with `model.field.type` (saved `state.result_round_trips.infinite_weight`).
5. **JSON of a context holding a set of text changes order with the hash seed** (reference report; not saved because it does not repeat).
6. **A policy object without `policy_id` or `version` fails late and uncoded**: `AttributeError` when a refusal first names it, or after every gate has passed. Numeric ids pass every gate and are refused as `model.field.type` on the result (saved `refuse.unsupported.evaluated_policy`).
7. **Uncoded errors from public input** (§7.4): a policy's own exception, a non-frame, a null candidate cell, sequence-valued unit ids, a fractional index or horizon, unparseable time text.
8. **`model_copy(update=...)` passes admission by** (fifth row of the table above).
9. **`alpha = 5e-324` passes the alpha gate** and is refused later by the tail helper because `alpha/2` rounds to zero; the refusal says the tail was `0.0`. `numpy.float64` is accepted as alpha, `numpy.float32` refused (saved `option.alpha.accepted.smallest_float`, `option.alpha.refused.numpy_float32`).
10. **Types are read unevenly.** A recorded law refuses `Decimal` and text values (`policy_not_normalized`) but takes `Fraction`; a policy table takes text and `Decimal` but refuses `Fraction` (`context_value_unsupported`) while a `default` row takes it; an evaluated policy may return `True` but not `numpy.bool_` (saved `edge.decimals_and_fractions`, `directed.lax_field_values.table_probability_one`, `refuse.unsupported.evaluated_policy`).
11. **Unit ids of different types are treated three ways.** `Decimal("1")` and `1` merge into one unit; `1.0` and `1` stay two; `1` and `"1"` refuse (saved `directed.unit_ids_that_render_alike`).
12. **`context_columns="x"` works by accident**: text is read character by character, so `"prior"` asks for columns `p`, `r`, `i`, `o` (saved `option.context_columns`).
13. **`"A,,B"` as candidate text gives a candidate named `""`** and the trace is admitted (saved `directed.candidate_text_in_frames`).
14. **A table that is not a mapping is refused under a trace code** (`logged_policy.trace.context_value_unsupported`); in `policy_not_normalized` the `context` entry is the text `"default"` for a default row and a mapping otherwise (saved `refuse.declarations.policy`).
15. **Twenty units pass only with exactly equal weights**, since the effective sample size cannot exceed the unit count (saved `threshold.ess_floor`). Consistent with the documents; listed because it surprises.
16. **The interval refusals misname what they carry.** Their context key `tail_or_alpha` holds the critical value when the half-width or a bound overflows (saved `missing.unrepresentable.one_side_fits`, `.wide_range_alpha_1e-300`), and `alpha/2` when the tail is refused.
17. **A pandas `NaT` is admitted as a decision time**: it is a `datetime`, it counts as naive, and every comparison with it is false, so the boundary rule passes (saved `directed.lax_field_values.times.pandas_nat`).
18. **Bytes unit ids in a frame become the text of their `repr`** (`b'a'`), while bytes given to the records constructor are decoded (`a`) (saved `refuse.columns.unit_id.pandas_object.bytes_ids`, `directed.lax_field_values.unit_id.bytes`).
19. **Rounding noise is reported as a result.** Two policies that each weight all units equally have an exact contrast of zero with no spread, and get a standard error of `4.3e-19` instead of `0.0`, with an interval of that width; two that differ only within the `1e-12` normalisation tolerance get a p-value of 0.876 from an estimate and a standard error that are both noise (saved `threshold.ess_floor.twenty_equal_units`, `threshold.normalization.within_4e-13.evaluated_rule`).
20. **Whether a NaN context value finds a NaN row depends on object identity**, not on its value: the shared `math.nan` is found, a NaN computed or read from a file is not (saved `directed.nan_context_value`).

## 1. The data

Two ways in, one result: `from_records(records, registry= | logging_distributions=, horizon=)` and `from_frame(frame, registry= | logging_distribution_column=, context_columns=("x",), horizon=)` (`tr:411-425`, `tr:437-446`). Both end in the same admitted trace (§1.6); a frame is turned into records row by row and handed to the records route (`tr:497-502`). There is no warehouse path, and the experiment builders cannot carry a trace: the documents record the contrast as "not expressible" there, which is not a refusal with a code (`cap:7697-7711`, `refdoc:1129-1131`). The public names are the thirteen of `init:27-41`.

### 1.1 One decision record

Twelve fields, read in this order (`tr:155-166`). A record may be given as a mapping or as an already built record, which is taken as it is (`tr:332-334`).

| Field | Stored as | Rule | Cite |
|---|---|---|---|
| `decision_time` | time | required | `tr:155` |
| `unit_id` | text | required, at least one character | `tr:156` |
| `decision_index` | integer | required, `>= 1` | `tr:157` |
| `candidate_actions` | list of text | required, at least one item | `tr:158` |
| `chosen_action` | text | required (may be empty text) | `tr:159` |
| `propensity` | number or null | required (null is refused later, §1.4) | `tr:160` |
| `logging_policy_id` | text | required, at least one character | `tr:161` |
| `logging_policy_version` | text | required, at least one character | `tr:162` |
| `pre_decision_context` | context (§1.2) | default: empty | `tr:163`, `tr:168-176` |
| `update_batch` | text | required, at least one character | `tr:164` |
| `reward_observation_boundary` | time | required | `tr:165` |
| `reward` | number or null | default null ("still open") | `tr:166` |

Any other field name is a fault (§7.3). Today the fields are read by pydantic in its lax mode; what each kind accepts was run (probe `probes/coercion.py`, saved `directed.lax_field_values`, `refuse.declarations.record`, `threshold.boundary_time`):

| Kind | Accepted and how it is stored | Fault (§7.3) |
|---|---|---|
| text | text and its subclasses (NumPy text) as text; bytes and bytearray decoded as UTF-8; an enumeration member with a text value as that value | bytes that are not UTF-8: **uncoded**; anything else: `type` |
| integer | integers of any size (an integer enumeration member as its value); `True`/`False` as 1/0; a float (also NumPy) with a whole value below `2**63` in magnitude; a whole `Decimal` or `Fraction`; text (or bytes) that is, after trimming spaces, an optional sign, ASCII digits with single underscores between them, and an optional `.` followed only by zeros | NaN or infinity: `nonfinite`; a fractional float, `Decimal` or `Fraction`, or a whole float at or above `2**63`: **uncoded**; other text: `type`; a value under the minimum: `range` |
| number | `float(x)` of anything with a float conversion (integer, `True`, `Decimal`, `Fraction`, NumPy scalars and zero-dimensional arrays); text or bytes in Python's float grammar after trimming (`"1e3"`, `"1_0"`, `"nan"`, `"Infinity"`) | an integer or `Fraction` too large for a float, `complex`, `pandas.NA`, a list, other text: `type` |
| time | a `datetime` as it is (pandas `Timestamp` and `NaT` are datetimes); a `date` as naive midnight; ISO-8601 text or bytes (date alone, `T` or a space, `Z` or an offset); a number, numeric text or `Decimal` as seconds since 1970 UTC, read as milliseconds when its magnitude exceeds `2e10` | `True`, a time of day, `numpy.datetime64`, null: `type`; text that does not parse, NaN, infinity, a number out of range: **uncoded** |
| list of text | any iterable that is not text, bytes or a mapping (list, tuple, set, generator, key view, NumPy array, pandas Series); each item read as text | text, bytes, a mapping, null: `type`; a bad item: `type` at that position; no items: `length` |

### 1.2 The context domain

A context is a mapping from text keys to values of the **context domain** (`pol:86-103`, `pol:35-57`). A value is stored as follows, recursively:

1. A NumPy scalar is replaced by its `.item()`; if that is still a NumPy scalar (extended precision), refuse naming the NumPy type; otherwise judge the item again (`pol:88-92`).
2. A mapping becomes a read-only mapping; each key is stored by these rules and must then be hashable, else refuse naming the key's type (`pol:93-94`, `pol:106-112`).
3. A list or tuple becomes a tuple; a set or frozenset becomes a frozenset (`pol:95-98`).
4. Null, `bool`, `int`, `float`, `str`, `bytes`, `Decimal`, `date`, `datetime`, `time`, `timedelta`, `UUID` and enumeration members are kept as they are; NaN and infinity are kept (`pol:99-102`).
5. Anything else refuses `logged_policy.trace.context_value_unsupported` with `value_type` the type's name (`pol:103`): `Fraction`, `complex`, `range`, `bytearray`, arrays, `pandas.NA`, plain objects.

The whole context must itself be a mapping (else the same refusal, naming its type) and, after storing, every top-level key is read as text (§1.1, so a bytes key is decoded); a key that is not text is a `type` fault at `(pre_decision_context, key, "[key]")` (`tr:163`, `tr:168-176`; ran: saved `refuse.declarations.context.integer_key`, `directed.lax_field_values.context_keys`). Keys of nested mappings may be any hashable context value. The refusal is raised while the field is read, so it wins over field faults (§7.3). Dumped in Python mode a context has its read-only mappings turned back into dicts; tuples and frozensets stay (`tr:178-180`, `err:80-94`).

### 1.3 Distributions and policies

**A distribution** is a mapping from action to float. It is valid when every value is finite and in `[0, 1]` and `|fsum(values) - 1| <= 1e-12` (absolute) (`pol:33`, `pol:132-146`). Otherwise `logged_policy.support.policy_not_normalized` with the policy id, version, a `context` and the offending mapping. An empty mapping sums to 0 and is refused.

**A policy** is any object with `policy_id`, `version` and `probability(action, context) -> number` (`pol:115-129`). Wherever a policy is asked (admission by registry, §1.5; the support gate, §2.1) it is called once per candidate action, in candidate order, with the stored context, and its outputs are turned into floats: an output that is not a real number (`numbers.Real`: `int`, `bool`, `float`, `Fraction`, NumPy integers and floats; not `Decimal`, text, null, `complex`, `numpy.bool_`) or whose float conversion overflows makes the whole distribution `policy_not_normalized`, reported with the raw outputs (`tr:262-272`). An exception raised by the policy propagates unchanged.

**A tabular policy** (`pol:149-170`) has `policy_id` and `version` (text, at least one character), `context_key` (text, default `"x"`, may be empty), `probabilities` (a mapping from a context value to a distribution, default empty) and `default` (a distribution or null).

- `probabilities` must be a mapping, else `context_value_unsupported` naming its type; it is stored by the rules of §1.2, so its keys are context values that must be hashable and its probabilities must be context-domain scalars before they are read as numbers (`pol:172-180`). `True`, `1` and `1.0` are one key, as in any Python mapping.
- Each row and `default` must be a mapping from text to number (§1.1 kinds), else a field fault (§7.3).
- Then every row is checked as a distribution, in the order given, with `context = {context_key: key}`; then `default`, with `context = "default"` (`pol:182-197`).
- **Lookup** `distribution(context)` (`pol:244-272`): take `context[context_key]`. If the key is present, store the value by §1.2 (which may refuse); if the stored value is hashable, look it up in the table. If the key is absent, the value is unhashable (a nested mapping), or it is not tabulated, use `default`. With no `default`: `logged_policy.support.context_unsupported` (policy id, version, `context_key`, the context). A context that is not a mapping fails with `AttributeError` (uncoded).
- `probability(action, context) = float(distribution(context).get(action, 0.0))` (`pol:274-275`): an action outside the row has probability 0.
- Built in (`pol:303-310`): `TARGET_POLICY_V1` = id `target-policy`, version `v1`, table `{0: {A: 0.2, B: 0.8}, 1: {A: 0.8, B: 0.2}}`; `REFERENCE_POLICY_V1` = id `reference-policy`, version `v1`, default `{A: 0.5, B: 0.5}`.

**A registry** (`pol:278-300`) is built from an iterable of policies. It keeps them by `(policy_id, version)` in the order given; a repeated pair refuses `logged_policy.registry.duplicate` (policy id, version) at the first repeat. It offers the list of pairs, membership of a pair, and lookup of a pair. Ids are opaque: `a/b` with version `c` and `a` with version `b/c` are different pairs.

### 1.4 Rules on one record

After its fields are read, a record is checked in this order; the first failure is reported (`tr:191-249`). `where` is `unit_id, decision_index`.

| # | Condition that refuses | Code (`logged_policy.trace.`) | Context beside `where` |
|---|---|---|---|
| 1 | candidates repeat, or the chosen action is not a candidate | `candidate_set_mismatch` | `candidate_actions`, `expected_candidate_actions` (the candidates without repeats), `chosen_action` |
| 2 | propensity is null | `propensity_missing` | logging policy id and version |
| 3 | propensity is NaN or infinite | `propensity_nonfinite` | `propensity` |
| 4 | not `0 < propensity < 1` | `propensity_out_of_range` | `propensity` |
| 5 | `propensity < 0.05` | `propensity_below_floor` | `propensity`, `floor = 0.05`, `action` (the chosen one), logging policy id and version, `context`, `route` |
| 6 | reward is not null and not finite | `reward_nonfinite` | `reward` |
| 7 | exactly one of the two times is zone-aware | `boundary_awareness_mixed` | both times |
| 8 | `reward_observation_boundary < decision_time` | `boundary_before_decision` | both times |

`PROPENSITY_FLOOR = 0.05` (`tr:43`); a propensity equal to the floor is accepted, the float below it refused. A time is **aware** when it has a zone object whose offset for that time is not null (`tr:136-137`); a zone object that declines to give an offset counts as naive. Equal times are accepted in rule 8; times in different zones compare by instant.

### 1.5 Admitting a trace

Steps in order (`tr:325-356`, `tr:426-435`, `tr:504-568`); each refuses at the first failure. Which fault wins when an input has several follows from this order; it was run in saved `directed.which_refusal_wins`.

1. **Route.** Exactly one of the registry and the recorded laws must be given, else `admission_route` (`supplied`, `alternatives`) (`tr:50-66`). This is checked before the records are looked at.
2. **Read every record** in input order by §1.1 and §1.4. No record at all: `empty` (`n_records = 0`, `constructors`).
3. **Audit the logging law of every record, in input order.**
   - *Registry route* (`tr:275-322`): the record's `(logging_policy_id, logging_policy_version)` must be registered, else `logging_policy_unregistered` (`where`, the pair, `registered`). The policy is asked for every candidate action at the record's context (§1.3); the floats must be a distribution (`policy_not_normalized`, with the record's policy id and version and the context); every probability with `0 < p < 0.05` refuses `propensity_below_floor` naming that action. The law is kept in candidate order.
   - *Recorded route* (`tr:69-118`, `tr:342-352`): the laws are listed once; their count must equal the record count, else `logging_distribution_misaligned` (`n_records`, `n_distributions`). The law at position `j` belongs to the record at position `j` of the input. Each law must be a mapping (`logging_distribution_keys` with `actions` = the type's name) whose key set equals the candidate set (`logging_distribution_keys` with `actions` = its keys); its values are read like a policy's outputs (§1.3), must be a distribution, and must meet the floor as above. The law is kept in candidate order whatever the order of its keys.
4. **Sort** the record-and-law pairs by `(unit_id, decision_index)`, unit ids as text (`tr:353`).
5. **Horizon.** If not given, the largest `decision_index` in the trace (`tr:431`). If given, it is read as an integer `>= 1` (§1.1), so `"3"`, `3.0` and `True` are accepted (field faults in §7.3).
6. **Trace-wide rules on the sorted records** (`tr:531-568`):
   1. every `decision_time` must be aware or every one naive, compared with the first record's: `decision_time_awareness_mixed` (the record, the first record, both times);
   2. then for each record in order (`tr:359-391`): its candidate list must equal the first record's, in the same order (`candidate_set_mismatch` with `expected_candidate_actions` the first record's); its reward must not be null (`open_reward`, `where`, the boundary); the law's probability of the chosen action must match the logged propensity with `|a - b| <= 1e-9 * max(|a|, |b|)` (`propensity_stale`: `where`, policy id and version, `chosen_action`, `logged`, `registered`);
   3. then for each unit in order: its decision indices must be exactly `1, 2, ..., m` and its decision times strictly increasing (`unordered`: `unit_id`, `decision_indices`, `decision_times`); then `m` must equal the horizon (`incomplete_horizon`: `unit_id`, `observed_horizon`, `horizon`).

Different units may share an instant; one unit's decisions may not. Nothing compares a decision time with an earlier reward boundary. A trace cannot be built any other way: direct construction and re-validation of a dump refuse `registry_audit_required` (`tr:513-517`), after a count check of laws against records (`logging_distribution_misaligned`, `tr:507-512`) and after any field fault.

### 1.6 The admitted trace

This is the one structure the estimator reads.

| Part | Content | Cite |
|---|---|---|
| `records` | the records sorted by `(unit_id, decision_index)`; `n * T` of them | `tr:407` |
| `horizon` | `T` | `tr:408` |
| `logging_distributions` | one tuple of floats per record, in candidate order | `tr:409` |
| `candidate_actions` | the first record's | `tr:570-572` |
| `unit_ids`, `n_units` | distinct unit ids in sorted order; their count `n` | `tr:574-580` |
| logging policy pairs | sort the records by `(decision_time, unit_id, decision_index)` and list the distinct `(policy id, version)` in order of first appearance | `tr:582-585` |
| `logging_policy_versions` | those pairs as `"id/version"` text | `tr:587-589` |
| `update_batches` | the distinct `update_batch` values in the same time order | `tr:591-594` |

The estimator uses, per record, only `reward`, `propensity`, `chosen_action`, the context (to ask the policies), `unit_id` and `decision_index` (in refusals), the law (support gate), and the labels above. `decision_time`, `reward_observation_boundary` and `update_batch` change no number.

### 1.7 Frames

`from_frame` accepts any eager dataframe narwhals reads (pandas, polars, pyarrow; a lazy frame, a mapping of columns, a Series or an array is narwhals' `TypeError`) (`tr:452`). Steps, in order (`tr:447-502`):

1. Route, as in §1.5 step 1, naming `logging_distribution_column`.
2. Required columns: the eleven record fields other than the context (`tr:121-133`), each name in `context_columns` (iterated, so a bare text is read character by character), and the law column on the recorded route. Any absent: `missing_columns` (`missing`, in that order). Other columns are ignored.
3. **Unit ids** (`tr:460-471`). If the column has an integer type and no null, ids are the decimal text of the integers. Otherwise the values are collected as Python objects; a null (as the dataframe library defines it, so NaN in a pandas column) or a real number that is not finite refuses `unit_id_missing` (`row`, `unit_id`) at the first such row. Then (`idn:37-67`): if every value is exactly text, ids are those texts; otherwise each id is `str(value)`, and two values that are unequal but have the same text refuse `estimation.crossfit.identity_collision` (`what = "trace frame unit_id"`, `canonical`, `first`, `second` as `repr`). Equal values of different types (`Decimal("1")` and `1`, `numpy.int64(7)` and `7`) share an id. Sequence-valued ids fail with NumPy's `ValueError`. All unit ids are settled before any row is read.
4. **Rows**, in frame order (`tr:474-496`). A candidate cell that is text is split at commas and each part trimmed of white space; any other cell is turned into a tuple (a null cell is a `TypeError`). The context is `{name: cell}` over `context_columns`. Each row becomes a record by §1.1 and §1.4 with the cell values as the library hands them over; the first bad row refuses. The law cell is passed as it is (a struct arrives as a mapping; an Arrow map arrives as a list of pairs and is refused as `logging_distribution_keys`).
5. The records route, §1.5 from step 1, with `horizon`.

## 2. The estimator

There is one estimator, labelled `trajectory_hajek_ipw`, for one estimand, `delta_T` (`est:75-76`). The admission route (registry or recorded laws), the frame library and the row order change no number (ran: saved `doc.import_records`, `frame.libraries`, `frame.row_order`, `directed.recorded_law_key_order`). The only options are `alpha` (§4) and the horizon (§1.5).

**Estimand and assumptions the documents state** (`refdoc:1117-1125`, `guide:60-76`): `Delta_T = V_T(target) - V_T(reference)` with `V_T(pi) = (1/T) sum_t E_pi[Y_t]`, the mean reward per decision over a fixed horizon under each policy. Assumed: units are independent trajectories; one fixed logging law for the whole trace; the logged propensities are the true decision-time probabilities; every action an evaluated policy can take had logging probability at least 0.05 (positivity with a declared floor); every unit has all `T` rewards. The interval is asymptotic in the number of units. The unit of independence is the unit: all of its `T` decisions form one contribution.

### 2.1 Support gate: the policy's probability of each chosen action

For one policy, for each record in trace order (`est:126-169`):

1. ask the policy for every candidate action at the record's context and turn the outputs into floats (§1.3); not real or not fitting: `policy_not_normalized` with the policy's `policy_id` and `version`, the context and the raw outputs;
2. the floats must be a distribution over the candidates (`policy_not_normalized`);
3. for each candidate in order, a probability `> 0` where the admitted law gives `<= 0` refuses `logged_policy.support.action_unsupported` (`unit_id`, `decision_index`, policy id and version, `action`, `policy_probability`);
4. `q_it` = the probability of the chosen action.

The target policy is taken through the whole trace, then the reference (`est:323-324`).

### 2.2 Rewards

`Y` is the `n x T` array of rewards and `p` of logged propensities, units in sorted order (`est:114-116`). For each decision index: the centre `c_t = min_i(Y_it)/2 + max_i(Y_it)/2` (each halved before adding), the centred reward `d_it = Y_it - c_t`, and `min_propensity_by_time[t] = min_i p_it` (`est:117-122`).

### 2.3 Cumulative weights

`r_it = log(q_it) - log(p_it)`, with `log(0) = -inf` (`est:183-184`). `L_it = r_i1 + r_i2 + ... + r_it`, added left to right in floats (`est:185`). The cumulative weight is `W_it = exp(L_it) = prod_{s<=t} q_is / p_is`; it is never formed.

### 2.4 Per decision index: value, effective sample size, maximum weight

For each `t`, with `m = max_i L_it` (`est:189-204`):

- If `m = -inf` (the policy gives every unit's history weight zero): `delta_t = NaN`, `V_t = NaN`, `ESS_t = 0.0`, maximum weight `0.0`, and every `psi_it = 0`. No result is returned in this case (§6): the unit floor or the ESS gate refuses.
- Otherwise `w_i = exp(L_it - m)`, `S = SUM(w)`, `u_i = w_i / S`, and
  - `delta_t = SUM(u_i * d_it)`; the value `V_t = c_t + delta_t` (`est:202`, `est:213`);
  - `ESS_t = S*S / SUM(w_i * w_i)` (`est:203`);
  - maximum weight `= exp(m)` when `m <= log(largest float)`, else `inf` (`est:31`, `est:204`); it underflows to `0.0` on its own.
- `min_probability_by_time[t] = min_i q_it` (`est:216`).

`V_t` is the self-normalised (Hajek) importance-weighted mean `sum_i W_it Y_it / sum_i W_it`, and `ESS_t = (sum_i W_it)^2 / sum_i W_it^2` (`refdoc:1150`); both are unchanged by the common factor `exp(m)`.

### 2.5 Unit contributions

`psi_it = u_i * d_it - u_i * delta_t`, two products and one subtraction (`est:209`). It equals `u_i (Y_it - V_t)`, the influence of unit `i` on `V_t` already divided by the weight total.

### 2.6 The mean over decisions, exactly

For two lists of `T` floats `a` and `b`, `M(a, b)` is the exact rational `(sum_t F(a_t) - sum_t F(b_t)) / T` rounded once to the nearest float (ties to even); if it is beyond the float range it is `+inf` or `-inf` by its sign (`est:220-243`). Then (`est:347`, `est:350-352`):

- `estimate = M(delta^target, delta^reference)`;
- `phi_i = M(psi_i^target, psi_i^reference)` for each unit.

The two policy values are plain: `target_value = SUM(V_t / T)`, each term divided before adding (`est:353-354`).

### 2.7 Standard error

`phi_i <- phi_i - SUM(phi / n)` (`est:348`). With `s = max_i |phi_i|` (`est:279-290`): `se = 0.0` when `s = 0`; otherwise `se = s * sqrt( (n / (n-1)) * SUM((phi_i / s)^2) )`, the quotient `n/(n-1)` formed first. This is the unit-clustered sandwich `sqrt(n/(n-1) * sum_i phi_i^2)`: `sum_i phi_i^2` estimates the variance of a sum of independent mean-zero unit contributions and `n/(n-1)` is the small-sample factor. Degrees of freedom `n - 1`; reference distribution Student t (`est:342`, `est:77`).

### 2.8 Floors

`ESS_FLOOR = 20.0` and at least 20 units (`est:26`, `est:29`, `comp:39-41`). After both policies' values are known (`est:327-341`):

1. `n < 20` refuses `logged_policy.inference.cluster_floor` with `n_units`, `minimum_total_units = 20` and the three combined per-decision diagnostics of §10;
2. then for `t = 1..T`, and at each `t` the target before the reference, `ESS_t < 20.0` refuses `logged_policy.support.ess_floor` with that policy's id and version, `decision_index = t`, `ess`, `floor`, and both policies' `ESS` lists (`est:258-276`). An ESS of exactly 20.0 passes.

The documents give the evidence for 20 (`refdoc:1155-1161`, `est:19-25`): measured coverage of the 95% interval by band of the smallest ESS; nothing in a call checks it.

## 3. Metric kinds

One: the mean reward per decision, on the reward's own scale. There is no ratio, conversion, covariate adjustment, winsorising, breakout or percent lift in this feature (`guide:93-100`, `refdoc:1260-1268`); nothing refuses them because nothing can ask for them.

## 4. From estimate to row

One two-sided interval and one two-sided p-value against a difference of zero. `null` is the constant `0.0`; there is no one-sided form, no margin, no relative effect and no optional reference. `alpha` is used whole: it is not divided over policies, decisions or calls (`guide:95`).

### 4.1 Alpha and the critical value

`alpha` must be a Python `float` (a subclass such as `numpy.float64` counts), finite, with `0 < alpha < 1`; else `logged_policy.inference.alpha` (`alpha`) (`est:309-310`). Integers, `True`, text, `Decimal`, `Fraction`, `numpy.float32` and null are refused. Default `0.05`.

`q = t_q(alpha/2, n-1)` (`est:343`, `tails:101-136`, `tails:60-98`). The tail is passed as `alpha/2`, never as `1 - alpha/2`. Refusals, all `estimation.tails.unresolvable` with `what = "logged-policy contrast interval"`:

| Condition | `tail_or_alpha` | `value` (text) | Reached |
|---|---|---|---|
| `alpha/2` is not in `(0, 1)` (only `alpha = 5e-324`, whose half is `0.0`) | `alpha/2` | `tail probability must be in (0, 1), got 0.0` | ran |
| `q` not finite | `alpha/2` | `inverse survival at tail probability ... returned ...` | read; cannot happen for `n >= 20` (§12.2) |
| `q <= 0` | `alpha` | `critical value at alpha=... is ..., not positive; ...` | read; cannot happen: `alpha < 1` gives a tail below one half |

The critical value is found before the standard error (`est:343-349`), so its refusal comes before the representability gate.

### 4.2 Representability, then the interval

If `estimate`, `se`, `target_value` or `reference_value` is not finite: `logged_policy.inference.unrepresentable` with `nonfinite` (the names, in that order) and the four values (`est:355-363`). Only `estimate` can be: it is a difference of two values each inside the float range, while each value is a mean of floats and `se` is bounded by about `0.46` times the reward range when both ESS floors hold (inferred from §2.4 to §2.7, not run for the other three).

`half = q * se`; not finite: `estimation.tails.unresolvable`, `tail_or_alpha = q`, text `interval half-width is not representable in float64 (critical value {q:.6g} x se {se:.6g}); the interval cannot be reported at this scale`. `lb = estimate - half`, `ub = estimate + half`; either not finite: the same code, `tail_or_alpha = q`, text `interval bound is not representable in float64 (point {estimate:.6g} +- {half:.6g})` (`tails:139-170`, `est:364`).

### 4.3 p-value

`se > 0`: `p_value = 2 * S_t(|estimate| / se; n-1)`, `S_t` the Student-t survival function (SciPy's `t.sf`). `se = 0`: `1.0` when `estimate == 0.0`, else `0.0` (`est:367-371`).

## 5. State between calls

None. Nothing is registered, saved or checked by a later call; a growing trace read again is a new fixed-horizon analysis with no adjustment (`guide:98-99`; ran: saved `state.growing_trace`). What can be saved and read back:

| Object | Saved form | Reading it back |
|---|---|---|
| tabular policy, Python | `{policy_id, version, context_key, probabilities, default}` in that order; `probabilities` a dict from the stored key (any hashable context value, types kept) to a dict `{action: float}`; `default` such a dict or null; the dump is a fresh copy (`pol:213-224`, `err:80-94`) | building a policy from the dump gives an equal policy; so do deep copy and pickle (`pol:230-242`). Ran: saved `directed.policy_python_dump`, `doc.persist_python` |
| tabular policy, JSON | the same object with text keys; refused before anything is written when any table key is not text: `logged_policy.policy.json_context_key` with policy id, version, `key_types` (sorted type names) and `route` (`pol:199-228`) | gives an equal policy. Ran: saved `doc.persist_json` |
| decision record | the twelve fields; Python mode keeps context types; JSON keeps only JSON-native context values (`tr:149-150`, `tr:178-189`) | a record is re-read by §1.1 and §1.4 |
| trace | dumping the records and re-admitting them (with the registry or with the laws) gives an equal trace; a dump of the trace object itself cannot be read back (`registry_audit_required`) | admission re-checks each logged propensity against the law, so an edited propensity is refused, and so is an edited context or policy version that has no law or another one; an edited reward, or another chosen action with the same logging probability, is **not** detected (ran: saved `state.trace_saved_and_read_back`) |
| result | the fields of §13 | equal after a Python round trip, pickle and deep copy; JSON fails when a maximum weight is infinite (defect 4) |
| refusal | class, code and context survive pickle and deep copy (`err:104-147`) | ran: saved `state.refusal_round_trips` |

Nothing is hashed. Inputs are copied on admission: later changes to the caller's records, laws or tables do not reach a trace or a policy (ran: saved `state.inputs_not_aliased`).

## 6. Unavailable results

No result is ever returned with a number missing: every such case is a refusal (§7). What can look unavailable:

| Case | What comes back | Cite |
|---|---|---|
| a policy gives every history weight zero at some decision | refusal (`cluster_floor` if `n < 20`, else `ess_floor`); its context shows `ESS = 0.0` and maximum weight `0.0` there | `est:192-197` |
| cumulative weights beyond the float range | a result; `max_weight_by_time` holds `inf` (or `0.0` when they underflow); every other number is finite and unaffected, because weights are only used relative to their maximum | `est:204` |
| `se = 0` | a result with `lb = ub = estimate` and `p_value` 1.0 or 0.0 | `est:367-371` |
| estimate beyond the float range | refusal `unrepresentable` | `est:361-363` |
| interval beyond the float range | refusal `estimation.tails.unresolvable` | `tails:147-169` |
| a trace copied with changed fields (`model_copy(update=...)`) so that records no longer fill `n x T` | `ValueError` from the array reshape, uncoded | `est:114-116` |

## 7. Refusals

### 7.1 Table

Kinds: **argument** (wrong argument), **data** (bad data), **unsupported**, **range**. Class: `IRE` = `InvalidRequestError`, `CAP` = `CapabilityError` (`rf:21-225`). Guards: **V** protects statistical validity, **H** is input hygiene. Every row was run through a saved call unless marked read; the saved call named is one that triggers it. A refusal's context is a copy taken when it is raised: mappings read-only, lists as tuples, sets as frozensets, NumPy scalars and arrays as Python values (`err:40-55`, `err:104-126`).

| Code | Condition | Kind | Class | Guards | Saved call |
|---|---|---|---|---|---|
| `logged_policy.inference.alpha` | §4.1: not a float, not finite, or outside `(0, 1)` | argument | IRE | H | `option.alpha.refused` |
| `logged_policy.inference.adaptive_logging_unsupported` | more than one logging policy pair in the trace (§1.6); context: the labels, the pairs, the batches | unsupported | CAP | V | `refuse.unsupported.adaptive_logging` |
| `logged_policy.support.policy_not_normalized` | §1.3: a policy's outputs or a table row or a recorded law is not a distribution within `1e-12` | data | CAP | V | `threshold.normalization` |
| `logged_policy.support.action_unsupported` | §2.1: evaluated probability `> 0` where the logging law gives `<= 0` | unsupported | CAP | V | `doc.zero_support` |
| `logged_policy.support.context_unsupported` | §1.3: a tabular policy has neither a row nor a default for the context | data | CAP | H | `option.context_key` |
| `logged_policy.inference.cluster_floor` | `n < 20` | range | CAP | V | `threshold.unit_floor` |
| `logged_policy.support.ess_floor` | some `ESS_t < 20.0` for either policy | range | CAP | V | `threshold.ess_floor` |
| `estimation.tails.unresolvable` | §4.1, §4.2: tail of zero; half-width or bound not finite | range | IRE | V | `option.alpha.accepted`, `missing.unrepresentable` |
| `logged_policy.inference.unrepresentable` | §4.2: estimate not finite | range | CAP | V | `missing.unrepresentable` |
| `logged_policy.trace.admission_route` | not exactly one of registry and recorded laws | argument | IRE | H | `option.admission_route` |
| `logged_policy.trace.empty` | no record | data | IRE | H | `refuse.values.trace` |
| `logged_policy.trace.candidate_set_mismatch` | §1.4 rule 1; §1.5 step 6.2 | data | IRE | H | `refuse.declarations.record`, `refuse.values.trace` |
| `logged_policy.trace.propensity_missing` | §1.4 rule 2 | data | IRE | V | `threshold.propensity_floor` |
| `logged_policy.trace.propensity_nonfinite` | §1.4 rule 3 | data | IRE | H | `threshold.propensity_floor` |
| `logged_policy.trace.propensity_out_of_range` | §1.4 rule 4 | data | IRE | H | `threshold.propensity_floor` |
| `logged_policy.trace.propensity_below_floor` | §1.4 rule 5; §1.5 step 3 (any candidate with `0 < p < 0.05`) | range | IRE | V | `threshold.propensity_floor`, `threshold.propensity_floor_unchosen` |
| `logged_policy.trace.reward_nonfinite` | §1.4 rule 6 | data | IRE | H | `refuse.declarations.record` |
| `logged_policy.trace.boundary_awareness_mixed` | §1.4 rule 7 | data | IRE | H | `threshold.boundary_time` |
| `logged_policy.trace.boundary_before_decision` | §1.4 rule 8 | data | IRE | H | `threshold.boundary_time` |
| `logged_policy.trace.context_value_unsupported` | §1.2; also a policy table that is not a mapping or holds such a value or key | data | IRE | H | `refuse.declarations.context` |
| `logged_policy.trace.logging_policy_unregistered` | §1.5 step 3 | data | IRE | V | `refuse.values.propensity` |
| `logged_policy.trace.logging_distribution_misaligned` | §1.5 step 3: law count differs from record count | data | IRE | H | `refuse.values.propensity` |
| `logged_policy.trace.logging_distribution_keys` | §1.5 step 3: a law is not a mapping over exactly the candidates | data | IRE | V | `refuse.values.propensity` |
| `logged_policy.trace.decision_time_awareness_mixed` | §1.5 step 6.1 | data | IRE | H | `directed.mixed_awareness_across_records` |
| `logged_policy.trace.open_reward` | §1.5 step 6.2: a null reward | data | IRE | V | `missing.open_and_absent_values` |
| `logged_policy.trace.propensity_stale` | §1.5 step 6.2: logged propensity differs from the law by more than `1e-9` relative | data | IRE | V | `threshold.propensity_match` |
| `logged_policy.trace.unordered` | §1.5 step 6.3: indices not `1..m` or times not strictly increasing | data | IRE | V | `refuse.values.trace`, `directed.equal_decision_times` |
| `logged_policy.trace.incomplete_horizon` | §1.5 step 6.3: a unit's count differs from the horizon | data | IRE | V | `option.horizon` |
| `logged_policy.trace.registry_audit_required` | a trace built or re-validated outside the two constructors | unsupported | IRE | V | `refuse.unsupported.construction` |
| `logged_policy.trace.missing_columns` | §1.7 step 2 | argument | IRE | H | `refuse.columns.missing` |
| `logged_policy.trace.unit_id_missing` | §1.7 step 3: null or non-finite unit id | data | IRE | H | `refuse.columns.unit_id` |
| `estimation.crossfit.identity_collision` | §1.7 step 3: unequal ids with one text | data | IRE | V | `directed.unit_ids_that_render_alike` |
| `estimation.crossfit.identity_missing` | a missing id reaching the text rule | data | IRE | H | read: the `unit_id_missing` check always comes first (`tr:466-470`) |
| `logged_policy.registry.duplicate` | §1.3: a repeated `(policy_id, version)` | argument | IRE | V | `refuse.declarations.registry` |
| `logged_policy.policy.json_context_key` | §5: JSON dump of a table with a non-text key | unsupported | CAP | H | `doc.persist_json` |
| `model.field.type`, `.length`, `.range`, `.missing`, `.unknown`, `.nonfinite` | §7.3: a field value that cannot be read | argument | IRE | H | `refuse.declarations.record`, `refuse.declarations.policy`, `directed.lax_field_values` |

Read, not run, inside rows above: a policy output whose float conversion raises `ValueError` (`tr:270`; no real-number type does); the "records not in order" branch of the trace validator (`tr:519-530`), which the constructors' own sort always pre-empts; the two unreachable critical-value conditions of §4.1.

Fixed context values, saved verbatim: `constructors` is `("from_records", "from_frame")`; `alternatives` is `("registry", "logging_distributions")` or `("registry", "logging_distribution_column")`, and `supplied` the names given, in that order; `minimum_total_units` is `20`. `route`, a sentence per place:

- a record (§1.4 rule 5): `supply a logging distribution whose every positive candidate-action probability meets the declared propensity floor`
- a registered law: `register a logging policy whose every positive candidate-action probability meets the declared propensity floor`
- a recorded law: `record a complete logging distribution whose every positive candidate-action probability meets the declared propensity floor`
- a JSON dump: `persist with model_dump(mode='python') or pickle from a trusted source, or use string context keys`

### 7.2 Which refusal wins

Admission: the order of §1.5 (and §1.7 for frames), then within a record the order of §7.3 and §1.4. The estimator, in order (`est:309-364`; ran: saved `refuse.unsupported.gate_order`, `directed.which_refusal_wins`):

1. `alpha`;
2. more than one logging policy pair;
3. the support gate for the target through the whole trace, then for the reference; within a policy, record by record, and within a record: outputs not real, not a distribution, then an unsupported action;
4. the unit floor;
5. the ESS floor (decision by decision, target before reference);
6. the critical value;
7. the representability of the estimate;
8. the interval's half-width, then its bounds.

Errors that are not refusals fall where their line runs: a trace that is not a trace fails after step 1 (`AttributeError`), a copied trace with the wrong shape after step 2 (`ValueError`), a policy without an id only when a refusal or the result first names it.

### 7.3 Field faults

When the fields of a record, a tabular policy, a trace (`horizon`) or a result are read (`err:854-876`, `err:943-967`, `err:592-625`):

1. Every field is read in declared order and every fault collected; unknown field names are faults that come after all declared fields.
2. If a refusal was raised while a field was being read (the context and table rules of §1.2, §1.3), the first such refusal is raised, whatever other faults there are.
3. Otherwise, if any fault is of an **uncoded** kind (§1.1: every fault marked uncoded in the §1.1 table, for example a fractional number where an integer is wanted or a time that is not finite or out of range), the error is pydantic's own `ValidationError` with no code, even when other faults have codes.
4. Otherwise the **first** fault is raised as `model.field.<kind>` (`InvalidRequestError`) with context `model` (`DecisionRecord`, `TabularPolicy`, `LoggedTrace`, `PolicyValueContrast`), `field`, `loc` (the path: field, then a position or key, then `"[key]"` for a mapping key; a key that is neither text nor an integer is written as its text), `value` and `constraint`.
5. Only if no field is at fault do the rules across fields run (§1.4; the distribution checks of §1.3; §1.5 step 6).

`kind` is `type`, `length` (text shorter than one character, an empty candidate list), `range` (`constraint` is the bound, `1`), `missing` (`value` is the whole input), `unknown`, or `nonfinite`. `value` is bounded (`err:58-77`): text and bytes cut to 256 characters, an integer as it is unless longer than 800 bits (then `<int of N bits>`), floats, booleans and null as they are, anything else its `repr` cut to 256 characters. `constraint` is otherwise pydantic's sentence, pinned in the saved output though it is wording: `Input should be a valid string` / `integer` / `number` / `datetime` / `tuple` / `dictionary`, `Input should be a valid integer, unable to parse string as an integer`, `Input should be a valid number, unable to parse string as a number`, `Input should be a finite number`, `Field required`, `Extra inputs are not permitted`, `String should have at least 1 character`, `Tuple should have at least 1 item after validation, not 0`.

A record that is not a mapping, and positional arguments to a record or a policy, are uncoded (`ValidationError`, `TypeError`).

### 7.4 Uncoded errors from public input (ran; class only is saved)

| Input | Error |
|---|---|
| an evaluated or registered policy raises | that exception (`KeyError`, `ZeroDivisionError`, ...) |
| a policy object without `probability`; a trace that is not a trace; a registry that is not a registry; registry entries without ids | `AttributeError` |
| a policy without `policy_id`/`version` | `AttributeError` when first named |
| a tabular policy asked with a context that is not a mapping | `AttributeError` |
| a non-frame given to `from_frame`; `context_columns` not iterable; a null candidate cell; records or laws that are not iterable; an unhashable policy id in a registry | `TypeError` |
| sequence-valued unit ids in a frame; a copied trace of the wrong shape | `ValueError` |
| a fractional index or horizon, unparseable or non-finite time, a record that is not a mapping, assigning to a field of a record, trace or result | pydantic `ValidationError` |

## 8. Missing data

- **Absent rows.** A unit with fewer than `T` decisions refuses the whole trace (`incomplete_horizon`); a gap in its indices refuses (`unordered`). Nothing is imputed and no unit is dropped. To analyse only complete units the caller removes the others first (ran: saved `state.growing_trace.only_complete_units_kept`).
- **Null reward** ("open"): allowed on a record, refuses the trace (`open_reward`). It is never counted as zero.
- **Null propensity**: refused on the record (`propensity_missing`); it is never inferred from the law.
- **NaN** reward or propensity: refused (`reward_nonfinite`, `propensity_nonfinite`). In a pandas float column a null is a NaN, so a missing reward there is `reward_nonfinite` (defect 2).
- **Null or NaN context values** are context values like any other: a table may have a row for null; a NaN matches a NaN row only when it is the very same object, as in any Python mapping, and otherwise falls to the default (ran: saved `missing.open_and_absent_values`, `directed.nan_context_value`).
- **An absent context key** falls to the policy's default, else `context_unsupported`.
- **Null unit id** in a frame: `unit_id_missing`.
- **An action outside a policy's row** has probability zero (§1.3). Nothing else is counted as zero.

## 9. Random procedures

The feature draws nothing: every number of a result is fixed by its inputs. The guide's data come from `simulate_logged_run` (`sim:271-344`), which belongs to the `simulate` unit and is not carried here. What this feature's saved results depend on from it, read and not recomputed (the four `doc.*` and `combo.*` calls that use it take its trace as input): decisions are generated time-major (every unit decides at `t` before any at `t+1`); one `numpy.random.default_rng(seed)` stream gives, per decision, a uniform for the context, one for the action and one for the reward, in that order (`sim:307-315`); records carry the exact table probability as propensity, unit ids `u00001...`, decision time `2026-01-01T00:00Z + (t-1) * 2h`, boundary one hour later (`sim:57-59`, `sim:316-330`); the trace is admitted by the registry route with the horizon given (`sim:342-343`). `fixed_random` never refits and has the single pair `fixed-random/v1` and batch `fixed-b000`; the other loggers register a new version every `batch_size` decisions and so are refused by `adaptive_logging_unsupported` unless no update happens within the trace.

## 10. Reliability notes and diagnostics

The feature emits no warning and no advisory; every saved call records an empty list of warnings. Its reliability rules are the refusals of §2.8 and §1.4 to §1.5. The diagnostics, on every result and (where computed before the refusal) in refusal contexts:

| Field | Computed as | In which refusals |
|---|---|---|
| `target_ess_by_time`, `reference_ess_by_time` | `ESS_t` of §2.4 for each policy | `ess_floor` |
| `ess_by_time` | the smaller of the two at each `t` | `cluster_floor` |
| `target_max_weight_by_time`, `reference_max_weight_by_time` | the maximum weight of §2.4 | - |
| `max_weight_by_time` | the larger of the two at each `t` | `cluster_floor` |
| `min_propensity_by_time` | `min_i p_it` (§2.2) | `cluster_floor` |
| `min_policy_probability_by_time` | the smaller of the two policies' `min_i q_it` | - |
| `logging_policy_versions`, `update_batches` | §1.6 | `adaptive_logging_unsupported` (with the pairs) |
| `minimum_total_units`, `ess_floor` | the constants 20 and 20.0 | `cluster_floor`, `ess_floor` |

## 11. Numerical care that changes outputs

### 11.1 Sums

Every sum written `SUM` is NumPy's sum of a one-dimensional float64 vector: `0.0 + P(v)` where `P` is pairwise summation (`est:199`, `est:202-203`, `est:290`, `est:348`, `est:353`). `P` of `m` values:

- `m < 8`: start from `-0.0` and add the values in order;
- `8 <= m <= 128`: eight running sums `r_0..r_7` start as the first eight values; each later full block of eight adds its `j`-th value to `r_j`; the result is `((r_0+r_1)+(r_2+r_3)) + ((r_4+r_5)+(r_6+r_7))`, then the remaining `m mod 8` values are added in order;
- `m > 128`: split at `h = floor(m/2)` rounded down to a multiple of 8 and return `P(first h) + P(rest)`.

Written out so that an implementation that does not use NumPy gets the same last bit; checked against NumPy for 1 to 4,097 values. The leading `0.0 +` turns a sum of negative zeros into `0.0`. Minima and maxima are plain. The running sum of §2.3 is sequential.

### 11.2 Library routines the last digits depend on

`log` and `exp` of §2.3 to §2.4 are NumPy's, which on this platform (darwin arm64) are the C library's and agree bit for bit with Python's `math.log` and `math.exp` (checked on 100,000 values each); the maximum weight uses `math.exp`. The p-value uses SciPy's `t.sf`. The critical value uses SciPy's `ndtri`, `betaincinv`, `betainccinv` (and `betaln` in the deep-tail branch) as §12.2 states. Another C library or SciPy version may move the last digit of `ESS`, the values, `se`, the bounds and the p-value.

### 11.3 What plain floats would change

Each careful step was replaced by its plain float64 form, one at a time, and all 90 saved calls (17,665 fields) recomputed. "Moved" counts saved fields that are not bit-identical; "far" those of them beyond `1e-12` relative, or lost because a result became a refusal or an error.

| Step (§) | Plain form tried | Moved | Far | Where it changes a result beyond `1e-9`, rounding noise aside |
|---|---|---|---|---|
| midpoint centring (2.2) | weighted mean of the raw rewards | 1,212 | 70 | rewards with a large common offset: `edge.reward_offsets.plus_1e9` (6e-6), `.plus_1e15`, `.minus_1e15`, `.plus_2**53`, `.plus_1e300`; `edge.integers_above_2**53` |
| log-space weights (2.3, 2.4) | running products of `q/p`, not divided by their maximum | 2,004 | 126 | `missing.weight_range` only (236 and 240 decisions): the squares overflow or every weight underflows, and the result is lost |
| weights normalised before use (2.4) | `SUM(w d) / SUM(w)` | 1,055 | 478 | rewards near the largest float only |
| two products in a unit contribution (2.5) | `u (d - delta)` | 527 | 336 | rewards near the largest float only |
| exact mean over decisions (2.6) | float sums, then divide | 488 | 108 | two sub-results of `directed.estimate_at_the_float_range`, whose partial sums overflow; elsewhere at most 7e-14 |
| re-centred contributions (2.7) | skipped | 103 | 17 | a standard error of exactly zero becomes about `1e-17` of the reward scale, seen at rewards of 1.7e308 |
| scaled sum of squares (2.7) | plain sum of squares | 660 | 352 | rewards beyond about 1e154 or below about 1e-154, whose squares leave the float range |
| divide before adding (2.6, the policy values) | add, then divide | 241 | 146 | rewards near the largest float only |
| `fsum` in the distribution check (1.3) | plain sum | 0 | 0 | none |
| own t quantile (12.2) | SciPy's `t.isf(alpha/2, nu)` | 233 | 114 | subnormal `alpha` only: off by up to 2.5%, or infinite and refused |
| survival-side tail (4.1) | `t.ppf(1 - alpha/2, nu)` | 595 | 408 | `alpha = 1e-12` (3e-6); any smaller `alpha`, and `alpha` one float below 1, are refused |

All of them at once except the first two and the last: the only changes beyond `1e-9` are in the rows above and in rounding noise. So, on these calls, for rewards between 1e-30 and 1e30 in magnitude and `alpha` in `[1e-6, 0.5]`, plain float64 needs only two of these steps to stay within `1e-9`: the centring, and weights kept relative to their maximum. The rest is there for the ends of the float range.

**Rounding noise.** Nine saved sub-results hold numbers whose exact value is zero, or whose policies differ only by the normalisation tolerance: `doc.zero_support.both_zero` and `.both_zero_registry` (estimate `-6.9e-18`), `directed.unhashable_context_value.list_value_matches_tuple_key` and `.mapping_value_default`, `threshold.ess_floor.twenty_equal_units` (se `4.3e-19`), `threshold.normalization.within_4e-13.evaluated_rule` and `threshold.normalization.within_below.evaluated_rule`, `directed.normalization_three_actions.within_5e-13.evaluated_rule` and `directed.normalization_three_actions.within_below.evaluated_rule`. They reproduce only when every operation is done in the order given here; a relative tolerance is the wrong comparison for them.

## 12. Published procedures

### 12.1 The estimator

Per-decision importance sampling with the cumulative likelihood ratio (Precup, Sutton and Singh 2000, "Eligibility traces for off-policy policy evaluation"), self-normalised at every decision index (the weighted, or Hajek, form: Hajek 1971; Swaminathan and Joachims 2015, "The self-normalized estimator for counterfactual learning"; Thomas and Brunskill 2016 call it weighted per-decision importance sampling). The standard error is the cluster-robust sandwich with the unit as cluster (Liang and Zeger 1986) on the linearised (influence) contributions of the ratio estimator, with the `n/(n-1)` factor and a `t` reference on `n-1` degrees of freedom. The documents cite no source for the estimator; they name Hadad et al. 2021 and Zhang, Janson and Murphy 2021 only for the adaptive-logging case that is refused (`refdoc:1146`). Every step and constant is in §2 and §4; the two constants are the floors, whose justification is the measured coverage in `refdoc:1155-1161`.

### 12.2 The Student-t upper-tail quantile `t_q(tail, nu)` (`tq:19-64`)

Shared code; stated for the cases this feature reaches (`nu = n-1 >= 19`, `0 < tail < 0.5`). `U = 2^-53`.

1. `z = -ndtri(tail)` (the normal quantile). If `0.5 * (-log1p(-0.5/nu) + z * (z / (nu - 0.5))) <= U/4`, return `z`: the t and normal quantiles are then the same float. (Not reached below about `nu = 9e15`.)
2. **Beta form**, used when `2*tail >= 2.2250738585072014e-308`, the smallest normal float (for this feature: when `alpha` is not subnormal, and for the largest subnormal `alpha`, whose half rounds up): `x = betaincinv(nu/2, 1/2, 2*tail)`, `y = betainccinv(1/2, nu/2, 2*tail)`; when both exceed the smallest normal float and are at most 1, `q = sqrt(nu) * sqrt(y) / sqrt(x)` (three roots, in that order), returned when finite and positive. Why: with `x = nu/(nu + t^2)` the two-sided tail is the regularised incomplete beta `I_x(nu/2, 1/2)`; `1 - x` is taken from the complementary inverse, not by subtraction, which would lose every digit near `x = 1`.
3. Otherwise (**deep tail**; reached only with a subnormal `alpha`, down to `1e-323`): `g = (lnB(nu) - ln 2) / nu` with `lnB(nu) = log(nu * B(nu/2, 1/2))` computed as `log(nu) + betaln(nu/2, 1/2)` for `nu < 128`, and for `nu >= 128` as `0.5*(log(2*pi) + log(nu)) + c*(1/4 + c^2*(-1/24 + c^2*(1/20 - c^2*17/112)))` with `c = 1/nu` (`tq:83-90`). `lead = 0.5*log(nu) - (log(2*tail)/nu + g)` is the logarithm of the quantile's leading term `sqrt(nu) * (nu * B * tail)^(-1/nu)`.
4. If `x0 = exp(log(nu) - 2*lead) < 1` and `-0.5*log1p(-x0) <= U` (the correction to the leading term is below one rounding unit), return `E(lead)`, where `E(v) = ldexp(exp((v - k*0.6931471803691238) - k*1.9082149292705877e-10), k)` with `k = floor(v / ln 2)`: the exponential with `ln 2` split in two parts so the reduction loses nothing (`tq:93-97`, `tq:100-106`). (Its two guards near the float maximum are not reached: `lead` is at most about 41 for `nu >= 19`.)
5. Otherwise solve `log S(e^v) = log(tail)` for `v = log t` by a safeguarded Newton iteration (`tq:147-179`):
   - `log S` is bracketed by the alternating series `H = 1 - a_1 + a_2 - ...`, `a_k = a_{k-1} * (2k-1) * e^{-2v} * nu/(nu + 2k)`, whose partial sum after an odd term is a lower and after an even term an upper bound on `H` (start: 0 and 1), stopped when the two agree within `4U` relative; with `log_x = -softplus(2v - log nu)`, `log_y = -softplus(log nu - 2v)`, `softplus(s) = max(s, 0) + log1p(exp(-|s|))` and `base = (nu/2)*log_x - lnB(nu) - 0.5*log_y`, the bounds are `base + log(lower sum) - rho` and `base + log(upper sum) + rho`, `rho = 8U*(|base| + |log_y| + k + 1) + 2U*(|log nu| + |2v - log nu|)*(|(nu/2)*log_x| + 1)`; the derivative is `-nu * exp(log_y) / mean of the two sums` (`tq:113-144`);
   - start at `v = log z + 0.5` inside `[log z - 8U*max(1, |log z|), min(lead + 8U*max(1, |lead|), log(largest float))]`; with `target = log(tail)` and the bounds `lo, hi` at `v`, at each step set the bracket's upper end to `v` when `hi < target - U|target|`, else its lower end to `v` when `lo > target + U|target|`, else cut both ends to `v +- radius` (`radius = (max(target - lo, hi - target) + U|target|) / slope_floor`, `slope_floor = nu * exp(-softplus(log nu - 2*lower))` at the lower end before this step); stop when the bracket is narrower than `max(8U*max(1, |v|), 4*(hi - lo + 2U|target|)/slope_floor)` and return `E(midpoint)`; else take the Newton step from the midpoint of the bounds, or bisect when it leaves the bracket or moves less than one unit in the last place; at most 128 steps.
   - Its own tolerance is therefore about `8 * 2^-53 * |log t|` on `log t`, a few units in the last place of `t`.

Which branch, measured on today's function for `nu` from 19 to 999: step 2 for every normal `alpha`; for subnormal `alpha`, step 4 at `nu <= 39`, step 4 or 5 depending on `alpha` at 40 and 41, and step 5 at 45 and above. Saved calls reach step 4 at `nu = 23` and step 5 at `nu = 63, 127, 128, 199` (`directed.subnormal_alpha`, `option.alpha.accepted.1e-323`), so both forms of `lnB` are checked.

### 12.3 The exact mean

§2.6 needs only that the sum of `2T` floats and the division by `T` are done in exact rational arithmetic and rounded once, to nearest even. Today's code keeps one integer numerator at a common power-of-two exponent (`est:230-243`); rational arithmetic gives the same bits (checked on every saved call).

## 13. Result fields

One result object per call (`est:34-79`); no dataframe is returned.

| Field | Meaning |
|---|---|
| `estimate` | `Delta_T` estimate, target minus reference, on the reward scale (§2.6) |
| `se` | unit-clustered sandwich standard error (§2.7) |
| `lb`, `ub` | bounds of the two-sided `1 - alpha` interval (§4.2) |
| `alpha` | the level given, as a float |
| `p_value` | two-sided p-value against zero (§4.3) |
| `null` | `0.0` |
| `horizon` | `T` |
| `n_units` | `n` |
| `reference_df` | `n - 1` |
| `target_value`, `reference_value` | each policy's value, the mean of its per-decision values (§2.6) |
| `target_value_by_time`, `reference_value_by_time` | `V_t` for each `t` (§2.4) |
| `target_ess_by_time`, `reference_ess_by_time`, `ess_by_time` | §10 |
| `target_max_weight_by_time`, `reference_max_weight_by_time`, `max_weight_by_time` | §10 |
| `min_propensity_by_time`, `min_policy_probability_by_time` | §10 |
| `target_id`, `target_version`, `reference_id`, `reference_version` | the policies' own labels (must be text, else `model.field.type` on the result) |
| `logging_policy_versions` | the single `"id/version"` of the logger |
| `update_batches` | the trace's batches in time order |
| `estimand`, `estimator`, `reference_kind` | the labels `delta_T`, `trajectory_hajek_ipw`, `t` |
| `minimum_total_units`, `ess_floor` | `20`, `20.0` |

## 14. A proposed clean design

*The proposal from before the unit was built. The unit stands in `increment/logged_policy.py`. File names and line counts below are the proposal's.*

One structure goes from "read the data" to "compute the row":

```
Trace                     frozen; built only by the two readers (§1.5, §1.7)
  horizon                 T
  unit_ids                the n distinct unit ids, sorted as text
  candidates              the ordered action names
  reward[i][t]            float
  propensity[i][t]        float, the logged value
  action[i][t]            the chosen action
  context[i][t]           stored context (§1.2), asked of the policies
  law[i][t]               tuple of floats over candidates
  loggers, batches        distinct (policy_id, version) and update_batch, in time order
```

`contrast(trace, target, reference, alpha)` reads nothing else and returns one `Contrast` (the fields of §13) or refuses. A policy stays "any object with `policy_id`, `version`, `probability`".

| Module (`increment/logged_policy/`) | Holds | Lines (estimate) |
|---|---|---|
| `types.py` | the contract: `Decision`, `Trace`, `Table`, `Registry`, `Contrast`, the three constants | 110 |
| `policy.py` | context domain (§1.2), distribution check, table lookup, registry, the two dumps (§5) | 130 |
| `read.py` | records and frames to a `Trace`: field kinds (§1.1), record rules (§1.4), the law audit, ordering, the trace rules (§1.5), unit-id text (§1.7) | 300 |
| `estimate.py` | support gate, weights, values, exact mean, standard error, floors, interval, p-value (§2, §4) | 170 |
| `__init__.py` | the public names, following `docs/api.md` | 30 |
| **Total** | | **about 740** |

The estimate is anchored: the recomputation module (`notebased.py`) reproduces every compared field in 842 statements: 153 for the field kinds of §1.1 written out by hand (today pydantic does them), 153 for the sums and the t quantile (shared, below), 151 for the estimator, 333 for contexts, policies and admission, and the rest for refusals, constants and imports. The line counts above are a judgement from those, not a measurement. Today's five files hold 570 statements in 1,576 lines, so the code that computes is already small; the lines that go are text and plumbing, not arithmetic.

**What the core (`increment/*.py`) offers and what this feature would ask of it.**

- `increment/errors.py`: four refusal classes with `code, field, value, allowed, route, reason`. §7.1's Kind column maps onto them (argument: `InvalidArgument`; data: `InvalidData`; unsupported: `Unsupported`; range: `OutOfRange`). *Ask:* today's refusals carry several named values (the record's unit and decision, per-decision diagnostics); the core has one `value`. Either a mapping is accepted as `value`, or the class gains a context mapping.
- `check_alpha` accepts any real number in `[1e-6, 0.5]`. Today this feature accepts only a float, anywhere in `(0, 1)`. *Ask:* a ruling. Under the core's range a user loses intervals at `alpha` below `1e-6` or above `0.5` (saved: `option.alpha.accepted.1e-12`, `.1e-300`, `.1e-323`, `.0.999999`, `.below_one`, `missing.unrepresentable.*_small_alpha`, `directed.subnormal_alpha`, `directed.alpha_ends.below_one`) and gains integer and `Decimal` alphas; steps 3 to 5 of §12.2 are then never needed.
- The t quantile by the survival side: `increment/switchback/numeric.py:90` has steps 1 and 2 of §12.2 inside another unit. *Ask:* move it to the core (shared-to-be); this unit must not import the switchback folder.
- `increment/frame.py` reads a dataframe through narwhals for arm-against-control analysis; its reader `_read` is private. *Ask:* a public "any eager frame to named rows" reader and the unit-id text rule of §1.7 step 3, which today's package shares between sources (`idn`); until then both are private to `read.py` and named shared-to-be.
- `increment/estimate.py` and `increment/result.py` describe a treatment arm against control (`n_control`, `lift`, ...). This feature's result has no arms and has per-decision tuples; it keeps its own result type and could reuse `Interval`.
- The pairwise sum is NumPy's; nothing to ask. By §11.3, once the engineering standard's operating range applies, the exact mean, the scaled squares and the deep-tail quantile can go; the centring and the weights relative to their maximum stay.

**Where today's 1,576 lines go** (line ranges, rounded; categories overlap at the edges):

| Lines | What | Essential to the method? |
|---|---|---|
| ~230 | refusal texts and their registry (`rf`) | the conditions are (§7); the prose is not |
| ~330 | pydantic declarations, serialisers, pickle and deep-copy hooks, the audit tokens and the re-validation of a built trace (`tr:140-190`, `tr:394-410`, `tr:504-530`, `pol:149-242`, `est:34-79`) | the fields and checks are; as dataclasses about a third |
| ~400 | admission: record rules, law audit, ordering, trace rules, frames (`tr:50-133`, `tr:191-392`, `tr:437-502`, `tr:531-594`) | yes |
| ~170 | context domain, policy lookup, registry, built-in policies (`pol:33-146`, `pol:244-310`) | yes |
| ~310 | the estimator (`est:82-404`) | yes; about a third is comments on the numerical care of §11 |
| ~130 | module docstrings, imports, exports, type aliases | no |

## 15. Today's known-truth checks (read, not run)

Recipe rule 12 asks for them. All compare the estimate or its interval with `true_policy_value` (`sim:119-146`), the closed-form value of a context-only policy under the simulator's two-state Markov chain; the simulator is the `simulate` unit's.

| Test | Truth | Check |
|---|---|---|
| `tests/logged_policy/test_calibration.py` (`tcal:90-96`, `tcal:98-106`, `tcal:108-114`) | `Delta_T` = 0.03 with independent contexts; 0.0284 at context dependence 0.8, `T = 3` | over 400 seeded traces of 200 units: coverage of the truth by the 95% interval inside a 3-MCSE band, and mean estimate within 3 MCSE of the truth; a small twin (60 units, `T = 2`, 30 traces, seeds from 20,000) |
| `tests/calibration/test_logged_policy_adaptive.py` (`tadp:212-230`, `tadp:338-357`) | the same recursion; 0.0275255040 at `T = 5` | coverage per cell of horizon and unit count under the fixed logger; every updating logger refused; a current-step-propensity comparator is biased under context dependence while the cumulative product is not |
| `tests/calibration/test_logged_policy_ess_floor.py` (`tess:151-168`) | the same | coverage by band of the smallest ESS: nominal from the floor up, short below it |
| `tests/logged_policy/test_estimator.py` (`test:96-143`) | a 40-unit fixture solved in exact rationals | every reported number within `1e-12`; this checks the arithmetic, not the estimand |

The smallest seeded case with a known answer is the twin in `tcal:108-114`.
