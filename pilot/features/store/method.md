# Keeping many runs: the method

What today's package (`increment/`, tag `answer-key-2026-12-25`) does when results are saved in a store, `run(..., results_store=ParquetResultsStore(dir))` or `WarehouseResultsStore(con, schema=)`, and what the new package does in its place: `incr.Store`. A store computes nothing. Every number in it belongs to the unit that made the result, so this note has no estimator, no random draw and no numerical care beyond "a number comes back as the same float".

**File keys**, under `increment/`: `typ` store/types.py · `pq` store/parquet.py · `wh` store/warehouse.py · `log` store/decision_log.py · `ns` _warehouse_namespace.py · `run` _run.py · `env` result_envelope.py. "Ran" names a saved call of `pilot/cases/store_old.json.xz`.

**Where the documents and the code disagree**

| Document | Code | Evidence |
|---|---|---|
| "a refused run writes nothing" (`docs/guides/experiment-specifications.md`) | `run(run_id=7, results_store=...)` writes the record, then refuses | ran: `refuse.run_id` |
| An unreadable run stops every scan of its store (`docs/reference/saved-formats.md`) | Only when its file or manifest is unreadable; when only its cells are, scans for another experiment skip it | ran: `edited.unreadable_neighbour` |

**Behaviour that looks like a defect** (section 8 says what becomes of each)

1. `put` accepts runs that no read can open again: records in another order, no source scope (ran: `directed.saved_metadata_order`, `directed.history_without_rosters`).
2. `history` can never select some cells: segments of one arm, and the effects of assignment and on takers, share every selector field and refuse as ambiguous (ran: `views.breakout_together`, `directed.other_designs`).
3. `history` mixes plans of different levels and has no column for the level or the time (ran: `directed.two_analyses`). Its row order is the directory's.
4. `store.put(result.run)` saves a run with a percentile cap that `run(..., results_store=)` refuses (ran: `refuse.not_portable`).
5. Edits to the `point`, `summary` and `reason_code` columns of a file are ignored without a word, because the numbers are read from another column (ran: `edited.cells`).
6. Equal runs get different hashes when a timestamp is written with another UTC offset (ran: `declare.manifest_hash`).
7. Two runs with one commit time: which is latest depends on the order of the listing (read, not run: `pq:284`, `wh:313`).

## 1. What a user does with a store

From the guide, `docs/api.md` and the 120 saved calls:

| Question | Today | New |
|---|---|---|
| Keep this result | `run(experiment, reader, results_store=store, run_id=)` | `store.save(result, "checkout", run=)` |
| Give me that result again | `store.open_run(experiment_id, analysis_spec_hash, run_id)`, then `RunResult.from_handle(handle, registration=)` | `store.load("checkout", run=)` |
| What did we have last? | `store.open_run(experiment_id, analysis_spec_hash)` | `store.load("checkout")` |
| What did we have on a day? | no call; `committed_at` of every run | `store.load("checkout", before="2025-03-01")` |
| Which runs are there? | no call; the files' names are digests | `store.runs()`, `store.runs("checkout")` |
| How did this number move? | `store.history(experiment_id, HistorySelector(metric_hash=, estimator_id=, method_config_hash=, method_instance_id=, scope_hash=, contrast=))` | `store.history("checkout", metric="revenue", arm="treatment")` |
| The cells of a run as a table | `store.query(...)`, an Arrow table | `store.load(...).to_frame(detail="full")` |
| What was decided? | `run(..., decision_log=DecisionLog(path=))`, `log.events`, `log.replay(...)` | `verdict` and `reasons` in `store.runs()`; `decided=` and `decided_by=` for what a person made of it |

## 2. What today keeps

| Part | Rule | Where |
|---|---|---|
| Key of a run | SHA-256 of the canonical JSON `{"schema": 1, "kind": "increment.store.run_record_key", "payload": [experiment_id, analysis_spec_hash, run_id]}` | `typ:529-537` |
| In a directory | one file per run, `<64 hex digits>.parquet`; any other name is ignored | `pq:124-125`, `pq:235-236` |
| In a warehouse | one table per run, `increment_run_<first 49 digits>`, 63 bytes in all, with one row and one binary column `payload` that holds the same Parquet file | `wh:34-60`, `wh:143-151` |
| In the file | a row per cell, and a manifest: the ids, digests of the plan, of the source and of every cell, capture and commit times, the decision plan | `pq:127-176` |
| Times | capture: when the cells were made; commit: just before the write. Both carry a zone, and commit is not before capture | `run:1034-1056`, `typ:62-74` |
| `run_id` | the user's text, or `run-` with 32 random hex digits | ran: `parquet.generated_run_ids` |

## 3. Saving

| Rule | Today | New |
|---|---|---|
| A name that is taken is refused, and what is kept never changes | file: written under a temporary name, then hard-linked to its own, which fails when that exists (`pq:163-176`). Table: `CREATE TABLE` without replacing, after a look at the list; when it fails and the table is there, the name is taken (`wh:108-160`) | the same two ways. On a disk without hard links (exFAT, some mounts; today a bare `OSError`) an empty file takes the name first, created only if it is not there, and the written one then replaces it; a reader in that moment is told the file is unreadable. A shared table with a row per run would not do: Snowflake and BigQuery enforce no unique key, so two writers at one moment would both succeed. No warehouse creates a table twice |
| A name is unique within | experiment and digest of the plan | experiment |
| What cannot be kept | a method held as a Python object, a live raw-outcome set, an empty selection of metrics, a changed plan | a result that holds a function (`Result.save` refuses it); an empty list of metrics is no analysis |
| Nothing is left after a refusal | the temporary file is removed | the same; the text is made before anything is written |
| Name of a run left out | random | the moment in UTC and six random hex digits, `2025-03-01 081500.123456 3f9a1c`: a clock can give two saves one moment |
| Names | any text that is not empty | any text that is not blank |
| Schema in a warehouse | created on the first save when the list of schemas lacks it, else `store.run.schema_unavailable` (`wh:84-93`, `ns:70-126`) | must exist: when the table cannot be made and the list lacks the schema, refused with `con.create_database('<schema>')` |
| Length of a schema's name | refused when the store is made: PostgreSQL 63 bytes, Snowflake 255 characters, BigQuery 1,024 bytes (`ns:14-61`) | PostgreSQL's 63 bytes only, when the store is made: it cuts a longer name without a word, so two schemas could become one. Snowflake and BigQuery refuse such a name themselves, and the rule above answers |

**The kept text.** What `Result.save` writes, `{"format", "release", "holds": "result", "body"}`, with one key more:

```text
"run": {"experiment": <text>, "run": <text>, "saved": <moment, ISO 8601 with offset, microseconds>,
        "decided": <text or null>, "decided_by": <text or null>}
```

- Experiment and run are inside it, and must be those that the file's name or the table's columns say. A file renamed by hand is refused, with the name it was kept under.
- File: `<experiment>@<run>.json`, such as `%43heckout@week 1.json` for `Checkout`. Small letters `a` to `z`, digits, `-`, `.`, `_`, `~` and the space stand as they are; every other character is percent-encoded in UTF-8 with capital hex digits (RFC 3986), **capitals too**. macOS and Windows take `Checkout@r1.json` and `checkout@r1.json` for one file, so with capitals left as they are the second of the two is refused as taken. A letter that follows no `%` is thus always small, and names that differ stay different whatever a disk folds. `@` is encoded, so the split is certain. At most 255 characters; a longer name is refused.
- Table: `incr_run_<16>_<32>`, the first 16 hex digits of SHA-256 of the experiment's name and the first 32 of the run's, 58 characters; one row of three texts, `experiment`, `run`, `file`. The first part finds an experiment's tables without opening one.
- `decided_by` without `decided` is refused.

## 4. Reading back

| Rule | Today | New |
|---|---|---|
| The last run | greatest commit time among the runs of an experiment and a plan (`pq:284`) | greatest `saved` of the experiment; equal moments by the run's name |
| Before | not there | the last with `saved < before`, strictly. A day begins at 00:00 UTC; a moment without a zone is in UTC |
| No such run | `store.run.not_found` | `unknown_run`, naming the experiments or runs there are, at most 20 |
| What comes back | the cells; the decision is computed again under a registration that must match; the readout is gone | the `Result`, equal to the one saved, with its spec, decision, notes, provenance and the state of a look |
| A look continues | the state is a file of its own (`capture_sequential`) | `incr.analyze(data, previous=store.load("checkout"))` |

**History.** Today: for every run of the experiment, the one cell whose five digests (metric, estimator, method, instance, scope) match, and whose ordered pair of control and treatment is the one asked for (`typ:354-448`); more than one match in a run is refused. Columns: run, digest, the cell as JSON, `point`, `lower`, `upper`, `se`, `df`, reason (`typ:451-485`). `point` is the lift, or the difference where the row has no lift; `se` is the lift's, on the log scale, wherever there is one (`env:1419`); `df` is the lift's.

New: the rows of every run that have the keys given (`metric`, `arm`, `segment`, `date`, `estimand`; labels compared as text, as `Result.row` does). All matching rows are shown, so nothing is ambiguous. A run without such a row is left out; a key that no row of any run has is refused. Order: `saved`, then the result's own order. A column whose values are of more than one kind that is not number (say calendar dates in one run and day numbers in another) is shown as text, in every frame; numbers of two kinds are floats. Columns of the default: `run`, `saved`, the keys the rows have, then `control`, `n_control`, `n_treatment`, `effect`, `effect_lower`, `effect_upper`, `scale`, `finding`. With `metric` and `arm` that is twelve columns, so the visitors per run show beside the effect. `treatment`, `p_value`, `confidence` and `reason` are in full detail (API page, rule 7). A `segment`, `date` or `estimand` key adds one column beyond twelve, as today.

**Runs.** A row per run, by `saved`: `experiment`, `run`, `saved`, `verdict`, `reasons` (joined by a comma), `decided`, `decided_by`. An empty store gives the same columns and types.

## 5. A run that cannot be read

| Case | Today | New |
|---|---|---|
| The file is not a run, lacks a part, or holds another run than its name says | `store.run.corrupt` | `unreadable`, naming the file or table |
| Another format | `store.run.manifest_unsupported` | `stale_artifact`, naming the release that wrote it |
| Reached by a scan (last, history, runs) | refuses, since the run may belong to what was asked; opening another run by name works | the same, but a scan opens only the experiment's own files or tables, so another experiment's damage stops nothing but `runs()` |
| A number was edited | refused: digests over the cells and the manifest | not noticed, unless the result can no longer be true (`incr.load`'s checks: words, arms, ends of intervals). Ruled: no digest over computed numbers |
| Files and tables of others | ignored | ignored: a file without `@` in its name, a table without the prefix. A half-written file starts with a dot and has no `@`; on a disk without hard links the name is first taken by an empty file, which a reader in that instant is told is unreadable |

## 6. The decision log

Today `decision_log=` appends one JSON line per family of tests: rule, threshold, alpha spent, status, reasons, the run and its digest (`log:285-296`, `run:1086-1111`). `replay` opens each run, checks eleven agreements and decides again (`log:108-283`). No person is named anywhere.

New: `verdict` and `reasons` are part of every kept result, and so appear per run without a second record. What a person decided is `decided=` and `decided_by=`, in their words, when the result is kept. A decision made later is a run of its own: the same result under another name. Replaying a decision has no counterpart: a kept result is not decided again, it says what was decided.

## 7. Refusals, new

| Code | Field | When |
|---|---|---|
| `invalid_option` | `place` | neither a folder nor a connection |
| `conflicting_option` | `schema` | a schema for a folder |
| `invalid_option` | `result`, `experiment`, `run`, `decided`, `decided_by` | not a `Result`; blank, not text, or half a surrogate pair. Also when reading: `load` and `history` of `None` never mean every experiment; in `runs` it does |
| `invalid_option` | `place` | on saving: the folder cannot be written, with the system's reason |
| `missing_option` | `decided` | `decided_by` alone |
| `out_of_range` | `run` | a file's name over 255 characters |
| `out_of_range` | `schema` | PostgreSQL, a name over 63 bytes |
| `duplicate_run` | `run` | the name is taken |
| `invalid_option` | `schema` | the table cannot be made and the warehouse lists no such schema |
| `unknown_run` | `experiment`, `run`, `before` | nothing kept under it, or before it |
| `conflicting_option` | `before` | beside `run=` |
| `invalid_option` | `before` | no day and no moment |
| `unknown_metric`, `invalid_option` | the key | no row has it |
| `unreadable`, `stale_artifact` | `path`, `format` | section 5 |

Any other error of the warehouse passes through as it is, as today.

Today's further refusals (20 codes of `store.run.*`, `store.history.*`, `store.cell.*`, `results.cell.*`) guard the agreement of a run's digests, rosters, scopes, records and times with each other. A run is no longer assembled from such parts, so there is nothing to disagree.

## 8. Not carried

| Today | What a user loses, and the route |
|---|---|
| `results_store=` on `run` | The refusal, before any data is read, of a result that could not be kept. Now the analysis runs and `save` refuses; the result is still in hand |
| Runs apart by plan | Two plans of one experiment share "the last". Name them apart: `"checkout"`, `"checkout strict"`. The same for a reading by segment or by day, which is a result of its own |
| Creating the schema | One call, once: `con.create_database("experiments")` |
| Digests of cells, source and artifact, and the refusal of an edited file | Proof that a file is as written. Keep the folder where others cannot write, or under version control |
| `replay`, `DecisionLog`, alpha spent per event | Checking a logged decision again; the kept result has the decision, and its spec runs again on the data |
| `RunHandle`, `ResultsStore`, `HistorySelector`, `Run` | A store of one's own as an argument of `run`; `Result.save` and `incr.load` are its building blocks |
| Runs saved by today's package | They are not read (nor are any of its files). Keep that release to open them |
| Reading a schema that BigQuery or Snowflake says is not there as "no runs" | The warehouse's own error is shown |

Defects 1, 2, 3, 4 and 5 cannot occur; 6 has no hash to concern; 7 is settled by the run's name.
