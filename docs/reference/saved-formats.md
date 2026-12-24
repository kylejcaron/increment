# Saved formats

Each saved file records its format version. The entries below give the current
writer version, the oldest readable version, the complete supported set and
the migration route. Dashboards are not saved.

A reader never upgrades a file silently and never guesses at a version it does
not know. A file written by a newer release refuses with a stable code; upgrade
Increment to read it. Before 1.0, a release may stop reading an old version;
its release notes list each removal with its migration route.

## Saved runs

Applies to `ParquetResultsStore` and `WarehouseResultsStore`.

**Writes**: `increment.run_manifest.v2` for ordinary runs (inner version 2 or 3); `increment.run_manifest.v4` for runs saved with paired evidence (inner version 4).

**Oldest readable**: `increment.run_manifest.v2`

**Support window**: Both keys above. A v4 run stores a checksum for the paired
summaries. A missing checksum, conflicting keys, or a mismatched inner version
is corrupt. An unknown key refuses with `store.run.manifest_unsupported`; its
context lists the keys `found` and those this release reads (`supported`).

**Migration**: Ordinary runs read in place. To verify paired summaries later,
capture them with the run and save it as v4. An older run cannot verify a
separate file of paired summaries.

### Paired outcome records

`JointCapture.to_payload()` writes version 1 for two metrics and version 2
for more. Both put the control first, then alternatives sorted by label.
Outcomes follow protocol order. For each arm, cross-products are packed
by row in the upper triangle, starting with the diagonal. The file stores
counts, means, their rounding corrections, and centered cross-products,
not per-unit rows. The run's checksum binds the paired summary.

`JointCapture.replay()` checks the exported summaries against the checksum
in the original v4 run. Open that run using IDs from a trusted record, not
from the export. A version, identity, or checksum mismatch is
`portfolio.joint.replay_mismatch`.
Export and replay refuse two-unit arms because the exact summary can reveal
both outcomes for both units. Larger summaries are not anonymized;
protect them with the same access controls as the source outcomes.

## Cross-experiment evidence

`EvidenceCorpus.to_json()` writes version 1 unless a trial has more than two
paired metrics, in which case it writes version 2. It orders experiments
by ID, cells by identity hash, and paired coordinates by alternative, then
by captured metric order. Duplicate experiment IDs and cells are invalid.

`EvidenceCorpus.from_json()` checks the version, cell identities, and
covariance consistency. It does not verify that the records came from your
run store. Keep the original run references separately and accept corpora
only from sources you trust. The same two-unit export restriction applies
to paired covariance in the corpus.

## Experiment archive

**Writes**: `ExperimentArchive.save()` writes `archive.json` with `schema_version` 2.

**Oldest readable**: version 1.

**Support window**: `ExperimentArchive.open()` reads every version from 1 to the
current one; fields a later version adds read as `null`, `[]`, `{}` or `false` in
an earlier file. Another version, an unknown or duplicate key, an experiment naming
a program not in the file, an excluded experiment with a run, a manifest hash
that is not `sha256:` and 64 hex digits, a decision rule missing its ID, version
or adoption time, the same recorded fact listed twice, or a declared method for
a metric its program does not measure or that is not a valid declaration refuses
with `portfolio.archive.unsupported_schema`. `save()` writes the current version,
so the first save of a version 1 file writes version 2 with the version 2 fields
at those defaults.

**Migration**: Version 1 files open in place and save as version 2.

The file is JSON indented by two spaces, with sorted keys and a trailing
newline, so each experiment sits on its own lines and a merge conflict is
line-level. `programs` is keyed by program name and `experiments` by experiment
ID. Times are UTC. An experiment's `run` is `null` or holds `analysis_spec_hash`,
`run_id`, `manifest_hash` and `pinned_at` (when the run's result became available,
as `add_run(..., pinned_at=)` declared it, or when `add_run` recorded it in the
archive). `removed_runs` lists each removed run with its `removed_at` and `note`,
sorted by `removed_at`, then `run_id`. `excluded` is `null` or holds `at` and
`reason` from `exclude`; an excluded experiment has a `null` `run`. `open()`
accepts any key or list order; `save()` sorts them again.

Version 2 adds the decision rule and the facts recorded about each experiment.
A program's `rule_id`, `rule_version` and `rule_available_at` (when the rule was
adopted) are all `null` or all set; an experiment's three are its override of
the program's rule, `null` when it has none. An experiment's
`registration_available_at` is when its registration became available, `null`
when it is `registered_at`. `protocol_id` is `null` when no protocol document was
named, and `backfilled` is `true` for a registration entered after the
experiment's results, `false` otherwise. `decision` is `null` or holds `outcome`,
`rule_id`, `rule_version`, `occurred_at`, `available_at`, `reason`,
`validation_link` and `evidence`, a list of items with `experiment_id`, `digest`,
`family_id`, `run_id`, `occurred_at` and `available_at` (`family_id` and `run_id`
both `null` or both set). `stops` and `integrity_findings` list items with
`occurred_at`, `available_at` and `reason`; `deployments` lists items with
`occurred_at`, `available_at` and `launched`. `methods` maps a metric of the
experiment's program to the CUPED method it declares for replication synthesis,
as `variance_reduction` (`"cuped"`) and `covariate` (the covariate's fields, as
`CupedCovariate` names them, and for a definition binding its `property`, `source`
and `measure`); `{}` declares none, and a metric left out is unadjusted.
Field names are those of `TerminalDecision`, `DecisionEvidence`,
`ExperimentStop`, `IntegrityFinding` and `DeploymentEvent`. `stops`,
`deployments` and `integrity_findings` are sorted by `occurred_at`, then
`available_at`, then the item's canonical JSON; a decision's `evidence` is sorted
by `occurred_at`, `available_at`, `digest`, `experiment_id`, `family_id` and
`run_id`, as `TerminalDecision` orders it. Two equal items in one list refuse.
Derived decisions are computed from the saved run's decision plan when a roster is read;
they are not stored in the archive file.

An experiment without a run is a missing replication with reason
`run_not_added`, and a corpus trial with `unavailable_reason` `run_not_added`.
When the experiment has removed runs, the replication reason's context holds
the latest one's `removed_at` and `note`. An excluded experiment is in no
replication set or corpus the archive builds; each set's `inclusion_rule` ends
with `Excluded: <experiment ID> (<reason>, excluded <YYYY-MM-DD>)` for each,
in experiment ID order, joined by `; `. When the experiment had a run removed,
the parenthesis adds `, after its run <run ID> was removed <YYYY-MM-DD>`, and the
archive refuses `selection="outcome_independent"` for that program's sets and
corpus.

The archive has one writer at a time. `save()` refuses with
`portfolio.archive.changed_on_disk` when the file changed after it was opened,
and leaves the file as it was; teams share the file through version control.

`archive.json` holds declarations, run references and final decisions, no
measured outcomes; final decisions are declarations, so the file can be
committed. Paired summaries are written to `paired_dir` (`paired/` beside
the file unless given; the path is not saved), each named `<hex>.json` after
the hex digits of its run's manifest hash. They hold per-arm outcome summaries,
and `paired_dir` keeps the only copy of each: the store keeps only its digest.
Keep `paired_dir` under the same access controls and backups as the outcomes,
outside version control. `save()` keeps the permissions `archive.json` has, and
a new file gets your default permissions (the umask); paired summaries are
written readable by their owner only.

## Result cells

Applies to `ResultCell` and `AnalysisEnvelope`, including cells in a saved run.

**Writes**: schema 3

**Oldest readable**: schema 1

**Support window**: Schemas 1–3. A newer schema, or a result kind this release does not know, refuses the whole file with `results.cell.schema_unsupported`. A switchback envelope contrast (`switchback_unit_variance_envelope`) saved before it recorded `residual_side` refuses with `estimation.contrast.legacy_envelope`.

**Migration**: Schemas 1 and 2 are read in place. Recompute an envelope contrast that refuses from its source data.

## Moments cubes

`export_moments` writes these; `from_moments` reads them.

**Writes**: Fixed-horizon format 12, or 13 when CUPED evidence is needed; sequential format 10

**Oldest readable**: Fixed-horizon format 10; sequential format 9

**Support window**: Fixed-horizon formats 10–13 and sequential formats 9–10. Formats below 9 refuse with `moments.format.unsupported_legacy`; formats above 13 with `moments.format.unsupported_future`.

**Migration**: Re-export an older cube from its original data with `workflows.export_moments()`.

## Sequential checkpoints

**Writes**: version 2

**Oldest readable**: version 2

**Support window**: Version 2 only. Any other version refuses with `sequential.continuation.legacy`.

**Migration**: None. Keep the release that wrote the checkpoint, or start a new registered process by capturing without `previous=`.

## CUPED evidence in moments cubes

**Writes**: version 1

**Oldest readable**: version 1

**Support window**: Version 1 only. Any other version refuses with `moments.cuped_evidence.unsupported`.

**Migration**: None. Re-export the cube from its original data.

## Unit-day artifact context

**Writes**: format 2

**Oldest readable**: format 2

**Support window**: Format 2 only. Format 1 refuses with `artifact.format.unsupported`.

**Migration**: Republish from trusted definitions.

## Artifact relation digests

**Writes**: format 4 for warehouse publication

**Oldest readable**: format 1, subject to the warehouse verification route

**Support window**: Formats 1–4 are described by stored manifests. Format 4 has SQL verification on DuckDB, PostgreSQL, Snowflake and BigQuery; format 2 has DuckDB-only verification. Formats 1 and 3 refuse adoption where no verifier is available, with `query.session.warehouse_artifact.verification_unavailable`.

**Migration**: Republish from trusted definitions with warehouse-side integrity enabled. Never relabel a digest.

## Artifact extensions

**Writes**: Version 1 for general records; 2 for encouragement uptake; 3 for trigger populations; 5 for assignment identity rows

**Oldest readable**: version 1 for general records and assignment counts; version 2 for usable encouragement uptake; version 3 for trigger populations

**Support window**: Kind-specific versions, not interchangeable: general version 1; uptake 1–2 (version 1 cannot serve timestamp-bearing compliance); trigger 3; assignment counts 1, 4 and 5.

**Migration**: Republish from trusted definitions when newer evidence is required.

## Decision logs

**Writes**: schema 2 when a decision records its decision plan, otherwise schema 1

**Oldest readable**: schema 1

**Support window**: Schemas 1–2. A newer schema refuses when the log is opened, with `store.decision.log_corrupt`.

**Migration**: None needed.

## Decision plans

These versions apply to plans bound to saved runs and decision logs.

**Writes**: version 2 when the plan records a favorable side (a metric declares `preferred_direction="increase"` or `"decrease"`, or the plan is one-sided), otherwise version 1

**Oldest readable**: version 1

**Support window**: Versions 1–2. A version-1 plan records no favorable side, so a rejecting primary decided from it reads `decision.primary.direction_unspecified`. Any other version, and a version-2 plan read by an earlier release, makes the record unreadable: `store.run.corrupt` for a saved run, `store.decision.log_corrupt` for a decision log. A moments cube stores its plan without this version: a cube exported by an earlier release reads with no favorable side, and an earlier release refuses a plan that records one with `wire.payload.invalid`.

**Migration**: None needed. Run the experiment again to record its favorable sides.

## Offline definitions catalog

**Writes**: schema 2

**Oldest readable**: schema 2

**Support window**: Schema 2 for unchanged definitions; comment and whitespace edits do not count as changes. Schema 1, any other schema, or changed definitions refuse offline with `kernel.definitions.catalog_stale`.

**Migration**: Rebind the definitions with a connection to rebuild it. The catalog is a cache, not a portable format.


## When a saved run is unreadable

A saved run that this release cannot read also stops `open_run` without a
`run_id`, and `history`, from reading that store directory or warehouse schema:
the run's experiment cannot be read, so it cannot be skipped safely. Both
refuse with the run's own code, as opening it by its `run_id` does. Opening a
different run by its `run_id` still works.

Artifact relation digests and extension records carry their own versions; see
[Persisted formats](../api.md#persisted-formats) and
[Unit-day artifacts](artifacts-and-replay.md#canonical-unit-day-artifacts).
