# Capture overlap evidence from DuckDB

Use `increment.query.overlap.capture_overlap_warehouse` when the roster, first decisions, deliveries, and finalized outcomes for two independent experiments are already in DuckDB. The result contains counts and per-cell outcome summaries. It does not contain unit keys or event records.

## Bind the source tables

Use four native tables in the same local, file-backed DuckDB catalog, on one Ibis connection. Pass catalog- and schema-qualified relations, for example `connection.table("roster", database=("experiments", "main"))`. Use persisted columns with exact, case-sensitive string comparisons and timezone-aware timestamps. Views, prepared SQL, Ibis expressions over tables, in-memory databases, generated columns, defaults on the input columns, custom collations, remote sources, and other database engines are not qualified for this operation.

Pass your `OverlapPlan`, a producer-supplied `OverlapCapture`, and the four tables to `increment.query.overlap.bind_overlap_warehouse`. That function keeps the plan and coverage declarations, but writes the source IDs, versions, and generation ID from the actual tables:

- Each source ID identifies the resolved local database path and the catalog, schema, and table names recorded by DuckDB. Changing only the ASCII case of a table reference does not change its identity. The receipt contains a hash, not the path.
- Each version hashes the declared columns of that study's rows. A change to a row, or to the number of copies of a row, changes the version. Reordering rows does not. Outcome values are encoded as doubles and timestamps as UTC instants.
- The generation identifies the four source ID and version pairs together.

Use the returned receipt as `capture` and pass the same four qualified tables to `capture_overlap_warehouse`. The warehouse checks that the receipt still matches while counting invalid records and computing the assignment cells in one SQL statement. If any feed has changed, capture refuses with `overlap.capture.invalid` (`role="snapshot"`, `reason="unbound_generation"`). Rebind only if the new contents still match your declared coverage and cutoff. A matching receipt cannot establish that the producer included every eligible unit, that events were logged when they happened, or that the archived randomization law was followed.

Delivery summaries count only events in the fixed outcome window: at or after its start and strictly before its end. Capture still rejects events before the start or after the declared cutoff.

A delivery on a registered target must agree with the recorded first decision,
even if the event names a different experiment. Capture keeps contradictory
events in the delivery diagnostics without changing the assigned groups.

## Work done by the warehouse

Binding and capture both scan the study inputs. DuckDB hashes each projected
row, sorts hashes within 4,096 possible buckets, and hashes those bucket
summaries in order. Only the four final feed digests leave the database.
Capture also checks key uniqueness and joins the roster with each first
decision. It counts delivery events per unit before joining assignments.

For complete additive outcomes, DuckDB groups exact integer first and second
powers by the value's binary exponent. Binary outcomes use exact event counts.
No source rows, unit identifiers or lists of outcomes leave the database.

Transfer is bounded by one summary row, ten delivery groups, four count rows
per metric, and at most 8,184 exponent-bin rows per continuous metric:
`1 + 10 + 4*M + 8184*M_continuous`. This replaces the earlier four-cell-row
transfer bound. Actual bin counts depend on occupied exponents, not enrollment
at fixed outcome support; wider value ranges can require more bins. The saved
evidence still has only four cells per metric. On a data validation failure,
only the proof summary leaves DuckDB, with no delivery, count or bin rows.

For a registered comparison of `k` experiments, the joint moment reduction
transfers at most `1 + 2**k * M + 2046 * 2**k * M_continuous` aggregate rows.
The retained cell count is `2**k` per metric; the same exact integer bins and
validation guards apply.

New captures write format 2, retaining an exact first residual sum and
once-rounded centered variation. This preserves small signed means without
rounding each cell mean before a contrast. Variation outside the supported
floating-point range still refuses with `overlap.numeric.range`.

A saved format-1 receipt retains its original precision and digest. Reading
it does not recalculate its numbers. For corrected results, recapture from
the original tables with the same plan and cutoff; do not relabel old evidence
as format 2.
