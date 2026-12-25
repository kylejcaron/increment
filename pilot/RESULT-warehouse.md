# Slice 2 result: the warehouse path

**Question.** Does the pilot's result carry over to the warehouse path?

**Answer: yes, for the scope built.** Reducing a per-unit table inside the warehouse, and building that table from an exposure log and event tables, took 524 new source lines against a threshold of 5,000. It gives the same numbers as today's package and is 10 to 20 times faster. The requirements are in [SPEC-warehouse.md](SPEC-warehouse.md).

## Same 43 reference cases, same machine, in-process DuckDB

| | Today's package (`increment`) | Pilot (`incr`) |
|---|---|---|
| Source lines for this path | 37,705 loaded in `query` and `semantics` (155,642 loaded in all, 225 modules) | 524 new (1,551 in all, 9 modules) |
| Statements executed on the cases | 21,575 (5,310 in `query` and `semantics`) | 511 (278 in the two files this slice touches) |
| Public names | not counted | 4 new, 27 in all |
| What a user writes first | a directory of YAML definitions and a catalog file | about twelve lines of Python |
| SQL statements per analysis | not measured | 1; no table is created |
| 20,000 units, 100,000 events, 4 metrics | 0.59 s | 0.056 s |
| 200,000 units, 1,000,000 events, 4 metrics | 1.90 s | 0.092 s |
| Reference cases | see below | 43 of 43 |

New tests and adapter code are 521 lines; the case generator is 493 lines of plain Python that imports neither package, nor Ibis, nor DuckDB. The whole pilot suite is now 293 tests in under 5 seconds.

**The two packages agree.** At 200,000 units the lifts match to 1e-11 on all four metrics, including the covariate-adjusted one. On the cases, every count and mean today's package can supply matches wherever it was compared.

**Today's package on the 43 cases.** Its public API has no per-unit values, so unit building is compared through enrolled counts, conflicting units, and per-arm counts and means.

| Cases | Outcome |
|---|---|
| 6 | Agrees outright |
| 30 | Agrees after a choice in the adapter: in 23 its `run()` refuses inputs this small, so its exported moments are read instead; 3 need it told to leave out units seen in two arms, which it otherwise refuses; 1 drops a ratio whose parts have different windows, which it refuses; in 3 any refusal counts as a match |
| 3 | Nothing substantive compared (the adapter does not map the breakdown column) |
| 2 | Differs by a stated departure: it also censors by the latest loaded date, and it reports raw arm means with a covariate |
| 2 | Differs otherwise: it does not treat NaN or infinite amounts as missing, and fails later with advice to rescale |

## What review found

The first version had a defect today's package does not have. Time-zone-aware timestamp columns were shifted when the database session used a zone with daylight saving: 54 of 300 random inputs were wrong under a Los Angeles session, silently. Every case was dated in January, so none saw it; a reviewer's random comparison against an independent rule did. It is fixed (0 of 350 wrong in each of five session zones across the year) and two cases now cover summer and winter dates.

The same review found three more gaps, all fixed: one shared centring point lost precision when segments differed in scale by four or more orders of magnitude; passing a column object instead of its name raised a raw error; tables on two connections could silently read the wrong one. A second pass found one case that could not fail and one regression; both are fixed, and the case now fails when its bug is planted.

## What this slice leaves out

For the same tasks today's package also has: YAML definitions and their validation; inferring how far each event type is loaded; skip and zero policies for null values; snapshots of the tables before reading; declared filters, joins and dimension tables; triggers, clusters, retention bands and four more aggregations; daily and as-of views; saved artifacts; and test suites that run on BigQuery, Snowflake and Postgres. The slice shows this path can be small. It does not show those features are free.

## Known limits

- Only DuckDB was executed. The time-zone conversion compiles for BigQuery and Snowflake but is unverified there, and on Postgres it probably depends on the session zone.
- `observed_through`, the last fully loaded day, must be declared; declaring a later day scores unfinished windows as complete.
- A unit's values were checked one by one only for `incr`. Today's package was checked per arm through the adapter.
- With an in-memory table on one side, Ibis registers it on the connection before the one statement runs.
- The conventions kept from today's package (an event at the exposure instant does not count; windows are calendar days) and the public names are choices for the pilot, not settled product decisions.
