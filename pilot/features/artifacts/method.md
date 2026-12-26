# Artifacts: what replaces them

Today `increment.artifacts` publishes an experiment's unit-by-day data as a hashed copy in the warehouse and analyses from it later. The new package has no such call, no saved format of its own and no digest. A pinned copy is an ordinary table that the user writes; a copy without people is a saved `Summary`. This was decided after an independent opinion (`ArtifactOpinion`), and it is the owner's to overrule.

No number depends on this note. The numbers of a copy are those of `features/warehouse_reader/method.md`.

## 1. The two routes

```python
units = exposures.units(keep=["country", "store_id"])        # a lazy Ibis table, a row per enrolled unit
con.create_table("checkout_units_2025_03_01", units)         # or units.to_parquet("checkout_units.parquet")
incr.analyze(con.table("checkout_units_2025_03_01"), spec, arm="variant")

incr.summarize(exposures, spec.replace(by="country", trend="cumulative")).save("checkout.summary")
incr.analyze(incr.load("checkout.summary"), spec.replace(by="country", trend="cumulative"))
```

- **A table of units** has the unit, arm, exposure, `exposed_day`, a column per measure and the kept columns of the log. It serves whole windows: segments, clusters, covariates, quantiles, own statistics and looks.
- **A summary** has sums by arm, segment and day, and no unit. It serves the readings it was made for, by day too.

## 2. Rules of a copy

- **`keep=`** names columns of the log that a later `by=`, `cluster=` or `covariate=` needs. A unit has the value of its first row in the enrolment window, as a direct analysis gives it. Refused: a column the log lacks (`unknown_column`), and the name of the unit, arm, exposure, `exposed_day` or a measure (`conflicting_option`).
- **Open windows.** A measure is null for a unit whose window is not over. The metric needs `missing="skip"`; without it the copy is refused (`missing_values`), never read as zeros. A copy saved after `end` plus the longest window has no such nulls.
- **What a direct analysis refuses is not copied.** One short query first looks for units with two arms or none (unless `conflicting="skip"`) and for nulls no rule explains, and refuses in the same words. Both would be invisible in the copy.
- **A unit whose rows name two clusters** is refused directly; the copy has only its first cluster.
- **An encouragement** gives its design: `units(design=spec.design)`. Uptake then counts from the instant of exposure and in days of 24 hours, as the reader note §2.7 has it; any other measure starts after that instant, and after a trigger. The rows say who took up in time, so the design that reads them goes without `uptake_days=`, which is refused there. The columns of the log a design names, such as its cluster, are kept too. **Without `design=` nothing is refused and the uptake is another number**: 0.241 for 0.517 in `ask.triggered_encouragement`.
- **A trigger.** The copy holds the triggered units. Its `sample_ratio` tests their arms, where a direct analysis says `allocation_not_checked`, so the decision can differ; the rows do not.
- **Looks.** One copy per look, taken when the look is, without the units whose windows are open: `table.drop_null([...])`, with `unit=` and `exposed=`, then `previous=`.

## 3. Today's calls, each with its route and what is lost

| Today | Route | Lost |
|---|---|---|
| `publish_unit_day_artifact(experiment, reader, store)` | `units(keep=)` and `con.create_table` or `to_parquet`; `summarize(...).save` | one call that copies everything; all measures from one moment is kept |
| extension requests (`breakout_dimension`, `factor_dimension`, `cluster_identity`, `cuped_preperiod`) | `keep=`, and measures with `pre_days=` | nothing; what was not kept cannot be asked, as today |
| `encouragement_uptake` | an `occurred` measure, and `units(design=)` | nothing |
| `trigger_population`, `trigger_measure_stats` | one copy with `trigger=` and one without | both populations in one copy |
| `assignment_counts`, `assignment_rows` | the copy's rows; the result's `sample_ratio` | counts of units left out as conflicting; the daily assignment history |
| `site_volume` | `incr.sitewide.impact` on the events, then `result.save` | site volume from a copy |
| `from_unit_day_artifact(store, ref, expected_context=)` | `incr.analyze(con.table(...), spec, arm=)` | the check that the definitions are those of the copy |
| `artifact_context`, `UnitDayArtifactRef`, the manifest | a dated name, which the result's `source` repeats; `spec.save` | one record that ties data, definitions and cutoff together |
| `digest.*`, relation digests | none | noticing an edited copy; the warehouse's grants prevent it instead |
| `WarehouseArtifactStore`, `refresh_of`, generations | a table per day | a list of generations under one name |
| `drop_generation`, `abandon_generation`, tombstones | `con.drop_table` | the receipt, and refusing a dropped copy by name |
| `SourceSnapshotEvidence`, certifications per feed | `observed_through=` | a proof per feed; the last day differing by feed |
| views by day | a summary with `trend=` | days of single units; new day questions of an old copy |
| looks at several days from one copy | a copy per look | going back to an earlier day |
| `workflows.materialize` | none: every analysis is one statement | reuse within a session |
| `export_moments` | `incr.summarize` | today's wire format |
| artifacts already published | finish on the old release, or save again from the events | reading them |

## 4. The proof

`core/code/warehouse/art.py` takes the saved calls of `artifacts_old`, writes the same events and definitions, saves a copy by the route, analyses it, and compares with the numbers saved from today's artifact. Nothing is published. Each table of units was read as a warehouse table and as Parquet.

| Kind of view | Saved calls | Route |
|---|---|---|
| whole window: means, ratios, conversions, retention | `adopt.plain`, `metric.*` (22), `edge.*` (13) | units |
| segments; with a covariate | `ask.breakout`, `ask.cuped_breakout` | units |
| covariates; clusters; an observational comparison | `adopt.cuped`, `adopt.cluster`, `adopt.observational` | units |
| triggered units | `ask.triggered` | units |
| an encouragement, with clusters, an uptake window or a trigger | `adopt.encouragement`, `adopt.encouragement_cluster`, `adopt.encouragement_window`, `ask.triggered_encouragement` | units |
| by day, cumulative, completed, and each arm's values | `ask.daily`, `ask.asof`, `ask.daily_values`, `ask.asof_values`, `ask.triggered_daily`, `ask.triggered_asof`, `directed.day_view_options` | summary |
| looks | `state.sequential.{ratio,cuped,conversion,always_valid,triggered,several_metrics}` | a copy per look |

**Result.** 61 saved calls are served in 108 readings: 821 rows and 11,131 values, and the 18 looks. Equal values agree to 1.3e-11, looks to 4e-15. What differs is what the reader note §6 lists: counts and averages shown where today has null (286 values), the difference shown on a day without a lift (40), the error of uptake and of the effect on takers (38), no placeholder row for a day on which an arm has nobody (45), no counts there (8), one arm's value that is not positive.

Served by neither: `adopt.mixed` (two rules for gaps in one adjustment), `metric.mean_winsorized_percentile` (a cap taken from the compared data), a day's effect of an encouragement (`ask.encouragement_daily_itt`), views by days since exposure, and views of chosen days (filter the rows). The first three are refusals of the core or the reader, not of the copy.

The lasting test is `test_a_saved_table_of_units_gives_what_the_events_give` in `core/pilot/tests/test_warehouse.py`.
