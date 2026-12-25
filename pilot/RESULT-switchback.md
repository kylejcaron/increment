# Slice 3 result: switchback analysis, written fresh on the core

**Question.** Written fresh from the method on the small core, how small is switchback analysis, does it give today's results, and what has to be left out?

**Answer: about a quarter of the size, with today's results on every comparison made.** Both lines fixed before the work are met: every compared call matches, and the new source is 3,433 lines against a line of 4,000. What is not carried is listed below; none of it is a law, a metric kind or a number. The requirements are in [SPEC-switchback.md](SPEC-switchback.md) and the method in [switchback-method.md](switchback-method.md).

## The same feature, four ways

| | Source lines | Results |
|---|---|---|
| Today's package | 12,224 in 17 files | the reference |
| Slimmed in place, nothing visible changed | 6% fewer | same |
| Copied unchanged onto the core | 15,304 | same at every seam replayed |
| Written fresh on the core | 3,433 in 9 files | same, as checked below |

Lines flatter the fresh version: it has 43% of today's statements (2,026 against 4,730) in 28% of its lines. No existing core file changed.

## How it was checked

| Check | Size | Differences from today's package |
|---|---|---|
| The 86 reference calls, through the public calls | 35,437 fields: every result number, count, label, reason, refusal, diagnostic field and drawn schedule | 0 |
| Directed cases for behaviours the reference never reaches, and which of two faults is reported first | 53 and 4 | 0 |
| Random panels, kept in the suite / run once | 20 / 3,000 | 0 |
| The reviewer's own random panels and draws | 15,000 and 1,500 | 0; every float identical |
| Defects planted by the reviewer, one at a time | 69 | the kept tests catch 57 |

An independent review found no wrong estimate and 15 other gaps, seven of them important: a one-sided level of one half or more was accepted and gave an inverted interval; today's reliability warnings were missing; four kinds of bad input were accepted; some helpers were copies of today's code; the tests could not see ten visible defects. All 15 are fixed and re-checked by the same reviewer.

Twelve planted defects still pass the kept tests. Four are rounding directions inside the tolerance and two have no effect found. The other six would show only in rare cases: a lift interval of exactly [1.0, 1.0] that today withholds, when two units have treated exactly twice control; a changed draw on cycles of 66 periods or more; bounds off by up to 4e-7 at three million degrees of freedom; an allocation share off by 1e-13 accepted; a refusal that cannot be pickled when a function is passed as a declaration; and which arm a zero-denominator reason names.

## Against the lines fixed beforehand

| Line | Outcome |
|---|---|
| Every compared call matches | Yes, 86 of 86 |
| New source at most 4,000 lines | Yes, 3,433 |
| Not reached only by copying today's function bodies | Yes. Two one-line helpers are identical to today's, and about ten functions follow it closely because the procedure fixes the steps: the draw's word framing, exact rounding, the t quantile, the search for accepted counts, the weak-denominator and finiteness tests, the Satterthwaite formula. The method note now states each procedure, and the reviewer rewrote them from the note alone with no difference. |
| Every law and metric kind in scope carried | Yes |

## What a user would notice

| | Today | Fresh |
|---|---|---|
| Public names for switchbacks | spread over five modules | 18 in `incr.switchback` |
| Columns of a result row | 98 | 12 by default, 56 in full |
| Refusal codes seen on the reference calls | 25 | 26, in four classes, each naming the field and the way forward |
| Statements executed for the 86 calls | 21,356 in 223 files | 2,007 in 18 files |
| One analysis, 1,440 rows | 0.078 s | 0.019 s |
| One analysis, 60,000 rows | 0.72 s | 0.70 s |
| One analysis, 1,000,000 rows | 10.9 s | 12.6 s |

## Not carried

- **Options that exist today only to be refused for switchbacks** cannot be written at all: quantile and retention metrics, winsorization, priors, sensitivity methods, multi-covariate CUPED, and plan options for false-discovery rates, view multiplicity and always-valid inference. That is 21 sub-cases of the reference.
- **`metrics` given as bare column names** or as a list of mappings. A metric is an `incr` metric or a name-to-kind mapping.
- **Conveniences of the declarations:** copying and dumping methods, JSON, `Randomized.allocation_scheme`, and a provenance class (a mapping is taken instead).
- **Calendar step text other than plain ISO durations:** `1:00:00`, `01:00:00`, `1 day`, `P1M`, `P1Y`, `PT1,5H` and `+PT1H` are read today and refused here. The other way, four start texts are refused today and read here: the basic form without separators, an hour with no minutes, a week date, and `T24:00`. Every text both accept reads to the same value.
- **The count and first key of an unobserved metric** on the row; the reason and arm are there.
- **Intervals at a level below about 1e-154 with two replicates**, where today returns a huge interval and the new code refuses or reports a numeric range.
- Out of scope from the start: planning and sizing, the warehouse source, saved files and rendering, health checks and the assignment-integrity columns, verdict objects, and the other views of a result.

## Carried from today although it looks like a defect

Today's results were the target, so these were reproduced, not fixed. The method note lists each with evidence.

- With two replicates, the reason a lift is withheld depends on float rounding.
- One unit is refused only when an unadjusted metric is declared.
- A text column is accepted as a plain mean, but not as any other metric kind and not on a calendar.
- Rows unavailable for schedule reasons report that the response was unobserved.
- The p-value is computed by two routes, and the column appears only when some row uses the second.
- A one-sided plan shows a two-sided interval on some row kinds and one bound on others.
- Several bad inputs raise plain Python errors today; three of those sub-cases are left free.

One difference goes the other way: for 32-bit float events on a calendar, today's package is off by up to 3e-8 and the new code is exact.

## Open, minor

The second review pass and the automatic commit reviews found fourteen further small things. Eleven are fixed and have directed cases: a huge step and a huge step count are refused; a `Result` can be hashed; a reference given as a mapping is accepted as today; an envelope that uses up the level, or is declared for another number of cycles, is refused where today refuses it, so `diagnose` refuses what `analyze` refuses; the warnings' facts (which arm, how many windows, how many units) are compared; the frame and dictionary views are compared on every column. Three remain:

- The calendar texts listed under "Not carried".
- `diagnose` answers where only an interval, not an estimate, is too large to hold; `analyze` refuses there, and so does today's package before any diagnostic. No saved, directed or random case reaches it, and the tests print any that does.
- `diagnose` now computes the estimates to learn whether they refuse, then discards them. It is slower than it needs to be; not timed.

Whether the kept tests now catch the two planted defects the reviewer singled out was not rerun with the reviewer's own scripts.

## Scorecard

The programme's limits (`REBUILD.md`), applied to this unit after the fact.

| Goal | Measured | Limit | Met |
|---|---|---|---|
| Rapid tests | 6.9 s for 164 tests on one core | 5 s | no |
| Lean tests | 1,563 test lines against 3,433 source lines | at most the source | yes |
| Tests stand alone | 77 of 164 need today's package | none among the lasting tests | no |
| Easy API | 18 public names, 18 keywords on `analyze` | follows `pilot/API.md` | not yet: it copies today's call |
| Few primitives | 14 public classes; 12 default columns; 26 codes | 12 columns; 30 codes | yes |
| Decoupled | imports from other units: none | none | yes |
| Fast | 0.019 s at 1,440 rows; 12.6 s at a million | 2 s at a million | no |
| Small | 3,433 lines, 2,026 statements against 12,224 and 4,730 | 4,000 lines | yes |

The three misses each have a step: the API page (keywords and names), freezing the comparison (seconds, and tests that stand alone), and bringing the numbers to the standard (speed at a million rows).

## What it shows, and what it does not

- **Most of today's size here is not the method.** By the note's accounting, about 1,800 lines are containers that re-check themselves on every construction, 570 are result packaging, 400 merge partitions that one in-memory panel does not need, and the calculation itself is about three times longer than the method requires because each law has its own reducer and container.
- **The method fits on paper.** The note is 594 lines and was proven before any package code existed, by recomputing 354 saved rows by hand to the last bit.
- **The core did not grow, but it was barely used.** The new code takes the core's errors and metric constructors and keeps its own plan, row and result types. The next feature would want some of those shared, and that has not been tried.
- **Exact arithmetic was required and affordable.** Floats change one reference result from 3.07 to 3.87. With plain exact loops the new code is four times faster on small panels and, at a million rows, between 20% faster and 40% slower depending on the panel.
- **Not shown:** planning, which is 5,955 further switchback lines; any other feature; inputs outside what the tests and the reviewer tried; another machine or SciPy version, on which the last digits can move; and whether today's results are themselves right.

## How it was made

One lane wrote the method note and proved it. One lane built the comparison without reading the note or the implementation and proved it on a stand-in built on today's package. Two lanes wrote the code from the note; the note's author wrote the calculation half. One review, one fix round, one re-check. The lines for reading the result were recorded in the tracker before the lanes ran, but were committed together with the code.
