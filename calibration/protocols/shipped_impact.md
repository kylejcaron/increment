# Shipped impact: ten-minute check of the total's range

Commit this protocol before generating any coverage outcome.

The shipped total of a program is `sum_i units_i * theta_i` over its launched tests. Its
range is the central 95% range of that sum under the two-group model fitted to every test
of the program, `ProgramEffects.weighted_total`, with each test weighted by its units and
tests not launched weighted zero. This check measures how often that range holds the true
total. It is sized to finish in about ten minutes on five cores. The data are simulated;
it is no guarantee for other effects, sizes, launch rules or stopping rules.

## Programs

- Effects, stopping and standard errors as in `program_track_record_check.md`:
  `sparse_positive` at spread 1 and 3, `skewed_lognormal` at 1 and 3, `normal` at 1,
  `symmetric_sparse` at 1 and effects drawn from the model, monitored tests stopping only
  on a win; and `sparse_positive` at spread 10 stopping on either crossing. Full-length
  standard errors are log-uniform over a factor of 10; five equally spaced looks.
- 10% and 30% of tests monitored.
- K = 500, 30 and 10 tests.
- A significant win is a final estimate above 1.96 standard errors. Two launch rules:
  every significant win, and each significant win independently with chance .7.
- Each test reaches units log-uniform over a factor of 100. The target is the sum of units
  times true effect over the launched tests.
- A program that launches nothing has no total; it is counted apart, not as a miss.

Every combination is a cell with its own programs: 150 per cell drawn from the model and
40 per other cell, 96 cells in all.

## Recorded per cell

Programs with and without a launch; mean number launched; coverage of the true total by
the range; mean of `(total - truth) / half-width`; the same two for the plain sum
`sum_i units_i * y_i` with range `+/- 1.96 sqrt(sum_i units_i^2 se_i^2)`; the share of
ranges that include zero.

## Pass rule

At each K, the four cells drawn from the model (two monitored shares, two launch rules)
are pooled over programs that launched something. The check passes when the exact
two-sided 95% (Clopper-Pearson) interval on the pooled coverage lies above .90 at every K.
Every other cell is measured. A cell covering under .75 is listed in the report and goes
to the owner with its own warning. A failed check keeps the range out of shipped impact
until the owner has seen its cells.

## What so few programs can show

A pooled model set holds about 600 programs at K = 30 and 500, fewer at K = 10, where more
programs launch nothing. A range covering .95 passes almost surely; one covering .92
passes about a third of the time and one covering .91 about one time in ten. The check
finds a range that is too narrow when effects follow the model; it does not separate .93
from .95.

A measured cell holds 40 programs, so its coverage has a standard error near .05. A cell
truly covering .85 reads under .75 about 3% of the time, one covering .80 about 16% of the
time; across 84 measured cells a few such readings are expected by chance. Only a cell far
below .75 is clear evidence by itself.

## Known risk

The total over launched tests is a weighted average of the model's posterior over a
subset. The two-group model's average of a whole set was unreliable when effects were
skewed and test sizes differed (`program_track_record.md`), and launched tests are chosen
for their high estimates. The skewed and sparse cells at K = 500 measure that risk here;
their coverage and bias are reported as measured, whatever they are.

Seed `2026122320`; the timing run uses `2026122321`, draws a tenth of each cell's
programs and prints only wall time.
