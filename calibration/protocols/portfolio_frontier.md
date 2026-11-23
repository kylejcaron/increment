# Joint frontier calibration

The simulation asks how often feasible and nondominated options occur under a specified model. It does not identify a posterior probability of shipping a real treatment or guarantee calibration for another outcome distribution.

## Experimental model

Each experiment has a control and one or two alternative arms, with two paired Gaussian outcomes. Each alternative has 200 or 1,000 independent units; the control has the same count or four times that count. The within-arm covariance has unit variances and correlation −0.8, 0, or 0.8. The true effects are independent zero-centered normals with standard deviation ten times the typical (population) contrast standard error. Compare no bound, a zero bound, and a bound one typical standard error above the status quo. The bound uses the first outcome; the second is equivalent by exchange of coordinates in this design.

For Gaussian units the arm sample mean and centered scatter are independent. Drawing the mean and the two-dimensional Bartlett Wishart factor is exactly sampling those summaries, not conditioning on a fixed standard error. The native paired contrast calculation assembles the means and covariance, including the shared control. The 100,000-draw production forecast consumes those estimates. The truth indicator compares the independently generated true effects, not the forecast draws. The heavy-tail stress draws actual paired Student-t units and does not qualify any profile.

## Freeze and score

The pilot sets quintile boundaries, coalescing ties; an exact endpoint of one never opens an empty upper bin. Each validation budget targets a simultaneous half-width of 0.0375 using the least frequent pilot bin, a 10% frequency buffer, and a fixed cap of 200,000. Freeze boundaries, budgets, distinct pilot/validation seeds and implementation hashes before validation. Never reuse the validation stream to choose or revise the model.

For each stochastic event and frozen bin, the score is the mean of `truth - forecast`. With `M` frozen bins and `n` validation experiments in that bin, the simultaneous band has radius `sqrt(2 * log(2*M/0.05) / n)`. The full band must fit in `[-0.05, 0.05]`. Empty bins fail qualification. Test deterministic events for agreement with both the forecast and the truth. One failed event withholds its design profile; all three correlation cases must pass before the production report admits that shape.

```sh
uv run python -m calibration.portfolio_frontier freeze --output frozen.json
uv run python -m calibration.portfolio_frontier validate --frozen frozen.json --output validated.json
uv run python -m calibration.portfolio_frontier stress --output heavy-tails.json
uv run python -m calibration.portfolio_frontier_receipt frozen.json validated.json compact.json
```

Keep the full frozen and validation records. To compare them with a shipped
disposition, pass `--check` and give
`increment/portfolio/_frontier_calibration.json` as the last path. Validation
cannot be carried over after changing its numerical method. The retained
Gaussian campaign supplies arm means and scatters directly; it never calls
the raw-row reducer. The check recognizes the exact source revision that
changed only that reducer and leaves the original campaign records intact.
The heavy-tail stress did use raw rows; its archived results are not a
qualification.

## Retained results

The frozen campaign scored 11,638,905 independent experiments across 72
profiles and 818 stochastic bins. Thirty-nine profiles passed. Across the
24 shapes that group the three correlations, 11 qualified. Of 61 failing
bins, 58 were too small for the band to fit even at zero residual; three
had bands outside the target despite sufficient bin size. No deterministic
event disagreed with the truth or forecast. The positive one-SE-bound
shapes did not qualify.

- [Frozen pilot and trial budgets](portfolio_frontier_frozen.json)
- [Independent validation results](portfolio_frontier_validation.json)
- [Unqualified heavy-tail stress](portfolio_frontier_heavy_tails.json)
