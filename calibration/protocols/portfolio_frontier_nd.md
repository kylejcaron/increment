# Three-objective Pareto forecast calibration

This campaign checks conditional probabilities under the joint normal model. It does not estimate an effect prior for a real experiment, validate a treatment decision, or establish calibration for other population covariances or outcome distributions. The original two-objective campaign is separate.

## Eligible forecasts

The capture and request must use the same three objectives, with one alternative, no guardrail, an explicit normal approximation declaration, and exactly 1,000 observed and planned units per arm. The covariance of the estimated effects, after applying the requested directions, must have strictly positive variances. Its correlation matrix must have smallest eigenvalue at least 0.10 and be within 0.10 entrywise of one of the following anchors under simultaneous axis permutation:

| Anchor | Correlations for the three pairs |
|---|---|
| Independent | 0, 0, 0 |
| Positive | 0.8, 0.8, 0.8 |
| Mixed | −0.6, 0, 0.3 |

A fitted covariance near an anchor does not identify the population covariance. The campaign uses exactly those three Gaussian population anchors, not all distributions or correlation matrices allowed by the gate.

## Experiments and scoring

The three unit outcomes have unit population variances and the anchor correlations in the reported directions. The alternative's true effects are independent zero-mean normals with standard deviation ten times the population contrast standard error. That prior defines the simulation only. Sample arm means and their independent Bartlett Wishart scatters reproduce the sufficient statistics of paired Gaussian units. Capture order and directions are changed before assembling contrasts so the production forecast must restore reporting order. The pilot and validation both use the native contrast calculation and the production forecast input gate and kernel. Out-of-profile experiments are counted but not scored. The event truth comes from the generated effects, not from any forecast draw.

The pilot attempts 1,536 experiments per anchor. Its quintile boundaries coalesce ties and never put a boundary at one. The least frequent bin per attempt sets the validation budget for that anchor, targeting a half-width of 0.0375 with a 10% frequency buffer and a cap of 200,000 attempts. Freeze all bins, budgets, distinct seeds and implementation hashes before drawing validation experiments. Validation does not set or change the design.

With `M` frozen stochastic bins, the mean of `truth − forecast` in each nonempty validation bin of size `n` has a simultaneous band with half-width `sqrt(2 * log(2*M/0.05) / n)`. Every band must lie within `[−0.05, 0.05]`; empty bins fail. Feasibility is deterministic and must agree with both the forecast and truth on all scored experiments. All three anchors must pass before the new receipt can authorize three-objective probabilities.

## Run and retain the campaign

Run these commands from the repository root after reviewing the forecast and the campaign code. For the worker processes, set the BLAS thread limits before importing NumPy to avoid competing thread pools.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
uv run --no-sync python -m calibration.portfolio_frontier_nd witness
uv run --no-sync python -m calibration.portfolio_frontier_nd freeze \
  --output calibration/protocols/portfolio_frontier_nd_frozen.json
uv run --no-sync python -m calibration.portfolio_frontier_nd validate \
  --frozen calibration/protocols/portfolio_frontier_nd_frozen.json \
  --output calibration/protocols/portfolio_frontier_nd_validation.json
uv run --no-sync python -m calibration.portfolio_frontier_nd pack \
  --frozen calibration/protocols/portfolio_frontier_nd_frozen.json \
  --validation calibration/protocols/portfolio_frontier_nd_validation.json \
  --output increment/portfolio/_frontier_calibration_nd.json
```

The arithmetic witness compares the forecast to analytic normal-orthant probabilities and a four-objective bound. Keep both full campaign records. They show attempted and matched experiments, the frozen family and seeds, and the validation residuals and disposition for every event and bin. The compact record binds both full records and the production sources; repeat `pack` with `--check` to verify it. If the campaign does not pass, keep its unqualified disposition without publishing probabilities. Without a current receipt, no three-objective probability is reported. Measured effects and frontier membership do not depend on the campaign outcome.
