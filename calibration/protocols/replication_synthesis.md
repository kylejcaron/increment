# Replication synthesis qualification protocol

Freeze this design before generating qualification outcomes. The data are simulated; coverage here does not establish a guarantee for other outcome laws, study selection, sample sizes, or a particular new market.

## Primary checks

- Independent settings with true effects `Normal(0, tau²)`. Cover the population mean zero with the exchangeable interval and a separate independent true effect with the prediction interval. At `tau=0`, also cover the shared effect with the common-effect interval and record its null rejection frequency.
- Cross `K=2,3,5,10,30`, `tau / typical SE=0,.25,1,3`, and standard-error multipliers `balanced`, `.25`, `4`, `.1` on the first study only. All other study multipliers are one.
- Known sampling variances: independent Normal errors with typical SE one. Native additive: both arms have `n=200` or `1000`, typical SD one and arm means `10` and `10 + theta`. Draw sample means and sample variances from their independent exact Normal and chi-square laws. Native log ratio: both arms have `n=200` or `1000`, positive lognormal observations with arm means `10` and `10*exp(theta)` and common typical CV `.25`. Use `log SD=sqrt(log1p(CV²))`, sample normalized observations explicitly, and scale the arm means. Multipliers act on SD or CV, not on the realized SE. Typical design SE is `sqrt(2/n)` for an additive estimate and `.25*sqrt(2/n)` for a log ratio.
- Compute the raw differences or log mean ratios and their native SEs jointly. For the relative scale use the native positive-mean and log delta-method SE `< .5` rules. Verify independent, hand-enumerated native runs against the batched equations and interval kernels before the campaign. Use the equal-experiment mean, the `t` interval with the native SE floor, and the Q-profile prediction with lower chi-square tail `.025` and outer one-sided Normal tail `.0125` without choosing a model from observed Q.

## Sampling, stopping and acceptance

Use NumPy `Generator(PCG64(SeedSequence([2026111903, family_index, pattern_index])))` in grid order. Use independent draws for each replicate, study, arm and new latent effect; share standardized arrays across the nested K and tau regimes within one family/pattern. Use fixed 20,000 replicates per cell, in batches of 64. Do not rerun to pass.

For each of 900 primary coverage checks use the exact one-sided binomial lower bound at tail `.05 / 900`. Withhold an entire native `(scale, interval component)` class if any of its checks or matched known-variance reference checks has lower bound below `.94` at nominal `.95`. Count unavailable/nonfinite intervals as failures, not exclusions. Report counts, conditional and unconditional coverage, lower bounds, mean bias, empirical population SD of estimates and average fitted interval scale, mean/median/95th percentile widths, and number of unavailability or unexpected numeric errors per regime. Use `null` when no valid width exists. No qualification requirement on conventional comparators or stress cases.

## Comparators and stress

For K≥3 compare against DL/ordinary HKSJ mean intervals and conventional `t_(K-2)` plug-in prediction intervals. Include the independently reproducible small-K PM/mKH counterexample with `K=3,SE=(.1,1,1),tau=1`, and an R/metafor REML/mKH comparison on a fixed subset (first 64 draws of K=3, tau/SE=1, strongest precision imbalance, known sampling variance). R is not a runtime dependency. Comparison is not a test of model selection.

Separate stress panels at K=10, typical arm size 200, tau/SE=1, seed indices 5–9: skewed additive using centered variance-one lognormal noise of log SD 1.5; 4:1 allocation using additive Normal outcomes; precision associated with the latent effect (multiply SD by `exp(theta / (4*typical SE))`); standardized Student-t with 3 df latent effects; near-zero log-ratio denominator using independent normals with baseline `.1`, unit SD, and treatment truth `.1*exp(theta)`. Record tails, refusals and interval behavior, never use them to widen a qualified class.

## Resource and provenance

A 64×30×1000 raw array uses 15.36 MB. Sharing standard draws across nested K/tau limits the primary native lognormal samples to 5.76 billion unit outcomes. Run one integrated qualification job. Record Python, NumPy and SciPy versions and persist the complete cell evidence before enabling public intervals. The primary report and this protocol are independent of release decisions.
