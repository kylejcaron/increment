# Historical effect sampling qualification protocol

This campaign checks a Normal working likelihood for a noisy experimental estimate with a reported standard error. It does not qualify a fitted prior or replace a chronological holdout on real experiments.

## Fixed design

- Independently assigned units, equal arm counts of 200 or 1,000, fixed terminal readouts, untransformed mean outcomes. Simulated true contrasts are −0.10, 0 and +0.10 on each of the two effect scales.
- Additive differences: independent Gaussian arms with SD 1 and expectations 10 and `10 + effect`. Draw their means and variances using the exact independent Normal and chi-square laws.
- Log ratios: independent lognormal arms with CV 0.25 and expectations 10 and `10 * exp(effect)`. Draw the units, then compute the mean and sample variance of each arm. Scaling the treatment to change the true ratio shifts its log estimate without changing the reported log SE. Apply the same positive-mean, positive variance and log-SE cutoff checks as native log-ratio capture.
- Use the existing native sampling pair generator at multiplier 1. The small hand-enumerated terminal-capture comparison for `first_stage` must pass before measuring either profile. No interval composition or latent prior is used in this campaign.
- Use PCG64 seeded independently by `SeedSequence([2026112007, scale_index, size_index, effect_index])`, with zero-based indices in the order above (additive, then log ratio). Run exactly 20,000 attempts per cell in batches of 64. Do not rerun to pass.

## Qualification

For each cell, count both tails of `(estimate - truth) / reported_SE` strictly beyond `±1.6448536269514722`. Compare the exact outward-rounded two-sided binomial intervals, each at noncoverage `0.05 / 24`, with the allowed interval `[0.04, 0.06]`. These simultaneous intervals bound both checks in all 12 cells; a profile passes only if both intervals in every cell for that scale and size lie entirely in the allowed interval and no attempt is unavailable. A refusal or nonfinite value is unavailable, never dropped. Record attempted and unavailable counts, both tail counts and bounds, and all profile outcomes. Pin the protocol and simulator hashes, seed, numerical versions and immutable output report.

This qualification is limited to the specified design points and data-generating laws. Equal counts or a successful integrity check on an actual experiment do not establish the outcome law. No extrapolation to other sample sizes, unequal arms, adjusted outcomes, other CVs, or simultaneous multi-arm inference. Profile evidence is necessary but not sufficient to use a learned prior.
