# Percent-lift coverage: per-cell results

Linked from `switchback_windows.md`. Run 2026-12-03 on the final code, 2,000 reps per cell, seeds as in the frozen grid (`k` in grid order; the extra cell is seed 45). Target θ = ΣY1/ΣY0 − 1 over the kept windows of each rep. The Fieller set is the per-window percent-lift interval.

Columns: `minority` = windows × min(p, 1−p) per analysed series (× N at unit grain). `kept` = mean kept units per rep. `bounded share` = bounded / admitted reps. `rel coverage` = share of bounded sets covering θ. `judged` = minority ≥ 40 and bounded share ≥ .05 (rule in `switchback_windows.md`). `MC SE` = √(c(1−c)/n_bounded), with n_bounded the Welch-available reps (every admitted rep is bounded). `size` = rejections / Welch-available reps. The Welch-available count is 2,000 in every cell except shared T = 48, p = .8: 1,998 at ρ = 0 (size .0741 = 148/1998) and 1,999 at ρ = .95 (size .0630 over 1,999). The `Lin avail` column is a different count and does not set these denominators.

The additive columns (Welch, normal, size, width, Lin) match the table in `switchback_windows.md` to four decimals.

Note, 2026-12-23: `Lin avail` and `Lin cov` of the unit-grain cells were replaced from a rerun with the same seeds, because the forecast-adjusted estimator now shares one forecast slope per arm across series. No percent-lift value changed.

| cell | minority | kept | Welch cov | normal cov | size | width | Lin avail | Lin cov | bounded share | rel coverage | unbounded share | judged | MC SE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| unit-n2-t48-p0.5-rho0 | 48 | 2 | .9495 | .9455 | .0510 | 4.760 | 2000 | .9590 | 1.0000 | .9490 | 0.0000 | yes | .0049 |
| unit-n2-t48-p0.5-rho0.95 | 48 | 2 | .9550 | .9490 | .0450 | 4.179 | 2000 | .9585 | 1.0000 | .9545 | 0.0000 | yes | .0047 |
| unit-n2-t48-p0.8-rho0 | 19.2 | 2 | .9370 | .9210 | .0640 | 6.672 | 2000 | .9435 | 1.0000 | .9370 | 0.0000 | no | .0054 |
| unit-n2-t48-p0.8-rho0.95 | 19.2 | 2 | .9395 | .9260 | .0610 | 6.276 | 2000 | .9460 | 1.0000 | .9395 | 0.0000 | no | .0053 |
| unit-n2-t96-p0.5-rho0 | 96 | 2 | .9515 | .9500 | .0480 | 2.929 | 2000 | .9530 | 1.0000 | .9510 | 0.0000 | yes | .0048 |
| unit-n2-t96-p0.5-rho0.95 | 96 | 2 | .9500 | .9480 | .0500 | 2.735 | 2000 | .9550 | 1.0000 | .9500 | 0.0000 | yes | .0049 |
| unit-n2-t96-p0.8-rho0 | 38.4 | 2 | .9540 | .9495 | .0455 | 4.284 | 2000 | .9490 | 1.0000 | .9540 | 0.0000 | no | .0047 |
| unit-n2-t96-p0.8-rho0.95 | 38.4 | 2 | .9375 | .9300 | .0630 | 4.351 | 2000 | .9505 | 1.0000 | .9385 | 0.0000 | no | .0054 |
| unit-n2-t336-p0.5-rho0 | 336 | 2 | .9405 | .9405 | .0595 | 2.172 | 2000 | .9500 | 1.0000 | .9405 | 0.0000 | yes | .0053 |
| unit-n2-t336-p0.5-rho0.95 | 336 | 2 | .9465 | .9460 | .0535 | 1.898 | 2000 | .9435 | 1.0000 | .9465 | 0.0000 | yes | .0050 |
| unit-n2-t336-p0.8-rho0 | 134.4 | 2 | .9455 | .9450 | .0545 | 1.953 | 2000 | .9585 | 1.0000 | .9455 | 0.0000 | yes | .0051 |
| unit-n2-t336-p0.8-rho0.95 | 134.4 | 2 | .9585 | .9585 | .0400 | 1.499 | 2000 | .9475 | 1.0000 | .9585 | 0.0000 | yes | .0045 |
| unit-n4-t48-p0.5-rho0 | 96 | 4 | .9425 | .9405 | .0565 | 2.963 | 2000 | .9445 | 1.0000 | .9430 | 0.0000 | yes | .0052 |
| unit-n4-t48-p0.5-rho0.95 | 96 | 4 | .9430 | .9415 | .0565 | 3.339 | 2000 | .9540 | 1.0000 | .9430 | 0.0000 | yes | .0052 |
| unit-n4-t48-p0.8-rho0 | 38.4 | 4 | .9475 | .9375 | .0530 | 4.450 | 2000 | .9610 | 1.0000 | .9465 | 0.0000 | no | .0050 |
| unit-n4-t48-p0.8-rho0.95 | 38.4 | 4 | .9500 | .9430 | .0500 | 4.351 | 2000 | .9425 | 1.0000 | .9500 | 0.0000 | no | .0049 |
| unit-n4-t96-p0.5-rho0 | 192 | 4 | .9425 | .9425 | .0580 | 2.096 | 2000 | .9555 | 1.0000 | .9425 | 0.0000 | yes | .0052 |
| unit-n4-t96-p0.5-rho0.95 | 192 | 4 | .9495 | .9495 | .0505 | 2.702 | 2000 | .9515 | 1.0000 | .9495 | 0.0000 | yes | .0049 |
| unit-n4-t96-p0.8-rho0 | 76.8 | 4 | .9500 | .9435 | .0510 | 3.160 | 2000 | .9550 | 1.0000 | .9495 | 0.0000 | yes | .0049 |
| unit-n4-t96-p0.8-rho0.95 | 76.8 | 4 | .9435 | .9395 | .0565 | 2.744 | 2000 | .9525 | 1.0000 | .9430 | 0.0000 | yes | .0052 |
| unit-n4-t336-p0.5-rho0 | 672 | 4 | .9545 | .9545 | .0440 | 1.397 | 2000 | .9505 | 1.0000 | .9545 | 0.0000 | yes | .0047 |
| unit-n4-t336-p0.5-rho0.95 | 672 | 4 | .9525 | .9525 | .0480 | 1.673 | 2000 | .9555 | 1.0000 | .9525 | 0.0000 | yes | .0048 |
| unit-n4-t336-p0.8-rho0 | 268.8 | 4 | .9545 | .9535 | .0465 | 1.628 | 2000 | .9475 | 1.0000 | .9540 | 0.0000 | yes | .0047 |
| unit-n4-t336-p0.8-rho0.95 | 268.8 | 4 | .9560 | .9545 | .0445 | 1.688 | 2000 | .9490 | 1.0000 | .9555 | 0.0000 | yes | .0046 |
| unit-n30-t48-p0.5-rho0 | 720 | 30 | .9445 | .9445 | .0545 | 1.080 | 2000 | .9400 | 1.0000 | .9445 | 0.0000 | yes | .0051 |
| unit-n30-t48-p0.5-rho0.95 | 720 | 30 | .9415 | .9410 | .0585 | 1.083 | 2000 | .9535 | 1.0000 | .9410 | 0.0000 | yes | .0053 |
| unit-n30-t48-p0.8-rho0 | 288 | 29.99 | .9460 | .9440 | .0550 | 1.417 | 2000 | .9505 | 1.0000 | .9460 | 0.0000 | yes | .0051 |
| unit-n30-t48-p0.8-rho0.95 | 288 | 29.99 | .9535 | .9510 | .0475 | 1.543 | 2000 | .9545 | 1.0000 | .9535 | 0.0000 | yes | .0047 |
| unit-n30-t96-p0.5-rho0 | 1440 | 30 | .9530 | .9525 | .0475 | 0.891 | 2000 | .9500 | 1.0000 | .9525 | 0.0000 | yes | .0048 |
| unit-n30-t96-p0.5-rho0.95 | 1440 | 30 | .9570 | .9570 | .0440 | 0.822 | 2000 | .9540 | 1.0000 | .9570 | 0.0000 | yes | .0045 |
| unit-n30-t96-p0.8-rho0 | 576 | 30 | .9510 | .9510 | .0485 | 1.081 | 2000 | .9540 | 1.0000 | .9510 | 0.0000 | yes | .0048 |
| unit-n30-t96-p0.8-rho0.95 | 576 | 30 | .9460 | .9445 | .0550 | 1.145 | 2000 | .9500 | 1.0000 | .9460 | 0.0000 | yes | .0051 |
| unit-n30-t336-p0.5-rho0 | 5040 | 30 | .9495 | .9495 | .0510 | 0.501 | 2000 | .9420 | 1.0000 | .9495 | 0.0000 | yes | .0049 |
| unit-n30-t336-p0.5-rho0.95 | 5040 | 30 | .9470 | .9470 | .0510 | 0.461 | 2000 | .9465 | 1.0000 | .9465 | 0.0000 | yes | .0050 |
| unit-n30-t336-p0.8-rho0 | 2016 | 30 | .9475 | .9475 | .0525 | 0.569 | 2000 | .9430 | 1.0000 | .9475 | 0.0000 | yes | .0050 |
| unit-n30-t336-p0.8-rho0.95 | 2016 | 30 | .9445 | .9445 | .0555 | 0.582 | 2000 | .9470 | 1.0000 | .9445 | 0.0000 | yes | .0051 |
| shared-t48-p0.5-rho0 | 24 | 1 | .9545 | .9485 | .0445 | 5.062 | 2000 | .9525 | 1.0000 | .9555 | 0.0000 | no | .0046 |
| shared-t48-p0.5-rho0.95 | 24 | 1 | .9520 | .9450 | .0485 | 5.766 | 2000 | .9585 | 1.0000 | .9515 | 0.0000 | no | .0048 |
| shared-t48-p0.8-rho0 | 9.6 | 1 | .9269 | .9109 | .0741 | 7.520 | 1996 | .9319 | 1.0000 | .9269 | 0.0000 | no | .0058 |
| shared-t48-p0.8-rho0.95 | 9.6 | 1 | .9375 | .9230 | .0630 | 6.069 | 1993 | .9242 | 1.0000 | .9375 | 0.0000 | no | .0054 |
| shared-t336-p0.5-rho0 | 168 | 1 | .9460 | .9445 | .0540 | 2.660 | 2000 | .9520 | 1.0000 | .9460 | 0.0000 | yes | .0051 |
| shared-t336-p0.5-rho0.95 | 168 | 1 | .9585 | .9575 | .0420 | 2.566 | 2000 | .9515 | 1.0000 | .9585 | 0.0000 | yes | .0045 |
| shared-t336-p0.8-rho0 | 67.2 | 1 | .9525 | .9500 | .0480 | 3.177 | 2000 | .9590 | 1.0000 | .9525 | 0.0000 | yes | .0048 |
| shared-t336-p0.8-rho0.95 | 67.2 | 1 | .9520 | .9485 | .0480 | 3.499 | 2000 | .9520 | 1.0000 | .9520 | 0.0000 | yes | .0048 |
| unit-n20-t14-p0.8-rho0 (extra, diagnostic) | 56 | 16.03 | .9575 | .9425 | .0440 | 1.614 | 2000 | .9580 | 1.0000 | .9580 | 0.0000 | diagnostic, outside rule | .0045 |

## Non-kept relative reasons

Every relative reason other than `kept` is zero in every cell except `insufficient_replicates`, which appears in two cells only:

- shared-t48-p0.8-rho0: 2 of 2,000 reps (.0010).
- shared-t48-p0.8-rho0.95: 1 of 2,000 reps (.0005).

Those are the reps with no kept series. Every admitted rep's Fieller set is bounded in every cell (`bounded share` = 1.0000), so the unbounded path is not exercised by the campaign.

## Verdict

PASS. 34 grid cells are judged. All 34 have `coverage_relative` ≥ .93, in the range .9405–.9585.

The weakest judged cell is unit N = 2, T = 336, p = .5, ρ = 0, at `coverage_relative` = .9405 with Monte Carlo SE .0053 (n_bounded = 2,000). It sits 2.0 SE above .93 (.0105 / .0053).

Flagged, outside the rule: shared T = 48, p = .8, ρ = 0 has `coverage_relative` = .9269, below .93. It is not judged, because its minority count is 9.6, below the rule's 40. The rule was fixed before the run, so the cell is reported as the documented under-coverage in `switchback_windows.md` (Findings), not gated. Its Monte Carlo SE is .0058, so it is about 0.5 SE below .93. Its ρ = .95 twin is .9375, also outside the rule (minority 9.6) and above .93.

The additive columns reproduce the table in `switchback_windows.md` exactly, so the percent-lift run did not change the Welch results.
