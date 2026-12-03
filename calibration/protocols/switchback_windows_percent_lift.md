# Percent-lift coverage: per-cell results

Linked from `switchback_windows.md`. Run 2026-12-02 on the final code, 2,000 reps per cell, seeds as in the frozen grid (`k` in grid order; the extra cell is seed 45). Target θ = ΣY1/ΣY0 − 1 over the kept windows of each rep. The Fieller set is the per-window percent-lift interval.

Columns: `minority` = windows × min(p, 1−p) per analysed series (× N at unit grain). `bounded share` = bounded / admitted reps. `rel coverage` = share of bounded sets covering θ. `judged` = minority ≥ 40 and bounded share ≥ .05 (rule in `switchback_windows.md`). `MC SE` = √(c(1−c)/n_bounded).

The additive columns (Welch, normal, size, width, Lin) match the table in `switchback_windows.md` to four decimals.

| cell | minority | kept | Welch cov | normal cov | size | width | Lin avail | Lin cov | bounded share | rel coverage | unbounded share | judged | MC SE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| unit-n2-t48-p0.5-rho0 | 48 | 2 | .9495 | .9455 | .051 | 4.760 | 2000 | .9615 | 1.0000 | .9490 | 0.0000 | yes | .0049 |
| unit-n2-t48-p0.5-rho0.95 | 48 | 2 | .9550 | .9490 | .045 | 4.179 | 2000 | .9550 | 1.0000 | .9545 | 0.0000 | yes | .0047 |
| unit-n2-t48-p0.8-rho0 | 19.2 | 2 | .9370 | .9210 | .064 | 6.672 | 1994 | .9453 | 1.0000 | .9370 | 0.0000 | no | .0054 |
| unit-n2-t48-p0.8-rho0.95 | 19.2 | 2 | .9395 | .9260 | .061 | 6.276 | 1995 | .9424 | 1.0000 | .9395 | 0.0000 | no | .0053 |
| unit-n2-t96-p0.5-rho0 | 96 | 2 | .9515 | .9500 | .048 | 2.929 | 2000 | .9545 | 1.0000 | .9510 | 0.0000 | yes | .0048 |
| unit-n2-t96-p0.5-rho0.95 | 96 | 2 | .9500 | .9480 | .050 | 2.735 | 2000 | .9510 | 1.0000 | .9500 | 0.0000 | yes | .0049 |
| unit-n2-t96-p0.8-rho0 | 38.4 | 2 | .9540 | .9495 | .045 | 4.284 | 2000 | .9450 | 1.0000 | .9540 | 0.0000 | no | .0047 |
| unit-n2-t96-p0.8-rho0.95 | 38.4 | 2 | .9375 | .9300 | .063 | 4.351 | 2000 | .9555 | 1.0000 | .9385 | 0.0000 | no | .0054 |
| unit-n2-t336-p0.5-rho0 | 336 | 2 | .9405 | .9405 | .059 | 2.172 | 2000 | .9515 | 1.0000 | .9405 | 0.0000 | yes | .0053 |
| unit-n2-t336-p0.5-rho0.95 | 336 | 2 | .9465 | .9460 | .053 | 1.898 | 2000 | .9435 | 1.0000 | .9465 | 0.0000 | yes | .0050 |
| unit-n2-t336-p0.8-rho0 | 134.4 | 2 | .9455 | .9450 | .054 | 1.953 | 2000 | .9610 | 1.0000 | .9455 | 0.0000 | yes | .0051 |
| unit-n2-t336-p0.8-rho0.95 | 134.4 | 2 | .9585 | .9585 | .040 | 1.499 | 2000 | .9470 | 1.0000 | .9585 | 0.0000 | yes | .0045 |
| unit-n4-t48-p0.5-rho0 | 96 | 4 | .9425 | .9405 | .057 | 2.963 | 2000 | .9470 | 1.0000 | .9430 | 0.0000 | yes | .0052 |
| unit-n4-t48-p0.5-rho0.95 | 96 | 4 | .9430 | .9415 | .057 | 3.339 | 2000 | .9545 | 1.0000 | .9430 | 0.0000 | yes | .0052 |
| unit-n4-t48-p0.8-rho0 | 38.4 | 4 | .9475 | .9375 | .053 | 4.450 | 1986 | .9562 | 1.0000 | .9465 | 0.0000 | no | .0050 |
| unit-n4-t48-p0.8-rho0.95 | 38.4 | 4 | .9500 | .9430 | .050 | 4.351 | 1987 | .9356 | 1.0000 | .9500 | 0.0000 | no | .0049 |
| unit-n4-t96-p0.5-rho0 | 192 | 4 | .9425 | .9425 | .058 | 2.096 | 2000 | .9520 | 1.0000 | .9425 | 0.0000 | yes | .0052 |
| unit-n4-t96-p0.5-rho0.95 | 192 | 4 | .9495 | .9495 | .051 | 2.702 | 2000 | .9485 | 1.0000 | .9495 | 0.0000 | yes | .0049 |
| unit-n4-t96-p0.8-rho0 | 76.8 | 4 | .9500 | .9435 | .051 | 3.160 | 2000 | .9495 | 1.0000 | .9495 | 0.0000 | yes | .0049 |
| unit-n4-t96-p0.8-rho0.95 | 76.8 | 4 | .9435 | .9395 | .057 | 2.744 | 2000 | .9555 | 1.0000 | .9430 | 0.0000 | yes | .0052 |
| unit-n4-t336-p0.5-rho0 | 672 | 4 | .9545 | .9545 | .044 | 1.397 | 2000 | .9495 | 1.0000 | .9545 | 0.0000 | yes | .0047 |
| unit-n4-t336-p0.5-rho0.95 | 672 | 4 | .9525 | .9525 | .048 | 1.673 | 2000 | .9525 | 1.0000 | .9525 | 0.0000 | yes | .0048 |
| unit-n4-t336-p0.8-rho0 | 268.8 | 4 | .9545 | .9535 | .046 | 1.628 | 2000 | .9480 | 1.0000 | .9540 | 0.0000 | yes | .0047 |
| unit-n4-t336-p0.8-rho0.95 | 268.8 | 4 | .9560 | .9545 | .044 | 1.688 | 2000 | .9475 | 1.0000 | .9555 | 0.0000 | yes | .0046 |
| unit-n30-t48-p0.5-rho0 | 720 | 30 | .9445 | .9445 | .054 | 1.080 | 2000 | .9380 | 1.0000 | .9445 | 0.0000 | yes | .0051 |
| unit-n30-t48-p0.5-rho0.95 | 720 | 30 | .9415 | .9410 | .059 | 1.083 | 2000 | .9595 | 1.0000 | .9410 | 0.0000 | yes | .0053 |
| unit-n30-t48-p0.8-rho0 | 288 | 29.99 | .9460 | .9440 | .055 | 1.417 | 1907 | .9407 | 1.0000 | .9460 | 0.0000 | yes | .0051 |
| unit-n30-t48-p0.8-rho0.95 | 288 | 29.99 | .9535 | .9510 | .048 | 1.543 | 1909 | .9419 | 1.0000 | .9535 | 0.0000 | yes | .0047 |
| unit-n30-t96-p0.5-rho0 | 1440 | 30 | .9530 | .9525 | .048 | 0.891 | 2000 | .9515 | 1.0000 | .9525 | 0.0000 | yes | .0048 |
| unit-n30-t96-p0.5-rho0.95 | 1440 | 30 | .9570 | .9570 | .044 | 0.822 | 2000 | .9540 | 1.0000 | .9570 | 0.0000 | yes | .0045 |
| unit-n30-t96-p0.8-rho0 | 576 | 30 | .9510 | .9510 | .049 | 1.081 | 2000 | .9465 | 1.0000 | .9510 | 0.0000 | yes | .0048 |
| unit-n30-t96-p0.8-rho0.95 | 576 | 30 | .9460 | .9445 | .055 | 1.145 | 2000 | .9485 | 1.0000 | .9460 | 0.0000 | yes | .0051 |
| unit-n30-t336-p0.5-rho0 | 5040 | 30 | .9495 | .9495 | .051 | 0.501 | 2000 | .9425 | 1.0000 | .9495 | 0.0000 | yes | .0049 |
| unit-n30-t336-p0.5-rho0.95 | 5040 | 30 | .9470 | .9470 | .051 | 0.461 | 2000 | .9425 | 1.0000 | .9465 | 0.0000 | yes | .0050 |
| unit-n30-t336-p0.8-rho0 | 2016 | 30 | .9475 | .9475 | .052 | 0.569 | 2000 | .9435 | 1.0000 | .9475 | 0.0000 | yes | .0050 |
| unit-n30-t336-p0.8-rho0.95 | 2016 | 30 | .9445 | .9445 | .056 | 0.582 | 2000 | .9485 | 1.0000 | .9445 | 0.0000 | yes | .0051 |
| shared-t48-p0.5-rho0 | 24 | 1 | .9545 | .9485 | .044 | 5.062 | 2000 | .9525 | 1.0000 | .9555 | 0.0000 | no | .0046 |
| shared-t48-p0.5-rho0.95 | 24 | 1 | .9520 | .9450 | .049 | 5.766 | 2000 | .9585 | 1.0000 | .9515 | 0.0000 | no | .0048 |
| shared-t48-p0.8-rho0 | 9.6 | 1 | .9269 | .9109 | .074 | 7.520 | 1996 | .9319 | 1.0000 | .9269 | 0.0000 | no | .0058 |
| shared-t48-p0.8-rho0.95 | 9.6 | 1 | .9375 | .9230 | .063 | 6.069 | 1993 | .9242 | 1.0000 | .9375 | 0.0000 | no | .0054 |
| shared-t336-p0.5-rho0 | 168 | 1 | .9460 | .9445 | .054 | 2.660 | 2000 | .9520 | 1.0000 | .9460 | 0.0000 | yes | .0051 |
| shared-t336-p0.5-rho0.95 | 168 | 1 | .9585 | .9575 | .042 | 2.566 | 2000 | .9515 | 1.0000 | .9585 | 0.0000 | yes | .0045 |
| shared-t336-p0.8-rho0 | 67.2 | 1 | .9525 | .9500 | .048 | 3.177 | 2000 | .9590 | 1.0000 | .9525 | 0.0000 | yes | .0048 |
| shared-t336-p0.8-rho0.95 | 67.2 | 1 | .9520 | .9485 | .048 | 3.499 | 2000 | .9520 | 1.0000 | .9520 | 0.0000 | yes | .0048 |
| unit-n20-t14-p0.8-rho0 (extra, diagnostic) | 56 | 16.03 | .9575 | .9425 | .044 | 1.614 | 11 | .9091 | 1.0000 | .9580 | 0.0000 | diagnostic, outside rule | .0045 |

## Verdict

PASS. 34 grid cells are judged. All 34 have `coverage_relative` ≥ .93, in the range .9405–.9585.

The weakest judged cell is unit N = 2, T = 336, p = .5, ρ = 0, at `coverage_relative` = .9405 with Monte Carlo SE .0053 (n_bounded = 2,000); it sits 1.4 SE above .93.

Every admitted rep's Fieller set is bounded in every cell (`bounded share` = 1.0000), so the judged set and the Fieller coverage use all admitted reps. Across all 45 records, every relative reason other than `kept` is zero except `insufficient_replicates`, which is at most .001 of reps. The extra cell is outside the rule and is not counted.

The additive columns reproduce the table in `switchback_windows.md` exactly, so the percent-lift run did not change the Welch results.
