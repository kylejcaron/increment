# Switchback multiple arms: admission table

Generated from `switchback_multiple_arms.summary.json` by `calibration/switchback_multiple_arms_summary.py`. The definitions are in `switchback_multiple_arms.md` (Admission and gate).

## Admitted frontier (216 groups)

Each group is (schedule, grain, alternative, level key). The frontier is the set of minimal admitted (units, cycles) cells. `Unbounded` is whether the group's anchor cell (60 units, 112 cycles) passed. A shared_block group whose anchor passed reads `yes, units ≤ 40`: its units stop at the Milestone 2 cap.

| Schedule | Grain | Alternative | Level key | Frontier (units, cycles) | Unbounded |
|---|---|---|---|---|---|
| K6_A2_B2_C2 | unit_cycle | two-sided | 0.01 | (40, 14) | yes |
| K6_A2_B2_C2 | unit_cycle | two-sided | 0.01/2 | (4, 14) | yes |
| K6_A2_B2_C2 | unit_cycle | two-sided | 0.01/4 | (4, 56) | yes |
| K6_A2_B2_C2 | unit_cycle | two-sided | 0.01/6 | (4, 14) | yes |
| K6_A2_B2_C2 | unit_cycle | two-sided | 0.05 | (4, 14) | yes |
| K6_A2_B2_C2 | unit_cycle | two-sided | 0.05/2 | (4, 14) | yes |
| K6_A2_B2_C2 | unit_cycle | two-sided | 0.05/4 | (4, 14) | yes |
| K6_A2_B2_C2 | unit_cycle | two-sided | 0.05/6 | (4, 14) | yes |
| K6_A2_B2_C2 | unit_cycle | two-sided | 0.10 | (4, 14) | yes |
| K6_A2_B2_C2 | unit_cycle | two-sided | 0.10/2 | (4, 14) | yes |
| K6_A2_B2_C2 | unit_cycle | two-sided | 0.10/4 | (4, 14) | yes |
| K6_A2_B2_C2 | unit_cycle | two-sided | 0.10/6 | (4, 14) | yes |
| K6_A2_B2_C2 | unit_cycle | greater | 0.01 | (4, 14) | yes |
| K6_A2_B2_C2 | unit_cycle | greater | 0.01/2 | (4, 14) | yes |
| K6_A2_B2_C2 | unit_cycle | greater | 0.01/4 | (4, 28); (10, 14) | yes |
| K6_A2_B2_C2 | unit_cycle | greater | 0.01/6 | (4, 28); (10, 14) | yes |
| K6_A2_B2_C2 | unit_cycle | greater | 0.05 | (4, 14) | yes |
| K6_A2_B2_C2 | unit_cycle | greater | 0.05/2 | (4, 56); (40, 14) | yes |
| K6_A2_B2_C2 | unit_cycle | greater | 0.05/4 | (4, 14) | yes |
| K6_A2_B2_C2 | unit_cycle | greater | 0.05/6 | (4, 14) | yes |
| K6_A2_B2_C2 | unit_cycle | greater | 0.10 | (4, 28); (40, 14) | yes |
| K6_A2_B2_C2 | unit_cycle | greater | 0.10/2 | (4, 14) | yes |
| K6_A2_B2_C2 | unit_cycle | greater | 0.10/4 | (4, 56); (40, 14) | yes |
| K6_A2_B2_C2 | unit_cycle | greater | 0.10/6 | (4, 14) | yes |
| K6_A2_B2_C2 | unit_cycle | less | 0.01 | (4, 14) | yes |
| K6_A2_B2_C2 | unit_cycle | less | 0.01/2 | (4, 14) | yes |
| K6_A2_B2_C2 | unit_cycle | less | 0.01/4 | (4, 14) | yes |
| K6_A2_B2_C2 | unit_cycle | less | 0.01/6 | (4, 14) | yes |
| K6_A2_B2_C2 | unit_cycle | less | 0.05 | (40, 14) | yes |
| K6_A2_B2_C2 | unit_cycle | less | 0.05/2 | (40, 14) | yes |
| K6_A2_B2_C2 | unit_cycle | less | 0.05/4 | (4, 14) | yes |
| K6_A2_B2_C2 | unit_cycle | less | 0.05/6 | (4, 14) | yes |
| K6_A2_B2_C2 | unit_cycle | less | 0.10 | (40, 14) | yes |
| K6_A2_B2_C2 | unit_cycle | less | 0.10/2 | (40, 14) | yes |
| K6_A2_B2_C2 | unit_cycle | less | 0.10/4 | (40, 14) | yes |
| K6_A2_B2_C2 | unit_cycle | less | 0.10/6 | (4, 14) | yes |
| K6_A2_B2_C2 | shared_block | two-sided | 0.01 | (4, 14) | yes, units ≤ 40 |
| K6_A2_B2_C2 | shared_block | two-sided | 0.01/2 | (4, 14) | yes, units ≤ 40 |
| K6_A2_B2_C2 | shared_block | two-sided | 0.01/4 | (4, 56); (40, 14) | yes, units ≤ 40 |
| K6_A2_B2_C2 | shared_block | two-sided | 0.01/6 | (4, 14) | yes, units ≤ 40 |
| K6_A2_B2_C2 | shared_block | two-sided | 0.05 | (4, 28); (10, 14) | yes, units ≤ 40 |
| K6_A2_B2_C2 | shared_block | two-sided | 0.05/2 | (4, 28); (10, 14) | yes, units ≤ 40 |
| K6_A2_B2_C2 | shared_block | two-sided | 0.05/4 | (4, 14) | yes, units ≤ 40 |
| K6_A2_B2_C2 | shared_block | two-sided | 0.05/6 | (4, 14) | yes, units ≤ 40 |
| K6_A2_B2_C2 | shared_block | two-sided | 0.10 | (4, 14) | yes, units ≤ 40 |
| K6_A2_B2_C2 | shared_block | two-sided | 0.10/2 | (4, 28); (10, 14) | yes, units ≤ 40 |
| K6_A2_B2_C2 | shared_block | two-sided | 0.10/4 | (4, 28); (10, 14) | yes, units ≤ 40 |
| K6_A2_B2_C2 | shared_block | two-sided | 0.10/6 | (4, 14) | yes, units ≤ 40 |
| K6_A2_B2_C2 | shared_block | greater | 0.01 | (4, 14) | yes, units ≤ 40 |
| K6_A2_B2_C2 | shared_block | greater | 0.01/2 | (4, 14) | yes, units ≤ 40 |
| K6_A2_B2_C2 | shared_block | greater | 0.01/4 | (4, 56) | yes, units ≤ 40 |
| K6_A2_B2_C2 | shared_block | greater | 0.01/6 | (4, 14) | yes, units ≤ 40 |
| K6_A2_B2_C2 | shared_block | greater | 0.05 | (4, 56); (10, 14) | yes, units ≤ 40 |
| K6_A2_B2_C2 | shared_block | greater | 0.05/2 | (4, 14) | yes, units ≤ 40 |
| K6_A2_B2_C2 | shared_block | greater | 0.05/4 | (4, 14) | yes, units ≤ 40 |
| K6_A2_B2_C2 | shared_block | greater | 0.05/6 | (4, 14) | yes, units ≤ 40 |
| K6_A2_B2_C2 | shared_block | greater | 0.10 | (4, 56); (10, 28) | yes, units ≤ 40 |
| K6_A2_B2_C2 | shared_block | greater | 0.10/2 | (4, 56); (10, 14) | yes, units ≤ 40 |
| K6_A2_B2_C2 | shared_block | greater | 0.10/4 | (4, 14) | yes, units ≤ 40 |
| K6_A2_B2_C2 | shared_block | greater | 0.10/6 | (4, 14) | yes, units ≤ 40 |
| K6_A2_B2_C2 | shared_block | less | 0.01 | (4, 14) | no |
| K6_A2_B2_C2 | shared_block | less | 0.01/2 | (4, 14) | yes, units ≤ 40 |
| K6_A2_B2_C2 | shared_block | less | 0.01/4 | (4, 14) | yes, units ≤ 40 |
| K6_A2_B2_C2 | shared_block | less | 0.01/6 | (4, 14) | yes, units ≤ 40 |
| K6_A2_B2_C2 | shared_block | less | 0.05 | (4, 14) | yes, units ≤ 40 |
| K6_A2_B2_C2 | shared_block | less | 0.05/2 | (10, 14) | yes, units ≤ 40 |
| K6_A2_B2_C2 | shared_block | less | 0.05/4 | (4, 14) | yes, units ≤ 40 |
| K6_A2_B2_C2 | shared_block | less | 0.05/6 | (4, 14) | no |
| K6_A2_B2_C2 | shared_block | less | 0.10 | (4, 14) | yes, units ≤ 40 |
| K6_A2_B2_C2 | shared_block | less | 0.10/2 | (4, 14) | yes, units ≤ 40 |
| K6_A2_B2_C2 | shared_block | less | 0.10/4 | (10, 14) | yes, units ≤ 40 |
| K6_A2_B2_C2 | shared_block | less | 0.10/6 | (10, 14) | yes, units ≤ 40 |
| K4_A2_B1_C1 | unit_cycle | two-sided | 0.01 | (4, 14) | yes |
| K4_A2_B1_C1 | unit_cycle | two-sided | 0.01/2 | (4, 56); (40, 14) | yes |
| K4_A2_B1_C1 | unit_cycle | two-sided | 0.01/4 | (10, 56); (40, 14) | yes |
| K4_A2_B1_C1 | unit_cycle | two-sided | 0.01/6 | (4, 14) | yes |
| K4_A2_B1_C1 | unit_cycle | two-sided | 0.05 | (4, 14) | yes |
| K4_A2_B1_C1 | unit_cycle | two-sided | 0.05/2 | (4, 14) | yes |
| K4_A2_B1_C1 | unit_cycle | two-sided | 0.05/4 | (4, 14) | yes |
| K4_A2_B1_C1 | unit_cycle | two-sided | 0.05/6 | (4, 14) | yes |
| K4_A2_B1_C1 | unit_cycle | two-sided | 0.10 | (4, 14) | yes |
| K4_A2_B1_C1 | unit_cycle | two-sided | 0.10/2 | (4, 14) | yes |
| K4_A2_B1_C1 | unit_cycle | two-sided | 0.10/4 | (4, 14) | yes |
| K4_A2_B1_C1 | unit_cycle | two-sided | 0.10/6 | (4, 14) | yes |
| K4_A2_B1_C1 | unit_cycle | greater | 0.01 | (4, 14) | yes |
| K4_A2_B1_C1 | unit_cycle | greater | 0.01/2 | (4, 14) | yes |
| K4_A2_B1_C1 | unit_cycle | greater | 0.01/4 | (4, 14) | yes |
| K4_A2_B1_C1 | unit_cycle | greater | 0.01/6 | (4, 14) | yes |
| K4_A2_B1_C1 | unit_cycle | greater | 0.05 | (4, 14) | yes |
| K4_A2_B1_C1 | unit_cycle | greater | 0.05/2 | (4, 14) | yes |
| K4_A2_B1_C1 | unit_cycle | greater | 0.05/4 | (4, 14) | yes |
| K4_A2_B1_C1 | unit_cycle | greater | 0.05/6 | (4, 14) | yes |
| K4_A2_B1_C1 | unit_cycle | greater | 0.10 | (4, 14) | yes |
| K4_A2_B1_C1 | unit_cycle | greater | 0.10/2 | (4, 14) | yes |
| K4_A2_B1_C1 | unit_cycle | greater | 0.10/4 | (4, 14) | yes |
| K4_A2_B1_C1 | unit_cycle | greater | 0.10/6 | (4, 14) | no |
| K4_A2_B1_C1 | unit_cycle | less | 0.01 | (4, 14) | yes |
| K4_A2_B1_C1 | unit_cycle | less | 0.01/2 | (4, 14) | no |
| K4_A2_B1_C1 | unit_cycle | less | 0.01/4 | (4, 14) | yes |
| K4_A2_B1_C1 | unit_cycle | less | 0.01/6 | (4, 14) | yes |
| K4_A2_B1_C1 | unit_cycle | less | 0.05 | (4, 28); (40, 14) | yes |
| K4_A2_B1_C1 | unit_cycle | less | 0.05/2 | (4, 14) | no |
| K4_A2_B1_C1 | unit_cycle | less | 0.05/4 | (4, 14) | yes |
| K4_A2_B1_C1 | unit_cycle | less | 0.05/6 | (4, 14) | no |
| K4_A2_B1_C1 | unit_cycle | less | 0.10 | (4, 14) | yes |
| K4_A2_B1_C1 | unit_cycle | less | 0.10/2 | (4, 28); (40, 14) | yes |
| K4_A2_B1_C1 | unit_cycle | less | 0.10/4 | (4, 14) | no |
| K4_A2_B1_C1 | unit_cycle | less | 0.10/6 | (4, 14) | yes |
| K4_A2_B1_C1 | shared_block | two-sided | 0.01 | (4, 56) | yes, units ≤ 40 |
| K4_A2_B1_C1 | shared_block | two-sided | 0.01/2 | (4, 56) | yes, units ≤ 40 |
| K4_A2_B1_C1 | shared_block | two-sided | 0.01/4 | (4, 56) | yes, units ≤ 40 |
| K4_A2_B1_C1 | shared_block | two-sided | 0.01/6 | (4, 56) | yes, units ≤ 40 |
| K4_A2_B1_C1 | shared_block | two-sided | 0.05 | (4, 56) | yes, units ≤ 40 |
| K4_A2_B1_C1 | shared_block | two-sided | 0.05/2 | (4, 56) | yes, units ≤ 40 |
| K4_A2_B1_C1 | shared_block | two-sided | 0.05/4 | (4, 56) | yes, units ≤ 40 |
| K4_A2_B1_C1 | shared_block | two-sided | 0.05/6 | (40, 56) | yes, units ≤ 40 |
| K4_A2_B1_C1 | shared_block | two-sided | 0.10 | (4, 56) | yes, units ≤ 40 |
| K4_A2_B1_C1 | shared_block | two-sided | 0.10/2 | (4, 56) | yes, units ≤ 40 |
| K4_A2_B1_C1 | shared_block | two-sided | 0.10/4 | (4, 56) | yes, units ≤ 40 |
| K4_A2_B1_C1 | shared_block | two-sided | 0.10/6 | (4, 56) | yes, units ≤ 40 |
| K4_A2_B1_C1 | shared_block | greater | 0.01 | (4, 14) | yes, units ≤ 40 |
| K4_A2_B1_C1 | shared_block | greater | 0.01/2 | (4, 14) | yes, units ≤ 40 |
| K4_A2_B1_C1 | shared_block | greater | 0.01/4 | (4, 14) | yes, units ≤ 40 |
| K4_A2_B1_C1 | shared_block | greater | 0.01/6 | (4, 14) | yes, units ≤ 40 |
| K4_A2_B1_C1 | shared_block | greater | 0.05 | (4, 14) | yes, units ≤ 40 |
| K4_A2_B1_C1 | shared_block | greater | 0.05/2 | (4, 14) | yes, units ≤ 40 |
| K4_A2_B1_C1 | shared_block | greater | 0.05/4 | (4, 14) | yes, units ≤ 40 |
| K4_A2_B1_C1 | shared_block | greater | 0.05/6 | (4, 14) | yes, units ≤ 40 |
| K4_A2_B1_C1 | shared_block | greater | 0.10 | (4, 14) | no |
| K4_A2_B1_C1 | shared_block | greater | 0.10/2 | (4, 14) | yes, units ≤ 40 |
| K4_A2_B1_C1 | shared_block | greater | 0.10/4 | (4, 14) | yes, units ≤ 40 |
| K4_A2_B1_C1 | shared_block | greater | 0.10/6 | (4, 14) | yes, units ≤ 40 |
| K4_A2_B1_C1 | shared_block | less | 0.01 | (4, 14) | yes, units ≤ 40 |
| K4_A2_B1_C1 | shared_block | less | 0.01/2 | (4, 56) | yes, units ≤ 40 |
| K4_A2_B1_C1 | shared_block | less | 0.01/4 | (4, 56) | yes, units ≤ 40 |
| K4_A2_B1_C1 | shared_block | less | 0.01/6 | (4, 14) | yes, units ≤ 40 |
| K4_A2_B1_C1 | shared_block | less | 0.05 | (4, 28); (10, 14) | yes, units ≤ 40 |
| K4_A2_B1_C1 | shared_block | less | 0.05/2 | (4, 14) | yes, units ≤ 40 |
| K4_A2_B1_C1 | shared_block | less | 0.05/4 | (4, 14) | yes, units ≤ 40 |
| K4_A2_B1_C1 | shared_block | less | 0.05/6 | (4, 14) | yes, units ≤ 40 |
| K4_A2_B1_C1 | shared_block | less | 0.10 | (4, 14) | yes, units ≤ 40 |
| K4_A2_B1_C1 | shared_block | less | 0.10/2 | (4, 28); (10, 14) | yes, units ≤ 40 |
| K4_A2_B1_C1 | shared_block | less | 0.10/4 | (4, 14) | yes, units ≤ 40 |
| K4_A2_B1_C1 | shared_block | less | 0.10/6 | (4, 14) | yes, units ≤ 40 |
| K3_A1_B1_C1 | unit_cycle | two-sided | 0.01 | (4, 14) | yes |
| K3_A1_B1_C1 | unit_cycle | two-sided | 0.01/2 | (4, 14) | yes |
| K3_A1_B1_C1 | unit_cycle | two-sided | 0.01/4 | (4, 14) | yes |
| K3_A1_B1_C1 | unit_cycle | two-sided | 0.01/6 | (4, 14) | yes |
| K3_A1_B1_C1 | unit_cycle | two-sided | 0.05 | (4, 14) | yes |
| K3_A1_B1_C1 | unit_cycle | two-sided | 0.05/2 | (4, 56); (40, 14) | yes |
| K3_A1_B1_C1 | unit_cycle | two-sided | 0.05/4 | (4, 14) | yes |
| K3_A1_B1_C1 | unit_cycle | two-sided | 0.05/6 | (4, 14) | yes |
| K3_A1_B1_C1 | unit_cycle | two-sided | 0.10 | (4, 14) | yes |
| K3_A1_B1_C1 | unit_cycle | two-sided | 0.10/2 | (4, 14) | yes |
| K3_A1_B1_C1 | unit_cycle | two-sided | 0.10/4 | (4, 56); (40, 14) | yes |
| K3_A1_B1_C1 | unit_cycle | two-sided | 0.10/6 | (4, 14) | yes |
| K3_A1_B1_C1 | unit_cycle | greater | 0.01 | (4, 14) | yes |
| K3_A1_B1_C1 | unit_cycle | greater | 0.01/2 | (4, 14) | yes |
| K3_A1_B1_C1 | unit_cycle | greater | 0.01/4 | (4, 14) | yes |
| K3_A1_B1_C1 | unit_cycle | greater | 0.01/6 | (4, 14) | yes |
| K3_A1_B1_C1 | unit_cycle | greater | 0.05 | (4, 14) | yes |
| K3_A1_B1_C1 | unit_cycle | greater | 0.05/2 | (4, 14) | yes |
| K3_A1_B1_C1 | unit_cycle | greater | 0.05/4 | (4, 56); (40, 14) | yes |
| K3_A1_B1_C1 | unit_cycle | greater | 0.05/6 | (4, 14) | yes |
| K3_A1_B1_C1 | unit_cycle | greater | 0.10 | (4, 14) | yes |
| K3_A1_B1_C1 | unit_cycle | greater | 0.10/2 | (4, 14) | yes |
| K3_A1_B1_C1 | unit_cycle | greater | 0.10/4 | (4, 14) | yes |
| K3_A1_B1_C1 | unit_cycle | greater | 0.10/6 | (4, 14) | yes |
| K3_A1_B1_C1 | unit_cycle | less | 0.01 | (40, 14) | yes |
| K3_A1_B1_C1 | unit_cycle | less | 0.01/2 | (4, 14) | yes |
| K3_A1_B1_C1 | unit_cycle | less | 0.01/4 | (4, 14) | yes |
| K3_A1_B1_C1 | unit_cycle | less | 0.01/6 | (4, 14) | yes |
| K3_A1_B1_C1 | unit_cycle | less | 0.05 | (4, 28) | yes |
| K3_A1_B1_C1 | unit_cycle | less | 0.05/2 | (4, 14) | yes |
| K3_A1_B1_C1 | unit_cycle | less | 0.05/4 | (4, 14) | yes |
| K3_A1_B1_C1 | unit_cycle | less | 0.05/6 | (4, 14) | yes |
| K3_A1_B1_C1 | unit_cycle | less | 0.10 | (4, 28) | yes |
| K3_A1_B1_C1 | unit_cycle | less | 0.10/2 | (4, 28) | yes |
| K3_A1_B1_C1 | unit_cycle | less | 0.10/4 | (4, 14) | yes |
| K3_A1_B1_C1 | unit_cycle | less | 0.10/6 | (4, 14) | yes |
| K3_A1_B1_C1 | shared_block | two-sided | 0.01 | (4, 14) | yes, units ≤ 40 |
| K3_A1_B1_C1 | shared_block | two-sided | 0.01/2 | (4, 14) | yes, units ≤ 40 |
| K3_A1_B1_C1 | shared_block | two-sided | 0.01/4 | (4, 14) | yes, units ≤ 40 |
| K3_A1_B1_C1 | shared_block | two-sided | 0.01/6 | (4, 14) | yes, units ≤ 40 |
| K3_A1_B1_C1 | shared_block | two-sided | 0.05 | (4, 14) | yes, units ≤ 40 |
| K3_A1_B1_C1 | shared_block | two-sided | 0.05/2 | (4, 14) | yes, units ≤ 40 |
| K3_A1_B1_C1 | shared_block | two-sided | 0.05/4 | (4, 14) | yes, units ≤ 40 |
| K3_A1_B1_C1 | shared_block | two-sided | 0.05/6 | (4, 14) | yes, units ≤ 40 |
| K3_A1_B1_C1 | shared_block | two-sided | 0.10 | (4, 14) | yes, units ≤ 40 |
| K3_A1_B1_C1 | shared_block | two-sided | 0.10/2 | (4, 14) | yes, units ≤ 40 |
| K3_A1_B1_C1 | shared_block | two-sided | 0.10/4 | (4, 14) | yes, units ≤ 40 |
| K3_A1_B1_C1 | shared_block | two-sided | 0.10/6 | (4, 14) | yes, units ≤ 40 |
| K3_A1_B1_C1 | shared_block | greater | 0.01 | (4, 14) | yes, units ≤ 40 |
| K3_A1_B1_C1 | shared_block | greater | 0.01/2 | (40, 14) | yes, units ≤ 40 |
| K3_A1_B1_C1 | shared_block | greater | 0.01/4 | (4, 14) | yes, units ≤ 40 |
| K3_A1_B1_C1 | shared_block | greater | 0.01/6 | (4, 28) | yes, units ≤ 40 |
| K3_A1_B1_C1 | shared_block | greater | 0.05 | (4, 14) | yes, units ≤ 40 |
| K3_A1_B1_C1 | shared_block | greater | 0.05/2 | (4, 56); (40, 14) | yes, units ≤ 40 |
| K3_A1_B1_C1 | shared_block | greater | 0.05/4 | (4, 14) | yes, units ≤ 40 |
| K3_A1_B1_C1 | shared_block | greater | 0.05/6 | (4, 28); (40, 14) | yes, units ≤ 40 |
| K3_A1_B1_C1 | shared_block | greater | 0.10 | (4, 14) | yes, units ≤ 40 |
| K3_A1_B1_C1 | shared_block | greater | 0.10/2 | (4, 14) | yes, units ≤ 40 |
| K3_A1_B1_C1 | shared_block | greater | 0.10/4 | (4, 56); (40, 14) | yes, units ≤ 40 |
| K3_A1_B1_C1 | shared_block | greater | 0.10/6 | (4, 14) | yes, units ≤ 40 |
| K3_A1_B1_C1 | shared_block | less | 0.01 | (10, 28) | yes, units ≤ 40 |
| K3_A1_B1_C1 | shared_block | less | 0.01/2 | (4, 28) | yes, units ≤ 40 |
| K3_A1_B1_C1 | shared_block | less | 0.01/4 | (4, 14) | yes, units ≤ 40 |
| K3_A1_B1_C1 | shared_block | less | 0.01/6 | (4, 14) | yes, units ≤ 40 |
| K3_A1_B1_C1 | shared_block | less | 0.05 | (4, 14) | yes, units ≤ 40 |
| K3_A1_B1_C1 | shared_block | less | 0.05/2 | (4, 28) | yes, units ≤ 40 |
| K3_A1_B1_C1 | shared_block | less | 0.05/4 | (4, 28) | yes, units ≤ 40 |
| K3_A1_B1_C1 | shared_block | less | 0.05/6 | (4, 28) | yes, units ≤ 40 |
| K3_A1_B1_C1 | shared_block | less | 0.10 | (4, 14) | yes, units ≤ 40 |
| K3_A1_B1_C1 | shared_block | less | 0.10/2 | (4, 14) | yes, units ≤ 40 |
| K3_A1_B1_C1 | shared_block | less | 0.10/4 | (4, 28) | yes, units ≤ 40 |
| K3_A1_B1_C1 | shared_block | less | 0.10/6 | (4, 28) | yes, units ≤ 40 |

## Passing but not upward-closed (166 cells, not admitted)

| Schedule | Grain | Alternative | Level key | Units | Cycles | Max rule CI99 lower |
|---|---|---|---|---:|---:|---:|
| K6_A2_B2_C2 | unit_cycle | two-sided | 0.01 | 4 | 14 | 0.008781 |
| K6_A2_B2_C2 | unit_cycle | two-sided | 0.01 | 4 | 28 | 0.008872 |
| K6_A2_B2_C2 | unit_cycle | two-sided | 0.01 | 4 | 56 | 0.008781 |
| K6_A2_B2_C2 | unit_cycle | two-sided | 0.01 | 10 | 14 | 0.009970 |
| K6_A2_B2_C2 | unit_cycle | two-sided | 0.01 | 10 | 28 | 0.008826 |
| K6_A2_B2_C2 | unit_cycle | two-sided | 0.01/4 | 4 | 14 | 0.002014 |
| K6_A2_B2_C2 | unit_cycle | two-sided | 0.01/4 | 4 | 28 | 0.001931 |
| K6_A2_B2_C2 | unit_cycle | two-sided | 0.01/4 | 10 | 14 | 0.002014 |
| K6_A2_B2_C2 | unit_cycle | two-sided | 0.01/4 | 10 | 28 | 0.001972 |
| K6_A2_B2_C2 | unit_cycle | two-sided | 0.01/4 | 40 | 14 | 0.002056 |
| K6_A2_B2_C2 | unit_cycle | greater | 0.05/2 | 4 | 14 | 0.023521 |
| K6_A2_B2_C2 | unit_cycle | greater | 0.05/2 | 4 | 28 | 0.024846 |
| K6_A2_B2_C2 | unit_cycle | greater | 0.05/2 | 10 | 14 | 0.024372 |
| K6_A2_B2_C2 | unit_cycle | greater | 0.10 | 4 | 14 | 0.097143 |
| K6_A2_B2_C2 | unit_cycle | greater | 0.10/4 | 4 | 14 | 0.023521 |
| K6_A2_B2_C2 | unit_cycle | greater | 0.10/4 | 4 | 28 | 0.024846 |
| K6_A2_B2_C2 | unit_cycle | greater | 0.10/4 | 10 | 14 | 0.024372 |
| K6_A2_B2_C2 | unit_cycle | less | 0.05 | 4 | 14 | 0.049049 |
| K6_A2_B2_C2 | unit_cycle | less | 0.05 | 4 | 28 | 0.046546 |
| K6_A2_B2_C2 | unit_cycle | less | 0.05 | 4 | 56 | 0.048423 |
| K6_A2_B2_C2 | unit_cycle | less | 0.05 | 10 | 14 | 0.049242 |
| K6_A2_B2_C2 | unit_cycle | less | 0.05 | 10 | 28 | 0.047951 |
| K6_A2_B2_C2 | unit_cycle | less | 0.05/2 | 4 | 14 | 0.024562 |
| K6_A2_B2_C2 | unit_cycle | less | 0.05/2 | 4 | 28 | 0.021914 |
| K6_A2_B2_C2 | unit_cycle | less | 0.05/2 | 4 | 56 | 0.024467 |
| K6_A2_B2_C2 | unit_cycle | less | 0.05/2 | 10 | 14 | 0.024609 |
| K6_A2_B2_C2 | unit_cycle | less | 0.05/2 | 10 | 28 | 0.022163 |
| K6_A2_B2_C2 | unit_cycle | less | 0.10 | 4 | 14 | 0.099260 |
| K6_A2_B2_C2 | unit_cycle | less | 0.10 | 4 | 28 | 0.096314 |
| K6_A2_B2_C2 | unit_cycle | less | 0.10 | 4 | 56 | 0.094851 |
| K6_A2_B2_C2 | unit_cycle | less | 0.10 | 10 | 28 | 0.097925 |
| K6_A2_B2_C2 | unit_cycle | less | 0.10/2 | 4 | 14 | 0.049049 |
| K6_A2_B2_C2 | unit_cycle | less | 0.10/2 | 4 | 28 | 0.046546 |
| K6_A2_B2_C2 | unit_cycle | less | 0.10/2 | 4 | 56 | 0.048423 |
| K6_A2_B2_C2 | unit_cycle | less | 0.10/2 | 10 | 14 | 0.049242 |
| K6_A2_B2_C2 | unit_cycle | less | 0.10/2 | 10 | 28 | 0.047951 |
| K6_A2_B2_C2 | unit_cycle | less | 0.10/4 | 4 | 14 | 0.024562 |
| K6_A2_B2_C2 | unit_cycle | less | 0.10/4 | 4 | 28 | 0.021914 |
| K6_A2_B2_C2 | unit_cycle | less | 0.10/4 | 4 | 56 | 0.024467 |
| K6_A2_B2_C2 | unit_cycle | less | 0.10/4 | 10 | 14 | 0.024609 |
| K6_A2_B2_C2 | unit_cycle | less | 0.10/4 | 10 | 28 | 0.022163 |
| K6_A2_B2_C2 | shared_block | two-sided | 0.01/4 | 4 | 14 | 0.001684 |
| K6_A2_B2_C2 | shared_block | two-sided | 0.01/4 | 4 | 28 | 0.001972 |
| K6_A2_B2_C2 | shared_block | two-sided | 0.01/4 | 10 | 14 | 0.001972 |
| K6_A2_B2_C2 | shared_block | greater | 0.01/4 | 4 | 14 | 0.001931 |
| K6_A2_B2_C2 | shared_block | greater | 0.01/4 | 4 | 28 | 0.001972 |
| K6_A2_B2_C2 | shared_block | greater | 0.01/4 | 10 | 14 | 0.002223 |
| K6_A2_B2_C2 | shared_block | greater | 0.01/4 | 10 | 28 | 0.002097 |
| K6_A2_B2_C2 | shared_block | greater | 0.01/4 | 40 | 14 | 0.001651 |
| K6_A2_B2_C2 | shared_block | greater | 0.05 | 4 | 14 | 0.047394 |
| K6_A2_B2_C2 | shared_block | greater | 0.10 | 10 | 14 | 0.096899 |
| K6_A2_B2_C2 | shared_block | greater | 0.10/2 | 4 | 14 | 0.047394 |
| K6_A2_B2_C2 | shared_block | less | 0.05/2 | 4 | 14 | 0.024041 |
| K6_A2_B2_C2 | shared_block | less | 0.05/2 | 4 | 28 | 0.022434 |
| K6_A2_B2_C2 | shared_block | less | 0.10/4 | 4 | 14 | 0.024041 |
| K6_A2_B2_C2 | shared_block | less | 0.10/4 | 4 | 28 | 0.022434 |
| K6_A2_B2_C2 | shared_block | less | 0.10/6 | 4 | 14 | 0.015808 |
| K6_A2_B2_C2 | shared_block | less | 0.10/6 | 4 | 28 | 0.014782 |
| K4_A2_B1_C1 | unit_cycle | two-sided | 0.01/2 | 4 | 14 | 0.004290 |
| K4_A2_B1_C1 | unit_cycle | two-sided | 0.01/2 | 4 | 28 | 0.004490 |
| K4_A2_B1_C1 | unit_cycle | two-sided | 0.01/2 | 10 | 14 | 0.004290 |
| K4_A2_B1_C1 | unit_cycle | two-sided | 0.01/4 | 4 | 14 | 0.001848 |
| K4_A2_B1_C1 | unit_cycle | two-sided | 0.01/4 | 4 | 28 | 0.002265 |
| K4_A2_B1_C1 | unit_cycle | two-sided | 0.01/4 | 10 | 14 | 0.002097 |
| K4_A2_B1_C1 | unit_cycle | less | 0.05 | 4 | 14 | 0.048520 |
| K4_A2_B1_C1 | unit_cycle | less | 0.10/2 | 4 | 14 | 0.048520 |
| K4_A2_B1_C1 | shared_block | two-sided | 0.01 | 4 | 14 | 0.008690 |
| K4_A2_B1_C1 | shared_block | two-sided | 0.01 | 4 | 28 | 0.008232 |
| K4_A2_B1_C1 | shared_block | two-sided | 0.01 | 10 | 14 | 0.009466 |
| K4_A2_B1_C1 | shared_block | two-sided | 0.01/2 | 4 | 14 | 0.004027 |
| K4_A2_B1_C1 | shared_block | two-sided | 0.01/2 | 4 | 28 | 0.003866 |
| K4_A2_B1_C1 | shared_block | two-sided | 0.01/2 | 10 | 14 | 0.004422 |
| K4_A2_B1_C1 | shared_block | two-sided | 0.01/4 | 4 | 14 | 0.001766 |
| K4_A2_B1_C1 | shared_block | two-sided | 0.01/4 | 4 | 28 | 0.001931 |
| K4_A2_B1_C1 | shared_block | two-sided | 0.01/4 | 10 | 14 | 0.001972 |
| K4_A2_B1_C1 | shared_block | two-sided | 0.01/6 | 4 | 14 | 0.001121 |
| K4_A2_B1_C1 | shared_block | two-sided | 0.01/6 | 4 | 28 | 0.001200 |
| K4_A2_B1_C1 | shared_block | two-sided | 0.01/6 | 10 | 14 | 0.001082 |
| K4_A2_B1_C1 | shared_block | two-sided | 0.05 | 4 | 14 | 0.047894 |
| K4_A2_B1_C1 | shared_block | two-sided | 0.05 | 4 | 28 | 0.046835 |
| K4_A2_B1_C1 | shared_block | two-sided | 0.05 | 10 | 14 | 0.048568 |
| K4_A2_B1_C1 | shared_block | two-sided | 0.05 | 10 | 28 | 0.047023 |
| K4_A2_B1_C1 | shared_block | two-sided | 0.05/2 | 4 | 14 | 0.023237 |
| K4_A2_B1_C1 | shared_block | two-sided | 0.05/2 | 4 | 28 | 0.023418 |
| K4_A2_B1_C1 | shared_block | two-sided | 0.05/2 | 10 | 14 | 0.023899 |
| K4_A2_B1_C1 | shared_block | two-sided | 0.05/2 | 10 | 28 | 0.024136 |
| K4_A2_B1_C1 | shared_block | two-sided | 0.05/4 | 4 | 14 | 0.011277 |
| K4_A2_B1_C1 | shared_block | two-sided | 0.05/4 | 4 | 28 | 0.010936 |
| K4_A2_B1_C1 | shared_block | two-sided | 0.05/4 | 10 | 14 | 0.011628 |
| K4_A2_B1_C1 | shared_block | two-sided | 0.05/6 | 4 | 14 | 0.007689 |
| K4_A2_B1_C1 | shared_block | two-sided | 0.05/6 | 4 | 28 | 0.006695 |
| K4_A2_B1_C1 | shared_block | two-sided | 0.05/6 | 4 | 56 | 0.007236 |
| K4_A2_B1_C1 | shared_block | two-sided | 0.05/6 | 10 | 14 | 0.007553 |
| K4_A2_B1_C1 | shared_block | two-sided | 0.10 | 4 | 14 | 0.096509 |
| K4_A2_B1_C1 | shared_block | two-sided | 0.10 | 4 | 28 | 0.097680 |
| K4_A2_B1_C1 | shared_block | two-sided | 0.10 | 10 | 14 | 0.098803 |
| K4_A2_B1_C1 | shared_block | two-sided | 0.10 | 10 | 28 | 0.094753 |
| K4_A2_B1_C1 | shared_block | two-sided | 0.10/2 | 4 | 14 | 0.047894 |
| K4_A2_B1_C1 | shared_block | two-sided | 0.10/2 | 4 | 28 | 0.046835 |
| K4_A2_B1_C1 | shared_block | two-sided | 0.10/2 | 10 | 14 | 0.048568 |
| K4_A2_B1_C1 | shared_block | two-sided | 0.10/2 | 10 | 28 | 0.047023 |
| K4_A2_B1_C1 | shared_block | two-sided | 0.10/4 | 4 | 14 | 0.023237 |
| K4_A2_B1_C1 | shared_block | two-sided | 0.10/4 | 4 | 28 | 0.023418 |
| K4_A2_B1_C1 | shared_block | two-sided | 0.10/4 | 10 | 14 | 0.023899 |
| K4_A2_B1_C1 | shared_block | two-sided | 0.10/4 | 10 | 28 | 0.024136 |
| K4_A2_B1_C1 | shared_block | two-sided | 0.10/6 | 4 | 14 | 0.015295 |
| K4_A2_B1_C1 | shared_block | two-sided | 0.10/6 | 4 | 28 | 0.014910 |
| K4_A2_B1_C1 | shared_block | two-sided | 0.10/6 | 10 | 14 | 0.015668 |
| K4_A2_B1_C1 | shared_block | less | 0.01/2 | 4 | 14 | 0.004730 |
| K4_A2_B1_C1 | shared_block | less | 0.01/2 | 4 | 28 | 0.004176 |
| K4_A2_B1_C1 | shared_block | less | 0.01/2 | 10 | 14 | 0.003983 |
| K4_A2_B1_C1 | shared_block | less | 0.01/2 | 10 | 28 | 0.003852 |
| K4_A2_B1_C1 | shared_block | less | 0.01/2 | 40 | 14 | 0.004246 |
| K4_A2_B1_C1 | shared_block | less | 0.01/4 | 4 | 14 | 0.002223 |
| K4_A2_B1_C1 | shared_block | less | 0.01/4 | 4 | 28 | 0.001931 |
| K4_A2_B1_C1 | shared_block | less | 0.01/4 | 10 | 14 | 0.001684 |
| K4_A2_B1_C1 | shared_block | less | 0.01/4 | 10 | 28 | 0.001643 |
| K4_A2_B1_C1 | shared_block | less | 0.01/4 | 40 | 14 | 0.001848 |
| K3_A1_B1_C1 | unit_cycle | two-sided | 0.05/2 | 4 | 14 | 0.023142 |
| K3_A1_B1_C1 | unit_cycle | two-sided | 0.05/2 | 4 | 28 | 0.023473 |
| K3_A1_B1_C1 | unit_cycle | two-sided | 0.05/2 | 10 | 14 | 0.023284 |
| K3_A1_B1_C1 | unit_cycle | two-sided | 0.10/4 | 4 | 14 | 0.023142 |
| K3_A1_B1_C1 | unit_cycle | two-sided | 0.10/4 | 4 | 28 | 0.023473 |
| K3_A1_B1_C1 | unit_cycle | two-sided | 0.10/4 | 10 | 14 | 0.023284 |
| K3_A1_B1_C1 | unit_cycle | greater | 0.05/4 | 4 | 14 | 0.011535 |
| K3_A1_B1_C1 | unit_cycle | greater | 0.05/4 | 4 | 28 | 0.011489 |
| K3_A1_B1_C1 | unit_cycle | greater | 0.05/4 | 10 | 14 | 0.011443 |
| K3_A1_B1_C1 | unit_cycle | less | 0.01 | 4 | 14 | 0.008232 |
| K3_A1_B1_C1 | unit_cycle | less | 0.01 | 4 | 28 | 0.008872 |
| K3_A1_B1_C1 | unit_cycle | less | 0.01 | 4 | 56 | 0.008826 |
| K3_A1_B1_C1 | unit_cycle | less | 0.01 | 10 | 14 | 0.009070 |
| K3_A1_B1_C1 | unit_cycle | less | 0.01 | 10 | 28 | 0.008066 |
| K3_A1_B1_C1 | unit_cycle | less | 0.05 | 4 | 14 | 0.046931 |
| K3_A1_B1_C1 | unit_cycle | less | 0.05 | 10 | 14 | 0.048809 |
| K3_A1_B1_C1 | unit_cycle | less | 0.10 | 4 | 14 | 0.096216 |
| K3_A1_B1_C1 | unit_cycle | less | 0.10/2 | 4 | 14 | 0.046931 |
| K3_A1_B1_C1 | unit_cycle | less | 0.10/2 | 10 | 14 | 0.048809 |
| K3_A1_B1_C1 | shared_block | greater | 0.01/2 | 4 | 14 | 0.003939 |
| K3_A1_B1_C1 | shared_block | greater | 0.01/2 | 4 | 28 | 0.004114 |
| K3_A1_B1_C1 | shared_block | greater | 0.01/2 | 4 | 56 | 0.003634 |
| K3_A1_B1_C1 | shared_block | greater | 0.01/2 | 10 | 14 | 0.004907 |
| K3_A1_B1_C1 | shared_block | greater | 0.01/2 | 10 | 28 | 0.004114 |
| K3_A1_B1_C1 | shared_block | greater | 0.01/6 | 4 | 14 | 0.001280 |
| K3_A1_B1_C1 | shared_block | greater | 0.01/6 | 10 | 14 | 0.001247 |
| K3_A1_B1_C1 | shared_block | greater | 0.05/2 | 4 | 14 | 0.022812 |
| K3_A1_B1_C1 | shared_block | greater | 0.05/2 | 4 | 28 | 0.023379 |
| K3_A1_B1_C1 | shared_block | greater | 0.05/2 | 10 | 14 | 0.023852 |
| K3_A1_B1_C1 | shared_block | greater | 0.05/6 | 4 | 14 | 0.006920 |
| K3_A1_B1_C1 | shared_block | greater | 0.10/4 | 4 | 14 | 0.022812 |
| K3_A1_B1_C1 | shared_block | greater | 0.10/4 | 4 | 28 | 0.023379 |
| K3_A1_B1_C1 | shared_block | greater | 0.10/4 | 10 | 14 | 0.023852 |
| K3_A1_B1_C1 | shared_block | less | 0.01 | 4 | 14 | 0.009055 |
| K3_A1_B1_C1 | shared_block | less | 0.01 | 4 | 28 | 0.008598 |
| K3_A1_B1_C1 | shared_block | less | 0.01 | 10 | 14 | 0.008416 |
| K3_A1_B1_C1 | shared_block | less | 0.01/2 | 4 | 14 | 0.004378 |
| K3_A1_B1_C1 | shared_block | less | 0.01/2 | 10 | 14 | 0.004027 |
| K3_A1_B1_C1 | shared_block | less | 0.05/2 | 4 | 14 | 0.023597 |
| K3_A1_B1_C1 | shared_block | less | 0.05/2 | 10 | 14 | 0.022009 |
| K3_A1_B1_C1 | shared_block | less | 0.05/4 | 4 | 14 | 0.010890 |
| K3_A1_B1_C1 | shared_block | less | 0.05/4 | 10 | 14 | 0.010522 |
| K3_A1_B1_C1 | shared_block | less | 0.05/6 | 4 | 14 | 0.007689 |
| K3_A1_B1_C1 | shared_block | less | 0.05/6 | 10 | 14 | 0.006830 |
| K3_A1_B1_C1 | shared_block | less | 0.10/4 | 4 | 14 | 0.023597 |
| K3_A1_B1_C1 | shared_block | less | 0.10/4 | 10 | 14 | 0.022009 |
| K3_A1_B1_C1 | shared_block | less | 0.10/6 | 4 | 14 | 0.015609 |
| K3_A1_B1_C1 | shared_block | less | 0.10/6 | 10 | 14 | 0.014317 |
