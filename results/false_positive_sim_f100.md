# No-form simulation: false-positive diagnostic for the form pipeline (EXPLORATORY)

Each replication: a random 100% of cohort players, their real schedule, simulated results, then the whole pipeline (April-only B2 residuals; 17 values of τ; τ chosen on each validation month; refit; score the test month; 7 origins pooled). 'Significant' = one-sided z < −1.645 with a player-clustered standard error (α = 0.05). H1 is the pre-registered test: two kernels (τ frozen at 30 min and 2 days) vs the slow kernel alone, on the test months.

| world                                                       |   replications | one kernel: significant gain over B2   | one kernel: τ picked (median over origins)   |   one kernel: weight (Blitz, median) | fast τ picked (median)   | H1 fast-term test significant   | ... and fast weight > 0   |   H1 gain ×10⁻⁴ (median) |   H1 gain ×10⁻⁴ (most negative) |
|:------------------------------------------------------------|---------------:|:---------------------------------------|:---------------------------------------------|-------------------------------------:|:-------------------------|:--------------------------------|:--------------------------|-------------------------:|--------------------------------:|
| real results (subsamples)                                   |              1 | 100%                                   | 4 d                                          |                               -0.02  | 20 min                   | 100%                            | 100%                      |                    -2.02 |                           -2.02 |
| no form; rating fixed (nothing to find)                     |            100 | 0%                                     | 2 h                                          |                                0     | 5 min                    | 0%                              | 0%                        |                     0.01 |                           -0    |
| no form; rating reacts like Lichess's, true strength fixed  |            200 | 100%                                   | 7 d                                          |                               -0.092 | 2 h                      | 100%                            | 100%                      |                    -0.09 |                           -0.16 |
| no form; true strength drifts, rating lags it (15 pts/√day) |            200 | 100%                                   | 2 d                                          |                               -0.059 | 2 h                      | 78%                             | 78%                       |                    -0.04 |                           -0.09 |

- Real-data H1 gains on the 1 real subsamples: -2.02 ×10⁻⁴.
- Null replications (all three no-form worlds, 500) with an H1 gain at least as large as the smallest real one: 0.0%.

## The idle-time table under each world

Established rows, test months: residual (score − B2 refit) after 2+ losses (wins) minus after 0, by idle time since the previous game ended. Null worlds: median and the middle 95% over replications.

|                            |   real results (subsamples) | no form; rating fixed (nothing to find)   | no form; rating reacts like Lichess's, true strength fixed   | no form; true strength drifts, rating lags it (15 pts/√day)   |
|:---------------------------|----------------------------:|:------------------------------------------|:-------------------------------------------------------------|:--------------------------------------------------------------|
| after 2+ losses, <2 min    |                     -0.0094 | -0.0003 [-0.0015, +0.0011]                | +0.0218 [+0.0205, +0.0231]                                   | +0.0046 [+0.0034, +0.0058]                                    |
| after 2+ losses, 2-10 min  |                     -0.0089 | -0.0001 [-0.0029, +0.0025]                | +0.0232 [+0.0202, +0.0267]                                   | +0.0029 [-0.0001, +0.0059]                                    |
| after 2+ losses, 10-60 min |                     -0.0003 | -0.0002 [-0.0033, +0.0037]                | +0.0250 [+0.0206, +0.0286]                                   | +0.0034 [-0.0001, +0.0069]                                    |
| after 2+ losses, 1-12 h    |                      0.0043 | -0.0002 [-0.0035, +0.0028]                | +0.0262 [+0.0234, +0.0293]                                   | +0.0023 [-0.0012, +0.0050]                                    |
| after 2+ losses, 12 h-3 d  |                      0.0075 | -0.0001 [-0.0043, +0.0038]                | +0.0259 [+0.0228, +0.0296]                                   | -0.0049 [-0.0084, -0.0016]                                    |
| after 2+ wins, <2 min      |                      0.0085 | +0.0002 [-0.0012, +0.0013]                | -0.0221 [-0.0235, -0.0208]                                   | -0.0047 [-0.0060, -0.0035]                                    |
| after 2+ wins, 2-10 min    |                      0.0095 | +0.0000 [-0.0032, +0.0038]                | -0.0239 [-0.0273, -0.0205]                                   | -0.0030 [-0.0059, +0.0002]                                    |
| after 2+ wins, 10-60 min   |                      0.0032 | -0.0004 [-0.0037, +0.0036]                | -0.0256 [-0.0289, -0.0211]                                   | -0.0034 [-0.0069, -0.0001]                                    |
| after 2+ wins, 1-12 h      |                     -0.005  | +0.0001 [-0.0031, +0.0035]                | -0.0265 [-0.0297, -0.0234]                                   | -0.0022 [-0.0048, +0.0008]                                    |
| after 2+ wins, 12 h-3 d    |                     -0.0099 | +0.0002 [-0.0035, +0.0041]                | -0.0264 [-0.0297, -0.0232]                                   | +0.0047 [+0.0016, +0.0082]                                    |

_Provenance: `.venv/bin/python -m scripts.false_positive_report 100`, seed 0, git 80035ee, run 2026-11-09 21:03._
