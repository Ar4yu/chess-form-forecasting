# No-form simulation: false-positive diagnostic for the form pipeline (EXPLORATORY) — finished-games-only state

State: **finished-games-only** (a result enters a player's state only once that game has ended; the real schedule's real estimated end times are kept in every simulated world). Same seeds as the old-state runs in `results/false_positive_sim_f100.md`, so replication i simulates the same results under both states.

Each replication: a random 100% of cohort players, their real schedule, simulated results, then the whole pipeline (April-only B2 residuals; 17 values of τ; τ chosen on each validation month; refit; score the test month; 7 origins pooled). 'Significant' = one-sided z < −1.645 with a player-clustered standard error (α = 0.05). H1 is the pre-registered test: two kernels (τ frozen at 30 min and 2 days) vs the slow kernel alone, on the test months.

| world                                                       |   replications | one kernel: significant gain over B2   | one kernel: τ picked (median over origins)   |   one kernel: weight (Blitz, median) | fast τ picked (median)   | H1 fast-term test significant   | ... and fast weight > 0   |   H1 gain ×10⁻⁴ (median) |   H1 gain ×10⁻⁴ (most negative) |
|:------------------------------------------------------------|---------------:|:---------------------------------------|:---------------------------------------------|-------------------------------------:|:-------------------------|:--------------------------------|:--------------------------|-------------------------:|--------------------------------:|
| real results (subsamples)                                   |              1 | 100%                                   | 4 d                                          |                               -0.02  | 20 min                   | 100%                            | 100%                      |                    -2.01 |                           -2.01 |
| no form; rating fixed (nothing to find)                     |            100 | 0%                                     | 2 h                                          |                                0     | 5 min                    | 0%                              | 0%                        |                     0.01 |                           -0    |
| no form; rating reacts like Lichess's, true strength fixed  |            200 | 100%                                   | 7 d                                          |                               -0.092 | 2 h                      | 100%                            | 100%                      |                    -0.1  |                           -0.17 |
| no form; true strength drifts, rating lags it (15 pts/√day) |            200 | 100%                                   | 2 d                                          |                               -0.059 | 2 h                      | 78%                             | 78%                       |                    -0.04 |                           -0.09 |

- Real-data H1 gains on the 1 real subsamples: -2.01 ×10⁻⁴.
- Null replications (all three no-form worlds, 500) with an H1 gain at least as large as the smallest real one: 0.0%.

## Naive test versus calibrated null

The **naive test** asks whether the fast state's gain (two states minus slow only, τ frozen at 30 min and 2 days) is below zero, one-sided at α = 0.05 with a player-clustered standard error. In a no-form world every time it fires is a false positive. The **calibrated test** asks instead whether the gain is below −m, where m is the largest spurious gain the no-form runs produced, and also requires a positive Blitz fast weight. To check the calibrated test honestly, m is taken from one half of the no-form runs (even or odd replication numbers) and the test is run on the other half; both directions are shown.

| no-form world                                               |   runs | naive test fires (H1 vs 0, α = 0.05)   | ... and Blitz fast weight > 0   | calibrated test fires, margin from the other half of the runs   |   largest spurious gain ×10⁻⁴ |   median standard error ×10⁻⁴ |
|:------------------------------------------------------------|-------:|:---------------------------------------|:--------------------------------|:----------------------------------------------------------------|------------------------------:|------------------------------:|
| no form; rating fixed (nothing to find)                     |    100 | 0%                                     | 0%                              | 0.0% / 0.0%                                                     |                         0.002 |                         0.005 |
| no form; rating reacts like Lichess's, true strength fixed  |    200 | 100%                                   | 100%                            | 0.0% / 0.0%                                                     |                         0.168 |                         0.023 |
| no form; true strength drifts, rating lags it (15 pts/√day) |    200 | 78%                                    | 78%                             | 0.0% / 0.0%                                                     |                         0.087 |                         0.021 |
| all no-form runs                                            |    500 | 71%                                    | 71%                             | 0.0% / 0.0%                                                     |                         0.168 |                         0.021 |

- **No-form margin from all 500 runs: m = 1.680e-05 nats per game** (0.168 ×10⁻⁴).
- **Real data:** fast-state gain -2.01 ×10⁻⁴ (player-clustered SE 0.16); z against zero -12.3; **z against −m -11.3**; the real gain is 12 times the margin. No-form runs with a gain at least as large as the real one: 0 of 500.
- Real data, Blitz fast weight at the frozen τ: +0.086; fast τ picked per origin: 3600 1200 1800 600 1200 1800 1200 s.

### Against the old-state runs (same seeds, run by run)

- runs matched: 501; largest absolute change in the fast-state gain in any no-form run: 0.006 ×10⁻⁴; correlation of the two gains across no-form runs: 0.9992
- margin from the matched no-form runs: old state 0.165, finished state 0.168 ×10⁻⁴
- naive test fires: old state 71.0%, finished state 71.0% of matched no-form runs
- real data, fast-state gain: old state -2.023, finished state -2.007 ×10⁻⁴; one-state gain over B2: old -1.908, finished -1.916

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

_Provenance: `.venv/bin/python -m scripts.false_positive_report 100 finished`, seed 0, git 4f76b60+uncommitted, run 2026-11-16 05:37._
