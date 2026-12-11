# End-time sensitivity of the finished-games-only state (EXPLORATORY: June–December 2017)

A game's surprise enters the player's state only once the game has ended. The end time is an estimate (start + clock time both sides used), so each row below makes it more conservative. **No game is dropped and every one of the 4,531,749 test games is scored under every rule;** time forfeits and resignations are ordinary results. Log-loss on the expected score (draw = ½), differences ×10⁻⁴ nats per game, negative = the first model is better, 95% player-bootstrap intervals (500 resamples, seed 0). τ frozen = 30 min and 2 days.

Clock-bound end: start + max(estimated duration, 2 × base + increment × plies) + 60 s. The clock bound is longer than the estimated duration in 99.4% of games (median extra 129 s); in 0.07% the estimate is longer (clock annotations with added time), and the longer of the two is used.

## How good are the estimated end times? A check that uses no estimate

The rating shown at the start of a player's next game either already includes this game's rating change or it does not. If it does, this game had finished before the next one started, whatever the clocks say.

| rating chain                          |   clock estimate: finished |   clock estimate: still running |       All |
|:--------------------------------------|---------------------------:|--------------------------------:|----------:|
| not confirmed                         |                    108,937 |                          10,099 |   119,036 |
| rating confirms the game had finished |                  5,447,625 |                          45,589 | 5,493,214 |
| All                                   |                  5,556,562 |                          55,688 | 5,612,250 |

- Consecutive pairs (same player and pool): 5,612,250. The next game's rating already includes this game's change in **97.88%** of them.
- The clock estimate says the earlier game was still running in 55,688 pairs. In **82%** of those the rating says it had in fact finished: the estimate assumes a player who lost on time used the whole clock, so it runs late, which is the safe direction.
- Pairs where the next rating is unchanged although this game changed the rating (the earlier game really was unrated at the next start): 12,861 (0.23%). The clock estimate catches 9,009 of them. The other 3,852 (0.069% of pairs) are where the primary rule may use a game slightly early; the rating-confirmed rule below removes them.

## Main table

| end-time rule                                               | rows whose state differs from the old state   | F2 − B2 (τ frozen)   | fast vs slow (τ frozen; H1 quantity)   | months with fast vs slow < 0   | F2 − B2 (fast τ re-chosen per origin)   | fast τ chosen on pooled validation   | bootstrap range of that choice (95%)   |
|:------------------------------------------------------------|:----------------------------------------------|:---------------------|:---------------------------------------|:-------------------------------|:----------------------------------------|:-------------------------------------|:---------------------------------------|
| old state (every earlier game counts at once)               | 0.0%                                          | -3.75 [-4.17, -3.30] | -2.02 [-2.37, -1.74]                   | 7 of 7                         | -3.64 [-4.06, -3.18]                    | 30 min (half-life 20.8 min)          | 20 min to 30 min                       |
| **finished, estimated end + 0 (primary)**                   | 1.1%                                          | -3.74 [-4.15, -3.29] | -2.01 [-2.35, -1.72]                   | 7 of 7                         | -3.62 [-4.03, -3.15]                    | 30 min (half-life 20.8 min)          | 20 min to 30 min                       |
| estimated end + 2 min                                       | 62.4%                                         | -3.21 [-3.61, -2.78] | -1.14 [-1.40, -0.94]                   | 7 of 7                         | -3.14 [-3.54, -2.69]                    | 1 h (half-life 41.6 min)             | 30 min to 1 h                          |
| estimated end + 5 min                                       | 68.4%                                         | -3.07 [-3.46, -2.63] | -0.86 [-1.04, -0.69]                   | 7 of 7                         | -3.04 [-3.45, -2.60]                    | 1 h (half-life 41.6 min)             | 30 min to 2 h                          |
| estimated end + 10 min                                      | 71.4%                                         | -2.97 [-3.35, -2.53] | -0.57 [-0.71, -0.44]                   | 7 of 7                         | -2.99 [-3.40, -2.55]                    | 2 h (half-life 1.39 h)               | 1 h to 2 h                             |
| clock-bound end + 1 min                                     | 65.3%                                         | -2.92 [-3.30, -2.48] | -0.69 [-0.85, -0.54]                   | 7 of 7                         | -2.95 [-3.36, -2.49]                    | 2 h (half-life 1.39 h)               | 1 h to 2 h                             |
| rating-confirmed, else clock-bound + 1 min ("certain only") | 1.3%                                          | -3.72 [-4.14, -3.26] | -1.98 [-2.31, -1.69]                   | 7 of 7                         | -3.60 [-4.02, -3.13]                    | 30 min (half-life 20.8 min)          | 20 min to 1 h                          |

## Fitted weights at τ frozen (mean over the 7 origins)

| end-time rule                                               |   fast weight, Blitz |   fast weight, Bullet |   fast weight, Classical |   slow weight, Blitz |   slow weight, Bullet |   slow weight, Classical |
|:------------------------------------------------------------|---------------------:|----------------------:|-------------------------:|---------------------:|----------------------:|-------------------------:|
| old state (every earlier game counts at once)               |               0.0855 |                0.0386 |                   0.1901 |              -0.0327 |               -0.0247 |                  -0.023  |
| **finished, estimated end + 0 (primary)**                   |               0.085  |                0.0385 |                   0.1921 |              -0.0327 |               -0.0247 |                  -0.0231 |
| estimated end + 2 min                                       |               0.0845 |                0.0368 |                   0.1975 |              -0.0328 |               -0.0247 |                  -0.0234 |
| estimated end + 5 min                                       |               0.081  |                0.0375 |                   0.1968 |              -0.0326 |               -0.0248 |                  -0.0232 |
| estimated end + 10 min                                      |               0.0915 |                0.0404 |                   0.1926 |              -0.0329 |               -0.0249 |                  -0.023  |
| clock-bound end + 1 min                                     |               0.0689 |                0.0362 |                   0.1762 |              -0.0323 |               -0.0247 |                  -0.0229 |
| rating-confirmed, else clock-bound + 1 min ("certain only") |               0.0845 |                0.0384 |                   0.1897 |              -0.0327 |               -0.0247 |                  -0.023  |

## The fast time scale under each rule

| end-time rule                                               | fast τ picked per origin (Jun … Dec)          | pooled validation log-loss by fast τ (×10⁻⁴, minus the best)                                          |
|:------------------------------------------------------------|:----------------------------------------------|:------------------------------------------------------------------------------------------------------|
| old state (every earlier game counts at once)               | 2 h, 30 min, 1 h, 10 min, 30 min, 1 h, 30 min | 1 min: 1.43, 2 min: 1.07, 5 min: 0.50, 10 min: 0.18, 20 min: 0.02, 30 min: 0.00, 1 h: 0.06, 2 h: 0.21 |
| **finished, estimated end + 0 (primary)**                   | 2 h, 30 min, 1 h, 10 min, 20 min, 1 h, 30 min | 1 min: 1.43, 2 min: 1.07, 5 min: 0.50, 10 min: 0.18, 20 min: 0.02, 30 min: 0.00, 1 h: 0.06, 2 h: 0.21 |
| estimated end + 2 min                                       | 2 h, 30 min, 2 h, 10 min, 30 min, 1 h, 30 min | 1 min: 1.09, 2 min: 0.87, 5 min: 0.37, 10 min: 0.18, 20 min: 0.05, 30 min: 0.01, 1 h: 0.00, 2 h: 0.05 |
| estimated end + 5 min                                       | 2 h, 1 h, 2 h, 20 min, 30 min, 2 h, 1 h       | 1 min: 0.88, 2 min: 0.86, 5 min: 0.48, 10 min: 0.25, 20 min: 0.10, 30 min: 0.04, 1 h: 0.00, 2 h: 0.01 |
| estimated end + 10 min                                      | 2 h, 1 h, 2 h, 20 min, 1 h, 2 h, 2 h          | 1 min: 0.66, 2 min: 0.66, 5 min: 0.55, 10 min: 0.28, 20 min: 0.13, 30 min: 0.07, 1 h: 0.01, 2 h: 0.00 |
| clock-bound end + 1 min                                     | 2 h, 1 h, 2 h, 20 min, 1 h, 2 h, 1 h          | 1 min: 0.72, 2 min: 0.67, 5 min: 0.53, 10 min: 0.33, 20 min: 0.15, 30 min: 0.08, 1 h: 0.01, 2 h: 0.00 |
| rating-confirmed, else clock-bound + 1 min ("certain only") | 2 h, 30 min, 1 h, 10 min, 30 min, 1 h, 30 min | 1 min: 1.42, 2 min: 1.08, 5 min: 0.51, 10 min: 0.19, 20 min: 0.03, 30 min: 0.00, 1 h: 0.06, 2 h: 0.20 |

## Paired differences against the primary rule (same games)

| end-time rule                                               | F2 − B2, this rule minus primary   | fast vs slow, this rule minus primary   |
|:------------------------------------------------------------|:-----------------------------------|:----------------------------------------|
| old state (every earlier game counts at once)               | -0.01 [-0.03, +0.01]               | -0.02 [-0.04, +0.01]                    |
| estimated end + 2 min                                       | +0.54 [+0.43, +0.66]               | +0.87 [+0.72, +1.03]                    |
| estimated end + 5 min                                       | +0.68 [+0.55, +0.83]               | +1.15 [+0.96, +1.35]                    |
| estimated end + 10 min                                      | +0.77 [+0.63, +0.95]               | +1.44 [+1.21, +1.68]                    |
| clock-bound end + 1 min                                     | +0.82 [+0.67, +1.00]               | +1.32 [+1.12, +1.55]                    |
| rating-confirmed, else clock-bound + 1 min ("certain only") | +0.03 [+0.01, +0.05]               | +0.03 [+0.01, +0.06]                    |

## By test month (τ frozen)

| end-time rule                                               | test month   | F2 − B2              | fast vs slow         |
|:------------------------------------------------------------|:-------------|:---------------------|:---------------------|
| old state (every earlier game counts at once)               | 2017-06      | -3.64 [-4.47, -2.80] | -2.10 [-2.73, -1.45] |
| old state (every earlier game counts at once)               | 2017-07      | -3.61 [-4.37, -2.86] | -1.93 [-2.90, -1.12] |
| old state (every earlier game counts at once)               | 2017-08      | -3.06 [-3.89, -2.09] | -1.58 [-2.25, -0.96] |
| old state (every earlier game counts at once)               | 2017-09      | -3.57 [-4.39, -2.73] | -2.07 [-2.75, -1.42] |
| old state (every earlier game counts at once)               | 2017-10      | -4.51 [-5.09, -3.89] | -2.24 [-2.78, -1.73] |
| old state (every earlier game counts at once)               | 2017-11      | -4.07 [-4.84, -3.29] | -1.85 [-2.45, -1.30] |
| old state (every earlier game counts at once)               | 2017-12      | -3.66 [-4.60, -2.73] | -2.31 [-2.85, -1.71] |
| **finished, estimated end + 0 (primary)**                   | 2017-06      | -3.63 [-4.45, -2.79] | -2.08 [-2.72, -1.42] |
| **finished, estimated end + 0 (primary)**                   | 2017-07      | -3.61 [-4.36, -2.88] | -1.92 [-2.91, -1.13] |
| **finished, estimated end + 0 (primary)**                   | 2017-08      | -3.00 [-3.84, -2.03] | -1.52 [-2.15, -0.89] |
| **finished, estimated end + 0 (primary)**                   | 2017-09      | -3.57 [-4.43, -2.76] | -2.07 [-2.77, -1.43] |
| **finished, estimated end + 0 (primary)**                   | 2017-10      | -4.53 [-5.09, -3.91] | -2.25 [-2.80, -1.75] |
| **finished, estimated end + 0 (primary)**                   | 2017-11      | -4.08 [-4.87, -3.32] | -1.85 [-2.46, -1.29] |
| **finished, estimated end + 0 (primary)**                   | 2017-12      | -3.63 [-4.58, -2.70] | -2.27 [-2.83, -1.66] |
| estimated end + 2 min                                       | 2017-06      | -3.08 [-3.89, -2.32] | -1.16 [-1.67, -0.66] |
| estimated end + 2 min                                       | 2017-07      | -3.24 [-3.90, -2.50] | -1.19 [-1.94, -0.57] |
| estimated end + 2 min                                       | 2017-08      | -2.38 [-3.17, -1.45] | -0.61 [-1.11, -0.11] |
| estimated end + 2 min                                       | 2017-09      | -2.96 [-3.75, -2.20] | -1.13 [-1.69, -0.65] |
| estimated end + 2 min                                       | 2017-10      | -4.07 [-4.64, -3.42] | -1.44 [-1.85, -1.06] |
| estimated end + 2 min                                       | 2017-11      | -3.64 [-4.36, -2.94] | -1.06 [-1.49, -0.67] |
| estimated end + 2 min                                       | 2017-12      | -2.94 [-3.86, -2.03] | -1.32 [-1.70, -0.89] |
| estimated end + 5 min                                       | 2017-06      | -2.91 [-3.70, -2.14] | -0.84 [-1.25, -0.42] |
| estimated end + 5 min                                       | 2017-07      | -3.15 [-3.80, -2.38] | -0.94 [-1.43, -0.47] |
| estimated end + 5 min                                       | 2017-08      | -2.30 [-3.05, -1.42] | -0.42 [-0.85, -0.01] |
| estimated end + 5 min                                       | 2017-09      | -2.83 [-3.60, -2.08] | -0.87 [-1.34, -0.46] |
| estimated end + 5 min                                       | 2017-10      | -3.89 [-4.43, -3.27] | -1.09 [-1.43, -0.75] |
| estimated end + 5 min                                       | 2017-11      | -3.54 [-4.20, -2.86] | -0.79 [-1.15, -0.46] |
| estimated end + 5 min                                       | 2017-12      | -2.74 [-3.68, -1.81] | -1.02 [-1.37, -0.65] |
| estimated end + 10 min                                      | 2017-06      | -2.83 [-3.58, -2.12] | -0.60 [-0.95, -0.27] |
| estimated end + 10 min                                      | 2017-07      | -3.09 [-3.74, -2.39] | -0.69 [-1.00, -0.35] |
| estimated end + 10 min                                      | 2017-08      | -2.26 [-2.99, -1.42] | -0.24 [-0.55, +0.13] |
| estimated end + 10 min                                      | 2017-09      | -2.74 [-3.50, -1.98] | -0.57 [-0.94, -0.20] |
| estimated end + 10 min                                      | 2017-10      | -3.80 [-4.35, -3.16] | -0.82 [-1.10, -0.57] |
| estimated end + 10 min                                      | 2017-11      | -3.46 [-4.13, -2.80] | -0.49 [-0.82, -0.19] |
| estimated end + 10 min                                      | 2017-12      | -2.53 [-3.51, -1.59] | -0.57 [-0.84, -0.27] |
| clock-bound end + 1 min                                     | 2017-06      | -2.79 [-3.58, -2.06] | -0.66 [-0.99, -0.36] |
| clock-bound end + 1 min                                     | 2017-07      | -2.99 [-3.70, -2.23] | -0.65 [-0.97, -0.31] |
| clock-bound end + 1 min                                     | 2017-08      | -2.29 [-3.04, -1.46] | -0.41 [-0.76, -0.05] |
| clock-bound end + 1 min                                     | 2017-09      | -2.69 [-3.46, -1.95] | -0.67 [-1.09, -0.29] |
| clock-bound end + 1 min                                     | 2017-10      | -3.72 [-4.27, -3.09] | -0.95 [-1.24, -0.67] |
| clock-bound end + 1 min                                     | 2017-11      | -3.44 [-4.07, -2.76] | -0.68 [-1.01, -0.39] |
| clock-bound end + 1 min                                     | 2017-12      | -2.47 [-3.41, -1.57] | -0.74 [-1.07, -0.39] |
| rating-confirmed, else clock-bound + 1 min ("certain only") | 2017-06      | -3.63 [-4.43, -2.79] | -2.08 [-2.69, -1.43] |
| rating-confirmed, else clock-bound + 1 min ("certain only") | 2017-07      | -3.56 [-4.32, -2.81] | -1.87 [-2.86, -1.09] |
| rating-confirmed, else clock-bound + 1 min ("certain only") | 2017-08      | -3.06 [-3.90, -2.09] | -1.59 [-2.24, -0.97] |
| rating-confirmed, else clock-bound + 1 min ("certain only") | 2017-09      | -3.56 [-4.40, -2.73] | -2.06 [-2.75, -1.42] |
| rating-confirmed, else clock-bound + 1 min ("certain only") | 2017-10      | -4.46 [-5.03, -3.84] | -2.18 [-2.70, -1.68] |
| rating-confirmed, else clock-bound + 1 min ("certain only") | 2017-11      | -4.03 [-4.82, -3.26] | -1.80 [-2.40, -1.26] |
| rating-confirmed, else clock-bound + 1 min ("certain only") | 2017-12      | -3.57 [-4.51, -2.65] | -2.20 [-2.74, -1.61] |

_Provenance: `.venv/bin/python -m scripts.endtime_sensitivity`, seed 0, git a245163+uncommitted, run 2026-11-16 01:53._
