# Two-way intervals for the primary fast-state comparison and the end-time table (EXPLORATORY: June–December 2017)

Instructor feedback (25 Nov 2026): complete the two-way uncertainty for the primary fast-state comparison and explain how repeated player/opponent roles and games with two sampled players are handled. This file does both.

**The quantity.** The *fast state on top of the slow state*: mean over test rows of log-loss(two-state filter) − log-loss(slow-only filter), expected-score log-loss with a draw coded ½, τ frozen at 30 min and 2 days, fitted on the rolling origins (each test month scored by fits on earlier months). It is the 2017 version of H1. Negative = the fast state helps. Units: ×10⁻⁴ nats per player-game. Per-row losses are rebuilt with exactly the code path of `scripts.endtime_sensitivity` (point estimates agree with `results/endtime_sensitivity.md` to the digits shown) and cached in `data/endtime_rowlosses.parquet`.

**The data's dependence structure.** 4,531,749 test rows (one per cohort player per game), 15,150 cohort players, 315,372 distinct usernames in either role. 113,800 rows (2.51%) are games with **two sampled players**: 56,900 games, each present twice, once from each side. 7,771 cohort players also appear as the *opponent* in another cohort player's rows: those are the usernames with **repeated roles**.

## How the two complications are handled

- **One weight per username, whatever its role.** In every resample each username draws one weight u ~ Poisson(1). A row (player A, opponent B) gets weight u(A)·u(B) (the product-weight bootstrap of Owen and Eckles 2012). A cohort player who is also somebody else's opponent carries the *same* u in both roles, so everything that involves that person (their own games and the games in which they are the opponent) is up- or down-weighted together. That is the adaptation: the textbook crossed design would give the row role and the column role independent weights (variant R below).
- **A game with two sampled players moves as one unit.** Its two rows are (A, B) and (B, A). Both get u(A)·u(B), the identical weight, so in every resample the game is in or out (or doubled) as a whole. It is never split, and its two near-mirror rows can never be treated as two independent observations.
- **The estimand still counts both rows.** PREREG defines H1 as the mean over scored test rows, and a shared game really is two forecasts, one for each player. Variants H and G below change the estimand so that each shared game counts once, to show this choice does not matter.
- **Opponents outside the sample** (97.5% of opponents) get their own weight too, so all games against one outside opponent move together.

## The primary comparison, five ways

| interval                                                                 | fast on top of slow ×10⁻⁴ [95%]   |   width vs (P) |   bootstrap SE ×10⁻⁴ |
|:-------------------------------------------------------------------------|:----------------------------------|---------------:|---------------------:|
| (P) player bootstrap                                                     | -2.01 [-2.33, -1.70]              |           1    |                0.161 |
| **(T) two-way, one weight per username (primary)**                       | **-2.01 [-2.39, -1.58]**          |           1.27 |                0.209 |
| (R) two-way, separate weights per role                                   | -2.01 [-2.42, -1.57]              |           1.33 |                0.212 |
| (H) two-way, each two-sampled-player game counted once (rows weighted ½) | -2.00 [-2.39, -1.57]              |           1.29 |                0.209 |
| (G) two-way, one row per two-sampled-player game (hash of game id)       | -2.00 [-2.38, -1.57]              |           1.27 |                0.209 |

Against the frozen no-form margin m = 0.168×10⁻⁴ (`results/prereg_frozen.json`), the H1-style statistic z = (estimate + m) / SE is **-8.8** with the two-way SE (one-sided p = 6.1e-19) and -11.4 with the player-only SE. The point estimate is 12 times the margin. This uses τ chosen on pooled 2017 validation months that overlap these test months, so it is mildly optimistic (draft Limitations).

Check: mode T reproduces `src.bootstrap.twoway_bootstrap` (the function `scripts/final_test.py` uses) on the same column, seed and resample count: **identical**.

The same five ways for F2 − B2 (τ frozen):

| interval                      | F2 − B2 ×10⁻⁴ [95%]      |
|:------------------------------|:-------------------------|
| (P) player bootstrap          | -3.74 [-4.15, -3.29]     |
| **(T) two-way (primary)**     | **-3.74 [-4.27, -3.19]** |
| (R) separate role weights     | -3.74 [-4.23, -3.16]     |
| (H) shared games counted once | -3.73 [-4.26, -3.17]     |
| (G) one row per shared game   | -3.71 [-4.26, -3.14]     |

## The end-time table with two-way intervals (plan item E2)

Every rule scores the same test rows. Two-way = mode T. The player-only column is the old interval, recomputed here with 1,000 resamples (the old file used 500, so the last digit can differ).

| end-time rule                                 | fast on top of slow (τ frozen), two-way   | player-only (old)    |   width two-way / player | months < 0   | F2 − B2 (τ frozen), two-way   | F2 − B2 (fast τ re-chosen), two-way   |
|:----------------------------------------------|:------------------------------------------|:---------------------|-------------------------:|:-------------|:------------------------------|:--------------------------------------|
| old state (every earlier game counts at once) | -2.02 [-2.41, -1.59]                      | -2.02 [-2.35, -1.71] |                     1.29 | 7 of 7       | -3.75 [-4.28, -3.18]          | -3.64 [-4.19, -3.07]                  |
| **estimated end (primary)**                   | -2.01 [-2.39, -1.58]                      | -2.01 [-2.33, -1.70] |                     1.27 | 7 of 7       | -3.74 [-4.27, -3.19]          | -3.62 [-4.16, -3.07]                  |
| rating-confirmed, else clock-bound + 1 min    | -1.98 [-2.36, -1.55]                      | -1.98 [-2.30, -1.67] |                     1.31 | 7 of 7       | -3.72 [-4.25, -3.16]          | -3.60 [-4.14, -3.05]                  |
| estimated end + 2 min                         | -1.14 [-1.42, -0.84]                      | -1.14 [-1.38, -0.93] |                     1.31 | 7 of 7       | -3.21 [-3.72, -2.63]          | -3.14 [-3.65, -2.56]                  |
| estimated end + 5 min                         | -0.86 [-1.10, -0.60]                      | -0.86 [-1.04, -0.69] |                     1.45 | 7 of 7       | -3.07 [-3.58, -2.51]          | -3.04 [-3.56, -2.47]                  |
| estimated end + 10 min                        | -0.57 [-0.77, -0.35]                      | -0.57 [-0.71, -0.43] |                     1.49 | 7 of 7       | -2.97 [-3.46, -2.42]          | -2.99 [-3.49, -2.43]                  |
| clock-bound end + 1 min                       | -0.69 [-0.89, -0.47]                      | -0.69 [-0.85, -0.54] |                     1.36 | 7 of 7       | -2.92 [-3.43, -2.37]          | -2.95 [-3.45, -2.38]                  |

### Paired differences against the primary rule (same rows, same two-way draws)

| end-time rule                                 | F2 − B2, this rule minus primary (two-way)   | fast on top of slow, this rule minus primary (two-way)   |
|:----------------------------------------------|:---------------------------------------------|:---------------------------------------------------------|
| old state (every earlier game counts at once) | -0.01 [-0.05, +0.03]                         | -0.02 [-0.05, +0.02]                                     |
| rating-confirmed, else clock-bound + 1 min    | +0.03 [-0.01, +0.06]                         | +0.03 [-0.01, +0.07]                                     |
| estimated end + 2 min                         | +0.54 [+0.37, +0.70]                         | +0.87 [+0.64, +1.07]                                     |
| estimated end + 5 min                         | +0.68 [+0.48, +0.87]                         | +1.15 [+0.87, +1.40]                                     |
| estimated end + 10 min                        | +0.77 [+0.55, +0.99]                         | +1.44 [+1.10, +1.73]                                     |
| clock-bound end + 1 min                       | +0.82 [+0.59, +1.04]                         | +1.32 [+1.03, +1.58]                                     |

## By test month, primary rule

| test month   |    rows | fast on top of slow, two-way   | same, player-only    | F2 − B2 (τ frozen), two-way   |
|:-------------|--------:|:-------------------------------|:---------------------|:------------------------------|
| 2017-06      | 558,538 | -2.08 [-3.06, -1.13]           | -2.08 [-2.76, -1.45] | -3.63 [-4.86, -2.38]          |
| 2017-07      | 586,281 | -1.92 [-3.17, -0.81]           | -1.92 [-2.96, -1.09] | -3.61 [-4.81, -2.39]          |
| 2017-08      | 609,585 | -1.52 [-2.41, -0.58]           | -1.52 [-2.11, -0.93] | -3.00 [-4.28, -1.66]          |
| 2017-09      | 627,715 | -2.07 [-3.14, -1.11]           | -2.07 [-2.82, -1.42] | -3.57 [-4.78, -2.29]          |
| 2017-10      | 703,475 | -2.25 [-3.09, -1.43]           | -2.25 [-2.78, -1.74] | -4.53 [-5.53, -3.48]          |
| 2017-11      | 690,220 | -1.85 [-2.74, -0.95]           | -1.85 [-2.44, -1.31] | -4.08 [-5.24, -2.92]          |
| 2017-12      | 755,935 | -2.27 [-3.11, -1.41]           | -2.27 [-2.89, -1.69] | -3.63 [-4.76, -2.35]          |

## What this changes (computed)

- Primary comparison: two-way interval -2.01 [-2.39, -1.58] against player-only -2.01 [-2.33, -1.70]; the two-way interval is 1.27 times as wide. Tying a username's two roles (T vs R) changes the width by a factor 0.95; counting each shared game once (H, G) moves the point estimate by +0.009 and +0.007 ×10⁻⁴.
- End-time table: two-way widths are 1.27 to 1.49 times the player-only widths. Rules whose two-way interval for the fast state on top of slow includes zero: none.
- The two smallest rows, upper ends of their two-way intervals, to compare with the margin m = 0.168: estimated end + 10 min: -0.35, clock-bound end + 1 min: -0.47 (×10⁻⁴). The margin was simulated under the primary rule only, so this comparison is indicative.

_Provenance: `.venv/bin/python -m scripts.twoway_primary report`, seed 0, git ce4c453+uncommitted, run 2026-11-29 14:53._
