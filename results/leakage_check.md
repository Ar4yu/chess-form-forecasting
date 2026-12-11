# Leakage checks (EXPLORATORY; 2017 data only)

### 1. Ratings are pre-game

Consecutive games of one player in one pool: 5,609,982 pairs. Rating at game k+1 = rating at game k + game k's rating change in **98.89%** of pairs. Rating at game k+1 = rating at game k (what we would see if the stored rating already included game k's change): 1.20%. The stored rating is the rating before the game.

### 2. Time-travel test of the form state

3,000 random players (972,431 rows, all pools, all 17 time scales). Results from a random cut time onwards were replaced by random numbers. Largest change in the state at the 481,486 games up to the cut: **0.0e+00**. Share of later games whose state changed: 100.0% (as it should: they can see the scrambled games).

### 3. Earlier games still running at the start

Rows for which an earlier game in the same pool had not ended at this game's start (end = start + clock time used by both sides): **1.06%** (59,762 rows). This was a real, if small, look-ahead in the state used up to 15 Nov. **Since 16 Nov 2026 the primary state is finished-games-only:** a game enters the state only once its estimated end has passed, and every game is still scored. The time-travel test above and every F2 number below use that state. Sensitivity to the end-time estimate: `results/endtime_sensitivity.md`.

### 4. Model fitting uses earlier months only

| test month | settings chosen on | fitted on |
|---|---|---|
| 2017-06 | 2017-05 | 2017-04 to 2017-04 (then refitted with 2017-05 added) |
| 2017-07 | 2017-06 | 2017-04 to 2017-05 (then refitted with 2017-06 added) |
| 2017-08 | 2017-07 | 2017-04 to 2017-06 (then refitted with 2017-07 added) |
| 2017-09 | 2017-08 | 2017-04 to 2017-07 (then refitted with 2017-08 added) |
| 2017-10 | 2017-09 | 2017-04 to 2017-08 (then refitted with 2017-09 added) |
| 2017-11 | 2017-10 | 2017-04 to 2017-09 (then refitted with 2017-10 added) |
| 2017-12 | 2017-11 | 2017-04 to 2017-10 (then refitted with 2017-11 added) |

The form residuals come from a B2 fitted on April 2017 only, which precedes every test month.

### 5. Baseline B4: the opponent's rating deviation

### 5a. When does B4 fall back to the pool median for the opponent's RD?

| result of this game | share of rows using the fallback | rows |
|---|---|---|
| draw | 34.81% | 212,110 |
| expected result | 2.15% | 3,245,718 |
| upset | 0.00% | 2,044,900 |

The inversion needs a large enough surprise in this game, so it fails mostly when the expected result happened. The RD value therefore depends on the result of the game being forecast.

### 5b. B4 refitted with an opponent RD that uses nothing from this game

Same 4,531,749 test rows (June–December 2017) and rolling origins. Log-loss differences ×10⁻⁴, two-way (player × opponent) bootstrap, 500 resamples, seed 0. Pooled log-loss: B2 0.64606, B4 0.64583, B4safe 0.64596, form2 0.64570.

| comparison | ×10⁻⁴ | 95% interval |
|---|---|---|
| B4 − B2 (as in the checkpoint) | -2.31 | [-2.54, -2.07] |
| B4-safe − B2 | -1.02 | [-1.18, -0.88] |
| B4 − B4-safe (the leak, if any) | -1.29 | [-1.45, -1.11] |
| F2 − B4 (as in the checkpoint) | -1.29 | [-1.91, -0.66] |
| F2 − B4-safe | -2.57 | [-3.14, -1.96] |

_Provenance: `.venv/bin/python -m scripts.leakage_check`, seed 0, git a245163+uncommitted, run 2026-11-16 01:44._
