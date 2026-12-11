# C4: the finished-games-only state (EXPLORATORY: June–December 2017)

A game's surprise now enters the state only once the game has ended (estimated end = start + clock time used). **No game is dropped and every test game is scored.** Time forfeits and resignations are ordinary results (32.4% of rows end by time forfeit). τ frozen at 30 minutes and 2 days; models fitted on all months before each test month.

## How many rows change

- rows (all months): 5,643,241; rows whose state changes: **59,762 (1.06%)**
- test rows (June–December): 4,531,749; changed: 44,757 (0.99%)
- still-running games found at the largest look-back checked (60 games back): 0 (0 means the look-back was long enough)
- brute-force check (double loop over 25,124 rows of 300 random player-pools): largest absolute difference 9.3e-07
- on changed test rows, mean absolute change in the fast state 0.379, in the slow state 0.475; mean absolute change in F2's forecast on those rows 0.93 percentage points

## Log-loss differences, all test rows (×10⁻⁴ nats per game; negative = the first is better; 95% player-bootstrap intervals)

| test month   |      rows | F2 (old state) − B2   | F2 (finished-only) − B2   | finished-only − old   | fast vs slow, old state (PREREG H1 quantity)   | fast vs slow, finished-only   |
|:-------------|----------:|:----------------------|:--------------------------|:----------------------|:-----------------------------------------------|:------------------------------|
| 2017-06      |   558,538 | -3.64 [-4.47, -2.80]  | -3.63 [-4.45, -2.79]      | +0.01 [-0.06, +0.08]  | -2.10 [-2.73, -1.45]                           | -2.08 [-2.72, -1.42]          |
| 2017-07      |   586,281 | -3.61 [-4.37, -2.86]  | -3.61 [-4.36, -2.88]      | -0.00 [-0.08, +0.07]  | -1.93 [-2.90, -1.12]                           | -1.92 [-2.91, -1.13]          |
| 2017-08      |   609,585 | -3.06 [-3.89, -2.09]  | -3.00 [-3.84, -2.03]      | +0.06 [+0.00, +0.12]  | -1.58 [-2.25, -0.96]                           | -1.52 [-2.15, -0.89]          |
| 2017-09      |   627,715 | -3.57 [-4.39, -2.73]  | -3.57 [-4.43, -2.76]      | -0.01 [-0.06, +0.04]  | -2.07 [-2.75, -1.42]                           | -2.07 [-2.77, -1.43]          |
| 2017-10      |   703,475 | -4.51 [-5.09, -3.89]  | -4.53 [-5.09, -3.91]      | -0.01 [-0.07, +0.04]  | -2.24 [-2.78, -1.73]                           | -2.25 [-2.80, -1.75]          |
| 2017-11      |   690,220 | -4.07 [-4.84, -3.29]  | -4.08 [-4.87, -3.32]      | -0.02 [-0.06, +0.03]  | -1.85 [-2.45, -1.30]                           | -1.85 [-2.46, -1.29]          |
| 2017-12      |   755,935 | -3.66 [-4.60, -2.73]  | -3.63 [-4.58, -2.70]      | +0.03 [-0.01, +0.07]  | -2.31 [-2.85, -1.71]                           | -2.27 [-2.83, -1.66]          |
| pooled       | 4,531,749 | -3.75 [-4.17, -3.30]  | -3.74 [-4.15, -3.29]      | +0.01 [-0.01, +0.03]  | -2.02 [-2.37, -1.74]                           | -2.01 [-2.35, -1.72]          |

## The same, only on the rows whose state changed

| test month   |   rows | F2 (old state) − B2   | F2 (finished-only) − B2   | finished-only − old   | fast vs slow, old state (PREREG H1 quantity)   | fast vs slow, finished-only   |
|:-------------|-------:|:----------------------|:--------------------------|:----------------------|:-----------------------------------------------|:------------------------------|
| pooled       | 44,757 | -4.29 [-7.41, -1.08]  | -3.47 [-5.98, -1.10]      | +0.82 [-1.15, +2.91]  | -3.76 [-6.68, -0.69]                           | -2.37 [-4.44, -0.34]          |

## Fitted weights (mean over the 7 origins)

| pool      | state   |   fast weight |   slow weight |
|:----------|:--------|--------------:|--------------:|
| Blitz     | new     |       +0.0850 |       -0.0327 |
| Blitz     | old     |       +0.0855 |       -0.0327 |
| Bullet    | new     |       +0.0385 |       -0.0247 |
| Bullet    | old     |       +0.0386 |       -0.0247 |
| Classical | new     |       +0.1921 |       -0.0231 |
| Classical | old     |       +0.1901 |       -0.0230 |

Pooled log-loss: B2 0.64606, slow_old 0.64589, two_old 0.64569, slow_new 0.64589, two_new 0.64569.

_Provenance: `.venv/bin/python -m scripts.finished_state`, seed 0, git 4dc2d27, run 2026-11-15 01:12._
