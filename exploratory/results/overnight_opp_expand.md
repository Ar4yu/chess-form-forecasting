# OPP step 2: opponent form from rebuilt opponent histories (EXPLORATORY, 2017 dev)

Raw dumps streamed: 2017-05 (11,693,919 games; Lichess publishes 11,693,919), 2017-06 (11,512,600 games; Lichess publishes 11,512,600), 2017-07 (12,080,314 games; Lichess publishes 12,080,314).
Test months: 2017-06, 2017-07. Opponent states exist from May, so June is fitted on May (rows from 8 May) and July on May–June. Pools Blitz, Bullet, Classical; τ frozen at 30 min and 2 days.

## Coverage

| month   |   cohort rows | covered   |
|:--------|--------------:|:----------|
| 2017-05 |       561,955 | 100.0000% |
| 2017-06 |       558,538 | 100.0000% |
| 2017-07 |       586,281 | 100.0000% |

Validation: 28,146 test rows whose opponent is also sampled: |stream fast − cohort fast| max 0.0e+00, |stream slow − cohort slow| max 1.4e-06 (median 0.0e+00; the stream history starts 1 May, the cohort's 1 April).

## Log-loss differences on covered test rows (×10⁻⁴ nats per player-game)

| comparison (negative = first is better)                     | pooled ×10⁻⁴ [95% two-way]   |   SE |   2017-06 |   2017-07 |
|:------------------------------------------------------------|:-----------------------------|-----:|----------:|----------:|
| F2all − B2all (the paper's own-form gain, these rows)       | -3.62 [-4.49, -2.68]         | 0.47 |     -3.63 |     -3.61 |
| **F2all+opp − F2all** (paper's F2 + opponent's two states)  | -3.71 [-4.57, -2.88]         | 0.44 |     -2.99 |     -4.39 |
| F2all+opp+int − F2all+opp (own×opponent products)           | +0.13 [-0.01, +0.27]         | 0.07 |      0.23 |      0.04 |
| F2+opp − F2 (both refitted on the opponent-state months)    | -3.70 [-4.59, -2.86]         | 0.44 |     -2.91 |     -4.46 |
| diff − F2 (own minus opponent)                              | -3.82 [-4.66, -3.01]         | 0.42 |     -3.11 |     -4.5  |
| diff+int − diff (products)                                  | +0.14 [-0.01, +0.29]         | 0.07 |      0.24 |      0.04 |
| F2+opp − diff (free opponent weights vs equal-and-opposite) | +0.12 [-0.01, +0.24]         | 0.06 |      0.19 |      0.05 |
| F2 (refit on May / May–June) − F2all                        | -0.04 [-0.23, +0.16]         | 0.1  |     -0.17 |      0.09 |

## Headline comparison by subgroup

| rows                                          |         n | F2all+opp − F2all ×10⁻⁴ [95% two-way, 300 draws]   |
|:----------------------------------------------|----------:|:---------------------------------------------------|
| pool Blitz                                    |   570,643 | -4.35 [-5.61, -3.14]                               |
| pool Bullet                                   |   301,126 | -3.76 [-5.35, -1.90]                               |
| pool Classical                                |   273,050 | -2.31 [-3.91, -0.94]                               |
| opponent has < 20 earlier games in the stream |    68,282 | -1.66 [-3.59, +0.09]                               |
| opponent has >= 20                            | 1,076,537 | -3.84 [-4.70, -2.88]                               |
| opponent also sampled (both-sampled games)    |    28,146 | -4.08 [-9.47, +0.87]                               |

## Fitted weights (one value per origin: June / July)

| model         | pool      |   fit rows (last origin) | own fast        | own slow        | opp fast        | opp slow        | diff fast       | diff slow       | a (offset)      | own×opp fast    | own×opp slow    |
|:--------------|:----------|-------------------------:|:----------------|:----------------|:----------------|:----------------|:----------------|:----------------|:----------------|:----------------|:----------------|
| F2            | Blitz     |                  490,608 | +0.078 / +0.078 | -0.032 / -0.033 | nan             | nan             | nan             | nan             | nan             | nan             | nan             |
| F2            | Bullet    |                  257,473 | +0.037 / +0.047 | -0.018 / -0.023 | nan             | nan             | nan             | nan             | nan             | nan             | nan             |
| F2            | Classical |                  245,977 | +0.179 / +0.192 | -0.019 / -0.026 | nan             | nan             | nan             | nan             | nan             | nan             | nan             |
| F2+opp        | Blitz     |                  490,608 | +0.070 / +0.070 | -0.032 / -0.033 | -0.087 / -0.088 | +0.036 / +0.035 | nan             | nan             | nan             | nan             | nan             |
| F2+opp        | Bullet    |                  257,473 | +0.033 / +0.045 | -0.019 / -0.024 | -0.048 / -0.035 | +0.027 / +0.025 | nan             | nan             | nan             | nan             | nan             |
| F2+opp        | Classical |                  245,977 | +0.159 / +0.169 | -0.019 / -0.025 | -0.140 / -0.151 | +0.028 / +0.023 | nan             | nan             | nan             | nan             | nan             |
| diff          | Blitz     |                  490,608 | nan             | nan             | nan             | nan             | +0.078 / +0.079 | -0.034 / -0.034 | nan             | nan             | nan             |
| diff          | Bullet    |                  257,473 | nan             | nan             | nan             | nan             | +0.039 / +0.040 | -0.023 / -0.024 | nan             | nan             | nan             |
| diff          | Classical |                  245,977 | nan             | nan             | nan             | nan             | +0.149 / +0.160 | -0.023 / -0.024 | nan             | nan             | nan             |
| F2all+opp     | Blitz     |                  490,608 | nan             | nan             | -0.085 / -0.086 | +0.036 / +0.034 | nan             | nan             | +0.002 / -0.000 | nan             | nan             |
| F2all+opp     | Bullet    |                  257,473 | nan             | nan             | -0.047 / -0.036 | +0.028 / +0.025 | nan             | nan             | +0.001 / +0.000 | nan             | nan             |
| F2all+opp     | Classical |                  245,977 | nan             | nan             | -0.133 / -0.145 | +0.027 / +0.023 | nan             | nan             | -0.005 / -0.003 | nan             | nan             |
| F2all+opp+int | Blitz     |                  490,608 | nan             | nan             | -0.084 / -0.085 | +0.036 / +0.034 | nan             | nan             | +0.001 / -0.001 | -0.019 / -0.019 | +0.001 / +0.001 |
| F2all+opp+int | Bullet    |                  257,473 | nan             | nan             | -0.047 / -0.036 | +0.028 / +0.025 | nan             | nan             | +0.001 / +0.001 | -0.002 / +0.004 | +0.000 / -0.000 |
| F2all+opp+int | Classical |                  245,977 | nan             | nan             | -0.129 / -0.143 | +0.027 / +0.023 | nan             | nan             | -0.006 / -0.003 | -0.071 / -0.038 | +0.009 / -0.000 |

## In plain units

- F2all+opp opponent weights (mean over pools and origins): fast -0.089, slow +0.029. In F2+opp: own fast +0.091, own slow -0.025, opp fast -0.091, opp slow +0.029.
- SD of the opponent's state: fast 0.567, slow 1.880. One SD hotter opponent: about 1.26 (fast) and 1.36 (slow) expected-score points near an even game (≈ 11.3 and 12.3 Blitz rating points).
- Mean |forecast change| from adding the opponent's states to the paper's F2: 0.87 points (90th pct 1.98).

_Provenance: `.venv/bin/python -m scripts.opp_expand fit`, seed 0, git 97f3f8c+uncommitted, run 2026-12-01 00:24._
