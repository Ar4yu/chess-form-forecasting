# Engine accuracy as a 'true strength' signal: full tables (EXPLORATORY, 2017 dev)

283,136 games evaluated by our Stockfish (see REP_PROGRESS for nodes and timing); 566,272 player-game accuracy observations. Expected accuracy fitted on August: accuracy points per 100 rating Blitz 1.41, Bullet 0.91, Classical 1.79.
Per-game accuracy residual SD 13.93 points; SD of players' true mean residual 2.73 points; shrinkage k = 26.1 games.

Test rows October–December: 2,149,630. Player has at least one earlier evaluated game: 99.1% (median 38 earlier evaluated games); opponent has one: 65.9%.

## Baseline F2all

| step                                                                           | pooled ×10⁻⁴ [95% two-way]   |
|:-------------------------------------------------------------------------------|:-----------------------------|
| + B0 coverage controls (has / log count of evaluated games) (vs previous step) | -0.89 [-1.17, -0.61]         |
| + B1 player's past accuracy state (shrunk + 14-day decayed) (vs previous step) | -0.61 [-0.87, -0.31]         |
| + B2 opponent's past accuracy state (vs previous step)                         | +0.02 [-0.06, +0.09]         |
| all blocks vs baseline                                                         | -1.48 [-1.89, -1.06]         |

| by    | value     |      rows | + B0 coverage controls (has / log count of evaluated games) (vs previous step)   | + B1 player's past accuracy state (shrunk + 14-day decayed) (vs previous step)   | + B2 opponent's past accuracy state (vs previous step)   | all blocks vs baseline   |
|:------|:----------|----------:|:---------------------------------------------------------------------------------|:---------------------------------------------------------------------------------|:---------------------------------------------------------|:-------------------------|
| month | 2017-10   |   703,475 | -0.47 [-0.89, +0.06]                                                             | -0.48 [-0.98, -0.02]                                                             | -0.02 [-0.10, +0.11]                                     | -0.96 [-1.59, -0.31]     |
| month | 2017-11   |   690,220 | -0.94 [-1.33, -0.57]                                                             | -0.66 [-1.13, -0.21]                                                             | +0.01 [-0.12, +0.16]                                     | -1.60 [-2.17, -0.99]     |
| month | 2017-12   |   755,935 | -1.24 [-1.75, -0.80]                                                             | -0.67 [-1.13, -0.26]                                                             | +0.06 [-0.06, +0.18]                                     | -1.84 [-2.59, -1.21]     |
| pool  | Blitz     | 1,084,616 | -0.23 [-0.46, +0.01]                                                             | -0.53 [-0.90, -0.19]                                                             | +0.02 [-0.07, +0.13]                                     | -0.74 [-1.25, -0.31]     |
| pool  | Bullet    |   615,380 | -0.82 [-1.43, -0.39]                                                             | -0.09 [-0.35, +0.15]                                                             | +0.00 [-0.13, +0.13]                                     | -0.91 [-1.54, -0.28]     |
| pool  | Classical |   449,634 | -2.56 [-3.51, -1.61]                                                             | -1.49 [-2.43, -0.63]                                                             | +0.03 [-0.11, +0.18]                                     | -4.03 [-5.31, -2.79]     |

### Where the accuracy gain sits (B1 vs B0, baseline F2)

| rows                                      |         n | B1 − B0 ×10⁻⁴ [two-way 95%, 300 draws]   |
|:------------------------------------------|----------:|:-----------------------------------------|
| player has < 30 earlier games in the pool |   132,455 | -8.99 [-10.56, -7.21]                    |
| 30–199                                    |   349,700 | -1.05 [-1.89, -0.19]                     |
| >= 200                                    | 1,667,475 | +0.15 [-0.11, +0.42]                     |
| Glicko RD >= 80 (unsettled)               |   437,189 | -3.33 [-4.18, -2.61]                     |
| RD 60–80                                  | 1,712,441 | +0.09 [-0.23, +0.39]                     |
| player has >= 5 evaluated earlier games   | 2,047,496 | -0.40 [-0.67, -0.15]                     |

## Baseline F2all+opp

| step                                                                           | pooled ×10⁻⁴ [95% two-way]   |
|:-------------------------------------------------------------------------------|:-----------------------------|
| + B0 coverage controls (has / log count of evaluated games) (vs previous step) | -0.84 [-1.12, -0.58]         |
| + B1 player's past accuracy state (shrunk + 14-day decayed) (vs previous step) | -0.60 [-0.87, -0.32]         |
| + B2 opponent's past accuracy state (vs previous step)                         | +0.02 [-0.06, +0.09]         |
| all blocks vs baseline                                                         | -1.43 [-1.84, -1.03]         |

| by    | value     |      rows | + B0 coverage controls (has / log count of evaluated games) (vs previous step)   | + B1 player's past accuracy state (shrunk + 14-day decayed) (vs previous step)   | + B2 opponent's past accuracy state (vs previous step)   | all blocks vs baseline   |
|:------|:----------|----------:|:---------------------------------------------------------------------------------|:---------------------------------------------------------------------------------|:---------------------------------------------------------|:-------------------------|
| month | 2017-10   |   703,475 | -0.44 [-0.83, +0.05]                                                             | -0.47 [-0.97, -0.03]                                                             | -0.02 [-0.11, +0.09]                                     | -0.93 [-1.53, -0.29]     |
| month | 2017-11   |   690,220 | -0.89 [-1.27, -0.54]                                                             | -0.66 [-1.12, -0.21]                                                             | +0.00 [-0.13, +0.15]                                     | -1.55 [-2.12, -0.95]     |
| month | 2017-12   |   755,935 | -1.17 [-1.67, -0.75]                                                             | -0.68 [-1.15, -0.29]                                                             | +0.07 [-0.06, +0.18]                                     | -1.78 [-2.49, -1.18]     |
| pool  | Blitz     | 1,084,616 | -0.19 [-0.39, +0.03]                                                             | -0.51 [-0.89, -0.18]                                                             | +0.02 [-0.09, +0.13]                                     | -0.69 [-1.18, -0.27]     |
| pool  | Bullet    |   615,380 | -0.75 [-1.32, -0.37]                                                             | -0.13 [-0.44, +0.14]                                                             | +0.01 [-0.09, +0.11]                                     | -0.86 [-1.46, -0.28]     |
| pool  | Classical |   449,634 | -2.54 [-3.49, -1.60]                                                             | -1.48 [-2.42, -0.63]                                                             | +0.03 [-0.10, +0.18]                                     | -3.99 [-5.26, -2.76]     |

## Weights (baseline F2, full model, mean over origins)

| pool      |   n_fit |   own_has |   own_logn |   opp_has |   opp_logn |   own_acc |   own_dec |   opp_acc |   opp_dec |
|:----------|--------:|----------:|-----------:|----------:|-----------:|----------:|----------:|----------:|----------:|
| Blitz     |  654100 |    0.0222 |     0.0118 |   -0.0092 |    -0.0049 |    0.0041 |    0.0073 |   -0.0087 |    0.0002 |
| Bullet    |  383770 |    0.0988 |     0.0112 |   -0.0162 |    -0.0034 |    0.0024 |    0.0011 |   -0.0077 |    0.0025 |
| Classical |  288902 |    0.1721 |     0.0262 |   -0.0507 |     0.0128 |   -0.0032 |    0.0193 |    0.0064 |   -0.0098 |

SD of the player's shrunk accuracy state on test rows: 1.87 accuracy points (≈ 163 rating points of 'implied minus actual').

