# Volatility (optional part E): full tables (EXPLORATORY, 2017 dev)

Volatility = shrunk 7-day decayed RMS of the player's own score residuals in the pool (k = 10). Raw version mean 0.467, SD 0.024 (score units). Primary (Pearson) version: mean 0.978, SD 0.045 (units of a binomial SD; 1 = as noisy as a coin with p).

## E1, baseline F2all

| step                                                                                                                              | pooled ×10⁻⁴ [95% two-way]   |
|:----------------------------------------------------------------------------------------------------------------------------------|:-----------------------------|
| + E0 controls: cubic rating difference, recent activity, activity × difference (vs previous step)                                 | -1.47 [-1.84, -1.09]         |
| + E0b control: player's own Glicko RD (safe replay) and RD × difference (vs previous step)                                        | -3.51 [-3.98, -3.06]         |
| + E1 volatility (Pearson, around own mean) and × rating difference (vs previous step)                                             | -1.38 [-2.05, -0.89]         |
| + E1b raw RMS residual and × rating difference (vs previous step)                                                                 | -0.79 [-1.16, -0.48]         |
| + Z DIAGNOSTIC ONLY (post-game information, not a feature): opponent RD implied from this game's rating change (vs previous step) | -5.83 [-6.52, -5.09]         |
| all blocks vs baseline                                                                                                            | -12.98 [-14.21, -11.71]      |

| by    | value     |      rows | + E0 controls: cubic rating difference, recent activity, activity × difference (vs previous step)   | + E0b control: player's own Glicko RD (safe replay) and RD × difference (vs previous step)   | + E1 volatility (Pearson, around own mean) and × rating difference (vs previous step)   | + E1b raw RMS residual and × rating difference (vs previous step)   | + Z DIAGNOSTIC ONLY (post-game information, not a feature): opponent RD implied from this game's rating change (vs previous step)   | all blocks vs baseline   |
|:------|:----------|----------:|:----------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------|:--------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------------------------|:-------------------------|
| month | 2017-07   |   586,281 | -1.08 [-1.98, -0.17]                                                                                | -2.28 [-3.11, -1.53]                                                                         | -1.17 [-2.65, -0.04]                                                                    | -0.70 [-1.22, -0.12]                                                | -4.33 [-5.57, -2.92]                                                                                                                | -9.55 [-11.98, -7.21]    |
| month | 2017-08   |   609,585 | -0.70 [-1.50, +0.12]                                                                                | -2.02 [-2.88, -1.00]                                                                         | -2.24 [-4.14, -0.62]                                                                    | -0.90 [-1.55, -0.15]                                                | -4.13 [-5.29, -2.86]                                                                                                                | -10.00 [-12.81, -7.07]   |
| month | 2017-09   |   627,715 | -2.02 [-2.75, -1.22]                                                                                | -2.80 [-3.69, -1.92]                                                                         | -1.72 [-3.22, -0.61]                                                                    | -1.07 [-1.82, -0.44]                                                | -5.27 [-6.76, -3.86]                                                                                                                | -12.89 [-15.83, -10.54]  |
| month | 2017-10   |   703,475 | -1.52 [-2.36, -0.79]                                                                                | -3.41 [-4.17, -2.68]                                                                         | -1.16 [-1.94, -0.52]                                                                    | -0.76 [-1.23, -0.25]                                                | -6.21 [-7.74, -4.80]                                                                                                                | -13.06 [-15.09, -10.92]  |
| month | 2017-11   |   690,220 | -1.43 [-2.23, -0.75]                                                                                | -4.40 [-5.40, -3.56]                                                                         | -0.46 [-1.17, +0.04]                                                                    | -0.58 [-1.04, -0.19]                                                | -7.04 [-8.54, -5.43]                                                                                                                | -13.91 [-16.44, -11.52]  |
| month | 2017-12   |   755,935 | -1.92 [-2.77, -1.08]                                                                                | -5.53 [-6.56, -4.40]                                                                         | -1.63 [-2.96, -0.62]                                                                    | -0.78 [-1.38, -0.31]                                                | -7.35 [-8.86, -5.76]                                                                                                                | -17.20 [-20.25, -14.40]  |
| pool  | Blitz     | 1,985,631 | -1.24 [-1.72, -0.78]                                                                                | -1.91 [-2.27, -1.51]                                                                         | -1.20 [-1.73, -0.75]                                                                    | -0.70 [-1.24, -0.29]                                                | -3.93 [-4.68, -3.22]                                                                                                                | -8.99 [-10.35, -7.65]    |
| pool  | Bullet    | 1,128,379 | -1.65 [-2.35, -0.98]                                                                                | -6.33 [-7.42, -5.27]                                                                         | -0.82 [-1.57, -0.15]                                                                    | -1.01 [-1.72, -0.44]                                                | -9.43 [-11.42, -7.57]                                                                                                               | -19.24 [-21.57, -17.06]  |
| pool  | Classical |   859,201 | -1.76 [-2.63, -1.04]                                                                                | -3.49 [-4.46, -2.60]                                                                         | -2.55 [-4.89, -1.14]                                                                    | -0.71 [-1.14, -0.29]                                                | -5.47 [-6.69, -4.29]                                                                                                                | -13.99 [-17.68, -11.70]  |

## E1, baseline F2all+opp

| step                                                                                                                              | pooled ×10⁻⁴ [95% two-way]   |
|:----------------------------------------------------------------------------------------------------------------------------------|:-----------------------------|
| + E0 controls: cubic rating difference, recent activity, activity × difference (vs previous step)                                 | -1.41 [-1.79, -1.05]         |
| + E0b control: player's own Glicko RD (safe replay) and RD × difference (vs previous step)                                        | -3.49 [-3.97, -3.05]         |
| + E1 volatility (Pearson, around own mean) and × rating difference (vs previous step)                                             | -1.38 [-2.04, -0.89]         |
| + E1b raw RMS residual and × rating difference (vs previous step)                                                                 | -0.76 [-1.11, -0.47]         |
| + Z DIAGNOSTIC ONLY (post-game information, not a feature): opponent RD implied from this game's rating change (vs previous step) | -5.93 [-6.63, -5.19]         |
| all blocks vs baseline                                                                                                            | -12.97 [-14.20, -11.68]      |

| by    | value     |      rows | + E0 controls: cubic rating difference, recent activity, activity × difference (vs previous step)   | + E0b control: player's own Glicko RD (safe replay) and RD × difference (vs previous step)   | + E1 volatility (Pearson, around own mean) and × rating difference (vs previous step)   | + E1b raw RMS residual and × rating difference (vs previous step)   | + Z DIAGNOSTIC ONLY (post-game information, not a feature): opponent RD implied from this game's rating change (vs previous step)   | all blocks vs baseline   |
|:------|:----------|----------:|:----------------------------------------------------------------------------------------------------|:---------------------------------------------------------------------------------------------|:----------------------------------------------------------------------------------------|:--------------------------------------------------------------------|:------------------------------------------------------------------------------------------------------------------------------------|:-------------------------|
| month | 2017-07   |   586,281 | -1.00 [-1.85, -0.11]                                                                                | -2.28 [-3.07, -1.53]                                                                         | -1.17 [-2.67, -0.06]                                                                    | -0.66 [-1.17, -0.12]                                                | -4.42 [-5.67, -2.99]                                                                                                                | -9.53 [-12.02, -7.22]    |
| month | 2017-08   |   609,585 | -0.81 [-1.65, -0.00]                                                                                | -2.01 [-2.89, -1.02]                                                                         | -2.21 [-4.11, -0.61]                                                                    | -0.82 [-1.39, -0.11]                                                | -4.23 [-5.40, -2.94]                                                                                                                | -10.09 [-12.68, -7.25]   |
| month | 2017-09   |   627,715 | -1.98 [-2.73, -1.13]                                                                                | -2.80 [-3.72, -1.91]                                                                         | -1.71 [-3.24, -0.60]                                                                    | -1.05 [-1.76, -0.45]                                                | -5.34 [-6.86, -3.90]                                                                                                                | -12.87 [-15.65, -10.64]  |
| month | 2017-10   |   703,475 | -1.44 [-2.22, -0.70]                                                                                | -3.39 [-4.16, -2.65]                                                                         | -1.14 [-1.93, -0.50]                                                                    | -0.72 [-1.18, -0.23]                                                | -6.31 [-7.83, -4.89]                                                                                                                | -13.00 [-15.05, -10.83]  |
| month | 2017-11   |   690,220 | -1.34 [-2.16, -0.64]                                                                                | -4.38 [-5.36, -3.56]                                                                         | -0.46 [-1.17, +0.03]                                                                    | -0.55 [-0.97, -0.17]                                                | -7.16 [-8.69, -5.53]                                                                                                                | -13.89 [-16.44, -11.52]  |
| month | 2017-12   |   755,935 | -1.78 [-2.59, -0.99]                                                                                | -5.49 [-6.51, -4.38]                                                                         | -1.68 [-3.07, -0.64]                                                                    | -0.77 [-1.33, -0.31]                                                | -7.47 [-9.00, -5.87]                                                                                                                | -17.18 [-20.23, -14.36]  |
| pool  | Blitz     | 1,985,631 | -1.08 [-1.55, -0.63]                                                                                | -1.94 [-2.29, -1.52]                                                                         | -1.23 [-1.78, -0.75]                                                                    | -0.70 [-1.26, -0.28]                                                | -4.02 [-4.78, -3.30]                                                                                                                | -8.97 [-10.37, -7.67]    |
| pool  | Bullet    | 1,128,379 | -1.79 [-2.57, -1.13]                                                                                | -6.19 [-7.25, -5.13]                                                                         | -0.80 [-1.52, -0.14]                                                                    | -0.89 [-1.47, -0.40]                                                | -9.53 [-11.53, -7.69]                                                                                                               | -19.21 [-21.68, -16.95]  |
| pool  | Classical |   859,201 | -1.67 [-2.48, -0.93]                                                                                | -3.55 [-4.53, -2.66]                                                                         | -2.51 [-4.87, -1.09]                                                                    | -0.72 [-1.15, -0.31]                                                | -5.59 [-6.80, -4.39]                                                                                                                | -14.04 [-17.73, -11.72]  |

### Where the E1 gain sits (baseline F2)

| rows                        |         n | E1 step ×10⁻⁴ [two-way 95%, 300 draws]   |
|:----------------------------|----------:|:-----------------------------------------|
| Glicko RD >= 80 (unsettled) |   837,409 | -5.24 [-7.73, -3.29]                     |
| RD 60-80                    | 3,135,802 | -0.35 [-0.56, -0.19]                     |
| RD < 60 (settled)           |         0 | +nan [+nan, +nan]                        |
| < 30 earlier games in pool  |   249,287 | -6.27 [-10.32, -2.86]                    |
| >= 30 earlier games         | 3,723,924 | -1.06 [-1.67, -0.64]                     |
| |rating difference| < 100   | 2,523,963 | -0.02 [-0.10, +0.05]                     |
| |rating difference| 100-300 | 1,188,292 | -1.49 [-2.15, -0.94]                     |
| |rating difference| >= 300  |   260,956 | -14.14 [-21.97, -9.00]                   |

In plain units: one SD of volatility (0.044) changes the weight on (rating difference/400) by -0.062 (the F2 weight is about +1.9). For a 200-point favourite that moves the forecast by about 0.77 expected-score points toward 0.5 per SD of extra volatility.

E1 weights (per unit of volatility; mean over origins):

| pool      |   diff3 |    logW |   logW_x_diff |   volP_c |   volP_x_diff |
|:----------|--------:|--------:|--------------:|---------:|--------------:|
| Blitz     | -0.0367 | -0.0005 |        0.0356 |  -0.049  |       -1.1216 |
| Bullet    | -0.0522 | -0.0123 |        0.0376 |  -0.1205 |       -1.2985 |
| Classical | -0.0079 | -0.005  |        0.0144 |   0.0381 |       -1.7386 |

## E2 draws

Draw rate on test rows 3.83%. Draw log loss, base (|diff|, rating level, per pool) 0.16126; adding the player's volatility changes it by **-0.69 [-0.84, -0.56] ×10⁻⁴** (two-way 95%).

- Blitz: draw rate 4.20%; change -0.77 ×10⁻⁴.
- Bullet: draw rate 2.92%; change -0.55 ×10⁻⁴.
- Classical: draw rate 4.18%; change -0.68 ×10⁻⁴.

## Calibration when the player is the favourite (F2 forecast > 0.5), by the player's volatility tercile

| vol tercile   |   rows |   actual |    F2 |   F2_E1 |
|:--------------|-------:|---------:|------:|--------:|
| low           | 655621 |    62.96 | 62.61 |   62.85 |
| mid           | 651267 |    58.69 | 59.03 |   58.89 |
| high          | 635216 |    60.22 | 60.37 |   60.08 |

(actual, F2 and F2+E1 are mean score / forecast in expected-score points.)

