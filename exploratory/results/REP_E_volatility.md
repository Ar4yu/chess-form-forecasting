# Part E: does a player's volatility help the forecast? (EXPLORATORY, 2017 dev)

Thu 3 Dec 2026 overnight run, branch `explore/repertoire`. 2017 data only; nothing dropped (forfeits and resignations are ordinary results); no 2018 data; `final_test.py` not run.

## What I did

The professor suggested predicting the *spread* of results, not just the average: some players swing a lot from game to game, others are steady. I gave every cohort row a **volatility state** built from the player's own earlier games in the same pool, using only games that had *finished* before this game started (the paper's end-time rule):

1. For each earlier game, take the player's score residual (score minus the April-fitted B2 expected score, as in the paper) and divide it by the binomial spread √(p(1−p)) of that game's expected score p. Without this step, a player who meets evenly matched opponents would look "volatile" just because even games are hard to call.
2. Take a 7-day decayed average of these scaled residuals and of their squares, and compute the spread *around the player's own recent mean*. So a hot or cold run is form (already in F2), not volatility.
3. Shrink toward the pool's average with k = 10 games, so a player with few recent games gets roughly the population value.

The resulting volatility has mean 0.98 and SD 0.045 on test rows (1.0 means "as unpredictable as a coin with the forecast probability").

**Model.** On top of the paper's F2 (and separately F2 + opponent form), as a fixed offset, I added two terms: volatility, and volatility × (rating difference / 400). The idea is that for a volatile player the rating difference should matter less (the favourite's edge shrinks). Fit per pool on June..m−1, tested on July–December 2017 (rolling origins, six test months, 3.97 million rows). Before the volatility terms I added controls, so the volatility step cannot simply be taking their place. There are two sets:
- (E0) a cubic term in the rating difference, the player's recent activity (log decayed game count), and activity × rating difference;
- (E0b) the player's own Glicko RD from the project's leak-free replay (`rows_glicko_safe`), and RD × rating difference. This is the Glicko idea that a less settled rating should count for less.

## Headline

**Volatility improves the forecast by −1.38 ×10⁻⁴ nats per game [−2.05, −0.89]** (two-way player × opponent 95% interval, 1,000 resamples), on top of F2 and both sets of controls. On top of F2 + opponent form it is about the same (see the tables).

- **Point estimates are below zero in every month** (July to December, −0.46 to −2.24), and the interval is below zero in 5 of 6 months; November's is [−1.17, +0.04]. By time control: Blitz −1.20 [−1.73, −0.75], Bullet −0.82 [−1.57, −0.15], Classical −2.55 [−4.89, −1.14].
- **The weight has the predicted sign.** The volatility × rating-difference weight is negative in all three pools (−1.12 Blitz, −1.30 Bullet, −1.74 Classical, per unit of volatility). In plain units, one SD more volatility moves a 200-point favourite's forecast about **0.8 expected-score points toward 50%**.
- **The gain sits where you would expect.**
  - It is −5.2 [−7.7, −3.3] for rows where the player's Glicko RD is at least 80 (an unsettled rating), and −0.35 [−0.56, −0.19] otherwise.
  - It is −6.3 [−10.3, −2.9] for players with fewer than 30 earlier games in the pool.
  - It is −14.1 [−22.0, −9.0] when the rating difference is 300 or more, and zero (−0.02) when it is under 100.

  That is the same pattern as the paper's form gain: largest where the rating is least trustworthy.
- **The controls on their own are large.** The activity controls are worth −1.47 [−1.84, −1.09]. The player's own Glicko RD terms add **−3.51 [−3.98, −3.06]**, as large as the paper's form gain. That is a side finding worth a look (next steps): the RD information adds to F2 when it enters as a free weight, even though the paper's B4 baseline (which uses RD in Glicko's fixed formula) loses to F2.
- A cruder version (raw RMS of unscaled residuals) adds a further −0.81 [−1.17, −0.48] on top. I would not interpret that: unscaled residuals mix volatility with who the player tends to meet.

**Draws (E2).** For draws, a logistic model per pool uses |rating difference| and rating level. Adding the player's volatility improves its log loss by −0.69 ×10⁻⁴ [−0.84, −0.56], and the improvement is similar in each pool. Draws are only 3.8% of games, so this is real but tiny.

**Calibration.** When the player is the favourite, the forecasts by volatility tercile come out like this:

| tercile | actual score | F2 forecast | F2 + volatility |
|---|---|---|---|
| least volatile | 62.96 | 62.61 | 62.85 |
| most volatile | 60.22 | 60.37 | 60.08 |

F2 under-forecasts steady favourites; the volatility model (with its controls) removes most of that gap (0.35 → 0.11 points). For volatile favourites it moves the forecast down, in the right direction, but a little too far (0.15 above → 0.14 below).

## What it means

Some players are more predictable than their rating difference suggests, and some less. A per-player volatility state picks this up, mainly in games between mismatched or unsettled players. The size is a bit over a third of the paper's own form gain (F2 − B2 ≈ −3.7 on these months).

## Caveats

- Exploratory: 2017 dev months, chosen after seeing the main results, no pre-registration. τ = 7 days and k = 10 were set once by me, not tuned. Results could move a little with other choices, and a tuned version would need a held-out check.
- The Glicko RD in this data has a floor at 60, so the "RD < 60" row of the subgroup table is empty. The split is RD ≥ 80 versus 60–80.
- I used only the player's **own** RD as a control. The opponent's RD column in `rows_glicko_safe.parquet` is, for 95% of rows, *implied* from the opponent's rating change in this very game, so it is post-game information. The project knows this: the corrected B4 uses a pool fallback for those rows. As a diagnostic only, adding it on top of everything "improves" the forecast by a further −5.8 ×10⁻⁴. That is what a leak looks like, and it is a reminder never to use that column as a feature.
- Only the player's own volatility is used (opponents' histories would need the raw streams).

Files: script `scripts/rep_volatility.py`; full tables `results/rep_volatility_tables.md`; log `data/rep/logs/volatility.log` (not in git).
