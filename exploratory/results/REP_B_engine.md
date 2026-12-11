# Part B: is past engine accuracy a "true strength" signal the rating misses? (EXPLORATORY, 2017 dev)

Thu 3 Dec 2026 overnight run, branch `explore/repertoire`. 2017 data only; nothing dropped; no 2018 data; `final_test.py` not run.

## Short answer

**Yes, but only where the rating is unsettled.** Overall, a player's past engine accuracy improves the forecast by **−0.61 ×10⁻⁴ nats per game [−0.87, −0.31]** on top of F2 (−0.60 [−0.87, −0.32] on top of F2 + opponent form). The interval is below zero in each test month (October −0.48, November −0.66, December −0.67).

The gain is concentrated in new players and unsettled ratings:
- players with **fewer than 30 earlier games in the pool: −8.99 [−10.56, −7.21]**;
- Glicko **RD ≥ 80: −3.33 [−4.18, −2.61]**;
- settled ratings (RD 60–80): +0.09 [−0.23, +0.39], nothing.

So accuracy tells us something the rating has not caught up with yet, exactly where the paper's form effect is also largest. Once a player has a few hundred rated games, the rating already knows. The **opponent's** past accuracy adds nothing (+0.02 [−0.06, +0.09]), even though it is available for two thirds of rows.

**Worth putting in the paper? Maybe, as one sentence** next to the unsettled-rating result ("move quality from an engine adds information only for new or unsettled ratings"). It is too small overall to be an extension of its own.

## What I did

**Engine run.**
- **Engine settings:** Stockfish 19 (`/opt/homebrew/bin/stockfish`), one thread and 16 MB hash per process, 9 processes and then 10 (2 of 12 cores left free), **6,000 nodes per position**, driven over raw UCI.
- **Volume:** **283,136 games** (18.5 million positions) from 00:17 to 08:00, about 37,000 games an hour.
- **Accuracy and ACPL:** computed with the project's port of Lichess's formulas (`src/accuracy.py`).
- **One evaluation source:** every game was re-evaluated by our engine, including games that already carried Lichess `%eval` annotations. Their annotation glyphs (`?!`, `??`) made 1,864 of the first 15,000 games fail on the first pass; they were redone after a fix.
- **Node budget check:** on the 45 games also in the November 50,000-node run, per-game accuracy correlates **0.989** with it, with mean difference +0.09 points and per-game SD 2.1 points. 6,000 nodes is enough for this purpose.

**Which games.** The aim was that every forecast row has the player's state; a dense set where *both* players had states was not feasible. Pairings on Lichess are close to random, so a cohort player's frequent opponents in August rarely reappear later. Instead, **every cohort player active August–December 2017** (12,876 players) had up to 15 games per month selected at random (by a hash of the game id, so no outcome information). They were evaluated in tiers of 5 per player-month:
- tier 1: complete, 137,387 games;
- tier 2: complete, 112,680;
- tier 3: 33% done, 33,069 of 101,030.

Each evaluated game also gives an accuracy for the *opponent*, so 66% of test rows ended up with an opponent state too.

**State (no look-ahead).** For each player-game observation:
1. Expected accuracy comes from a linear model per pool fitted on **August only**: own rating, rating difference, colour. The between-player slopes are 1.40, 0.85 and 1.83 accuracy points per 100 rating points (Blitz, Bullet, Classical).
2. The residual a = accuracy − expected.
3. The player's state at the start of a game uses only their observations from games that had **finished** before it started (paper's end rule). It has two parts: a shrunk mean Σa/(n + k), with k = 26 games from method of moments (per-game residual SD 13.9 points, between-player SD 2.7 points), and a 14-day decayed mean.

**Test.** The paper's protocol. F2, or F2 + opponent form, is the fixed offset; terms are fitted per pool on September..m−1 and tested on October, November and December. That is 2,149,630 cohort rows; 99.1% of them have a player state, with a median of 38 earlier evaluated games. Blocks, in order:
- **B0:** coverage controls (whether a state exists, and the log number of evaluated games). These carry activity, not accuracy, so they go first. They are worth −0.89 [−1.17, −0.61] on their own.
- **B1:** the player's accuracy state.
- **B2:** the opponent's accuracy state.

Two-way player × opponent intervals, 1,000 resamples.

## Results (×10⁻⁴ nats per player-game; negative = better)

| step | baseline F2 | baseline F2 + opponent form |
|---|---|---|
| B0 coverage controls | −0.89 [−1.17, −0.61] | −0.84 [−1.12, −0.58] |
| **B1 player's past accuracy** | **−0.61 [−0.87, −0.31]** | **−0.60 [−0.87, −0.32]** |
| B2 opponent's past accuracy | +0.02 [−0.06, +0.09] | +0.02 [−0.06, +0.09] |

B1 by month: October −0.48 [−0.98, −0.02], November −0.66 [−1.13, −0.21], December −0.67 [−1.13, −0.26]. By time control: Blitz −0.53 [−0.90, −0.19], Bullet −0.09 [−0.35, +0.15], Classical −1.49 [−2.43, −0.63].

**Where it sits (B1, baseline F2):**

| rows | n | B1 gain |
|---|---|---|
| fewer than 30 earlier games in the pool | 132,455 | **−8.99 [−10.56, −7.21]** |
| 30–199 earlier games | 349,700 | −1.05 [−1.89, −0.19] |
| 200 or more | 1,667,475 | +0.15 [−0.11, +0.42] |
| Glicko RD ≥ 80 (unsettled) | 437,189 | **−3.33 [−4.18, −2.61]** |
| RD 60–80 | 1,712,441 | +0.09 [−0.23, +0.39] |

## What it means

The paper argues that form matters most when the rating has not settled. Engine accuracy is an independent check on that story. It measures how well someone *plays*, not what results they got, and it helps forecasts in exactly the same place: new and unsettled players, whose ratings are still catching up. For established players the rating already contains everything their move quality says. In Bullet, accuracy is too noisy to help at all.

## Caveats

- **Do not read the state as an "implied rating".** Turning the accuracy state into rating points with the between-player slope gives an SD of about 160 rating points. That is not meaningful within a player: in the project's November work (DECISIONS.md, batch 5), accuracy hardly moves with rating *within* a player. I report accuracy points (state SD 1.9 points) and the forecast gain only.
- **The B0 coverage controls matter.** Without them, the activity signal hidden in "how many evaluated games does this player have" would be credited to accuracy.
- **The setup is limited.** It uses 6,000 nodes (checked against 50,000), 15 random games per player-month at most, two thirds of the planned 351k games, and an expected-accuracy model fitted on August only. More games per player would tighten the state for heavy players. For the new players, where the gain sits, almost all their games are already evaluated.
- **The opponent result is a null, not a disproof.** The opponent's state comes mostly from games against sampled players, so it is thinner than the player's own.
- Exploratory: 2017 dev, not pre-registered.

## Files

- Scripts: `scripts/rep_engine_select.py` (selection), `scripts/rep_engine.py` (evaluation; `live` mode), `scripts/rep_engine_fit.py` (states and fit).
- Tables: `results/rep_engine_tables.md`.
- Data (not in git): `data/rep/engine/select.parquet`, `data/rep/engine/out/part-*.parquet` (per-game accuracy and ACPL for both sides), `data/rep/engine/live.log`, `data/rep/engine_rows.parquet`.
