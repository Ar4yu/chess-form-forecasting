# Overnight OPP: does the opponent's form matter? (EXPLORATORY, 2017 dev)

Agent OPP, night of 30 Nov → 1 Dec 2026. Branch `explore/opponent-form`. All numbers are **exploratory (2017 dev)**: June–December 2017 for step 1, June–July 2017 for step 2. No 2018 data were touched, `final_test.py` was not run, PREREG.md was not edited, nothing was dropped (forfeits and resignations are ordinary results, as in the paper).

Detail files: `results/overnight_opp_quick.md` (step 1), `results/overnight_opp_expand.md` (step 2).

## Short answer

**Yes. The opponent's form helps about as much as your own.** Adding the opponent's fast and slow states to the paper's F2 improves the forecast by **−3.7 ×10⁻⁴ nats per game [−4.6, −2.9]** (two-way 95%) on every cohort game of June–July 2017. That is about the same size as the paper's whole own-form gain on the same games (−3.6). So the model with both players' form beats B2 by about −7.3 ×10⁻⁴, roughly twice the paper's number.

The weights have the sign you expected and the mirror image of your own: a **hot opponent (fast state) lowers your forecast** (weight about −0.09, against +0.09 for your own fast state), and an opponent who has over-performed over the last two days (slow state) **raises** it (about +0.03, against −0.03 for your own: the rating over-reacts, so their rating is now a bit too high). One standard deviation of the opponent's state moves the forecast by about **1.3 expected-score points (fast) and 1.4 (slow)**, about **11–12 Blitz rating points**. On average the opponent terms change a forecast by 0.9 points (90th percentile 2.0).

**"Both hot cancels, hot vs cold leans further" is exactly the linear model.** The best version uses one weight on (your state − opponent's state): −3.8 [−4.7, −3.0]. Products of the two states (your state × theirs) do **not** help (+0.13 [−0.01, +0.27], slightly worse). In a game where one player's gain is the other's loss, a product term pushes both players' forecasts the same way, so it has nothing to add. The "lean further" effect is already in the difference.

## What was done

**Step 1, quick version (≈1.5 min of compute).** These are the 56,900 test games (113,800 player-games, 2.5% of the test rows) in which both players are in the 2.5% hash sample. Each player's states come straight from their own rows (finished-games-only, τ = 30 min and 2 days). Fitting and scoring used the same rolling origins (June–December, each month fitted on that subset's rows from earlier months) and the same two-way player × opponent bootstrap (1,000 resamples, seed 0).
- Adding the opponent's states: **−4.67 [−7.46, −1.96]**, negative in 7 of 7 months. Own form on the same rows: −4.82 [−7.85, −1.78].
- With the paper's F2 as a fixed offset: −4.73 [−7.72, −1.75].
- **Power and a quirk.** The subset is small, so the interval is about 3× wider than the paper's (SE 1.4 against 0.2–0.5). It is also mirrored: each game appears twice, once from each side, so the fit *forces* the opponent's weight to be exactly minus your own and the product weights to be exactly 0. The subset can tell you that the opponent's state matters. It cannot tell you whether the weights really are equal and opposite. Step 2 answers that.

**Step 2, expanded version.**
- *Which opponents.* Coverage is spread thin: the 1,000 most frequent June opponents cover 9% of cohort rows, the top 20,000 cover 55%, and the opponents with at least 5 games against the cohort cover 75%. The cost is downloading and decompressing the dump, not filtering it. So I kept **every** opponent the cohort met in May–July (183,263 usernames), which covers **100%** of cohort rows.
- *Data.* I streamed the raw May, June and July 2017 dumps from database.lichess.org. They were never written to disk, and each month's game count matches Lichess's published count exactly (11,693,919 / 11,512,600 / 12,080,314). For those players I kept every rated game in the study pools with the project's cleaning, and computed game length with the project's clock rule (checked identical to `build_extra` on a test chunk). That gives 66.2 million player-game rows. Each row has the April-fit B2 surprise and the finished-games-only fast and slow states.
- *Leakage check.* An opponent's state at a cohort game is their state in their own row of that game, so it uses only their games that had ended before it started. For the 28,146 test rows whose opponent is also a sampled player, the rebuilt state equals the paper's state for that player: fast identical, slow within 1.4×10⁻⁶. In step 1, a brute-force recomputation on 3,000 rows matched to 4×10⁻⁷, with 30 still-running games correctly left out and no later game used.
- *Fitting.* Opponent states exist from May, so June is fitted on May (rows from 8 May, giving the 2-day state a week to warm up) and July on May–June. The paper's F2 is fitted as usual, on all earlier months and all rows. All 1,144,819 June–July cohort test rows are scored.

| comparison (×10⁻⁴ nats per player-game, two-way 95%) | pooled | June | July |
|---|---|---|---|
| paper's F2 − B2 on these rows (own form) | −3.62 [−4.49, −2.68] | −3.63 | −3.61 |
| **paper's F2 + opponent's 2 states − paper's F2** | **−3.71 [−4.57, −2.88]** | −2.99 | −4.39 |
| + own×opponent products − without them | +0.13 [−0.01, +0.27] | +0.23 | +0.04 |
| difference model (own − opp) − F2, refitted on the same months | −3.82 [−4.66, −3.01] | −3.11 | −4.50 |
| free opponent weights − difference model | +0.12 [−0.01, +0.24] | +0.19 | +0.05 |

By pool, the headline gain is Blitz −4.35, Bullet −3.76, Classical −2.31, all with intervals below 0. It is −3.84 when the opponent has at least 20 earlier games in the stream and −1.66 [−3.59, +0.09] when they have fewer (their state is mostly empty).

## Could it go in Friday's 6-page draft?

**Yes, as one clearly labelled exploratory paragraph.** It answers an obvious reader question ("what about the opponent?"), uses the same pipeline, the same frozen τ and the same two-way intervals, and its interval is well away from 0 in both months. It must not be presented as part of the pre-registered test: it is two months of 2017, chosen after the main results were known. A draft paragraph to rewrite in your own words:

> *Exploratory (2017 dev).* The filter only tracks the sampled player, but the opponent has a form state too. For June–July 2017 I rebuilt every opponent's history from the raw dumps (100% of test games) and added their two states to F2. This improves the forecast by a further 3.7×10⁻⁴ nats per game [2.9, 4.6], about as much as the player's own form. The fitted weights are the mirror image of the player's own: a hot opponent lowers your expected score by about as much as your own hot streak raises it. A single weight on the difference of the two states does as well as separate weights, and interaction terms add nothing: when both players are in form, it cancels.

## What didn't work or wasn't done

- **The product (own × opponent) terms** are useless by construction in a zero-sum target. They are reported and are slightly harmful out of sample.
- **Only June–July were expanded.** Building three months needed a 24.6 GB peak memory footprint (66M rows in memory), so adding August–December needs the build done in chunks of months, carrying state across the boundary. That is about 25 minutes of streaming per month plus a code change. Not done.
- **The F2+opp fit in step 2 has one or two origins**, so there is no τ re-selection and only a short training window for the opponent weights. The paper's own-state weights are unaffected.
- A first stream launch was restarted after 1 minute to add May's opponents to the keep list (so June could be fitted on May). A first build crashed on an Arrow boolean operator, and the fit crashed on a report-formatting bug. All were fixed and rerun. The numbers above come from the clean runs.

## Files

- Scripts: `scripts/opp_stream.py` (raw-dump stream filter), `scripts/opp_common.py`, `scripts/opp_quick.py` (step 1), `scripts/opp_expand.py` (step 2, `build` then `fit`).
- Results: `results/overnight_opp_quick.md`, `results/overnight_opp_expand.md`, this file.
- Data, not in git, in `data/overnight/opp/`: filtered May–July games (`stream/`, 850 MB; no raw dump was ever saved), opponent states at cohort games (`expand_oppstates.parquet`), per-row losses (`quick_rows.parquet`, `expand_rows.parquet`), coefficients, logs, `keep_players.txt`.
- Rerun: stream with `data/overnight/opp/run_one.sh 2017-0X`, then `.venv/bin/python -m scripts.opp_expand all` (about 5 min build + 1.5 min fit) and `.venv/bin/python -m scripts.opp_quick` (about 1.5 min), run from the worktree.

**AI use:** Claude (agent OPP, overnight, unattended) wrote the scripts, ran the analysis and drafted this summary. Aaryaman has not yet checked it. All numbers come from the scripts listed above.
