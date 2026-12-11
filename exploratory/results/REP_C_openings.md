# Part C: does a player's opening repertoire improve the forecast? (EXPLORATORY, 2017 dev)

Thu 3 Dec 2026 overnight run, branch `explore/repertoire`. 2017 data only (May–December 2017 raw dumps, re-streamed tonight). No 2018 data was read, `final_test.py` was not run, and nothing was dropped: forfeits and resignations are ordinary results.

## Short answer

**Yes, clearly, and in the honest pre-game version.** Each player's *expected* opening comes only from their own earlier finished games. Adding the four opening feature groups (population, familiarity, personal, matchup) on top of the paper's F2 improves the forecast by **−3.61 ×10⁻⁴ nats per game [−4.16, −3.07]** (two-way player × opponent 95% interval). This is on top of two non-opening controls built from the same histories. On top of F2 + opponent form it is **−3.63 [−4.18, −3.09]**. That is about the size of the paper's own form gain (F2 − B2 ≈ −3.7 on these months).

- The interval is below zero **in every test month** (August −2.68, September −2.97, October −3.91, November −3.61, December −4.60) and **in every time control** (Blitz −2.83, Bullet −4.88, Classical −3.71).
- **Each of the four steps adds something on its own**, each with an interval below zero: population −1.04, familiarity −1.23, personal −0.58, matchup −0.76.
- The **after-the-opening** version uses the opening actually played. It answers a different question ("once the opening is on the board, does it matter?"). Its gain is larger: −6.32 [−7.06, −5.59].

## What I did

**Data.** I re-streamed the raw Lichess dumps for May–December 2017 (eight months). Every month's game count equals the count Lichess publishes. I kept every rated game in the study pools, with its `[ECO]` and `[Opening]` headers, its first four moves and per-side clock data. The raw dumps were never written to disk. Cleaning follows the project's rules: Blitz/Bullet/Classical after the November "Standard" renaming, a result, at least 2 plies, and both ratings. The streamed histories include games against *anyone*, not just cohort games, so every opponent has a full history too.

**Opening families.** The `[Opening]` header up to the colon gives names such as "Sicilian Defense", "French Defense" or "Queen's Gambit Declined". Families with at least 0.2% of May–June games are kept: **68 named families plus "Other"**, covering 95% of games. The vocabulary and every population number come from May–June only, which are not test months.

**State of each player (no look-ahead).** For each cohort game from July on, and for *both* players, the state is built from that player's own earlier games that had **finished** before this game started. "Finished" uses the paper's end-time rule (start + clock time used). The state holds:
- how many earlier games they had with the colour they have now, and how many of those in each family;
- the sum of their score residuals (score minus the April-fitted B2 expectation, as in the paper), minus the family's population effect, in each family;
- the same over all their games.

A brute-force recount of 300 random (game, side) states gives **0 mismatches** with the fast bucketed build (`results/rep_open_check_full.txt`).

**The expected opening (pre-game).** The opening is not known before move 1. I predict it from both repertoires:
- P_W(f) = White's share of family f in their earlier games as White, smoothed toward the population share;
- P_B(f) = the same for Black's earlier games as Black;
- the game's expected distribution is ∝ P_W·P_B / population share.

This predicts the family actually played as the most likely one in **54%** of test games. The mean log-probability of the actual family is −1.71, against −3.68 from population shares alone. So repertoires really do pin the opening down.

**Features, smallest first, each fitted on top of the previous ones.** First, two *non-opening* controls, built from the same histories:
- **C0a**: experience, as log earlier games with this colour (player and opponent);
- **C0b**: a long-run residual over all openings, shrunk with k = 858 games (player and opponent).

They go first so that the opening blocks cannot take credit for them. Then the four opening blocks:

| step | pre-game (expected opening) | after the opening (actual family) |
|---|---|---|
| C1 population | Σ_f P_game(f) × the family's White residual (May–June), from the player's side | the actual family's effect |
| C2 familiarity | expected share of the player's / opponent's repertoire in the game's opening; expected chance the player / opponent is out of their repertoire; repertoire entropy | actual share; out-of-book indicators |
| C3 personal | the player's own shrunk residual in the expected families (empirical Bayes, k = 101 games, method of moments on July) | in the actual family |
| C4 matchup | the opponent's shrunk residual in the expected families, plus the product of the two players' residuals | the opponent's, in the actual family |

**Evaluation.** This is the paper's protocol, as in the opponent-form run. The baseline is the paper's F2, or F2 + opponent form, as a fixed offset (out-of-sample predictions from `expand_rows.parquet`). The new terms are fitted per pool on July..m−1 and scored once on test month m, for August–December 2017: 3,386,930 cohort rows. Two-way player × opponent bootstrap, 1,000 resamples, seed 0.

## Results (×10⁻⁴ nats per player-game; negative = better)

Baseline F2. Each row is the extra gain of that step on top of everything above it.

| step | pre-game | after the opening |
|---|---|---|
| C0a experience (control) | −1.58 [−1.92, −1.23] | same |
| C0b long-run residual, all openings (control) | −3.38 [−4.15, −2.71] | same |
| C1 population opening effect | −1.04 [−1.33, −0.76] | −2.56 [−3.02, −2.10] |
| C2 familiarity / out-of-repertoire | −1.23 [−1.49, −0.94] | −1.57 [−1.89, −1.24] |
| C3 player's shrunk residual in the opening | −0.58 [−0.84, −0.34] | −1.14 [−1.51, −0.78] |
| C4 opponent's residual (matchup) | −0.76 [−1.01, −0.53] | −1.05 [−1.34, −0.78] |
| **C1–C4 together, on top of the controls** | **−3.61 [−4.16, −3.07]** | **−6.32 [−7.06, −5.59]** |
| everything vs F2 | −8.57 [−9.50, −7.71] | −11.28 [−12.33, −10.34] |

On top of F2 + opponent form the opening steps are almost identical: C1–C4 together −3.63 [−4.18, −3.09] pre-game, −6.32 after the opening. Per-month and per-pool intervals for every step are in `results/rep_open_tables_full.md`.

**Where the gain sits (pre-game, C1–C4 together, baseline F2).** It is largest where the rating is least settled, the paper's pattern again:
- Glicko RD ≥ 80: −6.03 [−7.26, −4.95]; RD < 80: −2.96 [−3.61, −2.44];
- fewer than 30 earlier games in the pool: −13.9 [−16.0, −11.7]; 30 or more: −2.93 [−3.37, −2.38].

It is still clearly there for settled, experienced players. It is similar for close and lopsided pairings: |difference| < 100 gives −3.82, ≥ 100 gives −3.23.

**Robustness.**
- *Rating level.* Adding the player's rating level as a further control changes nothing: C1–C4 is still −3.61 [−4.17, −3.09] (`results/rep_open_tables_full_level.md`).
- *Fallback design.* A version with history only from August, population effects from August, and tests in October–December only gave C1–C4 = −3.66 [−4.29, −3.08] (`results/rep_open_tables_early.md`). The finding does not depend on which months set the vocabulary and population effects.

## What the weights say, in plain words (pre-game, baseline F2, mean over origins)

- **Population (C1).** The weight on the expected opening edge is 2.5–4.1 log-odds per unit of score, close to the 4 you would expect if the population effect carried over at face value. Examples of the May–June population effects, as White's score above what the ratings predict, in points (Blitz):
  - Queen's Gambit Accepted +3.5, Scotch +1.8, Italian +0.8, Ruy Lopez +0.9;
  - Sicilian −1.1, French −1.2, Caro-Kann −1.5 (i.e. good for Black), Van't Kruijs (1.e3) −2.1.

  Part of this is selection (who chooses the opening), not the opening itself.
- **Familiarity (C2).** The weights point the expected way in every pool:
  - landing in the player's own repertoire helps (+0.05 to +0.18 per unit share);
  - landing in the opponent's repertoire hurts (−0.05 to −0.25);
  - being out of one's repertoire hurts in Blitz and Bullet (−0.08, −0.10) and not in Classical (0.00).

  In the after-the-opening version, the player is outside their own book in 5.9% of test rows.
- **Personal and matchup (C3, C4).** The player's own shrunk residual in the expected families has a positive weight (+1.1 to +2.3); the opponent's has a negative one (−1.5 to −2.7). One SD of the player's family residual moves the forecast by about 0.6 expected-score points.

## What it means

Rating plus form (F2) leaves real, forecastable information in *what* people play and *how comfortable* they are with it. About a third of the pre-game opening gain is the population effect of the expected opening. Most of the rest is familiarity, plus personal and opponent-specific strengths and weaknesses by opening family. That is the professor's "which openings does a player do better or worse against", measured at the level of opening families, as Aaryaman suggested.

## Caveats

- **Exploratory**: 2017 dev months, designed after the main results were known, not pre-registered.
- **Shrinkage**: the constants (k = 101 for family residuals, 858 for long-run residuals) and the smoothing α = 10 for repertoire shares were set once on July data, not tuned.
- **C0b is not about openings, but it is large.** The long-run residual over all openings (since May, no decay) adds −3.4 on its own. It acts like a third, much slower form state ("this player's rating has lagged for months"). I put it first as a control. It deserves its own look; see the summary.
- **Population effects are not causal.** They mix the opening with the kind of player who chooses it. For forecasting, that is fine.
- The after-the-opening version uses the first moves of the game being forecast, so it is not a pre-game forecast. It should be reported only as an answer to "does the opening on the board matter?".

## Files

- Scripts:
  - `scripts/rep_stream.py`, `scripts/rep_run_one.sh` (stream);
  - `scripts/rep_compact.py` (clean month tables);
  - `scripts/rep_openings.py` (`popeff`, `build`, `assemble`);
  - `scripts/rep_open_fit.py` (fit; `REP_C_MODE=full|early`, `REP_C_LEVEL=1` for the robustness version);
  - `scripts/rep_open_check.py` (brute-force check);
  - `scripts/rep_fitlib.py` (shared evaluation).
- Tables: `results/rep_open_tables_full.md` (primary), `results/rep_open_tables_full_level.md`, `results/rep_open_tables_early.md`.
- Data (not in git): `data/rep/` (`compact/`, `open_sides_full/`, `open_games_full.parquet`, `open_popeff_full.json`, `opening_units_full.json`, coefficient CSVs).
