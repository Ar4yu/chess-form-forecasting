# Part D: play-style clusters and style × style matchups (EXPLORATORY, 2017 dev)

Thu 3 Dec 2026 overnight run, branch `explore/repertoire`. 2017 data only; nothing dropped; no 2018 data; `final_test.py` not run.

## Short answer

Players fall into **six stable style groups**. A player's group adds a little to the forecast on top of F2: **−0.85 ×10⁻⁴ nats per game [−1.21, −0.49]** for the style terms together, on top of an experience control (−0.86 [−1.22, −0.50] on top of F2 + opponent form). Most of that is the **style × style matchup** term: −0.62 [−0.89, −0.32]. The gain is real but small, about a quarter of the opening-repertoire gain. It is clearly below zero only from November on and in Blitz and Classical. Worth a sentence in the paper, not a section.

## What I did

**Style profile of each player.** Each profile uses only their own study-pool games, against anyone, from whole calendar months *before* the month being forecast. Every game used therefore ended before the 1st of that month. The profile has 20 numbers:

- **opening mix**:
  - as White: the share of 1.e4 openings (ECO B/C), 1.d4 closed or Indian openings (D/E) and flank openings (A);
  - as Black: the share of each ECO letter;
  - the share of offbeat openings (A00, B00);
- **clock use**: the average share of the time budget used, the share of games finished with under 10% of the base time left, and the share of games lost on time;
- **game length**: mean plies;
- **how games end**: shares of draws, losses by resignation, losses by mate, wins by mate, and wins on time;
- **pool mix**: share of Bullet and share of Classical games.

**Clusters.** I ran k-means on the standardised profiles of the 122,539 players with at least 30 games before 1 August 2017 (history May–July). k was chosen by **stability**: k-means was fitted on two random halves of the players and both fits were applied to everyone; the agreement is measured by the adjusted Rand index (ARI), averaged over three splits, for k = 4..12. Stability is 0.98 at k = 4, 0.975 at 5 and **0.964 at 6**, then drops (0.90 at 7, 0.74 at 9). I took the largest k within 0.02 of the best, which is **k = 6**. Each month from September to December, every player is re-assigned with the August scaler and centres, using all their games before that month. Players with fewer than 30 earlier games form a seventh "few games" group.

**Test.** The paper's protocol: F2 (or F2 + opponent form) as a fixed offset, with new terms fitted per pool on August..m−1 and tested on September–December 2017 (2,777,345 cohort rows), two-way intervals. The blocks, in order:
- **D0, control:** each player's log number of earlier games, plus "not yet clustered" indicators. This goes first because "few games" is an experience signal, not a style;
- **D1:** style main effects (my group minus my opponent's group);
- **D2:** style × style matchup, one antisymmetric term per pair of groups (the effect of A against B is minus that of B against A).

## The six styles (cluster centres, full run)

| group | players | in plain words |
|---|---|---|
| 0 | 28,463 | **Classical-pool e4 players.** 82% of games in Classical, 1.e4 as White (84%), mostly 1…e5/French as Black. Use only half their clock, rarely get low on time, and lose more often by resigning (27% of games). |
| 1 | 16,178 | **Bullet specialists, clock fighters.** 80% Bullet. Use 77% of their time budget, end 39% of games with under 10% of the clock, lose 25% and win 25% of games on time, almost never resign (11%). Mixed openings. |
| 2 | 5,749 | **Offbeat / flank openers.** 82% flank openings as White, 45% offbeat openings (1.e3, 1.g4, 1…a6 and so on). Most often mated (21% of games). |
| 3 | 21,499 | **e4 players who answer 1.e4 with the Sicilian / semi-open defences** (53% ECO B as Black). Blitz-centred. |
| 4 | 25,624 | **1.d4 and flank players** as White (48% d4, 42% flank). The longest games (69 plies). |
| 5 | 25,026 | **e4 players who answer 1.e4 with 1…e5 / French** (57% ECO C as Black). Blitz-centred, use a lot of clock. |

I did not list usernames as examples, to keep individual players out of the results. The centres in `results/rep_style_tables_full.md` are the "typical member". The same six groups appear in the fallback run fitted only on August, also k = 6 with almost the same centres. So the structure is not an accident of one fit.

**Stability over time.** 93.7–95.6% of players stay in the same group from one month to the next, with month-to-month ARI rising from 0.85 to 0.90.

## Results (×10⁻⁴ nats per player-game; negative = better)

| step | baseline F2 | baseline F2 + opponent form |
|---|---|---|
| D0 experience control | −0.85 [−1.11, −0.59] | −0.74 [−1.00, −0.49] |
| D1 style main effects | −0.23 [−0.43, −0.02] | −0.21 [−0.41, −0.01] |
| D2 style × style matchup | **−0.62 [−0.89, −0.32]** | −0.65 [−0.93, −0.36] |
| **D1 + D2 together, on top of D0** | **−0.85 [−1.21, −0.49]** | **−0.86 [−1.22, −0.50]** |

D1 + D2 together, by month and by time control (baseline F2):

| month or pool | D1 + D2 |
|---|---|
| September | −0.63 [−1.39, +0.19] |
| October | −0.61 [−1.25, +0.09] |
| November | −1.07 [−1.62, −0.49] |
| December | −1.05 [−1.62, −0.50] |
| Blitz | −0.80 [−1.20, −0.41] |
| Bullet | −0.50 [−1.28, +0.21] |
| Classical | −1.45 [−2.27, −0.57] |

Every point estimate is negative. The intervals exclude zero in the later months and in Blitz and Classical.

**Where the matchup lives.** The clearest pattern in the raw table is the Classical-pool group (0): it scores 1.0–1.5 expected-score points *below* F2 when it meets groups 1, 3 and 4. That table gives the mean score minus the F2 forecast, by my group and the opponent's group, on test rows. Its full version is in the tables file. Some of this is a pool effect rather than style in the chess sense: a Classical regular playing a Blitz game against a Blitz regular.

**Fallback run** (clusters fitted on August only, test October–December): D1 + D2 = −0.62 [−1.00, −0.26], matchup −0.39 [−0.68, −0.11]. Same direction, slightly smaller.

## Caveats

- Exploratory: 2017 dev, not pre-registered. k chosen by stability, not by forecast gain. The features and the 30-game threshold were set once.
- Part of "style" is time-control habit (pool mix), so the matchup partly says "specialists in this pool beat visitors".
- The style terms are a coarse version of the opening and repertoire features. Once part C's repertoire features are in, the style gain may shrink further; I did not test the two together tonight.

Files: script `scripts/rep_style.py` (`REP_C_MODE=full|early`); tables `results/rep_style_tables_full.md`, `results/rep_style_tables_early.md`; centres `data/rep/style_centres_full.csv` (not in git).
