# Data summary (cohort: sha1(lower(username)) mod 40 == 0)

Source: Lichess standard rated monthly dumps, streamed and filtered (never saved whole).

## Per month

| month | all rated games | Lichess's published count | games in kept pools | distinct players | cohort players | cohort games | cohort games with clocks | with evals |
|---|---|---|---|---|---|---|---|---|
| 2017-04 | 11,348,506 | 11,348,506 (match) | 10,935,963 | 222,140 | 5,453 | 545,769 | 99.7% | 8.8% |
| 2017-05 | 11,693,919 | 11,693,919 (match) | 11,408,719 | 222,401 | 5,547 | 558,073 | 99.7% | 8.5% |
| 2017-06 | 11,512,600 | 11,512,600 (match) | 11,252,178 | 216,058 | 5,479 | 554,636 | 99.7% | 8.2% |
| 2017-07 | 12,080,314 | 12,080,314 (match) | 11,785,734 | 218,867 | 5,517 | 582,105 | 99.7% | 8.1% |
| 2017-08 | 12,458,761 | 12,458,761 (match) | 12,174,503 | 222,963 | 5,570 | 604,786 | 99.7% | 8.2% |
| 2017-09 | 12,564,109 | 12,564,109 (match) | 12,257,282 | 232,903 | 5,858 | 622,710 | 99.7% | 7.5% |
| 2017-10 | 13,703,878 | 13,703,878 (match) | 13,399,028 | 250,195 | 6,288 | 697,501 | 99.8% | 7.4% |
| 2017-11 | 14,306,375 | 14,306,375 (match) | 13,951,317 | 269,497 | 6,888 | 696,404 | 99.8% | 7.5% |
| 2017-12 | 16,232,215 | 16,232,215 (match) | 15,844,889 | 299,850 | 7,551 | 768,785 | 99.8% | 8.3% |

Total: 115,900,677 rated games streamed; 5,630,769 cohort games kept.

## Rating pools across all streamed games

| pool | games |
|---|---|
| Blitz | 55,940,178 |
| Bullet | 31,148,435 |
| Classical | 20,004,050 |
| Standard | 5,916,950 |
| UltraBullet | 2,498,210 |
| Correspondence | 392,854 |

Raw labels from the dumps. "Standard" exists only in November-December 2017 (Lichess's 8-25 minute pool); the analysis maps it to Classical, and sets aside the 25-minute-plus "Classical" games of those two months (see DECISIONS.md).

## Players and timing (cohort rows, Bullet/Blitz/Rapid/Classical)

- Player-game rows: 5,643,241; cohort players with at least one game: 17,483.
- Games per player: median 26, 90th percentile 883, max 29,932.
- Gap between a player's consecutive games (start to start): median 437 s, 90th percentile 31,504 s. (Proposal's 20-minute Oct 2026 sample: median 187 s; that window could not see gaps over 20 minutes.)
- Draw share: 3.9%. Rows by pool: Blitz 2,806,744, Bullet 1,554,954, Classical 1,281,543.

## Raw Elo expected score vs actual (all cohort rows, all months)

| bin | mean expected | mean actual | rows |
|---|---|---|---|
| 0.0-0.1 | 0.057 | 0.102 | 117,449 |
| 0.1-0.2 | 0.156 | 0.204 | 230,039 |
| 0.2-0.3 | 0.254 | 0.295 | 386,517 |
| 0.3-0.4 | 0.355 | 0.385 | 684,965 |
| 0.4-0.5 | 0.456 | 0.466 | 1,424,946 |
| 0.5-0.6 | 0.542 | 0.533 | 1,462,943 |
| 0.6-0.7 | 0.645 | 0.614 | 673,048 |
| 0.7-0.8 | 0.746 | 0.700 | 366,015 |
| 0.8-0.9 | 0.843 | 0.792 | 204,298 |
| 0.9-1.0 | 0.942 | 0.899 | 93,021 |

Log-loss of the raw Elo expectation: 0.6478 (coin flip 0.6931).
Proposal's 20-minute Oct 2026 sample: expected 0.05 -> actual 0.17, expected 0.95 -> actual 0.85, log-loss 0.684. Compare the first and last bins above.
