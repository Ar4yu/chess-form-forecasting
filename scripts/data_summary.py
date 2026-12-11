"""Batch 1 sanity report: results/data_summary.md.

Usage: .venv/bin/python -m scripts.data_summary   (after scripts.run_baselines has built data/rows_cohort.parquet)
"""
import ast
import os

import numpy as np
import pandas as pd

from src.data import ROOT, STUDY_MONTHS, available_months, load_games
from src.models import log_loss_rows


def read_counts(month):
    with open(os.path.join(ROOT, "data", "months", f"month={month}", "counts.txt")) as f:
        return ast.literal_eval(f.read())


def published_counts():
    """Game counts Lichess lists on database.lichess.org (saved in results/lichess_published_counts_2017.txt)."""
    names = {"April": "04", "May": "05", "June": "06", "July": "07", "August": "08", "September": "09",
             "October": "10", "November": "11", "December": "12"}
    out = {}
    with open(os.path.join(ROOT, "results", "lichess_published_counts_2017.txt")) as f:
        for line in f:
            parts = line.split()
            out[f"2017-{names[parts[2]]}"] = int(parts[-1].replace(",", ""))
    return out


def main():
    published = published_counts()
    months = [m for m in STUDY_MONTHS if m in available_months()]
    rows = pd.read_parquet(os.path.join(ROOT, "data", "rows_cohort.parquet"))
    lines = ["# Data summary (cohort: sha1(lower(username)) mod 40 == 0)", "",
             "Source: Lichess standard rated monthly dumps, streamed and filtered (never saved whole).", "",
             "## Per month", "",
             "| month | all rated games | Lichess's published count | games in kept pools | distinct players | cohort players | cohort games | "
             "cohort games with clocks | with evals |",
             "|---|---|---|---|---|---|---|---|---|"]
    tot = {"all": 0, "cohort": 0}
    for m in months:
        c = read_counts(m)
        g = load_games([m])
        tot["all"] += c["all"]
        tot["cohort"] += c["cohort_games"]
        pub = published.get(m)
        lines.append(f"| {m} | {c['all']:,} | {pub:,}{' (match)' if pub == c['all'] else ' (MISMATCH)'} | {c['kept_pool']:,} | {c['distinct_players']:,} | "
                     f"{c['cohort_players']:,} | {c['cohort_games']:,} | {g['has_clk'].mean():.1%} | "
                     f"{g['has_eval'].mean():.1%} |")
    lines += ["", f"Total: {tot['all']:,} rated games streamed; {tot['cohort']:,} cohort games kept.", ""]

    pools = pd.Series({p: 0 for p in []}, dtype=int)
    for m in months:
        pools = pools.add(pd.Series(read_counts(m)["pools"]), fill_value=0)
    lines += ["## Rating pools across all streamed games", "",
              "| pool | games |", "|---|---|"]
    for p, n in pools.sort_values(ascending=False).items():
        lines.append(f"| {p} | {int(n):,} |")
    lines += ["", "Raw labels from the dumps. \"Standard\" exists only in November-December 2017 (Lichess's 8-25 minute "
              "pool); the analysis maps it to Classical, and sets aside the 25-minute-plus \"Classical\" games of those "
              "two months (see DECISIONS.md)."]

    # Gap between a player's consecutive games, any pool (start to start).
    r = rows.sort_values(["player", "ts"])
    same = r["player"].values[1:] == r["player"].values[:-1]
    gaps = np.diff(r["ts"].values.astype("datetime64[s]").astype(np.int64))[same]
    per_player = rows.groupby("player").size()
    lines += ["", "## Players and timing (cohort rows, Bullet/Blitz/Rapid/Classical)", "",
              f"- Player-game rows: {len(rows):,}; cohort players with at least one game: {len(per_player):,}.",
              f"- Games per player: median {per_player.median():.0f}, 90th percentile {per_player.quantile(0.9):.0f}, "
              f"max {per_player.max():,}.",
              f"- Gap between a player's consecutive games (start to start): median {np.median(gaps):.0f} s, "
              f"90th percentile {np.percentile(gaps, 90):,.0f} s. "
              f"(Proposal's 20-minute Oct 2026 sample: median 187 s; that window could not see gaps over 20 minutes.)",
              f"- Draw share: {(rows['score'] == 0.5).mean():.1%}. Rows by pool: "
              + ", ".join(f"{k} {v:,}" for k, v in rows['pool'].value_counts().items()) + "."]

    # Raw Elo expected score vs actual, in bins of 0.1.
    idx = np.clip((rows["p_elo"].values * 10).astype(int), 0, 9)
    tab = rows.groupby(idx).agg(expected=("p_elo", "mean"), actual=("score", "mean"), n=("score", "size"))
    ll = log_loss_rows(rows["score"].values, rows["p_elo"].values).mean()
    lines += ["", "## Raw Elo expected score vs actual (all cohort rows, all months)", "",
              "| bin | mean expected | mean actual | rows |", "|---|---|---|---|"]
    for b, t in tab.iterrows():
        lines.append(f"| {b / 10:.1f}-{(b + 1) / 10:.1f} | {t['expected']:.3f} | {t['actual']:.3f} | {int(t['n']):,} |")
    lines += ["", f"Log-loss of the raw Elo expectation: {ll:.4f} (coin flip 0.6931).",
              "Proposal's 20-minute Oct 2026 sample: expected 0.05 -> actual 0.17, expected 0.95 -> actual 0.85, "
              "log-loss 0.684. Compare the first and last bins above."]
    with open(os.path.join(ROOT, "results", "data_summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
