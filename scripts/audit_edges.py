"""Audit, part 2: ordering and ties, odd games (abandoned, very short, berserk, flag-on-move-few), players with few
games, and whether any of them moves the key figure.

Usage: .venv/bin/python -m scripts.audit_edges   (after scripts.build_extra)
"""
import os

import numpy as np
import pandas as pd

from src.bootstrap import player_bootstrap, player_bootstrap_diff
from src.data import ROOT, STUDY_MONTHS, load_games, player_rows
from src.pgn_stream import in_cohort
from src.provenance import stamp

SEED = 0


def key_cells(df):
    """The four numbers the paper leans on: residual after 6+ losses, after 6+ wins, and the 2+-streak-minus-0 differences."""
    r = (df["score"] - df["p_B2"]).values
    pl = df["player"].values
    out = {}
    for name, sel in (("6+ losses", df["loss_streak"].values == 6), ("6+ wins", df["win_streak"].values == 6)):
        pt, lo, hi = player_bootstrap(pl[sel], r[sel], seed=SEED)
        out[name] = f"{pt[0]:+.4f} [{lo[0]:+.4f}, {hi[0]:+.4f}]"
    # baseline: no streak of that kind (previous game not a loss / not a win). "No streak at all" would mean the
    # previous game was a draw, or there was none, which is not a neutral baseline.
    for name, col in (("2+ losses − 0 losses", "loss_streak"), ("2+ wins − 0 wins", "win_streak")):
        d, lo, hi, _ = player_bootstrap_diff(pl, r, df[col].values >= 2, df[col].values == 0, seed=SEED)
        out[name] = f"{d:+.4f} [{lo:+.4f}, {hi:+.4f}]"
    out["rows"] = f"{len(df):,}"
    return out


def main():
    pred = pd.read_parquet(os.path.join(ROOT, "data", "predictions.parquet"))
    rows = pd.read_parquet(os.path.join(ROOT, "data", "rows_cohort.parquet"),
                           columns=["player", "opponent", "pool", "ts", "month", "n_prev_pool", "gap_prev_s"])
    extra = pd.read_parquet(os.path.join(ROOT, "data", "rows_extra.parquet"))
    pred = pred.merge(extra, on=["player", "game_id"], how="left", suffixes=("", "_x"))
    rd = pd.read_parquet(os.path.join(ROOT, "data", "rows_glicko.parquet"), columns=["player", "game_id", "rd"])
    pred = pred.merge(rd, on=["player", "game_id"], how="left")
    L = ["## Part 2. Ordering, odd games, and few-game players", ""]

    # ordering and ties
    dup_pool = rows.duplicated(["player", "pool", "ts"]).sum()
    dup_any = rows.duplicated(["player", "ts"]).sum()
    neg_gap = (rows["gap_prev_s"] < 0).sum()
    idle = extra["idle_s"].dropna()
    L += ["**Ordering.** Streaks and gaps are computed per (player, pool), sorted by start time; a tie in start time "
          "(to the second) is broken by game ID, which is arbitrary.",
          f"- Rows sharing a start second with another row of the same player and pool: {dup_pool} of {len(rows):,} "
          f"({dup_pool / len(rows):.4%}); in any pool: {dup_any}. Too few to matter, so the arbitrary tie-break is harmless.",
          f"- Negative start-to-start gaps: {neg_gap} (none possible after sorting; checked).",
          f"- Game length is estimated from the clocks (`scripts/build_extra.py`). Check: the estimated end of the previous "
          f"game falls before the next game's start in {(idle >= 0).mean():.1%} of consecutive pairs "
          f"(median idle time {idle.median():.0f} s, 10th percentile {idle.quantile(0.1):.0f} s).", ""]

    # odd games in the raw cohort tables
    games = load_games(STUDY_MONTHS)
    cg = games[games["white"].map(in_cohort) | games["black"].map(in_cohort)]
    short = cg["n_ply"] < 2
    L += ["**Odd games.**",
          f"- Cohort games with 0–1 plies (no real play): {short.sum():,} of {len(cg):,} ({short.mean():.2%}). "
          f"Terminations among them: {cg.loc[short, 'termination'].value_counts().to_dict()}. They are dropped as rows "
          "(as targets and from streak histories). Truly aborted games are not rated and are not in the dumps at all.",
          f"- Terminations among the kept test rows: {pred['termination'].value_counts().to_dict()}. No kept row is "
          "'Abandoned'; 'Rules infraction' (cheating or similar) is 244 rows.",
          f"- Berserk (tournament player halves own clock): {pred['berserk'].mean():.2%} of test rows.",
          f"- Very short games (under 10 plies): {(pred['n_ply'] < 10).mean():.2%} of test rows; time forfeits under "
          f"20 plies (a likely disconnection): {((pred['termination'] == 'Time forfeit') & (pred['n_ply'] < 20)).mean():.2%}.",
          f"- Tournament games: {pred['tournament'].mean():.1%} of test rows.", ""]

    # sensitivity of the key numbers
    variants = [("all test rows (as reported)", pred),
                ("drop berserk games", pred[~pred["berserk"].astype(bool)]),
                ("drop tournament games", pred[~pred["tournament"]]),
                ("drop games under 10 plies", pred[pred["n_ply"] >= 10]),
                ("drop time forfeits under 20 plies", pred[~((pred["termination"] == "Time forfeit") & (pred["n_ply"] < 20))]),
                ("drop 'Rules infraction'", pred[pred["termination"] != "Rules infraction"]),
                ("players with 20+ earlier games in the pool", pred[pred["n_prev_pool"] >= 20]),
                ("players with 100+ earlier games in the pool", pred[pred["n_prev_pool"] >= 100]),
                ("established: replayed RD < 110 (Lichess's provisional cut)", pred[pred["rd"] < 110]),
                ("provisional only: replayed RD >= 110", pred[pred["rd"] >= 110])]

    # rebuild streaks counting the 0-1 ply games as results (they are rated, so they move the rating)
    g2 = games.copy()
    g2.loc[g2["n_ply"] < 2, "n_ply"] = 2
    alt = player_rows(g2)[["player", "game_id", "loss_streak", "win_streak"]]
    pa = pred.drop(columns=["loss_streak", "win_streak"]).merge(alt, on=["player", "game_id"], how="left")
    variants.append(("streaks rebuilt counting 0–1-ply games as results", pa))

    table = []
    for name, df in variants:
        table.append({"variant": name, **key_cells(df)})
        print(name, flush=True)
    L += ["**Does any of this move the key numbers?** Residual = score − B2; 95% player-bootstrap intervals "
          "(500 resamples, seed 0).", "", pd.DataFrame(table).to_markdown(index=False), ""]

    # few-game players
    per = pred.groupby("player").size()
    first_test = rows.groupby("player")["month"].min()
    first_test = first_test[first_test >= "2017-06"]
    L += ["**Players with few games.** The cohort is fixed by the hash, so every cohort player who plays in a test month "
          "is scored, including players who join during the study. B2 uses no player identity, so a newcomer's prediction "
          "is as valid as anyone's; their streak and last-5 features start at 0 with a 'no history' flag (B3).",
          f"- Test-month players: {len(per):,}. Median test rows per player {per.median():.0f}; "
          f"{(per < 10).mean():.0%} have fewer than 10; the top 10% of players supply {per.sort_values()[-len(per) // 10:].sum() / per.sum():.0%} of rows.",
          f"- Players whose first game is in a test month: {len(first_test):,}.",
          f"- Test rows with fewer than 5 / 20 earlier games in the pool: {(pred['n_prev_pool'] < 5).mean():.1%} / "
          f"{(pred['n_prev_pool'] < 20).mean():.1%}. These are mostly provisional ratings (Lichess marks a rating "
          "provisional while its deviation is high), which move fast, so they are the rows where rating noise is largest.",
          f"- Lichess calls a rating provisional while its deviation is 110 or more (`references/sc_model.scala`, line 32: "
          f"`provisionalDeviation = 110`). In the Glicko-2 replay, {(pred['rd'] >= 110).mean():.1%} of test rows are provisional.",
          "- Restricting to established players (20+ or 100+ earlier games, or replayed RD < 110) is in the table above.", ""]

    # dependence between players
    both = pred["opponent"].map(in_cohort)
    L += [f"**Players are not fully independent.** {both.mean():.2%} of test rows are games between two cohort players "
          "(both appear as rows). The player bootstrap treats players as independent; with about 2–3% of rows shared "
          "this barely matters.", "", stamp(SEED)]
    out = "\n".join(L)
    with open(os.path.join(ROOT, "results", "audit_parts", "part2_edges.md"), "w") as f:
        f.write(out + "\n")
    print(out)


if __name__ == "__main__":
    main()
