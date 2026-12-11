"""Turn filtered game tables into one row per (cohort player, game), with history features.

Every feature uses only games strictly before the current one, so it is available at the forecast origin.
"""
import glob
import os

import numpy as np
import pandas as pd

from src.pgn_stream import in_cohort

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STUDY_MONTHS = ["2017-04", "2017-05", "2017-06", "2017-07", "2017-08",
                "2017-09", "2017-10", "2017-11", "2017-12"]
STUDY_POOLS = ["Bullet", "Blitz", "Rapid", "Classical"]
STREAK_CAP = 6
WHITE_SCORE = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}


def load_games(months, kind="games"):
    frames = []
    for m in months:
        path = os.path.join(ROOT, "data", "months", f"month={m}", f"{kind}.parquet")
        if os.path.exists(path):
            df = pd.read_parquet(path, columns=None if kind == "san" else GAME_COLS)
            df["month"] = m
            if kind != "san":
                df["pool"] = harmonise_pool(df["pool"], m)
            frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# From November 2017 the dumps label Lichess's 8-25 minute games "Standard" and keep "Classical" only for
# games of 25 minutes or more. A player's "Standard" rating continues their October Classical rating
# (checked: correlation 0.974, median gap 29 points), so it is the same pool as Classical in April-October.
# The new 25-minute-plus pool is a separate rating series, so it is set aside (about 2-3% of those months).
NEW_POOL_MONTHS = {"2017-11", "2017-12"}


def harmonise_pool(pool, month):
    if month not in NEW_POOL_MONTHS:
        return pool
    return pool.replace({"Classical": "Classical25plus", "Standard": "Classical"})


GAME_COLS = ["game_id", "utc", "white", "black", "white_elo", "black_elo", "white_diff", "black_diff",
             "result", "pool", "tournament", "time_control", "termination", "white_title", "black_title",
             "n_ply", "has_clk", "has_eval"]


def elo_expected(diff):
    """Raw Elo expected score for a rating difference (player minus opponent)."""
    return 1.0 / (1.0 + 10.0 ** (-diff / 400.0))


def player_rows(games, who="cohort"):
    """One row per game from the point of view of each player we follow.

    who="cohort": players whose username hash is in the cohort bucket.
    who="bot":    BOT-titled players (placebo).
    """
    g = games[games["pool"].isin(STUDY_POOLS) & games["result"].isin(WHITE_SCORE) & (games["n_ply"] >= 2)
              & games["white_elo"].notna() & games["black_elo"].notna()].copy()
    g["ts"] = pd.to_datetime(g["utc"], format="%Y.%m.%d %H:%M:%S")
    white_score = g["result"].map(WHITE_SCORE)
    out = []
    for side, opp in (("white", "black"), ("black", "white")):
        if who == "cohort":
            keep = g[side].map(in_cohort)
        else:
            keep = g[f"{side}_title"] == "BOT"
        s = g[keep]
        out.append(pd.DataFrame({
            "player": s[side].values,
            "opponent": s[opp].values,
            "game_id": s["game_id"].values,
            "ts": s["ts"].values,
            "month": s["month"].values,
            "pool": s["pool"].values,
            "is_white": 1 if side == "white" else 0,
            "elo": s[f"{side}_elo"].astype(float).values,
            "opp_elo": s[f"{opp}_elo"].astype(float).values,
            "rating_change": s[f"{side}_diff"].astype(float).values,
            "opp_rating_change": s[f"{opp}_diff"].astype(float).values,
            "opp_is_bot": (s[f"{opp}_title"] == "BOT").values,
            "score": (white_score[keep] if side == "white" else 1.0 - white_score[keep]).values,
            "termination": s["termination"].values,
            "tournament": s["tournament"].values,
            "has_eval": s["has_eval"].values,
        }))
    rows = pd.concat(out, ignore_index=True)
    rows["diff"] = rows["elo"] - rows["opp_elo"]
    rows["p_elo"] = elo_expected(rows["diff"])
    return add_history(rows)


def add_history(rows):
    """Streaks, last-5 residual and gaps, from each player's earlier games in the same rating pool."""
    rows = rows.sort_values(["player", "pool", "ts", "game_id"]).reset_index(drop=True)
    n = len(rows)
    loss_streak = np.zeros(n, dtype=np.int16)
    win_streak = np.zeros(n, dtype=np.int16)
    last5_resid = np.zeros(n)
    n_prev = np.zeros(n, dtype=np.int32)
    gap_prev = np.full(n, np.nan)

    player = rows["player"].values
    pool = rows["pool"].values
    score = rows["score"].values
    resid = score - rows["p_elo"].values
    ts = rows["ts"].values.astype("datetime64[s]").astype(np.int64)

    losses = wins = 0
    recent = []
    for i in range(n):
        if i == 0 or player[i] != player[i - 1] or pool[i] != pool[i - 1]:
            losses = wins = 0
            recent = []
            count = 0
        else:
            gap_prev[i] = ts[i] - ts[i - 1]
        loss_streak[i] = min(losses, STREAK_CAP)
        win_streak[i] = min(wins, STREAK_CAP)
        last5_resid[i] = np.mean(recent) if recent else 0.0
        n_prev[i] = count
        # update with this game's result, for the next game
        if score[i] == 0.0:
            losses, wins = losses + 1, 0
        elif score[i] == 1.0:
            losses, wins = 0, wins + 1
        else:  # a draw ends both streaks
            losses = wins = 0
        recent = (recent + [resid[i]])[-5:]
        count += 1

    rows["loss_streak"] = loss_streak
    rows["win_streak"] = win_streak
    rows["signed_streak"] = win_streak.astype(int) - loss_streak.astype(int)
    rows["last5_resid"] = last5_resid
    rows["n_prev_pool"] = n_prev
    rows["gap_prev_s"] = gap_prev
    return rows


def available_months():
    found = []
    for path in sorted(glob.glob(os.path.join(ROOT, "data", "months", "month=*", "DONE"))):
        found.append(path.split("month=")[1].split(os.sep)[0])
    return found
