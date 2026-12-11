"""Per-game extras from the clocks: estimated game length, berserk, and the previous game's details.

Game length (seconds) is estimated from the clock annotations. For each side:
    time used = first clock - last clock + increment x (moves after the first)
(Lichess does not run the clock on each side's first move.) A side that lost on time also used its last
remaining clock. Berserk (tournaments only: clock halved, no increment) shows as a first clock below 3/4 of the base.
Resigning players' final thinking time is not recorded, so lengths are slightly short for resignations.

Then, per player and pool in time order (the same order as src/data.add_history), the previous game's
termination, plies, length, opponent and end time, and the idle time from its estimated end to this game's start.

Usage: .venv/bin/python -m scripts.build_extra   -> data/rows_extra.parquet (one row per cohort player-game)
"""
import os

import numpy as np
import pandas as pd

from src.data import ROOT, STUDY_MONTHS, harmonise_pool


def game_extras(g):
    tc = g["time_control"].str.split("+", expand=True)
    base = pd.to_numeric(tc[0], errors="coerce").values
    inc = pd.to_numeric(tc[1], errors="coerce").values
    n = len(g)
    dur = np.full(n, np.nan)
    bw = np.zeros(n, bool)
    bb = np.zeros(n, bool)
    clks = g["clk"].values
    res = g["result"].values
    term = g["termination"].values
    for i in range(n):
        c = clks[i]
        if c is None or len(c) < 2 or np.isnan(base[i]):
            continue
        w, b = c[0::2], c[1::2]
        bw[i] = w[0] < 0.75 * base[i]
        bb[i] = b[0] < 0.75 * base[i]
        used_w = w[0] - w[-1] + (0 if bw[i] else inc[i]) * (len(w) - 1)
        used_b = b[0] - b[-1] + (0 if bb[i] else inc[i]) * (len(b) - 1)
        if term[i] == "Time forfeit":  # the loser ran their clock to zero
            if res[i] == "0-1":
                used_w += w[-1]
            elif res[i] == "1-0":
                used_b += b[-1]
        dur[i] = max(used_w, 0) + max(used_b, 0)
    return pd.DataFrame({"game_id": g["game_id"].values, "base_s": base, "inc_s": inc, "duration_s": dur,
                         "berserk_white": bw, "berserk_black": bb})


def main():
    ex = []
    for m in STUDY_MONTHS:
        g = pd.read_parquet(os.path.join(ROOT, "data", "months", f"month={m}", "games.parquet"),
                            columns=["game_id", "time_control", "clk", "result", "termination", "n_ply"])
        e = game_extras(g)
        e["n_ply"] = g["n_ply"].values
        ex.append(e)
        print(m, len(e), flush=True)
    ex = pd.concat(ex).drop_duplicates("game_id").set_index("game_id")

    rows = pd.read_parquet(os.path.join(ROOT, "data", "rows_cohort.parquet"),
                           columns=["player", "opponent", "game_id", "ts", "pool", "is_white", "termination", "score"])
    rows = rows.sort_values(["player", "pool", "ts", "game_id"]).reset_index(drop=True)
    e = ex.loc[rows["game_id"].values]
    rows["base_s"] = e["base_s"].values
    rows["inc_s"] = e["inc_s"].values
    rows["duration_s"] = e["duration_s"].values
    rows["n_ply"] = e["n_ply"].values
    rows["berserk"] = np.where(rows["is_white"] == 1, e["berserk_white"].values, e["berserk_black"].values)
    rows["end_ts"] = rows["ts"] + pd.to_timedelta(rows["duration_s"].fillna(0), unit="s")

    same = (rows["player"] == rows["player"].shift()) & (rows["pool"] == rows["pool"].shift())
    for col in ("termination", "n_ply", "duration_s", "opponent", "score", "end_ts", "berserk"):
        rows["prev_" + col] = rows[col].shift().where(same)
    rows["idle_s"] = (rows["ts"] - pd.to_datetime(rows["prev_end_ts"])).dt.total_seconds()
    rows["rematch"] = same & (rows["opponent"] == rows["prev_opponent"])
    keep = ["player", "game_id", "base_s", "inc_s", "duration_s", "n_ply", "berserk", "prev_termination", "prev_n_ply",
            "prev_duration_s", "prev_score", "prev_berserk", "idle_s", "rematch"]
    out = rows[keep].copy()
    out["prev_n_ply"] = pd.to_numeric(out["prev_n_ply"])
    out["prev_duration_s"] = pd.to_numeric(out["prev_duration_s"])
    out["prev_score"] = pd.to_numeric(out["prev_score"])
    out["prev_berserk"] = out["prev_berserk"].astype("boolean")
    out.to_parquet(os.path.join(ROOT, "data", "rows_extra.parquet"))
    print(out.describe(include="all").T.to_string())


if __name__ == "__main__":
    main()
