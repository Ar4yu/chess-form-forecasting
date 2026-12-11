"""REP part B: choose which cohort games Stockfish evaluates (EXPLORATORY, 2017 dev).

Every cohort player (src.pgn_stream hash bucket) active in Aug-Dec 2017 in the study pools gets up to 15 games per
calendar month evaluated, in three tiers of 5 (random order within the player-month, by a hash of the game id, so it
uses no outcome information). Tier 1 is evaluated first for every month, then tier 2, then tier 3, so a run that is
stopped early still covers every player, just more thinly. All of a player's other games still count as test rows;
only the accuracy state is built from the evaluated subset.

Writes data/rep/engine/select.parquet (game_id, month, tier).
"""
import hashlib
import os

import numpy as np
import pandas as pd

WT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MONTHS = ["2017-08", "2017-09", "2017-10", "2017-11", "2017-12"]
r = pd.read_parquet(os.path.join(os.environ.get("ML4TS_DATA_ROOT", os.path.join(WT, "data")), "rows_cohort.parquet"),
                    columns=["player", "game_id", "month", "pool"])
r = r[r["pool"].isin(["Blitz", "Bullet", "Classical"]) & r["month"].isin(MONTHS)].copy()
r["h"] = [int(hashlib.sha1(("rep-engine|" + g).encode()).hexdigest()[:8], 16) for g in r["game_id"]]
r = r.sort_values(["player", "month", "h"])
r["rank"] = r.groupby(["player", "month"]).cumcount()
s = r[r["rank"] < 15].copy()
s["tier"] = s["rank"] // 5 + 1
s = s.sort_values("tier").drop_duplicates("game_id", keep="first")[["game_id", "month", "tier"]]
os.makedirs(os.path.join(WT, "data", "rep", "engine"), exist_ok=True)
s.to_parquet(os.path.join(WT, "data", "rep", "engine", "select.parquet"), index=False)
print(s.groupby(["tier", "month"]).size().unstack())
print("total", len(s))
