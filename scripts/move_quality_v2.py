"""Batch 5: move quality at a scale that can answer something.

Stockfish can only run on games whose moves were kept: the fixed 5% subsample (sha1(game id) mod 20 == 0).
From those, June-December 2017 games of ESTABLISHED players (replayed Glicko-2 RD < 110), with 10+ plies and a previous
game in the pool, are put in 6 strata. Games already analysed on Lichess are NOT excluded: whether a game was analysed
depends on the streak state and the idle time (draft/eval_selection.md), so excluding them would select the sample.
All sampled games are evaluated by our own Stockfish, so there is one evaluation source.

    streak state of the player before the game:  after 3+ losses | after 3+ wins | neutral (streak of at most 1)
  x idle time since the previous game:            quick (< 10 min) | slow (> 1 h)

Only players who have games in the neutral stratum and in at least one streak stratum are eligible, so every
streak game has controls from the same player. Each stratum is sampled at random (seed 0) and every estimate is
weighted by 1 / (sampling probability of the stratum). Analysis compares a player's streak games with the same
player's neutral games (player fixed effects), in quick and slow returns, controlling for opponent rating and hour.

Usage:
  .venv/bin/python -m scripts.move_quality_v2 sample        # build the stratified sample (data/sf2_sample.parquet)
  .venv/bin/python -m scripts.move_quality_v2 time          # time 100 games
  .venv/bin/python -m scripts.move_quality_v2 engine N      # evaluate up to N per stratum (resumable)
  .venv/bin/python -m scripts.move_quality_v2 analyse
"""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from scripts.move_quality import NODES, WORKERS, _start_engine, evaluate_game
from src.data import ROOT
from src.timescale_tools import load_test_rows

SEED = 0
SAMPLE_PATH = os.path.join(ROOT, "data", "sf2_sample.parquet")
EVAL_PATH = os.path.join(ROOT, "data", "sf2_evals.parquet")
TEST_MONTHS = ["2017-06", "2017-07", "2017-08", "2017-09", "2017-10", "2017-11", "2017-12"]


def strata_frame():
    pred = load_test_rows()
    san = pd.concat([pd.read_parquet(os.path.join(ROOT, "data", "months", f"month={m}", "san.parquet"))
                     for m in TEST_MONTHS], ignore_index=True)
    d = pred[pred["game_id"].isin(san["game_id"]) & pred["established"]
             & (pred["n_ply"] >= 10) & pred["idle_s"].notna()].copy()
    state = np.select([d["loss_streak"] >= 3, d["win_streak"] >= 3,
                       (d["loss_streak"] <= 1) & (d["win_streak"] <= 1)], ["3+ losses", "3+ wins", "neutral"], "other")
    speed = np.select([d["idle_s"] < 600, d["idle_s"] > 3600], ["quick", "slow"], "middle")
    d["state"], d["speed"] = state, speed
    d = d[(d["state"] != "other") & (d["speed"] != "middle")]
    has_neutral = d[d["state"] == "neutral"].groupby("player").size().index
    has_streak = d[d["state"] != "neutral"].groupby("player").size().index
    d = d[d["player"].isin(has_neutral.intersection(has_streak))]
    d["stratum"] = d["state"] + ", " + d["speed"]
    return d, san


def build_sample(per_stratum=4000):
    d, san = strata_frame()
    rng = np.random.default_rng(SEED)
    d["u"] = rng.random(len(d))       # random order within stratum; the first n are the sample
    d = d.sort_values(["stratum", "u"])
    d["rank"] = d.groupby("stratum").cumcount()
    d["N_stratum"] = d.groupby("stratum")["game_id"].transform("size")
    d = d[d["rank"] < per_stratum].merge(san, on="game_id")
    cols = ["player", "game_id", "pool", "ts", "month", "is_white", "elo", "opp_elo", "score", "loss_streak",
            "win_streak", "idle_s", "state", "speed", "stratum", "rank", "N_stratum", "san", "n_ply", "resid"]
    d[cols].to_parquet(SAMPLE_PATH)
    print(d.groupby("stratum").agg(sampled=("game_id", "size"), eligible=("N_stratum", "first"),
                                   players=("player", "nunique")).to_string())


def run(n_per_stratum, timing=False):
    s = pd.read_parquet(SAMPLE_PATH)
    # interleave strata so that a run cut short still has balanced strata
    s = s[s["rank"] < n_per_stratum].sort_values(["rank", "stratum"]).drop_duplicates("game_id")
    done = pd.read_parquet(EVAL_PATH) if os.path.exists(EVAL_PATH) and not timing else None
    todo = s.head(100) if timing else s
    if done is not None:
        todo = todo[~todo["game_id"].isin(done["game_id"])]
    print(f"evaluating {len(todo):,} games at {NODES:,} nodes, {WORKERS} workers", flush=True)
    start = time.time()
    results = []
    with Pool(WORKERS, initializer=_start_engine) as pool:
        for k, (gid, cps) in enumerate(pool.imap(evaluate_game, zip(todo["game_id"], todo["san"]), chunksize=4)):
            if cps is not None:
                results.append({"game_id": gid, "cps": cps})
            if (k + 1) % 500 == 0 and not timing:
                _save(results, done)
                print(f"  {k + 1:,} games, {time.time() - start:.0f} s", flush=True)
    elapsed = time.time() - start
    print(f"{len(todo):,} games ({todo['n_ply'].sum():,} plies) in {elapsed:.0f} s: "
          f"{len(todo) / elapsed * 3600:,.0f} games per hour", flush=True)
    if not timing:
        _save(results, done)


def _save(results, done):
    new = pd.DataFrame(results)
    out = pd.concat([done, new], ignore_index=True) if done is not None else new
    out.drop_duplicates("game_id").to_parquet(EVAL_PATH)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "sample":
        build_sample()
    elif cmd == "time":
        run(100, timing=True)
    elif cmd == "engine":
        run(int(sys.argv[2]))
    elif cmd == "analyse":
        from scripts.move_quality_v2_analyse import main
        main()
