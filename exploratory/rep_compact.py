"""REP: turn one streamed 2017 month (scripts.rep_stream output) into a compact, cleaned game table.

Cleaning = src.data.player_rows (study pools Blitz/Bullet/Classical after src.data.harmonise_pool, a result,
>= 2 plies, both ratings present). Time forfeits and resignations are kept like any other result.
Players are stored as 64-bit hashes of the username (pd.util.hash_array), game ids as hashes plus the id string
for cohort games only (to join with data/rows_cohort.parquet). Each game gets:
  ts (start, s since 2017-04-01), end (= ts + clock time both sides used: the project's 'finished' rule),
  fam_name (opening family: the [Opening] header before ':' without '#2'-style suffixes; coded later by
  scripts.rep_openings from fit-only months),
  r_w = White's score minus the April-fit B2 expected score (results/prereg_frozen.json), i.e. the project's surprise,
  plus per-side clock and ending fields used by the style clusters.

Usage: python -m scripts.rep_compact month 2017-08  # one month -> data/rep/compact/month=2017-08.parquet
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.data import WHITE_SCORE

WT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REP = os.path.join(WT, "data", "rep")
STREAM = os.path.join(REP, "stream")
COMPACT = os.path.join(REP, "compact")
POOLS = ["Blitz", "Bullet", "Classical"]
NEW_POOL_MONTHS = {"2017-11", "2017-12"}
T0 = np.datetime64("2017-04-01T00:00:00", "s").astype(np.int64)
COLS = ["game_id", "utc", "white", "black", "white_elo", "black_elo", "result", "pool", "termination", "eco",
        "opening", "n_ply", "base_s", "inc_s", "w_used_s", "b_used_s", "w_last_clk", "b_last_clk", "duration_s", "mate"]


def hash_names(x):
    return pd.util.hash_array(np.asarray(x, dtype=object), categorize=True).astype(np.uint64)


def family_of(opening):
    s = pd.Series(opening, dtype="string").fillna("?")
    f = s.str.split(":").str[0].str.replace(r"\s*#\d+$", "", regex=True).str.strip()
    v = s.str.split(",").str[0].str.replace(r"\s*#\d+$", "", regex=True).str.strip()
    return f, v


def _one(g, m, fz, coh_ids):
    if m in NEW_POOL_MONTHS:
        g["pool"] = g["pool"].replace({"Classical": "Classical25plus", "Standard": "Classical"})
    g = g[g["pool"].isin(POOLS) & g["result"].isin(list(WHITE_SCORE)) & (g["n_ply"] >= 2)
          & g["white_elo"].notna() & g["black_elo"].notna()].reset_index(drop=True)
    ts = pd.to_datetime(g["utc"], format="%Y.%m.%d %H:%M:%S").values.astype("datetime64[s]").astype(np.int64) - T0
    dur = np.nan_to_num(g["duration_s"].values.astype(float), nan=0.0)
    yw = g["result"].map(WHITE_SCORE).values.astype(float)
    diff = (g["white_elo"].values - g["black_elo"].values).astype(float)
    pool = g["pool"].values
    pc = pd.Categorical(pool, categories=POOLS).codes.astype(np.int8)
    pw = np.zeros(len(g))
    for pl in POOLS:
        b = np.array(fz["april_b2"][pl])
        s = pool == pl
        pw[s] = 1 / (1 + np.exp(-(b[0] + b[1] * diff[s] / 400.0 + b[2])))
    fam_name, _ = family_of(g["opening"].values)
    is_coh = g["game_id"].isin(coh_ids).values
    return pd.DataFrame({
        "gid_h": hash_names(g["game_id"].values), "game_id": np.where(is_coh, g["game_id"].values, None),
        "wh": hash_names(g["white"].values), "bh": hash_names(g["black"].values),
        "ts": ts.astype(np.int32), "end": (ts + dur).astype(np.int32), "pool": pc, "fam_name": fam_name.astype(str).values,
        "eco": g["eco"].astype(str).values, "yw": yw.astype(np.float32), "r_w": (yw - pw).astype(np.float32),
        "welo": g["white_elo"].values.astype(np.int16), "belo": g["black_elo"].values.astype(np.int16),
        "n_ply": g["n_ply"].values.astype(np.int16), "base": g["base_s"].values.astype(np.float32),
        "inc": g["inc_s"].values.astype(np.float32), "w_used": g["w_used_s"].values.astype(np.float32),
        "b_used": g["b_used_s"].values.astype(np.float32), "w_last": g["w_last_clk"].values.astype(np.float32),
        "b_last": g["b_last_clk"].values.astype(np.float32),
        "flag": (g["termination"].values == "Time forfeit"), "mate": g["mate"].values.astype(bool)})


def month(m, stream_dir=STREAM, out_dir=COMPACT):
    """Processed in batches of 1M games so peak memory stays a few GB."""
    t0 = time.time()
    assert m.startswith("2017-"), "2017 only"
    fz = json.load(open(os.path.join(WT, "results", "prereg_frozen.json")))
    data_root = os.environ.get("ML4TS_DATA_ROOT", os.path.join(WT, "data"))
    coh_ids = set(pd.read_parquet(os.path.join(data_root, "rows_cohort.parquet"),
                                  columns=["game_id"])["game_id"])
    pf = pq.ParquetFile(os.path.join(stream_dir, f"month={m}", "games.parquet"))
    parts, n0 = [], 0
    for batch in pf.iter_batches(batch_size=1_000_000, columns=COLS):
        g = batch.to_pandas()
        n0 += len(g)
        parts.append(_one(g, m, fz, coh_ids))
        del g
    out = pd.concat(parts, ignore_index=True)
    del parts
    out["fam_name"] = pd.Categorical(out["fam_name"])
    out["eco"] = pd.Categorical(out["eco"])
    out["month"] = m
    os.makedirs(out_dir, exist_ok=True)
    out.to_parquet(os.path.join(out_dir, f"month={m}.parquet.part"), index=False)
    os.replace(os.path.join(out_dir, f"month={m}.parquet.part"), os.path.join(out_dir, f"month={m}.parquet"))
    print(f"{m}: {n0:,} streamed -> {len(out):,} clean study-pool games ({out['game_id'].notna().sum():,} cohort games) "
          f"({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "month":
        for m in sys.argv[2:]:
            month(m)
