"""OPP, all test months (Wed 2 Dec 2026 run). EXPLORATORY (2017 dev): August-December 2017 added to June-July.

Opponent histories for Aug-Dec are rebuilt exactly as scripts.opp_expand built June-July (same stream filter
scripts.opp_stream, same cleaning = src.data.player_rows, April-fit B2 surprises, finished-games-only states, primary
end rule, tau frozen at 30 min / 2 days), but ONE TEST MONTH AT A TIME to keep memory down (a naive Aug-Dec build
needs ~25 GB):
  * test month M uses the streams of M-1 and M (the previous month is warm-up: with tau_slow = 2 days a month of
    history leaves a truncation weight of exp(-15); June in opp_expand also had one month (May) of warm-up);
  * the opponents needed for M (every opponent a cohort player met in M) are split into 4 buckets and each bucket's
    rows are built from the parquet streams batch by batch, so only one bucket's history is ever in memory.
Streams (data/overnight/opp_all/stream/month=2017-07..12) use keep list = every cohort opponent in Aug-Dec; July is
re-streamed only as August's warm-up. June-July opponent states are taken unchanged from opp_expand's cache.

Usage: python -m scripts.opp_allmonths build [2017-08 ...]
"""
import gc
import os
import sys
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from exploratory.opp_common import DATA, POOLS, frozen, surprises
from src.data import NEW_POOL_MONTHS, WHITE_SCORE
from src.form import end_times, form_features_finished

OUT = os.path.join(DATA, "overnight", "opp_all")
OLD = os.path.join(DATA, "overnight", "opp")
TEST_NEW = ["2017-08", "2017-09", "2017-10", "2017-11", "2017-12"]
PREV = {"2017-08": "2017-07", "2017-09": "2017-08", "2017-10": "2017-09", "2017-11": "2017-10", "2017-12": "2017-11"}
PUBLISHED = {"2017-07": 12080314, "2017-08": 12458761, "2017-09": 12564109, "2017-10": 13703878,
             "2017-11": 14306375, "2017-12": 16232215}  # database.lichess.org/standard/counts.txt
NB = 4
COLS = ["game_id", "utc", "white", "black", "white_elo", "black_elo", "result", "pool", "n_ply", "duration_s"]


def rss_gb():
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9  # bytes on macOS


STREAM = os.environ.get("OPP_STREAM_DIR", os.path.join(OUT, "stream"))


def bucket_rows(months, need):
    """Player-rows (one per side) for players in `need`, from the streams of `months`, cleaned as src.data.player_rows."""
    vs = pa.array(sorted(need))
    parts = []
    for m in months:
        pf = pq.ParquetFile(os.path.join(STREAM, f"month={m}", "games.parquet"))
        for b in pf.iter_batches(batch_size=500_000, columns=COLS):
            g = pa.Table.from_batches([b])
            if m in NEW_POOL_MONTHS:  # src.data.harmonise_pool: from Nov 2017 Lichess's "Standard" is the study's Classical
                pl_ = g["pool"].to_numpy(zero_copy_only=False)
                pl_ = np.where(pl_ == "Classical", "Classical25plus", np.where(pl_ == "Standard", "Classical", pl_))
                g = g.set_column(g.schema.get_field_index("pool"), "pool", pa.array(pl_, pa.string()))
            ok = pc.and_(pc.and_(pc.and_(pc.is_in(g["pool"], value_set=pa.array(POOLS)),
                                         pc.is_in(g["result"], value_set=pa.array(list(WHITE_SCORE)))),
                                 pc.and_(pc.greater_equal(g["n_ply"], 2), pc.is_valid(g["white_elo"]))),
                         pc.is_valid(g["black_elo"]))
            iw, ib = pc.is_in(g["white"], value_set=vs), pc.is_in(g["black"], value_set=vs)
            g = g.filter(pc.and_(ok, pc.or_(iw, ib)))
            if len(g) == 0:
                continue
            ws = pc.cast(pc.equal(g["result"], "1-0"), pa.float64()).to_numpy(zero_copy_only=False) + \
                0.5 * pc.cast(pc.equal(g["result"], "1/2-1/2"), pa.float64()).to_numpy(zero_copy_only=False)
            ts = pd.to_datetime(pd.Series(g["utc"].to_numpy(zero_copy_only=False)), format="%Y.%m.%d %H:%M:%S").values
            ts_s = ts.astype("datetime64[s]").astype(np.int64)
            welo = g["white_elo"].to_numpy(zero_copy_only=False).astype(float)
            belo = g["black_elo"].to_numpy(zero_copy_only=False).astype(float)
            dur = g["duration_s"].to_numpy(zero_copy_only=False).astype(float)
            for side, sc, wh, dd in (("white", ws, 1, welo - belo), ("black", 1.0 - ws, 0, belo - welo)):
                t = pa.table({"player": g[side], "pool": g["pool"], "ts_s": pa.array(ts_s), "game_id": g["game_id"],
                              "month": pa.array([m] * len(g)), "is_white": pa.array(np.full(len(g), wh, np.int8)),
                              "score": pa.array(sc), "diff": pa.array(dd), "duration_s": pa.array(dur)})
                parts.append(t.filter(pc.is_in(t["player"], value_set=vs)))
    R = pa.concat_tables(parts).combine_chunks()
    del parts
    # dedupe (player, game_id) across the two months (opp_expand dropped duplicate game ids; there were none)
    key = pc.binary_join_element_wise(R["player"], R["game_id"], "|").to_numpy(zero_copy_only=False)
    _, first = np.unique(key, return_index=True)
    ndup = len(R) - len(first)
    if ndup:
        R = R.take(pa.array(np.sort(first)))
    return R, ndup


def states_for(R, fz):
    taus = [fz["tau_fast_s"], fz["tau_slow_s"]]
    R = R.sort_by([("player", "ascending"), ("pool", "ascending"), ("ts_s", "ascending"), ("game_id", "ascending")])
    pool = R["pool"].to_numpy(zero_copy_only=False)
    r = surprises(R["score"].to_numpy(), R["diff"].to_numpy(), R["is_white"].to_numpy(), pool, fz)
    tsf = R["ts_s"].to_numpy().astype(float)
    pcode = R["player"].dictionary_encode().combine_chunks().indices.to_numpy().astype(np.int64)
    plc = np.zeros(len(R), np.int64)
    for i, pl in enumerate(POOLS):
        plc[pool == pl] = i
    key = pcode * 4 + plc
    grp = np.concatenate([[0], np.cumsum(key[1:] != key[:-1])])
    pos = np.arange(len(R)) - np.concatenate([[0], np.flatnonzero(key[1:] != key[:-1]) + 1])[grp]
    end = end_times(tsf, R["duration_s"].to_numpy(), rule="finished")
    F = form_features_finished(grp, pos, tsf, end, r, taus)
    R = R.append_column("st_f", pa.array(F[:, 0].astype(float))).append_column("st_s", pa.array(F[:, 1].astype(float)))
    return R.append_column("n_prev_stream", pa.array(pos)).append_column("r", pa.array(r))


def validate_june():
    """Code check: rebuild June 2017 from the OLD May+June streams with this bucketed code; it must reproduce
    opp_expand's cache for June exactly (both start the history on 1 May)."""
    global STREAM
    STREAM = os.path.join(OLD, "stream")
    fz = frozen()
    coh = pd.read_parquet(os.path.join(DATA, "rows_cohort.parquet"), columns=["opponent", "game_id", "month", "pool"])
    cm = coh[coh["pool"].isin(POOLS) & (coh["month"] == "2017-06")]
    need = sorted(set(cm["opponent"]))
    coh_games = pa.array(cm["game_id"].unique())
    outs = []
    for k in range(NB):
        R, _ = bucket_rows(["2017-05", "2017-06"], need[k::NB])
        R = states_for(R, fz)
        outs.append(R.filter(pc.and_(pc.is_in(R["game_id"], value_set=coh_games), pc.equal(R["month"], "2017-06")))
                    .select(["player", "game_id", "pool", "st_f", "st_s", "n_prev_stream"]).to_pandas())
        del R
        gc.collect()
    new = pd.concat(outs)
    old = pd.read_parquet(os.path.join(OLD, "expand_oppstates.parquet"),
                          columns=["player", "game_id", "pool", "month", "st_f", "st_s", "n_prev_stream"])
    old = old[old["month"] == "2017-06"]
    j = old.merge(new, on=["player", "game_id", "pool"], how="outer", suffixes=("_old", "_new"), indicator=True)
    msg = (f"June validation: old {len(old):,} rows, new {len(new):,}, matched {(j['_merge'] == 'both').sum():,}; "
           f"max |fast diff| {np.nanmax(np.abs(j.st_f_old - j.st_f_new)):.1e}, max |slow diff| "
           f"{np.nanmax(np.abs(j.st_s_old - j.st_s_new)):.1e}, n_prev equal {(j.n_prev_stream_old == j.n_prev_stream_new).mean():.4%}; "
           f"peak RSS {rss_gb():.1f} GB")
    print(msg, flush=True)
    open(os.path.join(OUT, "validate_june.txt"), "w").write(msg + "\n")
    j[(j["_merge"] == "both") & (j.n_prev_stream_old != j.n_prev_stream_new)].to_parquet(os.path.join(OUT, "validate_june_nprev_diff.parquet"))


def build(months):
    fz = frozen()
    coh = pd.read_parquet(os.path.join(DATA, "rows_cohort.parquet"), columns=["opponent", "game_id", "month", "pool"])
    coh = coh[coh["pool"].isin(POOLS)]
    counts = {}
    for m in sorted(set(months) | {PREV[x] for x in months}):
        p = os.path.join(OUT, "stream", f"month={m}")
        assert os.path.exists(os.path.join(p, "DONE")), f"{m} not streamed"
        counts[m] = eval(open(os.path.join(p, "counts.txt")).read())
        ok = counts[m]["all"] == PUBLISHED[m]
        print(f"{m}: {counts[m]} published {PUBLISHED[m]:,} {'MATCH' if ok else 'MISMATCH'}", flush=True)
        if not ok:
            raise SystemExit(f"count mismatch in {m}; stopping")
    for m in months:
        t0 = time.time()
        cm = coh[coh["month"] == m]
        need = sorted(set(cm["opponent"]))
        coh_games = pa.array(cm["game_id"].unique())
        outs, nrows, ndups = [], 0, 0
        for k in range(NB):
            R, ndup = bucket_rows([PREV[m], m], need[k::NB])
            nrows += len(R)
            ndups += ndup
            R = states_for(R, fz)
            keep = pc.and_(pc.is_in(R["game_id"], value_set=coh_games), pc.equal(R["month"], m))
            outs.append(R.filter(keep).select(["player", "game_id", "pool", "month", "ts_s", "st_f", "st_s",
                                               "n_prev_stream", "r"]))
            del R
            gc.collect()
            print(f"  {m} bucket {k}: done ({time.time() - t0:.0f} s, peak RSS so far {rss_gb():.1f} GB)", flush=True)
        out = pa.concat_tables(outs)
        pq.write_table(out, os.path.join(OUT, f"oppstates_{m}.parquet"))
        with open(os.path.join(OUT, "build_counts.txt"), "a") as f:
            f.write(f"{m}\tneed_opponents={len(need)}\thistory_rows={nrows}\tdup_rows={ndups}\tout_rows={len(out)}\t"
                    f"cohort_rows={len(cm)}\tsecs={time.time() - t0:.0f}\tpeak_rss_gb={rss_gb():.1f}\n")
        print(f"{m}: {len(need):,} opponents, {nrows:,} history rows, {len(out):,} cohort-game rows "
              f"({time.time() - t0:.0f} s)", flush=True)
        del outs, out
        gc.collect()


def fit():
    """Run scripts.opp_expand.fit UNCHANGED on June-December: its module globals are pointed at the combined cache
    (May-July from opp_expand, Aug-Dec from build()) and at this run's output folder, so nothing of the 1 Dec run is
    overwritten. Then add per-month two-way intervals from the per-row losses it writes."""
    import shutil
    from exploratory import opp_expand as E
    from exploratory.opp_common import fmt, twoway_draws
    old = pd.read_parquet(os.path.join(OLD, "expand_oppstates.parquet"))
    new = [pd.read_parquet(os.path.join(OUT, f"oppstates_{m}.parquet")) for m in TEST_NEW]
    comb = pd.concat([old] + new, ignore_index=True)
    assert not comb.duplicated(["player", "game_id"]).any()
    cache = os.path.join(OUT, "oppstates_all.parquet")
    comb.to_parquet(cache, index=False)
    del old, new, comb
    gc.collect()
    oc = pd.read_csv(os.path.join(OLD, "expand_counts.csv"), index_col=0).iloc[:, 0].to_dict()
    for m in TEST_NEW:
        oc[m] = open(os.path.join(OUT, "stream", f"month={m}", "counts.txt")).read().strip()
    pd.Series(oc).to_csv(os.path.join(OUT, "expand_counts.csv"))
    fake_wt = os.path.join(OUT, "fitwt")
    os.makedirs(os.path.join(fake_wt, "results"), exist_ok=True)
    E.CACHE, E.OUT, E.WT = cache, OUT, fake_wt
    E.TEST = ["2017-06", "2017-07"] + TEST_NEW
    E.PUBLISHED = {**E.PUBLISHED, **PUBLISHED}
    E.fit()
    shutil.copy(os.path.join(fake_wt, "results", "overnight_opp_expand.md"),
                os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results",
                             "opp_all_months_tables.md"))
    d = pd.read_parquet(os.path.join(OUT, "expand_rows.parquet"))
    cols = [("own form: F2all − B2all", "d__F2all__B2all"), ("**opponent form: F2all+opp − F2all**", "d__F2all+opp__F2all"),
            ("own×opp products", "d__F2all+opp+int__F2all+opp"), ("one weight on (own − opp): diff − F2", "d__diff__F2"),
            ("free opp weights − diff", "d__F2+opp__diff")]
    V = d[[c for _, c in cols]].values
    rows = []
    for m in ["all"] + E.TEST:
        s = np.ones(len(d), bool) if m == "all" else (d["month"].values == m)
        dr = twoway_draws(d["player"].values[s], d["opponent"].values[s], V[s], n_boot=1000, seed=0)
        rows.append({"month": "June–December" if m == "all" else m, "rows": f"{s.sum():,}",
                     **{lab: fmt(V[s, j].mean(), dr[:, j]) for j, (lab, _) in enumerate(cols)}})
        print(m, "done", flush=True)
    by_pool = []
    for pl in POOLS:
        for m in E.TEST:
            s = (d["pool"].values == pl) & (d["month"].values == m)
            by_pool.append({"pool": pl, "month": m, "opp gain": f"{V[s, 1].mean() * 1e4:+.2f}"})
    bp = pd.DataFrame(by_pool).pivot(index="pool", columns="month", values="opp gain").reset_index()
    md = ["# Opponent form by month, June–December 2017 (EXPLORATORY (2017 dev))", "",
          "Two-way player × opponent 95% intervals, 1,000 resamples, seed 0, each month resampled on its own. "
          "×10⁻⁴ nats per player-game; negative = the first model is better.", "",
          pd.DataFrame(rows).to_markdown(index=False), "",
          "Opponent-form gain (F2all+opp − F2all) by pool and month, point estimates:", "", bp.to_markdown(index=False), ""]
    open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results",
                      "opp_all_months_bymonth.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    if sys.argv[1] == "validate":
        validate_june()
    if sys.argv[1] == "build":
        build(sys.argv[2:] or TEST_NEW)
    if sys.argv[1] == "fit":
        fit()
