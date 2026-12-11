"""OPP step 2 (expanded version). EXPLORATORY (2017 dev).

Every opponent a cohort player met in May-July 2017 (study pools) gets their full rated history rebuilt from the raw
monthly dumps (scripts.opp_stream: May, June, July 2017, streamed, never stored), with the project's cleaning rules
(src.data.player_rows: study pools, a result, >= 2 plies, both ratings present; forfeits and resignations kept).
Each of their games gets the April-fit B2 surprise and their finished-games-only fast/slow states (primary end
rule, tau frozen). The opponent's state at a cohort game is their state in their own row of that game, so it uses
only their games that had ended before the cohort game started.

Rolling origins with opponent states (they exist from May): test June = fit on May rows; test July = fit on May-June.
May rows before 8 May are left out of fitting (the 2-day state needs about a week of history). Every covered test
row is scored. Models as in scripts.opp_quick; the headline is F2all+opp vs F2all (the paper's F2, fitted on all
cohort rows of all earlier months, plus opponent terms fitted with F2all as a fixed offset).

Usage: python -m scripts.opp_expand [build|fit|all]
"""
import os
import sys
import time

import numpy as np
import pandas as pd

from exploratory.opp_common import (MONTHS, OUT, POOLS, WT, fit_logit_offset, fmt, frozen, load_cohort, predict_offset,
                                surprises, twoway_draws)
from src.data import WHITE_SCORE
from src.form import end_times, fit_logit, form_features_finished, logloss, predict_logit
from src.provenance import stamp

SEED = 0
STREAM_MONTHS = ["2017-05", "2017-06", "2017-07"]
TEST = ["2017-06", "2017-07"]
WARMUP_END = np.datetime64("2017-05-08T00:00:00")
CACHE = os.path.join(OUT, "expand_oppstates.parquet")
PUBLISHED = {"2017-05": 11693919, "2017-06": 11512600, "2017-07": 12080314}


def build():
    """Arrow-based so ~65M player-rows fit in memory: filter, sort, compute states, keep only cohort games' rows."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    t0 = time.time()
    fz = frozen()
    taus = [fz["tau_fast_s"], fz["tau_slow_s"]]
    coh = pd.read_parquet(os.path.join(OUT, "..", "..", "rows_cohort.parquet"),
                          columns=["player", "opponent", "game_id", "month", "pool"])
    coh = coh[coh["pool"].isin(POOLS) & coh["month"].isin(STREAM_MONTHS)]
    need_players = pa.array(sorted(set(coh["opponent"])))
    coh_games = pa.array(coh["game_id"].unique())
    tabs, counts = [], {}
    for m in STREAM_MONTHS:
        p = os.path.join(OUT, "stream", f"month={m}")
        if not os.path.exists(os.path.join(p, "DONE")):
            print(f"{m} not streamed yet; stopping at the months available")
            break
        counts[m] = eval(open(os.path.join(p, "counts.txt")).read())
        t = pq.read_table(os.path.join(p, "games.parquet"),
                          columns=["game_id", "utc", "white", "black", "white_elo", "black_elo", "result", "pool",
                                   "n_ply", "duration_s"])
        t = t.append_column("month", pa.array([m] * len(t)))
        tabs.append(t)
        print(m, len(t), counts[m], f"published {PUBLISHED[m]:,}", flush=True)
    g = pa.concat_tables(tabs)
    del tabs
    n0 = len(g)
    # cleaning = src.data.player_rows
    ok = pc.and_(pc.and_(pc.and_(pc.is_in(g["pool"], value_set=pa.array(POOLS)),
                                 pc.is_in(g["result"], value_set=pa.array(list(WHITE_SCORE)))),
                         pc.and_(pc.greater_equal(g["n_ply"], 2), pc.is_valid(g["white_elo"]))),
                 pc.is_valid(g["black_elo"]))
    g = g.filter(ok)
    # dedupe game ids across months (keep the first)
    gid_np = g["game_id"].to_numpy(zero_copy_only=False)
    _, first = np.unique(gid_np, return_index=True)
    dup = len(g) - len(first)
    if dup:
        g = g.take(pa.array(np.sort(first)))
    del gid_np
    print(f"games {n0:,} -> {len(g):,} after cleaning ({dup} duplicate ids dropped) ({time.time() - t0:.0f} s)", flush=True)
    ws = pc.cast(pc.equal(g["result"], "1-0"), pa.float64()).to_numpy(zero_copy_only=False) + \
        0.5 * pc.cast(pc.equal(g["result"], "1/2-1/2"), pa.float64()).to_numpy(zero_copy_only=False)
    ts = pd.to_datetime(pd.Series(g["utc"].to_numpy(zero_copy_only=False)), format="%Y.%m.%d %H:%M:%S").values
    ts_s = ts.astype("datetime64[s]").astype(np.int64)
    welo = g["white_elo"].to_numpy(zero_copy_only=False).astype(float)
    belo = g["black_elo"].to_numpy(zero_copy_only=False).astype(float)
    dur = g["duration_s"].to_numpy(zero_copy_only=False).astype(float)
    parts = []
    for side, sc, wh, dd in (("white", ws, 1, welo - belo), ("black", 1.0 - ws, 0, belo - welo)):
        parts.append(pa.table({"player": g[side], "pool": g["pool"], "ts_s": pa.array(ts_s), "game_id": g["game_id"],
                               "month": g["month"], "is_white": pa.array(np.full(len(g), wh, np.int8)),
                               "score": pa.array(sc), "diff": pa.array(dd), "duration_s": pa.array(dur)}))
    del g, ws, ts, welo, belo, dur
    R = pa.concat_tables(parts)
    del parts
    R = R.filter(pc.is_in(R["player"], value_set=need_players))
    R = R.sort_by([("player", "ascending"), ("pool", "ascending"), ("ts_s", "ascending"), ("game_id", "ascending")])
    print(f"opponent-history rows {len(R):,} ({time.time() - t0:.0f} s)", flush=True)
    pool = R["pool"].to_numpy(zero_copy_only=False)
    y = R["score"].to_numpy()
    r = surprises(y, R["diff"].to_numpy(), R["is_white"].to_numpy(), pool, fz)
    tsf = R["ts_s"].to_numpy().astype(float)
    pcode = R["player"].dictionary_encode().combine_chunks().indices.to_numpy().astype(np.int64)
    plc = np.zeros(len(R), np.int64)
    for i, pl in enumerate(POOLS):
        plc[pool == pl] = i
    del pool
    key = pcode * 4 + plc
    grp = np.concatenate([[0], np.cumsum(key[1:] != key[:-1])])  # rows are sorted by player then pool
    pos = np.arange(len(R)) - np.concatenate([[0], np.flatnonzero(key[1:] != key[:-1]) + 1])[grp]
    end = end_times(tsf, R["duration_s"].to_numpy(), rule="finished")
    F = form_features_finished(grp, pos, tsf, end, r, taus)
    print(f"states done ({time.time() - t0:.0f} s); groups {grp.max() + 1:,}", flush=True)
    R = R.append_column("st_f", pa.array(F[:, 0].astype(float))).append_column("st_s", pa.array(F[:, 1].astype(float)))
    R = R.append_column("n_prev_stream", pa.array(pos)).append_column("r", pa.array(r))
    keep = pc.is_in(R["game_id"], value_set=coh_games)
    out = R.filter(keep).select(["player", "game_id", "pool", "month", "ts_s", "st_f", "st_s", "n_prev_stream", "r"])
    pq.write_table(out, CACHE)
    pd.Series({k: str(v) for k, v in counts.items()}).to_csv(os.path.join(OUT, "expand_counts.csv"))
    print(f"wrote {CACHE}: {len(out):,} rows ({time.time() - t0:.0f} s)", flush=True)


def fit():
    t0 = time.time()
    rows = load_cohort()
    print(f"cohort loaded ({time.time() - t0:.0f} s)", flush=True)
    S = pd.read_parquet(CACHE, columns=["player", "game_id", "pool", "st_f", "st_s", "n_prev_stream", "month"])
    months_have = sorted(S["month"].unique())
    S = S.rename(columns={"player": "opponent", "st_f": "opp_f", "st_s": "opp_s", "n_prev_stream": "opp_nprev"})
    rows = rows.merge(S.drop(columns=["month"]), on=["game_id", "opponent", "pool"], how="left", validate="many_to_one")
    rows = rows.sort_values(["player", "pool", "ts", "game_id"]).reset_index(drop=True)
    y = rows["score"].values.astype(float)
    pool, month = rows["pool"].values, rows["month"].values
    cover = rows["opp_f"].notna().values
    cov_tab = [{"month": m, "cohort rows": f"{(month == m).sum():,}",
                "covered": f"{(cover & (month == m)).mean() / max((month == m).mean(), 1e-12):.4%}"} for m in months_have]
    print(cov_tab, flush=True)

    # validation: opponents who are themselves cohort players -> stream state must equal the rows_cohort state
    key = rows["game_id"] + "|" + rows["player"]
    lut = pd.Series(rows["own_f"].values, index=key.values)
    luts = pd.Series(rows["own_s"].values, index=key.values)
    okey = rows["game_id"] + "|" + rows["opponent"]
    both = okey.isin(lut.index).values & cover & np.isin(month, TEST)
    dfast = np.abs(lut.loc[okey[both]].values - rows["opp_f"].values[both])
    dslow = np.abs(luts.loc[okey[both]].values - rows["opp_s"].values[both])
    val = (f"{both.sum():,} test rows whose opponent is also sampled: |stream fast − cohort fast| max {dfast.max():.1e}, "
           f"|stream slow − cohort slow| max {dslow.max():.1e} (median {np.median(dslow):.1e}; the stream history "
           "starts 1 May, the cohort's 1 April)")
    print(val, flush=True)

    X2 = np.column_stack([rows["diff"].values / 400.0, rows["is_white"].values.astype(float)])
    XF = np.column_stack([X2, rows["own_f"].values, rows["own_s"].values])
    of, os_ = np.nan_to_num(rows["opp_f"].values), np.nan_to_num(rows["opp_s"].values)
    own_f, own_s = rows["own_f"].values, rows["own_s"].values
    designs = {"B2": X2, "F2": XF, "F2+opp": np.column_stack([XF, of, os_]),
               "diff": np.column_stack([X2, own_f - of, own_s - os_]),
               "diff+int": np.column_stack([X2, own_f - of, own_s - os_, own_f * of, own_s * os_]),
               "F2+opp+int": np.column_stack([XF, of, os_, own_f * of, own_s * os_])}
    Xo = np.column_stack([of, os_])
    Xoi = np.column_stack([of, os_, own_f * of, own_s * os_])
    preds = {k: np.full(len(rows), np.nan) for k in list(designs) + ["F2all", "F2all+opp", "F2all+opp+int", "B2all"]}
    fit_ok = cover & ~((month == "2017-05") & (rows["ts"].values < WARMUP_END))
    tests = [m for m in TEST if m in months_have]
    coefs = []
    for m in tests:
        t_i = MONTHS.index(m)
        fit_m = np.isin(month, [x for x in months_have if x < m]) & fit_ok
        te = (month == m) & cover
        allfit = np.isin(month, MONTHS[:t_i])
        for pl in POOLS:
            f, q = fit_m & (pool == pl), te & (pool == pl)
            for name, X in designs.items():
                b = fit_logit(X[f], y[f])
                preds[name][q] = predict_logit(b, X[q])
                coefs.append({"origin": m, "pool": pl, "model": name, "n_fit": int(f.sum()), **{f"b{j}": v for j, v in enumerate(b)}})
            a = allfit & (pool == pl)
            preds["B2all"][q] = predict_logit(fit_logit(X2[a], y[a]), X2[q])
            bF = fit_logit(XF[a], y[a])
            off_f, off_q = bF[0] + XF[f] @ bF[1:], bF[0] + XF[q] @ bF[1:]
            preds["F2all"][q] = 1 / (1 + np.exp(-off_q))
            for name, Z in (("F2all+opp", Xo), ("F2all+opp+int", Xoi)):
                bo = fit_logit_offset(Z[f], y[f], off_f)
                preds[name][q] = predict_offset(bo, Z[q], off_q)
                coefs.append({"origin": m, "pool": pl, "model": name, "n_fit": int(f.sum()), **{f"b{j}": v for j, v in enumerate(bo)}})
        print(f"origin {m} fitted ({time.time() - t0:.0f} s)", flush=True)
    te = np.isin(month, tests) & cover
    d = rows.loc[te, ["player", "opponent", "game_id", "month", "pool", "own_f", "own_s", "opp_f", "opp_s", "opp_nprev"]].reset_index(drop=True)
    d["y"] = y[te]
    L = {k: logloss(y[te], v[te]) for k, v in preds.items()}
    for k, v in preds.items():
        d["p_" + k] = v[te]
    comps = [("F2all − B2all (the paper's own-form gain, these rows)", "F2all", "B2all"),
             ("**F2all+opp − F2all** (paper's F2 + opponent's two states)", "F2all+opp", "F2all"),
             ("F2all+opp+int − F2all+opp (own×opponent products)", "F2all+opp+int", "F2all+opp"),
             ("F2+opp − F2 (both refitted on the opponent-state months)", "F2+opp", "F2"),
             ("diff − F2 (own minus opponent)", "diff", "F2"),
             ("diff+int − diff (products)", "diff+int", "diff"),
             ("F2+opp − diff (free opponent weights vs equal-and-opposite)", "F2+opp", "diff"),
             ("F2 (refit on May / May–June) − F2all", "F2", "F2all")]
    V = np.column_stack([L[a] - L[b] for _, a, b in comps])
    for (lab, a, b), j in zip(comps, range(V.shape[1])):
        d[f"d__{a}__{b}"] = V[:, j]
    d.to_parquet(os.path.join(OUT, "expand_rows.parquet"), index=False)
    dr = twoway_draws(d["player"].values, d["opponent"].values, V, n_boot=1000, seed=SEED)
    print(f"bootstrap done ({time.time() - t0:.0f} s)", flush=True)
    pt = V.mean(0)
    mon = d["month"].values
    tab = []
    for j, (lab, a, b) in enumerate(comps):
        row = {"comparison (negative = first is better)": lab, "pooled ×10⁻⁴ [95% two-way]": fmt(pt[j], dr[:, j]),
               "SE": f"{dr[:, j].std(ddof=1) * 1e4:.2f}"}
        for mo in tests:
            s = mon == mo
            row[mo] = f"{V[s, j].mean() * 1e4:+.2f}"
        tab.append(row)
    # by pool and by opponent history depth, headline comparison
    j = 1
    extra = []
    for lab, s in [(f"pool {pl}", d["pool"].values == pl) for pl in POOLS] + [
            ("opponent has < 20 earlier games in the stream", d["opp_nprev"].values < 20),
            ("opponent has >= 20", d["opp_nprev"].values >= 20),
            ("opponent also sampled (both-sampled games)", d["opponent"].isin(set(rows["player"])).values)]:
        dd = twoway_draws(d["player"].values[s], d["opponent"].values[s], V[s][:, [j]], n_boot=300, seed=SEED)
        extra.append({"rows": lab, "n": f"{s.sum():,}", "F2all+opp − F2all ×10⁻⁴ [95% two-way, 300 draws]": fmt(V[s, j].mean(), dd[:, 0])})
    C = pd.DataFrame(coefs)
    C.to_csv(os.path.join(OUT, "expand_coefs.csv"), index=False)
    names = {"F2": ["a", "b", "white", "own fast", "own slow"],
             "F2+opp": ["a", "b", "white", "own fast", "own slow", "opp fast", "opp slow"],
             "diff": ["a", "b", "white", "diff fast", "diff slow"],
             "F2all+opp": ["a (offset)", "opp fast", "opp slow"],
             "F2all+opp+int": ["a (offset)", "opp fast", "opp slow", "own×opp fast", "own×opp slow"]}
    wt = []
    for mod, nm in names.items():
        for pl in POOLS:
            cc = C[(C["model"] == mod) & (C["pool"] == pl)]
            row = {"model": mod, "pool": pl, "fit rows (last origin)": f"{cc['n_fit'].iloc[-1]:,}"}
            for jj, n_ in enumerate(nm):
                if jj >= 3 or mod.startswith("F2all"):
                    row[n_] = " / ".join(f"{v:+.3f}" for v in cc[f"b{jj}"])
            wt.append(row)
    W = pd.DataFrame(wt)
    c = C[C["model"] == "F2+opp"]
    ca = C[C["model"] == "F2all+opp"]
    sd_f, sd_s = d["opp_f"].std(), d["opp_s"].std()
    dp = np.abs(d["p_F2all+opp"] - d["p_F2all"]).values * 100
    Lmd = [
        "# OPP step 2: opponent form from rebuilt opponent histories (EXPLORATORY, 2017 dev)", "",
        "Raw dumps streamed: " + ", ".join(f"{m} ({eval(str(cnt))['all']:,} games; Lichess publishes {PUBLISHED[m]:,})"
                                           for m, cnt in pd.read_csv(os.path.join(OUT, 'expand_counts.csv'), index_col=0).iloc[:, 0].items()) + ".",
        f"Test months: {', '.join(tests)}. Opponent states exist from May, so June is fitted on May (rows from 8 May) and "
        "July on May–June. Pools Blitz, Bullet, Classical; τ frozen at 30 min and 2 days.", "",
        "## Coverage", "", pd.DataFrame(cov_tab).to_markdown(index=False), "",
        "Validation: " + val + ".", "",
        "## Log-loss differences on covered test rows (×10⁻⁴ nats per player-game)", "",
        pd.DataFrame(tab).to_markdown(index=False), "",
        "## Headline comparison by subgroup", "", pd.DataFrame(extra).to_markdown(index=False), "",
        "## Fitted weights (one value per origin: June / July)", "", W.to_markdown(index=False), "",
        "## In plain units", "",
        f"- F2all+opp opponent weights (mean over pools and origins): fast {ca['b1'].mean():+.3f}, slow {ca['b2'].mean():+.3f}. "
        f"In F2+opp: own fast {c['b3'].mean():+.3f}, own slow {c['b4'].mean():+.3f}, opp fast {c['b5'].mean():+.3f}, opp slow {c['b6'].mean():+.3f}.",
        f"- SD of the opponent's state: fast {sd_f:.3f}, slow {sd_s:.3f}. One SD hotter opponent: about "
        f"{abs(ca['b1'].mean()) * sd_f * 25:.2f} (fast) and {abs(ca['b2'].mean()) * sd_s * 25:.2f} (slow) expected-score points "
        f"near an even game (≈ {abs(ca['b1'].mean()) * sd_f * 25 * 9:.1f} and {abs(ca['b2'].mean()) * sd_s * 25 * 9:.1f} Blitz rating points).",
        f"- Mean |forecast change| from adding the opponent's states to the paper's F2: {dp.mean():.2f} points (90th pct {np.percentile(dp, 90):.2f}).", "",
        stamp(SEED)]
    out = "\n".join(Lmd)
    open(os.path.join(WT, "results", "overnight_opp_expand.md"), "w").write(out + "\n")
    print(out)
    print(f"total {time.time() - t0:.0f} s")


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "all"
    if arg in ("build", "all"):
        build()
    if arg in ("fit", "all"):
        fit()
