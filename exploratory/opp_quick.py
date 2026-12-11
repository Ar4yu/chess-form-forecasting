"""OPP step 1 (quick version). EXPLORATORY (2017 dev), June-December 2017.

On the games where BOTH players are in the 2.5% hash sample, the opponent's own fast and slow states are known (they
are that opponent's states in their own row of the same game, so they use only the opponent's games that had finished
before this game started). Fit, per pool and rolling origin (fit on that subset's rows of all earlier months, tau
frozen), and compare on the subset's test rows:
  F2         B2 + own fast + own slow                       (refit on the subset: the like-for-like comparator)
  F2+opp     F2 + opponent fast + opponent slow
  diff       B2 + (own - opp) fast + (own - opp) slow
  diff+int   diff + own x opp (fast) + own x opp (slow)
  F2+opp+int F2+opp + the two products
  F2all, F2all+opp   F2 fitted on ALL cohort rows (the paper's F2), and the same with opponent terms fitted on the
                     subset with the F2all forecast as a fixed offset.
Intervals: two-way player x opponent bootstrap (mode T of scripts.twoway_primary), 1,000 resamples, seed 0.

Usage: python -m scripts.opp_quick   -> results/overnight_opp_quick.md, data/overnight/opp/quick_rows.parquet
"""
import os
import time

import numpy as np
import pandas as pd

from exploratory.opp_common import (MONTHS, ORIGINS, OUT, POOLS, WT, fit_logit_offset, fmt, load_cohort, predict_offset,
                                twoway_draws)
from src.form import fit_logit, logloss, predict_logit
from src.provenance import stamp

SEED = 0


def brute_opp_check(rows, sub_idx, n=3000, seed=SEED):
    """Recompute the opponent's state from scratch for random subset rows: sum over the opponent's OTHER games in the
    same pool that started before this game and had ended by its start (end <= start). Returns the largest error and
    how many of the opponent's earlier-starting games were excluded because they were still running."""
    rng = np.random.default_rng(seed)
    pick = rng.choice(sub_idx, min(n, len(sub_idx)), replace=False)
    by = {k: g for k, g in rows.groupby(["player", "pool"]).groups.items()}
    worst, excluded, later_used = 0.0, 0, 0
    for i in pick:
        opp, pool, t0, gid = rows.at[i, "opponent"], rows.at[i, "pool"], rows.at[i, "ts_s"], rows.at[i, "game_id"]
        g = rows.loc[by[(opp, pool)]]
        own_row = g[g["game_id"] == gid].index[0]
        before = g.loc[:own_row].iloc[:-1]  # earlier in the opponent's sorted history
        ok = before["end_s"].values <= t0
        excluded += int((~ok).sum())
        dt = t0 - before["ts_s"].values[ok]
        rr = before["r"].values[ok]
        f = (rr * np.exp(-dt / 1800.0)).sum()
        s = (rr * np.exp(-dt / 172800.0)).sum()
        worst = max(worst, abs(f - rows.at[i, "opp_f"]), abs(s - rows.at[i, "opp_s"]))
        later_used += int((before["ts_s"].values[ok] > t0).sum())
    return worst, excluded, later_used, len(pick)


def main():
    t0 = time.time()
    rows = load_cohort()
    print(f"loaded {len(rows):,} rows, states built ({time.time() - t0:.0f} s)", flush=True)
    y = rows["score"].values.astype(float)
    pool, month = rows["pool"].values, rows["month"].values
    X2 = np.column_stack([rows["diff"].values / 400.0, rows["is_white"].values.astype(float)])
    XF = np.column_stack([X2, rows["own_f"].values, rows["own_s"].values])

    # opponent's states: the opponent's own row of the same game
    key = rows["game_id"] + "|" + rows["player"]
    lut = pd.DataFrame({"own_f": rows["own_f"].values, "own_s": rows["own_s"].values,
                        "opp_pool": rows["pool"].values}, index=key.values)
    okey = rows["game_id"] + "|" + rows["opponent"]
    hit = okey.isin(lut.index).values
    rows["opp_f"], rows["opp_s"] = np.nan, np.nan
    rows.loc[hit, "opp_f"] = lut.loc[okey[hit], "own_f"].values
    rows.loc[hit, "opp_s"] = lut.loc[okey[hit], "own_s"].values
    assert (lut.loc[okey[hit], "opp_pool"].values == pool[hit]).all()

    # paper's F2 on ALL rows (rolling origins, tau frozen): reproduce -3.74 and keep its linear predictor as offset
    is_test = np.isin(month, ORIGINS)
    p_b2all, p_f2all = np.full(len(rows), np.nan), np.full(len(rows), np.nan)
    eta_f2all = np.full(len(rows), np.nan)
    for t_i, m in enumerate(ORIGINS):
        fit, te = np.isin(month, MONTHS[:t_i + 2]), month == m
        for pl in POOLS:
            f, q = fit & (pool == pl), te & (pool == pl)
            p_b2all[q] = predict_logit(fit_logit(X2[f], y[f]), X2[q])
            b = fit_logit(XF[f], y[f])
            eta_f2all[q] = b[0] + XF[q] @ b[1:]
            # training-month offsets for the subset fits: the same origin's F2all applied in-sample
            p_f2all[q] = 1 / (1 + np.exp(-eta_f2all[q]))
    full_gain = (logloss(y[is_test], p_f2all[is_test]) - logloss(y[is_test], p_b2all[is_test])).mean()
    print(f"F2all - B2all on all test rows: {full_gain * 1e4:+.3f}e-4 (paper: -3.74)", flush=True)

    sub = hit & np.isin(pool, POOLS)
    sub_idx = np.flatnonzero(sub)
    worst, excl, later, nchk = brute_opp_check(rows, sub_idx)
    print(f"brute check: worst {worst:.2e}, excluded running {excl}, later-start used {later} ({time.time() - t0:.0f} s)",
          flush=True)

    of, os_ = rows["opp_f"].values, rows["opp_s"].values
    ofz, osz = np.nan_to_num(of), np.nan_to_num(os_)
    own_f, own_s = rows["own_f"].values, rows["own_s"].values
    designs = {
        "B2": X2,
        "F2": XF,
        "F2+opp": np.column_stack([XF, ofz, osz]),
        "diff": np.column_stack([X2, own_f - ofz, own_s - osz]),
        "diff+int": np.column_stack([X2, own_f - ofz, own_s - osz, own_f * ofz, own_s * osz]),
        "F2+opp+int": np.column_stack([XF, ofz, osz, own_f * ofz, own_s * osz]),
    }
    preds = {k: np.full(len(rows), np.nan) for k in list(designs) + ["F2all", "F2all+opp"]}
    coefs = []
    Xo = np.column_stack([ofz, osz])
    for t_i, m in enumerate(ORIGINS):
        fit, te = sub & np.isin(month, MONTHS[:t_i + 2]), sub & (month == m)
        # in-sample offset for the training rows: refit F2all on all earlier rows, as for the test rows
        allfit = np.isin(month, MONTHS[:t_i + 2])
        for pl in POOLS:
            f, q = fit & (pool == pl), te & (pool == pl)
            for name, X in designs.items():
                b = fit_logit(X[f], y[f])
                preds[name][q] = predict_logit(b, X[q])
                coefs.append({"origin": m, "pool": pl, "model": name, "n_fit": int(f.sum()), **{f"b{j}": v for j, v in enumerate(b)}})
            bF = fit_logit(XF[allfit & (pool == pl)], y[allfit & (pool == pl)])
            off_f, off_q = bF[0] + XF[f] @ bF[1:], bF[0] + XF[q] @ bF[1:]
            preds["F2all"][q] = 1 / (1 + np.exp(-off_q))
            bo = fit_logit_offset(Xo[f], y[f], off_f)
            preds["F2all+opp"][q] = predict_offset(bo, Xo[q], off_q)
            coefs.append({"origin": m, "pool": pl, "model": "F2all+opp", "n_fit": int(f.sum()), **{f"b{j}": v for j, v in enumerate(bo)}})
    te = sub & is_test
    assert np.allclose(preds["F2all"][te], p_f2all[te])
    d = rows.loc[te, ["player", "opponent", "game_id", "month", "pool", "own_f", "own_s", "opp_f", "opp_s"]].reset_index(drop=True)
    L = {k: logloss(y[te], v[te]) for k, v in preds.items()}
    for k, v in preds.items():
        d["p_" + k] = v[te]
    d["y"] = y[te]
    comps = [("F2 − B2 (own form, on this subset)", "F2", "B2"),
             ("**F2+opp − F2** (adding the opponent's two states)", "F2+opp", "F2"),
             ("diff − F2 (own minus opponent, two weights)", "diff", "F2"),
             ("diff+int − F2", "diff+int", "F2"),
             ("diff+int − diff (the own×opponent products)", "diff+int", "diff"),
             ("F2+opp+int − F2+opp (the products)", "F2+opp+int", "F2+opp"),
             ("F2all+opp − F2all (paper's F2 as offset, opponent terms fitted on the subset)", "F2all+opp", "F2all"),
             ("F2 (subset fit) − F2all (paper's fit)", "F2", "F2all")]
    V = np.column_stack([L[a] - L[b] for _, a, b in comps])
    for (lab, a, b), j in zip(comps, range(V.shape[1])):
        d[f"d__{a}__{b}"] = V[:, j]
    d.to_parquet(os.path.join(OUT, "quick_rows.parquet"), index=False)
    dr = twoway_draws(d["player"].values, d["opponent"].values, V, n_boot=1000, seed=SEED)
    print(f"bootstrap done ({time.time() - t0:.0f} s)", flush=True)
    pt = V.mean(0)
    mon = d["month"].values
    tab = []
    for j, (lab, a, b) in enumerate(comps):
        neg = sum(V[mon == mo, j].mean() < 0 for mo in ORIGINS)
        tab.append({"comparison (negative = first is better)": lab, "×10⁻⁴ nats/game [95% two-way]": fmt(pt[j], dr[:, j]),
                    "SE ×10⁻⁴": f"{dr[:, j].std(ddof=1) * 1e4:.2f}", "months < 0": f"{neg} of 7"})
    C = pd.DataFrame(coefs)
    C.to_csv(os.path.join(OUT, "quick_coefs.csv"), index=False)
    names = {"F2": ["a", "b·d/400", "white", "own fast", "own slow"],
             "F2+opp": ["a", "b·d/400", "white", "own fast", "own slow", "opp fast", "opp slow"],
             "diff": ["a", "b·d/400", "white", "diff fast", "diff slow"],
             "diff+int": ["a", "b·d/400", "white", "diff fast", "diff slow", "own×opp fast", "own×opp slow"],
             "F2all+opp": ["a (offset model)", "opp fast", "opp slow"]}
    wt = []
    for mod, nm in names.items():
        c = C[C["model"] == mod]
        for pl in POOLS:
            cc = c[c["pool"] == pl]
            row = {"model": mod, "pool": pl, "fit rows (Dec origin)": f"{cc['n_fit'].iloc[-1]:,}"}
            for j, n_ in enumerate(nm):
                if j >= 3 or mod == "F2all+opp":
                    row[n_] = f"{cc[f'b{j}'].mean():+.3f} ({(cc[f'b{j}'] < 0).sum()}/7 neg)"
            wt.append(row)
    W = pd.DataFrame(wt)
    # plain units
    dp = np.abs(d["p_F2+opp"] - d["p_F2"]).values * 100
    sd_of, sd_os = np.nanstd(d["opp_f"]), np.nanstd(d["opp_s"])
    c = C[C["model"] == "F2+opp"]
    vf, vs = c["b5"].mean(), c["b6"].mean()
    wf, ws = c["b3"].mean(), c["b4"].mean()
    n_games = d["game_id"].nunique()
    shared_rows = len(d)
    Lmd = [
        "# OPP step 1: opponent form on games with both players sampled (EXPLORATORY, 2017 dev: June–December 2017)", "",
        f"Test rows: **{shared_rows:,}** player-games ({n_games:,} games, each seen from both sides) out of 4.53 million, "
        f"i.e. {shared_rows / 4531749:.2%}. Pools Blitz, Bullet, Classical; τ frozen at 30 min and 2 days; rolling origins "
        "(each test month fitted on the subset's rows of all earlier months, from April). Opponent states are the opponent's "
        "own finished-games-only states at this game's start.", "",
        f"Sanity: the paper's F2 − B2 on all 4.53M test rows reproduced here as **{full_gain * 1e4:+.2f}** ×10⁻⁴ (paper −3.74).", "",
        f"Leakage check (brute force, {nchk:,} random subset rows): opponent state recomputed from the opponent's other games "
        f"in the pool that had ended by this game's start; largest difference {worst:.1e}; {excl:,} earlier-starting "
        f"opponent games were correctly left out because they were still running; games starting after this one used: {later}.", "",
        "## Log-loss differences on the subset's test rows", "",
        pd.DataFrame(tab).to_markdown(index=False), "",
        "## Fitted weights (mean over the 7 origins; how many of 7 negative)", "",
        W.to_markdown(index=False), "",
        "## In plain units", "",
        f"- F2+opp mean weights over pools and origins: own fast {wf:+.3f}, own slow {ws:+.3f}, **opponent fast {vf:+.3f}, "
        f"opponent slow {vs:+.3f}**.",
        f"- SD of the opponent's state on these rows: fast {sd_of:.3f}, slow {sd_os:.3f}. A one-SD hotter opponent moves the "
        f"forecast by about {abs(vf) * sd_of * 25:.2f} (fast) and {abs(vs) * sd_os * 25:.2f} (slow) expected-score points "
        f"near an even game (≈ {abs(vf) * sd_of * 25 * 9:.1f} and {abs(vs) * sd_os * 25 * 9:.1f} Blitz rating points at 9 per point).",
        f"- Mean |forecast change| from adding the opponent's states: {dp.mean():.2f} expected-score points "
        f"(90th percentile {np.percentile(dp, 90):.2f}).", "",
        stamp(SEED)]
    out = "\n".join(Lmd)
    open(os.path.join(WT, "results", "overnight_opp_quick.md"), "w").write(out + "\n")
    print(out)
    print(f"total {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
