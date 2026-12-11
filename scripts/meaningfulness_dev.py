"""How big is the effect, in units a reader can feel? EXPLORATORY, DEVELOPMENT DATA ONLY (June-December 2017 test
months, models fitted on April-November 2017 by rolling origins). Written 30 Nov 2026 for the defensibility review
(paper/DEFENSIBILITY_REVIEW_2026-11-30.md). Uses no 2018 data: it reads only data/rows_cohort.parquet,
data/rows_extra.parquet and data/rows_glicko_safe.parquet, and asserts that every row is from April-December 2017.

What it does
  build   Rebuilds, with the exact code path of scripts.twoway_primary (primary end-time rule, tau frozen at 30 min and
          2 days, rolling origins, per-pool Newton logits from src.form), the per-game forecasts of:
            B0   colour only (no rating): how much the rating itself is worth
            Bnw  rating gap only (no colour): how much moving first is worth
            B2   the course baseline (rating gap + colour)
            S    B2 + slow state                     (the H1 comparison is T - S)
            T    B2 + fast state + slow state
            R    a richer baseline: B2 + own rating level + squared gap + replayed RD and RD x gap + recent-activity
                 states (the same fading sums, counting games instead of surprises) + time since the last game +
                 the slow state
            RF   R + fast state
          and caches them in results/meaningfulness_dev_cache.parquet (gitignored).
  report  Turns them into results/meaningfulness_dev.md: log-loss differences against familiar yardsticks, the size of
          the forecast move in expected-score points and in rating points, the effect after 1, 2, 3 consecutive losses,
          the H2 quantity on development months, per-1,000-game readings, rating bands and time controls, a
          calibration check, rematches, and how often players keep playing after a loss.

Intervals: two-way (player x opponent) bootstrap, one Poisson(1) weight per username in either role, row weight =
product (src.bootstrap.twoway_bootstrap, the function scripts/final_test.py uses). 1,000 resamples for the headline
table; 500 for the cell tables (same weights, computed by bincount); 200 for H2 (a regression refit per resample).

Usage (run with nice, the held-out test may be running):
  nice -n 10 .venv/bin/python -m scripts.meaningfulness_dev build
  nice -n 10 .venv/bin/python -m scripts.meaningfulness_dev report
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

from scripts.key_figure import draw_rates, simulate_null
from src.bootstrap import twoway_bootstrap
from src.data import ROOT, STUDY_MONTHS
from src.fe import fe_quick_minus_slow
from src.form import end_times, fit_logit, form_features_finished, logloss, predict_logit
from src.provenance import stamp

SEED = 0
POOLS = ["Blitz", "Bullet", "Classical"]
CACHE = os.path.join(ROOT, "results", "meaningfulness_dev_cache.parquet")
OUT = os.path.join(ROOT, "results", "meaningfulness_dev.md")
DEV_MONTHS = set(STUDY_MONTHS)  # April-December 2017 only


def load():
    rows = pd.read_parquet(os.path.join(ROOT, "data", "rows_cohort.parquet"),
                           columns=["player", "opponent", "game_id", "ts", "month", "pool", "is_white", "score",
                                    "diff", "elo", "opp_elo", "rating_change", "loss_streak", "win_streak"])
    assert set(rows["month"].unique()) <= DEV_MONTHS, "non-2017 rows found; this script is development-only"
    ex = pd.read_parquet(os.path.join(ROOT, "data", "rows_extra.parquet"),
                         columns=["player", "game_id", "duration_s", "base_s", "inc_s", "n_ply", "idle_s", "rematch"])
    gl = pd.read_parquet(os.path.join(ROOT, "data", "rows_glicko_safe.parquet"), columns=["player", "game_id", "rd"])
    rows = rows.merge(ex, on=["player", "game_id"], how="left", validate="one_to_one")
    rows = rows.merge(gl, on=["player", "game_id"], how="left", validate="one_to_one")
    rows = rows[rows["pool"].isin(POOLS)].sort_values(["player", "pool", "ts", "game_id"]).reset_index(drop=True)
    return rows


def build():
    t0 = time.time()
    frozen = json.load(open(os.path.join(ROOT, "results", "prereg_frozen.json")))
    tf, tsl = frozen["tau_fast_s"], frozen["tau_slow_s"]
    rows = load()
    y = rows["score"].values.astype(float)
    pool, month = rows["pool"].values, rows["month"].values
    d4 = rows["diff"].values / 400.0
    white = rows["is_white"].values.astype(float)
    X2 = np.column_stack([d4, white])
    r = np.zeros(len(rows))
    for pl in POOLS:
        sel = pool == pl
        r[sel] = y[sel] - predict_logit(np.array(frozen["april_b2"][pl]), X2[sel])
    grp = pd.factorize(rows["player"] + "|" + rows["pool"])[0]
    pos = rows.groupby(grp).cumcount().values
    ts = rows["ts"].values.astype("datetime64[s]").astype(np.int64).astype(float)
    # primary rule exactly as scripts.twoway_primary: estimated end = start + clock time used, no buffer
    end = end_times(ts, rows["duration_s"].values, rows["base_s"].values, rows["inc_s"].values,
                    rows["n_ply"].values, rule="finished", buffer_s=0.0)
    F = form_features_finished(grp, pos, ts, end, r, [tf, tsl]).astype(np.float64)
    fast, slow = F[:, 0], F[:, 1]
    # activity states: the same finished-games fading sums with every "surprise" set to 1 (counts recent play, not
    # results). A within-session skill change that depends on how much one has just played shows up here.
    A = form_features_finished(grp, pos, ts, end, np.ones(len(rows)), [tf, tsl]).astype(np.float64)
    print(f"states built {time.time() - t0:.0f} s", flush=True)
    idle = rows["idle_s"].values.astype(float)
    longbreak = (~(idle <= 3600)).astype(float)  # NaN (first game) counts as a long break
    lidle = np.log1p(np.clip(np.nan_to_num(idle, nan=7 * 86400.0), 0, None) / 60.0)
    rd = rows["rd"].values / 350.0
    lev = (rows["elo"].values - 1500.0) / 400.0
    XR = np.column_stack([d4, white, lev, d4 ** 2, rd, rd * d4, A[:, 0] / 10.0, A[:, 1] / 100.0, lidle, longbreak,
                          slow])
    designs = {"B0": white[:, None], "Bnw": d4[:, None], "B2": X2, "S": np.column_stack([X2, slow]),
               "T": np.column_stack([X2, fast, slow]), "R": XR, "RF": np.column_stack([XR, fast])}
    origins = STUDY_MONTHS[2:]
    is_test = np.isin(month, origins)
    P = {k: np.full(len(rows), np.nan) for k in designs}
    coef_T = np.full((len(rows), 5), np.nan)
    coef_B2 = np.full((len(rows), 3), np.nan)
    for t_i, test_m in enumerate(origins):
        fit, test = np.isin(month, STUDY_MONTHS[:t_i + 2]), month == test_m
        for pl in POOLS:
            f, q = fit & (pool == pl), test & (pool == pl)
            for k, X in designs.items():
                b = fit_logit(X[f], y[f])
                P[k][q] = predict_logit(b, X[q])
                if k == "T":
                    coef_T[q] = b
                if k == "B2":
                    coef_B2[q] = b
        print(f"origin {test_m} done {time.time() - t0:.0f} s", flush=True)
    keep = ["player", "opponent", "game_id", "ts", "month", "pool", "is_white", "score", "diff", "elo",
            "rating_change", "loss_streak", "win_streak", "idle_s", "rematch", "rd"]
    out = rows[keep].copy()
    out["fast"], out["slow"] = fast, slow
    out["act_fast"] = A[:, 0]
    out["grp"], out["pos"] = grp, pos
    for k in P:
        out["p_" + k] = P[k]
    for j, nm in enumerate(["T_a", "T_b", "T_c", "T_wf", "T_ws"]):
        out[nm] = coef_T[:, j]
    for j, nm in enumerate(["B2_a", "B2_b", "B2_c"]):
        out[nm] = coef_B2[:, j]
    out["is_test"] = is_test
    out.to_parquet(CACHE, index=False)
    print(f"wrote {CACHE} ({len(out):,} rows, {time.time() - t0:.0f} s)")


# ---------------------------------------------------------------------------------------------------------------
def cell_boot(p_id, o_id, n_names, cell, v, n_cells, n_boot=500, seed=SEED):
    """Two-way bootstrap of the mean of v within each cell (disjoint cells; cell = -1 means unused).
    Same weights as src.bootstrap.twoway_bootstrap: one Poisson(1) per username, row weight = product."""
    ok = cell >= 0
    c, vv, pi, oi = cell[ok], v[ok], p_id[ok], o_id[ok]
    pt = np.bincount(c, vv, n_cells) / np.maximum(np.bincount(c, minlength=n_cells), 1)
    rng = np.random.default_rng(seed)
    draws = np.empty((n_boot, n_cells))
    for b in range(n_boot):
        u = rng.poisson(1.0, n_names).astype(float)
        w = u[pi] * u[oi]
        draws[b] = np.bincount(c, w * vv, n_cells) / np.maximum(np.bincount(c, w, n_cells), 1e-12)
    lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
    return pt, lo, hi


def f4(x, lo=None, hi=None, s=1e4, nd=2):
    if lo is None:
        return f"{x * s:+.{nd}f}"
    return f"{x * s:+.{nd}f} [{lo * s:+.{nd}f}, {hi * s:+.{nd}f}]"


def md(df):
    return df.to_markdown(index=False)


def report():
    t0 = time.time()
    d = pd.read_parquet(CACHE)
    assert set(d["month"].unique()) <= DEV_MONTHS
    full = d
    d = d[d["is_test"]].reset_index(drop=True)
    n = len(d)
    y = d["score"].values
    names, inv = np.unique(np.concatenate([d["player"].values, d["opponent"].values]), return_inverse=True)
    p_id, o_id = inv[:n], inv[n:]
    nn = len(names)
    p = {k: d["p_" + k].values for k in ["B0", "Bnw", "B2", "S", "T", "R", "RF"]}
    p["B1"] = 1 / (1 + 10 ** (-d["diff"].values / 400.0))
    ll = {k: logloss(y, v) for k, v in p.items()}
    frozen = json.load(open(os.path.join(ROOT, "results", "prereg_frozen.json")))
    m = frozen["h1_null_margin"]
    L = []
    A = L.append

    # ---- consistency with results/twoway_primary.md -------------------------------------------------------------
    rl = pd.read_parquet(os.path.join(ROOT, "data", "endtime_rowlosses.parquet"),
                         columns=["player", "game_id", "primary__fast_slow", "primary__f2_b2"])
    chk = d[["player", "game_id"]].assign(mine=ll["T"] - ll["S"], mine2=ll["T"] - ll["B2"]).merge(
        rl, on=["player", "game_id"], how="inner", validate="one_to_one")
    max_abs = float(np.max(np.abs(chk["mine"] - chk["primary__fast_slow"])))
    max_abs2 = float(np.max(np.abs(chk["mine2"] - chk["primary__f2_b2"])))

    # ---- 1. log-loss yardsticks ---------------------------------------------------------------------------------
    comps = [("what the rating gap is worth: B2 − B0 (colour only)", ll["B2"] - ll["B0"]),
             ("recalibrating the Elo formula: B2 − B1", ll["B2"] - ll["B1"]),
             ("what knowing who has White is worth: B2 − (gap only)", ll["B2"] - ll["Bnw"]),
             ("the slow state: S − B2", ll["S"] - ll["B2"]),
             ("**the fast state on top of the slow one: T − S (2017 H1 quantity)**", ll["T"] - ll["S"]),
             ("both states: T − B2 (2017 H3 quantity)", ll["T"] - ll["B2"]),
             ("richer baseline (level, gap², RD, activity, idle time) + slow, vs S", ll["R"] - ll["S"]),
             ("**the fast state on top of the richer baseline: RF − R**", ll["RF"] - ll["R"])]
    V = np.column_stack([c[1] for c in comps])
    est, lo, hi, se = twoway_bootstrap(d["player"].values, d["opponent"].values, V, n_boot=1000, seed=SEED)
    print(f"yardsticks {time.time() - t0:.0f} s", flush=True)
    i_fast, i_rich = 4, 7
    fast_ll = est[i_fast]
    t1 = pd.DataFrame({"comparison": [c[0] for c in comps],
                       "×10⁻⁴ nats per game [95% two-way]": [f4(est[i], lo[i], hi[i]) for i in range(len(comps))],
                       "fast state's gain as a share of this": [f"{fast_ll / est[i]:.1%}" if i != i_fast else "100%"
                                                                for i in range(len(comps))]})

    # ---- 2. how far the fast state moves a forecast ------------------------------------------------------------
    mv = (p["T"] - p["S"]) * 100  # expected-score points
    mv_all = (p["T"] - p["B2"]) * 100
    dlogit = d["T_wf"].values * d["fast"].values
    rpts = dlogit * 400.0 / d["T_b"].values  # rating points that move the logit by the same amount in model T
    am, ar = np.abs(mv), np.abs(rpts)
    fav_S, fav_T = p["S"] > 0.5, p["T"] > 0.5
    flip = fav_S != fav_T
    dec = y != 0.5
    flip_dec = flip & dec
    t_fav_won = np.where(fav_T, y == 1, y == 0)[flip_dec].mean() if flip_dec.any() else np.nan
    move_tab = pd.DataFrame([
        ("median size of the move", f"{np.median(am):.2f}", f"{np.median(ar):.1f}"),
        ("mean size", f"{am.mean():.2f}", f"{ar.mean():.1f}"),
        ("root-mean-square", f"{np.sqrt((mv ** 2).mean()):.2f}", f"{np.sqrt((rpts ** 2).mean()):.1f}"),
        ("90th percentile", f"{np.percentile(am, 90):.2f}", f"{np.percentile(ar, 90):.1f}"),
        ("99th percentile", f"{np.percentile(am, 99):.2f}", f"{np.percentile(ar, 99):.1f}"),
        ("share of games moved by more than 0.5 points / 1 point / 2 points",
         f"{(am > 0.5).mean():.1%} / {(am > 1).mean():.1%} / {(am > 2).mean():.1%}", "")],
        columns=["", "expected-score points (T − S)", "equivalent rating points"])

    # ---- familiar effect: White ----------------------------------------------------------------------------------
    b2a, b2b, b2c = d["B2_a"].values, d["B2_b"].values, d["B2_c"].values
    eta0 = b2a + b2b * d["diff"].values / 400.0
    sig = lambda z: 1 / (1 + np.exp(-z))
    white_pts = (sig(eta0 + b2c) - sig(eta0)) * 100  # expected-score value of having White, at each game's gap
    white_rpts = b2c * 400.0 / b2b
    wtab = []
    for pl in POOLS:
        s = d["pool"].values == pl
        wtab.append((pl, f"{white_pts[s].mean():.2f}", f"{np.median(white_rpts[s]):.0f}",
                     f"{np.median(d['T_wf'].values[s]):+.3f}", f"{np.median(d['T_b'].values[s]):.3f}"))
    wtab = pd.DataFrame(wtab, columns=["pool", "White's advantage, expected-score points (mean)",
                                       "White's advantage in rating points", "fast weight (median over origins)",
                                       "coefficient on gap/400 in T"])

    # ---- 3. after k consecutive losses (and wins) ----------------------------------------------------------------
    idle = d["idle_s"].values
    quick = idle <= 600
    slowret = idle > 3600
    ls, ws = d["loss_streak"].values, d["win_streak"].values
    # rating drop over the streak: this game's pre-game rating minus the pre-game rating k games earlier (same group)
    fg, fpos, felo = full["grp"].values, full["pos"].values, full["elo"].values
    key = pd.Series(np.arange(len(full)), index=pd.MultiIndex.from_arrays([fg, fpos]))

    def back_elo(k):
        g, ps = d["grp"].values, d["pos"].values - k
        okk = ps >= 0
        out = np.full(n, np.nan)
        idx = key.reindex(pd.MultiIndex.from_arrays([g[okk], ps[okk]])).values
        out[okk] = felo[idx.astype(int)]
        return out

    def streak_table(st, label):
        cells, labels = [], []
        for ret_name, ret in (("quick return (≤ 10 min)", quick), ("slow return (> 1 h)", slowret),
                              ("any return", np.ones(n, bool))):
            for k in (0, 1, 2, 3, 4):
                sel = ret & ((st == k) if k < 4 else (st >= 4))
                cells.append(sel)
                labels.append((ret_name, k if k < 4 else "4+"))
        return cells, labels

    def run_cells(cells, v, n_boot=500):
        cell = np.full(n, -1)
        for j, s in enumerate(cells):
            cell[s & (cell < 0)] = j
        return cell_boot(p_id, o_id, nn, cell, v, len(cells), n_boot=n_boot)

    res_B2 = (y - p["B2"]) * 100
    res_S = (y - p["S"]) * 100
    st_rows = {}
    for nm, st in (("losses", ls), ("wins", ws)):
        cells, labels = streak_table(st, nm)
        # the three return classes overlap ("any return" contains the others), so bootstrap each class separately
        parts_b = [run_cells(cells[i:i + 5], res_B2) for i in (0, 5, 10)]
        parts_s = [run_cells(cells[i:i + 5], res_S) for i in (0, 5, 10)]
        pt_b, lo_b, hi_b = (np.concatenate(z) for z in zip(*parts_b))
        pt_s, lo_s, hi_s = (np.concatenate(z) for z in zip(*parts_s))
        tab = []
        for j, (rn, k) in enumerate(labels):
            s = cells[j]
            kk = 4 if k == "4+" else k
            drop = (d["elo"].values - back_elo(kk))[s] if kk > 0 else np.zeros(s.sum())
            tab.append({"return": rn, f"{nm} in a row": k, "games": f"{s.sum():,}",
                        "fast state (mean)": f"{d['fast'].values[s].mean():+.2f}",
                        "fast-state move T − S, points": f"{mv[s].mean():+.2f}",
                        "same, rating points": f"{rpts[s].mean():+.1f}",
                        "rating already moved over the streak": f"{np.nanmean(drop):+.1f}" if kk > 0 else "0",
                        "realised score − B2, points [95%]": f"{pt_b[j]:+.2f} [{lo_b[j]:+.2f}, {hi_b[j]:+.2f}]",
                        "realised score − S, points [95%]": f"{pt_s[j]:+.2f} [{lo_s[j]:+.2f}, {hi_s[j]:+.2f}]"})
        st_rows[nm] = pd.DataFrame(tab)
        print(f"streak table {nm} {time.time() - t0:.0f} s", flush=True)

    # ---- 4. H2 on development months (within player, established players) --------------------------------------
    e_ok = (d["rd"].values < 110)
    e = d[e_ok]
    h2_raw, h2_lo, h2_hi, h2_se, h2_n = fe_quick_minus_slow((e["score"] - e["p_B2"]).values, e["loss_streak"].values,
                                                            e["idle_s"].values, e["player"].values,
                                                            e["opponent"].values, n_boot=200, seed=SEED)
    w2_raw, w2_lo, w2_hi, w2_se, _ = fe_quick_minus_slow((e["score"] - e["p_B2"]).values, e["win_streak"].values,
                                                         e["idle_s"].values, e["player"].values,
                                                         e["opponent"].values, n_boot=200, seed=SEED)
    t_sim = d[["player", "pool", "ts", "game_id", "loss_streak", "win_streak"]].assign(p_B2=p["B2"])
    dr = draw_rates(full, STUDY_MONTHS)
    biases, wbiases = [], []
    for s_ in range(5):
        sim = simulate_null(t_sim, dr, np.random.default_rng(s_))
        sr = (sim["score"] - sim["p"]).values[e_ok]
        biases.append(fe_quick_minus_slow(sr, sim["loss_streak"].values[e_ok], e["idle_s"].values,
                                          e["player"].values, e["opponent"].values, n_boot=0)[0])
        wbiases.append(fe_quick_minus_slow(sr, sim["win_streak"].values[e_ok], e["idle_s"].values,
                                           e["player"].values, e["opponent"].values, n_boot=0)[0])
    bias, wbias = float(np.mean(biases)), float(np.mean(wbiases))
    h2 = h2_raw - bias
    w2 = w2_raw - wbias
    blitz_slope = np.median(d.loc[d["pool"] == "Blitz", "B2_b"].values)
    pts_per_rating = blitz_slope / 400.0 * 0.25 * 100  # expected-score points per rating point at an even game
    print(f"H2 {time.time() - t0:.0f} s", flush=True)

    # ---- 5. per 1,000 games ------------------------------------------------------------------------------------
    dv = ll["T"] - ll["S"]
    sd = dv.std()
    games_detect = (2 * sd / abs(dv.mean())) ** 2
    gpp = d.groupby("player").size()
    lr1000 = np.exp(-1000 * dv.mean())
    lr_med_player = np.exp(-gpp.median() * dv.mean())
    lr_all = -n * dv.mean()  # natural log of the likelihood ratio over every test game
    abs_moved_per_1000 = am.mean() / 100 * 1000  # games' worth of expected score moved per 1,000 games

    # ---- 6. by time control and rating band ----------------------------------------------------------------------
    band_edges = [-np.inf, 1200, 1500, 1800, 2100, np.inf]
    band_lab = ["below 1200", "1200–1499", "1500–1799", "1800–2099", "2100 and up"]
    band = np.digitize(d["elo"].values, band_edges[1:-1])
    pools_v = d["pool"].values
    cells, labs = [], []
    for pl in POOLS:
        cells.append(pools_v == pl)
        labs.append((pl, "all ratings"))
    for b_i, bl in enumerate(band_lab):
        cells.append(band == b_i)
        labs.append(("all pools", bl))
    for pl in POOLS:
        for b_i, bl in enumerate(band_lab):
            cells.append((pools_v == pl) & (band == b_i))
            labs.append((pl, bl))
    # cells overlap across the three groups, so run three passes
    def multi(cells_list, v):
        out = []
        for grp_cells in cells_list:
            out.append(run_cells(grp_cells, v))
        return [np.concatenate(z) for z in zip(*out)]
    groups = [cells[:3], cells[3:8], cells[8:]]
    pt_h, lo_h, hi_h = multi(groups, dv)
    pt_r, lo_r, hi_r = multi(groups, ll["RF"] - ll["R"])
    sub = []
    for j, (pl, bl) in enumerate(labs):
        s = cells[j]
        if s.sum() < 20000:
            continue
        sub.append({"pool": pl, "player's rating": bl, "games": f"{s.sum():,}",
                    "fast on top of slow ×10⁻⁴ [95%]": f4(pt_h[j], lo_h[j], hi_h[j]),
                    "same, on top of the richer baseline": f4(pt_r[j], lo_r[j], hi_r[j]),
                    "RMS move, points": f"{np.sqrt((mv[s] ** 2).mean()):.2f}",
                    "RMS move, rating points": f"{np.sqrt((rpts[s] ** 2).mean()):.1f}"})
    sub = pd.DataFrame(sub)
    # heavy players: the estimand is a mean over games, so prolific players dominate it
    ng = d.groupby("player")["game_id"].transform("size").values
    act_edges = [100, 1000]
    act_lab = ["under 100 test games", "100–999", "1,000 or more"]
    act = np.digitize(ng, act_edges)
    a_pt, a_lo, a_hi = run_cells([act == i for i in range(3)], dv)
    est_ok = d["rd"].values < 110
    e_pt, e_lo, e_hi = run_cells([est_ok, ~est_ok], dv)
    e_pt2, e_lo2, e_hi2 = run_cells([est_ok, ~est_ok], ll["RF"] - ll["R"])
    srt = np.sort(gpp.values)[::-1]
    top10 = srt[:max(1, len(srt) // 10)].sum() / srt.sum()
    top1 = srt[:max(1, len(srt) // 100)].sum() / srt.sum()
    per_player = pd.Series(dv).groupby(d["player"].values).mean()
    act_tab = pd.DataFrame([{"players with": act_lab[i], "players": f"{d.loc[act == i, 'player'].nunique():,}",
                             "share of test games": f"{(act == i).mean():.1%}",
                             "fast on top of slow ×10⁻⁴ [95%]": f4(a_pt[i], a_lo[i], a_hi[i])} for i in range(3)])
    print(f"subgroups {time.time() - t0:.0f} s", flush=True)

    # ---- 7. calibration: is the fast state just better calibration? --------------------------------------------
    def cal(pp):
        z = np.log(np.clip(pp, 1e-6, 1 - 1e-6) / np.clip(1 - pp, 1e-6, 1))
        b = fit_logit(z[:, None], y)
        q = pd.qcut(pp, 20, labels=False, duplicates="drop")
        g = pd.DataFrame({"q": q, "p": pp, "y": y}).groupby("q").mean()
        ece = np.abs(g["p"] - g["y"]).mean() * 100
        # oracle: a per-pool logistic recalibration (intercept and slope on the log-odds) fitted on the test rows
        # themselves, i.e. with hindsight; the most an affine recalibration of this model could gain
        pr = np.empty(len(pp))
        for pl in POOLS:
            s_ = d["pool"].values == pl
            bb = fit_logit(z[s_][:, None], y[s_])
            pr[s_] = predict_logit(bb, z[s_][:, None])
        orc = logloss(y, pr).mean() - logloss(y, pp).mean()
        return b[0], b[1], ece, orc
    caltab = []
    for k, lab in (("B2", "B2"), ("S", "S (slow state)"), ("T", "T (both states)")):
        a_, b_, ece, orc = cal(p[k])
        caltab.append((lab, f"{a_:+.3f}", f"{b_:.3f}", f"{ece:.2f}", f"{orc * 1e4:+.2f}"))
    caltab = pd.DataFrame(caltab, columns=["model", "calibration intercept (0 = perfect)",
                                           "calibration slope (1 = perfect)", "mean |forecast − outcome| over 20 "
                                           "bins, points", "hindsight recalibration on the test rows, gain ×10⁻⁴"])

    # ---- 8. rematches and continuation (the selection and opponent objections) ----------------------------------
    rem = d["rematch"].fillna(False).values.astype(bool)
    after2 = quick & (ls >= 2)
    base0 = quick & (ls == 0)
    rcells = [after2 & rem, after2 & ~rem, base0 & rem, base0 & ~rem]
    pt_rm, lo_rm, hi_rm = run_cells(rcells, res_B2)
    pt_rm_s, lo_rm_s, hi_rm_s = run_cells(rcells, res_S)
    rm_tab = pd.DataFrame([{"games": lab, "n": f"{c.sum():,}", "share that are rematches": "",
                            "realised − B2, points [95%]": f"{pt_rm[j]:+.2f} [{lo_rm[j]:+.2f}, {hi_rm[j]:+.2f}]",
                            "realised − S, points [95%]": f"{pt_rm_s[j]:+.2f} [{lo_rm_s[j]:+.2f}, {hi_rm_s[j]:+.2f}]",
                            "fast-state move T − S, points": f"{mv[c].mean():+.2f}"}
                           for j, (lab, c) in enumerate(zip(["2+ losses, quick, rematch", "2+ losses, quick, new opponent",
                                                             "0 losses, quick, rematch", "0 losses, quick, new opponent"],
                                                            rcells))]).drop(columns=["share that are rematches"])
    share_rem_after2 = rem[after2].mean()
    share_rem_base = rem[base0].mean()
    rm_gain = run_cells([rem, ~rem], dv)
    # continuation: is the next game (same player and pool) started within 10 minutes of this one's estimated end?
    fu = full.sort_values(["grp", "pos"])
    nxt_idle = fu.groupby("grp")["idle_s"].shift(-1).values
    cont = nxt_idle <= 600
    has_next = ~np.isnan(nxt_idle)
    res = fu["score"].values
    ls_after = np.where(res == 0, np.minimum(fu["loss_streak"].values + 1, 6), 0)
    test_mask = fu["is_test"].values
    ctab = []
    for lab, sel in (("after a win", res == 1), ("after a draw", res == 0.5), ("after a loss", res == 0),
                     ("after the 1st loss in a row", ls_after == 1), ("after the 2nd loss in a row", ls_after == 2),
                     ("after the 3rd loss in a row", ls_after == 3), ("after the 4th or later", ls_after >= 4)):
        s = sel & test_mask
        ctab.append((lab, f"{s.sum():,}", f"{cont[s].mean():.1%}", f"{(~has_next[s]).mean():.1%}"))
    ctab = pd.DataFrame(ctab, columns=["game just finished", "games", "next game in the same pool within 10 min",
                                       "no later game in the pool before 31 Dec"])
    print(f"selection tables {time.time() - t0:.0f} s", flush=True)

    # ---- write --------------------------------------------------------------------------------------------------
    j3 = st_rows["losses"]
    def cellv(df, ret, k, col):
        r_ = df[(df["return"] == ret) & (df[df.columns[1]].astype(str) == str(k))]
        return r_[col].values[0]
    q = "quick return (≤ 10 min)"
    A("# How big is the fast state's effect, in units a reader can feel? (EXPLORATORY, development months only)")
    A("")
    A("**Everything here is June–December 2017, the months I inspected many times while building the pipeline. It is "
      "descriptive and exploratory. No 2018 data were read.** The models are refitted with the exact code path of "
      "`scripts/twoway_primary.py` (primary end-time rule; τ frozen at 30 minutes and 2 days; each test month scored by "
      "fits on earlier months, per pool). Because τ was chosen on validation months that overlap these test months, "
      "every number here is mildly optimistic.")
    A("")
    A(f"Test rows: {n:,} player-games, {d['player'].nunique():,} sampled players, {nn:,} usernames in either role. "
      f"Consistency check against `data/endtime_rowlosses.parquet` (the per-row losses behind `results/twoway_primary.md`): "
      f"{len(chk):,} rows matched; the largest per-row difference in T − S is {max_abs:.1e} nats and in T − B2 "
      f"{max_abs2:.1e} nats, so this file's models are the same models.")
    A("")
    A("Units. One **expected-score point** is 0.01 of expected score (a draw counts half, so it is not a point of win "
      "probability). **Rating points** are exact for this model: in T the forecast is a logistic function of "
      "(rating gap)/400 plus the states, so a fast-state term w·s moves the forecast by exactly as much as a rating gap "
      "of w·s·400/b points, where b is T's coefficient on gap/400 in that pool and origin.")
    A("")
    A("## 1. The log-loss gain against familiar yardsticks")
    A("")
    A(md(t1))
    A("")
    A(f"Read: knowing the rating gap is worth {abs(est[0]) * 1e4:.0f} ×10⁻⁴ nats per game; the fast state adds "
      f"{abs(fast_ll) * 1e4:.2f}, which is {abs(fast_ll / est[0]):.2%} of that. Knowing who has White is worth "
      f"{abs(est[2]) * 1e4:.2f}; the fast state is {abs(fast_ll / est[2]):.2f} times that. Adding the player's own rating "
      f"level, a squared gap, replayed rating uncertainty, two recent-activity states and the time since the last game "
      f"(model R) leaves the fast state's gain at {f4(est[i_rich], lo[i_rich], hi[i_rich])}, "
      f"{est[i_rich] / fast_ll:.0%} of the plain comparison.")
    A("")
    A("## 2. How far the fast state moves a single forecast")
    A("")
    A(md(move_tab))
    A("")
    A(f"The fast state changes which player is the favourite (forecast above or below 0.5) in {flip.mean():.2%} of games. "
      f"In the decisive ones among them ({flip_dec.sum():,} games), the fast state's new favourite won "
      f"{t_fav_won:.1%} of the time.")
    A("")
    A("White's advantage, for comparison (B2's colour coefficient, evaluated at each game's own rating gap):")
    A("")
    A(md(wtab))
    A("")
    A("## 3. What a player experiences after 1, 2, 3 losses in a row")
    A("")
    A("Each row is a set of games started after the stated number of consecutive losses in the same pool. "
      "'Fast-state move' is how much the fast state lowers the forecast, beyond the slow state. 'Rating already moved' "
      "is the change in the player's own rating over those losses, which B2 has already absorbed. The last two columns "
      "are what happened: realised score minus each forecast, with 95% two-way intervals (500 resamples). These are "
      "the games players chose to play; Section 8 shows how often they stopped instead.")
    A("")
    A(md(st_rows["losses"]))
    A("")
    A("The mirror image, after wins in a row:")
    A("")
    A(md(st_rows["wins"]))
    A("")
    A("## 4. The H2 quantity on the development months")
    A("")
    A(f"PREREG's H2 estimand computed on June–December 2017 (B2 refitted by rolling origin; established players, replayed "
      f"RD below 110 from the 23 Nov fixed replay; player fixed effects; {h2_n:,} rows; mechanical bias = mean of 5 "
      f"simulations of the B2 null, seeds 0–4; two-way bootstrap, 200 resamples):")
    A("")
    A(f"- **After 2+ losses, quick minus slow returns: {h2 * 100:+.2f} expected-score points** "
      f"[{(h2_lo - bias) * 100:+.2f}, {(h2_hi - bias) * 100:+.2f}] (raw {h2_raw * 100:+.2f}, bias {bias * 100:+.2f}, "
      f"sd of the five biases {np.std(biases, ddof=1) * 100:.2f}). At an even game in Blitz one expected-score point is "
      f"about {1 / pts_per_rating:.1f} rating points, so this is about {abs(h2 * 100) / pts_per_rating:.0f} rating points.")
    A(f"- After 2+ wins (the mirror; the pre-registered secondary predicts > 0): {w2 * 100:+.2f} points "
      f"[{(w2_lo - wbias) * 100:+.2f}, {(w2_hi - wbias) * 100:+.2f}] (bias {wbias * 100:+.2f}).")
    A("")
    A("## 5. Per 100 and per 1,000 games")
    A("")
    A(f"- Likelihood ratio. Over 1,000 games, the observed results are {lr1000:.3f} times as probable under T as under S "
      f"(exp of 1,000 × {abs(dv.mean()) * 1e4:.2f} ×10⁻⁴); over 100 games, {np.exp(-100 * dv.mean()):.4f} times. A median "
      f"sampled player has {gpp.median():.0f} test games, which gives {lr_med_player:.3f}. Over all {n:,} test games the "
      f"log of the ratio is {lr_all:.0f}, i.e. the data favour T by a factor of about e^{lr_all:.0f}.")
    A(f"- Detecting it for one person. The per-game spread of the T − S loss difference is {sd:.4f} nats against a mean "
      f"of {abs(dv.mean()):.6f}. If games were independent, one player would need about {games_detect:,.0f} games "
      f"before the gain sat two standard errors from zero.")
    A(f"- Expected score moved. Per 1,000 games the fast state moves about {abs_moved_per_1000:.1f} games' worth of "
      f"expected score from some games to others (mean absolute move {am.mean():.2f} points). It mostly re-times a "
      f"player's expected results within a session; it does not change how strong anyone is on average.")
    A(f"- Betting reading. Someone betting at S's odds with T's probabilities (Kelly stakes) would grow log-wealth by "
      f"{abs(dv.mean()) * 1e4:.2f} ×10⁻⁴ per game, doubling after about {np.log(2) / abs(dv.mean()):,.0f} games, "
      f"before any fee or vig.")
    A("")
    A("## 6. By time control and rating band (descriptive)")
    A("")
    A("The player's own pre-game rating defines the band. Cells with fewer than 20,000 games are left out. The fits are "
      "per pool, not per band, so a band's number says where the pooled model's gain falls, not what a band-specific "
      "model would find.")
    A("")
    A(md(sub))
    A("")
    A(f"**Who carries the average.** The estimand is a mean over games, so prolific players weigh most: the top 10% of "
      f"sampled players by test games play {top10:.0%} of the test games, the top 1% play {top1:.0%}. Giving every "
      f"player equal weight instead (the mean over players of each player's own mean) gives "
      f"{per_player.mean() * 1e4:+.2f} ×10⁻⁴ (no interval; light players' means are very noisy).")
    A("")
    A(md(act_tab))
    A("")
    A(f"Established players only (replayed RD below 110, the H2 population; {est_ok.mean():.1%} of test games): fast on "
      f"top of slow {f4(e_pt[0], e_lo[0], e_hi[0])}, on top of the richer baseline {f4(e_pt2[0], e_lo2[0], e_hi2[0])}. "
      f"Provisional ratings (RD 110 or more): {f4(e_pt[1], e_lo[1], e_hi[1])} and {f4(e_pt2[1], e_lo2[1], e_hi2[1])}.")
    A("")
    A("## 7. Is the fast state just better calibration?")
    A("")
    A("If B2 were badly calibrated, any extra feature that nudged forecasts towards 0.5 or away from it could look like "
      "a gain. Calibration intercept and slope come from a logistic regression of the outcome on each model's log-odds "
      "over all test rows. The last column is a deliberately unfair benchmark in the "
      "baseline's favour: a per-pool logistic recalibration of each model's log-odds (intercept and slope) fitted on the "
      "test rows themselves, with hindsight. It is the most an affine recalibration of that model could gain.")
    A("")
    A(md(caltab))
    A("")
    A("## 8. Rematches and stopping")
    A("")
    A(f"Quick returns after 2+ losses are rematches (same opponent as the game before) in {share_rem_after2:.1%} of "
      f"cases, against {share_rem_base:.1%} of quick returns after no loss. If the fast state were mostly an "
      f"opponent the rating misjudges, it should sit in the rematches.")
    A("")
    A(md(rm_tab))
    A("")
    A(f"Fast on top of slow (×10⁻⁴, 95% two-way): rematch games {f4(rm_gain[0][0], rm_gain[1][0], rm_gain[2][0])}, "
      f"other games {f4(rm_gain[0][1], rm_gain[1][1], rm_gain[2][1])}.")
    A("")
    A("How often players keep playing (test months; the next game in the same pool, any month up to 31 December):")
    A("")
    A(md(ctab))
    A("")
    A("_Every number in this file: `nice -n 10 .venv/bin/python -m scripts.meaningfulness_dev build` then `report`; "
      "data months April–December 2017 (fits) and June–December 2017 (scoring); no 2018 file is opened._")
    A("")
    A(stamp(SEED))
    with open(OUT, "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"report done {time.time() - t0:.0f} s")


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "all"
    if arg in ("build", "all"):
        build()
    if arg in ("report", "all"):
        report()
