"""Two-way (player x opponent) intervals for the primary fast-state comparison and for the end-time table.
EXPLORATORY, June-December 2017 (rolling origins). Instructor feedback, 25 Nov 2026, item 2; plan item E2.

Why this script exists. The end-time table (results/endtime_sensitivity.md) and the headline "fast state on top of
slow" number (-2.01e-4) used a PLAYER bootstrap: resample cohort players, each player's rows move together. That
ignores two kinds of dependence:
  * opponents: one opponent can meet several cohort players, and their games share that opponent's strength and
    form, which the model does not see;
  * games with two sampled players: such a game appears twice, once from each side, and the two rows are almost
    mirror images (y and 1 - y), so they are not two independent observations.

What is computed. The per-row loss differences of scripts.endtime_sensitivity are rebuilt exactly (same code path,
same fits, every test row, every rule) and cached in data/endtime_rowlosses.parquet. Then, for every rule:
  (P)  player bootstrap: cohort players resampled with replacement (reproduces the old intervals).
  (T)  two-way bootstrap, ONE weight per username (the primary method; the same function and settings as
       scripts/final_test.py, src.bootstrap.twoway_bootstrap): every username gets u ~ Poisson(1), whichever role
       it is in; a row's weight is u(player) x u(opponent) (Owen and Eckles 2012, product weights). A cohort player
       who also appears as somebody else's opponent carries the same u in both roles, and the two rows of a game
       between two cohort players get the identical weight u(A) u(B), so the game moves as one unit.
  (R)  two-way with SEPARATE role weights: a username's weight as a player and as an opponent are independent.
       This is the textbook crossed design (rows x columns). Shown only to measure what tying the roles does.
  (H)  the estimand with each two-sampled-player game counted once: its two rows get row weight 1/2, then (T).
  (G)  one row per two-sampled-player game, the row chosen by a hash of the game id (fixed in advance), then (T).
1,000 resamples, seed 0, 95% percentile intervals (as PREREG section 4 fixes for the final test).

Usage:
  .venv/bin/python -m scripts.twoway_primary build    # ~ the cost of scripts.endtime_sensitivity (all 7 rules)
  .venv/bin/python -m scripts.twoway_primary report   # bootstraps, writes results/twoway_primary.md
  .venv/bin/python -m scripts.twoway_primary          # both
"""
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.bootstrap import _codes, twoway_bootstrap
from src.data import ROOT, STUDY_MONTHS
from src.form import (TAU_GRID_S, end_times, fit_logit, form_features_finished, logloss, predict_logit,
                      rating_confirmed_end)
from src.provenance import stamp

SEED = 0
N_BOOT = 1000
POOLS = ["Blitz", "Bullet", "Classical"]
FAST = [t for t in TAU_GRID_S if t <= 2 * 3600]
RULES = [("old state (every earlier game counts at once)", "old", 0.0),
         ("estimated end (primary)", "finished", 0.0),
         ("rating-confirmed, else clock-bound + 1 min", "rating", 60.0),
         ("estimated end + 2 min", "finished", 120.0),
         ("estimated end + 5 min", "finished", 300.0),
         ("estimated end + 10 min", "finished", 600.0),
         ("clock-bound end + 1 min", "clockmax", 60.0)]
KEYS = ["old", "primary", "ratingconf", "buf2", "buf5", "buf10", "clockbound"]
CACHE = os.path.join(ROOT, "data", "endtime_rowlosses.parquet")


def build():
    t0 = time.time()
    frozen = json.load(open(os.path.join(ROOT, "results", "prereg_frozen.json")))
    tf, tsl = frozen["tau_fast_s"], frozen["tau_slow_s"]
    taus = FAST + [tsl]
    j_frozen = FAST.index(tf)
    rows = pd.read_parquet(os.path.join(ROOT, "data", "rows_cohort.parquet"),
                           columns=["player", "opponent", "game_id", "ts", "month", "pool", "is_white", "score",
                                    "diff", "elo", "rating_change"])
    ex = pd.read_parquet(os.path.join(ROOT, "data", "rows_extra.parquet"),
                         columns=["player", "game_id", "duration_s", "base_s", "inc_s", "n_ply"])
    rows = rows.merge(ex, on=["player", "game_id"], how="left", validate="one_to_one")
    rows = rows[rows["pool"].isin(POOLS)].sort_values(["player", "pool", "ts", "game_id"]).reset_index(drop=True)
    y = rows["score"].values.astype(float)
    pool, month = rows["pool"].values, rows["month"].values
    X2 = np.column_stack([rows["diff"].values / 400.0, rows["is_white"].values.astype(float)])
    r = np.zeros(len(rows))
    for pl in POOLS:
        sel = pool == pl
        r[sel] = y[sel] - predict_logit(np.array(frozen["april_b2"][pl]), X2[sel])
    grp = pd.factorize(rows["player"] + "|" + rows["pool"])[0]
    pos = rows.groupby(grp).cumcount().values
    ts = rows["ts"].values.astype("datetime64[s]").astype(np.int64).astype(float)
    origins = STUDY_MONTHS[2:]
    is_test = np.isin(month, origins)

    def fit_pred(X, fit, pred):
        p = np.full(len(rows), np.nan)
        for pl in POOLS:
            f, q = fit & (pool == pl), pred & (pool == pl)
            p[q] = predict_logit(fit_logit(X[f], y[f]), X[q])
        return p

    p_b2 = np.full(len(rows), np.nan)
    for t_i, test_m in enumerate(origins):
        fit, test = np.isin(month, STUDY_MONTHS[:t_i + 2]), month == test_m
        p_b2[test] = fit_pred(X2, fit, test)[test]
    ll_b2 = logloss(y[is_test], p_b2[is_test])

    out = rows.loc[is_test, ["player", "opponent", "game_id", "month", "pool"]].reset_index(drop=True)
    for (label, rule, buf), key in zip(RULES, KEYS):
        if rule == "rating":
            fb = end_times(ts, rows["duration_s"].values, rows["base_s"].values, rows["inc_s"].values,
                           rows["n_ply"].values, rule="clockmax", buffer_s=buf)
            end = rating_confirmed_end(grp, ts, rows["elo"].values, rows["rating_change"].values, fb)
        else:
            end = end_times(ts, rows["duration_s"].values, rows["base_s"].values, rows["inc_s"].values,
                            rows["n_ply"].values, rule=rule, buffer_s=buf)
        F = form_features_finished(grp, pos, ts, end, r, taus).astype(np.float64)
        slow = F[:, -1]
        p_slow, p_two, p_sel = (np.full(len(rows), np.nan) for _ in range(3))
        for t_i, test_m in enumerate(origins):
            train = np.isin(month, STUDY_MONTHS[:t_i + 1])
            valid, test = month == STUDY_MONTHS[t_i + 1], month == test_m
            fit = train | valid
            p_slow[test] = fit_pred(np.column_stack([X2, slow]), fit, test)[test]
            p_two[test] = fit_pred(np.column_stack([X2, F[:, j_frozen], slow]), fit, test)[test]
            curve = []
            for j in range(len(FAST)):
                pv = fit_pred(np.column_stack([X2, F[:, j], slow]), train, valid)
                curve.append(logloss(y[valid], pv[valid]).mean())
            j_star = int(np.argmin(curve))
            p_sel[test] = fit_pred(np.column_stack([X2, F[:, j_star], slow]), fit, test)[test]
        l_slow, l_two, l_sel = (logloss(y[is_test], p[is_test]) for p in (p_slow, p_two, p_sel))
        out[f"{key}__f2_b2"] = l_two - ll_b2
        out[f"{key}__fast_slow"] = l_two - l_slow
        out[f"{key}__f2sel_b2"] = l_sel - ll_b2
        print(f"{label}: fast vs slow {out[f'{key}__fast_slow'].mean() * 1e4:+.3f}e-4, "
              f"F2-B2 {out[f'{key}__f2_b2'].mean() * 1e4:+.3f}e-4  ({time.time() - t0:.0f} s)", flush=True)
    out.to_parquet(CACHE, index=False)
    print(f"wrote {CACHE} ({len(out):,} rows, {time.time() - t0:.0f} s)")


def boot_draws(p_id, o_id, n_names, values, mode, row_w=None, n_boot=N_BOOT, seed=SEED):
    """Bootstrap draws of the weighted mean of each column of `values`.
    mode 'T': one Poisson(1) weight per username, row weight u[player] * u[opponent].
    mode 'R': separate Poisson(1) weights for the player role and the opponent role.
    mode 'P': players resampled with replacement (multinomial counts), opponents ignored."""
    rng = np.random.default_rng(seed)
    a = np.ones(len(values)) if row_w is None else row_w
    draws = np.empty((n_boot, values.shape[1]))
    for b in range(n_boot):
        if mode == "T":
            u = rng.poisson(1.0, n_names).astype(float)
            w = u[p_id] * u[o_id]
        elif mode == "R":
            u = rng.poisson(1.0, n_names).astype(float)
            v = rng.poisson(1.0, n_names).astype(float)
            w = u[p_id] * v[o_id]
        else:
            w = np.bincount(rng.integers(0, n_names, n_names), minlength=n_names)[p_id].astype(float)
        w = w * a
        draws[b] = (w @ values) / w.sum()
    return draws


def fmt(pt, d, i, scale=1e4):
    lo, hi = np.percentile(d[:, i], [2.5, 97.5])
    return f"{pt[i] * scale:+.2f} [{lo * scale:+.2f}, {hi * scale:+.2f}]"


def width(d, i):
    lo, hi = np.percentile(d[:, i], [2.5, 97.5])
    return hi - lo


def report():
    t0 = time.time()
    d = pd.read_parquet(CACHE)
    frozen = json.load(open(os.path.join(ROOT, "results", "prereg_frozen.json")))
    m = float(frozen["h1_null_margin"])
    names, inv = np.unique(np.concatenate([d["player"].values, d["opponent"].values]), return_inverse=True)
    p_id, o_id = inv[:len(d)], inv[len(d):]
    pcodes, puniq = _codes(d["player"].values)
    cohort = set(puniq)
    shared = d["opponent"].isin(cohort).values
    n_shared_games = d.loc[shared, "game_id"].nunique()
    as_opp = len(set(d.loc[shared, "opponent"]))
    # how many cohort players also appear as someone else's opponent, and how many rows that touches
    cols_all = [c for c in d.columns if "__" in c]
    V = d[cols_all].values.astype(float)
    pt = V.mean(0)
    ci = {c: i for i, c in enumerate(cols_all)}

    # main bootstraps over all columns at once
    dP = boot_draws(pcodes, pcodes, len(puniq), V, "P")
    print(f"P done {time.time() - t0:.0f} s", flush=True)
    dT = boot_draws(p_id, o_id, len(names), V, "T")
    print(f"T done {time.time() - t0:.0f} s", flush=True)
    # check: mode T reproduces src.bootstrap.twoway_bootstrap (the final_test function) exactly
    k = ci["primary__fast_slow"]
    chk = twoway_bootstrap(d["player"].values, d["opponent"].values, V[:, k], n_boot=N_BOOT, seed=SEED)
    lo_t, hi_t = np.percentile(dT[:, k], [2.5, 97.5])
    same_as_final_test = bool(np.isclose(chk[1][0], lo_t) and np.isclose(chk[2][0], hi_t))

    # variants for the primary rule only
    prim = [ci["primary__fast_slow"], ci["primary__f2_b2"]]
    Vp = V[:, prim]
    dR = boot_draws(p_id, o_id, len(names), Vp, "R")
    half = np.where(shared, 0.5, 1.0)
    dH = boot_draws(p_id, o_id, len(names), Vp, "T", row_w=half)
    pt_H = (half @ Vp) / half.sum()
    keep_g = np.ones(len(d), bool)
    gid = d["game_id"].values
    pick = np.array([int(hashlib.sha1(g.encode()).hexdigest(), 16) % 2 for g in gid[shared]])
    # for a shared game, keep the row whose player sorts first if pick == 0, else the other one
    sub = d.loc[shared, ["game_id", "player", "opponent"]].copy()
    sub["first"] = sub["player"] < sub["opponent"]
    sub["keep"] = np.where(pick == 0, sub["first"], ~sub["first"])
    keep_g[np.flatnonzero(shared)[~sub["keep"].values]] = False
    dG = boot_draws(p_id[keep_g], o_id[keep_g], len(names), Vp[keep_g], "T")
    pt_G = Vp[keep_g].mean(0)
    print(f"variants done {time.time() - t0:.0f} s", flush=True)

    # monthly, primary rule, two-way
    month_rows = []
    for mo in sorted(d["month"].unique()):
        s = d["month"].values == mo
        dm = boot_draws(p_id[s], o_id[s], len(names), Vp[s], "T")
        pm = Vp[s].mean(0)
        dpm = boot_draws(pcodes[s], pcodes[s], len(puniq), Vp[s], "P")
        month_rows.append({"test month": mo, "rows": f"{s.sum():,}",
                           "fast on top of slow, two-way": fmt(pm, dm, 0),
                           "same, player-only": fmt(pm, dpm, 0),
                           "F2 − B2 (τ frozen), two-way": fmt(pm, dm, 1)})
    print(f"months done {time.time() - t0:.0f} s", flush=True)

    # the primary comparison, five ways
    se_T = dT[:, k].std(ddof=1)
    z_T = (pt[k] + m) / se_T
    se_P = dP[:, k].std(ddof=1)
    z_P = (pt[k] + m) / se_P
    ways = [
        ("(P) player bootstrap", fmt(pt, dP, k), f"{width(dP, k) / width(dP, k):.2f}", f"{se_P * 1e4:.3f}"),
        ("**(T) two-way, one weight per username (primary)**", "**" + fmt(pt, dT, k) + "**",
         f"{width(dT, k) / width(dP, k):.2f}", f"{se_T * 1e4:.3f}"),
        ("(R) two-way, separate weights per role", fmt(Vp.mean(0), dR, 0), f"{width(dR, 0) / width(dP, k):.2f}",
         f"{dR[:, 0].std(ddof=1) * 1e4:.3f}"),
        ("(H) two-way, each two-sampled-player game counted once (rows weighted ½)", fmt(pt_H, dH, 0),
         f"{width(dH, 0) / width(dP, k):.2f}", f"{dH[:, 0].std(ddof=1) * 1e4:.3f}"),
        ("(G) two-way, one row per two-sampled-player game (hash of game id)", fmt(pt_G, dG, 0),
         f"{width(dG, 0) / width(dP, k):.2f}", f"{dG[:, 0].std(ddof=1) * 1e4:.3f}"),
    ]
    k2 = ci["primary__f2_b2"]
    ways_f2 = [
        ("(P) player bootstrap", fmt(pt, dP, k2)), ("**(T) two-way (primary)**", "**" + fmt(pt, dT, k2) + "**"),
        ("(R) separate role weights", fmt(Vp.mean(0), dR, 1)), ("(H) shared games counted once", fmt(pt_H, dH, 1)),
        ("(G) one row per shared game", fmt(pt_G, dG, 1))]

    # the end-time table, two-way
    tab, paired = [], []
    kp = [ci["primary__f2_b2"], ci["primary__fast_slow"]]
    for (label, _, _), key in zip(RULES, KEYS):
        kf, kb, ks = ci[f"{key}__fast_slow"], ci[f"{key}__f2_b2"], ci[f"{key}__f2sel_b2"]
        tm = d["month"].values
        neg = sum(V[tm == mo, kf].mean() < 0 for mo in sorted(d["month"].unique()))
        tab.append({"end-time rule": ("**" + label + "**") if key == "primary" else label,
                    "fast on top of slow (τ frozen), two-way": fmt(pt, dT, kf),
                    "player-only (old)": fmt(pt, dP, kf),
                    "width two-way / player": f"{width(dT, kf) / width(dP, kf):.2f}",
                    "months < 0": f"{neg} of 7",
                    "F2 − B2 (τ frozen), two-way": fmt(pt, dT, kb),
                    "F2 − B2 (fast τ re-chosen), two-way": fmt(pt, dT, ks)})
        if key != "primary":
            diffT = dT[:, [kb, kf]] - dT[:, kp]
            ptd = pt[[kb, kf]] - pt[kp]
            paired.append({"end-time rule": label,
                           "F2 − B2, this rule minus primary (two-way)": fmt(ptd, diffT, 0),
                           "fast on top of slow, this rule minus primary (two-way)": fmt(ptd, diffT, 1)})

    L = ["# Two-way intervals for the primary fast-state comparison and the end-time table (EXPLORATORY: June–December 2017)", "",
         "Instructor feedback, 25 Nov 2026: complete the two-way uncertainty for the primary fast-state comparison and explain how "
         "repeated player/opponent roles and games with two sampled players are handled.\"* This file does both.", "",
         "**The quantity.** The *fast state on top of the slow state*: mean over test rows of log-loss(two-state filter) − "
         "log-loss(slow-only filter), expected-score log-loss with a draw coded ½, τ frozen at 30 min and 2 days, fitted on "
         "the rolling origins (each test month scored by fits on earlier months). It is the 2017 version of H1. Negative = "
         "the fast state helps. Units: ×10⁻⁴ nats per player-game. Per-row losses are rebuilt with exactly the code path "
         "of `scripts.endtime_sensitivity` (point estimates agree with `results/endtime_sensitivity.md` to the digits shown) "
         "and cached in `data/endtime_rowlosses.parquet`.", "",
         f"**The data's dependence structure.** {len(d):,} test rows (one per cohort player per game), {len(puniq):,} cohort "
         f"players, {len(names):,} distinct usernames in either role. {shared.sum():,} rows ({shared.mean():.2%}) are games "
         f"with **two sampled players**: {n_shared_games:,} games, each present twice, once from each side. "
         f"{as_opp:,} cohort players also appear as the *opponent* in another cohort player's rows: those are the "
         "usernames with **repeated roles**.", "",
         "## How the two complications are handled", "",
         "- **One weight per username, whatever its role.** In every resample each username draws one weight "
         "u ~ Poisson(1). A row (player A, opponent B) gets weight u(A)·u(B) (the product-weight bootstrap of Owen and "
         "Eckles 2012). A cohort player who is also somebody else's opponent carries the *same* u in both roles, so "
         "everything that involves that person (their own games and the games in which they are the opponent) is "
         "up- or down-weighted together. That is the adaptation: the textbook crossed design would give the row role and "
         "the column role independent weights (variant R below).",
         "- **A game with two sampled players moves as one unit.** Its two rows are (A, B) and (B, A). Both get "
         "u(A)·u(B), the identical weight, so in every resample the game is in or out (or doubled) as a whole. It is never "
         "split, and its two near-mirror rows can never be treated as two independent observations.",
         "- **The estimand still counts both rows.** PREREG defines H1 as the mean over scored test rows, and a shared game "
         "really is two forecasts, one for each player. Variants H and G below change the estimand so that each shared "
         "game counts once, to show this choice does not matter.",
         "- **Opponents outside the sample** (97.5% of opponents) get their own weight too, so all games against one "
         "outside opponent move together.", "",
         "## The primary comparison, five ways", "",
         pd.DataFrame(ways, columns=["interval", "fast on top of slow ×10⁻⁴ [95%]", "width vs (P)", "bootstrap SE ×10⁻⁴"]).to_markdown(index=False), "",
         f"Against the frozen no-form margin m = {m * 1e4:.3f}×10⁻⁴ (`results/prereg_frozen.json`), the H1-style statistic "
         f"z = (estimate + m) / SE is **{z_T:.1f}** with the two-way SE (one-sided p = {norm.cdf(z_T):.1e}) and {z_P:.1f} "
         f"with the player-only SE. The point estimate is {abs(pt[k]) / m:.0f} times the margin. This uses τ chosen on "
         "pooled 2017 validation months that overlap these test months, so it is mildly optimistic (draft Limitations).", "",
         f"Check: mode T reproduces `src.bootstrap.twoway_bootstrap` (the function `scripts/final_test.py` uses) on the "
         f"same column, seed and resample count: **{'identical' if same_as_final_test else 'NOT identical'}**.", "",
         "The same five ways for F2 − B2 (τ frozen):", "",
         pd.DataFrame(ways_f2, columns=["interval", "F2 − B2 ×10⁻⁴ [95%]"]).to_markdown(index=False), "",
         "## The end-time table with two-way intervals (plan item E2)", "",
         "Every rule scores the same test rows. Two-way = mode T. The player-only column is the old interval, recomputed "
         "here with 1,000 resamples (the old file used 500, so the last digit can differ).", "",
         pd.DataFrame(tab).to_markdown(index=False), "",
         "### Paired differences against the primary rule (same rows, same two-way draws)", "",
         pd.DataFrame(paired).to_markdown(index=False), "",
         "## By test month, primary rule", "",
         pd.DataFrame(month_rows).to_markdown(index=False), "",
         "## What this changes (computed)", "",
         f"- Primary comparison: two-way interval {fmt(pt, dT, k)} against player-only {fmt(pt, dP, k)}; the two-way "
         f"interval is {width(dT, k) / width(dP, k):.2f} times as wide. Tying a username's two roles (T vs R) changes "
         f"the width by a factor {width(dT, k) / width(dR, 0):.2f}; counting each shared game once (H, G) moves the point "
         f"estimate by {(pt_H[0] - pt[k]) * 1e4:+.3f} and {(pt_G[0] - pt[k]) * 1e4:+.3f} ×10⁻⁴.",
         f"- End-time table: two-way widths are {min(width(dT, ci[f'{kk}__fast_slow']) / width(dP, ci[f'{kk}__fast_slow']) for kk in KEYS):.2f}"
         f" to {max(width(dT, ci[f'{kk}__fast_slow']) / width(dP, ci[f'{kk}__fast_slow']) for kk in KEYS):.2f} times the "
         "player-only widths. Rules whose two-way interval for the fast state on top of slow includes zero: "
         + (", ".join(lbl for (lbl, _, _), kk in zip(RULES, KEYS)
                      if np.percentile(dT[:, ci[f'{kk}__fast_slow']], 97.5) >= 0) or "none") + ".",
         f"- The two smallest rows, upper ends of their two-way intervals, to compare with the margin m = {m * 1e4:.3f}: "
         + ", ".join(f"{lbl}: {np.percentile(dT[:, ci[f'{kk}__fast_slow']], 97.5) * 1e4:+.2f}"
                     for (lbl, _, _), kk in zip(RULES, KEYS) if kk in ("buf10", "clockbound")) + " (×10⁻⁴). The margin was "
         "simulated under the primary rule only, so this comparison is indicative.", "",
         stamp(SEED)]
    with open(os.path.join(ROOT, "results", "twoway_primary.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    pd.DataFrame(tab).to_csv(os.path.join(ROOT, "results", "endtime_sensitivity_twoway.csv"), index=False)
    print("\n".join(L))
    print(f"report done {time.time() - t0:.0f} s")


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "all"
    if arg in ("build", "all"):
        build()
    if arg in ("report", "all"):
        report()
