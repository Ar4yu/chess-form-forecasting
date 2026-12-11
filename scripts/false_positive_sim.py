"""No-form simulation with a false-positive diagnostic (instructor feedback, checkpoint v3).

Question: if there is NO short-term state at all, how often does our form-detection pipeline say there is one,
and what time scale tau does it pick?

Null world ("no form, Lichess-like rating"): every cohort player keeps their real schedule (pool, order and timing of
games, opponents' ratings) and a FIXED true strength (their mean rating in the pool). Each result is drawn from that
strength (win/draw/loss, with the pool's real draw rate). The player's simulated rating starts at the true strength and
after every game moves by the real per-game gain Lichess applied (rating change per unit of score minus expectation),
so it behaves like the real Glicko-2 rating: it reacts to luck. This is `scripts.audit_sims.noise_replay`.
A second null ("ratings fixed") keeps the observed rating gap and draws results from it; nothing is predictable there.
A third world ("lag, no form") is the alternative the feedback names: the true strength drifts as a random walk in
clock time (sd DRIFT rating points per square-root day), the rating chases it with the real gains, and there is still
no short-term state. If the pipeline picks a fast tau with a positive weight here, lag can mimic form.

Pipeline run on each simulated data set, exactly as on the real data (`scripts.form_kernel`), one kernel:
  1. residuals from a B2 fitted on April only;  2. form(tau) features for the 17 values of tau;
  3. for each of the 7 rolling origins: fit per pool on the training months, choose tau on the validation month,
     refit on train + validation, score the test month;  4. pool the 7 test months and test
     "the form model has lower log-loss than B2" one-sided at alpha = 0.05, with a player-clustered standard error.
Each replication uses a random FRACTION of the cohort's players (default 50%, a new draw each time, about 2.8M rows), so
that 300+ replications fit in an evening; set FP_FRACTION=1 for the full cohort. The same pipeline is run on the REAL
results for 5 subsamples of the same size, for the comparison row.

Usage: .venv/bin/python -m scripts.false_positive_sim [n_updating] [n_fixed] [n_drift] [n_workers]
(appends to results/false_positive_sim_runs.csv, skipping replications already there; then scripts.false_positive_report)
"""
import multiprocessing as mp
import os
import sys
import time

import numpy as np
import pandas as pd

from src.data import ROOT, STUDY_MONTHS, elo_expected
from src.form import TAU_GRID_S, fit_logit, form_features, form_features_finished, logloss, predict_logit

POOLS = ["Blitz", "Bullet", "Classical"]
FRACTION = float(os.environ.get('FP_FRACTION', '0.5'))
DRIFT = 15.0
FAST_MAX = 2 * 3600
# FP_STATE: 'finished' (PRIMARY since 16 Nov 2026: a result enters the state only once its game has ended; the real
# schedule's real end times are kept in every simulated world) or 'old' (the 9 Nov runs: every earlier game counts).
# The seeds are the same in both, so replication i simulates the same results under either state.
FP_STATE = os.environ.get("FP_STATE", "finished")
BASE = os.path.join(ROOT, "data", "sim_base_v3.parquet")
OUT = os.path.join(ROOT, "results", f"false_positive_sim_runs_f{int(100 * FRACTION)}"
                   + ("" if FP_STATE == "old" else "_finished") + ".csv")
_rows = None


def prepare_base():
    """The real schedule with everything the simulation needs, saved once."""
    rows = pd.read_parquet(os.path.join(ROOT, "data", "rows_cohort.parquet"),
                           columns=["player", "game_id", "pool", "ts", "month", "score", "diff", "is_white",
                                    "elo", "opp_elo", "rating_change", "p_elo"])
    rows = rows[rows["pool"].isin(POOLS)].sort_values(["player", "pool", "ts", "game_id"]).reset_index(drop=True)
    grp = pd.factorize(rows["player"] + "|" + rows["pool"])[0]
    x = rows["score"] - rows["p_elo"]
    k = (rows["rating_change"] / x).where(x.abs() > 0.2)
    med = k.groupby(grp).transform("median")
    pool_med = k.groupby(rows["pool"]).transform("median")
    rows["gain"] = k.clip(0, 200).fillna(med).fillna(pool_med).values
    rows["theta"] = rows.groupby(grp)["elo"].transform("mean")
    rows["draw_rate"] = rows.groupby("pool")["score"].transform(lambda s: (s == 0.5).mean())
    rows["t"] = rows["ts"].values.astype("datetime64[s]").astype(np.int64).astype(float)
    extra = pd.read_parquet(os.path.join(ROOT, "data", "rows_extra.parquet"),
                            columns=["player", "game_id", "idle_s", "duration_s"])
    rd = pd.read_parquet(os.path.join(ROOT, "data", "rows_glicko.parquet"), columns=["player", "game_id", "rd"])
    rows = rows.merge(extra, on=["player", "game_id"], how="left").merge(rd, on=["player", "game_id"], how="left")
    rows["established"] = rows["rd"] < 110
    rows["end"] = rows["t"] + rows["duration_s"].fillna(0)  # estimated end: start + clock time both sides used
    keep = ["player", "pool", "month", "t", "end", "score", "diff", "is_white", "opp_elo", "gain", "theta", "draw_rate",
            "idle_s", "established"]
    rows[keep].to_parquet(BASE)


def _init():
    global _rows
    for v in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[v] = "1"
    _rows = pd.read_parquet(BASE)


def subsample(rows, rng):
    r = rows
    if FRACTION < 1:
        players = rows["player"].unique()
        chosen = rng.choice(players, int(FRACTION * len(players)), replace=False)
        r = rows[rows["player"].isin(set(chosen))].reset_index(drop=True)
    r["grp"] = pd.factorize(r["player"] + "|" + r["pool"])[0]
    r["pos"] = r.groupby("grp").cumcount()
    return r


def simulate(r, rng, world):
    """Simulated (score, rating gap). world = 'updating' (Lichess-like rating, fixed strength), 'drift' (strength
    drifts, rating lags it) or 'fixed' (observed gap, nothing predictable)."""
    group, pos = r["grp"].values, r["pos"].values
    opp, gain, draw = r["opp_elo"].values, r["gain"].values, r["draw_rate"].values
    u = rng.random(len(r))
    if world == "fixed":
        p = elo_expected(r["diff"].values)
        d = np.minimum(draw, 2 * np.minimum(p, 1 - p))
        s = np.where(u < p - d / 2, 1.0, np.where(u < p + d / 2, 0.5, 0.0))
        return s, r["diff"].values
    theta0, t = r["theta"].values, r["t"].values
    rating, skill, last_t = np.zeros(group.max() + 1), np.zeros(group.max() + 1), np.zeros(group.max() + 1)
    rating[group[pos == 0]] = theta0[pos == 0]
    skill[group[pos == 0]] = theta0[pos == 0]
    last_t[group[pos == 0]] = t[pos == 0]
    steps = rng.standard_normal(len(r))
    s_all, diff_all = np.zeros(len(r)), np.zeros(len(r))
    order = np.argsort(pos, kind="stable")
    bounds = np.searchsorted(pos[order], np.arange(pos.max() + 2))
    for k in range(pos.max() + 1):
        idx = order[bounds[k]:bounds[k + 1]]
        g = group[idx]
        if world == "drift":
            skill[g] += DRIFT * np.sqrt((t[idx] - last_t[g]) / 86400.0) * steps[idx]
            last_t[g] = t[idx]
        p = elo_expected(skill[g] - opp[idx])
        d = np.minimum(draw[idx], 2 * np.minimum(p, 1 - p))
        s = np.where(u[idx] < p - d / 2, 1.0, np.where(u[idx] < p + d / 2, 0.5, 0.0))
        s_all[idx], diff_all[idx] = s, rating[g] - opp[idx]
        rating[g] = rating[g] + gain[idx] * (s - elo_expected(rating[g] - opp[idx]))
    return s_all, diff_all


def clustered_mean_z(players, d):
    """Mean of d and its z statistic with a player-clustered standard error."""
    codes = np.unique(players, return_inverse=True)[1]
    n_p = codes.max() + 1
    S = np.bincount(codes, d, n_p)
    n = np.bincount(codes, minlength=n_p).astype(float)
    m = S.sum() / n.sum()
    var = ((S - m * n) ** 2).sum() / n.sum() ** 2 * n_p / (n_p - 1)
    return m, m / np.sqrt(var)


GAP_BINS = [("<2 min", 0, 120), ("2-10 min", 120, 600), ("10-60 min", 600, 3600), ("1-12 h", 3600, 43200),
            ("12 h-3 d", 43200, 259200)]


def streaks(group, pos, score):
    """Loss and win streaks before each game (same player and pool), from earlier results only; a draw ends both."""
    n_g = group.max() + 1
    losses, wins = np.zeros(n_g, int), np.zeros(n_g, int)
    out_l, out_w = np.zeros(len(score), int), np.zeros(len(score), int)
    order = np.argsort(pos, kind="stable")
    bounds = np.searchsorted(pos[order], np.arange(pos.max() + 2))
    for k in range(pos.max() + 1):
        idx = order[bounds[k]:bounds[k + 1]]
        g = group[idx]
        out_l[idx], out_w[idx] = losses[g], wins[g]
        losses[g] = np.where(score[idx] == 0.0, losses[g] + 1, 0)
        wins[g] = np.where(score[idx] == 1.0, wins[g] + 1, 0)
    return out_l, out_w


def gap_contrasts(r, score, resid_test, test_mask):
    """The paper's time-gap table: established rows, residual after 2+ losses (wins) minus after 0, by idle time."""
    sl, sw = streaks(r["grp"].values, r["pos"].values, score)
    idle, est = r["idle_s"].values, r["established"].values.astype(bool)
    out = {}
    for word, st in (("L", sl), ("W", sw)):
        for label, lo, hi in GAP_BINS:
            m = test_mask & est & (idle >= lo) & (idle < hi)
            a, b = m & (st >= 2), m & (st == 0)
            out[f"gap_{word}_{label}"] = resid_test[a].mean() - resid_test[b].mean() if a.sum() > 30 else np.nan
    return out


def pipeline(r, score, diff):
    """The form pipeline (one kernel, two kernels, pre-registered H1) and the time-gap table. Returns a dict."""
    month = r["month"].values
    pool = r["pool"].values
    X0 = np.column_stack([diff / 400.0, r["is_white"].values])
    resid = np.zeros(len(r))
    for pl in POOLS:
        sel = pool == pl
        b = fit_logit(X0[(month == "2017-04") & sel], score[(month == "2017-04") & sel])
        resid[sel] = score[sel] - predict_logit(b, X0[sel])
    if FP_STATE == "old":
        F = form_features(r["grp"].values, r["pos"].values, r["t"].values, resid, TAU_GRID_S)
    else:
        F = form_features_finished(r["grp"].values, r["pos"].values, r["t"].values, r["end"].values, resid, TAU_GRID_S)

    def fit_pred(cols, fit, pred):
        X = X0 if cols is None else np.column_stack([X0, F[:, cols]])  # cols: indices into TAU_GRID_S
        p, w = np.full(len(r), np.nan), {}
        for pl in POOLS:
            f, q = fit & (pool == pl), pred & (pool == pl)
            b = fit_logit(X[f], score[f])
            p[q] = predict_logit(b, X[q])
            w[pl] = b[3:]
        return p, w

    origins = STUDY_MONTHS[2:]
    j_fast_frozen, j_slow_frozen = list(TAU_GRID_S).index(1800.0), list(TAU_GRID_S).index(172800.0)
    fast_js = [j for j, t in enumerate(TAU_GRID_S) if t <= FAST_MAX]
    slow_js = [j for j, t in enumerate(TAU_GRID_S) if t >= 4 * 3600]
    d1, dh1, pl_all, picks, w_blitz, fast_picks, wf_frozen = [], [], [], [], [], [], []
    val_sum, val_n = np.zeros(len(TAU_GRID_S)), 0
    resid_b2 = np.full(len(r), np.nan)
    for t_i, test_m in enumerate(origins):
        train = np.isin(month, STUDY_MONTHS[:t_i + 1])
        valid, test = month == STUDY_MONTHS[t_i + 1], month == test_m
        pv0, _ = fit_pred(None, train, valid)
        base = logloss(score[valid], pv0[valid]).mean()
        curve = []
        for j in range(len(TAU_GRID_S)):
            pv, _ = fit_pred([j], train, valid)
            curve.append(logloss(score[valid], pv[valid]).mean() - base)
        curve = np.array(curve)
        val_sum += curve * valid.sum()
        val_n += valid.sum()
        j = int(np.argmin(curve))
        picks.append(j)
        # (a) one kernel, tau chosen on validation, scored on test against B2
        p0, _ = fit_pred(None, train | valid, test)
        resid_b2[test] = score[test] - p0[test]
        p1, w = fit_pred([j], train | valid, test)
        w_blitz.append(w["Blitz"][0])
        d1.append(logloss(score[test], p1[test]) - logloss(score[test], p0[test]))
        # (b) two kernels: the fast tau chosen on validation with the slow tau fixed at the best slow value
        j_slow = slow_js[int(np.argmin(curve[slow_js]))]
        c2 = [logloss(score[valid], fit_pred([jf, j_slow], train, valid)[0][valid]).mean() for jf in fast_js]
        fast_picks.append(fast_js[int(np.argmin(c2))])
        # (c) the pre-registered H1 test: tau frozen at 30 min and 2 days; two kernels vs slow only, on test
        ps, _ = fit_pred([j_slow_frozen], train | valid, test)
        p2, w2 = fit_pred([j_fast_frozen, j_slow_frozen], train | valid, test)
        wf_frozen.append(w2["Blitz"][0])
        dh1.append(logloss(score[test], p2[test]) - logloss(score[test], ps[test]))
        pl_all.append(r["player"].values[test])
    players = np.concatenate(pl_all)
    m1, z1 = clustered_mean_z(players, np.concatenate(d1))
    mh, zh = clustered_mean_z(players, np.concatenate(dh1))
    picks, fast_picks, w_blitz = np.array(picks), np.array(fast_picks), np.array(w_blitz)
    gaps = gap_contrasts(r, score, resid_b2, month >= origins[0])
    return {**gaps, "gain_1k": m1, "z_1k": z1, "sig_1k": z1 < -1.645,
            "pooled_val_tau_s": TAU_GRID_S[int(np.argmin(val_sum / val_n))],
            "picks_tau_s": " ".join(str(int(TAU_GRID_S[j])) for j in picks),
            "median_w_blitz_1k": np.median(w_blitz), "share_1k_fast": np.mean(TAU_GRID_S[picks] <= FAST_MAX),
            "fast_picks_tau_s": " ".join(str(int(TAU_GRID_S[j])) for j in fast_picks),
            "gain_h1": mh, "z_h1": zh, "sig_h1": zh < -1.645, "median_w_fast_frozen_blitz": np.median(wf_frozen),
            "form_like": (zh < -1.645) and np.median(wf_frozen) > 0}


def one(job):
    world, rep = job
    t0 = time.time()
    rng = np.random.default_rng(1000 * {"updating": 1, "fixed": 2, "real": 3, "drift": 4}[world] + rep)
    r = subsample(_rows, rng)
    if world == "real":
        score, diff = r["score"].values, r["diff"].values
    else:
        score, diff = simulate(r, rng, world)
    out = pipeline(r, score, diff)
    out.update({"world": world, "rep": rep, "rows": len(r), "seconds": time.time() - t0})
    return out


def main():
    args = [int(a) for a in sys.argv[1:]]
    n_upd, n_fix, n_drift, n_work = args + [200, 100, 100, 6][len(args):]
    n_real = 5 if FRACTION < 1 else 1  # the full cohort has only one real data set
    if not os.path.exists(BASE):
        prepare_base()
    done = pd.read_csv(OUT) if os.path.exists(OUT) else pd.DataFrame(columns=["world", "rep"])
    have = set(zip(done["world"], done["rep"]))
    plan = (("real", n_real), ("updating", n_upd), ("drift", n_drift), ("fixed", n_fix))
    jobs = [(w, i) for i in range(max(n for _, n in plan)) for w, n in plan if i < n and (w, i) not in have]
    print(f"{len(jobs)} jobs to run", flush=True)
    ctx = mp.get_context("spawn")
    with ctx.Pool(n_work, initializer=_init) as pool:
        for res in pool.imap_unordered(one, jobs):
            pd.DataFrame([res]).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
            print(res["world"], res["rep"], f"1k {res['gain_1k']:+.6f} z={res['z_1k']:+.2f}", f"H1 z={res['z_h1']:+.2f}",
                  f"{res['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
