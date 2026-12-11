"""Batch 4(c): skill plus decaying form. The paper's headline model.

Per pool:  logit P(score) = a + b * diff/400 + c * white + w * form_t(tau)
form_t(tau) = sum of the player's earlier residuals in the pool, each down-weighted by exp(-time since / tau).
  - w is fitted by logistic regression on the training months;
  - tau is profiled on the validation month (17 values, 1 minute to 28 days, log grid);
  - refit on train + validation with the chosen tau, score the test month.
Half-life = tau * ln 2. A half-life of minutes says form; days to weeks says the rating lags real change.
Also a two-kernel version (one fast tau <= 2 h, one slow tau >= 4 h) to see which component survives.
All 7 rolling origins; EXPLORATORY (June-December 2017). Player-bootstrap intervals, 500 resamples, seed 0.

Usage: .venv/bin/python -m scripts.form_kernel
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.bootstrap import _codes, player_bootstrap
from src.data import ROOT, STUDY_MONTHS
from src.form import (TAU_GRID_S, end_times, fit_logit, form_features_finished, logloss, predict_logit,
                      tau_label)
from src.provenance import stamp

SEED = 0
POOLS = ["Blitz", "Bullet", "Classical"]
FAST = [t for t in TAU_GRID_S if t <= 2 * 3600]
SLOW = [t for t in TAU_GRID_S if t >= 4 * 3600]


# Which state the pipeline uses. PRIMARY since 16 Nov 2026: 'finished' (a result enters the state only once its game
# has ended; estimated end = start + clock time used). FORM_STATE=old reproduces the earlier state (sensitivity row),
# FORM_STATE=clockmax uses the clock-bound end, FORM_BUFFER_S adds a margin in seconds to every end time.
STATE = os.environ.get("FORM_STATE", "finished")
BUFFER_S = float(os.environ.get("FORM_BUFFER_S", "0"))
STATE_NOTE = (f"State: **{STATE}**" + (f" + {BUFFER_S:.0f} s buffer" if BUFFER_S else "") +
              " (finished = a game's result enters the state only once the game has ended; every game is scored).")


def build(taus=TAU_GRID_S, state=None, buffer_s=None):
    state = STATE if state is None else state
    buffer_s = BUFFER_S if buffer_s is None else buffer_s
    rows = pd.read_parquet(os.path.join(ROOT, "data", "rows_cohort.parquet"),
                           columns=["player", "game_id", "pool", "ts", "month", "score", "diff", "is_white"])
    ex = pd.read_parquet(os.path.join(ROOT, "data", "rows_extra.parquet"),
                         columns=["player", "game_id", "duration_s", "base_s", "inc_s", "n_ply"])
    rows = rows.merge(ex, on=["player", "game_id"], how="left", validate="one_to_one")
    rows = rows[rows["pool"].isin(POOLS)].sort_values(["player", "pool", "ts", "game_id"]).reset_index(drop=True)
    # residuals from a B2 fitted on April only (always training data for every origin)
    rows["r"] = 0.0
    for pool in POOLS:
        apr = (rows["month"] == "2017-04") & (rows["pool"] == pool)
        sel = rows["pool"] == pool
        X = rows.loc[sel, ["diff", "is_white"]].values / [400.0, 1.0]
        b = fit_logit(rows.loc[apr, ["diff", "is_white"]].values / [400.0, 1.0], rows.loc[apr, "score"].values)
        rows.loc[sel, "r"] = rows.loc[sel, "score"].values - predict_logit(b, X)
    grp = pd.factorize(rows["player"] + "|" + rows["pool"])[0]
    pos = rows.groupby(grp).cumcount().values
    ts = rows["ts"].values.astype("datetime64[s]").astype(np.int64).astype(float)
    end = end_times(ts, rows["duration_s"].values, rows["base_s"].values, rows["inc_s"].values, rows["n_ply"].values,
                    rule=state, buffer_s=buffer_s)
    F = form_features_finished(grp, pos, ts, end, rows["r"].values, taus)
    return rows, F


def design(rows, F, cols):
    base = np.column_stack([rows["diff"].values / 400.0, rows["is_white"].values])
    return base if not cols else np.column_stack([base] + [F[:, c] for c in cols])


def fit_predict(rows, F, cols, fit_mask, pred_mask):
    """Per-pool fit on fit_mask rows, predictions on pred_mask rows. Returns predictions and coefficients."""
    p = np.full(len(rows), np.nan)
    coefs = {}
    for pool in POOLS:
        inpool = (rows["pool"] == pool).values
        f, q = fit_mask & inpool, pred_mask & inpool
        b = fit_logit(design(rows[f], F[f], cols), rows["score"].values[f])
        p[q] = predict_logit(b, design(rows[q], F[q], cols))
        coefs[pool] = b
    return p, coefs


def per_player_sums(players, v):
    codes, uniq = _codes(players)
    return np.bincount(codes, v, len(uniq)), np.bincount(codes, minlength=len(uniq)).astype(float), codes


def main():
    rows, F = build()
    month = rows["month"].values
    y = rows["score"].values
    print("features built", flush=True)
    L = ["# Skill plus decaying form: the half-life of form (batch 4c, EXPLORATORY: June–December 2017)", "",
         "Model, per pool: logit P(score) = a + b·(rating gap)/400 + c·white + w·form(τ), where form(τ) is the sum of the "
         "player's earlier residuals in the pool, each weighted by exp(−time since/τ). Residuals come from a B2 fitted on "
         "April 2017 only, so they never use later information. w is fitted on the training months; τ is chosen on the "
         "validation month from 17 values between 1 minute and 28 days; the model is refitted on train + validation and "
         "scored once on the test month. Half-life = τ·ln 2. Course: the form term is an AR(1)-type hidden state that "
         "decays by exp(−Δt/τ) between games (Ch. 3 §3.9, Ch. 5 §5.2: a state with |A| < 1 decays); exponential weighting "
         "is the smoother of Ch. 2 §2.6.", ""]

    origins = STUDY_MONTHS[2:]
    val_curves, per_origin, tests = [], [], []
    val_store = []
    for t_i, test_m in enumerate(origins):
        valid_m = STUDY_MONTHS[t_i + 1]
        train = np.isin(month, STUDY_MONTHS[:t_i + 1])
        valid = month == valid_m
        test = month == test_m
        pv0, _ = fit_predict(rows, F, [], train, valid)
        base_v = logloss(y[valid], pv0[valid])
        curve = []
        for j in range(len(TAU_GRID_S)):
            pv, _ = fit_predict(rows, F, [j], train, valid)
            ll = logloss(y[valid], pv[valid])
            curve.append(ll.mean() - base_v.mean())
            val_store.append((test_m, j, rows["player"].values[valid], ll - base_v))
        j_star = int(np.argmin(curve))
        val_curves.append(curve)
        # two-kernel: choose the pair on validation
        best2 = None
        for jf in [list(TAU_GRID_S).index(t) for t in FAST]:
            for js in [list(TAU_GRID_S).index(t) for t in SLOW]:
                pv, _ = fit_predict(rows, F, [jf, js], train, valid)
                d = logloss(y[valid], pv[valid]).mean() - base_v.mean()
                if best2 is None or d < best2[0]:
                    best2 = (d, jf, js)
        fit = train | valid
        p0, c0 = fit_predict(rows, F, [], fit, test)
        p1, c1 = fit_predict(rows, F, [j_star], fit, test)
        p2, c2 = fit_predict(rows, F, [best2[1], best2[2]], fit, test)
        tests.append(pd.DataFrame({"player": rows["player"].values[test], "origin": test_m, "y": y[test],
                                   "p_B2": p0[test], "p_form1": p1[test], "p_form2": p2[test],
                                   "game_id": rows["game_id"].values[test], "pool": rows["pool"].values[test]}))
        per_origin.append({"test month": test_m, "tau*": tau_label(TAU_GRID_S[j_star]),
                           "half-life": tau_label(TAU_GRID_S[j_star] * np.log(2)),
                           "val gain at tau*": curve[j_star],
                           "w (Blitz, Bullet, Classical)": ", ".join(f"{c1[p][-1]:+.3f}" for p in POOLS),
                           "two-kernel fast": tau_label(TAU_GRID_S[best2[1]]), "two-kernel slow": tau_label(TAU_GRID_S[best2[2]]),
                           "two-kernel w fast / slow (Blitz)": f"{c2['Blitz'][-2]:+.3f} / {c2['Blitz'][-1]:+.3f}",
                           "two-kernel val gain": best2[0]})
        print(test_m, per_origin[-1], flush=True)

    # pooled validation profile with a player bootstrap of the chosen tau
    val_curves = np.array(val_curves)
    pooled = []
    vs = pd.DataFrame(val_store, columns=["origin", "j", "players", "dll"])
    players_all = np.concatenate(vs[vs["j"] == 0]["players"].values)
    codes, uniq = _codes(players_all)
    sums = np.zeros((len(uniq), len(TAU_GRID_S)))
    for j in range(len(TAU_GRID_S)):
        d = np.concatenate(vs[vs["j"] == j]["dll"].values)
        sums[:, j] = np.bincount(codes, d, len(uniq))
    cnt = np.bincount(codes, minlength=len(uniq)).astype(float)
    rng = np.random.default_rng(SEED)
    picks, curves_b = [], []
    for _ in range(500):
        w = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))
        c = (w @ sums) / (w @ cnt)
        curves_b.append(c)
        picks.append(int(np.argmin(c)))
    pooled_curve = sums.sum(0) / cnt.sum()
    j_pool = int(np.argmin(pooled_curve))
    picks = np.array(picks)
    hl = TAU_GRID_S[picks] * np.log(2)
    curves_b = np.array(curves_b)
    lo_c, hi_c = np.percentile(curves_b, [2.5, 97.5], axis=0)

    # test-month gains with intervals
    test_df = pd.concat(tests, ignore_index=True)
    test_df.to_parquet(os.path.join(ROOT, "data", "predictions_form.parquet"))
    gains = []
    for label, d in list(test_df.groupby("origin")) + [("pooled", test_df)]:
        l0, l1, l2 = logloss(d["y"], d["p_B2"]), logloss(d["y"], d["p_form1"]), logloss(d["y"], d["p_form2"])
        pt, lo, hi = player_bootstrap(d["player"].values, np.column_stack([l0, l1 - l0, l2 - l0, l2 - l1]), seed=SEED)
        gains.append({"test month": label, "rows": len(d), "B2 (IRLS refit)": pt[0],
                      "one-kernel minus B2": f"{pt[1]:+.5f} [{lo[1]:+.5f}, {hi[1]:+.5f}]",
                      "two-kernel minus B2": f"{pt[2]:+.5f} [{lo[2]:+.5f}, {hi[2]:+.5f}]",
                      "two minus one": f"{pt[3]:+.5f} [{lo[3]:+.5f}, {hi[3]:+.5f}]"})
    gains = pd.DataFrame(gains)
    stored = pd.read_parquet(os.path.join(ROOT, "data", "predictions.parquet"), columns=["player", "game_id", "p_B2"])
    chk = test_df.merge(stored, on=["player", "game_id"], suffixes=("", "_stored"))
    b2_gap = np.abs(chk["p_B2"] - chk["p_B2_stored"]).mean()

    prof = pd.DataFrame({"tau": [tau_label(t) for t in TAU_GRID_S], "half-life": [tau_label(t * np.log(2)) for t in TAU_GRID_S],
                         "pooled validation gain vs B2": pooled_curve, "lo": lo_c, "hi": hi_c,
                         "share of bootstrap picks": [np.mean(picks == j) for j in range(len(TAU_GRID_S))]})
    for i, o in enumerate(origins):
        prof[f"val {o}"] = val_curves[i]
    L += ["## The half-life of form", "",
          f"**Pooled over the 7 validation months, the best τ is {tau_label(TAU_GRID_S[j_pool])}: a half-life of "
          f"{tau_label(TAU_GRID_S[j_pool] * np.log(2))}.** Player bootstrap of the choice (500 resamples, seed 0): "
          f"95% of picks between half-lives of {tau_label(np.percentile(hl, 2.5))} and {tau_label(np.percentile(hl, 97.5))} "
          f"(the grid is coarse, so this is an interval of grid points).", "",
          "Validation log-loss gain over B2 by τ (negative = better), pooled and per validation month:", "",
          prof.to_markdown(index=False, floatfmt="+.5f"), "",
          "## Per origin", "", pd.DataFrame(per_origin).to_markdown(index=False, floatfmt="+.5f"), "",
          "## Test-month log-loss gain over B2 (95% player-bootstrap intervals)", "",
          gains.to_markdown(index=False, floatfmt=".5f"), "",
          f"B2 here is refitted with the same fitter (Newton/IRLS, no regularisation) so that the comparison isolates the "
          f"form term; its predictions differ from the stored B2's by {b2_gap:.1e} on average.", "", stamp(SEED)]
    out = "\n".join(L)
    with open(os.path.join(ROOT, "draft", "form_kernel.md"), "w") as f:
        f.write(out + "\n")
    prof.to_csv(os.path.join(ROOT, "draft", "form_kernel_profile.csv"), index=False)

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = TAU_GRID_S * np.log(2) / 60
    ax.fill_between(x, lo_c * 1e4, hi_c * 1e4, color="tab:blue", alpha=0.2, label="95% player bootstrap")
    ax.plot(x, pooled_curve * 1e4, "o-", color="tab:blue", label="pooled over the 7 validation months")
    for i in range(len(origins)):
        ax.plot(x, val_curves[i] * 1e4, "-", color="gray", alpha=0.35, lw=0.8)
    ax.axhline(0, color="k", lw=0.7)
    ax.set_xscale("log")
    ticks = [1, 10, 60, 600, 1440, 10080, 40320]
    ax.set_xticks(ticks)
    ax.set_xticklabels(["1 min", "10 min", "1 h", "10 h", "1 d", "1 wk", "4 wk"])
    ax.set_xlabel("Half-life of the form term (τ·ln 2)")
    ax.set_ylabel("Validation log-loss minus B2 (×10⁻⁴ nats/game)")
    ax.set_title("Profile of the form half-life: lower is better (grey: each validation month)", fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "draft", "form_kernel_profile.png"), dpi=150)
    print(out)


if __name__ == "__main__":
    main()
