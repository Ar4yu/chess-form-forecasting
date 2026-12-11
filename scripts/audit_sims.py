"""Audit, part 3: why the two simulations disagree, and a noise-only replay on the real schedule.

(1) The B2 null (scripts/key_figure.py) holds every observed rating fixed and redraws only the results.
(2) The known-truth simulation (scripts/simulate_lag.py) lets a Glicko-2 rating respond to simulated results.
(3) New here: a "noise-only replay". Every cohort player keeps their real schedule (pool, opponents, opponent ratings,
    order of games) and their real per-game rating gain, but has a FIXED true strength (their average rating in the
    pool). Results are drawn from that true strength; a simulated rating starts at the true strength and is updated
    after every game with the real gain. Any streak pattern is then pure rating noise: the filter overreacting to luck.

Usage: .venv/bin/python -m scripts.audit_sims
"""
import os

import numpy as np
import pandas as pd

from scripts import simulate_lag
from src.bootstrap import player_bootstrap
from src.data import ROOT, STREAK_CAP, elo_expected
from src.models import PoolLogit, b2_features
from src.provenance import stamp

SEED = 0
N_REP = 5


def sim_gain():
    """Median gain (rating change per unit of score minus expectation) inside the known-truth simulation."""
    df = simulate_lag.simulate(0.0, 0.0, 0.0, seed=0).sort_values(["player", "ts"])
    nxt = df.groupby("player")["elo"].shift(-1)
    x = df["score"] - df["p_elo"]
    ok = nxt.notna() & (x.abs() > 0.2) & (df["day"] >= 30)
    return ((nxt - df["elo"])[ok] / x[ok]).median(), (nxt - df["elo"])[ok].abs().median()


def noise_replay(rows, rng):
    """One replay. Returns simulated score, loss/win streaks and the simulated rating difference, aligned with rows."""
    t = rows
    group = t["grp"].values
    pos = t["pos"].values
    theta = t["theta"].values
    opp = t["opp_elo"].values
    gain = t["gain"].values
    draw = t["draw_rate"].values
    n_groups = group.max() + 1
    rating = np.zeros(n_groups)
    first = pos == 0
    rating[group[first]] = theta[first]
    losses = np.zeros(n_groups, int)
    wins = np.zeros(n_groups, int)
    sim_s = np.zeros(len(t))
    sim_diff = np.zeros(len(t))
    sim_l = np.zeros(len(t), int)
    sim_w = np.zeros(len(t), int)
    order = np.argsort(pos, kind="stable")
    bounds = np.searchsorted(pos[order], np.arange(pos.max() + 2))
    u_all = rng.random(len(t))
    for k in range(pos.max() + 1):
        idx = order[bounds[k]:bounds[k + 1]]
        g = group[idx]
        p_true = elo_expected(theta[idx] - opp[idx])
        d = np.minimum(draw[idx], 2 * np.minimum(p_true, 1 - p_true))
        u = u_all[idx]
        s = np.where(u < p_true - d / 2, 1.0, np.where(u < p_true + d / 2, 0.5, 0.0))
        sim_s[idx], sim_diff[idx] = s, rating[g] - opp[idx]
        sim_l[idx], sim_w[idx] = np.minimum(losses[g], STREAK_CAP), np.minimum(wins[g], STREAK_CAP)
        rating[g] = rating[g] + gain[idx] * (s - elo_expected(rating[g] - opp[idx]))
        losses[g] = np.where(s == 0.0, losses[g] + 1, 0)
        wins[g] = np.where(s == 1.0, wins[g] + 1, 0)
    return sim_s, sim_l, sim_w, sim_diff


def main():
    L = ["## Part 3. The two simulations, and which is the right reference for which claim", ""]
    g_sim, ch_sim = sim_gain()

    rows = pd.read_parquet(os.path.join(ROOT, "data", "rows_cohort.parquet"))
    rows = rows.sort_values(["player", "pool", "ts", "game_id"]).reset_index(drop=True)
    x = rows["score"] - rows["p_elo"]
    k = (rows["rating_change"] / x).where(x.abs() > 0.2)
    rows["grp"] = pd.factorize(rows["player"] + "|" + rows["pool"])[0]
    rows["pos"] = rows.groupby("grp").cumcount()
    med = k.groupby(rows["grp"]).transform("median")
    pool_med = k.groupby(rows["pool"]).transform("median")
    rows["gain"] = k.clip(0, 200).fillna(med).fillna(pool_med).values
    rows["theta"] = rows.groupby("grp")["elo"].transform("mean")
    rows["draw_rate"] = rows.groupby("pool")["score"].transform(lambda s: (s == 0.5).mean())
    est = rows["n_prev_pool"] >= 20
    g_real = k[est].median()

    L += ["**The two numbers.** The B2 null gives a flat curve (±0.0004 after 6 losses). The known-truth simulation with "
          "no lag and no form gives about +0.06 after 6 losses. They answer different questions.", "",
          "1. **The null holds the observed ratings fixed** and redraws only the results, from B2's own probabilities. "
          "A simulated losing streak cannot lower the rating, because the rating column is the real one. So the null "
          "isolates one thing: whether *selecting games by the streak before them* biases the average residual "
          "(the Miller–Sanjurjo effect). It is the right reference for the claim \"the key-figure curve is not an "
          "artefact of conditioning on streaks\". With millions of games that bias is negligible.",
          "2. **The known-truth simulation lets the rating respond.** A player with fixed skill who loses six times by "
          "bad luck sees their rating fall about six gains' worth, so now they are *underrated* and score above the "
          "rating's forecast. A noisy filter overreacts to luck, and the overreaction pushes the post-loss residual "
          "*up*. It is the right reference for the claim \"rating noise alone would make players look better after "
          "losses, not worse\". So the noise explanation predicts the opposite sign to tilt, and a negative real "
          "residual is not rating noise.",
          f"3. **But how big is the noise effect in the real data?** The known-truth simulation's gain is not tuned to "
          f"Lichess: its median rating change per unit of (score − expectation) is {g_sim:.1f} points (median |change| "
          f"{ch_sim:.1f}), against {g_real:.1f} for established real players. So its +0.06 is the right sign but not a "
          "calibrated size. The replay below uses the real schedule and the real gains.", ""]

    # noise-only replay with real schedule and gains; scored on the test months with a B2 refit on the replay's own
    # training months (as in the real pipeline, so the recalibration can absorb what it can)
    rng = np.random.default_rng(SEED)
    curves = {"loss_streak": [], "win_streak": []}
    curves_est = {"loss_streak": [], "win_streak": []}
    keep = None
    for r in range(N_REP):
        s, l, w, d = noise_replay(rows, rng)
        sim = pd.DataFrame({"player": rows["player"], "pool": rows["pool"], "month": rows["month"],
                            "score": s, "diff": d, "is_white": rows["is_white"], "loss_streak": l, "win_streak": w,
                            "est": est.values})
        train = sim[sim["month"] < "2017-06"]
        test = sim[sim["month"] >= "2017-06"].copy()
        model = PoolLogit(b2_features, C=1.0, per_pool=True).fit(train)
        test["resid"] = test["score"] - model.predict(test)
        for col in curves:
            curves[col].append([test.loc[test[col] == k, "resid"].mean() for k in range(STREAK_CAP + 1)])
            e = test[test["est"]]
            curves_est[col].append([e.loc[e[col] == k, "resid"].mean() for k in range(STREAK_CAP + 1)])
        if r == 0:
            keep = test
        print("replay", r, flush=True)
    real = pd.read_csv(os.path.join(ROOT, "results", "key_figure_v1.csv"))
    real = real[real["curve"] == "players 2017"]
    tab = []
    for col, after in (("loss_streak", "losses"), ("win_streak", "wins")):
        a = np.array(curves[col])
        b = np.array(curves_est[col])
        rr = real[real["after"] == after].set_index("k")["mean"]
        for k in range(STREAK_CAP + 1):
            tab.append({"after": after, "k": f"{k}" if k < 6 else "6+", "real data (all rows)": rr.loc[k],
                        "noise-only replay, all rows": a[:, k].mean(), "replay range over 5 runs": f"{a[:, k].min():+.4f} to {a[:, k].max():+.4f}",
                        "noise-only replay, 20+ earlier games": b[:, k].mean()})
    tab = pd.DataFrame(tab)
    L += ["**Noise-only replay on the real schedule** (5 replays, seed 0; B2 refit on the replay's April–May and "
          "scored on June–December, exactly as in the real pipeline):", "",
          tab.to_markdown(index=False, floatfmt="+.4f"), "",
          "Reading: with the real schedule and real gains, pure rating noise pushes the residual after 6+ losses "
          "*up* and after 6+ wins *down*. The real data go the other way on both sides. So the real curve sits "
          "below the noise-only reference after losses and above it after wins; whatever produces it (lag or form) "
          "has to overcome the noise effect, and the gap to the noise reference is a fairer size for it than the gap "
          "to zero.", "",
          "**Which reference for which claim.**", "",
          "| claim | right reference |", "|---|---|",
          "| the streak curve is not created by selecting on streaks | the B2 null (ratings fixed) |",
          "| a negative post-loss residual is not rating noise | the noise-only replay (ratings respond, skill fixed) |",
          "| what rating lag alone looks like | the known-truth simulation with drifting skill, and the BOT curve |", "",
          stamp(SEED)]
    out = "\n".join(L)
    with open(os.path.join(ROOT, "results", "audit_parts", "part3_sims.md"), "w") as f:
        f.write(out + "\n")
    tab.to_csv(os.path.join(ROOT, "results", "noise_replay_curves.csv"), index=False)
    print(out)


if __name__ == "__main__":
    main()
