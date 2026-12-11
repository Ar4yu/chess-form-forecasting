"""C4: the finished-games-only state. EXPLORATORY, June-December 2017. Nothing is dropped; every game is scored.

The state used so far adds a game's surprise as soon as the NEXT game starts, even if (by the clock estimate) the
earlier game had not ended yet (1.07% of rows; mostly an opponent who left and lost on time). Here a game's surprise
enters the state only once the game has ended:

    state_t(tau) = sum over the player's earlier games k in the pool WITH end_k <= t of r_k * exp(-(t - t_k) / tau)

(end_k = start_k + clock time both sides used; decay is still measured from the game's start, as before). Time
forfeits and resignations stay ordinary results. Computed as the old state minus the still-running games' terms,
looking back up to MAX_LAG earlier games; checked against a brute-force double loop on 300 random player-pools.

Then B2, the slow-state model and the two-state filter are fitted both ways with tau frozen at 30 min and 2 days
(as in PREREG / scripts.final_test), on the rolling origins (fit on all months before the test month), and scored on
ALL test rows.

Usage: .venv/bin/python -m scripts.finished_state
"""
import json
import os

import numpy as np
import pandas as pd

from src.bootstrap import player_bootstrap
from src.data import ROOT
from src.form import fit_logit, form_features, logloss, predict_logit
from src.provenance import stamp

SEED = 0
MAX_LAG = 60
POOLS = ["Blitz", "Bullet", "Classical"]


def finished_only(F_old, grp, ts, end, r, taus):
    """Remove from the old state every earlier game that was still running at this start."""
    F = F_old.astype(np.float64).copy()
    n = len(ts)
    changed = np.zeros(n, bool)
    last_lag_hits = 0
    for lag in range(1, MAX_LAG + 1):
        i = np.arange(lag, n)
        j = i - lag
        m = (grp[i] == grp[j]) & (end[j] > ts[i])
        last_lag_hits = int(m.sum())
        if last_lag_hits == 0:
            continue
        ii, jj = i[m], j[m]
        F[ii] -= r[jj][:, None] * np.exp(-np.outer(ts[ii] - ts[jj], 1.0 / np.asarray(taus)))
        changed[ii] = True
    return F, changed, last_lag_hits


def brute(ts, end, r, taus):
    out = np.zeros((len(ts), len(taus)))
    for a in range(len(ts)):
        for b in range(a):
            if end[b] <= ts[a]:
                out[a] += r[b] * np.exp(-(ts[a] - ts[b]) / np.asarray(taus))
    return out


def main():
    frozen = json.load(open(os.path.join(ROOT, "results", "prereg_frozen.json")))
    taus = [frozen["tau_fast_s"], frozen["tau_slow_s"]]
    rows = pd.read_parquet(os.path.join(ROOT, "data", "rows_cohort.parquet"),
                           columns=["player", "game_id", "ts", "month", "pool", "is_white", "score", "diff", "termination"])
    ex = pd.read_parquet(os.path.join(ROOT, "data", "rows_extra.parquet"), columns=["player", "game_id", "duration_s"])
    rows = rows.merge(ex, on=["player", "game_id"], how="left")
    rows = rows[rows["pool"].isin(POOLS)].sort_values(["player", "pool", "ts", "game_id"]).reset_index(drop=True)
    y = rows["score"].values.astype(float)
    X2 = np.column_stack([rows["diff"].values / 400.0, rows["is_white"].values.astype(float)])
    r = np.zeros(len(rows))
    for pool in POOLS:
        sel = rows["pool"].values == pool
        r[sel] = y[sel] - predict_logit(np.array(frozen["april_b2"][pool]), X2[sel])
    grp = pd.factorize(rows["player"] + "|" + rows["pool"])[0]
    pos = rows.groupby(grp).cumcount().values
    ts = rows["ts"].values.astype("datetime64[s]").astype(np.int64).astype(float)
    end = ts + rows["duration_s"].fillna(0).values
    F_old = form_features(grp, pos, ts, r, taus).astype(np.float64)
    F_new, changed, last_hits = finished_only(F_old, grp, ts, end, r, taus)

    # brute-force check on 300 random player-pools
    rng = np.random.default_rng(SEED)
    worst, n_checked = 0.0, 0
    for g in rng.choice(grp.max() + 1, 300, replace=False):
        idx = np.flatnonzero(grp == g)[:400]
        worst = max(worst, float(np.abs(brute(ts[idx], end[idx], r[idx], taus) - F_new[idx]).max()))
        n_checked += len(idx)

    months = sorted(rows["month"].unique())
    month = rows["month"].values
    preds = {k: np.full(len(rows), np.nan) for k in ("B2", "slow_old", "two_old", "slow_new", "two_new")}
    wts = []
    for t in range(2, len(months)):
        is_tr, is_te = np.isin(month, months[:t]), month == months[t]
        for pool in POOLS:
            sel = rows["pool"].values == pool
            tr, te = sel & is_tr, sel & is_te
            designs = {"B2": X2, "slow_old": np.column_stack([X2, F_old[:, 1]]), "two_old": np.column_stack([X2, F_old]),
                       "slow_new": np.column_stack([X2, F_new[:, 1]]), "two_new": np.column_stack([X2, F_new])}
            for name, Xm in designs.items():
                b = fit_logit(Xm[tr], y[tr])
                preds[name][te] = predict_logit(b, Xm[te])
                if name in ("two_old", "two_new"):
                    wts.append({"origin": months[t], "pool": pool, "state": name[4:], "fast weight": b[3], "slow weight": b[4]})
    te = ~np.isnan(preds["B2"])
    d = rows[te].copy()
    ll = {k: logloss(y[te], v[te]) for k, v in preds.items()}
    ch = changed[te]
    cols = np.column_stack([ll["two_old"] - ll["B2"], ll["two_new"] - ll["B2"], ll["two_new"] - ll["two_old"],
                            ll["two_old"] - ll["slow_old"], ll["two_new"] - ll["slow_new"]])
    names = ["F2 (old state) − B2", "F2 (finished-only) − B2", "finished-only − old",
             "fast vs slow, old state (PREREG H1 quantity)", "fast vs slow, finished-only"]

    def table(mask):
        out = []
        groups = [(o, (d["month"].values == o) & mask) for o in months[2:]] + [("pooled", mask)]
        for label, m in groups:
            pt, lo, hi = player_bootstrap(d["player"].values[m], cols[m], seed=SEED)
            out.append({"test month": label, "rows": f"{m.sum():,}",
                        **{names[i]: f"{pt[i] * 1e4:+.2f} [{lo[i] * 1e4:+.2f}, {hi[i] * 1e4:+.2f}]" for i in range(5)}})
        return pd.DataFrame(out)

    w = pd.DataFrame(wts)
    wp = w.groupby(["pool", "state"])[["fast weight", "slow weight"]].mean().reset_index()
    term = rows["termination"].values
    L = ["# C4: the finished-games-only state (EXPLORATORY: June–December 2017)", "",
         "A game's surprise now enters the state only once the game has ended (estimated end = start + clock time used). "
         "**No game is dropped and every test game is scored.** Time forfeits and resignations are ordinary results "
         f"({(term == 'Time forfeit').mean():.1%} of rows end by time forfeit). τ frozen at 30 minutes and 2 days; models "
         "fitted on all months before each test month.", "",
         "## How many rows change", "",
         f"- rows (all months): {len(rows):,}; rows whose state changes: **{changed.sum():,} ({changed.mean():.2%})**",
         f"- test rows (June–December): {te.sum():,}; changed: {ch.sum():,} ({ch.mean():.2%})",
         f"- still-running games found at the largest look-back checked ({MAX_LAG} games back): {last_hits} (0 means the look-back was long enough)",
         f"- brute-force check (double loop over {n_checked:,} rows of 300 random player-pools): largest absolute difference {worst:.1e}",
         f"- on changed test rows, mean absolute change in the fast state {np.abs(F_new[te][ch, 0] - F_old[te][ch, 0]).mean():.3f}, "
         f"in the slow state {np.abs(F_new[te][ch, 1] - F_old[te][ch, 1]).mean():.3f}; "
         f"mean absolute change in F2's forecast on those rows {np.abs(preds['two_new'][te][ch] - preds['two_old'][te][ch]).mean() * 100:.2f} percentage points", "",
         "## Log-loss differences, all test rows (×10⁻⁴ nats per game; negative = the first is better; 95% player-bootstrap intervals)", "",
         table(np.ones(len(d), bool)).to_markdown(index=False), "",
         "## The same, only on the rows whose state changed", "",
         table(ch).iloc[[-1]].to_markdown(index=False), "",
         "## Fitted weights (mean over the 7 origins)", "",
         wp.to_markdown(index=False, floatfmt="+.4f"), "",
         f"Pooled log-loss: " + ", ".join(f"{k} {v.mean():.5f}" for k, v in ll.items()) + ".", "",
         stamp(SEED)]
    out = "\n".join(L)
    with open(os.path.join(ROOT, "results", "finished_state.md"), "w") as fh:
        fh.write(out + "\n")
    print(out)


if __name__ == "__main__":
    main()
