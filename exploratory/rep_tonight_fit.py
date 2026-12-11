"""REP tonight (4 Dec) fits for tasks A-D. EXPLORATORY, 2017 dev only.

Pre-specification: results/REP_PROGRESS.md, "Second overnight run" (committed before any fit was run).
Same rows, rolling origins (fit July..m-1 per pool, test m = Aug..Dec 2017) and evaluation as scripts/rep_open_fit.py,
baseline F2 ("p_F2all") as a fixed offset. Gains x10^-4 nats per player-game, two-way player x opponent intervals.
Elo translation: mean absolute shift of the forecast caused by the step, in expected-score points, x 7 rating points.

Usage: python -m scripts.rep_tonight_fit A|B|C|D
"""
import os
import sys
import time

import numpy as np
import pandas as pd

from exploratory.opp_common import fmt, twoway_draws
from exploratory.rep_fitlib import POOLS, rolling_fit
from exploratory.rep_open_fit import BLOCKS_PRE, CONTROLS, FIT_FROM, TESTS, player_view
from src.form import logloss

WT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REP = os.path.join(WT, "data", "rep")
assert TESTS == ["2017-08", "2017-09", "2017-10", "2017-11", "2017-12"] and FIT_FROM == "2017-07"
OPEN = BLOCKS_PRE[len(CONTROLS):]  # C1..C4, pre-game
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f} s]", *a, flush=True)


def fit(d, blocks):
    preds, coefs = rolling_fit(d, blocks, TESTS, FIT_FROM, base_cols=("p_F2all",))
    return preds["p_F2all"], coefs[coefs["base"] == "p_F2all"]


def steps_table(d, P, steps, n_boot=1000, by=True):
    """steps: list of (label, j0, j1): gain of model j1 over model j0 (0 = F2)."""
    te = d["month"].isin(TESTS).values
    y = d["y"].values[te]
    L = {}
    for _, j0, j1 in steps:
        for j in (j0, j1):
            if j not in L:
                L[j] = logloss(y, P[j][te])
    V = np.column_stack([L[j1] - L[j0] for _, j0, j1 in steps])
    sh = np.column_stack([np.abs(P[j1][te] - P[j0][te]) for _, j0, j1 in steps])
    pl, op = d["player"].values[te], d["opponent"].values[te]
    dr = twoway_draws(pl, op, V, n_boot=n_boot, seed=0)
    rows = [{"step": s[0], "gain ×10⁻⁴ [95% two-way]": fmt(V[:, k].mean(), dr[:, k]),
             "mean forecast shift (exp.-score pts)": f"{100 * sh[:, k].mean():.2f}",
             "≈ rating pts": f"{700 * sh[:, k].mean():.1f}"} for k, s in enumerate(steps)]
    out = [pd.DataFrame(rows)]
    if by:
        per = []
        for kind, keyv, vals in (("month", d["month"].values[te], TESTS), ("pool", d["pool"].values[te], POOLS)):
            for v in vals:
                s = keyv == v
                ds = twoway_draws(pl[s], op[s], V[s], n_boot=200, seed=0)
                per.append({"by": kind, "value": v, "rows": f"{s.sum():,}",
                            **{st[0]: fmt(V[s, k].mean(), ds[:, k]) for k, st in enumerate(steps)}})
        out.append(pd.DataFrame(per))
    return out, V, te


def subgroup_table(d, V, te, steps, masks, n_boot=300, extra=None):
    pl, op = d["player"].values[te], d["opponent"].values[te]
    rows = []
    for lab, m in masks:
        ds = twoway_draws(pl[m], op[m], V[m], n_boot=n_boot, seed=0)
        r = {"rows": lab, "n": f"{m.sum():,}"}
        if extra is not None:
            r.update(extra(m))
        r.update({s[0]: fmt(V[m, k].mean(), ds[:, k]) for k, s in enumerate(steps)})
        rows.append(r)
    return pd.DataFrame(rows)


def coef_summary(coefs, cols):
    c = coefs[coefs["model"] == coefs["model"].iloc[-1]] if len(coefs) else coefs
    return c.groupby("pool")[cols].mean().round(4)


def open_steps(j0):
    """C1..C4 one by one and together, when the controls end at model j0."""
    return [("C1 population", j0, j0 + 1), ("C2 familiarity", j0 + 1, j0 + 2), ("C3 personal", j0 + 2, j0 + 3),
            ("C4 matchup", j0 + 3, j0 + 4), ("C1–C4 together", j0, j0 + 4)]


def choice_view(d):
    G = pd.read_parquet(os.path.join(REP, "choice_games_full.parquet"))
    n0 = len(d)
    d = d.merge(G, on="game_id", how="left", validate="many_to_one")
    assert len(d) == n0 and d["b_e1W"].notna().all()
    w = d["is_white"].values.astype(bool)
    s = np.where(w, 1.0, -1.0)
    d["wc_pop"] = s * d["b_e1W"].values
    d["wc_pers"] = s * d["b_rhoW"].values
    d["bc_pop"] = s * d["b_e2W"].values
    d["bc_pers"] = -s * d["b_rhoB"].values
    for nm in ("ent", "main", "off", "stab", "hasstab"):
        a, b = d[f"c_{nm}W"].values, d[f"c_{nm}B"].values
        d[f"own_{nm}"], d[f"opp_{nm}"] = np.where(w, a, b), np.where(w, b, a)
    d["own_s28a"], d["opp_s28a"] = np.where(w, d["d_s28W"], d["d_s28B"]), np.where(w, d["d_s28B"], d["d_s28W"])
    return d


def write(name, title, parts):
    fn = os.path.join(WT, "results", f"rep_tonight_{name}_tables.md")
    open(fn, "w").write(f"# {title} (EXPLORATORY, 2017 dev)\n\nTest months {TESTS[0]} to {TESTS[-1]}, terms fitted "
                        f"per pool on {FIT_FROM}..m−1, baseline F2 as a fixed offset. Gains ×10⁻⁴ nats per player-game "
                        "(negative = better), two-way player × opponent 95% intervals (1,000 resamples pooled; 200 per "
                        "month/pool; 300 per subgroup). Elo translation = mean |forecast shift| in expected-score points "
                        "× 7. Script `scripts/rep_tonight_fit.py`; pre-specification in `results/REP_PROGRESS.md`.\n\n"
                        + "\n".join(parts) + "\n")
    log("wrote", fn)


def md(df, index=False):
    return df.to_markdown(index=index) + "\n"


# ----------------------------------------------------------------------------------------------------------- A
def task_A():
    d = player_view()
    te = d["month"].isin(TESTS).values
    jul = (d["month"].values == FIT_FROM)
    elo = d["elo"].values.astype(float)
    assert np.isfinite(elo).all()
    fixed = np.digitize(elo, [1500, 1900])  # 0 beginner <1500, 1 intermediate 1500-1899, 2 advanced >=1900
    q1, q2 = np.percentile(elo[jul], [100 / 3, 200 / 3])
    terc = np.digitize(elo, [q1, q2])
    log(f"July terciles of the player's rating: {q1:.0f}, {q2:.0f}")
    P, coefs = fit(d, BLOCKS_PRE)
    steps = open_steps(len(CONTROLS))
    (tab, per), V, te = steps_table(d, P, steps)
    log("pooled\n" + tab.to_string())
    npv, rd = d["n_prev_pool"].values[te], d["rd"].values[te]

    def ctx(m):
        return {"share < 30 earlier games": f"{(npv[m] < 30).mean():.1%}", "median RD": f"{np.nanmedian(rd[m]):.0f}"}

    names = ["beginner (< 1500)", "intermediate (1500–1899)", "advanced (≥ 1900)"]
    A1 = subgroup_table(d, V, te, steps, [(names[b], fixed[te] == b) for b in range(3)], extra=ctx)
    tn = [f"lower third (< {q1:.0f})", f"middle third ({q1:.0f}–{q2 - 1:.0f})", f"upper third (≥ {q2:.0f})"]
    A2 = subgroup_table(d, V, te, steps, [(tn[b], terc[te] == b) for b in range(3)], extra=ctx)
    # by bucket x pool, for C1-C4 together (descriptive)
    pv = d["pool"].values[te]
    A1p = subgroup_table(d, V[:, -1:], te, steps[-1:], [(f"{names[b]}, {p}", (fixed[te] == b) & (pv == p))
                                                        for b in range(3) for p in POOLS])
    log("A1\n" + A1.to_string() + "\nA2\n" + A2.to_string())
    # A3: separate fits per pool x bucket
    P3 = [np.full(len(d), np.nan) for _ in range(len(BLOCKS_PRE) + 1)]
    co3 = []
    for b in range(3):
        sb = fixed == b
        sub = d[sb].reset_index(drop=True)
        Pb, cb = fit(sub, BLOCKS_PRE)
        for j in range(len(P3)):
            P3[j][sb] = Pb[j]
        co3.append(cb.assign(bucket=names[b]))
        log(f"A3 bucket {b} fitted")
    (tab3,), V3, _ = steps_table(d, P3, steps, by=False)
    A3 = subgroup_table(d, V3, te, steps, [(names[b], fixed[te] == b) for b in range(3)])
    co3 = pd.concat(co3)
    wcols = ["c1_pre", "own_fam_pre", "opp_fam_pre", "own_oob_pre", "opp_oob_pre", "own_res_pre", "opp_res_pre"]
    cw = co3[co3["model"] == BLOCKS_PRE[-1][0]].groupby(["bucket", "pool"])[wcols].mean().round(3)
    log("A3\n" + A3.to_string())
    write("A", "A. Opening effect by rating level", [
        "Bucket = the row player's own pre-game rating. Model as on 3 Dec: controls C0a (experience) and C0b (long-run "
        "residual) first, then C1–C4. C1–C4 together is the gain on top of the controls.\n",
        "## Pooled (reproduces the 3 Dec F2 numbers)\n", md(tab), md(per),
        "## A1 (primary): fixed cut-points, one model for all levels\n", md(A1),
        "C1–C4 together by level and time control:\n", md(A1p),
        f"## A2 (secondary): July terciles of the player's rating ({q1:.0f}, {q2:.0f})\n", md(A2),
        "## A3 (secondary): separate fits per time control × level (A1 cut-points)\n",
        "Pooled over levels:\n", md(tab3), "By level:\n", md(A3),
        "Weights of the last model (mean over origins), per level and pool:\n", cw.to_markdown() + "\n"])


# ----------------------------------------------------------------------------------------------------------- B
WCH = ("White's choice: expected first move (population effect, White's own residual in it)", ["wc_pop", "wc_pers"])
BCH = ("Black's choice: expected reply to it (population effect, Black's own residual in it)", ["bc_pop", "bc_pers"])


def task_B():
    d = choice_view(player_view())
    te = d["month"].isin(TESTS).values
    log(f"expected first move: top-1 {d.loc[te, 'b_pw_top_hit'].mean():.3f}, mean log P {d.loc[te, 'b_pw_logp'].mean():.3f}")
    nc = len(CONTROLS)
    parts = []
    wcol = d["is_white"].values[te].astype(bool)
    masks = [("player has White (player chose the first move)", wcol), ("player has Black (player chose the reply)", ~wcol)]
    pv = d["pool"].values[te]
    masks_pc = [(f"{p}, player {'White' if c else 'Black'}", (pv == p) & (wcol == c)) for p in POOLS for c in (True, False)]
    for lab, blocks, steps in (
            ("B1 (primary): controls → White's choice → Black's choice", CONTROLS + [WCH, BCH],
             [("White's choice", nc, nc + 1), ("Black's choice", nc + 1, nc + 2), ("both together", nc, nc + 2)]),
            ("B2: controls → Black's choice → White's choice", CONTROLS + [BCH, WCH],
             [("Black's choice", nc, nc + 1), ("White's choice", nc + 1, nc + 2), ("both together", nc, nc + 2)]),
            ("B3: controls → family C1–C4 → White's choice → Black's choice", BLOCKS_PRE + [WCH, BCH],
             [("family C1–C4", nc, nc + 4), ("White's choice, after C1–C4", nc + 4, nc + 5),
              ("Black's choice, after C1–C4", nc + 5, nc + 6), ("both, after C1–C4", nc + 4, nc + 6)])):
        P, co = fit(d, blocks)
        (tab, per), V, _ = steps_table(d, P, steps)
        sub = subgroup_table(d, V, te, steps, masks)
        subp = subgroup_table(d, V, te, steps, masks_pc)
        cw = co[co["model"] == blocks[-1][0]].groupby("pool")[["wc_pop", "wc_pers", "bc_pop", "bc_pers"]].mean().round(3)
        log(lab + "\n" + tab.to_string() + "\n" + sub.to_string())
        parts += [f"## {lab}\n", md(tab), md(per), "Split by the row player's colour:\n", md(sub),
                  "By time control and colour:\n", md(subp),
                  "Weights (mean over origins; per unit of each feature):\n", cw.to_markdown() + "\n"]
    write("B", "B. Who chooses the opening: White's first move vs Black's reply", [
        f"Expected first move from White's own earlier White games: top-1 correct in {d.loc[te, 'b_pw_top_hit'].mean():.1%} "
        f"of test rows; mean log-probability of the actual first move {d.loc[te, 'b_pw_logp'].mean():.2f}.\n"] + parts)


# ----------------------------------------------------------------------------------------------------------- C
REPF = ["own_ent", "opp_ent", "own_main", "opp_main", "own_off", "opp_off", "own_stab", "opp_stab",
        "own_hasstab", "opp_hasstab"]
REPB = ("Repertoire shape: entropy, main-line share, expected off-book, stability (player, opponent)", REPF)


def task_C():
    d = choice_view(player_view())
    te = d["month"].isin(TESTS).values
    w = d["is_white"].values.astype(float)
    for c in REPF:  # the value when the player has that colour, 0 otherwise (missing stability stays missing)
        d[c + "_asW"] = np.where(w == 1, d[c].values, 0.0)
        d[c + "_asB"] = np.where(w == 0, d[c].values, 0.0)
    REPC = ("Repertoire shape, weights separate for White and Black", [c + s for c in REPF for s in ("_asW", "_asB")])
    desc = d.loc[te, REPF].describe().T[["mean", "std", "min", "50%", "max"]].round(3)
    nc = len(CONTROLS)
    parts = ["Feature summary on test rows (stability is missing when either 30-day window has < 5 games):\n",
             desc.to_markdown() + "\n"]
    wcol = d["is_white"].values[te].astype(bool)
    for lab, blocks, steps, split in (
            ("C1: on top of F2 directly", [REPB], [("repertoire shape", 0, 1)], False),
            ("C2 (primary): on top of F2 + controls (experience, long-run residual)", CONTROLS + [REPB],
             [("repertoire shape", nc, nc + 1)], True),
            ("C3: on top of F2 + controls + family C1–C4", BLOCKS_PRE + [REPB],
             [("family C1–C4", nc, nc + 4), ("repertoire shape, after C1–C4", nc + 4, nc + 5)], True),
            ("C4 (secondary): weights separate for White and Black, on top of F2 + controls", CONTROLS + [REPC],
             [("repertoire shape (colour-specific weights)", nc, nc + 1)], True)):
        P, co = fit(d, blocks)
        (tab, per), V, _ = steps_table(d, P, steps)
        parts += [f"## {lab}\n", md(tab), md(per)]
        if split:
            sub = subgroup_table(d, V, te, steps, [("player has White", wcol), ("player has Black", ~wcol)])
            parts += ["Split by the row player's colour:\n", md(sub)]
        cols = blocks[-1][1]
        cw = co[co["model"] == blocks[-1][0]].groupby("pool")[cols].mean().round(3)
        parts += ["Weights (mean over origins; per unit):\n", cw.T.to_markdown() + "\n"]
        log(lab + "\n" + tab.to_string())
    write("C", "C. Modelling the repertoire", parts)


# ----------------------------------------------------------------------------------------------------------- D
def task_D():
    d = choice_view(player_view())
    te = d["month"].isin(TESTS).values
    CE = os.path.join(os.environ.get("ML4TS_DATA_ROOT", os.path.join(WT, "data")), "overnight", "ceil")
    keys = pd.read_parquet(os.path.join(CE, "features.parquet"), columns=["player", "game_id"])
    ex = pd.read_parquet(os.path.join(CE, "features_extra.parquet"), columns=["s28d", "mean_r", "n_fin"])
    assert len(keys) == len(ex)
    ex = pd.concat([keys, ex], axis=1)
    n0 = len(d)
    d = d.merge(ex, on=["player", "game_id"], how="left", validate="one_to_one")
    assert len(d) == n0
    log(f"ceiling long-memory features found for {d['n_fin'].notna().mean():.2%} of rows")
    d["log_nfin"] = np.log1p(d["n_fin"].values)
    d["own_logrd"] = np.log(d["rd"].values)
    S1 = ("D1 slow block: own 28-day state, mean surprise to date, log(1 + finished games) (ceiling run, per pool)",
          ["s28d", "mean_r", "log_nfin"])
    S2 = ("D2 slow block: D1 + 28-day all-pool states, player and opponent", S1[1] + ["own_s28a", "opp_s28a"])
    S3 = ("D3 slow block: D2 + own log pre-game RD", S2[1] + ["own_logrd"])
    parts = []
    summ = []
    nc = len(CONTROLS)
    for lab, slow in (("D0: no slow block (reproduction of 3 Dec)", None), ("D1", S1), ("D2", S2), ("D3", S3)):
        if slow is None:
            blocks = BLOCKS_PRE
            steps = [("controls C0a + C0b", 0, nc), ("C1–C4 together", nc, nc + 4)]
        else:
            blocks = [slow] + BLOCKS_PRE
            steps = [("slow block", 0, 1), ("controls C0a + C0b, after it", 1, 1 + nc),
                     ("C1–C4 together, after both", 1 + nc, 1 + nc + 4)] + \
                    [(n, j0 + 1, j1 + 1) for n, j0, j1 in open_steps(nc)[:4]]
        P, co = fit(d, blocks)
        (tab, per), V, _ = steps_table(d, P, steps)
        parts += [f"## {lab if slow is None else slow[0]}\n", md(tab), md(per)]
        if slow is not None:
            cw = co[co["model"] == blocks[-1][0]].groupby("pool")[slow[1]].mean().round(4)
            parts += ["Weights of the slow block in the last model (mean over origins):\n", cw.to_markdown() + "\n"]
        summ.append({"variant": lab if slow is None else slow[0].split(":")[0], **{r["step"]: r["gain ×10⁻⁴ [95% two-way]"]
                                                                                   for _, r in tab.iterrows()}})
        log(lab + "\n" + tab.to_string())
    write("D", "D. Slow-state baseline first, then openings", ["## Summary\n", md(pd.DataFrame(summ))] + parts)


if __name__ == "__main__":
    {"A": task_A, "B": task_B, "C": task_C, "D": task_D}[sys.argv[1]]()
    log("done")
