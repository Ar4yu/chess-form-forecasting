"""Brute-force check of scripts.rep_choice side vectors (no look-ahead). EXPLORATORY, 2017 dev.

For 300 random (cohort game, side) states, recount from the raw compact history: the side's earlier games with the
same colour that FINISHED before this game started (end < start), per reply unit (counts, aP, aF), family counts at
start - 30 days, and the all-pool 28-day state. Compare with data/rep/choice_sides_full.
Usage: python -m scripts.rep_choice_check  -> results/rep_choice_check.txt
"""
import json
import os

import numpy as np
import pandas as pd

from exploratory import rep_choice as rc
from exploratory import rep_openings as ro

N = 300


def main():
    rng = np.random.default_rng(1)
    V = rc.vocab()
    u_m1 = np.array(V["u_m1"])
    pe = json.load(open(os.path.join(rc.REP, "choice_popeff_full.json")))
    effF, effP = np.array(pe["effF"]), np.array(pe["effP"])
    picks = []
    for side in ("w", "b"):
        for k in range(rc.NB):
            M = pd.read_parquet(os.path.join(rc.SIDES, f"meta_{side}_{k}.parquet"))
            for i in rng.choice(len(M), N // (2 * rc.NB), replace=False):
                picks.append((side, k, int(i), M["gid_h"].values[i], float(M["s28"].values[i])))
    Q = ro.query_games().drop_duplicates("gid_h").set_index("gid_h")
    need = set()
    for side, k, i, g, _ in picks:
        need.add(int(Q.loc[g, "wh" if side == "w" else "bh"]))
    need = np.array(sorted(need), dtype=np.uint64)
    H = []
    for m in ro.have(ro.HIST_MONTHS):
        g = ro.read_month(m, ["gid_h", "wh", "bh", "end", "pool", "fam", "r_w"])
        g["u"] = rc.codes(m, V)
        s = np.isin(g["wh"].values, need) | np.isin(g["bh"].values, need)
        H.append(g[s])
    H = pd.concat(H, ignore_index=True)
    bad, lines = 0, []
    for side, k, i, gid, s28 in picks:
        q = Q.loc[gid]
        pid = q["wh" if side == "w" else "bh"]
        t = int(q["ts"])
        rows = []
        for col, colour, sgn in (("wh", 1, 1.0), ("bh", 0, -1.0)):
            h = H[H[col].values == pid]
            rows.append(pd.DataFrame({"gid_h": h["gid_h"].values, "colour": colour, "end": h["end"].values,
                                      "u": h["u"].values.astype(int), "fam": h["fam"].values.astype(int),
                                      "pool": h["pool"].values.astype(int), "r": sgn * h["r_w"].values.astype(float),
                                      "rw": h["r_w"].values.astype(float), "sgn": sgn}))
        h = pd.concat(rows, ignore_index=True).drop_duplicates("gid_h", keep="first")
        h = h[h["end"].values < t]
        c = h[h["colour"] == (1 if side == "w" else 0)]
        nu = np.bincount(c["u"], minlength=len(V["units"]))
        aP = np.bincount(c["u"], weights=c["sgn"] * (c["rw"] - effP[c["pool"], c["u"]]), minlength=len(nu))
        aF = np.bincount(c["u"], weights=c["sgn"] * (c["rw"] - effF[c["pool"], u_m1[c["u"]]]), minlength=len(nu))
        cl = c[c["end"].values < max(t - rc.LAG_S, 0)]
        nfl = np.bincount(cl["fam"], minlength=len(ro.units()["families"]))
        s28b = float((h["r"] * np.exp(-(t - h["end"].values) / rc.TAU_D)).sum())
        sv = {nm: np.load(os.path.join(rc.SIDES, f"{nm}_{side}_{k}.npy"), mmap_mode="r")[i]
              for nm in ("nu", "aP", "aF", "nfl")}
        ok = ((sv["nu"] == nu).all() and np.allclose(sv["aP"], aP, atol=1e-3) and np.allclose(sv["aF"], aF, atol=1e-3)
              and (sv["nfl"] == nfl).all() and abs(s28 - s28b) < 1e-3 * max(1, abs(s28b)))
        bad += not ok
        if not ok:
            lines.append(f"MISMATCH side {side} bucket {k} row {i}: n {sv['nu'].sum()} vs {nu.sum()}, "
                         f"nfl {sv['nfl'].sum()} vs {nfl.sum()}, s28 {s28:.4f} vs {s28b:.4f}")
    out = [f"rep_choice brute-force check: {len(picks)} random (game, side) states, {bad} mismatches"] + lines
    open(os.path.join(ro.WT, "results", "rep_choice_check.txt"), "w").write("\n".join(out) + "\n")
    print("\n".join(out[:20]))


if __name__ == "__main__":
    main()
