"""REP part C check: brute-force recount of the repertoire state for random cohort games (no look-ahead test).

For 300 random (game, side) pairs, re-reads every history month, takes that player's games that ENDED strictly before
this game STARTED, and recounts N_all, R_all, N_c, n_c[f], a_c[f]. They must equal the bucketed fast build exactly
(up to float rounding). Writes results/rep_open_check_<mode>.txt.

Usage: REP_C_MODE=early python -m scripts.rep_open_check
"""
import json
import os

import numpy as np
import pandas as pd

from exploratory import rep_openings as O

N = 300


def main():
    rng = np.random.default_rng(1)
    eff = np.array(json.load(open(os.path.join(O.REP, f"open_popeff_{O.MODE}.json")))["eff"])
    KF = len(O.units()["families"])
    lines, bad = [], 0
    for side, col, colour in (("w", "wh", 1), ("b", "bh", 0)):
        M, n, a = O.load_sides(side)
        pick = rng.choice(len(M), N // 2, replace=False)
        Q = O.query_games().drop_duplicates("gid_h").set_index("gid_h")
        sel = M.iloc[pick]
        q = Q.loc[sel["gid_h"].values]
        pids = set(q[col].values)
        H = []
        for m in O.have(O.HIST_MONTHS):
            g = O.read_month(m, ["gid_h", "wh", "bh", "end", "pool", "fam", "r_w"])
            for c2, colr, sg in (("wh", 1, 1.0), ("bh", 0, -1.0)):
                s = g[c2].isin(pids)
                h = g[s]
                H.append(pd.DataFrame({"pid": h[c2].values, "colour": colr, "end": h["end"].values, "fam": h["fam"].values,
                                       "r": sg * h["r_w"].values, "adj": sg * (h["r_w"].values - eff[h["pool"].values, h["fam"].values]),
                                       "gid_h": h["gid_h"].values}))
        H = pd.concat(H).drop_duplicates(["gid_h", "pid"])
        for i, (gid, row) in enumerate(zip(sel["gid_h"].values, pick)):
            pid, t = q.loc[gid, col], q.loc[gid, "ts"]
            h = H[(H["pid"] == pid) & (H["end"] < t)]
            hc = h[h["colour"] == colour]
            n_f = np.bincount(hc["fam"].values.astype(int), minlength=KF)
            a_f = np.bincount(hc["fam"].values.astype(int), weights=hc["adj"].values.astype(float), minlength=KF)
            ok = (len(h) == M["N_all"].values[row] and abs(h["r"].astype(float).sum() - M["R_all"].values[row]) < 1e-3
                  and len(hc) == M["N_c"].values[row] and (n_f == n[row]).all() and np.allclose(a_f, a[row], atol=1e-3))
            bad += not ok
    lines.append(f"mode {O.MODE}: {N} random (game, side) pairs recounted by brute force; mismatches: {bad}")
    print(lines[-1])
    open(os.path.join(O.WT, "results", f"rep_open_check_{O.MODE}.txt"), "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
