"""CEIL: does the slow state's weight depend on how settled the rating is? EXPLORATORY (2017 dev).

F2 (logit = a + b d/400 + c white + w_fast fast + w_slow slow) fitted separately within fifths of the player's own
pre-game RD (leak-fixed replay), per pool, on April-November 2017 (the December origin's fit months). Also within
fifths of games played so far. Prints and writes results/ceiling_rdweight.md.

Usage: python -m scripts.ceiling_rdweight
"""
import os

import numpy as np
import pandas as pd

from exploratory.ceiling_features import OUT, POOLS, WT
from src.form import fit_logit
from src.provenance import stamp


def main():
    df = pd.read_parquet(os.path.join(OUT, "features.parquet"),
                         columns=["month", "pool_name", "y", "d", "white", "rd", "n_prev", "fast", "slow"])
    df = df[df["month"] <= "2017-11"]
    out = []
    for by, lab in (("rd", "own RD"), ("n_prev", "games so far in the pool")):
        for pl in POOLS:
            s = df[df["pool_name"] == pl]
            q = pd.qcut(s[by].rank(method="first"), 5, labels=False)
            for k in range(5):
                t = s[q.values == k]
                X = t[["d", "white", "fast", "slow"]].to_numpy(float)
                b = fit_logit(X, t["y"].to_numpy(float))
                out.append({"split by": lab, "pool": pl, "fifth": k + 1,
                            "range": f"{t[by].min():.0f}–{t[by].max():.0f}", "rows": f"{len(t):,}",
                            "w_fast": b[3], "w_slow": b[4]})
    o = pd.DataFrame(out)
    txt = ["# Slow and fast state weights by how settled the rating is (EXPLORATORY (2017 dev): fit on April–November 2017)", "",
           "F2 refitted within fifths of the player's own pre-game RD, and within fifths of games played so far, per pool. "
           "Positive w_slow = the rating lags (recent over-performance continues); negative = the rating over-reacted.", "",
           o.to_markdown(index=False, floatfmt="+.3f"), "", stamp(0)]
    with open(os.path.join(WT, "results", "ceiling_rdweight.md"), "w") as fh:
        fh.write("\n".join(txt) + "\n")
    print("\n".join(txt))


if __name__ == "__main__":
    main()
