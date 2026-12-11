"""Batch 4(c), refinement: a finer grid for the FAST half-life (tau 5-60 min), with the slow tau on {1, 2, 4} days.
Same protocol as scripts/form_kernel2.py: fit on training months, score validation months, pool over the 7 origins,
player bootstrap of the chosen pair (500, seed 0). Test months are not used. EXPLORATORY.
PREREG.md is NOT changed by this; it froze tau_fast = 30 min from the coarse grid.

Usage: .venv/bin/python -m scripts.form_kernel_fine
"""
import os

import numpy as np
import pandas as pd

from scripts.form_kernel import POOLS, build, fit_predict
from src.bootstrap import _codes
from src.data import ROOT, STUDY_MONTHS
from src.form import logloss, tau_label
from src.provenance import stamp

SEED = 0
FAST = [m * 60.0 for m in (5, 7.5, 10, 15, 20, 25, 30, 40, 50, 60)]
SLOW = [d * 86400.0 for d in (1, 2, 4)]


def main():
    rows, F = build(FAST + SLOW)
    month = rows["month"].values
    y = rows["score"].values
    valid_all = np.isin(month, STUDY_MONTHS[1:-1])
    codes_all, uniq = _codes(rows["player"].values[valid_all])
    code_of_row = np.full(len(rows), -1)
    code_of_row[valid_all] = codes_all
    sums = np.zeros((len(uniq), len(FAST), len(SLOW)))
    for t_i, test_m in enumerate(STUDY_MONTHS[2:]):
        train = np.isin(month, STUDY_MONTHS[:t_i + 1])
        valid = month == STUDY_MONTHS[t_i + 1]
        pv0, _ = fit_predict(rows, F, [], train, valid)
        base = logloss(y[valid], pv0[valid])
        c = code_of_row[valid]
        for a in range(len(FAST)):
            for b in range(len(SLOW)):
                pv, _ = fit_predict(rows, F, [a, len(FAST) + b], train, valid)
                sums[:, a, b] += np.bincount(c, logloss(y[valid], pv[valid]) - base, len(uniq))
        print(test_m, flush=True)
    cnt = np.bincount(codes_all, minlength=len(uniq)).astype(float)
    pooled = sums.sum(0) / cnt.sum()
    a0, b0 = np.unravel_index(np.argmin(pooled), pooled.shape)
    rng = np.random.default_rng(SEED)
    picks = []
    for _ in range(500):
        w = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))
        m = np.tensordot(w, sums, 1) / (w @ cnt)
        picks.append(np.unravel_index(np.argmin(m), m.shape))
    picks = np.array(picks)
    fhl = np.array(FAST)[picks[:, 0]] * np.log(2)
    grid = pd.DataFrame(pooled * 1e4, index=[f"fast half-life {tau_label(t * np.log(2))}" for t in FAST],
                        columns=[f"slow τ {tau_label(t)}" for t in SLOW])
    share = pd.Series(fhl).map(tau_label).value_counts(normalize=True)
    L = ["# Finer grid for the fast half-life (batch 4c refinement, EXPLORATORY)", "",
         f"**Chosen on the pooled validation months: fast τ = {tau_label(FAST[a0])} (half-life {tau_label(FAST[a0] * np.log(2))}), "
         f"slow τ = {tau_label(SLOW[b0])}.** Player bootstrap (500, seed 0): fast half-life {tau_label(np.percentile(fhl, 2.5))} "
         f"to {tau_label(np.percentile(fhl, 97.5))}. Picks: " + ", ".join(f"{k} {v:.0%}" for k, v in share.items()) + ".", "",
         "PREREG.md is unchanged (it froze τ_fast = 30 min from the coarse grid); changing it is Aaryaman's call before approval.", "",
         "## Pooled validation log-loss minus B2 (×10⁻⁴ nats per game)", "", grid.to_markdown(floatfmt="+.3f"), "", stamp(SEED)]
    out = "\n".join(L)
    with open(os.path.join(ROOT, "draft", "form_kernel_fine.md"), "w") as f:
        f.write(out + "\n")
    print(out)


if __name__ == "__main__":
    main()
