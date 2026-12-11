"""Batch 4(c), continued: the two-kernel model's pooled profile, and a bootstrap interval for the FAST half-life.

For every origin and every (fast tau <= 2 h, slow tau >= 4 h) pair: fit on the training months, score the validation
month. Per-player sums of (log-loss minus B2's) are pooled over the 7 validation months; the pair with the lowest
pooled validation log-loss is the estimate, and 500 player-bootstrap resamples of the validation months give the
distribution of the chosen pair (seed 0). Test months are not used here.

Usage: .venv/bin/python -m scripts.form_kernel2   (after scripts.form_kernel)
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.form_kernel import FAST, POOLS, SLOW, build, fit_predict
from src.bootstrap import _codes
from src.data import STUDY_MONTHS, ROOT
from src.form import TAU_GRID_S, logloss, tau_label
from src.provenance import stamp

SEED = 0


def main():
    rows, F = build()
    month = rows["month"].values
    y = rows["score"].values
    jf_list = [list(TAU_GRID_S).index(t) for t in FAST]
    js_list = [list(TAU_GRID_S).index(t) for t in SLOW]
    valid_all = np.isin(month, STUDY_MONTHS[1:-1])
    codes_all, uniq = _codes(rows["player"].values[valid_all])
    code_of_row = np.full(len(rows), -1)
    code_of_row[valid_all] = codes_all
    sums = np.zeros((len(uniq), len(jf_list), len(js_list)))
    wts = {}
    for t_i, test_m in enumerate(STUDY_MONTHS[2:]):
        train = np.isin(month, STUDY_MONTHS[:t_i + 1])
        valid = month == STUDY_MONTHS[t_i + 1]
        pv0, _ = fit_predict(rows, F, [], train, valid)
        base = logloss(y[valid], pv0[valid])
        c = code_of_row[valid]
        for a, jf in enumerate(jf_list):
            for b, js in enumerate(js_list):
                pv, coefs = fit_predict(rows, F, [jf, js], train, valid)
                sums[:, a, b] += np.bincount(c, logloss(y[valid], pv[valid]) - base, len(uniq))
                wts.setdefault((a, b), []).append({p: (coefs[p][-2], coefs[p][-1]) for p in POOLS})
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
    fast_hl = np.array(FAST)[picks[:, 0]] * np.log(2)
    slow_hl = np.array(SLOW)[picks[:, 1]] * np.log(2)
    w_best = pd.DataFrame([{"origin": o, **{f"{p} fast": wts[(a0, b0)][i][p][0] for p in POOLS},
                            **{f"{p} slow": wts[(a0, b0)][i][p][1] for p in POOLS}}
                           for i, o in enumerate(STUDY_MONTHS[2:])])
    grid = pd.DataFrame(pooled * 1e4, index=[f"fast {tau_label(t)}" for t in FAST],
                        columns=[f"slow {tau_label(t)}" for t in SLOW])
    fast_share = pd.Series(fast_hl).map(tau_label).value_counts(normalize=True)
    slow_share = pd.Series(slow_hl).map(tau_label).value_counts(normalize=True)
    L = ["# Two-kernel form model: pooled profile and the fast half-life (batch 4c, EXPLORATORY)", "",
         f"**Chosen on the pooled validation months: fast τ = {tau_label(FAST[a0])} (half-life {tau_label(FAST[a0] * np.log(2))}), "
         f"slow τ = {tau_label(SLOW[b0])} (half-life {tau_label(SLOW[b0] * np.log(2))}).**", "",
         f"Player bootstrap of the chosen pair (500 resamples of the validation months, seed 0): fast half-life between "
         f"{tau_label(np.percentile(fast_hl, 2.5))} and {tau_label(np.percentile(fast_hl, 97.5))} in 95% of resamples; "
         f"slow half-life between {tau_label(np.percentile(slow_hl, 2.5))} and {tau_label(np.percentile(slow_hl, 97.5))}. "
         "These are grid points, so the interval is as coarse as the grid.", "",
         "Share of bootstrap picks, fast half-life: " + ", ".join(f"{k} {v:.0%}" for k, v in fast_share.items()) + ".",
         "Share of bootstrap picks, slow half-life: " + ", ".join(f"{k} {v:.0%}" for k, v in slow_share.items()) + ".", "",
         "## Pooled validation log-loss minus B2 (×10⁻⁴ nats per game; lower is better)", "",
         grid.to_markdown(floatfmt="+.2f"), "",
         "## Fitted weights at the chosen pair (per origin, fitted on that origin's training months)", "",
         "A positive fast weight means recent over-performance predicts more of it (form). A negative slow weight means "
         "over-performance over the last few days predicts *under*-performance: the rating over-reacted and is pulled "
         "back (the noise-only replay's signature, `results/audit.md` part 3). Lag would make the slow weight positive.", "",
         w_best.to_markdown(index=False, floatfmt="+.3f"), "", stamp(SEED)]
    out = "\n".join(L)
    with open(os.path.join(ROOT, "draft", "form_kernel2.md"), "w") as f:
        f.write(out + "\n")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    im = ax.imshow(pooled * 1e4, cmap="viridis_r", aspect="auto")
    ax.set_xticks(range(len(SLOW)))
    ax.set_xticklabels([tau_label(t * np.log(2)) for t in SLOW], rotation=40, fontsize=7)
    ax.set_yticks(range(len(FAST)))
    ax.set_yticklabels([tau_label(t * np.log(2)) for t in FAST], fontsize=7)
    ax.set_xlabel("Slow half-life")
    ax.set_ylabel("Fast half-life")
    ax.plot(b0, a0, "r*", ms=14)
    fig.colorbar(im, label="validation log-loss minus B2 (×10⁻⁴)")
    ax.set_title("Two-kernel model: pooled validation profile (red star = chosen)", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "draft", "form_kernel2_grid.png"), dpi=150)
    print(out)


if __name__ == "__main__":
    main()
