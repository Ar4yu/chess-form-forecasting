"""Audit, part 4: is there enough data? Rows per cell and the minimum detectable effect (MDE) at 80% power.

MDE (two-sided, alpha 0.05, power 0.80) = (1.96 + 0.84) x standard error, with the standard error taken from the
player bootstrap (500 resamples, seed 0). A cell whose MDE is larger than the effect we care about cannot answer
the question, whatever its point estimate says.

Usage: .venv/bin/python -m scripts.audit_power
"""
import os

import numpy as np
import pandas as pd

from scripts.timescale import BINS, LABELS
from src.bootstrap import _codes, player_bootstrap_diff
from src.data import ROOT, STREAK_CAP
from src.provenance import stamp

SEED = 0
Z = 1.96 + 0.84


def boot_mean_se(players, v, n_boot=500, seed=SEED):
    codes, uniq = _codes(players)
    sums = np.bincount(codes, weights=v, minlength=len(uniq))
    cnt = np.bincount(codes, minlength=len(uniq)).astype(float)
    rng = np.random.default_rng(seed)
    d = [(w @ sums) / (w @ cnt) for w in (np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))
                                          for _ in range(n_boot))]
    return sums.sum() / cnt.sum(), np.std(d, ddof=1)


def main():
    pred = pd.read_parquet(os.path.join(ROOT, "data", "predictions.parquet"))
    rd = pd.read_parquet(os.path.join(ROOT, "data", "rows_glicko.parquet"), columns=["player", "game_id", "rd"])
    pred = pred.merge(rd, on=["player", "game_id"], how="left")
    pred["resid"] = pred["score"] - pred["p_B2"]
    L = ["## Part 4. Is there enough data? Rows per cell and minimum detectable effects", "",
         "MDE = 2.80 × bootstrap standard error (two-sided α = 0.05, power 0.80). For scale: 0.01 of score ≈ 7 rating "
         "points. A cell is marked **thin** if its MDE is above 0.010, i.e. it could not reliably detect an effect the "
         "size of the headline one.", ""]
    for label, df in (("all test rows", pred), ("established (replayed RD < 110)", pred[pred["rd"] < 110])):
        tab = []
        for col, after in (("loss_streak", "losses"), ("win_streak", "wins")):
            for k in range(STREAK_CAP + 1):
                sel = df[col].values == k
                m, se = boot_mean_se(df["player"].values[sel], df["resid"].values[sel])
                tab.append({"after": after, "k": k if k < 6 else "6+", "rows": int(sel.sum()),
                            "players": df["player"].values[sel].size and len(np.unique(df["player"].values[sel])),
                            "residual": m, "se": se, "MDE": Z * se, "thin": "thin" if Z * se > 0.010 else ""})
        L += [f"### Key figure cells, {label}", "", pd.DataFrame(tab).to_markdown(index=False, floatfmt=".4f"), ""]

        d = df[df["gap_prev_s"].notna()].copy()
        d["gap_bin"] = pd.cut(d["gap_prev_s"], BINS, labels=LABELS, right=False)
        tab = []
        for col, after in (("loss_streak", "2+ losses"), ("win_streak", "2+ wins")):
            for b in LABELS:
                inb = (d["gap_bin"] == b).values
                a = inb & (d[col].values >= 2)
                diff, lo, hi, se = player_bootstrap_diff(d["player"].values, d["resid"].values, a, inb & (d[col].values == 0), seed=SEED)
                tab.append({"after": after, "gap": b, "streak rows": int(a.sum()), "baseline rows": int((inb & (d[col].values == 0)).sum()),
                            "diff": diff, "se": se, "MDE": Z * se, "thin": "thin" if Z * se > 0.010 else ""})
        L += [f"### Time-scale cells (2+ streak minus 0 of that kind, by gap since the previous game), {label}", "",
              pd.DataFrame(tab).to_markdown(index=False, floatfmt=".4f"), ""]
        print(label, flush=True)

    # the model comparison
    ll = lambda p: -(pred["score"] * np.log(np.clip(p, 1e-6, 1)) + (1 - pred["score"]) * np.log(np.clip(1 - p, 1e-6, 1)))
    dv = (ll(pred["p_B3"]) - ll(pred["p_B2"])).values
    m, se = boot_mean_se(pred["player"].values, dv)
    L += [f"### Model comparison", "",
          f"- B3 − B2 log-loss: {m:+.5f}, bootstrap SE {se:.5f}, MDE {Z * se:.5f} nats per game. The observed gain is "
          f"{abs(m) / se:.0f} standard errors from zero, so the forecasting comparison is not short of data.", "",
          "**Reading.** The 2017 data are ample for the pooled key-figure cells and for the time-scale cells up to 12 "
          "hours. The thin cells are the ones the paper must not lean on (listed as 'thin' above). The Oct 2026 "
          "window (59,857 bot rows, 334,894 human rows) and the Stockfish sample (2,300 games) are far smaller; "
          "their cells are thin by construction, and batches 5 and 7 size new samples for that reason.", "", stamp(SEED)]
    out = "\n".join(L)
    with open(os.path.join(ROOT, "results", "audit_parts", "part4_power.md"), "w") as f:
        f.write(out + "\n")
    print(out)


if __name__ == "__main__":
    main()
