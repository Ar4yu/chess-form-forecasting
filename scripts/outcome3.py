"""Part B (feedback point 2): a proper win/draw/loss forecast, and whether the form states help it.

Per pool and rolling origin (fit on all months before the test month, score the test month once), four
three-outcome models on the same inputs as the expected-score models:
  OL-B2  ordered logit on rating gap/400 and colour
  OL-F   OL-B2 + the fast and slow form states (tau frozen at 30 min and 2 days, as in PREREG.md)
  MN-B2  multinomial logit on gap/400, colour, |gap|/400 and rating level ((own + opponent rating)/2 - 1500)/400
  MN-F   MN-B2 + the two form states
Scores: multiclass log-loss (nats per game), the ranked probability score (RPS), and, for comparison, the
expected-score log-loss of each model's implied E[score] = P(win) + P(draw)/2, next to the expected-score logistic
models (B2 and B2 + the same two states) fitted on the same rows. Also the observed draw rate by pool and rating level
and the calibration of the predicted draw probability. 95% player-bootstrap intervals (500, seed 0). EXPLORATORY.

Usage: .venv/bin/python -m scripts.outcome3
"""
import os

import numpy as np
import pandas as pd

from scripts.form_kernel import build
from src import outcome3 as o3
from src.bootstrap import player_bootstrap
from src.data import ROOT, STUDY_MONTHS
from src.form import fit_logit, logloss, predict_logit
from src.provenance import stamp

SEED = 0
POOLS = ["Blitz", "Bullet", "Classical"]
TAUS = [1800.0, 172800.0]
LEVEL_BINS = [0, 1300, 1600, 1900, 2200, 4000]
LEVEL_LABELS = ["< 1300", "1300–1600", "1600–1900", "1900–2200", "≥ 2200"]


def main():
    rows, F = build(taus=TAUS)
    lv = pd.read_parquet(os.path.join(ROOT, "data", "rows_cohort.parquet"), columns=["player", "game_id", "elo", "opp_elo"])
    rows = rows.merge(lv, on=["player", "game_id"], how="left")  # merge keeps the left order
    level = (rows["elo"].values + rows["opp_elo"].values) / 2
    gap = rows["diff"].values / 400.0
    white = rows["is_white"].values.astype(float)
    Xb = np.column_stack([gap, white])
    Xf = np.column_stack([Xb, F])
    Xm = np.column_stack([np.ones(len(rows)), gap, white, np.abs(gap), (level - 1500) / 400.0])
    Xmf = np.column_stack([Xm, F])
    y3 = o3.classes(rows["score"].values)
    s = rows["score"].values
    month, pool = rows["month"].values, rows["pool"].values

    preds = {k: np.full((len(rows), 3), np.nan) for k in ["OL-B2", "OL-F", "MN-B2", "MN-F"]}
    pe = {k: np.full(len(rows), np.nan) for k in ["B2", "B2+F"]}
    coef_rows = []
    for t_i, test_m in enumerate(STUDY_MONTHS[2:]):
        fit = np.isin(month, STUDY_MONTHS[:t_i + 2])
        test = month == test_m
        for pl in POOLS:
            f, q = fit & (pool == pl), test & (pool == pl)
            th0 = o3.fit_ordered(Xb[f], y3[f])
            th1 = o3.fit_ordered(Xf[f], y3[f])
            W0 = o3.fit_multinomial(Xm[f], y3[f])
            W1 = o3.fit_multinomial(Xmf[f], y3[f])
            preds["OL-B2"][q] = o3.predict_ordered(th0, Xb[q])
            preds["OL-F"][q] = o3.predict_ordered(th1, Xf[q])
            preds["MN-B2"][q] = o3.predict_multinomial(W0, Xm[q])
            preds["MN-F"][q] = o3.predict_multinomial(W1, Xmf[q])
            b0, b1 = fit_logit(Xb[f], s[f]), fit_logit(Xf[f], s[f])
            pe["B2"][q], pe["B2+F"][q] = predict_logit(b0, Xb[q]), predict_logit(b1, Xf[q])
            coef_rows.append({"test month": test_m, "pool": pl,
                              "OL: form fast / slow": f"{th1[2]:+.3f} / {th1[3]:+.3f}",
                              "MN draw eq.: level, |gap|": f"{W0[4, 0]:+.2f}, {W0[3, 0]:+.2f}",
                              "MN win eq.: form fast / slow": f"{W1[5, 1]:+.3f} / {W1[6, 1]:+.3f}",
                              "expected-score: form fast / slow": f"{b1[3]:+.3f} / {b1[4]:+.3f}"})
        print(test_m, flush=True)

    test = month >= STUDY_MONTHS[2]
    yt, st, players = y3[test], s[test], rows["player"].values[test]
    cols, names = [], []
    for k, P in preds.items():
        P = P[test]
        cols += [o3.multiclass_logloss(yt, P), o3.rps(yt, P), logloss(st, P[:, 2] + P[:, 1] / 2)]
        names += [f"{k} multiclass", f"{k} RPS", f"{k} E-score"]
    for k, p in pe.items():
        cols.append(logloss(st, p[test]))
        names.append(f"{k} E-score")
    C = np.column_stack(cols)
    ix = {n: i for i, n in enumerate(names)}
    diffs = [("OL-F − OL-B2", "OL-F multiclass", "OL-B2 multiclass"), ("MN-F − MN-B2", "MN-F multiclass", "MN-B2 multiclass"),
             ("MN-B2 − OL-B2", "MN-B2 multiclass", "OL-B2 multiclass"),
             ("OL-F − OL-B2 (RPS)", "OL-F RPS", "OL-B2 RPS"), ("MN-F − MN-B2 (RPS)", "MN-F RPS", "MN-B2 RPS"),
             ("B2+F − B2 (expected score, logistic)", "B2+F E-score", "B2 E-score"),
             ("OL-F − OL-B2 (expected score implied)", "OL-F E-score", "OL-B2 E-score")]
    D = np.column_stack([C[:, ix[a]] - C[:, ix[b]] for _, a, b in diffs] + [C])
    pt, lo, hi = player_bootstrap(players, D, seed=SEED)
    nd = len(diffs)
    level_tab = []
    for k in ["OL-B2", "OL-F", "MN-B2", "MN-F"]:
        i = nd + ix[f"{k} multiclass"]
        j = nd + ix[f"{k} RPS"]
        level_tab.append({"model": k, "multiclass log-loss": f"{pt[i]:.5f} [{lo[i]:.5f}, {hi[i]:.5f}]",
                          "RPS": f"{pt[j]:.5f} [{lo[j]:.5f}, {hi[j]:.5f}]"})
    diff_tab = [{"difference": name, "×10⁻⁴": f"{pt[i] * 1e4:+.2f} [{lo[i] * 1e4:+.2f}, {hi[i] * 1e4:+.2f}]"}
                for i, (name, _, _) in enumerate(diffs)]
    # per-origin multiclass gain of the form states
    per_o = []
    for m in STUDY_MONTHS[2:]:
        sel = month[test] == m
        a, b = D[sel, 0], D[sel, 1]
        per_o.append({"test month": m, "OL-F − OL-B2 ×10⁻⁴": f"{a.mean() * 1e4:+.2f}",
                      "MN-F − MN-B2 ×10⁻⁴": f"{b.mean() * 1e4:+.2f}"})
    # draw rates by pool and level; calibration of P(draw)
    d = pd.DataFrame({"pool": pool[test], "level": pd.cut(level[test], LEVEL_BINS, labels=LEVEL_LABELS, right=False),
                      "draw": (yt == 1).astype(float), "OL": preds["OL-B2"][test][:, 1], "MN": preds["MN-B2"][test][:, 1]})
    dr = d.groupby(["pool", "level"], observed=True).agg(rows=("draw", "size"), observed=("draw", "mean"),
                                                         ordered_logit=("OL", "mean"), multinomial=("MN", "mean"))
    dr["rows"] = dr["rows"].map("{:,}".format)
    L = ["# Win / draw / loss forecasts (Part B, feedback point 2; EXPLORATORY, June–December 2017 test months)", "",
         "The expected-score forecast (draw = ½, log-loss on the fractional target) scores only E[score]; two forecasts "
         "with the same E[score] but different draw probabilities score the same. Here the three outcomes are "
         "forecast directly. Same rows, same rolling origins (fit on all months before the test month), per pool; "
         "form states with τ frozen at 30 min and 2 days.", "",
         "## Pooled scores (95% player-bootstrap intervals)", "", pd.DataFrame(level_tab).to_markdown(index=False), "",
         "## Differences", "", pd.DataFrame(diff_tab).to_markdown(index=False), "",
         "## Per origin", "", pd.DataFrame(per_o).to_markdown(index=False), "",
         "## Draw rate by pool and rating level (test months), observed vs mean predicted P(draw)", "",
         dr.to_markdown(floatfmt=".4f"), "",
         "## Coefficients (form states in each model)", "", pd.DataFrame(coef_rows).to_markdown(index=False), "",
         stamp(SEED)]
    out = "\n".join(L)
    with open(os.path.join(ROOT, "draft", "outcome3.md"), "w") as f:
        f.write(out + "\n")
    print(out)


if __name__ == "__main__":
    main()
