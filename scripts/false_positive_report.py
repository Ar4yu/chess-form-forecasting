"""Summarise the no-form simulation (scripts.false_positive_sim) into a table and one figure.

Usage: .venv/bin/python -m scripts.false_positive_report [fraction_percent] [finished]   (default 50, old state)
With "finished" it reads the finished-games-only runs (results/false_positive_sim_runs_f<frac>_finished.csv), adds
the naive-versus-calibrated false-positive table and a run-by-run comparison with the old-state runs (same seeds).
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import ROOT
from src.form import tau_label
from src.provenance import stamp

WORLDS = [("real", "real results (subsamples)"),
          ("fixed", "no form; rating fixed (nothing to find)"),
          ("updating", "no form; rating reacts like Lichess's, true strength fixed"),
          ("drift", "no form; true strength drifts, rating lags it (15 pts/√day)")]


def calibration_section(d, real, null, frac):
    """Naive test (H1 against zero) versus the calibrated null (H1 against the no-form margin m)."""
    names = dict(WORLDS)
    se = (null["gain_h1"] / null["z_h1"]).abs()
    m_all = float(max(0.0, -null["gain_h1"].min()))
    rows = []
    for w in ["fixed", "updating", "drift", "all"]:
        g = null if w == "all" else null[null["world"] == w]
        if g.empty:
            continue
        g_se = (g["gain_h1"] / g["z_h1"]).abs()
        naive = (g["z_h1"] < -1.645).mean()
        naive_w = ((g["z_h1"] < -1.645) & (g["median_w_fast_frozen_blitz"] > 0)).mean()
        # split-half calibration: the margin comes from one half of ALL no-form runs, the test is run on the other half
        res = []
        for fit_par in (0, 1):
            m_half = max(0.0, -null.loc[null["rep"] % 2 == fit_par, "gain_h1"].min())
            te = g[g["rep"] % 2 != fit_par]
            te_se = (te["gain_h1"] / te["z_h1"]).abs()
            res.append(((((te["gain_h1"] + m_half) / te_se) < -1.645) & (te["median_w_fast_frozen_blitz"] > 0)).mean())
        exceed = (g["gain_h1"] < -m_all).mean()
        rows.append({"no-form world": "all no-form runs" if w == "all" else names[w], "runs": len(g),
                     "naive test fires (H1 vs 0, α = 0.05)": f"{naive:.0%}",
                     "... and Blitz fast weight > 0": f"{naive_w:.0%}",
                     "calibrated test fires, margin from the other half of the runs": f"{res[0]:.1%} / {res[1]:.1%}",
                     "largest spurious gain ×10⁻⁴": f"{-g['gain_h1'].min() * 1e4:.3f}",
                     "median standard error ×10⁻⁴": f"{g_se.median() * 1e4:.3f}"})
    L = ["## Naive test versus calibrated null", "",
         "The **naive test** asks whether the fast state's gain (two states minus slow only, τ frozen at 30 min and "
         "2 days) is below zero, one-sided at α = 0.05 with a player-clustered standard error. In a no-form world every "
         "time it fires is a false positive. The **calibrated test** asks instead whether the gain is below −m, where m "
         "is the largest spurious gain the no-form runs produced, and also requires a positive Blitz fast weight. To "
         "check the calibrated test honestly, m is taken from one half of the no-form runs (even or odd replication "
         "numbers) and the test is run on the other half; both directions are shown.", "",
         pd.DataFrame(rows).to_markdown(index=False), "",
         f"- **No-form margin from all {len(null)} runs: m = {m_all:.3e} nats per game** ({m_all * 1e4:.3f} ×10⁻⁴)."]
    if len(real):
        rg = float(real["gain_h1"].iloc[0])
        rse = abs(rg / float(real["z_h1"].iloc[0]))
        L += [f"- **Real data:** fast-state gain {rg * 1e4:+.2f} ×10⁻⁴ (player-clustered SE {rse * 1e4:.2f}); "
              f"z against zero {rg / rse:+.1f}; **z against −m {(rg + m_all) / rse:+.1f}**; the real gain is "
              f"{-rg / m_all:.0f} times the margin. No-form runs with a gain at least as large as the real one: "
              f"{(null['gain_h1'] <= rg).sum()} of {len(null)}.",
              f"- Real data, Blitz fast weight at the frozen τ: {float(real['median_w_fast_frozen_blitz'].iloc[0]):+.3f}; "
              f"fast τ picked per origin: {real['fast_picks_tau_s'].iloc[0]} s."]
    old_path = os.path.join(ROOT, "results", f"false_positive_sim_runs_f{frac}.csv")
    if os.path.exists(old_path):
        old = pd.read_csv(old_path)
        j = d.merge(old, on=["world", "rep"], suffixes=("", "_old"))
        jn = j[j["world"] != "real"]
        L += ["", "### Against the old-state runs (same seeds, run by run)", "",
              f"- runs matched: {len(j)}; largest absolute change in the fast-state gain in any no-form run: "
              f"{(jn['gain_h1'] - jn['gain_h1_old']).abs().max() * 1e4:.3f} ×10⁻⁴; correlation of the two gains across "
              f"no-form runs: {np.corrcoef(jn['gain_h1'], jn['gain_h1_old'])[0, 1]:.4f}",
              f"- margin from the matched no-form runs: old state {-jn['gain_h1_old'].min() * 1e4:.3f}, finished state "
              f"{-jn['gain_h1'].min() * 1e4:.3f} ×10⁻⁴",
              f"- naive test fires: old state {(jn['z_h1_old'] < -1.645).mean():.1%}, finished state {(jn['z_h1'] < -1.645).mean():.1%} of matched no-form runs"]
        jr = j[j["world"] == "real"]
        if len(jr):
            L += [f"- real data, fast-state gain: old state {jr['gain_h1_old'].iloc[0] * 1e4:+.3f}, finished state "
                  f"{jr['gain_h1'].iloc[0] * 1e4:+.3f} ×10⁻⁴; one-state gain over B2: old {jr['gain_1k_old'].iloc[0] * 1e4:+.3f}, "
                  f"finished {jr['gain_1k'].iloc[0] * 1e4:+.3f}"]
    return L + [""]


def main():
    frac = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    sfx = "_finished" if "finished" in sys.argv[2:] else ""
    d = pd.read_csv(os.path.join(ROOT, "results", f"false_positive_sim_runs_f{frac}{sfx}.csv"))
    expected = {100: 501}.get(frac)
    real = d[d["world"] == "real"]
    rows = []
    for w, label in WORLDS:
        g = d[d["world"] == w]
        if g.empty:
            continue
        picks = np.concatenate([np.array(s.split(), float) for s in g["picks_tau_s"]])
        fast = np.concatenate([np.array(s.split(), float) for s in g["fast_picks_tau_s"]])
        rows.append({
            "world": label, "replications": len(g),
            "one kernel: significant gain over B2": f"{g['sig_1k'].mean():.0%}",
            "one kernel: τ picked (median over origins)": tau_label(np.median(picks)),
            "one kernel: weight (Blitz, median)": f"{g['median_w_blitz_1k'].median():+.3f}",
            "fast τ picked (median)": tau_label(np.median(fast)),
            "H1 fast-term test significant": f"{g['sig_h1'].mean():.0%}",
            "... and fast weight > 0": f"{g['form_like'].mean():.0%}",
            "H1 gain ×10⁻⁴ (median)": f"{g['gain_h1'].median() * 1e4:+.2f}",
            "H1 gain ×10⁻⁴ (most negative)": f"{g['gain_h1'].min() * 1e4:+.2f}",
        })
    tab = pd.DataFrame(rows)
    null = d[d["world"].isin(["updating", "drift", "fixed"])]
    worst_real = real["gain_h1"].max()  # the least impressive real subsample
    beyond = (null["gain_h1"] <= worst_real).mean()
    partial = bool(sfx and expected and len(d) < expected)
    L = ["# No-form simulation: false-positive diagnostic for the form pipeline (EXPLORATORY)"
         + (" — finished-games-only state" if sfx else ""), ""]
    if partial:
        L += [f"> **PARTIAL: {len(d)} of {expected} runs had finished when this report was written. The simulation was "
              "still running; numbers below are preliminary and will be regenerated.**", ""]
    if sfx:
        L += ["State: **finished-games-only** (a result enters a player's state only once that game has ended; the real "
              "schedule's real estimated end times are kept in every simulated world). Same seeds as the old-state runs "
              "in `results/false_positive_sim_f100.md`, so replication i simulates the same results under both states.", ""]
    L += [
         f"Each replication: a random {frac}% of cohort players, their real schedule, simulated results, then the whole "
         "pipeline (April-only B2 residuals; 17 values of τ; τ chosen on each validation month; refit; score the test "
         "month; 7 origins pooled). 'Significant' = one-sided z < −1.645 with a player-clustered standard error "
         "(α = 0.05). H1 is the pre-registered test: two kernels (τ frozen at 30 min and 2 days) vs the slow kernel "
         "alone, on the test months.", "", tab.to_markdown(index=False), "",
         f"- Real-data H1 gains on the {len(real)} real subsamples: {', '.join(f'{x * 1e4:+.2f}' for x in sorted(real['gain_h1']))} ×10⁻⁴.",
         f"- Null replications (all three no-form worlds, {len(null)}) with an H1 gain at least as large as the "
         f"smallest real one: {beyond:.1%}.", ""]
    if sfx:
        L += calibration_section(d, real, null, frac)
    gap_cols = [c for c in d.columns if c.startswith("gap_")]
    if gap_cols:
        gt = []
        for w, label in WORLDS:
            g = d[d["world"] == w]
            if g.empty:
                continue
            row = {"world": label}
            for c in gap_cols:
                v = g[c].dropna()
                row[c.replace("gap_L_", "after 2+ losses, ").replace("gap_W_", "after 2+ wins, ")] = (
                    f"{v.median():+.4f}" if len(v) == 1 else f"{v.median():+.4f} [{v.quantile(0.025):+.4f}, {v.quantile(0.975):+.4f}]")
            gt.append(row)
        gt = pd.DataFrame(gt).set_index("world").T
        L += ["## The idle-time table under each world", "",
              "Established rows, test months: residual (score − B2 refit) after 2+ losses (wins) minus after 0, by idle "
              "time since the previous game ended. Null worlds: median and the middle 95% over replications.", "",
              gt.to_markdown(), ""]
    L += [stamp(0)]
    out = "\n".join(L)
    with open(os.path.join(ROOT, "results", f"false_positive_sim_f{frac}{sfx}.md"), "w") as f:
        f.write(out + "\n")
    tab.to_csv(os.path.join(ROOT, "results", f"false_positive_sim_f{frac}{sfx}_table.csv"), index=False)

    fig, axes = plt.subplots(1, 2, figsize=(8, 2.8))
    colours = {"real": "black", "fixed": "tab:gray", "updating": "tab:orange", "drift": "tab:blue"}
    short = {"real": "real", "fixed": "no form,\nrating fixed", "updating": "no form,\nrating reacts",
             "drift": "no form,\nlag"}
    rng = np.random.default_rng(0)
    for i, (w, _) in enumerate(WORLDS):
        g = d[d["world"] == w]
        x = i + rng.uniform(-0.15, 0.15, len(g))
        axes[0].scatter(x, g["gain_h1"] * 1e4, s=6, color=colours[w], alpha=0.6)
        axes[1].scatter(x, g["gain_1k"] * 1e4, s=6, color=colours[w], alpha=0.6)
    for ax, title in zip(axes, ["H1: fast term beyond slow (τ 30 min, 2 d)", "one kernel vs B2 (τ chosen)"]):
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xticks(range(len(WORLDS)))
        ax.set_xticklabels([short[w] for w, _ in WORLDS], fontsize=7)
        ax.set_title(title, fontsize=8)
        ax.set_ylabel("test log-loss gain (×10⁻⁴ nats/game)", fontsize=7)
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "results", f"false_positive_sim_f{frac}{sfx}.png"), dpi=170)
    print(out)


if __name__ == "__main__":
    main()
