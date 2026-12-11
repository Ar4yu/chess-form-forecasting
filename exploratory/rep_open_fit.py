"""REP part C fit: does the opening repertoire improve the paper's forecast? (EXPLORATORY, 2017 dev)

Rows: every cohort row (player's view) August-December 2017 in Blitz/Bullet/Classical with the paper's F2 and
F2 + opponent-form predictions (scripts.rep_fitlib). Rolling origins: test month m is fitted on July..m-1.
Two versions, reported separately:
  PRE-GAME (primary): only each player's EXPECTED opening, from their past games (scripts.rep_openings).
  AFTER THE OPENING (a different question): uses the family actually played in this game.

Usage: python -m scripts.rep_open_fit
"""
import json
import os
import time

import numpy as np
import pandas as pd

from exploratory.rep_fitlib import gains_table, load_base, rolling_fit

WT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REP = os.path.join(WT, "data", "rep")
MODE = os.environ.get("REP_C_MODE", "full")
LEVEL = os.environ.get("REP_C_LEVEL", "0") == "1"  # robustness: also control for the rating level
if MODE == "full":
    TESTS = ["2017-08", "2017-09", "2017-10", "2017-11", "2017-12"]
    FIT_FROM = "2017-07"
else:
    TESTS = ["2017-10", "2017-11", "2017-12"]
    FIT_FROM = "2017-09"


def player_view():
    G = pd.read_parquet(os.path.join(REP, f"open_games_{MODE}.parquet"))
    d = load_base([FIT_FROM] + TESTS)
    data_root = os.environ.get("ML4TS_DATA_ROOT", os.path.join(WT, "data"))
    rc = pd.read_parquet(os.path.join(data_root, "rows_cohort.parquet"),
                         columns=["player", "game_id", "is_white", "elo"])
    d = d.merge(rc, on=["player", "game_id"], how="left", validate="one_to_one")
    gl = pd.read_parquet(os.path.join(data_root, "rows_glicko_safe.parquet"),
                         columns=["player", "game_id", "rd", "n_prev_pool", "diff"]).rename(columns={"diff": "diff_r"})
    d = d.merge(gl, on=["player", "game_id"], how="left", validate="one_to_one")
    n0 = len(d)
    d = d.merge(G, on="game_id", how="inner", validate="many_to_one")
    w = d["is_white"].values.astype(bool)
    s = np.where(w, 1.0, -1.0)

    def pick(a, b):
        return np.where(w, d[a].values, d[b].values), np.where(w, d[b].values, d[a].values)

    d["c1_pre"] = s * d["c1_pre_W"].values
    d["c1_aft"] = s * d["c1_aft_W"].values
    for kind in ("pre", "aft"):
        d[f"own_fam_{kind}"], d[f"opp_fam_{kind}"] = pick(f"c2_{kind}_famW", f"c2_{kind}_famB")
        d[f"own_oob_{kind}"], d[f"opp_oob_{kind}"] = pick(f"c2_{kind}_oobW", f"c2_{kind}_oobB")
        d[f"own_res_{kind}"], d[f"opp_res_{kind}"] = pick(f"c3_{kind}_W", f"c3_{kind}_B")
    d["own_logN"], d["opp_logN"] = pick("c2_logNW", "c2_logNB")
    d["own_ent"], d["opp_ent"] = pick("c2_entW", "c2_entB")
    d["own_all"], d["opp_all"] = pick("c3_allW", "c3_allB")
    d["matchup_int"] = d["c4_pre_int"].values
    d["own_level"] = d["elo"].values / 400.0
    print(f"rows with opening features: {len(d):,} of {n0:,} base rows (July-December)", flush=True)
    return d


# Order: the two non-opening controls first (experience and long-run residuals are not about openings, but they are
# built from the same histories and would otherwise be credited to the opening blocks), then the opening blocks
# smallest first: population, familiarity, personal, matchup.
CONTROLS = [
    ("C0a experience: log earlier games with this colour (player, opponent)", ["own_logN", "opp_logN"]),
    ("C0b long-run residuals over all openings (player, opponent)", ["own_all", "opp_all"]),
]
BLOCKS_PRE = CONTROLS + [
    ("C1 population: expected-opening effect", ["c1_pre"]),
    ("C2 familiarity with the expected opening (shares, out-of-repertoire, repertoire entropy)",
     ["own_fam_pre", "opp_fam_pre", "own_oob_pre", "opp_oob_pre", "own_ent", "opp_ent"]),
    ("C3 player's shrunk residual in the expected openings", ["own_res_pre"]),
    ("C4 matchup: opponent's shrunk residual in the expected openings, and the product", ["opp_res_pre", "matchup_int"]),
]
BLOCKS_AFT = CONTROLS + [
    ("C1 population: actual-opening effect", ["c1_aft"]),
    ("C2 familiarity with the actual opening (shares, out-of-book, entropy)",
     ["own_fam_aft", "opp_fam_aft", "own_oob_aft", "opp_oob_aft", "own_ent", "opp_ent"]),
    ("C3 player's shrunk residual in the actual opening", ["own_res_aft"]),
    ("C4 matchup: opponent's shrunk residual in the actual opening", ["opp_res_aft"]),
]


def main():
    global BLOCKS_PRE, BLOCKS_AFT, CONTROLS
    t0 = time.time()
    if LEVEL:
        lev = ("C0c rating level (player's rating / 400; the difference is already in F2)", ["own_level"])
        CONTROLS = CONTROLS + [lev]
        BLOCKS_PRE = BLOCKS_PRE[:2] + [lev] + BLOCKS_PRE[2:]
        BLOCKS_AFT = BLOCKS_AFT[:2] + [lev] + BLOCKS_AFT[2:]
    d = player_view()
    res = {}
    md = []
    for label, blocks in (("PRE-GAME (expected repertoire; primary)", BLOCKS_PRE),
                          ("AFTER THE OPENING (actual family; answers a different question)", BLOCKS_AFT)):
        preds, coefs = rolling_fit(d, blocks, TESTS, FIT_FROM)
        for bc, P in preds.items():
            tab, per, V, dr = gains_table(d, P, blocks, TESTS, group_from=len(CONTROLS),
                                         group_label="**all opening blocks C1–C4 together, on top of the controls**")
            res[(label, bc)] = (tab, per)
            md += [f"### {label}; baseline {bc.replace('p_', '')}", "", tab.to_markdown(index=False), "",
                   "By month and by pool (two-way intervals, 200 resamples each):", "", per.to_markdown(index=False), ""]
            print(label, bc, f"({time.time() - t0:.0f} s)\n", tab.to_string(), flush=True)
            if bc == "p_F2all":
                # where does the opening gain (C1-C4 together, on top of the controls) sit?
                from src.form import logloss
                from exploratory.opp_common import twoway_draws, fmt
                te = d["month"].isin(TESTS).values
                yy = d["y"].values[te]
                g = logloss(yy, P[-1][te]) - logloss(yy, P[len(CONTROLS)][te])
                rd_, npv = d["rd"].values[te], d["n_prev_pool"].values[te]
                absd = np.abs(d["diff_r"].values[te])
                sub = []
                for lab, sm in [("Glicko RD >= 80 (unsettled)", rd_ >= 80), ("RD < 80", rd_ < 80),
                                ("< 30 earlier games in pool", npv < 30), (">= 30 earlier games", npv >= 30),
                                ("|rating difference| < 100", absd < 100), ("|rating difference| >= 100", absd >= 100)]:
                    ds = twoway_draws(d["player"].values[te][sm], d["opponent"].values[te][sm], g[sm][:, None], n_boot=300)
                    sub.append({"rows": lab, "n": f"{sm.sum():,}", "C1–C4 ×10⁻⁴ [two-way 95%, 300 draws]": fmt(g[sm].mean(), ds[:, 0])})
                md += ["Where the opening gain sits (C1–C4 together, baseline F2):", "", pd.DataFrame(sub).to_markdown(index=False), ""]
        cm = coefs[coefs["base"] == "p_F2all"].groupby(["model", "pool"]).mean(numeric_only=True)
        md += [f"Fitted weights per unit of each feature (mean over the origins), baseline F2, {label}:", "",
               cm.drop(columns=["n_fit"]).round(4).to_markdown(), ""]
        coefs.to_csv(os.path.join(REP, f"open_coefs_{MODE}{"_level" if LEVEL else ""}_{'pre' if 'PRE' in label else 'aft'}.csv"), index=False)
    te = d["month"].isin(TESTS)
    shr = json.load(open(os.path.join(REP, f"open_shrink_{MODE}.json")))
    desc = [f"Test rows (August–December): {te.sum():,}. Shrinkage: family residuals pulled toward 0 with "
            f"k = {shr['k_fam']:.0f} games, long-run residual with k = {shr['k_all']:.0f} games (method of moments, July).",
            f"Expected-opening model: top-1 family correct in {d.loc[te, 'pg_top_hit'].mean():.1%} of test games; "
            f"mean log-probability of the family actually played {d.loc[te, 'pg_logp_actual'].mean():.2f} "
            f"(population shares alone {np.log(np.maximum(np.array(json.load(open(os.path.join(REP, f'open_popeff_{MODE}.json')))['share'])[d.loc[te, 'fam'].values], 1e-5)).mean():.2f}).",
            f"Share of test rows where the player had no earlier game with this colour: {(d.loc[te, 'own_logN'] == 0).mean():.1%}; "
            f"median earlier games with this colour: {np.expm1(d.loc[te, 'own_logN']).median():.0f}."]
    open(os.path.join(WT, "results", f"rep_open_tables_{MODE}{"_level" if LEVEL else ""}.md"), "w").write(
        f"# Opening repertoire: full tables, mode {MODE} (EXPLORATORY, 2017 dev)\n\nTest months {TESTS[0]} to {TESTS[-1]}, fitted from {FIT_FROM}.\n\n" + "\n\n".join(desc) + "\n\n" + "\n".join(md))
    d.loc[te, ["player", "opponent", "game_id", "month", "pool", "y", "own_logN", "own_all", "own_res_pre",
               "own_fam_pre", "own_oob_aft"]].to_parquet(os.path.join(REP, f"open_rows_{MODE}{"_level" if LEVEL else ""}.parquet"), index=False)
    print(f"done ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
