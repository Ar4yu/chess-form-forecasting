"""REP: all overnight feature families in one model, to see how much they overlap (EXPLORATORY, 2017 dev).

Rows: cohort rows September-December 2017 (style needs its 1 August snapshot, so the common window starts in
September); fitted on August..m-1 (rolling origins). Baselines F2 and F2 + opponent form (scripts.rep_fitlib).
Order: all non-new controls first (experience, long-run residuals, cubic rating difference, activity, own Glicko RD,
style experience), then openings (pre-game C1-C4), then volatility (E1), then style (D1 + D2). A second ordering puts
style before openings, to see how much of the style gain the openings already carry.

Usage: python -m scripts.rep_combined
"""
import os
import time

import pandas as pd

from exploratory import rep_open_fit as OF
from exploratory.rep_fitlib import gains_table, rolling_fit

WT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REP = os.path.join(WT, "data", "rep")
TESTS = ["2017-09", "2017-10", "2017-11", "2017-12"]
FIT_FROM = "2017-08"


def main():
    t0 = time.time()
    d = OF.player_view()
    d = d[d["month"].isin([FIT_FROM] + TESTS)].reset_index(drop=True)
    v = pd.read_parquet(os.path.join(REP, "vol_rows.parquet"))
    s = pd.read_parquet(os.path.join(REP, "style_rows_full.parquet"))
    n0 = len(d)
    d = d.merge(v, on=["player", "game_id"], how="inner").merge(s, on=["player", "game_id"], how="inner")
    print(f"rows {len(d):,} (of {n0:,})", flush=True)
    main_cols = [c for c in s.columns if c.startswith("st_main_")]
    pair_cols = [c for c in s.columns if c.startswith("st_pair_")]
    controls = [("controls: experience, long-run residuals, cubic difference, activity, own Glicko RD, style experience",
                 ["own_logN", "opp_logN", "own_all", "opp_all", "diff3", "logW", "logW_x_diff", "rd_c", "rd_x_diff",
                  "own_logn", "opp_logn", "own_few", "opp_few"])]
    opening = [("openings, pre-game C1–C4", ["c1_pre", "own_fam_pre", "opp_fam_pre", "own_oob_pre", "opp_oob_pre",
                                             "own_ent", "opp_ent", "own_res_pre", "opp_res_pre", "matchup_int"])]
    vol = [("volatility E1", ["volP_c", "volP_x_diff"])]
    style = [("style D1 + D2", main_cols + pair_cols)]
    md = ["# All overnight features together (EXPLORATORY, 2017 dev)", "",
          f"Common test rows September–December 2017: {d['month'].isin(TESTS).sum():,}; fitted on August..m−1. "
          "×10⁻⁴ nats per player-game, two-way 95% intervals; negative = better.", ""]
    for label, blocks in (("Order 1: controls → openings → volatility → style", controls + opening + vol + style),
                          ("Order 2: controls → style → volatility → openings", controls + style + vol + opening)):
        preds, _ = rolling_fit(d, blocks, TESTS, FIT_FROM)
        for bc, P in preds.items():
            tab, per, V, dr = gains_table(d, P, blocks, TESTS, group_from=1,
                                          group_label="**all three new families together, on top of the controls**")
            md += [f"## {label}; baseline {bc.replace('p_', '')}", "", tab.to_markdown(index=False), "",
                   per.to_markdown(index=False), ""]
            print(label, bc, f"({time.time() - t0:.0f} s)\n", tab.to_string(), flush=True)
    open(os.path.join(WT, "results", "rep_combined_tables.md"), "w").write("\n".join(md) + "\n")
    print(f"done ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
