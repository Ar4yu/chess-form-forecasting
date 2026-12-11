"""Write results/prereg_frozen.json: the numbers PREREG.md freezes (April 2017 B2 coefficients for the form residuals,
and the two kernel time scales chosen on the 2017 validation months).

Since 9 Nov (evening) also the H1 no-form margin: the largest spurious H1 gain (two kernels minus slow only, nats per
game) in any replication of the no-form simulation (scripts/false_positive_sim.py), all three no-form worlds pooled.

Usage: .venv/bin/python -m scripts.freeze_prereg TAU_FAST_SECONDS TAU_SLOW_SECONDS [SIM_RUNS_CSV]
"""
import json
import os
import sys

import pandas as pd

from src.data import ROOT
from src.form import fit_logit
from src.provenance import git_hash


def main(tau_fast, tau_slow, sim_csv=None):
    rows = pd.read_parquet(os.path.join(ROOT, "data", "rows_cohort.parquet"),
                           columns=["pool", "month", "score", "diff", "is_white"])
    apr = rows[rows["month"] == "2017-04"]
    coefs = {}
    for pool in ("Blitz", "Bullet", "Classical"):
        a = apr[apr["pool"] == pool]
        coefs[pool] = list(fit_logit(a[["diff", "is_white"]].values / [400.0, 1.0], a["score"].values))
    out = {"april_b2": coefs, "tau_fast_s": tau_fast, "tau_slow_s": tau_slow,
           "note": "B2 on April 2017 per pool: [intercept, coef on diff/400, coef on white]. Taus from draft/form_kernel2.md.",
           "written_at_git": git_hash()}
    if sim_csv:
        sim = pd.read_csv(sim_csv)
        null = sim[sim["world"].isin(["fixed", "updating", "drift"])]
        out["h1_null_margin"] = float(max(0.0, -null["gain_h1"].min()))
        out["h1_null_margin_source"] = (f"{os.path.basename(sim_csv)}: largest spurious H1 gain over {len(null)} no-form "
                                        "replications (worlds: rating fixed, rating reacts, strength drifts)")
    with open(os.path.join(ROOT, "results", "prereg_frozen.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main(float(sys.argv[1]), float(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else None)
