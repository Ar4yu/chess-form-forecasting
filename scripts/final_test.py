"""The pre-registered final test (PREREG.md). Run ONCE on January-February 2018, after Aaryaman approves PREREG.md.

Revised 9 Nov 2026 (evening), before approval and before any 2018 data, after Prof. Preciado's feedback and the no-form
simulation (PREREG.md section 7): H1 is tested against the no-form margin from the simulation, not against zero;
intervals are two-way (player x opponent); the win/draw/loss forecast is a secondary test.

Amended 16 Nov 2026 (PREREG.md section 9), before approval and before any 2018 data, after the 12 Nov feedback: the
state is finished-games-only (a game's surprise enters the state only once the game has ended) and EVERY test row is
scored; the H1 quantity is also reported under two more conservative end-time rules (secondary, not tested).

Everything here is fixed in PREREG.md sections 3-5. Frozen numbers are read from results/prereg_frozen.json.

    .venv/bin/python -m scripts.final_test            # the real run: train April-December 2017, test Jan-Feb 2018
    .venv/bin/python -m scripts.final_test --dry-run  # code check only: train April-November 2017, test December 2017
                                                      # (exploratory data; writes results/final_test_DRYRUN.md)
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

from scripts.build_extra import game_extras
from scripts.glicko_replay import replay
from scripts.key_figure import draw_rates, simulate_null
from src import outcome3 as o3
from src.bootstrap import player_bootstrap, twoway_bootstrap
from src.fe import fe_quick_minus_slow
from src.data import GAME_COLS, ROOT, STUDY_MONTHS, harmonise_pool, player_rows
from src.form import (end_times, fit_logit, form_features_finished, logloss, predict_logit,
                      rating_confirmed_end)
from src.provenance import stamp

SEED = 0
N_BOOT = 1000
N_NULL = 5
POOLS = ["Blitz", "Bullet", "Classical"]
TOST_DELTA = 1.0e-4  # PREREG section 10 (A1): equivalence bound, half the 2017 exploratory H1 gain
CLASSES = ["quick (<10 min)", "medium (10-60 min)", "slow (>1 h)"]


def load_month(m):
    path = os.path.join(ROOT, "data", "months", f"month={m}", "games.parquet")
    df = pd.read_parquet(path, columns=GAME_COLS + ["clk"])
    df["month"] = m
    return df


def pool_gate(games_test, games_dec):
    """PREREG step 3. Find the label that holds the 8-25 minute games (estimated duration base + 40 x increment in
    480-1480 s), and check with ratings only that it continues December 2017's Classical rating. Returns the mapping
    and a report. Outcomes (results) are not used."""
    tc = games_test["time_control"].str.split("+", expand=True)
    est = pd.to_numeric(tc[0], errors="coerce") + 40 * pd.to_numeric(tc[1], errors="coerce")
    share = games_test.assign(mid=(est >= 480) & (est <= 1480)).groupby("pool")["mid"].agg(["mean", "size"])
    share = share[share["size"] > 0.01 * len(games_test)]
    label = share["mean"].idxmax()
    mapping = {"Bullet": "Bullet", "Blitz": "Blitz", label: "Classical"}
    for other in share.index:
        if other not in mapping:
            mapping[other] = "Classical25plus" if other == "Classical" else "other"
    # rating continuity: last December Classical rating vs first test-month rating in the mapped pool, same player
    def first_last(g, pool, first):
        rows = []
        for side in ("white", "black"):
            s = g[g["pool"] == pool][["utc", side, f"{side}_elo"]].rename(columns={side: "p", f"{side}_elo": "elo"})
            rows.append(s)
        s = pd.concat(rows).sort_values("utc")
        return s.groupby("p")["elo"].first() if first else s.groupby("p")["elo"].last()
    dec = first_last(games_dec, "Classical", first=False)
    jan = first_last(games_test, label, first=True)
    both = pd.concat([dec, jan], axis=1, keys=["dec", "test"]).dropna()
    corr = np.corrcoef(both["dec"], both["test"])[0, 1]
    # PREREG section 10 (A3): the same ratings-only check for Blitz and Bullet, same-named pools
    corrs = {"Classical": corr}
    for p in ("Blitz", "Bullet"):
        b = pd.concat([first_last(games_dec, p, first=False), first_last(games_test, p, first=True)], axis=1,
                      keys=["dec", "test"]).dropna()
        corrs[p] = np.corrcoef(b["dec"], b["test"])[0, 1] if len(b) > 1 else np.nan
    report = (f"Pool gate: label holding the 8-25 minute games = '{label}' ({share.loc[label, 'mean']:.1%} of its games in "
              f"that range); rating continuity with December's Classical: correlation {corr:.3f} over {len(both):,} players "
              f"(must exceed 0.95). Mapping: {mapping}. Same-name continuity (must exceed 0.95): "
              + ", ".join(f"{p} {corrs[p]:.3f}" for p in ("Blitz", "Bullet")) + ".")
    return mapping, corrs, report


def extras(rows, games):
    ex = game_extras(games).drop_duplicates("game_id").set_index("game_id")
    r = rows.sort_values(["player", "pool", "ts", "game_id"]).reset_index(drop=True)
    e = ex.loc[r["game_id"].values]
    r["duration_s"] = e["duration_s"].values
    r["base_s"], r["inc_s"] = e["base_s"].values, e["inc_s"].values
    r["n_ply_g"] = games.drop_duplicates("game_id").set_index("game_id")["n_ply"].loc[r["game_id"].values].values
    end = r["ts"] + pd.to_timedelta(r["duration_s"].fillna(0), unit="s")
    same = (r["player"] == r["player"].shift()) & (r["pool"] == r["pool"].shift())
    r["idle_s"] = (r["ts"] - end.shift()).dt.total_seconds().where(same)
    # was any earlier game of this player in this pool still running (estimated end after this start)?
    grp = pd.factorize(r["player"] + "|" + r["pool"])[0]
    end_s = end.values.astype("datetime64[s]").astype(np.int64).astype(float)
    prev_max_end = pd.Series(end_s).groupby(grp).transform(lambda x: x.cummax().shift(1)).values
    start_s = r["ts"].values.astype("datetime64[s]").astype(np.int64).astype(float)
    r["overlap"] = prev_max_end > start_s
    return r


def main(dry_run):
    global POOLS
    frozen = json.load(open(os.path.join(ROOT, "results", "prereg_frozen.json")))
    if dry_run:
        train_m, test_m = STUDY_MONTHS[:-1], [STUDY_MONTHS[-1]]
    else:
        train_m, test_m = STUDY_MONTHS, ["2018-01", "2018-02"]
    L = [f"# Final test ({'DRY RUN on December 2017: code check only, not a result' if dry_run else 'January-February 2018, run once'})", ""]

    games = []
    for m in train_m:
        g = load_month(m)
        g["pool"] = harmonise_pool(g["pool"], m)
        games.append(g)
    test_games = [load_month(m) for m in test_m]
    if dry_run:
        for g, m in zip(test_games, test_m):
            g["pool"] = harmonise_pool(g["pool"], m)
        L.append("Pool gate: skipped in the dry run (December 2017 already mapped).")
    else:
        dec = games[-1]
        raw_test = pd.concat(test_games)
        mapping, corrs, rep = pool_gate(raw_test, dec)
        L.append(rep)
        failed = [p for p in POOLS if not corrs[p] > 0.95]  # NaN counts as a failure
        if "Blitz" in failed:
            L.append("**BLITZ GATE FAILED. Stopped before looking at any outcome. Write a dated amendment to PREREG.md.**")
            open(os.path.join(ROOT, "results", "final_test.md"), "w").write("\n".join(L) + "\n")
            print("\n".join(L))
            return
        if failed:  # PREREG section 10 (A2/A3): drop the failed pool(s), keep the Holm family of three
            L.append(f"**Gate failed for {failed}: dropped from H1-H3 (PREREG section 10, A2/A3); reported by count only.**")
            POOLS = [p for p in POOLS if p not in failed]
        for g in test_games:
            g["pool"] = g["pool"].map(mapping).fillna("other")
    allg = pd.concat(games + test_games, ignore_index=True)
    rows = player_rows(allg.drop(columns=["clk"]))
    rows = rows[rows["pool"].isin(POOLS)]
    rows = extras(rows, allg)
    rd = replay(rows, safe=True)[["player", "game_id", "rd"]]  # PREREG section 10 (A4): the 23 Nov fixed replay
    rows = rows.merge(rd, on=["player", "game_id"])
    rows = rows.sort_values(["player", "pool", "ts", "game_id"]).reset_index(drop=True)
    is_test = rows["month"].isin(test_m).values
    is_train = rows["month"].isin(train_m).values
    y = rows["score"].values
    X2 = np.column_stack([rows["diff"].values / 400.0, rows["is_white"].values])

    # form features (frozen residual model and frozen taus)
    r = np.zeros(len(rows))
    for pool in POOLS:
        sel = rows["pool"].values == pool
        r[sel] = y[sel] - predict_logit(np.array(frozen["april_b2"][pool]), X2[sel])
    grp = pd.factorize(rows["player"] + "|" + rows["pool"])[0]
    pos = rows.groupby(grp).cumcount().values
    ts = rows["ts"].values.astype("datetime64[s]").astype(np.int64).astype(float)
    # PREREG section 9 (16 Nov 2026): the finished-games-only state. A game's surprise enters the state only once the
    # game has ended (estimated end = start + clock time both sides used). Every test row is scored.
    end = end_times(ts, rows["duration_s"].values, rule="finished")
    F = form_features_finished(grp, pos, ts, end, r, [frozen["tau_fast_s"], frozen["tau_slow_s"]])

    preds = {k: np.full(len(rows), np.nan) for k in ("B2", "slow", "two")}
    p3 = {k: np.full((len(rows), 3), np.nan) for k in ("OL-B2", "OL-two")}
    y3 = o3.classes(y)
    w_fast = {}
    for pool in POOLS:
        sel = rows["pool"].values == pool
        tr, te = sel & is_train, sel & is_test
        for name, Xm in (("B2", X2), ("slow", np.column_stack([X2, F[:, 1]])), ("two", np.column_stack([X2, F]))):
            b = fit_logit(Xm[tr], y[tr])
            preds[name][te] = predict_logit(b, Xm[te])
            if name == "two":
                w_fast[pool] = b[3]
        # secondary: win/draw/loss forecast (ordered logit) without and with the two states
        p3["OL-B2"][te] = o3.predict_ordered(o3.fit_ordered(X2[tr], y3[tr]), X2[te])
        Xf = np.column_stack([X2, F])
        p3["OL-two"][te] = o3.predict_ordered(o3.fit_ordered(Xf[tr], y3[tr]), Xf[te])
    # PREREG section 9 (16 Nov 2026): every test row is scored; the state no longer uses a still-running game.
    # (Section 7's rule, "overlap rows are not scored", is superseded; rows["overlap"] is kept only for the count.)
    scored = is_test.copy()
    n_overlap = int((is_test & rows["overlap"].values).sum())
    t = rows[scored].copy()
    for k in preds:
        t["ll_" + k] = logloss(t["score"].values, preds[k][scored])
        t["p_" + k] = preds[k][scored]
    yt3 = y3[scored]
    sec = np.column_stack([o3.multiclass_logloss(yt3, p3["OL-two"][scored]) - o3.multiclass_logloss(yt3, p3["OL-B2"][scored]),
                           o3.rps(yt3, p3["OL-two"][scored]) - o3.rps(yt3, p3["OL-B2"][scored])])
    est, lo, hi, se = twoway_bootstrap(t["player"].values, t["opponent"].values,
                                       np.column_stack([t["ll_two"] - t["ll_slow"], t["ll_two"] - t["ll_B2"], sec]),
                                       n_boot=N_BOOT, seed=SEED)
    se1, se3 = se[0], se[1]
    # PREREG section 10 (B): how the two-way bootstrap treats shared games and repeated roles, printed with 2018 counts.
    # Reporting only; the test uses the two-way standard error above.
    _, plo, phi = player_bootstrap(t["player"].values, (t["ll_two"] - t["ll_slow"]).values, n_boot=N_BOOT, seed=SEED)
    sampled = set(t["player"].unique())
    shared = t["opponent"].isin(sampled).values
    dual = len(sampled & set(t["opponent"].unique()))
    dep_line = (f"Dependence (PREREG section 10, B): {shared.sum():,} scored rows ({shared.mean():.2%}) are from games with both "
                f"players sampled (two rows per game, always the same bootstrap weight); {dual:,} of {len(sampled):,} sampled "
                f"players also appear as another sampled player's opponent (one weight per username, whatever the role). "
                f"H1 95% interval two-way [{lo[0]:+.5f}, {hi[0]:+.5f}] vs player-only [{plo[0]:+.5f}, {phi[0]:+.5f}] "
                f"(width ratio {(hi[0] - lo[0]) / (phi[0] - plo[0]):.2f}; for comparison only).")
    # PREREG section 10 (A1): equivalence test on the H1 quantity, secondary, read only if H1 is not supported.
    p_tost = max(1 - norm.cdf((est[0] + TOST_DELTA) / se1), norm.cdf((est[0] - TOST_DELTA) / se1))
    tost_line = (f"Equivalence (secondary; read only if H1 is not supported; PREREG section 10, A1): TOST at "
                 f"Δ = {TOST_DELTA:.1e} nats per game, 90% interval {est[0] - 1.645 * se1:+.5f} to {est[0] + 1.645 * se1:+.5f} "
                 f"(estimate ± 1.645 two-way SE), p = {p_tost:.4f}: "
                 + ("inside (−Δ, +Δ), so any fast-state gain is smaller than Δ." if p_tost < 0.05 else "not shown equivalent."))

    # Secondary (PREREG section 9, not in the Holm family): the H1 quantity under three more conservative end-time rules.
    end_rows = []
    for lab, rule, buf in (("estimated end + 5 min", "finished", 300.0), ("clock-bound end + 1 min", "clockmax", 60.0),
                           ("rating-confirmed, else clock-bound + 1 min", "rating", 60.0)):
        e_alt = end_times(ts, rows["duration_s"].values, rows["base_s"].values, rows["inc_s"].values,
                          rows["n_ply_g"].values, rule="clockmax" if rule == "rating" else rule, buffer_s=buf)
        if rule == "rating":
            e_alt = rating_confirmed_end(grp, ts, rows["elo"].values, rows["rating_change"].values, e_alt)
        Fa = form_features_finished(grp, pos, ts, e_alt, r, [frozen["tau_fast_s"], frozen["tau_slow_s"]])
        pa = {k: np.full(len(rows), np.nan) for k in ("slow", "two")}
        wa = {}
        for pool in POOLS:
            sel = rows["pool"].values == pool
            tr, te = sel & is_train, sel & is_test
            for name, Xm in (("slow", np.column_stack([X2, Fa[:, 1]])), ("two", np.column_stack([X2, Fa]))):
                b_ = fit_logit(Xm[tr], y[tr])
                pa[name][te] = predict_logit(b_, Xm[te])
                if name == "two":
                    wa[pool] = b_[3]
        da = logloss(y[scored], pa["two"][scored]) - logloss(y[scored], pa["slow"][scored])
        ea, la, ha, sa = (float(np.ravel(v)[0]) for v in twoway_bootstrap(t["player"].values, t["opponent"].values, da,
                                                                          n_boot=N_BOOT, seed=SEED))
        end_rows.append((lab, ea, la, ha, sa, wa["Blitz"]))
    end_tab = pd.DataFrame(end_rows, columns=["end-time rule (secondary)", "H1 quantity", "lo", "hi", "se", "Blitz fast weight"])

    # H2: within-player quick - slow post-loss gap, established players, bias-corrected with N_NULL B2 nulls
    t["resid"] = t["score"] - t["p_B2"]
    e = t[t["rd"] < 110]
    h2_raw, h2_lo, h2_hi, h2_se, n_rows = fe_quick_minus_slow(e["resid"], e["loss_streak"], e["idle_s"], e["player"],
                                                      e["opponent"], n_boot=N_BOOT, seed=SEED)
    hist = rows[is_train]
    biases = []
    for s_ in range(N_NULL):
        sim = simulate_null(t, draw_rates(hist, sorted(hist["month"].unique())), np.random.default_rng(s_))
        ok = (t["rd"] < 110).values
        b, _, _, _, _ = fe_quick_minus_slow((sim["score"] - sim["p"]).values[ok], sim["loss_streak"].values[ok],
                                            t["idle_s"].values[ok], t["player"].values[ok], t["opponent"].values[ok],
                                            n_boot=0)
        biases.append(b)
    h2 = h2_raw - np.mean(biases)
    margin = frozen["h1_null_margin"]

    tab = pd.DataFrame([("H1: two-kernel minus slow-only (log-loss)", est[0], lo[0], hi[0], se1),
                        ("H2: within-player post-loss gap, quick minus slow (bias-corrected)", h2,
                         h2_lo - np.mean(biases), h2_hi - np.mean(biases), h2_se),
                        ("H3: two-kernel minus B2 (log-loss)", est[1], lo[1], hi[1], se3)],
                       columns=["hypothesis", "estimate", "lo", "hi", "se"])
    # H1 is tested against the no-form margin: H0 is "gain >= -margin" (a gain no larger than the biggest spurious
    # gain the pipeline produced in the no-form simulation); H2 and H3 against 0.
    tab["null value"] = [-margin, 0.0, 0.0]
    tab["z"] = (tab["estimate"] - tab["null value"]) / tab["se"]
    tab["p one-sided (predicts < 0)"] = norm.cdf(tab["z"])
    order = np.argsort(tab["p one-sided (predicts < 0)"].values)
    adj = np.empty(3)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (3 - rank) * tab["p one-sided (predicts < 0)"].values[i])
        adj[i] = min(1.0, run)
    tab["Holm p"] = adj
    tab["supported (Holm p < 0.05)"] = tab["Holm p"] < 0.05
    tab.loc[0, "supported (Holm p < 0.05)"] = bool(tab.loc[0, "Holm p"] < 0.05 and w_fast["Blitz"] > 0)
    sec_tab = pd.DataFrame([("win/draw/loss (ordered logit): two states minus none, multiclass log-loss", est[2], lo[2], hi[2], se[2]),
                            ("same, ranked probability score", est[3], lo[3], hi[3], se[3])],
                           columns=["secondary", "estimate", "lo", "hi", "se"])
    sec_tab["p one-sided (predicts < 0)"] = norm.cdf(sec_tab["estimate"] / sec_tab["se"])
    L += ["", f"Test rows: {is_test.sum():,}; scored: {scored.sum():,} (all; finished-games-only state, {n_overlap:,} rows "
          f"had an earlier game still running at the start and that game is left out of their state) "
          f"({t['player'].nunique():,} players). H2 rows: {n_rows:,}. "
          f"H2 raw {h2_raw:+.4f}, mechanical bias (mean of {N_NULL} B2 nulls) {np.mean(biases):+.4f} "
          f"(sd across the {N_NULL} nulls {np.std(biases, ddof=1):.4f}; not added to H2's standard error). "
          f"H1 no-form margin {margin:.2e}. Fast-state weights (two-kernel fit): "
          + ", ".join(f"{k} {v:+.3f}" for k, v in w_fast.items()) + " (H1 also needs Blitz > 0).", "",
          "Intervals and standard errors: two-way (player x opponent) bootstrap, 1,000 resamples, seed 0.", "",
          tab.to_markdown(index=False, floatfmt="+.5f"), "", dep_line, "", tost_line, "",
          "Secondary (reported, not in the Holm family):", "",
          sec_tab.to_markdown(index=False, floatfmt="+.5f"), "",
          "End-time sensitivity of the H1 quantity (two states minus slow only; reported, not tested):", "",
          end_tab.to_markdown(index=False, floatfmt="+.5f"), "", stamp(SEED)]
    out = "\n".join(L)
    name = "final_test_DRYRUN.md" if dry_run else "final_test.md"
    with open(os.path.join(ROOT, "results", name), "w") as f:
        f.write(out + "\n")
    print(out)


if __name__ == "__main__":
    main("--dry-run" in sys.argv)
