"""REP part C: opening repertoire features (EXPLORATORY, 2017 dev).

For every cohort game from July 2017 on, and for BOTH sides of it, the side's repertoire state is built from that
player's own earlier study-pool games that had FINISHED before this game started (end = start + clock used, the
project's 'finished' rule; history from 1 May 2017, from the streamed raw dumps, so it includes games against anyone):
  N_c        number of earlier games with the colour they have in this game
  n_c[f]     of which in opening family f (69 families + Other, from the [Opening] header)
  a_c[f]     sum over those games of the player's residual minus the population effect of f (player's view)
  N_all, R_all  all earlier games and the sum of the player's residuals (score minus April-fit B2 expected score)

The population effect of family f (White's mean residual, per pool, shrunk) and the population family shares are
estimated on May-June 2017 only, so nothing from a test month (August-December) or later enters any feature.

Build is bucketed by a hash of the username (NB buckets) so the ~100M-row history never sits in memory at once.

Usage: python -m scripts.rep_openings popeff        # population effects from May-June
       python -m scripts.rep_openings build [k ...]  # side vectors for buckets k (default all)
       python -m scripts.rep_openings assemble       # per-row features -> data/rep/open_features.parquet
"""
import gc
import glob
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

WT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REP = os.path.join(WT, "data", "rep")
COMPACT = os.path.join(REP, "compact")
NB = 4
# MODE 'full': history from May, population effects May-June, fit from July, test August-December.
# MODE 'early' (fallback while May-July were still streaming): history from August, population effects August,
# fit from September, test October-December.
MODE = os.environ.get("REP_C_MODE", "full")
if MODE == "full":
    HIST_MONTHS = ["2017-05", "2017-06", "2017-07", "2017-08", "2017-09", "2017-10", "2017-11", "2017-12"]
    QUERY_MONTHS = ["2017-07", "2017-08", "2017-09", "2017-10", "2017-11", "2017-12"]
    POP_MONTHS = ["2017-05", "2017-06"]
else:
    HIST_MONTHS = ["2017-08", "2017-09", "2017-10", "2017-11", "2017-12"]
    QUERY_MONTHS = ["2017-09", "2017-10", "2017-11", "2017-12"]
    POP_MONTHS = ["2017-08"]
SIDES = os.path.join(REP, f"open_sides_{MODE}")
SHIFT = 25  # times (s since 1 Apr 2017) < 2^25


def units(fam_min=0.002):
    """Families with >= 0.2% of the POP_MONTHS games (fit-only months), the rest -> 'Other'. Cached per mode."""
    fn = os.path.join(REP, f"opening_units_{MODE}.json")
    if os.path.exists(fn):
        return json.load(open(fn))
    vc = pd.concat([pd.read_parquet(os.path.join(COMPACT, f"month={m}.parquet"), columns=["fam_name"])["fam_name"]
                    .astype(str) for m in have(POP_MONTHS)]).value_counts(normalize=True)
    fams = sorted(vc[vc >= fam_min].index) + ["Other"]
    out = {"families": fams, "share_covered": float(vc[vc >= fam_min].sum()), "months": have(POP_MONTHS)}
    json.dump(out, open(fn, "w"), indent=1)
    print(f"{len(fams) - 1} families (+Other) cover {out['share_covered']:.1%} of {out['months']} games", flush=True)
    return out


def read_month(m, cols):
    """Compact month with the opening family coded by this mode's units."""
    fams = units()["families"]
    g = pd.read_parquet(os.path.join(COMPACT, f"month={m}.parquet"), columns=[c for c in cols if c != "fam"] +
                        (["fam_name"] if "fam" in cols else []))
    if "fam" in cols:
        c = pd.Categorical(g["fam_name"].astype(str), categories=fams).codes.astype(np.int16)
        c[c < 0] = len(fams) - 1
        g["fam"] = c
        g = g.drop(columns="fam_name")
    return g


def have(months):
    return [m for m in months if os.path.exists(os.path.join(COMPACT, f"month={m}.parquet"))]


def popeff():
    U = units()
    KF = len(U["families"])
    ms = have(POP_MONTHS)
    g = pd.concat([read_month(m, ["pool", "fam", "r_w"]) for m in ms])
    out = {"months": ms, "families": U["families"]}
    share = np.bincount(g["fam"].values, minlength=KF) / len(g)
    out["share"] = share.tolist()
    eff = np.zeros((3, KF))
    for p in range(3):
        s = g["pool"].values == p
        n = np.bincount(g["fam"].values[s], minlength=KF)
        sm = np.bincount(g["fam"].values[s], weights=g["r_w"].values[s].astype(float), minlength=KF)
        eff[p] = sm / (n + 200.0)  # shrink rare families toward 0 (= what rating + colour already predict)
    out["eff"] = eff.tolist()
    json.dump(out, open(os.path.join(REP, f"open_popeff_{MODE}.json"), "w"))
    top = np.argsort(-share)[:12]
    for f in top:
        print(f"{U['families'][f]:<32} share {share[f]:.3f}  White residual Blitz {eff[0, f]:+.4f} "
              f"Bullet {eff[1, f]:+.4f} Classical {eff[2, f]:+.4f}")


def query_games():
    """Cohort games (both sides) from QUERY_MONTHS: gid_h, wh, bh, ts, fam, pool."""
    qs = []
    for m in have(QUERY_MONTHS):
        t = read_month(m, ["gid_h", "game_id", "wh", "bh", "ts", "fam", "pool", "month"])
        qs.append(t[t["game_id"].notna()])
    return pd.concat(qs, ignore_index=True)


def build(buckets):
    U = units()
    KF = len(U["families"])
    pe = json.load(open(os.path.join(REP, f"open_popeff_{MODE}.json")))
    eff = np.array(pe["eff"])
    Q = query_games()
    need = np.unique(np.concatenate([Q["wh"].values, Q["bh"].values]))
    os.makedirs(SIDES, exist_ok=True)
    hm = have(HIST_MONTHS)
    print(f"history months {hm}; {len(Q):,} cohort query games; {len(need):,} players needed", flush=True)
    for k in buckets:
        t0 = time.time()
        parts = []
        for m in hm:
            g = read_month(m, ["gid_h", "wh", "bh", "ts", "end", "pool", "fam", "r_w"])
            adj_w = g["r_w"].values - eff[g["pool"].values, g["fam"].values]
            for col, colour, sgn in (("wh", 1, 1.0), ("bh", 0, -1.0)):
                pid = g[col].values
                s = (pid % NB == k)
                s &= np.isin(pid, need)
                parts.append(pd.DataFrame({"pid": pid[s], "colour": np.int8(colour), "end": g["end"].values[s],
                                           "fam": g["fam"].values[s], "r": (sgn * g["r_w"].values[s]).astype(np.float32),
                                           "adj": (sgn * adj_w[s]).astype(np.float32), "gid_h": g["gid_h"].values[s]}))
            del g
        H = pd.concat(parts, ignore_index=True)
        del parts
        # duplicates of a game id across month files: keep the first (as scripts.opp_expand does)
        H = H.drop_duplicates(["gid_h", "pid"], keep="first")
        upid, pidx = np.unique(H["pid"].values, return_inverse=True)
        end = np.clip(H["end"].values.astype(np.int64), 0, (1 << SHIFT) - 1)
        col = H["colour"].values.astype(np.int64)
        fam = H["fam"].values.astype(np.int64)
        print(f"  bucket {k}: {len(H):,} history rows, {len(upid):,} players ({time.time() - t0:.0f} s)", flush=True)

        def index(group, vals):
            key = (group << SHIFT) | end
            o = np.argsort(key, kind="stable")
            ks = key[o]
            P = [np.concatenate([[0.0], np.cumsum(v[o].astype(np.float64))]) for v in vals]
            return ks, P

        g_cf = (pidx.astype(np.int64) * 2 + col) * KF + fam
        k_cf, (P_cf,) = index(g_cf, [H["adj"].values])
        g_c = pidx.astype(np.int64) * 2 + col
        k_c, _ = index(g_c, [])
        g_a = pidx.astype(np.int64)
        k_a, (P_a,) = index(g_a, [H["r"].values])
        del H, g_cf, g_c, g_a, end, col, fam
        gc.collect()
        for side, col, colour in (("w", "wh", 1), ("b", "bh", 0)):
            q = Q[Q[col].values % NB == k]
            qp = np.searchsorted(upid, q[col].values)
            assert (upid[qp] == q[col].values).all()
            t = q["ts"].values.astype(np.int64)
            qa = qp.astype(np.int64)
            lo = np.searchsorted(k_a, qa << SHIFT)
            hi = np.searchsorted(k_a, (qa << SHIFT) | t)
            N_all, R_all = hi - lo, P_a[hi] - P_a[lo]
            qc = qa * 2 + colour
            N_c = np.searchsorted(k_c, (qc << SHIFT) | t) - np.searchsorted(k_c, qc << SHIFT)
            n = np.zeros((len(q), KF), np.uint16)
            a = np.zeros((len(q), KF), np.float32)
            for f in range(KF):
                gg = qc * KF + f
                lo = np.searchsorted(k_cf, gg << SHIFT)
                hi = np.searchsorted(k_cf, (gg << SHIFT) | t)
                n[:, f] = np.minimum(hi - lo, 65535)
                a[:, f] = P_cf[hi] - P_cf[lo]
            out = pd.DataFrame({"gid_h": q["gid_h"].values, "N_all": N_all.astype(np.int32),
                                "R_all": R_all.astype(np.float32), "N_c": N_c.astype(np.int32)})
            np.save(os.path.join(SIDES, f"n_{side}_{k}.npy"), n)
            np.save(os.path.join(SIDES, f"a_{side}_{k}.npy"), a)
            out.to_parquet(os.path.join(SIDES, f"meta_{side}_{k}.parquet"), index=False)
            print(f"  bucket {k} side {side}: {len(q):,} queries ({time.time() - t0:.0f} s)", flush=True)
        del k_cf, P_cf, k_c, k_a, P_a
        gc.collect()


def load_sides(side):
    metas, ns, as_ = [], [], []
    for k in range(NB):
        metas.append(pd.read_parquet(os.path.join(SIDES, f"meta_{side}_{k}.parquet")))
        ns.append(np.load(os.path.join(SIDES, f"n_{side}_{k}.npy")))
        as_.append(np.load(os.path.join(SIDES, f"a_{side}_{k}.npy")))
    M = pd.concat(metas, ignore_index=True)
    return M, np.concatenate(ns), np.concatenate(as_)


def load_sides_aligned(side, gids, KF):
    """Side vectors placed in the order of gids (unique), one bucket at a time from memory-mapped files, so peak
    memory is the final arrays plus one bucket."""
    pos = pd.Series(np.arange(len(gids)), index=gids)
    n_out = np.zeros((len(gids), KF), np.uint16)
    a_out = np.zeros((len(gids), KF), np.float32)
    meta = {c: np.zeros(len(gids), dt) for c, dt in (("N_all", np.int32), ("R_all", np.float32), ("N_c", np.int32))}
    for k in range(NB):
        Mk = pd.read_parquet(os.path.join(SIDES, f"meta_{side}_{k}.parquet"))
        idx = pos.reindex(Mk["gid_h"].values).values
        ok = ~np.isnan(idx)
        ii = idx[ok].astype(np.int64)
        n_out[ii] = np.load(os.path.join(SIDES, f"n_{side}_{k}.npy"), mmap_mode="r")[ok]
        a_out[ii] = np.load(os.path.join(SIDES, f"a_{side}_{k}.npy"), mmap_mode="r")[ok]
        for c in meta:
            meta[c][ii] = Mk[c].values[ok]
    return pd.DataFrame(meta), n_out, a_out


def assemble(alpha=10.0, k_fam=None, k_all=None):
    """Per cohort game, both sides' vectors -> scalar features for each cohort row (player's view).

    Expected opening (pre-game): P_W(f) = (n_W[f] + alpha*pi_f)/(N_W + alpha) from White's past games as White,
    P_B likewise from Black's past games as Black, combined as P_game ∝ P_W * P_B / pi (two independent
    'experts' with the same population prior pi). Shrinkage constants k_fam, k_all by method of moments on July.
    """
    U = units()
    KF = len(U["families"])
    pe = json.load(open(os.path.join(REP, f"open_popeff_{MODE}.json")))
    pi = np.maximum(np.array(pe["share"]), 1e-5)
    eff = np.array(pe["eff"])
    Q = query_games().drop_duplicates("gid_h").reset_index(drop=True)
    Mw, nw, aw = load_sides_aligned("w", Q["gid_h"].values, KF)
    Mb, nb, ab = load_sides_aligned("b", Q["gid_h"].values, KF)
    fam = Q["fam"].values.astype(int)
    pool = Q["pool"].values.astype(int)
    # shrinkage constants (method of moments on July rows with >= 20 games in the family)
    jul = (Q["month"].values == QUERY_MONTHS[0])
    if k_fam is None:
        nn = nw[jul].astype(float).ravel()
        aa = aw[jul].astype(float).ravel()
        s = nn >= 20
        means = aa[s] / nn[s]
        sig2 = 0.17  # per-game variance of the score residual (draws ~ 0.17-0.2)
        tau2 = max(np.var(means) - np.mean(sig2 / nn[s]), 1e-6)
        k_fam = sig2 / tau2
        nn, aa = Mw["N_all"].values[jul].astype(float), Mw["R_all"].values[jul].astype(float)
        s = nn >= 50
        means = aa[s] / nn[s]
        tau2a = max(np.var(means) - np.mean(sig2 / nn[s]), 1e-6)
        k_all = sig2 / tau2a
    print(f"shrinkage: k_fam {k_fam:.0f} games, k_all {k_all:.0f} games", flush=True)
    feats = {}
    CH = 400_000
    cols = {}
    for st in range(0, len(Q), CH):
        sl = slice(st, st + CH)
        NW, NB_ = Mw["N_c"].values[sl].astype(float), Mb["N_c"].values[sl].astype(float)
        n_w, n_b = nw[sl].astype(float), nb[sl].astype(float)
        PW = (n_w + alpha * pi) / (NW[:, None] + alpha)
        PB = (n_b + alpha * pi) / (NB_[:, None] + alpha)
        PG = PW * PB / pi
        PG /= PG.sum(1, keepdims=True)
        e = eff[pool[sl]]                      # population White effect per family, this pool
        shW = np.where(NW[:, None] > 0, n_w / np.maximum(NW[:, None], 1), 0.0)
        shB = np.where(NB_[:, None] > 0, n_b / np.maximum(NB_[:, None], 1), 0.0)
        rW = aw[sl] / (n_w + k_fam)            # White's shrunk family residual (White's view), as White
        rB = ab[sl] / (n_b + k_fam)            # Black's, Black's view, as Black
        f = fam[sl]
        ii = np.arange(len(f))
        c = {
            "pg_top_hit": (PG.argmax(1) == f).astype(float),
            "pg_logp_actual": np.log(PG[ii, f]),
            # C1 population (White's view; flipped to the player's view later)
            "c1_pre_W": (PG * e).sum(1), "c1_aft_W": e[ii, f],
            # C2 familiarity per side
            "c2_pre_famW": (PG * shW).sum(1), "c2_pre_famB": (PG * shB).sum(1),
            "c2_pre_oobW": (PG * (n_w == 0)).sum(1) * (NW > 0), "c2_pre_oobB": (PG * (n_b == 0)).sum(1) * (NB_ > 0),
            "c2_aft_famW": shW[ii, f], "c2_aft_famB": shB[ii, f],
            "c2_aft_oobW": ((n_w[ii, f] == 0) & (NW > 0)).astype(float),
            "c2_aft_oobB": ((n_b[ii, f] == 0) & (NB_ > 0)).astype(float),
            "c2_logNW": np.log1p(NW), "c2_logNB": np.log1p(NB_),
            "c2_entW": -(np.where(shW > 0, shW * np.log(np.maximum(shW, 1e-12)), 0)).sum(1),
            "c2_entB": -(np.where(shB > 0, shB * np.log(np.maximum(shB, 1e-12)), 0)).sum(1),
            # C3/C4 personal (each side's own view)
            "c3_allW": Mw["R_all"].values[sl] / (Mw["N_all"].values[sl] + k_all),
            "c3_allB": Mb["R_all"].values[sl] / (Mb["N_all"].values[sl] + k_all),
            "c3_pre_W": (PG * rW).sum(1), "c3_pre_B": (PG * rB).sum(1),
            "c3_aft_W": rW[ii, f], "c3_aft_B": rB[ii, f],
            "c4_pre_int": (PG * rW * rB).sum(1),
        }
        for kk, v in c.items():
            cols.setdefault(kk, []).append(v.astype(np.float32))
        print(f"  assembled {min(st + CH, len(Q)):,}/{len(Q):,}", flush=True)
    G = pd.DataFrame({kk: np.concatenate(v) for kk, v in cols.items()})
    G["game_id"] = Q["game_id"].values
    G["fam"] = fam
    G["NW"], G["NB"] = Mw["N_c"].values, Mb["N_c"].values
    G.to_parquet(os.path.join(REP, f"open_games_{MODE}.parquet"), index=False)
    json.dump({"k_fam": float(k_fam), "k_all": float(k_all), "alpha": alpha},
              open(os.path.join(REP, f"open_shrink_{MODE}.json"), "w"))
    print(f"wrote open_games.parquet: {len(G):,} games; P_game top-1 hit rate {G['pg_top_hit'].mean():.3f}, "
          f"mean log P(actual) {G['pg_logp_actual'].mean():.3f} (population-only: "
          f"{np.mean(np.log(pi[fam])):.3f})", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "popeff":
        popeff()
    elif sys.argv[1] == "build":
        build([int(x) for x in sys.argv[2:]] or list(range(NB)))
    elif sys.argv[1] == "assemble":
        assemble()
