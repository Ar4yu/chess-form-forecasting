"""REP tonight (4 Dec): features for B (who chooses the opening), C (repertoire shape) and D (28-day all-pool state).
EXPLORATORY, 2017 dev only. Pre-specification: results/REP_PROGRESS.md, "Second overnight run".

Everything is built like scripts/rep_openings.py (same compact month tables, same cohort query games, same bucketed
prefix-sum index, same 'finished before the game started' rule: a history game counts only if its end < this start):
  * B: first move m (ply 1) and reply unit U = (m, ply 2) from the streamed `first4` field. Vocabulary and population
    effects from May-June only. Per side and colour: counts per U, and sums of the player's residual minus the pair
    effect (aP) and minus the first-move effect (aF).
  * C: family counts per side and colour at (game start - 30 days), for the repertoire-stability feature. (The family
    counts at the game start are the 3 Dec ones in data/rep/open_sides_full.)
  * D: the all-pool 28-day state sum_k r_k exp(-(t - end_k)/28 d) over the player's earlier finished games (since May).

Usage: python -m scripts.rep_choice moves      # first-two-ply table per month (aligned to the compact tables)
       python -m scripts.rep_choice popeff     # vocabulary + population effects from May-June
       python -m scripts.rep_choice build [k]  # side vectors per bucket
       python -m scripts.rep_choice assemble   # -> data/rep/choice_games_full.parquet
"""
import gc
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from exploratory import rep_openings as ro

assert ro.MODE == "full"
REP = ro.REP
STREAM = os.path.join(REP, "stream")
MOVES = os.path.join(REP, "moves")
SIDES = os.path.join(REP, "choice_sides_full")
NB, SHIFT = ro.NB, ro.SHIFT
POP_MONTHS = ["2017-05", "2017-06"]
TAU_D = 28 * 86400.0
LAG_S = 30 * 86400
K_SHR = json.load(open(os.path.join(REP, "open_shrink_full.json")))["k_fam"]  # 101 games, reused (pre-specified)
ALPHA = 10.0


def hash_names(x):
    return pd.util.hash_array(np.asarray(x, dtype=object), categorize=True).astype(np.uint64)


def moves():
    """Per month: gid_h, m1, m2 (strings) for every game of the compact table (same row order)."""
    os.makedirs(MOVES, exist_ok=True)
    for m in ro.have(ro.HIST_MONTHS):
        fn = os.path.join(MOVES, f"month={m}.parquet")
        if os.path.exists(fn):
            continue
        t0 = time.time()
        pf = pq.ParquetFile(os.path.join(STREAM, f"month={m}", "games.parquet"))
        parts = []
        for b in pf.iter_batches(batch_size=2_000_000, columns=["game_id", "first4"]):
            df = b.to_pandas()
            sp = df["first4"].fillna("").str.split(" ", n=2, expand=True)
            m2 = sp[1] if sp.shape[1] > 1 else pd.Series("", index=df.index)
            parts.append(pd.DataFrame({"gid_h": hash_names(df["game_id"].values), "m1": sp[0].fillna("").values,
                                       "m2": m2.fillna("").values}))
            del df, sp, m2
        M = pd.concat(parts, ignore_index=True).drop_duplicates("gid_h", keep="first")
        g = pd.read_parquet(os.path.join(ro.COMPACT, f"month={m}.parquet"), columns=["gid_h"])
        ix = pd.Index(M["gid_h"].values).get_indexer(g["gid_h"].values)
        assert (ix >= 0).all(), f"{(ix < 0).sum()} compact games without moves in {m}"
        out = pd.DataFrame({"gid_h": g["gid_h"].values, "m1": pd.Categorical(M["m1"].values[ix]),
                            "m2": pd.Categorical(M["m2"].values[ix])})
        out.to_parquet(fn, index=False)
        print(f"{m}: {len(out):,} games, moves aligned ({time.time() - t0:.0f} s)", flush=True)


def vocab():
    fn = os.path.join(REP, "choice_units_full.json")
    if os.path.exists(fn):
        return json.load(open(fn))
    M = pd.concat([pd.read_parquet(os.path.join(MOVES, f"month={m}.parquet"), columns=["m1", "m2"]).astype(str)
                   for m in POP_MONTHS], ignore_index=True)
    s1 = M["m1"].value_counts(normalize=True)
    firsts = [x for x in s1.index if s1[x] >= 0.005 and x != ""] + ["other"]
    m1c = M["m1"].where(M["m1"].isin(firsts[:-1]), "other")
    pair = m1c + " " + M["m2"]
    sp = pair.value_counts(normalize=True)
    keep = [p for p in sp.index if sp[p] >= 0.002 and not p.startswith("other")]
    units = []
    for f in firsts:
        units += sorted([p for p in keep if p.split(" ")[0] == f]) + [f"{f} other"]
    u_m1 = [firsts.index(u.split(" ")[0]) for u in units]
    out = {"firsts": firsts, "units": units, "u_m1": u_m1, "months": POP_MONTHS,
           "first_share": [float(s1.get(f, 0)) for f in firsts[:-1]]}
    json.dump(out, open(fn, "w"), indent=1)
    print(f"{len(firsts)} first moves, {len(units)} reply units", flush=True)
    return out


def codes(m, V=None):
    """Reply-unit code for every game of compact month m (row order of the compact table)."""
    V = V or vocab()
    M = pd.read_parquet(os.path.join(MOVES, f"month={m}.parquet"), columns=["m1", "m2"])
    m1 = M["m1"].astype(str)
    m1 = m1.where(m1.isin(V["firsts"][:-1]), "other")
    pair = m1 + " " + M["m2"].astype(str)
    uix = {u: i for i, u in enumerate(V["units"])}
    c = pair.map(uix)
    fallback = (m1 + " other").map(uix)
    return c.fillna(fallback).astype(np.int16).values


def popeff():
    V = vocab()
    KM, KU = len(V["firsts"]), len(V["units"])
    u_m1 = np.array(V["u_m1"])
    g = pd.concat([ro.read_month(m, ["pool", "r_w"]).assign(u=codes(m, V)) for m in POP_MONTHS], ignore_index=True)
    u, pool, r = g["u"].values.astype(int), g["pool"].values.astype(int), g["r_w"].values.astype(float)
    m1 = u_m1[u]
    effF, effP = np.zeros((3, KM)), np.zeros((3, KU))
    for p in range(3):
        s = pool == p
        nF = np.bincount(m1[s], minlength=KM)
        effF[p] = np.bincount(m1[s], weights=r[s], minlength=KM) / (nF + 200.0)
        dev = r[s] - effF[p][m1[s]]
        nU = np.bincount(u[s], minlength=KU)
        effP[p] = effF[p][u_m1] + np.bincount(u[s], weights=dev, minlength=KU) / (nU + 200.0)
    shF = np.bincount(m1, minlength=KM) / len(g)
    shU = np.bincount(u, minlength=KU) / len(g)
    shU_cond = shU / np.maximum(shF[u_m1], 1e-12)
    out = {"effF": effF.tolist(), "effP": effP.tolist(), "shF": shF.tolist(), "shU_cond": shU_cond.tolist()}
    json.dump(out, open(os.path.join(REP, "choice_popeff_full.json"), "w"))
    for i, f in enumerate(V["firsts"]):
        print(f"first {f:<6} share {shF[i]:.3f}  White residual Blitz {effF[0, i]:+.4f} Bullet {effF[1, i]:+.4f} "
              f"Classical {effF[2, i]:+.4f}", flush=True)
    top = np.argsort(-shU)[:15]
    for j in top:
        print(f"unit {V['units'][j]:<12} share {shU[j]:.3f}  reply effect (White's view) Blitz "
              f"{effP[0, j] - effF[0, u_m1[j]]:+.4f}", flush=True)


def build(buckets):
    V = vocab()
    KU = len(V["units"])
    u_m1 = np.array(V["u_m1"])
    KF = len(ro.units()["families"])
    pe = json.load(open(os.path.join(REP, "choice_popeff_full.json")))
    effF, effP = np.array(pe["effF"]), np.array(pe["effP"])
    Q = ro.query_games()
    need = np.unique(np.concatenate([Q["wh"].values, Q["bh"].values]))
    os.makedirs(SIDES, exist_ok=True)
    hm = ro.have(ro.HIST_MONTHS)
    for k in buckets:
        t0 = time.time()
        parts = []
        for m in hm:
            g = ro.read_month(m, ["gid_h", "wh", "bh", "ts", "end", "pool", "fam", "r_w"])
            u = codes(m, V).astype(np.int64)
            pool = g["pool"].values.astype(int)
            rw = g["r_w"].values.astype(np.float64)
            adjP = rw - effP[pool, u]
            adjF = rw - effF[pool, u_m1[u]]
            for col, colour, sgn in (("wh", 1, 1.0), ("bh", 0, -1.0)):
                pid = g[col].values
                s = (pid % NB == k) & np.isin(pid, need)
                parts.append(pd.DataFrame({"pid": pid[s], "colour": np.int8(colour), "end": g["end"].values[s],
                                           "fam": g["fam"].values[s], "u": u[s].astype(np.int16),
                                           "r": (sgn * rw[s]).astype(np.float32),
                                           "aP": (sgn * adjP[s]).astype(np.float32),
                                           "aF": (sgn * adjF[s]).astype(np.float32), "gid_h": g["gid_h"].values[s]}))
            del g, u, adjP, adjF
        H = pd.concat(parts, ignore_index=True)
        del parts
        H = H.drop_duplicates(["gid_h", "pid"], keep="first")
        upid, pidx = np.unique(H["pid"].values, return_inverse=True)
        end = np.clip(H["end"].values.astype(np.int64), 0, (1 << SHIFT) - 1)
        col = H["colour"].values.astype(np.int64)
        print(f"  bucket {k}: {len(H):,} history rows, {len(upid):,} players ({time.time() - t0:.0f} s)", flush=True)

        def index(group, vals):
            key = (group << SHIFT) | end
            o = np.argsort(key, kind="stable")
            return key[o], [np.concatenate([[0.0], np.cumsum(v[o].astype(np.float64))]) for v in vals]

        P64 = pidx.astype(np.int64)
        k_cu, (P_aP, P_aF) = index((P64 * 2 + col) * KU + H["u"].values.astype(np.int64), [H["aP"].values, H["aF"].values])
        k_cf, _ = index((P64 * 2 + col) * KF + H["fam"].values.astype(np.int64), [])
        k_a, (P_e,) = index(P64, [H["r"].values.astype(np.float64) * np.exp(end / TAU_D)])
        del H, col, end, P64
        gc.collect()
        for side, cname, colour in (("w", "wh", 1), ("b", "bh", 0)):
            q = Q[Q[cname].values % NB == k]
            qp = np.searchsorted(upid, q[cname].values)
            assert (upid[qp] == q[cname].values).all()
            t = q["ts"].values.astype(np.int64)
            tl = np.maximum(t - LAG_S, 0)
            qa = qp.astype(np.int64)
            lo = np.searchsorted(k_a, qa << SHIFT)
            hi = np.searchsorted(k_a, (qa << SHIFT) | t)
            s28 = np.exp(-t / TAU_D) * (P_e[hi] - P_e[lo])
            qc = qa * 2 + colour
            nu = np.zeros((len(q), KU), np.uint16)
            aP = np.zeros((len(q), KU), np.float32)
            aF = np.zeros((len(q), KU), np.float32)
            for j in range(KU):
                gg = qc * KU + j
                lo = np.searchsorted(k_cu, gg << SHIFT)
                hi = np.searchsorted(k_cu, (gg << SHIFT) | t)
                nu[:, j] = np.minimum(hi - lo, 65535)
                aP[:, j] = P_aP[hi] - P_aP[lo]
                aF[:, j] = P_aF[hi] - P_aF[lo]
            nfl = np.zeros((len(q), KF), np.uint16)
            for f in range(KF):
                gg = qc * KF + f
                nfl[:, f] = np.minimum(np.searchsorted(k_cf, (gg << SHIFT) | tl) - np.searchsorted(k_cf, gg << SHIFT), 65535)
            np.save(os.path.join(SIDES, f"nu_{side}_{k}.npy"), nu)
            np.save(os.path.join(SIDES, f"aP_{side}_{k}.npy"), aP)
            np.save(os.path.join(SIDES, f"aF_{side}_{k}.npy"), aF)
            np.save(os.path.join(SIDES, f"nfl_{side}_{k}.npy"), nfl)
            pd.DataFrame({"gid_h": q["gid_h"].values, "s28": s28.astype(np.float32)}).to_parquet(
                os.path.join(SIDES, f"meta_{side}_{k}.parquet"), index=False)
            print(f"  bucket {k} side {side}: {len(q):,} queries ({time.time() - t0:.0f} s)", flush=True)
        del k_cu, P_aP, P_aF, k_cf, k_a, P_e
        gc.collect()


def aligned(side, gids, names=("nu", "aP", "aF", "nfl")):
    pos = pd.Series(np.arange(len(gids)), index=gids)
    out = {}
    for k in range(NB):
        Mk = pd.read_parquet(os.path.join(SIDES, f"meta_{side}_{k}.parquet"))
        idx = pos.reindex(Mk["gid_h"].values).values
        ok = ~np.isnan(idx)
        ii = idx[ok].astype(np.int64)
        for nm in names:
            arr = np.load(os.path.join(SIDES, f"{nm}_{side}_{k}.npy"), mmap_mode="r")
            if nm not in out:
                out[nm] = np.zeros((len(gids), arr.shape[1]), arr.dtype)
            out[nm][ii] = arr[ok]
        out.setdefault("s28", np.zeros(len(gids), np.float32))[ii] = Mk["s28"].values[ok]
    return out


def family_counts(side, gids, KF):
    """The 3 Dec family counts at the game start (data/rep/open_sides_full), counts only, aligned to gids."""
    pos = pd.Series(np.arange(len(gids)), index=gids)
    n_out = np.zeros((len(gids), KF), np.uint16)
    N_c = np.zeros(len(gids), np.int32)
    for k in range(NB):
        Mk = pd.read_parquet(os.path.join(ro.SIDES, f"meta_{side}_{k}.parquet"), columns=["gid_h", "N_c"])
        idx = pos.reindex(Mk["gid_h"].values).values
        ok = ~np.isnan(idx)
        ii = idx[ok].astype(np.int64)
        n_out[ii] = np.load(os.path.join(ro.SIDES, f"n_{side}_{k}.npy"), mmap_mode="r")[ok]
        N_c[ii] = Mk["N_c"].values[ok]
    return pd.DataFrame({"N_c": N_c}), n_out


def assemble():
    V = vocab()
    KM, KU = len(V["firsts"]), len(V["units"])
    u_m1 = np.array(V["u_m1"])
    Mm = np.zeros((KU, KM))
    Mm[np.arange(KU), u_m1] = 1.0
    pe = json.load(open(os.path.join(REP, "choice_popeff_full.json")))
    effF, effP = np.array(pe["effF"]), np.array(pe["effP"])
    piF, piU = np.maximum(np.array(pe["shF"]), 1e-6), np.maximum(np.array(pe["shU_cond"]), 1e-6)
    KF = len(ro.units()["families"])
    pi = np.maximum(np.array(json.load(open(os.path.join(REP, "open_popeff_full.json")))["share"]), 1e-5)
    Q = ro.query_games().drop_duplicates("gid_h").reset_index(drop=True)
    gids = Q["gid_h"].values
    W, B = aligned("w", gids, ("nu", "aF", "nfl")), aligned("b", gids, ("nu", "aP", "nfl"))
    Mw, nw = family_counts("w", gids, KF)
    Mb, nb = family_counts("b", gids, KF)
    pool = Q["pool"].values.astype(int)
    m1_act = u_m1[np.concatenate([codes(m, V)[ro.read_month(m, ["game_id"])["game_id"].notna().values]
                                  for m in ro.have(ro.QUERY_MONTHS)])]
    # the line above follows query_games() row order (months in order, cohort games), before drop_duplicates
    m1_act = m1_act[~ro.query_games()["gid_h"].duplicated().values]
    cols = {}
    CH = 400_000
    for st in range(0, len(Q), CH):
        sl = slice(st, st + CH)
        nWu, nBu = W["nu"][sl].astype(float), B["nu"][sl].astype(float)
        nWm, nBm = nWu @ Mm, nBu @ Mm
        NWc = nWm.sum(1, keepdims=True)
        PWm = (nWm + ALPHA * piF) / (NWc + ALPHA)
        PBu = (nBu + ALPHA * piU) / (nBm[:, u_m1] + ALPHA)
        wU = PWm[:, u_m1] * PBu
        eF, eP = effF[pool[sl]], effP[pool[sl]]
        ii = np.arange(len(nWu))
        c = {
            "b_e1W": (PWm * eF).sum(1),
            "b_e2W": (wU * (eP - eF[:, u_m1])).sum(1),
            "b_rhoW": (PWm * ((W["aF"][sl].astype(float) @ Mm) / (nWm + K_SHR))).sum(1),
            "b_rhoB": (wU * (B["aP"][sl].astype(float) / (nBu + K_SHR))).sum(1),
            "b_pw_top_hit": (PWm.argmax(1) == m1_act[sl]).astype(float),
            "b_pw_logp": np.log(PWm[ii, m1_act[sl]]),
            "d_s28W": W["s28"][sl], "d_s28B": B["s28"][sl],
        }
        # C: repertoire shape per side (families), using the 3 Dec family counts at the game start
        NW, NB_ = Mw["N_c"].values[sl].astype(float), Mb["N_c"].values[sl].astype(float)
        n_w, n_b = nw[sl].astype(float), nb[sl].astype(float)
        PW = (n_w + ALPHA * pi) / (NW[:, None] + ALPHA)
        PB = (n_b + ALPHA * pi) / (NB_[:, None] + ALPHA)
        PG = PW * PB / pi
        PG /= PG.sum(1, keepdims=True)
        for sd, n_, N_, nl in (("W", n_w, NW, W["nfl"][sl].astype(float)), ("B", n_b, NB_, B["nfl"][sl].astype(float))):
            sh = np.where(N_[:, None] > 0, n_ / np.maximum(N_[:, None], 1), 0.0)
            c[f"c_ent{sd}"] = -(np.where(sh > 0, sh * np.log(np.maximum(sh, 1e-12)), 0)).sum(1)
            c[f"c_main{sd}"] = sh.max(1)
            c[f"c_off{sd}"] = (PG * (sh < 0.05)).sum(1) * (N_ > 0)
            rec = np.maximum(n_ - nl, 0)
            Nr, No = rec.sum(1), nl.sum(1)
            tv = 0.5 * np.abs(rec / np.maximum(Nr, 1)[:, None] - nl / np.maximum(No, 1)[:, None]).sum(1)
            ok = (Nr >= 5) & (No >= 5)
            c[f"c_stab{sd}"] = np.where(ok, 1 - tv, np.nan)
            c[f"c_hasstab{sd}"] = ok.astype(float)
        for kk, v in c.items():
            cols.setdefault(kk, []).append(np.asarray(v, dtype=np.float32))
        print(f"  assembled {min(st + CH, len(Q)):,}/{len(Q):,}", flush=True)
    G = pd.DataFrame({kk: np.concatenate(v) for kk, v in cols.items()})
    G["game_id"] = Q["game_id"].values
    G.to_parquet(os.path.join(REP, "choice_games_full.parquet"), index=False)
    print(f"wrote choice_games_full.parquet: {len(G):,} games; expected first move top-1 hit "
          f"{G['b_pw_top_hit'].mean():.3f}, mean log P(actual first move) {G['b_pw_logp'].mean():.3f} "
          f"(population only {np.log(piF[m1_act]).mean():.3f}); stability defined W {G['c_hasstabW'].mean():.2%}",
          flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "moves":
        moves()
    elif cmd == "popeff":
        vocab()
        popeff()
    elif cmd == "build":
        build([int(x) for x in sys.argv[2:]] or list(range(NB)))
    elif cmd == "assemble":
        assemble()
