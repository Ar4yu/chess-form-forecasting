"""CEIL (overnight 30 Nov 2026): a small GRU over each player's recent finished games, added to the B2 logit.
EXPLORATORY (2017 dev), June-December 2017. CPU only, 5 threads.

For row i (player, pool, game start t_i) the input sequence is the player's last N = 32 FINISHED earlier games in the
pool (end_j <= t_i, the paper's primary end-time rule), oldest first, left-padded. Per past game j:
  surprise r_j (score - April-only B2), log(1 + age/60) with age = t_i - t_j, log(1 + gap_j/60) with gap_j = time
  from the game before j to j, the rating gap d_j/400 of game j, white_j, and a "real game" flag.
Head: [last GRU hidden state, d_i/400, white_i, pool one-hot] -> 16 tanh units -> 1 scalar g_i, and
  logit p_i = z_B2(i) + g_i,
where z_B2 is the B2 logit (per pool, fitted on the same months as the GRU). The output layer starts at zero, so the
GRU starts exactly at B2. Loss: cross-entropy on y in {0, 1/2, 1}.

Rolling origins as the paper: for each test month, fit on train with early stopping on the validation month (checked
every EVAL_EVERY steps), then refit from scratch on train + valid for the chosen number of steps (same seed) and
score the test month once.

Usage: python -m scripts.ceiling_gru [--shuffle] [--quick] [--orderless]
  --orderless: the clean order control (each row's past surprises randomly re-ordered within its own window).
Writes data/overnight/ceil/preds_gru.parquet (or preds_gru_shuffled.parquet) and gru_log.json.
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from exploratory.ceiling_features import OUT, POOLS, load_rows
from exploratory.ceiling_lgbm import ORIGINS
from src.data import STUDY_MONTHS
from src.form import end_times, fit_logit

SEED = 0
N = 32
LMAX = N + 40
HID = 32
BATCH = 2048
LR = 2e-3
EVAL_EVERY = 250
MAX_STEPS = 6000
PATIENCE = 4  # evaluations without improvement
VALID_SUB = 300_000
torch.set_num_threads(4)  # 4 + 1 for the report running alongside = 5 cores


def build(shuffle):
    df = pd.read_parquet(os.path.join(OUT, "features_shuffled.parquet" if shuffle else "features.parquet"),
                         columns=["player", "opponent", "game_id", "month", "pool_name", "y", "d", "white", "pool",
                                  "ts", "grp", "r_self"])
    rows = load_rows()
    assert (rows["game_id"].values == df["game_id"].values).all() and (rows["player"].values == df["player"].values).all()
    ts = df["ts"].values
    grp = df["grp"].values
    end = end_times(ts, rows["duration_s"].values, rows["base_s"].values, rows["inc_s"].values, rows["n_ply"].values,
                    rule="finished", buffer_s=0.0)
    n = len(df)
    r = df["r_self"].values.astype(np.float32)  # shuffled within player-pool when shuffle=True (see ceiling_features)
    # per-game static inputs (of game j as a PAST game)
    gap = np.full(n, np.nan)
    same = np.r_[False, grp[1:] == grp[:-1]]
    gap[1:] = ts[1:] - ts[:-1]
    gap[~same] = np.nan
    per_game = np.column_stack([r, np.log1p(np.nan_to_num(gap, nan=86400 * 30) / 60.0) / 5.0,
                                df["d"].values, df["white"].values]).astype(np.float32)
    # index of the k-th most recent finished earlier game (k = 0 most recent), -1 if none
    idx = np.full((n, N), -1, np.int32)
    cnt = np.zeros(n, np.int16)
    for lag in range(1, LMAX + 1):
        i = np.arange(lag, n)
        j = i - lag
        fin = (grp[i] == grp[j]) & (end[j] <= ts[i]) & (cnt[i] < N)
        ii, jj = i[fin], j[fin]
        idx[ii, cnt[ii]] = jj
        cnt[ii] += 1
    idx = idx[:, ::-1].copy()  # oldest first, padding (-1) on the left
    return df, ts, per_game, idx


class Net(nn.Module):
    def __init__(self, d_in=6):
        super().__init__()
        self.gru = nn.GRU(d_in, HID, batch_first=True)
        self.head = nn.Sequential(nn.Linear(HID + 2 + len(POOLS), 16), nn.Tanh(), nn.Linear(16, 1))
        nn.init.zeros_(self.head[2].weight)
        nn.init.zeros_(self.head[2].bias)

    def forward(self, seq, cur):
        _, h = self.gru(seq)
        return self.head(torch.cat([h[0], cur], 1)).squeeze(1)


ORDERLESS = "--orderless" in sys.argv
_PERM_RNG = np.random.default_rng(12345)


def make_batch(rows, ts, per_game, idx, cur):
    ix = idx[rows]  # (b, N)
    real = ix >= 0
    j = np.where(real, ix, 0)
    pg = per_game[j]  # (b, N, 4)
    if ORDERLESS:
        # clean order control: within each row's own past window, the surprises are randomly re-assigned to the past
        # games (ages, gaps, rating gaps stay in place). Past only; padding stays on the left.
        keys = _PERM_RNG.random(ix.shape)
        keys[~real] = -1.0
        order = np.argsort(keys, axis=1)
        pg[..., 0] = np.take_along_axis(pg[..., 0], order, axis=1)
    age = np.log1p(np.maximum(ts[rows][:, None] - ts[j], 0.0) / 60.0) / 10.0
    seq = np.concatenate([pg, age[..., None].astype(np.float32), real[..., None].astype(np.float32)], 2)
    seq[~real] = 0.0
    return torch.from_numpy(seq), torch.from_numpy(cur[rows])


def b2_logit(df, fit):
    y = df["y"].values.astype(float)
    X2 = np.column_stack([df["d"].values.astype(float), df["white"].values.astype(float)])
    pool = df["pool_name"].values
    z = np.zeros(len(df))
    for pl in POOLS:
        f, q = fit & (pool == pl), pool == pl
        b = fit_logit(X2[f], y[f])
        z[q] = b[0] + X2[q] @ b[1:]
    return z.astype(np.float32)


def predict(net, rows, ts, per_game, idx, cur, z):
    out = np.empty(len(rows), np.float32)
    net.eval()
    with torch.no_grad():
        for s in range(0, len(rows), 16384):
            b = rows[s:s + 16384]
            seq, c = make_batch(b, ts, per_game, idx, cur)
            out[s:s + 16384] = net(seq, c).numpy() + z[b]
    net.train()
    return 1 / (1 + np.exp(-out))


def xent(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def train(fit_rows, steps, ts, per_game, idx, cur, z, y, valid_rows=None, t0=0.0, tag=""):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    net = Net()
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    lossf = nn.BCEWithLogitsLoss()
    best = (np.inf, 0, None)
    bad = 0
    hist = []
    for step in range(1, steps + 1):
        b = fit_rows[rng.integers(0, len(fit_rows), BATCH)]
        seq, c = make_batch(b, ts, per_game, idx, cur)
        logit = net(seq, c) + torch.from_numpy(z[b])
        loss = lossf(logit, torch.from_numpy(y[b]))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if valid_rows is not None and step % EVAL_EVERY == 0:
            v = xent(y[valid_rows], predict(net, valid_rows, ts, per_game, idx, cur, z))
            hist.append((step, v))
            print(f"  {tag} step {step}: valid {v:.6f}  ({time.time() - t0:.0f} s)", flush=True)
            if v < best[0] - 1e-7:
                best, bad = (v, step, None), 0
            else:
                bad += 1
                if bad >= PATIENCE:
                    break
    return net, best, hist


def main(shuffle=False, quick=False):
    t0 = time.time()
    df, ts, per_game, idx = build(shuffle)
    print(f"sequences built {time.time() - t0:.0f} s", flush=True)
    y = df["y"].values.astype(np.float32)
    month = df["month"].values
    cur = np.column_stack([df["d"].values, df["white"].values] +
                          [(df["pool"].values == k).astype(np.float32) for k in range(len(POOLS))]).astype(np.float32)
    preds = np.full(len(df), np.nan)
    log = []
    origins = ORIGINS[:1] if quick else ORIGINS
    for t_i, test_m in enumerate(origins):
        train_m = np.isin(month, STUDY_MONTHS[:t_i + 1])
        valid, test = month == STUDY_MONTHS[t_i + 1], month == test_m
        fit = train_m | valid
        rng = np.random.default_rng(SEED)
        vrows = np.flatnonzero(valid)
        vsub = np.sort(rng.choice(vrows, min(VALID_SUB, len(vrows)), replace=False))
        z_tr = b2_logit(df, train_m)
        base_v = xent(y[vsub], 1 / (1 + np.exp(-z_tr[vsub])))
        print(f"{test_m}: B2 valid xent on the subsample {base_v:.6f}", flush=True)
        _, best, hist = train(np.flatnonzero(train_m), 1000 if quick else MAX_STEPS, ts, per_game, idx, cur, z_tr, y, vsub, t0,
                              f"gru{'-shuf' if shuffle else ''} {test_m}")
        steps = best[1]
        z_fit = b2_logit(df, fit)
        if steps == 0:
            p = 1 / (1 + np.exp(-z_fit[test]))
        else:
            net, _, _ = train(np.flatnonzero(fit), steps, ts, per_game, idx, cur, z_fit, y, None, t0)
            p = predict(net, np.flatnonzero(test), ts, per_game, idx, cur, z_fit)
        preds[test] = p
        log.append({"test": test_m, "steps": steps, "valid_xent": best[0], "valid_xent_b2": base_v, "curve": hist})
        print(f"{test_m}: steps {steps}, valid gain over B2 {(best[0] - base_v) * 1e4:+.2f}e-4, test xent "
              f"{xent(y[test], p):.6f}  ({time.time() - t0:.0f} s)", flush=True)
    te = np.isin(month, origins)
    name = "gru_shuffled" if shuffle else ("gru_orderless" if ORDERLESS else "gru")
    out = df.loc[te, ["player", "game_id"]].reset_index(drop=True)
    out[f"p_{name}"] = preds[te]
    if not quick:
        out.to_parquet(os.path.join(OUT, f"preds_{name}.parquet"), index=False)
    json.dump(log, open(os.path.join(OUT, f"{name}_log{'_quick' if quick else ''}.json"), "w"), indent=1)
    print(f"done {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main(shuffle="--shuffle" in sys.argv, quick="--quick" in sys.argv)
