"""Baselines for the next game's score, and the scoring rules.

The target is the score: 1 win, 0.5 draw, 0 loss. Log-loss uses the fractional target:
    loss = -[s * log(p) + (1 - s) * log(1 - p)]
so a draw is scored as half a win and half a loss. Logistic regression is fit the same way:
each draw becomes two rows (y=1 with weight 0.5, y=0 with weight 0.5).
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

EPS = 1e-6
C_GRID = [0.01, 0.1, 1.0, 10.0]


def log_loss_rows(score, p):
    p = np.clip(p, EPS, 1 - EPS)
    return -(score * np.log(p) + (1 - score) * np.log(1 - p))


def brier_rows(score, p):
    return (p - score) ** 2


def b2_features(df):
    """Course baseline: rating difference (in units of 400 points) and colour."""
    return np.column_stack([df["diff"].values / 400.0, df["is_white"].values])


def b3_features(df):
    """B2 plus naive form: signed streak (wins positive, losses negative, capped at 6),
    mean score-minus-Elo-expectation over the last 5 games, and whether there is any history."""
    return np.column_stack([
        df["diff"].values / 400.0,
        df["is_white"].values,
        df["signed_streak"].values / 6.0,
        df["last5_resid"].values,
        (df["n_prev_pool"].values > 0).astype(float),
    ])


def _expand_draws(X, score):
    """Duplicate rows so logistic regression minimises the fractional-target log-loss."""
    y = np.concatenate([np.ones(len(score)), np.zeros(len(score))])
    w = np.concatenate([score, 1 - score])
    keep = w > 0
    return np.vstack([X, X])[keep], y[keep], w[keep]


class PoolLogit:
    """Logistic regression of score on features, either one model for all pools or one per pool."""

    def __init__(self, features, C=1.0, per_pool=True):
        self.features, self.C, self.per_pool = features, C, per_pool
        self.models = {}

    def fit(self, df):
        groups = df.groupby("pool") if self.per_pool else [("all", df)]
        for name, part in groups:
            X, y, w = _expand_draws(self.features(part), part["score"].values)
            m = LogisticRegression(C=self.C, max_iter=1000)
            m.fit(X, y, sample_weight=w)
            self.models[name] = m
        return self

    def predict(self, df):
        p = np.full(len(df), np.nan)
        if not self.per_pool:
            return self.models["all"].predict_proba(self.features(df))[:, 1]
        for name, idx in df.groupby("pool").indices.items():
            model = self.models.get(name)
            if model is None:  # pool unseen in training: fall back to raw Elo
                p[idx] = df["p_elo"].values[idx]
            else:
                p[idx] = model.predict_proba(self.features(df.iloc[idx]))[:, 1]
        return p


def select_and_fit(features, train, valid):
    """Choose C and per-pool vs pooled on the validation month, then refit on train + valid."""
    best = None
    for per_pool in (True, False):
        for C in C_GRID:
            m = PoolLogit(features, C=C, per_pool=per_pool).fit(train)
            loss = log_loss_rows(valid["score"].values, m.predict(valid)).mean()
            if best is None or loss < best[0]:
                best = (loss, C, per_pool)
    _, C, per_pool = best
    model = PoolLogit(features, C=C, per_pool=per_pool).fit(pd.concat([train, valid]))
    return model, {"C": C, "per_pool": per_pool, "valid_logloss": best[0]}
