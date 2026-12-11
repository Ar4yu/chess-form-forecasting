"""Three-outcome (loss / draw / win) forecasts: an ordered logit and a multinomial logit, with their scores.

Classes: 0 = loss, 1 = draw, 2 = win (from the player's point of view).

Ordered logit (proportional odds): a latent strength eta = X b; the outcome is a loss if the latent result falls below
cut c1, a draw between c1 and c2, a win above c2:
    P(loss) = s(c1 - eta),  P(draw) = s(c2 - eta) - s(c1 - eta),  P(win) = 1 - s(c2 - eta),   s = logistic.
c2 = c1 + exp(d) keeps the cuts in order. The draw band has a fixed width, so P(draw) is largest for an even game and
cannot depend on the rating level unless a feature is added.

Multinomial logit: P(class k) proportional to exp(X w_k), with w_loss = 0. Each outcome gets its own coefficients, so
P(draw) can rise with the rating level and fall with the size of the rating gap.

Both are fitted by maximum likelihood with L-BFGS and exact gradients.
"""
import numpy as np
from scipy.optimize import minimize


def _sig(z):
    return 1.0 / (1.0 + np.exp(-z))


def classes(score):
    return np.where(score == 0.0, 0, np.where(score == 0.5, 1, 2))


def fit_ordered(X, y):
    n, p = X.shape
    Y = np.eye(3)[y]

    def nll(theta):
        b, c1, d = theta[:p], theta[p], theta[p + 1]
        c2 = c1 + np.exp(d)
        eta = X @ b
        F1, F2 = _sig(c1 - eta), _sig(c2 - eta)
        f1, f2 = F1 * (1 - F1), F2 * (1 - F2)
        P = np.clip(np.column_stack([F1, F2 - F1, 1 - F2]), 1e-12, None)
        ll = -(Y * np.log(P)).sum() / n
        # derivatives of log P_k with respect to eta, c1 and c2, for the observed class
        dEta = np.column_stack([-f1 / P[:, 0], (f1 - f2) / P[:, 1], f2 / P[:, 2]])
        dC1 = np.column_stack([f1 / P[:, 0], -f1 / P[:, 1], np.zeros(n)])
        dC2 = np.column_stack([np.zeros(n), f2 / P[:, 1], -f2 / P[:, 2]])
        g_eta = (Y * dEta).sum(1)
        g_c1 = (Y * dC1).sum(1).sum()
        g_c2 = (Y * dC2).sum(1).sum()
        grad = -np.concatenate([X.T @ g_eta, [g_c1 + g_c2, g_c2 * np.exp(d)]]) / n
        return ll, grad

    start = np.concatenate([np.zeros(p), [-0.1, np.log(0.2)]])
    res = minimize(nll, start, jac=True, method="L-BFGS-B", options={"maxiter": 500})
    return res.x


def predict_ordered(theta, X):
    p = X.shape[1]
    b, c1, d = theta[:p], theta[p], theta[p + 1]
    eta = X @ b
    F1, F2 = _sig(c1 - eta), _sig(c1 + np.exp(d) - eta)
    return np.column_stack([F1, F2 - F1, 1 - F2])


def fit_multinomial(X, y):
    """X should include a column of ones. Returns a (p x 2) matrix: coefficients for draw and win (loss = 0)."""
    n, p = X.shape
    Y = np.eye(3)[y]

    def nll(theta):
        W = theta.reshape(p, 2)
        Z = np.column_stack([np.zeros(n), X @ W])
        Z -= Z.max(1, keepdims=True)
        P = np.exp(Z)
        P /= P.sum(1, keepdims=True)
        ll = -(Y * np.log(np.clip(P, 1e-12, None))).sum() / n
        grad = -(X.T @ (Y - P)[:, 1:]) / n
        return ll, grad.ravel()

    res = minimize(nll, np.zeros(2 * p), jac=True, method="L-BFGS-B", options={"maxiter": 500})
    return res.x.reshape(p, 2)


def predict_multinomial(W, X):
    Z = np.column_stack([np.zeros(len(X)), X @ W])
    Z -= Z.max(1, keepdims=True)
    P = np.exp(Z)
    return P / P.sum(1, keepdims=True)


def multiclass_logloss(y, P):
    return -np.log(np.clip(P[np.arange(len(y)), y], 1e-12, None))


def rps(y, P):
    """Ranked probability score for ordered outcomes (loss < draw < win), scaled to [0, 1]:
    1/2 * sum over the two cut points of (forecast cumulative - observed cumulative)^2."""
    O = np.eye(3)[y]
    Fc, Oc = np.cumsum(P, 1)[:, :2], np.cumsum(O, 1)[:, :2]
    return 0.5 * ((Fc - Oc) ** 2).sum(1)
