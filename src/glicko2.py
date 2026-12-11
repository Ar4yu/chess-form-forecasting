"""Glicko-2, one game at a time, as Lichess runs it.

Equations: Glickman, "Example of the Glicko-2 system" (glicko.net/glicko/glicko2.pdf, copy in references/),
steps 1-8, with the Illinois iteration for the volatility (step 5).
Lichess settings, from scalachess rating/src/main/scala/glicko/{model.scala, impl/RatingCalculator.scala} and
lila modules/rating/src/main/Glicko.scala (copies in references/):
  tau = 0.75; default rating 1500, RD 500, volatility 0.09; RD kept in [45, 500]; volatility capped at 0.1;
  every game is its own rating period (step 6 adds one period of volatility); 0.21436 rating periods per day
  of inactivity are used for the "live" RD shown between games.
Lichess's current code also adds a colour advantage of 11.78 points for White in standard chess. That was added
after 2017 (not verified when), so the replay is run without it and the choice is logged in DECISIONS.md.
"""
import math

SCALE = 173.7178
TAU = 0.75
EPS = 0.000001
MIN_RD, MAX_RD = 45.0, 500.0
MAX_VOL = 0.1
DEFAULT_VOL = 0.09
PERIODS_PER_DAY = 0.21436
Q = math.log(10) / 400


def g(phi):
    return 1.0 / math.sqrt(1.0 + 3.0 * phi * phi / (math.pi * math.pi))


def expected(mu, mu_opp, phi_opp):
    return 1.0 / (1.0 + math.exp(-g(phi_opp) * (mu - mu_opp)))


def new_volatility(phi, sigma, delta, v):
    """Step 5: Illinois iteration for the new volatility."""
    a = math.log(sigma * sigma)

    def f(x):
        ex = math.exp(x)
        return ex * (delta * delta - phi * phi - v - ex) / (2 * (phi * phi + v + ex) ** 2) - (x - a) / (TAU * TAU)

    A = a
    if delta * delta > phi * phi + v:
        B = math.log(delta * delta - phi * phi - v)
    else:
        k = 1
        while f(a - k * TAU) < 0:
            k += 1
        B = a - k * TAU
    fA, fB = f(A), f(B)
    while abs(B - A) > EPS:
        C = A + (A - B) * fA / (fB - fA)
        fC = f(C)
        if fC * fB <= 0:
            A, fA = B, fB
        else:
            fA = fA / 2
        B, fB = C, fC
    return math.exp(A / 2)


def inflate_rd(rd, vol, days):
    """RD after `days` without games (step 6 applied for elapsed rating periods)."""
    phi = rd / SCALE
    return min(MAX_RD, max(MIN_RD, SCALE * math.sqrt(phi * phi + days * PERIODS_PER_DAY * vol * vol)))


def update(r, rd, vol, results, periods=1.0):
    """Steps 2-8 for one player. results: list of (opp_rating, opp_rd, score). Returns (r', rd', vol')."""
    mu, phi = (r - 1500) / SCALE, rd / SCALE
    v_inv, delta_sum = 0.0, 0.0
    for r_o, rd_o, s in results:
        mu_o, phi_o = (r_o - 1500) / SCALE, rd_o / SCALE
        e = expected(mu, mu_o, phi_o)
        v_inv += g(phi_o) ** 2 * e * (1 - e)
        delta_sum += g(phi_o) * (s - e)
    v = 1.0 / v_inv
    delta = v * delta_sum
    sigma = new_volatility(phi, vol, delta, v)
    phi_star = math.sqrt(phi * phi + periods * sigma * sigma)
    phi_new = 1.0 / math.sqrt(1.0 / (phi_star * phi_star) + 1.0 / v)
    mu_new = mu + phi_new * phi_new * delta_sum
    return (SCALE * mu_new + 1500,
            min(MAX_RD, max(MIN_RD, SCALE * phi_new)),
            min(MAX_VOL, sigma))


def implied_rd(rating_change, score, diff, opp_rd=60.0):
    """Pre-game RD implied by a Lichess rating change in one game (inverting steps 3, 6 and 7).

    Used for opponents outside the cohort, whose history we do not replay. None if it cannot be inferred
    (draw near 50%, wrong sign, or rounding makes it unstable).
    """
    mu_diff = diff / SCALE
    phi_o = opp_rd / SCALE
    e = 1.0 / (1.0 + math.exp(-g(phi_o) * mu_diff))
    num = g(phi_o) * (score - e)
    if abs(num) < 0.05 or rating_change is None or rating_change * num <= 0:
        return None
    phi_new_sq = (rating_change / SCALE) / num
    v = 1.0 / (g(phi_o) ** 2 * e * (1 - e))
    inv = 1.0 / phi_new_sq - 1.0 / v
    if inv <= 0:
        return MAX_RD
    phi_star_sq = 1.0 / inv
    return min(MAX_RD, max(MIN_RD, SCALE * math.sqrt(phi_star_sq)))


def game_expected(diff, rd_a, rd_b):
    """Glicko expected score for player A against B, using both RDs (Glickman's prediction formula,
    E = 1 / (1 + 10^(-g(sqrt(RD_a^2 + RD_b^2)) * diff / 400)), with g on the rating scale)."""
    rd = math.sqrt(rd_a * rd_a + rd_b * rd_b)
    gg = 1.0 / math.sqrt(1.0 + 3.0 * Q * Q * rd * rd / (math.pi * math.pi))
    return 1.0 / (1.0 + 10 ** (-gg * diff / 400.0))


def _example():
    """Glickman's worked example: expect r' = 1464.06, RD' = 151.52, sigma' = 0.05999 with tau = 0.5."""
    global TAU
    saved, TAU = TAU, 0.5
    out = update(1500, 200, 0.06, [(1400, 30, 1), (1550, 100, 0), (1700, 300, 0)])
    TAU = saved
    return out


if __name__ == "__main__":
    r, rd, vol = _example()
    print(f"Glickman example: r'={r:.2f} (1464.06), RD'={rd:.2f} (151.52), sigma'={vol:.5f} (0.05999)")
