"""Models of the paper: numbers of all tables. Usage: python models.py"""
import sys
import numpy as np
import scipy
from scipy.stats import binom, beta, betabinom, fisher_exact
from scipy.optimize import brentq

N_ITEMS, TH_E, TH_U, K = 20, 18, 13, 5
PASS = {"Central": (92, 8, 0), "Southern": (94, 5, 1),
        "Northern": (96, 3, 1), "Kyzylkum": (57, 41, 2)}

# ---------- Module A: competence dynamics, equations (1)-(5) ----------
def t_max(tau, eta, kreq, kinf):
    return tau * np.log(1 + eta * (1 - kreq) / (kreq - kinf))

def steady(T, tau, eta, kinf, kreq=0.7):
    x = np.exp(-T / tau)
    km = (kinf * (1 - x) + eta * x) / (1 - (1 - eta) * x)
    kp = km + eta * (1 - km)
    kbar = kinf + (kp - kinf) * tau / T * (1 - x)
    phi = max(0, min(1, tau / T * np.log((kp - kinf) / (kreq - kinf))))
    return km, kp, kbar, 100 * phi

# ---------- Module B: examination and Markov chain, (6)-(8) ----------
def ab(k, n=N_ITEMS, te=TH_E, tu=TH_U):
    return binom.sf(te - 1, n, k), binom.cdf(tu - 1, n, k)

def stationary(a, b, K=K):
    # log-scale to avoid overflow for very large or small a/b
    lr = np.log(a) - np.log(b)
    w = np.arange(K) * lr
    w = np.exp(w - w.max())
    return w / w.sum()

def P_matrix(a, b, K=K):
    P = np.diag([a] * (K - 1), 1) + np.diag([b] * (K - 1), -1)
    return P + np.diag(1 - P.sum(1))

def mean_level(pi):
    return float(np.dot(np.arange(1, len(pi) + 1), pi))

def neutral(n=N_ITEMS, te=TH_E, tu=TH_U):
    return brentq(lambda k: np.subtract(*ab(k, n, te, tu)), 0.05, 0.99, xtol=1e-10)

def k_equiv(p):
    return brentq(lambda k: binom.sf(TH_U - 1, N_ITEMS, k) - p, 1e-9, 1 - 1e-9, xtol=1e-10)

def n_min(pcts):
    """Smallest n for which integers c1+c2+c3=n reproduce the three rounded percentages."""
    r = lambda c, n: int(np.floor(100 * c / n + 0.5))   # half-up rounding
    for n in range(1, 5000):
        for c1 in range(n + 1):
            if r(c1, n) != pcts[0]:
                continue
            for c2 in range(n - c1 + 1):
                if r(c2, n) == pcts[1] and r(n - c1 - c2, n) == pcts[2]:
                    return n, c1, c2, n - c1 - c2

def clopper(c, n, al=0.05):
    lo = 0.0 if c == 0 else beta.ppf(al / 2, c, n - c + 1)
    hi = 1.0 if c == n else beta.ppf(1 - al / 2, c + 1, n - c)
    return lo, hi

# heterogeneity: individual mastery ~ Beta(mean mu, standard deviation sd)
def beta_par(mu, sd):
    nu = mu * (1 - mu) / sd**2 - 1
    return mu * nu, (1 - mu) * nu

def mu_for_pass(p, sd):
    f = lambda mu: betabinom.sf(TH_U - 1, N_ITEMS, *beta_par(mu, sd)) - p
    return brentq(f, 0.5, 0.97, xtol=1e-10)

def hetero(p, sd):
    """mean mastery, mean promotion/demotion probability, mixture structure."""
    if sd == 0:
        k = k_equiv(p); a, b = ab(k)
        return k, a, b, stationary(a, b)
    mu = mu_for_pass(p, sd); A, B = beta_par(mu, sd)
    a = betabinom.sf(TH_E - 1, N_ITEMS, A, B); b = betabinom.cdf(TH_U - 1, N_ITEMS, A, B)
    # Gauss-type grid over quantiles: every worker keeps an individual k
    q = (np.arange(20000) + 0.5) / 20000
    ks = np.clip(beta.ppf(q, A, B), 1e-6, 1 - 1e-6)
    aa, bb = ab(ks)
    lr = np.log(aa) - np.log(bb)
    w = np.outer(lr, np.arange(K)); w = np.exp(w - w.max(1, keepdims=True))
    pi = (w / w.sum(1, keepdims=True)).mean(0)
    return mu, a, b, pi

# ---------- Module C: technical availability, (9)-(10) ----------
def dQ(al, h, d):
    z = (1 - al) / al
    return z * h * d / (1 + z * (1 - h * d))

def dN(al, h, d, N=4450):
    g = dQ(al, h, d)
    return N * g / (1 + g)

def delta_star(g, al, h):   # inversion of (10) for a capacity gain g
    z = (1 - al) / al
    return g * (1 + z) / ((1 + g) * z * h)

if __name__ == "__main__":
    print("Python", sys.version.split()[0], "NumPy", np.__version__, "SciPy", scipy.__version__)
    print("\n== T_max/tau")
    for ki in (.2, .4):
        for kr in (.7, .8):
            print(ki, kr, [float(round(t_max(1, e, kr, ki), 3)) for e in (.3, .5, .7)])
    print("\n== steady state (T: k-, k+, mean, phi%)")
    for tau, ki, Ts in ((3, .4, (.5, 1, 2, 5, 10, 20)), (1, .2, (.25, .5, 1, 2))):
        print("tau", tau, "kinf", ki, "Tmax", round(t_max(tau, .6, .7, ki), 3))
        for T in Ts:
            print("  ", T, np.round(steady(T, tau, .6, ki), 3))
    print("\n== decay times implied by published half-lives of 6.5, 11, 13 months")
    for m in (6.5, 11, 13):
        tau = m / 12 / np.log(2)
        for ki in (.4, .2):
            print(m, "months tau", round(tau, 2), "kinf", ki, "Tmax,y", round(t_max(tau, .6, .7, ki), 3),
                  "months", round(12 * t_max(tau, .6, .7, ki), 1),
                  "annual:", np.round(steady(1, tau, .6, ki), 3))
    print("\n== transitions"); print("k* =", round(neutral(), 5))
    for k in (.64, .70, .72, .74, neutral(), .76, .78, .80, .85):
        a, b = ab(k); pi = stationary(a, b)
        print(round(k, 3), "a %.3f b %.3f rho %.3f mean %.2f pi1 %.1f pi5 %.1f" % (a, b, a / b, mean_level(pi), 100 * pi[0], 100 * pi[-1]))
    print("\n== neutral level by rules")
    for r in ((20, 18, 13), (20, 17, 13), (20, 19, 13), (20, 18, 14), (40, 36, 26), (40, 34, 26), (40, 36, 28)):
        print(r, round(neutral(*r), 3))
    print("\n== transients from p(0)=(1,0,0,0,0)")
    for k in (.76, .80, .85, .90):
        P = P_matrix(*ab(k)); p0 = np.eye(K)[0]
        print(k, {t: round(mean_level(p0 @ np.linalg.matrix_power(P, t)), 2) for t in (5, 10)})
    print("\nP at k=0.76\n", np.round(P_matrix(*ab(.76)), 3))
    print("\n== calibration")
    cnt = {}
    for m, pc in PASS.items():
        n, c1, c2, c3 = n_min(pc); cnt[m] = (c1, n - c1)
        lo, hi = clopper(c1, n); k = k_equiv(pc[0] / 100); a, b = ab(k); pi = stationary(a, b)
        print(m, "n_min", n, (c1, c2, c3), "ke %.4f CI %.3f-%.3f" % (k, k_equiv(lo), k_equiv(hi)),
              "a %.4f rho %.3f mean %.2f pi1 %.1f" % (a, a / b, mean_level(pi), 100 * pi[0]))
    for m in ("Central", "Southern", "Northern"):
        print("Fisher Kyzylkum vs", m, "%.5f" % fisher_exact([cnt[m], cnt["Kyzylkum"]])[1])
    print("\n== heterogeneity at fixed pass rate (sd: mean, a, b, a/b, mean level, pi1, pi5)")
    for m, pc in PASS.items():
        for sd in (0, .05, .10, .15):
            mu, a, b, pi = hetero(pc[0] / 100, sd)
            print(m, sd, "mu %.3f a %.3f b %.3f ratio %.2f mean %.2f pi1 %.1f pi5 %.1f" % (mu, a, b, a / b, mean_level(pi), 100 * pi[0], 100 * pi[-1]))
    w = (binom.sf(12, 20, .85) - .92) / (binom.sf(12, 20, .85) - binom.sf(12, 20, .70))
    print("two-point 0.70/0.85: weight", round(w, 4), "mean", round(w * .7 + (1 - w) * .85, 3), "a", round(w * ab(.7)[0] + (1 - w) * ab(.85)[0], 4))
    print("\n== capacity %, released units")
    for al in (.75, .80, .85, .90):
        for h in (.2, .3, .4):
            print(al, h, [(float(round(100 * dQ(al, h, d), 2)), int(round(dN(al, h, d)))) for d in (.1, .2, .3)])
    print("delta* for 5%:", [(al, h, round(delta_star(.05, al, h), 2)) for al, h in ((.8, .4), (.8, .3), (.85, .4), (.85, .3))])
    print("alpha' at .80,.3,.2:", round(1 / (1 + .25 * (1 - .06)), 4))
    print("\n== training complex: seat-hours", 80 * 250 * 8 * .85, "per driver", round(136000 / 4583, 2),
          "| one simulator workplace, h per driver per year", round(250 * 8 * .85 / 4583, 3))
    print("\n== test discrimination: mastery at 10% and 90% probability of passing")
    for n, m in ((20, 13), (40, 26)):
        g = lambda p: brentq(lambda k: binom.sf(m - 1, n, k) - p, 0.01, 0.99)
        print(n, m, round(g(.1), 3), round(g(.9), 3))
    print("\n== training complex, 13 April - 9 October 2026 (180 days)")
    groups = {"haul truck, classroom": 103, "haul truck, simulator": 66, "pickup, simulator": 137,
              "loader": 44, "bulldozer": 27, "roller": 11}
    g1 = sum(groups.values()); per_year = g1 * 365 / 180; Tnow = 4583 / per_year
    print("drivers and operators", g1, "of 589; per year %.0f; implied mean interval %.1f years" % (per_year, Tnow))
    for tau, ki in ((3, .4), (11 / 12 / np.log(2), .4)):
        print("  tau %.2f: k-, k+, mean, phi" % tau, np.round(steady(Tnow, tau, .6, ki), 3))
    print("six simulator workplaces, h per tested worker per year: %.2f" % (6 * 250 * 8 * .85 / 4583))
    print("\n== hypothetical link delta = kappa*(k1-k0)/(1-k0), k0 at T = 10 years, k1 at T = 1 year")
    for tau, ki in ((3, .4), (11 / 12 / np.log(2), .4)):
        k0, k1 = steady(10, tau, .6, ki)[2], steady(1, tau, .6, ki)[2]
        f = (k1 - k0) / (1 - k0)
        print("  tau %.2f: k0 %.3f k1 %.3f factor %.3f; kappa for delta 0.1-0.3: %.2f-%.2f" % (tau, k0, k1, f, .1 / f, .3 / f))
