#!/usr/bin/env python3
"""
checks.py -- numerical checks of the closed-form results of

    M. Ataei, "Derangetropy Operators".

Each check evaluates one statement of the manuscript by an independent
numerical method (quadrature, a finite-difference solution, or a Monte Carlo
experiment with a fixed seed) and compares the result with the closed form.
The statement is named at the start of each block.

   1  One-step identities of the canonical operator      eq. (18), Remark 2
   2  Bernoulli experiment                               Proposition 2
   3  Rank-based selection schemes                       Table 1, eqs. (68), (69)
   4  Types I and II                                     Lemma 1, Proposition 7
   5  Koenigs law of the canonical kernel                Theorem 5, Proposition 3
   6  Derangetropy flow                                  Theorem 7
   7  Flows of single-well kernels                       Theorem 9
   8  Steady laws of the rank reaction-diffusion eq.     Propositions 4 and 5
   9  Traveling law of the three-way tournament          Theorem 12, Proposition 10
  10  Randomized cascade                                 Theorems 14 and 16
  11  Amari-Chentsov tensor of the Cauchy family         Section 5

Run:  python3 checks.py          (under one minute)

The script exits with status 1 if a check fails.
"""
import sys
import numpy as np
import mpmath as mp
import scipy.sparse as sps
import scipy.sparse.linalg as spl
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq
from scipy.special import beta as Beta, gammaln
from scipy.stats import norm

from derangetropy import (PI, KERNELS, Transport, w_I, w_II, A_canonical,
                          koenigs_density_canonical, koenigs_cdf_canonical, poisson_kernel, flow_limit_law)

FAILED = []
COUNT = [0]


def section(title):
    print("\n" + title + "\n" + "-" * len(title))


def check(label, value, target, tol):
    """Report |value - target| <= tol."""
    ok = abs(value - target) <= tol
    COUNT[0] += 1
    if not ok:
        FAILED.append(label)
    shown = round(float(value), 10) + 0.0                    # prints -0.0 as 0.0
    print("  %-4s %-64s %15.10f %15.10f" % ("ok" if ok else "FAIL", label, shown, target))


def columns():
    print("  %-4s %-64s %15s %15s" % ("", "", "computed", "closed form"))


def integral(g, breaks):
    """Integral of g over [breaks[0], breaks[-1]], split at the break points."""
    return sum(quad(g, a, b, limit=200, epsabs=1e-13, epsrel=1e-13)[0] for a, b in zip(breaks[:-1], breaks[1:]))


def scalar(w):
    """Scalar version of a kernel written for arrays."""
    return lambda z: float(w(np.array([z]))[0])


# ============================================================================
section("1. One-step identities of the canonical operator (eq. (18), Remark 2)")
# The divergences between a law f and its update rho[f] = 2 sin^2(pi F) f do
# not depend on f.  They are computed here by integration over x for three
# different laws.
columns()
semi_pdf = lambda x: 2 / PI * np.sqrt(max(1 - x * x, 0.0))
semi_cdf = lambda x: 0.5 + (x * np.sqrt(max(1 - x * x, 0.0)) + np.arcsin(x)) / PI
SEMI_Q = brentq(lambda x: semi_cdf(x) - 0.75, 0, 1, xtol=1e-15)       # upper quartile of the semicircle law
LAWS = {
    "normal(0,1)": (norm.pdf, norm.cdf, [-12, -4, -2, norm.ppf(0.25), 0, norm.ppf(0.75), 2, 4, 12]),
    "exponential(1)": (lambda x: np.exp(-x), lambda x: -np.expm1(-x),
                       [0, 0.05, np.log(4 / 3), np.log(2), np.log(4), 3, 8, 40]),
    "semicircle(-1,1)": (semi_pdf, semi_cdf, [-1, -0.9, -SEMI_Q, 0, SEMI_Q, 0.9, 1]),
}
for name, (pdf, cdf, brk) in LAWS.items():
    w = lambda x: max(2 * np.sin(PI * cdf(x)) ** 2, 1e-300)
    check("D(f || rho[f]) = log 2, %s" % name, integral(lambda x: -pdf(x) * np.log(w(x)), brk), np.log(2), 1e-8)
    check("D(rho[f] || f) = 1 - log 2, %s" % name,
          integral(lambda x: w(x) * pdf(x) * np.log(w(x)), brk), 1 - np.log(2), 1e-8)
    check("total variation = 1/pi, %s" % name, 0.5 * integral(lambda x: abs(w(x) - 1) * pdf(x), brk), 1 / PI, 1e-8)
    check("Hellinger affinity = 2 sqrt(2)/pi, %s" % name,
          integral(lambda x: np.sqrt(w(x)) * pdf(x), brk), 2 * np.sqrt(2) / PI, 1e-8)
    check("chi-square divergence = 1/2, %s" % name, integral(lambda x: (w(x) - 1) ** 2 * pdf(x), brk), 0.5, 1e-8)

# ============================================================================
section("2. Bernoulli experiment (Proposition 2)")
columns()
for a, b in [(1, 0), (2, 1), (3, 5)]:
    val = quad(lambda z: np.sin(PI * z) ** (2 * a) * np.cos(PI * z) ** (2 * b), 0, 1, epsabs=1e-14)[0]
    check("eq. (17) integrates to one, (a, b) = (%d, %d)" % (a, b), PI * val / Beta(a + 0.5, b + 0.5), 1.0, 1e-10)
zz = (np.arange(2_000_000) + 0.5) / 2_000_000
theta = np.sin(PI * zz) ** 2
for t in (0.1, 0.5, 0.8):
    check("P(theta <= %.1f) under the arcsine law" % t, np.mean(theta <= t), 2 / PI * np.arcsin(np.sqrt(t)), 2e-6)
for z in (0.13, 0.37, 0.90):
    ell, dell = np.sin(PI * z) ** 2, PI * np.sin(2 * PI * z)
    check("Fisher information about the rank = 4 pi^2, z = %.2f" % z, dell**2 / (ell * (1 - ell)), 4 * PI**2, 1e-9)

# ============================================================================
section("3. Rank-based selection schemes (Table 1, eqs. (68) and (69))")
# Information acquired by one round of selection, int_0^1 w log w.
columns()
xlogx = lambda v: v * np.log(v) if v > 0 else 0.0
for s in (2, 3, 7):
    check("tournament, best of %d: log s - 1 + 1/s" % s,
          quad(lambda z: xlogx(s * z ** (s - 1)), 0, 1, epsabs=1e-13)[0], np.log(s) - 1 + 1 / s, 1e-9)
for eta in (0.0, 0.3, 0.8):
    closed = ((2 - eta) ** 2 * np.log(2 - eta) - (eta**2 * np.log(eta) if eta > 0 else 0.0)) / (4 * (1 - eta)) - 0.5
    check("linear ranking, eta = %.1f: eq. (68)" % eta,
          quad(lambda z: xlogx(eta + 2 * (1 - eta) * z), 0, 1, epsabs=1e-13)[0], closed, 1e-9)
T = 0.2
check("truncation, top fraction 0.2: log(1/T)", quad(lambda z: xlogx(1 / T), 1 - T, 1)[0], np.log(1 / T), 1e-12)
check("median of three: log 6 - 5/3", quad(lambda z: xlogx(6 * z * (1 - z)), 0, 1, epsabs=1e-13)[0],
      np.log(6) - 5 / 3, 1e-9)
check("canonical: 1 - log 2", quad(lambda z: xlogx(2 * np.sin(PI * z) ** 2), 0, 1, epsabs=1e-13)[0],
      1 - np.log(2), 1e-9)
p1, p2, p3 = 0.1, 0.6, 0.3
w3 = lambda z: 3 * p1 * (1 - z) ** 2 + 6 * p2 * z * (1 - z) + 3 * p3 * z**2
A3 = lambda z: p1 * (1 - (1 - z) ** 3) + p2 * (3 * z**2 - 2 * z**3) + p3 * z**3
for z in (0.25, 0.60):
    check("three-way tournament: A_w(%.2f) of eq. (69)" % z, quad(w3, 0, z)[0], A3(z), 1e-12)
check("three-way tournament: mean rank - 1/2 = (p3 - p1)/4",
      quad(lambda z: z * w3(z), 0, 1)[0] - 0.5, (p3 - p1) / 4, 1e-12)

# ============================================================================
section("4. Types I and II (Lemma 1, Proposition 7)")
columns()
sI, sII = scalar(w_I), scalar(w_II)
half = [0, 0.5, 1]
check("Type I kernel integrates to one", integral(sI, half), 1.0, 1e-10)
check("Type II kernel integrates to one", integral(sII, half), 1.0, 1e-10)
check("multiplier of Type I = 12/(pi e)", sI(0.5), 12 / (PI * np.e), 1e-12)
check("multiplier of Type II = 2e/pi", sII(0.5), 2 * np.e / PI, 1e-12)
check("w_I(z)/z -> 24/e as z -> 0   (z = 1e-9)", sI(1e-9) / 1e-9, 24 / np.e, 1e-6)
check("w_II(z)/z -> e as z -> 0     (z = 1e-9)", sII(1e-9) / 1e-9, np.e, 1e-6)
logI = lambda z: -np.log(max(sI(z), 1e-300))
logII = lambda z: -np.log(max(sII(z), 1e-300))
D_I, D_II = integral(logI, half), integral(logII, half)
check("D(f || rho_I[f]) = 3/2 - log(12/pi)", D_I, 1.5 - np.log(12 / PI), 1e-9)
check("D(f || rho_II[f]) = log(2 pi) - 3/2", D_II, np.log(2 * PI) - 1.5, 1e-9)
check("their sum = log zeta(2), eq. (66)", D_I + D_II, np.log(PI**2 / 6), 1e-9)

# ============================================================================
section("5. Koenigs law of the canonical kernel (Theorem 5, Proposition 3)")
columns()
u = np.linspace(-3.0, 3.0, 13)
err = np.max(np.abs(koenigs_cdf_canonical(2 * u) - A_canonical(koenigs_cdf_canonical(u))))
check("Schroeder equation K(2u) = A(K(u)), largest error", err, 0.0, 1e-13)
mass = 2 * integral(lambda x: float(koenigs_density_canonical(x)), [0, 0.5, 1, 1.5, 2, 3, 5])
check("the density K' integrates to one", mass, 1.0, 1e-10)
var = 2 * integral(lambda x: x * x * float(koenigs_density_canonical(x)), [0, 0.5, 1, 1.5, 2, 3, 5])
check("variance of the Koenigs law, eq. (22)", var, 0.1661868821, 1e-9)

# Proposition 3(ii): X_n has the law of Q_f(K(zeta / 2^n)) with zeta ~ K.
rng = np.random.default_rng(0)
cand = rng.uniform(-5, 5, 4_000_000)
zeta = cand[rng.random(cand.size) < koenigs_density_canonical(cand)]      # rejection sampling, K' <= 1
n = 2
X = -np.log1p(-koenigs_cdf_canonical(zeta / 2.0**n))                         # f = exponential(1)
for x in (0.4, 0.7, 1.1):
    F0 = 1 - np.exp(-x)
    check("P(X_2 <= %.1f), exponential datum, Monte Carlo" % x, np.mean(X <= x), A_canonical(A_canonical(F0)), 3e-3)

# Tail law (23): -log(1 - K(u)) = u^(log2 3) Theta(log2 u) (1 + O(u^(-log2 3))).
mp.mp.dps = 80
mpi = mp.pi


def a_mp(v):                                        # A(1/2 + v) - 1/2
    return v + mp.sin(2 * mpi * v) / (2 * mpi)


def A_mp(s):                                        # A(s), by its Taylor series near 0
    if s < mp.mpf(1) / 100:
        x = (2 * mpi * s) ** 2
        tot, term, k = mp.mpf(0), mp.mpf(1) / 6, 1
        while abs(term) > mp.mpf(10) ** (-mp.mp.dps - 5):
            tot += term
            k += 1
            term = -term * x / ((2 * k) * (2 * k + 1))
        return s * x * tot
    return s - mp.sin(2 * mpi * s) / (2 * mpi)


def tail(u0, doublings=0, nit=70):
    """1 - K(2^doublings u0), by the exact recursion g(2u) = A(g(u))."""
    v = mp.mpf(u0) / mp.mpf(2) ** nit
    for _ in range(nit):
        v = a_mp(v)
    g = mp.mpf(1) / 2 - v
    for _ in range(doublings):
        g = A_mp(g)
    return g


def theta_limit(u0):
    """Theta(log2 u0), the limit of -log(1 - K(2^k u0)) / (2^k u0)^(log2 3)."""
    g, k = tail(u0), 0
    while g > mp.mpf(10) ** (-45):
        g, k = A_mp(g), k + 1
    c = mp.log(2 * mpi**2 / 3)                      # then log g -> 3 log g + c
    return -(mp.log(g) + c / 2) / mp.mpf(3) ** k / mp.mpf(u0) ** rho


rho = mp.log(3) / mp.log(2)
th = [theta_limit(mp.mpf(2) ** (mp.mpf(i) / 24)) for i in range(24)]
mean_th = sum(th) / len(th)
ratio = -mp.log(tail(1, doublings=6)) / mp.mpf(64) ** rho
check("-log(1 - K(u)) / u^(log2 3) at u = 64, against Theta(0)", float(ratio), float(th[0]), 2e-3)
print("       Theta is positive, with mean %s and relative oscillation %s over a period."
      % (mp.nstr(mean_th, 10), mp.nstr((max(th) - min(th)) / mean_th, 3)))
if not (min(th) > 0 and (max(th) - min(th)) / mean_th < mp.mpf(1) / 1000):
    FAILED.append("tail modulation Theta")
mp.mp.dps = 15

# ============================================================================
section("6. Derangetropy flow (Theorem 7)")
columns()
zz = np.linspace(0.01, 0.99, 99)
for t in (0.3, 1.0, 2.5, 6.0):
    wt = lambda z: np.exp(-t) / (np.cos(PI * z) ** 2 + np.exp(-2 * t) * np.sin(PI * z) ** 2)
    err = np.max(np.abs(wt(zz) / poisson_kernel(zz, t) - 1))
    check("kernel of eq. (30) = Poisson kernel (31), t = %.1f" % t, err, 0.0, 1e-9)
    check("D(f_t || f_0) = 2 log cosh(t/2), t = %.1f" % t,
          quad(lambda z: wt(z) * np.log(wt(z)), 0, 1, points=[0.5], limit=400, epsabs=1e-13)[0],
          2 * np.log(np.cosh(t / 2)), 1e-8)
    check("D(f_0 || f_t) = 2 log cosh(t/2), t = %.1f" % t,
          quad(lambda z: -np.log(wt(z)), 0, 1, points=[0.5], limit=400, epsabs=1e-13)[0],
          2 * np.log(np.cosh(t / 2)), 1e-8)

# Cauchy representation (32), exponential(1) datum
t = 1.3
Y = np.random.default_rng(1).standard_cauchy(2_000_000)
X = -np.log1p(-(0.5 + np.arctan(np.exp(-t) * Y) / PI))
for x in (0.3, 0.7, 1.2):
    F0 = 1 - np.exp(-x)
    Ft = (np.arctan(np.exp(-t) * np.tan(PI * F0)) / PI) % 1.0
    check("P(X_t <= %.1f), t = 1.3, exponential datum, Monte Carlo" % x, np.mean(X <= x), Ft, 2e-3)

# Entropy formula (35) and entropy law (36), standard normal datum
logq = lambda z: norm.logpdf(norm.ppf(z))                    # log of the rank profile f_0(Q_0(z))
for t in (0.5, 2.0, 5.0, 9.0):

    def dens(x):
        F = norm.cdf(x)
        return np.exp(-t) * norm.pdf(x) / (np.cos(PI * F) ** 2 + np.exp(-2 * t) * np.sin(PI * F) ** 2)

    w0 = 4 * np.exp(-t)
    pts = sorted({-w0, w0, -10 * w0, 10 * w0, -1, 1, 0})
    direct = quad(lambda x: -dens(x) * np.log(dens(x)), -12, 12, points=pts, limit=800)[0]
    eps = 1e-13
    brk = [x for x in sorted({0.5 - 10 * np.exp(-t), 0.5, 0.5 + 10 * np.exp(-t), 0.01, 0.99}) if eps < x < 1 - eps]
    formula = -2 * np.log(np.cosh(t / 2)) - quad(lambda z: poisson_kernel(z, t) * logq(z), eps, 1 - eps,
                                                 points=brk, limit=800)[0]
    check("entropy H(f_t), eq. (35), normal datum, t = %.1f" % t, direct, formula, 1e-6)
check("entropy law (36): H(f_t) + t -> log(4 / f_0(m)), t = 9", direct + 9.0, np.log(4 / norm.pdf(0)), 1e-3)

# ============================================================================
section("7. Flows of single-well kernels (Theorem 9)")
columns()
TR = {name: Transport(w) for name, (w, d) in KERNELS.items()}
# h_v of eq. (38), computed by quadrature, against its two closed forms:
# (2z - 1) / (4 sqrt(z(1 - z))) for the median of three and tan(pi(z - 1/2)) / pi
# for the canonical kernel
omz, h, dens = flow_limit_law(TR["med3"])
sel = (omz > 1e-6) & (omz < 0.45)
z = 1 - omz[sel]
closed = (2 * z - 1) / (4 * np.sqrt(z * (1 - z)))
check("median of three: h_v / closed form - 1, largest value", np.max(np.abs(h[sel] / closed - 1)), 0.0, 2e-4)
omz, h, dens = flow_limit_law(TR["III"])
sel = (omz > 1e-6) & (omz < 0.45)
z = 1 - omz[sel]
check("canonical kernel: h_v / closed form - 1, largest value",
      np.max(np.abs(h[sel] * PI / np.tan(PI * (z - 0.5)) - 1)), 0.0, 2e-4)
for name, label in (("I", "Type I"), ("II", "Type II"), ("III", "Type III"), ("med3", "median of three")):
    omz, h, dens = flow_limit_law(TR[name])
    i1, i2 = np.argmin(np.abs(omz - 1e-5)), np.argmin(np.abs(omz - 1e-9))
    slope = -(np.log(omz[i2]) - np.log(omz[i1])) / (np.log(h[i2]) - np.log(h[i1]))
    check("tail index of the limit law = 1/(lambda - 1), %s" % label, slope, 1 / (TR[name].lam - 1), 2e-3)

# ============================================================================
section("8. Steady laws of the rank reaction-diffusion equation (Propositions 4 and 5)")
# Units with D = 1.  Phi is the potential, Phi(u) = int_0^u (s - A(s)) ds.
columns()
check("canonical kernel: energy = 2/pi^2",
      quad(lambda v: np.sqrt(2 * max(float(TR["III"].Phi(v)), 0.0)), 0, 1, limit=400)[0], 2 / PI**2, 1e-7)
check("median of three: energy = 1/6",
      quad(lambda v: np.sqrt(2 * max(float(TR["med3"].Phi(v)), 0.0)), 0, 1, limit=400)[0], 1 / 6, 1e-7)
x = np.linspace(-8, 8, 33)
F, dF = 2 / PI * np.arctan(np.exp(x)), 1 / (PI * np.cosh(x))
check("secant law solves F' = sqrt(2 Phi(F)), largest error", np.max(np.abs(dF - np.sin(PI * F) / PI)), 0.0, 1e-12)
F = 1 / (1 + np.exp(-x))
check("logistic law solves F' = sqrt(2 Phi(F)), largest error",
      np.max(np.abs(np.exp(-x) / (1 + np.exp(-x)) ** 2 - F * (1 - F))), 0.0, 1e-12)


def odd_eigenvalue(name, L=60.0, n=24001):
    """Largest eigenvalue, among odd eigenfunctions, of the linearization
    d^2/dx^2 + w(F*) - 1 at the steady law F* (the even eigenfunction F*'
    carries the eigenvalue 0)."""
    T, w = TR[name], KERNELS[name][0]
    xi = np.linspace(0, L, n)
    sol = solve_ivp(lambda x, F: np.sqrt(2 * np.maximum(T.Phi(np.minimum(F, 1.0)), 0)), [0, L], [0.5],
                    t_eval=xi, rtol=1e-11, atol=1e-13, method="DOP853")
    V = w(np.minimum(sol.y[0], 1.0)) - 1.0
    dx = xi[1] - xi[0]
    M = sps.diags([np.ones(n - 2) / dx**2, -2.0 / dx**2 + V[1:], np.ones(n - 2) / dx**2], [-1, 0, 1], format="csc")
    return np.max(spl.eigs(M, k=2, sigma=0.05, which="LM", return_eigenvectors=False).real)


check("median of three: second eigenvalue = -3/4", odd_eigenvalue("med3"), -0.75, 1e-4)
ev = odd_eigenvalue("III")
check("canonical kernel: no eigenvalue in (-1, 0), spectral gap 1", min(-ev, 1.0), 1.0, 1e-12)

# ============================================================================
section("9. Traveling law of the three-way tournament (Theorem 12, Proposition 10)")
columns()
D = 0.25


def pde_speed(p, n=3001, T=40.0):
    """Speed of the level F = 1/2 in an explicit finite-difference solution
    of the rank reaction-diffusion equation with the kernel (69)."""
    x = np.linspace(-20, 40, n)
    dx = x[1] - x[0]
    F = 1 / (1 + np.exp(-x))
    dt = 0.2 * dx * dx / D
    Aw = lambda z: p[0] * (1 - (1 - z) ** 3) + p[1] * (3 * z * z - 2 * z**3) + p[2] * z**3
    t, rec = 0.0, []
    for i in range(int(T / dt)):
        lap = np.zeros_like(F)
        lap[1:-1] = (F[2:] - 2 * F[1:-1] + F[:-2]) / dx**2
        F = F + dt * (D * lap + Aw(F) - F)
        F[0], F[-1] = 0.0, 1.0
        t += dt
        if i % 500 == 0 and t > 10:
            j = np.searchsorted(F, 0.5)
            rec.append((t, x[j - 1] + (0.5 - F[j - 1]) / (F[j] - F[j - 1]) * dx))
    rec = np.array(rec)
    return np.polyfit(rec[:, 0], rec[:, 1], 1)[0]


for p in [(0.1, 0.6, 0.3), (0.0, 0.7, 0.3), (0.2, 0.6, 0.2)]:
    delta = np.sqrt(2 * D / (3 * p[1] - 1))
    c = 1.5 * (p[2] - p[0]) * delta
    check("speed c of eq. (70), p = (%.1f, %.1f, %.1f), PDE solution" % p, pde_speed(p), c, 2e-3)
    profile = lambda y: (np.exp(-y / delta) / delta / (1 + np.exp(-y / delta)) ** 2) ** 2
    check("  int (F')^2 dx = 1/(6 delta)", quad(profile, -60, 60, limit=400, epsabs=1e-13)[0], 1 / (6 * delta), 1e-9)
    if c != 0:
        check("  mean-rank rule (49) returns the same speed", ((p[2] - p[0]) / 4) / (1 / (6 * delta)), c, 1e-12)

# ============================================================================
section("10. Randomized cascade (Theorems 14 and 16)")
columns()
# One-point function, eq. (56)
for q in (-0.25, 0.5, 2.0, 3.5):
    mq = np.exp(q * np.log(2) + gammaln(q + 0.5) - gammaln(q + 1) - 0.5 * np.log(PI))
    num = integral(lambda z: (2 * np.sin(PI * z) ** 2) ** q, [0, 0.05, 0.5, 0.95, 1]) if q > 0 else \
        2 * quad(lambda z: (2 * np.sin(PI * z) ** 2) ** q, 0, 0.5, weight="alg", wvar=(0.0, 0.0), limit=400)[0]
    check("moment function m(q) of eq. (56), q = %g" % q, num, mq, 1e-7)
mp.mp.dps = 30
kap = lambda q: q * mp.log(2) + mp.loggamma(q + mp.mpf(1) / 2) - mp.loggamma(q + 1) - mp.log(mp.pi) / 2
check("kappa'(0) = -log 2", float(mp.diff(kap, 0)), -np.log(2), 1e-9)
check("kappa'(1) = 1 - log 2", float(mp.diff(kap, 1)), 1 - np.log(2), 1e-9)
check("kappa''(0) = pi^2/3", float(mp.diff(kap, 0, 2)), PI**2 / 3, 1e-9)
mp.mp.dps = 15

# E[(S_n'(z))^q] = m(q)^n and the variance identity (53), canonical kernel, Monte Carlo
rng = np.random.default_rng(3)
reps, z0 = 400_000, 0.3
zc = np.full(reps, z0)
deriv = np.ones(reps)
acc = np.sin(PI * zc) ** 2
for step in range(1, 61):
    al = rng.random(reps)
    if step <= 3:
        deriv *= 2 * np.sin(PI * (zc + al)) ** 2
    zc = np.clip(A_canonical(zc + al) - A_canonical(al), 0.0, 1.0)
    acc = acc + np.sin(PI * zc) ** 2
    if step == 3:
        check("E[S_3'(z)^2] = m(2)^3 = (3/2)^3, Monte Carlo", np.mean(deriv**2), 1.5**3, 5e-2)
        check("E[S_3'(z)] = 1, Monte Carlo", np.mean(deriv), 1.0, 1e-2)
check("sum_n E[sin^2(pi z_n)] = 2 pi^2 z(1 - z), z = 0.3, Monte Carlo", np.mean(acc), 2 * PI**2 * z0 * (1 - z0), 3e-2)

# Tempered kernels 1 + lam cos(2 pi z): Lyapunov exponent
for lam in (0.3, 0.7, 1.0):
    val = quad(lambda z: np.log(max(1 + lam * np.cos(2 * PI * z), 1e-300)), 0, 1, points=[0.5], epsabs=1e-13)[0]
    check("tempered kernel, lambda = %.1f: Lyapunov exponent" % lam, val, np.log((1 + np.sqrt(1 - lam**2)) / 2), 1e-7)

# Theorem 14: Lyapunov exponent = -D(f || rho_w[f]) and P(z_infinity = 1) = z
rng = np.random.default_rng(7)
for name, label in (("I", "Type I"), ("II", "Type II"), ("III", "Type III"), ("med3", "median of three")):
    T, w = TR[name], KERNELS[name][0]
    cost = integral(lambda z: -np.log(max(scalar(w)(z), 1e-300)), [0, 0.5, 1])
    Aper = lambda x: np.floor(x) + T.A(x - np.floor(x))      # A extended by A(x + 1) = A(x) + 1
    reps, nsteps, burn = 4000, 400, 150
    # state: side (0 = lower half, 1 = upper half) and gap = distance to the nearer endpoint
    side = np.zeros(reps, dtype=int)
    gap = np.full(reps, 0.3)
    for step in range(nsteps):
        al = rng.random(reps)
        big = gap >= 1e-4
        zc = np.where(side == 0, gap, 1 - gap)
        znew = Aper(zc + al) - Aper(al)                      # exact map for resolved orbits
        side_new = np.where(big, (znew > 0.5).astype(int), side)
        gap_new = np.where(big, np.minimum(znew, 1 - znew), 0.0)
        # midpoint rule for tiny gaps (no cancellation):  gap' = gap * w(midpoint)
        lo, hi = (~big) & (side == 0), (~big) & (side == 1)
        gap_new[lo] = gap[lo] * w((al[lo] + gap[lo] / 2) % 1.0)
        gap_new[hi] = gap[hi] * w((al[hi] - gap[hi] / 2) % 1.0)
        side, gap = side_new, np.maximum(gap_new, 1e-300)
        if step == burn:
            ref = np.log(gap)
    lyap = (np.log(gap) - ref) / (nsteps - 1 - burn)
    check("Lyapunov exponent = -D(f || rho_w[f]), %s" % label, lyap.mean(), -cost, 5 * lyap.std() / np.sqrt(reps))
    check("  P(z_n -> 1) = z for z = 0.3", side.mean(), 0.3, 0.03)

# ============================================================================
section("11. Amari-Chentsov tensor of the Cauchy family (Section 5)")
# In the angular coordinate, theta is uniform and the scores in the location
# and in the scale are sin(2 theta) and -cos(2 theta), up to the factor 1/gamma.
columns()
thg = (np.arange(400000) + 0.5) / 400000 * PI - PI / 2
s1, s2 = np.sin(2 * thg), -np.cos(2 * thg)
for label, v in (("T_mmm", s1**3), ("T_mmg", s1**2 * s2), ("T_mgg", s1 * s2**2), ("T_ggg", s2**3)):
    check("%s = 0" % label, np.mean(v), 0.0, 1e-12)

# ============================================================================
print()
if FAILED:
    print("%d of %d checks FAILED:" % (len(FAILED), COUNT[0]))
    for f in FAILED:
        print("   ", f)
    sys.exit(1)
print("All %d checks passed." % COUNT[0])
