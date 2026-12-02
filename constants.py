#!/usr/bin/env python3
"""
constants.py -- the numerical constants quoted in

    M. Ataei, "Derangetropy Operators".

Each constant that the manuscript prints in decimal form is recomputed here
from its definition and compared with the printed value.  The constants of
the Koenigs laws are computed in high precision with mpmath.  The others are
closed forms.

Run:  python3 constants.py          (a few seconds)

The script exits with status 1 if a computed value does not round to the
value printed in the manuscript.
"""
import sys
import mpmath as mp

mp.mp.dps = 30
pi = mp.pi


# ------------------------------------------------------------ Koenigs laws
def koenigs_moments(a, factor, lam, breaks):
    """Variance, excess kurtosis and differential entropy of the Koenigs law
    of a symmetric map with multiplier lam at its fixed point 1/2.

    a(v)      centered map, a(v) = A(1/2 + v) - 1/2
    factor(v) w(1/2 + v) / lam
    The density is K'(u) = prod_{j<n} factor(v_j) with v_0 = u / lam^n and
    v_{j+1} = a(v_j), for n so large that lam^n exceeds 10^21.
    """
    n = int(mp.ceil(21 * mp.log(10) / mp.log(lam)))

    def density(u):
        v = mp.mpf(u) / mp.mpf(lam) ** n
        p = mp.mpf(1)
        for _ in range(n):
            p *= factor(v)
            v = a(v)
        return p

    def plogp(u):
        p = density(u)
        return p * mp.log(p) if p > 0 else mp.mpf(0)

    mass = 2 * mp.quad(density, breaks)
    m2 = 2 * mp.quad(lambda u: u**2 * density(u), breaks)
    m4 = 2 * mp.quad(lambda u: u**4 * density(u), breaks)
    entropy = -2 * mp.quad(plogp, breaks)
    assert abs(mass - 1) < mp.mpf(10) ** (-12), "the Koenigs density does not integrate to one"
    return m2, m4 / m2**2 - 3, entropy


# canonical kernel 2 sin^2(pi z):  a(v) = v + sin(2 pi v) / (2 pi),  factor = cos^2(pi v),  lam = 2
var_K, kurt_K, ent_K = koenigs_moments(
    lambda v: v + mp.sin(2 * pi * v) / (2 * pi),
    lambda v: mp.cos(pi * v) ** 2,
    2,
    [0, 0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 7],
)

# median-of-three kernel 6 z (1 - z):  a(v) = (3/2) v - 2 v^3,  factor = 1 - 4 v^2,  lam = 3/2
var_M, kurt_M, ent_M = koenigs_moments(
    lambda v: mp.mpf(3) / 2 * v - 2 * v**3,
    lambda v: 1 - 4 * v**2,
    mp.mpf(3) / 2,
    [0, 0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 12],
)


# --------------------------------------------------- Chernoff information
def kappa(q):
    """Cumulant generating function of log W for W = 2 sin^2(pi U), U uniform
    (equation (56)).  Its minimum over [0, 1], with the sign changed, is the
    Chernoff information between a law and its canonical update."""
    return q * mp.log(2) + mp.loggamma(q + mp.mpf(1) / 2) - mp.loggamma(q + 1) - mp.log(pi) / 2


q_star = mp.findroot(lambda q: mp.diff(kappa, q), 0.4)
chernoff = -kappa(q_star)

# ---------------------------------------------------- Types I and II
lam_I = 12 / (pi * mp.e)            # multiplier of the Type-I kernel   (Lemma 1)
lam_II = 2 * mp.e / pi              # multiplier of the Type-II kernel  (Lemma 1)
# both kernels have endpoint degree d = 2, and the canonical kernel has d = 3, lam = 2

# ------------------------------------------------- predictions of Section 9
D = mp.mpf(1) / 4
N = 40000
p1, p2, p3 = mp.mpf(1) / 10, mp.mpf(6) / 10, mp.mpf(3) / 10
speed = mp.mpf(3) / 2 * (p3 - p1) * mp.sqrt(2 * D / (3 * p2 - 1))

# ------------------------------------------------------------------ table
#   (quantity, definition, place in the manuscript, printed value, computed value)
TABLE = [
    ("Chernoff information of the canonical update (nats)", "-min kappa(q)", "Remark 2", "0.109", chernoff),
    ("Koenigs law, canonical kernel: variance", "moments of K", "Theorem 5, eq. (22)", "0.166", var_K),
    ("Koenigs law, canonical kernel: excess kurtosis", "moments of K", "Section 4", "0.164", kurt_K),
    ("Koenigs law, canonical kernel: entropy (nats)", "-int K' log K'", "eq. (26)", "0.521", ent_K),
    ("Koenigs law, canonical kernel: tail exponent", "log 3 / log 2", "Section 8", "1.585", mp.log(3) / mp.log(2)),
    ("Remedian, base 3: rate exponent", "log(3/2) / log 3", "Example 4", "0.369", mp.log(mp.mpf(3) / 2) / mp.log(3)),
    ("Remedian, base 3: tail exponent", "log 2 / log(3/2)", "Example 4", "1.710", mp.log(2) / mp.log(mp.mpf(3) / 2)),
    ("Remedian, base 3: variance of the Koenigs law", "moments of K", "Example 4", "0.162", var_M),
    ("Remedian, base 3: excess kurtosis", "moments of K", "Example 4", "0.069", kurt_M),
    ("Type I: tail exponent of the Koenigs law", "log 2 / log lam_I", "Section 8", "2.038", mp.log(2) / mp.log(lam_I)),
    ("Type II: tail exponent of the Koenigs law", "log 2 / log lam_II", "Section 8", "1.264", mp.log(2) / mp.log(lam_II)),
    ("Type I: tail index of the limit law of the flow", "1 / (lam_I - 1)", "Sections 5 and 8", "2.468", 1 / (lam_I - 1)),
    ("Type II: tail index of the limit law of the flow", "1 / (lam_II - 1)", "Sections 5 and 8", "1.369", 1 / (lam_II - 1)),
    ("Secant law of width sqrt(D), D = 1/4: variance", "pi^2 D / 4", "Section 9", "0.617", pi**2 * D / 4),
    ("Logistic law of scale sqrt(D), D = 1/4: variance", "pi^2 D / 3", "Section 9", "0.822", pi**2 * D / 3),
    ("Three-way tournament (0.1, 0.6, 0.3): speed", "eq. (70)", "Section 9", "0.237", speed),
    ("Sampling resolution for N = 40000", "N^(-1/2)", "Section 9", "0.005", 1 / mp.sqrt(N)),
]

if __name__ == "__main__":
    print("Numerical constants of the manuscript\n")
    print("  %-52s %-20s %-20s %-8s %s" % ("quantity", "definition", "place", "printed", "computed"))
    print("  " + "-" * 116)
    ok = True
    for name, definition, place, printed, value in TABLE:
        agree = abs(value - mp.mpf(printed)) <= mp.mpf("0.0005") + mp.mpf(10) ** (-12)
        ok = ok and agree
        print("  %-52s %-20s %-20s %-8s %s%s"
              % (name, definition, place, printed, mp.nstr(value, 10), "" if agree else "   <-- DISAGREES"))
    print()
    print("  Multipliers of the kernels (Lemma 1): lam_I = 12/(pi e) = %s,  lam_II = 2e/pi = %s"
          % (mp.nstr(lam_I, 10), mp.nstr(lam_II, 10)))
    print("  The Chernoff information is attained at q = %s." % mp.nstr(q_star, 6))
    print("  Entropy of the Koenigs law of the median-of-three kernel (not quoted): %s" % mp.nstr(ent_M, 10))
    print()
    if ok:
        print("  All %d computed values round to the values printed in the manuscript." % len(TABLE))
    else:
        print("  At least one computed value disagrees with the manuscript.")
        sys.exit(1)
