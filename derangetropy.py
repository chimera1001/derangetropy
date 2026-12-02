"""
derangetropy.py -- numerical tools for the paper

    M. Ataei, "Derangetropy Operators".

A kernel is a probability density w on [0, 1].  The derangetropy operator
with kernel w sends a density f with distribution function F to

    rho_w[f](x) = w(F(x)) f(x),

and its transport map is A_w(z) = int_0^z w(s) ds.  This module provides

  * the kernels of Types I, II and III and of the median of three,
  * the operator itself,
  * the transport map of a symmetric kernel, tabulated on a fine grid,
  * the Koenigs law of a single-well kernel (scaling limit of the iteration),
  * the limit law of the flow of a single-well kernel.

All routines work in double precision.  The constants of the paper that
need more digits are computed with mpmath in constants.py.
"""
import numpy as np
from scipy.interpolate import CubicSpline

PI = np.pi


# ---------------------------------------------------------------- kernels
def HB(z):
    """Bernoulli entropy function -z log z - (1-z) log(1-z), with HB(0) = HB(1) = 0."""
    z = np.asarray(z, dtype=float)
    out = np.zeros_like(z)
    m = (z > 0) & (z < 1)
    out[m] = -z[m] * np.log(z[m]) - (1 - z[m]) * np.log1p(-z[m])
    return out


def w_I(z):
    """Type-I kernel, (24 / (pi e)) sin(pi z) exp(-HB(z))."""
    return 24 / (PI * np.e) * np.sin(PI * np.asarray(z, float)) * np.exp(-HB(z))


def w_II(z):
    """Type-II kernel, (e / pi) sin(pi z) exp(HB(z))."""
    return np.e / PI * np.sin(PI * np.asarray(z, float)) * np.exp(HB(z))


def w_III(z):
    """Type-III (canonical) kernel, 2 sin^2(pi z)."""
    return 2 * np.sin(PI * np.asarray(z, float)) ** 2


def w_med3(z):
    """Kernel of the median of three, 6 z (1 - z)."""
    z = np.asarray(z, float)
    return 6 * z * (1 - z)


# name -> (kernel, endpoint degree d, where A_w(z) is of order z^d as z -> 0)
KERNELS = {
    "I": (w_I, 2),
    "II": (w_II, 2),
    "III": (w_III, 3),
    "med3": (w_med3, 2),
}


def operator(w, pdf, cdf):
    """Derangetropy operator: returns the density x -> w(F(x)) f(x)."""
    return lambda x: w(cdf(x)) * pdf(x)


# ------------------------------------------------------ canonical kernel
def A_canonical(z):
    """Transport map of the canonical kernel, z - sin(2 pi z) / (2 pi)."""
    return z - np.sin(2 * PI * z) / (2 * PI)


def iterate_density_canonical(z, n):
    """Density of the n-th iterate of the canonical operator on the uniform
    law, (A^n)'(z) = prod_{j<n} w(A^j(z))."""
    z = np.array(z, dtype=float)
    p = np.ones_like(z)
    for _ in range(n):
        p *= w_III(z)
        z = A_canonical(z)
    return p


def koenigs_density_canonical(u, n=40):
    """Density of the Koenigs law of the canonical kernel,
    K'(u) = prod_j cos^2(pi v_j),  v_0 = u / 2^n,  v_{j+1} = v_j + sin(2 pi v_j) / (2 pi)."""
    v = np.abs(np.asarray(u, float)) / 2.0**n
    p = np.ones_like(v)
    for _ in range(n):
        p *= np.cos(PI * v) ** 2
        v = np.minimum(v + np.sin(2 * PI * v) / (2 * PI), 0.5)
    return p


def koenigs_cdf_canonical(u, n=40):
    """Koenigs function K(u) of the canonical kernel (distribution function
    of the Koenigs law), K(u) = lim_n A^n(1/2 + u / 2^n)."""
    u = np.asarray(u, float)
    v = np.abs(u) / 2.0**n
    for _ in range(n):
        v = np.minimum(v + np.sin(2 * PI * v) / (2 * PI), 0.5)
    return 0.5 + np.sign(u) * v


def poisson_kernel(z, t):
    """Kernel of the canonical flow at time t: the Poisson kernel
    P_r(z) = (1 - r^2) / (1 + 2 r cos(2 pi z) + r^2) with r = tanh(t / 2)."""
    r = np.tanh(t / 2)
    return (1 - r * r) / (1 + 2 * r * np.cos(2 * PI * z) + r * r)


# ----------------------------------------- transport map of a general kernel
class Transport:
    """Transport map A, reaction phi = A - id and potential Phi of a symmetric
    kernel w, tabulated on a fine grid and interpolated by cubic splines.

    Attributes
    ----------
    A, phi, Phi : callables on [0, 1]
    lam         : multiplier w(1/2) of the map A at its fixed point 1/2
    total       : numerical value of int_0^1 w (equal to 1 for a kernel)
    """

    def __init__(self, w, n=200001):
        self.w = w
        self.z = np.linspace(0.0, 1.0, n)
        xg, wg = np.polynomial.legendre.leggauss(5)
        h = self.z[1] - self.z[0]
        mid = 0.5 * (self.z[:-1] + self.z[1:])
        cell = np.zeros(n - 1)
        for x, wt in zip(xg, wg):
            cell += wt * w(mid + 0.5 * h * x)
        cell *= 0.5 * h
        A = np.concatenate([[0.0], np.cumsum(cell)])
        self.total = A[-1]
        A /= A[-1]
        self.A = CubicSpline(self.z, A)
        phi = A - self.z
        self.phi = CubicSpline(self.z, phi)
        Phi = -np.concatenate([[0.0], np.cumsum(0.5 * h * (phi[:-1] + phi[1:]))])
        Phi -= np.linspace(0, Phi[-1], n)        # remove the O(h^2) drift, so that Phi(1) = 0
        self.Phi = CubicSpline(self.z, np.maximum(Phi, 0.0))
        self.lam = float(w(np.array([0.5]))[0])
        # centered map a(v) = A(1/2 + v) - 1/2 = int_0^v w(1/2 + s) ds, integrated
        # outward from the center so that no cancellation occurs for small v
        m = (n - 1) // 2
        vg = self.z[m:] - 0.5
        ac = np.concatenate([[0.0], np.cumsum(cell[m:])]) / self.total
        self._a = CubicSpline(vg, ac)

    def a(self, v):
        """Centered map a(v) = A(1/2 + v) - 1/2 for 0 <= v <= 1/2."""
        return float(self._a(v))


# ------------------------------------------------------------ Koenigs law
def koenigs_density(T, u, n=44):
    """Density K'(u) of the Koenigs law of the map A at its repelling fixed
    point 1/2, for the transport map T:
        K'(u) = prod_{j<n} w(1/2 + v_j) / lambda,   v_0 = u / lambda^n,   v_{j+1} = a(v_j)."""
    lam = T.lam
    v = abs(u) / lam**n
    p = 1.0
    for _ in range(n):
        p *= float(T.w(np.array([0.5 + v]))[0]) / lam
        if p < 1e-300:
            return 0.0
        v = min(T.a(v), 0.5)
    return p


def koenigs_cdf(T, u, n=44):
    """Koenigs function K(u) = lim_n A^n(1/2 + u / lambda^n) of the transport map T."""
    lam = T.lam
    v = abs(u) / lam**n
    for _ in range(n):
        v = min(T.a(v), 0.5)
    return 0.5 + np.sign(u) * v


# ---------------------------------------------------- limit law of the flow
def flow_limit_law(T, ngrid=6001):
    """Limit law of the flow of a single-well kernel.

    The function h of the paper (equation (38)) satisfies h' phi = kappa h
    with h'(1/2) = 1 and kappa = lambda - 1, and its inverse is the
    distribution function of the limit law of the flow.

    Returns arrays (omz, h, dens) on a graded grid of the upper half (1/2, 1):
    omz = 1 - z, h = h(z), and dens = 1 / h'(z), the density of the limit law
    at the point h(z)."""
    kap = T.lam - 1.0
    omz = 0.5 * np.geomspace(1.0, 1e-12, ngrid)[1:]          # 1 - z, decreasing to 0
    s = 0.5 - omz                                            # s = z - 1/2 in (0, 1/2)
    keep = s > 1e-7
    omz, s = omz[keep], s[keep]
    # phi on the upper half, computed from the centered map to avoid cancellation
    phi = omz - (0.5 - np.array([T.a(x) for x in s]))        # = A(z) - z
    g = kap / phi - 1.0 / s                                  # integrable at s = 0
    I0 = g[0] * s[0]
    I = np.concatenate([[I0], I0 + np.cumsum(0.5 * (g[1:] + g[:-1]) * np.diff(s))])
    h = s * np.exp(I)
    dens = phi / (kap * h)                                   # 1 / h'(z)
    return omz, h, dens
