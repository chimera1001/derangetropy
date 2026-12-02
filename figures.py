#!/usr/bin/env python3
"""
figures.py -- generates the five figures of

    M. Ataei, "Derangetropy Operators".

  Figure 1  fig_three_operators.pdf   five densities and their Types I, II, III operators
  Figure 2  fig_running_example.pdf   the canonical operator on the uniform law (iteration)
  Figure 3  fig_flow_gallery.pdf      flow of the uniform law, information ledgers, limit laws
  Figure 4  fig_three_types.pdf       Types I, II, III: kernels, Koenigs laws, flow limit laws
  Figure 5  fig_selection.pdf         rank-based selection: finite-population experiments

Run:  python3 figures.py [output_directory]          (about half a minute)

The default output directory is ./figures.  The experiments behind Figure 5
are defined in simulations.py and use fixed seeds.
"""
import logging
import os
import sys
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import quad
from scipy.stats import norm

from derangetropy import (PI, KERNELS, Transport, koenigs_density, flow_limit_law, w_I, w_II, w_III, operator,
                          A_canonical as A, iterate_density_canonical as iter_density,
                          koenigs_density_canonical as K_density, poisson_kernel)
from simulations import (DIFF, experiment_canonical, experiment_median3, experiment_tournament,
                         experiment_remedian, tournament_speed)

logging.getLogger("fontTools").setLevel(logging.ERROR)       # silence font-subsetting messages
OUT = sys.argv[1] if len(sys.argv) > 1 else "figures"
SAVE = {"metadata": {"CreationDate": None}}                  # no time stamp, so that the files are reproducible
plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.linewidth": 0.6,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "legend.frameon": False, "legend.fontsize": 7, "lines.linewidth": 1.0, "mathtext.fontset": "cm",
    "axes.titlesize": 8, "pdf.fonttype": 42,
})
K = "black"
G = "0.55"


def panel(ax, letter, loc="tl"):
    x, ha = (0.03, "left") if loc[1] == "l" else (0.97, "right")
    y, va = (0.95, "top") if loc[0] == "t" else (0.05, "bottom")
    ax.text(x, y, "(%s)" % letter, transform=ax.transAxes, va=va, ha=ha, fontsize=8)


# =================================================================== Fig 1
def fig_three_operators():
    """Five densities (left) and their derangetropy operators of Types I, II
    and III (right)."""
    semi = lambda x: np.sqrt(np.maximum(1 - x * x, 0.0))
    # name: (density, distribution function, grid, x-limits, x-ticks, upper y-limit of the left panel)
    laws = [
        ("uniform", lambda x: np.ones_like(x), lambda x: x,
         np.linspace(1e-4, 1 - 1e-4, 2001), None, [0, 0.5, 1], None),
        ("normal", norm.pdf, norm.cdf,
         np.linspace(-3.2, 3.2, 2001), (-3.45, 3.45), [-2, 0, 2], None),
        ("exponential", lambda x: np.exp(-x), lambda x: -np.expm1(-x),
         np.linspace(1e-4, 5.0, 2001), None, [0, 2, 4], None),
        ("semicircle", lambda x: 2 / PI * semi(x), lambda x: 0.5 + (x * semi(x) + np.arcsin(x)) / PI,
         np.linspace(-1 + 1e-6, 1 - 1e-6, 2001), None, [-1, 0, 1], None),
        ("arcsine", lambda x: 1 / (PI * np.sqrt(x * (1 - x))), lambda x: 2 / PI * np.arcsin(np.sqrt(x)),
         np.linspace(1e-5, 1 - 1e-5, 4001), None, [0, 0.5, 1], 4.0),
    ]
    style = {"font.family": "sans-serif", "font.size": 10, "axes.linewidth": 0.7, "lines.linewidth": 1.1,
             "xtick.major.width": 0.7, "xtick.major.size": 3.5, "xtick.labelsize": 8.5, "axes.unicode_minus": False}
    with plt.rc_context(style):
        fig, ax = plt.subplots(5, 2, figsize=(6.2, 8.6))
        for row, (name, pdf, cdf, x, xlim, ticks, top) in enumerate(laws):
            if xlim is None:
                pad = 0.06 * (x[-1] - x[0])
                xlim = (x[0] - pad, x[-1] + pad)
            left, right = ax[row]
            left.plot(x, pdf(x), color=K)
            left.set_ylabel(r"$f(x)$")
            curves = [operator(w, pdf, cdf)(x) for w in (w_I, w_II, w_III)]
            for y, ls in zip(curves, ("-.", "--", "-")):
                right.plot(x, y, color=K, ls=ls)
            right.set_ylabel(r"$\rho[f](x)$")
            for a, ymax in ((left, pdf(x).max() if top is None else top / 1.08), (right, max(c.max() for c in curves))):
                a.set_xlim(*xlim)
                a.set_ylim(-0.054 * ymax, 1.08 * ymax)
                a.set_xticks(ticks)
                a.set_yticks([])
        # margins in points on the 446.4 x 619.2 pt page
        fig.subplots_adjust(left=18.0 / 446.4, right=443.4 / 446.4, bottom=18.22 / 619.2, top=616.2 / 619.2,
                            wspace=21.0 / 202.2, hspace=21.22 / 102.62)
        fig.savefig(os.path.join(OUT, "fig_three_operators.pdf"), **SAVE)
        plt.close(fig)


# =================================================================== Fig 2
def fig_running_example():
    fig, ax = plt.subplots(1, 3, figsize=(6.6, 2.15))
    z = np.linspace(0, 1, 1201)
    # (a) transport map and two cobweb orbits
    ax[0].plot(z, A(z), color=K)
    ax[0].plot(z, z, color=G, lw=0.6, ls="--")
    for z0 in (0.54, 0.46):
        xs, ys, c = [z0], [z0], z0
        for _ in range(6):
            xs += [c, A(c)]
            ys += [A(c), A(c)]
            c = A(c)
        ax[0].plot(xs, ys, color=G, lw=0.6)
    ax[0].plot([0, 0.5, 1], [0, 0.5, 1], "o", ms=2.5, color=K)
    ax[0].set_xlabel(r"rank $z$")
    ax[0].set_ylabel(r"$A(z)$")
    ax[0].set_xlim(0, 1), ax[0].set_ylim(0, 1)
    panel(ax[0], "a")
    # (b) iterates of the uniform law
    styles = ["-", "--", "-.", ":"]
    for n, ls in zip(range(4), styles):
        ax[1].plot(z, iter_density(z.copy(), n), color=K, ls=ls, label=r"$n=%d$" % n)
    ax[1].set_xlabel(r"$x$")
    ax[1].set_ylabel(r"$\rho^{\,n}[\mathcal{U}](x)$")
    ax[1].set_xlim(0, 1), ax[1].set_ylim(0, 8.4)
    ax[1].legend(loc="upper right", handlelength=2.2)
    panel(ax[1], "b")
    # (c) rescaled iterates and the Koenigs density
    u = np.linspace(-2.2, 2.2, 1201)
    for n, ls in zip((1, 2, 3), ("--", "-.", ":")):
        zz = 0.5 + u / 2.0**n
        d = np.where((zz > 0) & (zz < 1), iter_density(np.clip(zz, 0, 1), n) / 2.0**n, 0.0)
        ax[2].plot(u, d, color=K, ls=ls, lw=0.8, label=r"$n=%d$" % n)
    ax[2].plot(u, K_density(u), color=K, lw=1.3, label=r"$\mathcal{K}$")
    ax[2].set_xlabel(r"$u = 2^{n}(x-\frac{1}{2})$")
    ax[2].set_ylabel("rescaled density")
    ax[2].set_xlim(-2.2, 2.2), ax[2].set_ylim(0, 1.25)
    ax[2].legend(loc="upper right", handlelength=2.2)
    panel(ax[2], "c")
    fig.tight_layout(pad=0.4, w_pad=1.0)
    fig.savefig(os.path.join(OUT, "fig_running_example.pdf"), **SAVE)
    plt.close(fig)


# =================================================================== Fig 3
def fig_flow_gallery():
    fig, ax = plt.subplots(1, 3, figsize=(6.6, 2.15))
    z = np.linspace(0, 1, 2001)
    # (a) flow of the uniform law: Poisson kernels
    for t, ls in zip((0.0, 0.5, 1.0, 2.0), ("-", "--", "-.", ":")):
        ax[0].plot(z, poisson_kernel(z, t), color=K, ls=ls, label=r"$t=%g$" % t)
    ax[0].set_xlabel(r"$x$")
    ax[0].set_ylabel(r"$f_t(x)$")
    ax[0].set_xlim(0, 1), ax[0].set_ylim(0, 8.4)
    ax[0].legend(loc="upper right", handlelength=2.2)
    panel(ax[0], "a")
    # (b) information ledgers
    t = np.linspace(0, 6, 400)
    ax[1].plot(t, 2 * np.log(np.cosh(t / 2)), color=K, label=r"flow, $2\log\cosh(t/2)$")
    ax[1].plot(t, t - 2 * np.log(2), color=K, ls="--", lw=0.6)
    ns = np.arange(0, 7)
    Dn = []
    for n in ns:
        if n == 0:
            Dn.append(0.0)
            continue
        f = lambda u: (lambda p: p * np.log(p) if p > 0 else 0.0)(float(iter_density(np.array([0.5 + u / 2.0**n]), n)[0]) / 2.0**n)
        Hn = -2 * quad(f, 0, 2.0 ** (n - 1), limit=400, points=[0.5, 1, 2, 3] if n > 2 else None)[0]
        Dn.append(n * np.log(2) - Hn)
    ax[1].plot(ns, Dn, "o", ms=3, mfc="white", color=K, label=r"iteration, $D(f_n\Vert f)$")
    ax[1].plot(t, t * np.log(2) - 0.5211203863, color=K, ls=":", lw=0.8)      # H(K), see constants.py
    ax[1].set_xlabel(r"time $t$ or step $n$")
    ax[1].set_ylabel("relative entropy (nats)")
    ax[1].set_xlim(0, 6), ax[1].set_ylim(-0.3, 4.9)
    ax[1].legend(loc="upper left", bbox_to_anchor=(0.0, 0.92), handlelength=1.8)
    panel(ax[1], "b")
    # (c) the three limit laws, normalized to unit density at the center
    u = np.linspace(0, 3.2, 800)
    ax[2].semilogy(u, K_density(u), color=K, label=r"Koenigs $\mathcal{K}$ (map)")
    ax[2].semilogy(u, 1 / (1 + PI**2 * u**2), color=K, ls="--", label="Cauchy (flow)")
    ax[2].semilogy(u, 1 / np.cosh(PI * u), color=K, ls="-.", label="secant (diffusion)")
    ax[2].set_xlabel(r"$u$")
    ax[2].set_ylabel("density")
    ax[2].set_xlim(0, 3.2), ax[2].set_ylim(1e-7, 2.5)
    ax[2].legend(loc="lower left", handlelength=2.2)
    panel(ax[2], "c", "tr")
    fig.tight_layout(pad=0.4, w_pad=1.0)
    fig.savefig(os.path.join(OUT, "fig_flow_gallery.pdf"), **SAVE)
    plt.close(fig)


# =================================================================== Fig 4
def fig_three_types():
    fig, ax = plt.subplots(1, 3, figsize=(6.6, 2.15))
    z = np.linspace(0, 1, 801)
    sty = {"I": "-.", "II": "--", "III": "-"}
    lab = {"I": "Type I", "II": "Type II", "III": "Type III"}
    for nm in ("I", "II", "III"):
        wf, d = KERNELS[nm]
        ax[0].plot(z, wf(z), color=K, ls=sty[nm], label=lab[nm])
        T = Transport(wf)
        u = np.linspace(0, 3.6, 361)
        dens = np.array([koenigs_density(T, x) for x in u])
        ax[1].semilogy(u, np.maximum(dens, 1e-300), color=K, ls=sty[nm])
        omz, h, hd = flow_limit_law(T)
        ax[2].loglog(h, hd, color=K, ls=sty[nm])
    ax[0].set_xlabel(r"rank $z$"), ax[0].set_ylabel(r"kernel $w(z)$")
    ax[0].set_xlim(0, 1), ax[0].set_ylim(0, 2.45)
    ax[0].legend(loc="lower center", handlelength=2.2)
    panel(ax[0], "a")
    ax[1].set_xlabel(r"$u$"), ax[1].set_ylabel(r"Koenigs density $K_w'(u)$")
    ax[1].set_xlim(0, 3.6), ax[1].set_ylim(1e-9, 3)
    panel(ax[1], "b", "tr")
    ax[2].set_xlabel(r"$u$"), ax[2].set_ylabel(r"flow limit density $H_w'(u)$")
    ax[2].set_xlim(0.05, 300), ax[2].set_ylim(1e-9, 3)
    panel(ax[2], "c", "tr")
    fig.tight_layout(pad=0.4, w_pad=1.0)
    fig.savefig(os.path.join(OUT, "fig_three_types.pdf"), **SAVE)
    plt.close(fig)


# =================================================================== Fig 5
def fig_selection():
    fig, ax = plt.subplots(2, 2, figsize=(6.6, 4.3))
    D = DIFF
    # (a) canonical kernel -> secant law
    x = experiment_canonical()
    xc = x - np.median(x)
    g = np.linspace(-4, 4, 600)
    ax[0, 0].hist(xc, bins=80, range=(-4, 4), density=True, color="0.80", edgecolor="none")
    ax[0, 0].plot(g, 1 / (PI * np.sqrt(D)) / np.cosh(g / np.sqrt(D)), color=K)
    ax[0, 0].set_xlabel(r"$x - m$"), ax[0, 0].set_ylabel("density")
    ax[0, 0].set_xlim(-4, 4)
    ax[0, 0].set_title(r"$w = 2\sin^2(\pi z)$, hyperbolic secant law")
    panel(ax[0, 0], "a")
    # (b) median-of-three -> logistic law
    x = experiment_median3()
    xc = x - np.median(x)
    ax[0, 1].hist(xc, bins=80, range=(-4, 4), density=True, color="0.80", edgecolor="none")
    s = np.sqrt(D)
    ax[0, 1].plot(g, 1 / (4 * s) / np.cosh(g / (2 * s)) ** 2, color=K)
    ax[0, 1].set_xlabel(r"$x - m$"), ax[0, 1].set_ylabel("density")
    ax[0, 1].set_xlim(-4, 4)
    ax[0, 1].set_title(r"median of three, $w = 6z(1-z)$, logistic law")
    panel(ax[0, 1], "b")
    # (c) three-way tournament -> traveling law
    c_th = tournament_speed()
    ts, med = experiment_tournament()
    late = ts >= 20
    ax[1, 0].plot(ts, med, "o", ms=2.5, mfc="white", color=K, label="population median")
    b = np.mean(med[late] - c_th * ts[late])
    ax[1, 0].plot(ts, c_th * ts + b, color=K, lw=0.8, label=r"slope $c = %.3f$ (mean-rank rule)" % c_th)
    ax[1, 0].set_xlabel(r"time $t$"), ax[1, 0].set_ylabel(r"median position")
    ax[1, 0].set_title(r"tournament $(p_1,p_2,p_3) = (0.1,0.6,0.3)$, traveling law")
    ax[1, 0].legend(loc="lower right")
    panel(ax[1, 0], "c")
    # (d) remedian with base 3 -> Koenigs law of the median-of-three kernel
    y = experiment_remedian()
    T = Transport(KERNELS["med3"][0])
    u = np.linspace(0, 2.4, 241)
    dens = np.array([koenigs_density(T, v) for v in u])
    ax[1, 1].hist(y, bins=90, range=(-2.4, 2.4), density=True, color="0.80", edgecolor="none")
    ax[1, 1].plot(np.concatenate([-u[::-1], u]), np.concatenate([dens[::-1], dens]), color=K)
    ax[1, 1].set_xlabel(r"$(3/2)^k f(m)\,(R_k - m)$"), ax[1, 1].set_ylabel("density")
    ax[1, 1].set_xlim(-2.4, 2.4)
    ax[1, 1].set_title(r"remedian, base 3, $n = 3^{7}$, Koenigs law")
    panel(ax[1, 1], "d")
    fig.tight_layout(pad=0.5, w_pad=1.2, h_pad=1.0)
    fig.savefig(os.path.join(OUT, "fig_selection.pdf"), **SAVE)
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for make in (fig_three_operators, fig_running_example, fig_flow_gallery, fig_three_types, fig_selection):
        make()
        print("written:", make.__name__)
    print("figures written to", os.path.abspath(OUT))
