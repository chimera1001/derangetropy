#!/usr/bin/env python3
"""
simulations.py -- finite-population experiments of Section 9 of

    M. Ataei, "Derangetropy Operators".

(1) Rank-based selection with mutation (a Moran model with rank-dependent
    reproduction).  N individuals carry real trait values.  Each trait moves
    as a Brownian motion of diffusivity D.  At rate one per individual a
    selection event occurs: a parent is chosen by the selection scheme, and a
    copy of its trait replaces that of an individual chosen uniformly at
    random.  As N grows, the distribution function F of the trait follows the
    rank reaction-diffusion equation

        dF/dt = D d^2F/dx^2 + A_w(F) - F,

    where w is the density of the rank of the chosen parent.

    Schemes        'canonical'    w = 2 sin^2(pi z)     ->  hyperbolic secant law
                   'med3'         w = 6 z (1 - z)       ->  logistic law
                   (p1, p2, p3)   three-way tournament  ->  traveling logistic law

    Discretization.  Time advances in steps of length dt.  In each step every
    trait receives a Gaussian increment of variance 2 D dt, the population is
    ranked, and a Poisson(N dt) number of selection events takes place.  All
    the events of a step use the ranking made at the start of the step.

(2) Selection without mutation: the remedian with base 3 (recursive median of
    three) on 3^k independent inputs.

Run:  python3 simulations.py          (about half a minute)

The seeds are fixed, so the output is reproducible.  The values quoted in the
manuscript are printed next to the simulated ones.
"""
import numpy as np

PI = np.pi


# ------------------------------------------------------------- Moran model
def simulate(kernel, N=40000, D=0.25, dt=0.02, T=14.0, x0=None, seed=1, record=None):
    """Simulate the Moran model up to time T and return the sorted traits.

    kernel : 'canonical', 'med3', or a triple (p1, p2, p3) of probabilities
             of choosing the least fit, the median, or the fittest of three
    x0     : initial traits; by default 3 E - 1 with E standard exponential
    record : optional list of times; if given, the function also returns a
             dictionary time -> sorted traits at that time
    """
    rng = np.random.default_rng(seed)
    x = rng.exponential(1.0, N) * 3.0 - 1.0 if x0 is None else np.array(x0, float)
    snaps = {}
    if kernel == "canonical":
        zg = np.linspace(0, 1, 20001)
        Ag = zg - np.sin(2 * PI * zg) / (2 * PI)             # transport map, for inverse sampling
    nsteps = int(round(T / dt))
    rec = set() if record is None else {int(round(r / dt)) for r in record}
    for step in range(1, nsteps + 1):
        x += np.sqrt(2 * D * dt) * rng.standard_normal(N)    # mutation
        x.sort()                                             # index = rank
        M = rng.poisson(N * dt)                              # number of selection events
        if kernel == "canonical":
            ranks = np.interp(rng.random(M), Ag, zg)         # rank with density 2 sin^2(pi z)
            parents = np.minimum((ranks * N).astype(int), N - 1)
        else:
            trio = np.sort(rng.integers(0, N, size=(M, 3)), axis=1)
            if kernel == "med3":
                parents = trio[:, 1]
            else:                                            # least fit / median / fittest of three
                which = rng.choice(3, size=M, p=np.asarray(kernel, float))
                parents = trio[np.arange(M), which]
        victims = rng.integers(0, N, size=M)
        x[victims] = x[parents]
        if step in rec:
            snaps[step * dt] = np.sort(x)
    return (np.sort(x), snaps) if record is not None else np.sort(x)


def kolmogorov_distance(x_sorted, cdf):
    """Kolmogorov distance between the empirical law of a sorted sample and
    the law with distribution function cdf."""
    n = len(x_sorted)
    F = cdf(x_sorted)
    i = np.arange(n)
    return max(np.max(F - i / n), np.max((i + 1) / n - F))


# ------------------------------------------------- the four experiments
N_POP, DIFF = 40000, 0.25
TOURNAMENT = (0.1, 0.6, 0.3)


def experiment_canonical():
    """Canonical scheme with mutation, observed at t = 14."""
    return simulate("canonical", N=N_POP, D=DIFF, dt=0.02, T=14.0)


def experiment_median3():
    """Median-of-three scheme with mutation, observed at t = 20."""
    return simulate("med3", N=N_POP, D=DIFF, dt=0.02, T=20.0)


def experiment_tournament():
    """Three-way tournament (p1, p2, p3) = (0.1, 0.6, 0.3) with mutation,
    2 N individuals, standard Gaussian start.  Returns the recording times
    t = 2, 4, ..., 60 and the population medians at these times."""
    times = list(np.arange(2.0, 60.01, 2.0))
    x0 = np.random.default_rng(11).standard_normal(2 * N_POP)
    _, snaps = simulate(TOURNAMENT, N=2 * N_POP, D=DIFF, dt=0.01, T=60.0, record=times, x0=x0, seed=11)
    ts = np.array(sorted(snaps))
    med = np.array([np.median(snaps[t]) for t in ts])
    return ts, med


def tournament_speed(p=TOURNAMENT, D=DIFF):
    """Speed of the traveling logistic law, c = (3/2) (p3 - p1) sqrt(2 D / (3 p2 - 1))."""
    return 1.5 * (p[2] - p[0]) * np.sqrt(2 * D / (3 * p[1] - 1))


def remedian3(k, reps, rng, sampler=None):
    """Remedian with base 3 on n = 3^k independent inputs; returns `reps` replications."""
    sampler = rng.standard_normal if sampler is None else sampler
    out, chunk = [], max(1, min(reps, 4_000_000 // 3**k))
    done = 0
    while done < reps:
        m = min(chunk, reps - done)
        x = sampler((m, 3**k))
        for _ in range(k):
            x = np.median(x.reshape(m, -1, 3), axis=2)
        out.append(x[:, 0])
        done += m
    return np.concatenate(out)


def experiment_remedian(k=7, reps=120000):
    """Remedian with base 3 on 3^k standard normal inputs, normalized as
    (3/2)^k f(m) (R_k - m) with f(m) = 1 / sqrt(2 pi) and m = 0."""
    rng = np.random.default_rng(2024)
    return 1.5**k / np.sqrt(2 * PI) * remedian3(k, reps, rng)


# ------------------------------------------------------------------ main
def row(label, simulated, predicted, quoted):
    print("  %-50s %10s %10s   %s" % (label, simulated, predicted, quoted))


if __name__ == "__main__":
    s = np.sqrt(DIFF)
    res = 1 / np.sqrt(N_POP)                                 # sampling resolution
    print("Section 9: rank-based selection in finite populations (Figure 5)")
    print("  N = %d, D = %.2f, sampling resolution N^(-1/2) = %.3f\n" % (N_POP, DIFF, 1 / np.sqrt(N_POP)))
    row("quantity", "simulated", "predicted", "manuscript")
    row("-" * 50, "-" * 10, "-" * 10, "-" * 13)

    # (a) canonical scheme: hyperbolic secant law of width sqrt(D)
    x = experiment_canonical()
    m = np.median(x)
    ks = kolmogorov_distance(x, lambda y: 2 / PI * np.arctan(np.exp((y - m) / s)))
    row("(a) canonical, distance to the secant law", "%.4f" % ks, "< %.4f" % res, "0.004")
    row("(a) canonical, variance", "%.4f" % x.var(), "%.4f" % (PI**2 * DIFF / 4), "0.610 / 0.617")

    # (b) median of three: logistic law of scale sqrt(D)
    x = experiment_median3()
    m = np.median(x)
    ks = kolmogorov_distance(x, lambda y: 1 / (1 + np.exp(-(y - m) / s)))
    row("(b) median of three, distance to the logistic law", "%.4f" % ks, "< %.4f" % res, "0.003")
    row("(b) median of three, variance", "%.4f" % x.var(), "%.4f" % (PI**2 * DIFF / 3), "0.817 / 0.822")

    # (c) three-way tournament: speed of the population median over 20 <= t <= 60
    ts, med = experiment_tournament()
    late = ts >= 20 - 1e-9
    speed = np.polyfit(ts[late], med[late], 1)[0]
    row("(c) three-way tournament, speed of the median", "%.4f" % speed, "%.4f" % tournament_speed(), "0.235 / 0.237")

    # (d) remedian with base 3: Koenigs law of the median-of-three kernel
    y = experiment_remedian()
    kurt = np.mean((y - y.mean()) ** 4) / y.var() ** 2 - 3
    row("(d) remedian, variance", "%.4f" % y.var(), "0.1620", "0.161 / 0.162")
    row("(d) remedian, excess kurtosis", "%.4f" % kurt, "0.0686", "0.069 / 0.069")

    print("\n  The last column gives the values printed in the manuscript (simulated / predicted).")
    print("  Distances are Kolmogorov distances between the empirical law, centered at its median,")
    print("  and the predicted law.  They are compared with the sampling resolution N^(-1/2).")
    print("  The speed in (c) is the least-squares slope of the population median over 20 <= t <= 60.")
    print("  The predicted values for (d) are computed in constants.py.")
