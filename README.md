# Derangetropy Operators: code

This repository contains the code that generates the figures, the numerical
constants, and the simulation results of the paper

> M. Ataei, *Derangetropy Operators*, manuscript under review at *Entropy* (MDPI), 2026.

A derangetropy operator reweights a probability density by a fixed profile of
its own distribution function,

    rho_w[f](x) = w(F(x)) f(x),

where the kernel `w` is a probability density on `[0, 1]`. The paper studies
the iteration of these operators, their continuous-time flow, the flow opposed
by diffusion, and randomized versions, and it applies the theory to rank-based
selection in evolutionary dynamics. Every numerical statement of the paper can
be regenerated with the four scripts below.

Theorem, equation, and figure numbers in this repository are those of the
revised manuscript.

## Contents

| File | Purpose |
|---|---|
| `derangetropy.py` | Library: the kernels of Types I, II, and III and of the median of three, the operator, transport maps, Koenigs laws, and limit laws of the flow |
| `constants.py` | The numerical constants printed in the paper, recomputed from their definitions and compared with the printed values |
| `simulations.py` | The finite-population experiments of Section 9 (Moran model with rank-dependent reproduction, remedian) |
| `checks.py` | Numerical checks of the closed-form results (117 checks) |
| `figures.py` | Figures 1 to 5 |
| `run_all.sh` | Runs the four scripts and compares their output with `expected_output/` |
| `expected_output/` | Output of `constants.py`, `simulations.py`, and `checks.py` on the tested configuration |
| `figures/` | The five figures as produced by `figures.py` |

## Requirements

Python 3 with NumPy, SciPy, mpmath, and Matplotlib:

    pip install -r requirements.txt

The code was tested with Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1,
mpmath 1.3.0, and Matplotlib 3.11.2. No data files are needed. The paper uses
no external data.

## Usage

    python3 constants.py       # about 15 seconds
    python3 simulations.py     # about 25 seconds
    python3 checks.py          # about 40 seconds
    python3 figures.py         # about 30 seconds, writes the PDF files to figures/

or, to run everything and compare the text output with the reference output,

    bash run_all.sh

The run times are indicative. Each script uses one core. `constants.py` and `checks.py` exit with a nonzero status if a computed value
disagrees with the paper.

## What each script reproduces

### Figures (`figures.py`)

| Figure | File | Content |
|---|---|---|
| 1 | `fig_three_operators.pdf` | Five densities and their operators of Types I, II, and III |
| 2 | `fig_running_example.pdf` | Canonical operator on the uniform law: transport map, iterates, Koenigs density |
| 3 | `fig_flow_gallery.pdf` | Flow of the uniform law, relative-entropy ledgers, the three limit laws |
| 4 | `fig_three_types.pdf` | Types I, II, and III: kernels, Koenigs densities, limit laws of the flow |
| 5 | `fig_selection.pdf` | Rank-based selection in finite populations, simulated and predicted |

### Numerical constants (`constants.py`)

| Constant | Value | Place in the paper |
|---|---|---|
| Chernoff information of the canonical update | 0.109 | Remark 2 |
| Koenigs law of the canonical kernel: variance, excess kurtosis, entropy | 0.166, 0.164, 0.521 | Theorem 5, Section 4 |
| Koenigs law of the canonical kernel: tail exponent `log 3 / log 2` | 1.585 | Section 8 |
| Remedian with base 3: rate exponent, tail exponent, variance, excess kurtosis | 0.369, 1.710, 0.162, 0.069 | Example 4 |
| Types I and II: tail exponents of the Koenigs laws | 2.038, 1.264 | Section 8 |
| Types I and II: tail indices of the limit laws of the flow | 2.468, 1.369 | Sections 5 and 8 |
| Predicted variances, speed, and sampling resolution of the experiments | 0.617, 0.822, 0.237, 0.005 | Section 9 |

The Chernoff information and the constants of the Koenigs laws are computed
with mpmath at 30 significant digits. The others are closed forms.

### Experiments of Section 9 (`simulations.py`)

| Experiment | Simulated | Predicted |
|---|---|---|
| Canonical scheme with mutation: Kolmogorov distance to the secant law | 0.004 | below the sampling resolution 0.005 |
| Canonical scheme with mutation: variance | 0.610 | 0.617 |
| Median of three with mutation: Kolmogorov distance to the logistic law | 0.003 | below the sampling resolution 0.005 |
| Median of three with mutation: variance | 0.817 | 0.822 |
| Three-way tournament (0.1, 0.6, 0.3): speed of the population median | 0.235 | 0.237 |
| Remedian with base 3 on 3^7 inputs: variance, excess kurtosis | 0.161, 0.069 | 0.162, 0.069 |

**Moran model with rank-dependent reproduction.** `N` individuals carry real
trait values. Each trait performs an independent Brownian motion of
diffusivity `D`. At rate one per individual, a selection event occurs: a
parent is chosen by the selection scheme, and a copy of its trait replaces
the trait of an individual chosen uniformly at random.

* Canonical scheme: the rank of the parent has density `2 sin^2(pi z)`.
* Median of three: three individuals are drawn at random and the median is the parent.
* Three-way tournament: three individuals are drawn at random, and the least
  fit, the median, or the fittest is the parent with probabilities
  `(p1, p2, p3) = (0.1, 0.6, 0.3)`.

**Discretization.** Time advances in steps of length `dt`. In each step, every
trait receives a Gaussian increment of variance `2 D dt`, the population is
ranked, and a Poisson(`N dt`) number of selection events takes place. All the
events of a step use the ranking made at the start of the step.

**Parameters.**

| Experiment | N | D | dt | Start | Observed |
|---|---|---|---|---|---|
| Canonical | 40,000 | 1/4 | 0.02 | `3E - 1`, `E` standard exponential | `t = 14` |
| Median of three | 40,000 | 1/4 | 0.02 | `3E - 1`, `E` standard exponential | `t = 20` |
| Three-way tournament | 80,000 | 1/4 | 0.01 | standard normal | `t = 2, 4, ..., 60` |

The Kolmogorov distance is taken between the empirical law, centered at its
median, and the predicted law of width `sqrt(D)`. The speed of the three-way
tournament is the least-squares slope of the population median over
`20 <= t <= 60`.

**Remedian.** The remedian with base 3 (recursive median of three) is applied
to `3^7` independent standard normal inputs, with 120,000 replications. The
result `R` is normalized as `(3/2)^7 f(m) (R - m)`, where `f(m) = 1/sqrt(2 pi)`
and `m = 0`.

### Closed-form results (`checks.py`)

Each check evaluates one statement of the paper by an independent numerical
method (quadrature, a finite-difference solution, or a Monte Carlo experiment
with a fixed seed) and compares the result with the closed form.

| Block | Statement |
|---|---|
| 1 | One-step identities of the canonical operator, for three laws (eq. (18), Remark 2) |
| 2 | Bernoulli experiment (Proposition 2) |
| 3 | Information acquired by rank-based selection schemes (Table 1, eqs. (68), (69)) |
| 4 | Types I and II: normalization, multipliers, one-step divergences (Lemma 1, Proposition 7) |
| 5 | Koenigs law of the canonical kernel: Schroeder equation, exact representation, tail law (Theorem 5, Proposition 3) |
| 6 | Flow: Poisson kernel, Cauchy representation, relative entropies, entropy formula (Theorem 7) |
| 7 | Flows of single-well kernels: closed forms and tail indices (Theorem 9) |
| 8 | Steady laws: energies and spectral gaps (Propositions 4 and 5) |
| 9 | Traveling law of the three-way tournament against a finite-difference solution (Theorem 12, Proposition 10) |
| 10 | Randomized cascade: moment function, variance identity, Lyapunov exponents (Theorems 14 and 16) |
| 11 | Amari-Chentsov tensor of the Cauchy family (Section 5) |

## Reproducibility

All random number generators are seeded, so each script prints the same output
on every run. The files in `expected_output/` were produced with the versions
listed under Requirements, and `run_all.sh` reports whether a new run agrees
with them character by character.

With other versions of the libraries, the last printed digits can differ, and
the random streams of NumPy can differ. In that case, the simulated values of
Section 9 agree with the reference values to within the sampling error, which
is of order `N^(-1/2) = 0.005`, and the Monte Carlo checks in `checks.py`
remain within their tolerances, which are several standard errors wide.

## Citation

If you use this code, please cite the paper:

    M. Ataei, Derangetropy Operators, manuscript under review at Entropy (MDPI), 2026.

## Contact

Masoud Ataei, Department of Mathematical and Computational Sciences,
University of Toronto Mississauga, masoud.ataei@utoronto.ca

## License

MIT License. See `LICENSE`.
