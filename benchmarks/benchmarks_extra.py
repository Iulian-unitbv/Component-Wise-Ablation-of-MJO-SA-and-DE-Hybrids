"""
Additional scalable test functions from the optimization literature, plus a
"stress" suite of shifted and rotated problems.

BENCHMARKS_EXTRA has the same layout as benchmarks.BENCHMARKS:

    name -> (function, lower bound, upper bound, optimum position value, optimum fitness)

where the optimum position value is a scalar (every coordinate equal) or None
when the optimizer differs per coordinate (Dixon-Price; see
`dixon_price_optimum`). All functions are defined for any dimension n >= 2
(Powell uses the largest multiple of 4 not exceeding n) and all have optimum
fitness 0, so the reported value is the error.

Groups:
* unimodal, well conditioned:  SumSquares, Schwefel 2.22, Schwefel 1.2,
  Schwefel 2.21, Step, Quartic, SumPowers
* unimodal, ill conditioned ("stress" on scaling): Elliptic, BentCigar, Discus,
  DixonPrice, Powell
* multimodal: Levy, Alpine, Salomon, StyblinskiTang, Weierstrass, HappyCat

`stress_suite(dim)` returns shifted + rotated versions of classical functions.
Shifting moves the optimum away from the centre of the domain (many swarm
algorithms are biased toward the centre/origin); rotation removes separability
(coordinate-wise operators stop working).
"""

from __future__ import annotations

import numpy as np

from benchmarks.benchmarks_classical import ackley, griewank, rastrigin, rosenbrock, sphere, zakharov

__all__ = ["BENCHMARKS_EXTRA", "stress_suite", "dixon_price_optimum",
           "shifted_rotated"]

_ST_MIN = 39.16616570377142  # |min| of the Styblinski-Tang term per dimension


# ------------------------------ unimodal ------------------------------ #
def sum_squares(x):
    i = np.arange(1, x.size + 1)
    return float(np.sum(i * x**2))


def schwefel_222(x):
    a = np.abs(x)
    return float(np.sum(a) + np.prod(a))


def schwefel_12(x):
    return float(np.sum(np.cumsum(x) ** 2))


def schwefel_221(x):
    return float(np.max(np.abs(x)))


def step(x):
    return float(np.sum(np.floor(x + 0.5) ** 2))


def quartic(x):
    i = np.arange(1, x.size + 1)
    return float(np.sum(i * x**4))


def sum_powers(x):
    i = np.arange(1, x.size + 1)
    return float(np.sum(np.abs(x) ** (i + 1)))


# ------------------------- ill-conditioned ---------------------------- #
def elliptic(x):
    n = x.size
    w = 1e6 ** (np.arange(n) / max(n - 1, 1))
    return float(np.sum(w * x**2))


def bent_cigar(x):
    return float(x[0] ** 2 + 1e6 * np.sum(x[1:] ** 2))


def discus(x):
    return float(1e6 * x[0] ** 2 + np.sum(x[1:] ** 2))


def dixon_price(x):
    i = np.arange(2, x.size + 1)
    return float((x[0] - 1.0) ** 2 + np.sum(i * (2.0 * x[1:] ** 2 - x[:-1]) ** 2))


def dixon_price_optimum(n: int) -> np.ndarray:
    """Global minimizer of Dixon-Price: x_i = 2^(-(2^i - 2) / 2^i), i = 1..n."""
    i = np.arange(1, n + 1, dtype=float)
    return 2.0 ** (-(2.0**i - 2.0) / 2.0**i)


def powell(x):
    m = (x.size // 4) * 4
    a, b, c, d = x[0:m:4], x[1:m:4], x[2:m:4], x[3:m:4]
    return float(np.sum((a + 10 * b) ** 2 + 5 * (c - d) ** 2
                        + (b - 2 * c) ** 4 + 10 * (a - d) ** 4))


# ----------------------------- multimodal ----------------------------- #
def levy(x):
    w = 1.0 + (x - 1.0) / 4.0
    head = np.sin(np.pi * w[0]) ** 2
    mid = np.sum((w[:-1] - 1.0) ** 2 * (1.0 + 10.0 * np.sin(np.pi * w[:-1] + 1.0) ** 2))
    tail = (w[-1] - 1.0) ** 2 * (1.0 + np.sin(2.0 * np.pi * w[-1]) ** 2)
    return float(head + mid + tail)


def alpine(x):
    return float(np.sum(np.abs(x * np.sin(x) + 0.1 * x)))


def salomon(x):
    r = np.sqrt(np.sum(x**2))
    return float(1.0 - np.cos(2.0 * np.pi * r) + 0.1 * r)


def styblinski_tang(x):
    """Shifted by 39.166...*n so that the global minimum value is 0."""
    return float(0.5 * np.sum(x**4 - 16.0 * x**2 + 5.0 * x) + _ST_MIN * x.size)


_WK = np.arange(21)
_WA, _WB = 0.5**_WK, 3.0**_WK
_W0 = float(np.sum(_WA * np.cos(np.pi * _WB)))


def weierstrass(x):
    s = np.sum(_WA * np.cos(2.0 * np.pi * _WB * (x[:, None] + 0.5)))
    return float(s - x.size * _W0)


def happycat(x):
    n = x.size
    r2 = np.sum(x**2)
    return float(((r2 - n) ** 2) ** 0.125 + (0.5 * r2 + np.sum(x)) / n + 0.5)


BENCHMARKS_EXTRA: dict[str, tuple] = {
    # unimodal
    "SumSquares":     (sum_squares,     -10.0,   10.0,   0.0, 0.0),
    "Schwefel2.22":   (schwefel_222,    -10.0,   10.0,   0.0, 0.0),
    "Schwefel1.2":    (schwefel_12,    -100.0,  100.0,   0.0, 0.0),
    "Schwefel2.21":   (schwefel_221,   -100.0,  100.0,   0.0, 0.0),
    "Step":           (step,           -100.0,  100.0,   0.0, 0.0),
    "Quartic":        (quartic,          -1.28,   1.28,  0.0, 0.0),
    "SumPowers":      (sum_powers,       -1.0,    1.0,   0.0, 0.0),
    # ill-conditioned
    "Elliptic":       (elliptic,       -100.0,  100.0,   0.0, 0.0),
    "BentCigar":      (bent_cigar,     -100.0,  100.0,   0.0, 0.0),
    "Discus":         (discus,         -100.0,  100.0,   0.0, 0.0),
    "DixonPrice":     (dixon_price,     -10.0,   10.0,  None, 0.0),
    "Powell":         (powell,           -4.0,    5.0,   0.0, 0.0),
    # multimodal
    "Levy":           (levy,            -10.0,   10.0,   1.0, 0.0),
    "Alpine":         (alpine,          -10.0,   10.0,   0.0, 0.0),
    "Salomon":        (salomon,        -100.0,  100.0,   0.0, 0.0),
    "StyblinskiTang": (styblinski_tang,  -5.0,    5.0,  -2.903534027771177, 0.0),
    "Weierstrass":    (weierstrass,      -0.5,    0.5,   0.0, 0.0),
    "HappyCat":       (happycat,         -2.0,    2.0,  -1.0, 0.0),
}


# ------------------------------ stress suite -------------------------- #
def shifted_rotated(f, x_star: np.ndarray, shift: np.ndarray, rot: np.ndarray):
    """g(x) = f(R (x - o) + x*): optimum moves to o, variables are coupled."""
    def g(x):
        return f(rot @ (np.asarray(x, dtype=float) - shift) + x_star)
    return g


_STRESS_BASE = {
    # name: (function, lb, ub, optimum coordinate value)
    "Sphere":     (sphere,     -100.0, 100.0, 0.0),
    "Elliptic":   (elliptic,   -100.0, 100.0, 0.0),
    "BentCigar":  (bent_cigar, -100.0, 100.0, 0.0),
    "Rosenbrock": (rosenbrock,  -30.0,  30.0, 1.0),
    "Rastrigin":  (rastrigin,    -5.12,  5.12, 0.0),
    "Griewank":   (griewank,   -600.0, 600.0, 0.0),
    "Ackley":     (ackley,      -32.0,  32.0, 0.0),
    "Zakharov":   (zakharov,     -5.0,  10.0, 0.0),
}


def stress_suite(dim: int, seed: int = 2026) -> dict[str, tuple]:
    """Shifted + rotated problems: name -> (f, lb, ub, optimum vector, 0.0).

    The shift is drawn in the central 60% of each range (never at the centre
    on purpose) and the rotation is a random orthogonal matrix; both are fixed
    by `seed`, so every algorithm sees the same problems.
    """
    rng = np.random.default_rng(seed)
    suite: dict[str, tuple] = {}
    for name, (f, lb, ub, xo) in _STRESS_BASE.items():
        shift = lb + (ub - lb) * (0.2 + 0.6 * rng.random(dim))
        q, r = np.linalg.qr(rng.normal(size=(dim, dim)))
        rot = q * np.sign(np.diag(r))
        g = shifted_rotated(f, np.full(dim, xo), shift, rot)
        suite[f"SR-{name}"] = (g, lb, ub, shift, 0.0)
    return suite
