"""
Biparty multi-objective UAV path planning (BP-UAVPP) benchmark functions
BF1-BF6 and the 11 Multi-Party Multi-Objective Problem (MPMOP) environments
E1-E11 from the MJO paper (Sci. Rep. 16:22842, 2026, Eqs. 17-39, Tables 4 & 6).

Each BFk is a time-parameterized multi-objective function

    bf_k(x, t) -> np.ndarray of 2 or 3 objective values (minimization)

built from a "shape" part (functions of x1 [, x2] and t) multiplied by a
"distance" part d_k(x, t) >= 1 that measures how far the tail variables sit
from the time-dependent Pareto set. On the Pareto set d_k = 1.

Each environment E_m (Eqs. 29-39) is a multi-PARTY problem: the same BF
evaluated at 2-3 fixed time snapshots, one party per snapshot. `environment()`
returns the parties; `scalarize()` collapses an environment to a single
objective (equal-weight sum of all party objectives) so the single-objective
MJO implementations in this folder can run it.

Paper protocol for this suite: dimensions 12 / 28 / 52, 30 independent runs,
a budget of 1200 fitness evaluations, scored with MPIGD/MPHV (not reproduced
here - those require the true Pareto fronts).

RECONSTRUCTION NOTES. The PDF's text layer mangles several formulas; the
functions below follow the printed equations where legible and the CEC-2018
"DF" dynamic suite (which BF1-BF6 are adapted from) where not:
* BF2: alpha_t = 2.25 + 2cos(2*pi*t) is printed but appears in no legible
  term; it is computed and unused, as printed.
* BF3: d3 and its alpha_t/beta_t are the most damaged (Eq. 22); implemented
  DF9-style as documented at the function.
* BF6: the second penalty term of d6 (Eq. 28) is reconstructed from DF12.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "bf1", "bf2", "bf3", "bf4", "bf5", "bf6",
    "BF_SUITE", "ENVIRONMENTS", "bf_bounds", "environment", "scalarize",
]


# --------------------------------------------------------------------- #
# BF1 (Eqs. 17-18): smooth sigmoid-coupled pair, x1 in [1,4]
# --------------------------------------------------------------------- #
def bf1(x: np.ndarray, t: float) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    alpha_t = 5.0 * np.cos(0.5 * np.pi * t)
    g = 1.0 / (1.0 + np.exp(alpha_t * (x[0] - 2.5)))     # Pareto set: x_i = g
    d1 = 1.0 + np.sum((x[1:] - g) ** 2)
    f11 = d1 * (1.0 + t * x[0])
    f12 = d1 * (1.0 / x[0] + t)
    return np.array([f11, f12])


# --------------------------------------------------------------------- #
# BF2 (Eqs. 19-20): trigonometric coupling, non-convex front
# --------------------------------------------------------------------- #
def bf2(x: np.ndarray, t: float) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    _alpha_t = 2.25 + 2.0 * np.cos(2.0 * np.pi * t)      # printed but unused
    beta_t = 1.0
    gamma_t = np.sin(0.5 * np.pi * t)
    g = gamma_t * np.sin(4.0 * np.pi * np.abs(x[0]) ** beta_t) / (1.0 + abs(gamma_t))
    d2 = 1.0 + np.sum((x[1:] - g) ** 2)
    s = 0.1 * np.sin(3.0 * np.pi * x[0])
    return np.array([d2 * (x[0] + s), d2 * (1.0 - x[0] + s)])


# --------------------------------------------------------------------- #
# BF3 (Eqs. 21-22): discontinuous, fragmented Pareto regions
# DF9-style reconstruction of d3 (the printed equation is illegible):
#   d3 = 1 + sum_{i>=2} (x_i - cos(4t + x1 + x_{i-1}) / (1 + beta_t))^2
#   alpha_t = 0.1 * max(0, floor(10 sin(0.5 pi t)))
#   beta_t  = |floor(10 sin(0.5 pi t))|
# --------------------------------------------------------------------- #
def bf3(x: np.ndarray, t: float) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    w = np.floor(10.0 * np.sin(0.5 * np.pi * t))
    alpha_t = 0.1 * max(0.0, w)
    beta_t = abs(w)
    g = np.cos(4.0 * t + x[0] + x[:-1][1:]) / (1.0 + beta_t)  # uses x_{i-1}, i>=2
    d3 = 1.0 + np.sum((x[1:] - np.resize(g, x[1:].shape)) ** 2)
    return np.array([d3 * (x[0] + alpha_t), d3 * (1.0 - x[0] + alpha_t)])


# --------------------------------------------------------------------- #
# BF4 (Eqs. 23-24): three objectives, power-warped spherical shape
# --------------------------------------------------------------------- #
def bf4(x: np.ndarray, t: float) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    alpha_t = 2.25 + 2.0 * np.cos(0.5 * np.pi * t)
    beta_t = np.sin(0.5 * np.pi * t)
    g = np.sin(2.0 * np.pi * (x[0] + x[1])) / (1.0 + abs(beta_t))
    d4 = 1.0 + np.sum((x[2:] - g) ** 2)
    s1, c1 = np.sin(0.5 * np.pi * x[0]), np.cos(0.5 * np.pi * x[0])
    s2, c2 = np.sin(0.5 * np.pi * x[1]), np.cos(0.5 * np.pi * x[1])
    return np.array([
        d4 * s1 ** alpha_t,
        d4 * s2 ** alpha_t * c1 ** alpha_t,
        d4 * c2 ** alpha_t * c1 ** alpha_t,
    ])


# --------------------------------------------------------------------- #
# BF5 (Eqs. 25-26): rotated spherical shape, disjoint attraction basins
# --------------------------------------------------------------------- #
def bf5(x: np.ndarray, t: float) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    alpha_t = np.sin(0.5 * np.pi * t)
    y = (np.pi / 6.0) * alpha_t + (np.pi / 2.0 - (np.pi / 3.0) * abs(alpha_t)) * x[:2]
    d5 = 1.0 + np.sum((x[2:] - 0.5 * alpha_t * x[0]) ** 2)
    return np.array([
        d5 * np.sin(y[0]),
        d5 * np.sin(y[1]) * np.cos(y[0]),
        d5 * np.cos(y[1]) * np.cos(y[0]),
    ])


# --------------------------------------------------------------------- #
# BF6 (Eqs. 27-28): degenerate Pareto set, many-to-one mapping
# d6's second term reconstructed from DF12:
#   d6 = 1 + sum_{i>=3} (x_i - sin(t x1))^2
#          + | sum_{j=1}^{2} sin( floor(alpha_t (2 x_j - r)) * pi / 2 ) |
#   alpha_t = floor(10 sin(pi t)),  r = 1 - mod(alpha_t, 2)
# --------------------------------------------------------------------- #
def bf6(x: np.ndarray, t: float) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    alpha_t = np.floor(10.0 * np.sin(np.pi * t))
    r = 1.0 - np.mod(alpha_t, 2.0)
    pen = abs(np.sum(np.sin(np.floor(alpha_t * (2.0 * x[:2] - r)) * np.pi / 2.0)))
    d6 = 1.0 + np.sum((x[2:] - np.sin(t * x[0])) ** 2) + pen
    s1, c1 = np.sin(0.5 * np.pi * x[0]), np.cos(0.5 * np.pi * x[0])
    s2, c2 = np.sin(0.5 * np.pi * x[1]), np.cos(0.5 * np.pi * x[1])
    return np.array([d6 * c1 * c2, d6 * c1 * s2, d6 * s1])


# --------------------------------------------------------------------- #
# Suite metadata
# --------------------------------------------------------------------- #
def _bounds(first, rest):
    """Per-dimension (lb, ub) arrays: `first` for leading vars, `rest` after."""
    def build(dim: int) -> tuple[np.ndarray, np.ndarray]:
        lb = np.full(dim, rest[0], dtype=float)
        ub = np.full(dim, rest[1], dtype=float)
        for j, (lo, hi) in enumerate(first):
            lb[j], ub[j] = lo, hi
        return lb, ub
    return build


# name -> (function, n_objectives, bounds builder)   [ranges per Table 4]
BF_SUITE: dict[str, tuple] = {
    "BF1": (bf1, 2, _bounds([(1.0, 4.0)], (0.0, 1.0))),       # x1 in [1,4], xi in [0,1]
    "BF2": (bf2, 2, _bounds([(0.0, 1.0)], (-1.0, 1.0))),      # x1 in [0,1], xi in [-1,1]
    "BF3": (bf3, 2, _bounds([(0.0, 1.0)], (0.0, 1.0))),       # x1 in [0,1], xi in [0,1]
    "BF4": (bf4, 3, _bounds([(0.0, 1.0), (0.0, 1.0)], (0.0, 1.0))),
    "BF5": (bf5, 3, _bounds([(0.0, 1.0), (0.0, 1.0)], (0.0, 1.0))),
    "BF6": (bf6, 3, _bounds([(0.0, 1.0), (0.0, 1.0)], (0.0, 1.0))),
}

# E1-E11 (Eqs. 29-39): environment -> (BF name, time snapshots, one per party)
ENVIRONMENTS: dict[str, tuple[str, tuple[float, ...]]] = {
    "E1":  ("BF1", (1.0, 2.0)),            # Eq. 29
    "E2":  ("BF2", (0.0, 3.0)),            # Eq. 30
    "E3":  ("BF3", (0.0, np.pi / 2.0)),    # Eq. 31
    "E4":  ("BF4", (0.0, 1.0)),            # Eq. 32
    "E5":  ("BF5", (0.0, 1.5)),            # Eq. 33
    "E6":  ("BF6", (0.0, 1.0)),            # Eq. 34
    "E7":  ("BF1", (0.0, 1.0, 2.0)),       # Eq. 35
    "E8":  ("BF2", (0.0, 1.0, 3.0)),       # Eq. 36
    "E9":  ("BF4", (0.0, 0.5, 1.0)),       # Eq. 37
    "E10": ("BF5", (0.0, 1.0, 1.5)),       # Eq. 38
    "E11": ("BF6", (0.0, 1.0, 1.5)),       # Eq. 39
}


def bf_bounds(name: str, dim: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-dimension (lb, ub) for a BF function at the given dimension."""
    _, _, build = BF_SUITE[name]
    return build(dim)


def environment(name: str):
    """Return (bf function, n_objectives, (t snapshots), bounds builder)."""
    bf_name, times = ENVIRONMENTS[name]
    fn, n_obj, build = BF_SUITE[bf_name]
    return fn, n_obj, times, build


def scalarize(name: str, weights=None):
    """
    Collapse environment `name` to a single objective for the MJO optimizers:
    the (optionally weighted) sum of every objective of every party. This is
    a plain weighted-sum scalarization - adequate for exercising the
    optimizers, NOT equivalent to the paper's MPIGD/MPHV Pareto scoring.
    """
    fn, n_obj, times, _ = environment(name)
    if weights is None:
        weights = np.ones(len(times) * n_obj)
    weights = np.asarray(weights, dtype=float)

    def f(x: np.ndarray) -> float:
        vals = np.concatenate([fn(x, t) for t in times])
        return float(np.dot(weights, vals))

    return f
