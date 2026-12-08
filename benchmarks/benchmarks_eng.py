"""
Constrained engineering design problems of the MJO paper (Sci. Rep. 16:22842,
2026, Tables 8-15), in their standard formulations from the literature.

    welded_beam      4 variables, 7 constraints  (Ragsdell & Phillips 1976;
                     Coello 2000). Best known f = 1.724852.
    spring           3 variables, 4 constraints  (Arora 1989; Belegundu 1982).
                     Best known f = 0.012665.
    speed_reducer    7 variables, 11 constraints (Golinski 1973).
                     Best known f = 2994.471 (x3 treated as continuous).
    cantilever_beam  5 variables, 1 constraint   (Chickermane & Gea 1996).
                     Best known f = 1.339956.

Notes on the MJO paper's formulations:
* Welded beam: the paper's Eq. (44) prints g4 with the coefficient 1.10471;
  the standard formulation uses 0.10471, which is used here.
* Cantilever beam: the paper's Eqs. (49)-(51) are generic (rho, L and
  delta_max are not given) and its Table 10 lists 4 variables; the standard
  5-variable problem is used here. Its best-known value 1.33996 matches the
  paper's reported cost of 1.34.

Each problem is a dict with
    f(x)        objective
    g(x)        array of inequality constraints, feasible when all g <= 0
    lb, ub      bounds
    best_f      best-known objective value from the literature
    best_x      a best-known design
    paper       MJO results reported in the paper: dict with Mean, SD, Best,
                Worst and the reported design vector (Tables 8-15)

`penalized(problem, rho)` returns the objective used by the optimizers:
    F(x) = f(x) + rho * sum(max(0, g_i(x)))
the same static penalty for every algorithm, as in the paper.
"""

from __future__ import annotations

import numpy as np

__all__ = ["PROBLEMS", "penalized", "violation", "check_paper_designs"]


# ----------------------------- welded beam ---------------------------- #
_WB = dict(P=6000.0, L=14.0, E=30e6, G=12e6, tau_max=13600.0, sigma_max=30000.0,
           delta_max=0.25)


def wb_f(x):
    x1, x2, x3, x4 = x
    return 1.10471 * x1**2 * x2 + 0.04811 * x3 * x4 * (14.0 + x2)


def wb_g(x):
    x1, x2, x3, x4 = x
    P, L, E, G = _WB["P"], _WB["L"], _WB["E"], _WB["G"]
    tau_p = P / (np.sqrt(2.0) * x1 * x2)
    M = P * (L + x2 / 2.0)
    R = np.sqrt(x2**2 / 4.0 + ((x1 + x3) / 2.0) ** 2)
    J = 2.0 * (np.sqrt(2.0) * x1 * x2 * (x2**2 / 12.0 + ((x1 + x3) / 2.0) ** 2))
    tau_pp = M * R / J
    tau = np.sqrt(tau_p**2 + 2.0 * tau_p * tau_pp * x2 / (2.0 * R) + tau_pp**2)
    sigma = 6.0 * P * L / (x4 * x3**2)
    delta = 4.0 * P * L**3 / (E * x3**3 * x4)
    pc = (4.013 * E * np.sqrt(x3**2 * x4**6 / 36.0) / L**2
          * (1.0 - x3 / (2.0 * L) * np.sqrt(E / (4.0 * G))))
    return np.array([
        tau - _WB["tau_max"],
        sigma - _WB["sigma_max"],
        x1 - x4,
        0.10471 * x1**2 + 0.04811 * x3 * x4 * (14.0 + x2) - 5.0,
        0.125 - x1,
        delta - _WB["delta_max"],
        P - pc,
    ])


# ------------------------------- spring ------------------------------- #
def sp_f(x):
    d, D, N = x
    return (N + 2.0) * D * d**2


def sp_g(x):
    d, D, N = x
    return np.array([
        1.0 - D**3 * N / (71785.0 * d**4),
        (4.0 * D**2 - d * D) / (12566.0 * (D * d**3 - d**4)) + 1.0 / (5108.0 * d**2) - 1.0,
        1.0 - 140.45 * d / (D**2 * N),
        (D + d) / 1.5 - 1.0,
    ])


# ---------------------------- speed reducer --------------------------- #
def sr_f(x):
    x1, x2, x3, x4, x5, x6, x7 = x
    return (0.7854 * x1 * x2**2 * (3.3333 * x3**2 + 14.9334 * x3 - 43.0934)
            - 1.508 * x1 * (x6**2 + x7**2) + 7.4777 * (x6**3 + x7**3)
            + 0.7854 * (x4 * x6**2 + x5 * x7**2))


def sr_g(x):
    x1, x2, x3, x4, x5, x6, x7 = x
    return np.array([
        27.0 / (x1 * x2**2 * x3) - 1.0,
        397.5 / (x1 * x2**2 * x3**2) - 1.0,
        1.93 * x4**3 / (x2 * x3 * x6**4) - 1.0,
        1.93 * x5**3 / (x2 * x3 * x7**4) - 1.0,
        np.sqrt((745.0 * x4 / (x2 * x3)) ** 2 + 16.9e6) / (110.0 * x6**3) - 1.0,
        np.sqrt((745.0 * x5 / (x2 * x3)) ** 2 + 157.5e6) / (85.0 * x7**3) - 1.0,
        x2 * x3 / 40.0 - 1.0,
        5.0 * x2 / x1 - 1.0,
        x1 / (12.0 * x2) - 1.0,
        (1.5 * x6 + 1.9) / x4 - 1.0,
        (1.1 * x7 + 1.9) / x5 - 1.0,
    ])


# --------------------------- cantilever beam -------------------------- #
def cb_f(x):
    return 0.0624 * float(np.sum(x))


def cb_g(x):
    x1, x2, x3, x4, x5 = x
    return np.array([61.0 / x1**3 + 37.0 / x2**3 + 19.0 / x3**3 + 7.0 / x4**3
                     + 1.0 / x5**3 - 1.0])


PROBLEMS: dict[str, dict] = {
    "WeldedBeam": dict(
        f=wb_f, g=wb_g,
        lb=np.array([0.1, 0.1, 0.1, 0.1]), ub=np.array([2.0, 10.0, 10.0, 2.0]),
        best_f=1.724852, best_x=np.array([0.205730, 3.470489, 9.036624, 0.205730]),
        paper=dict(Mean=1.55, SD=1.02e-4, Best=1.54, Worst=1.56,
                   x=np.array([0.5124, 1.8732, 0.9641, 0.2387]), table="8-9")),
    "Spring": dict(
        f=sp_f, g=sp_g,
        lb=np.array([0.05, 0.25, 2.0]), ub=np.array([2.0, 1.3, 15.0]),
        best_f=0.012665, best_x=np.array([0.051690, 0.356750, 11.287126]),
        paper=dict(Mean=1.26e-2, SD=6.47e-5, Best=1.24e-2, Worst=1.27e-2,
                   x=np.array([0.0518, 0.3582, 11.21]), table="12-13")),
    "SpeedReducer": dict(
        f=sr_f, g=sr_g,
        lb=np.array([2.6, 0.7, 17.0, 7.3, 7.8, 2.9, 5.0]),
        ub=np.array([3.6, 0.8, 28.0, 8.3, 8.3, 3.9, 5.5]),
        best_f=2994.4711,
        best_x=np.array([3.5, 0.7, 17.0, 7.3, 7.715320, 3.350215, 5.286654]),
        paper=dict(Mean=3.01e3, SD=1.72e1, Best=2.99e3, Worst=3.05e3, x=None,
                   table="14-15")),
    "Cantilever": dict(
        f=cb_f, g=cb_g,
        lb=np.full(5, 0.01), ub=np.full(5, 100.0),
        best_f=1.339956,
        best_x=np.array([6.0160, 5.3092, 4.4943, 3.5015, 2.1527]),
        paper=dict(Mean=None, SD=None, Best=1.34, Worst=None,
                   x=np.array([6.012, 5.287, 4.423, 3.219]), table="10-11")),
}


def violation(problem: dict, x) -> float:
    """Total constraint violation sum(max(0, g_i))."""
    return float(np.sum(np.maximum(problem["g"](np.asarray(x, dtype=float)), 0.0)))


def penalized(problem: dict, rho: float = 1e6):
    """Objective used by the optimizers: f + rho * total violation."""
    f, g = problem["f"], problem["g"]

    def F(x):
        x = np.asarray(x, dtype=float)
        with np.errstate(all="ignore"):
            val = f(x) + rho * float(np.sum(np.maximum(g(x), 0.0)))
        return val if np.isfinite(val) else 1e30

    return F


def check_paper_designs() -> list[tuple]:
    """Recompute f and the violation of the designs reported in the paper.

    Returns (problem, reported best, f at the reported design, violation,
    best-known value). Designs that the paper reports with fewer variables
    than the standard formulation are skipped (violation = None)."""
    rows = []
    for name, p in PROBLEMS.items():
        x = p["paper"]["x"]
        if x is None:
            rows.append((name, p["paper"]["Best"], None, None, p["best_f"]))
            continue
        if x.size != p["lb"].size:
            rows.append((name, p["paper"]["Best"], None, None, p["best_f"]))
            continue
        rows.append((name, p["paper"]["Best"], float(p["f"](x)), violation(p, x), p["best_f"]))
    return rows
