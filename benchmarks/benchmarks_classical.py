"""
Table 1 - Standard benchmark test functions.

Each entry: mathematical formulation, search range, and global optimum.

Function    Formulation                                        Range          Optimum
Sphere      f(x) = sum(x_i^2)                                  [-100, 100]^n  f(0) = 0
Rosenbrock  f(x) = sum(100(x_{i+1}-x_i^2)^2 + (x_i-1)^2)       [-30, 30]^n    f(1) = 0
Rastrigin   f(x) = 10n + sum(x_i^2 - 10cos(2*pi*x_i))          [-5.12,5.12]^n f(0) = 0
Griewank    f(x) = sum(x_i^2)/4000 - prod(cos(x_i/sqrt(i))) +1 [-600, 600]^n  f(0) = 0
Ackley      f(x) = -20exp(-0.2 sqrt(mean(x_i^2)))
                   - exp(mean(cos(2*pi*x_i))) + 20 + e         [-32, 32]^n    f(0) = 0
Schwefel    f(x) = 418.9829n - sum(x_i sin(sqrt(|x_i|)))       [-500, 500]^n  f(420.9687) = 0
Zakharov    f(x) = sum(x_i^2) + (sum(0.5 i x_i))^2
                   + (sum(0.5 i x_i))^4                        [-5, 10]^n     f(0) = 0
"""

from __future__ import annotations

import numpy as np

__all__ = ["BENCHMARKS", "sphere", "rosenbrock", "rastrigin", "griewank", "ackley", "schwefel", "zakharov"]


def sphere(x: np.ndarray) -> float:
    return float(np.sum(x**2))


def rosenbrock(x: np.ndarray) -> float:
    return float(np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (x[:-1] - 1.0) ** 2))


def rastrigin(x: np.ndarray) -> float:
    return float(10.0 * x.size + np.sum(x**2 - 10.0 * np.cos(2.0 * np.pi * x)))


def griewank(x: np.ndarray) -> float:
    i = np.arange(1, x.size + 1)
    return float(np.sum(x**2) / 4000.0 - np.prod(np.cos(x / np.sqrt(i))) + 1.0)


def ackley(x: np.ndarray) -> float:
    n = x.size
    return float(
        -20.0 * np.exp(-0.2 * np.sqrt(np.sum(x**2) / n))
        - np.exp(np.sum(np.cos(2.0 * np.pi * x)) / n)
        + 20.0
        + np.e
    )


def schwefel(x: np.ndarray) -> float:
    return float(418.9829 * x.size - np.sum(x * np.sin(np.sqrt(np.abs(x)))))


def zakharov(x: np.ndarray) -> float:
    i = np.arange(1, x.size + 1)
    s = np.sum(0.5 * i * x)
    return float(np.sum(x**2) + s**2 + s**4)


# name -> (function, lower bound, upper bound, optimum position value, optimum fitness)
BENCHMARKS: dict[str, tuple] = {
    "Sphere":     (sphere,     -100.0,  100.0,    0.0,      0.0),
    "Rosenbrock": (rosenbrock,  -30.0,   30.0,    1.0,      0.0),
    "Rastrigin":  (rastrigin,    -5.12,   5.12,   0.0,      0.0),
    "Griewank":   (griewank,   -600.0,  600.0,    0.0,      0.0),
    "Ackley":     (ackley,      -32.0,   32.0,    0.0,      0.0),
    "Schwefel":   (schwefel,   -500.0,  500.0,  420.9687,   0.0),
    "Zakharov":   (zakharov,     -5.0,   10.0,    0.0,      0.0),
}
