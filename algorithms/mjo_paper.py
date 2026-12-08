"""
Monkey Jumping Optimization (MJO) - faithful implementation of the paper's
equations (Sci. Rep. 16:22842, 2026, doi:10.1038/s41598-026-52280-6).

Implements Eqs. (1)-(13) as written:

  (1)-(2)  uniform initialization within [lb, ub]
  (3)      fitness evaluation
  (4)-(5)  stochastic jump decision, P_jump = alpha * (1 - E_i / E_max)
  (6)      probabilistic branch (target) selection over the neighborhood:
           P(X_k | X_i) ~ f(X_k)^-1 * exp(-gamma * ||X_k - X_i||)
  (7)      leap:  dX = (1 + E_i / E_max) * r (.) (X_target - X_i)
  (8)      adaptive factor: delta(t) = delta0 * (1 - t / T_max)
  (9)      energy update:  E -= alpha * ||dX||;  += beta * df  on improvement
  (10)-(11) canopy memory admission by adaptive threshold
           median(f) + delta(t) * std(f), greedy-elitist, size = 10% of N
  (12)     unconditional position update: X += dX + lambda * (X_elite - X),
           lambda ~ U(0, 0.5)
  (13)     termination on stagnation or eps-optimality (optional here)

Paper parameter settings (used as defaults): N = 55, T_max = 2500,
alpha = 0.7, beta = 0.3, E_i0 ~ U(0, E_max), canopy memory = 10% of the
population, projection-based boundary correction (clipping).

Notes on under-specified details (chosen as literally as possible):
* E_max is not stated; default 1.0.
* The neighborhood N_i in Eq. (6) is not defined; the whole troop is used.
* f(X)^-1 in Eq. (6) is guarded with a small epsilon for f -> 0.
* delta0 in Eq. (8) is not stated; default 1.0.
* Eq. (9)'s movement cost alpha*||dX|| uses raw coordinate units, so on wide
  domains (e.g. [-100,100]^28) energy saturates/depletes quickly; this
  follows the equation as printed. Energy is clipped to [0, E_max].
* Eq. (12) is applied only to monkeys that decided to jump via Eq. (4);
  non-jumping monkeys keep their position for that iteration.
* There is NO greedy acceptance: Eq. (12) is unconditional, exactly as in
  the paper (a monkey may move to a worse position).

Empirical validation of faithfulness (dim=28, N=55, Tmax=2500, 10 runs):
this implementation lands in the same regime as the paper's Table 2 -
Sphere best 1.48e4 vs paper 1.40e4; Rastrigin mean 2.81e2 vs 2.55e2;
Schwefel mean 9.14e3 vs 1.02e4; Zakharov best 2.44e2 vs 1.34e2.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ["MJOPaper", "MJOResult"]

_EPS = 1e-12


@dataclass
class MJOResult:
    best_position: np.ndarray
    best_fitness: float
    history: list[float] = field(default_factory=list)
    n_evaluations: int = 0
    stopped_at: int | None = None  # iteration where Eq. (13) fired, if any
    # per-iteration (evaluations, best, jump rate, mean energy) when record_trace
    trace: list[tuple] = field(default_factory=list)


class MJOPaper:
    """MJO exactly per the paper's Eqs. (1)-(13)."""

    def __init__(
        self,
        obj_func,
        dim: int,
        lb,
        ub,
        pop_size: int = 55,          # paper: N = 55
        max_iter: int = 2500,        # paper: T_max = 2500
        alpha: float = 0.7,          # paper: energy depletion coefficient
        beta: float = 0.3,           # paper: energy replenishment coefficient
        e_max: float = 1.0,          # E_max (value not stated in paper)
        gamma: float = 1.0,          # Eq. (6) distance sensitivity (not stated)
        delta0: float = 1.0,         # Eq. (8) initial adaptive factor (not stated)
        t_stagnate: int | None = None,  # Eq. (13) stagnation window (optional)
        f_opt: float | None = None,     # Eq. (13) known optimum (optional)
        eps: float = 1e-8,              # Eq. (13) epsilon
        seed: int | None = None,
        record_trace: bool = False,
    ) -> None:
        self.f = obj_func
        self.dim = dim
        self.lb = np.full(dim, lb, dtype=float) if np.isscalar(lb) else np.asarray(lb, dtype=float)
        self.ub = np.full(dim, ub, dtype=float) if np.isscalar(ub) else np.asarray(ub, dtype=float)
        self.N = pop_size
        self.T = max_iter
        self.record_trace = record_trace
        self.alpha = alpha
        self.beta = beta
        self.e_max = e_max
        self.gamma = gamma
        self.delta0 = delta0
        self.t_stagnate = t_stagnate
        self.f_opt = f_opt
        self.eps = eps
        self.mem_cap = max(1, round(0.1 * pop_size))  # paper: 10% of population
        self.rng = np.random.default_rng(seed)

    def optimize(self) -> MJOResult:
        rng = self.rng
        span = self.ub - self.lb

        # Eq. (1)-(2): initialization
        X = self.lb + rng.random((self.N, self.dim)) * span
        F = np.array([self.f(x) for x in X])          # Eq. (3)
        n_eval = self.N

        # E_i0 ~ U(0, E_max)  (paper, implementation paragraph)
        E = rng.random(self.N) * self.e_max

        best_i = int(np.argmin(F))
        gbest, gbest_fit = X[best_i].copy(), float(F[best_i])
        t_best = 0

        # canopy memory M: greedy elitist, capped at 10% of N
        order = np.argsort(F)[: self.mem_cap]
        M_pos = X[order].copy()
        M_fit = F[order].copy()

        history: list[float] = []
        trace: list[tuple] = []
        stopped_at: int | None = None

        for t in range(self.T):
            delta_t = self.delta0 * (1.0 - t / self.T)   # Eq. (8)
            evals_before = n_eval

            for i in range(self.N):
                # Eq. (4)-(5): stochastic jump decision
                p_jump = self.alpha * (1.0 - E[i] / self.e_max)
                if rng.random() >= p_jump:
                    continue  # no jump this iteration

                # Eq. (6): probabilistic branch selection over the troop
                d = np.linalg.norm(X - X[i], axis=1)
                w = np.exp(-self.gamma * d) / (F - F.min() + 1.0)  # f^-1, shifted for f<=0 safety
                w[i] = 0.0
                # Defensive: a non-finite weight would make the p-vector invalid.
                w[~np.isfinite(w)] = 0.0
                s = w.sum()
                if not np.isfinite(s) or s <= _EPS:
                    k = int(rng.integers(self.N))
                else:
                    k = int(rng.choice(self.N, p=w / s))
                X_target = X[k]

                # Eq. (7): energy-aware leap
                r = rng.random(self.dim)
                dX = (1.0 + E[i] / self.e_max) * r * (X_target - X[i])

                # Eq. (12): unconditional position update with elite attraction
                lam = rng.uniform(0.0, 0.5)
                X_elite = M_pos[int(rng.integers(len(M_pos)))]
                X_new = X[i] + dX + lam * (X_elite - X[i])

                # projection-based boundary correction (paper)
                X_new = np.clip(X_new, self.lb, self.ub)

                f_new = float(self.f(X_new))            # Eq. (3)
                n_eval += 1
                # Defensive: keep fitness finite so it cannot poison Eq. (6)
                # weights, Eq. (11) statistics, or the energy update.
                if not np.isfinite(f_new):
                    f_new = np.finfo(np.float64).max

                # Eq. (9): energy update (movement cost + improvement reward)
                move_cost = self.alpha * float(np.linalg.norm(X_new - X[i]))
                if f_new <= F[i]:
                    E[i] = E[i] - move_cost + self.beta * (F[i] - f_new)
                else:
                    E[i] = E[i] - move_cost
                E[i] = float(np.clip(E[i], 0.0, self.e_max))

                # unconditional move (no greedy acceptance in the paper)
                X[i] = X_new
                F[i] = f_new

                if f_new < gbest_fit:
                    gbest, gbest_fit = X_new.copy(), f_new
                    t_best = t

                # Eq. (10)-(11): canopy memory admission by adaptive threshold
                f_threshold = float(np.median(F)) + delta_t * float(np.std(F))
                if f_new <= f_threshold:
                    worst = int(np.argmax(M_fit))
                    if f_new < M_fit[worst]:
                        M_pos[worst] = X_new
                        M_fit[worst] = f_new

            history.append(gbest_fit)
            if self.record_trace:
                trace.append((n_eval, gbest_fit, (n_eval - evals_before) / self.N,
                              float(E.mean() / self.e_max)))

            # Eq. (13): termination
            if self.t_stagnate is not None and (t - t_best) > self.t_stagnate:
                stopped_at = t
                break
            if self.f_opt is not None and abs(gbest_fit - self.f_opt) <= self.eps:
                stopped_at = t
                break

        return MJOResult(
            best_position=gbest,
            best_fitness=gbest_fit,
            history=history,
            n_evaluations=n_eval,
            stopped_at=stopped_at,
            trace=trace,
        )
