"""
MJO-DE: Monkey Jumping Optimization hybridized with Differential Evolution.

Keeps the MJO skeleton (population, Eq. 5 energy-gated jump, Eq. 6 branch
selection, 10% canopy memory, rest cost) and replaces the leap and the
acceptance rule by three DE ingredients:

1. Differential mutation instead of the Eq. 7 leap. The proposal is
   DE/current-to-pbest/1 (Zhang & Sanderson, JADE, 2009), with the MJO parts
   supplying the vectors:

       v = X_i + F (X_elite - X_i) + F (X_k - X_r)

   X_elite  random member of the canopy memory (the best 10% found so far;
            this is exactly JADE's p-best set with p = 0.1),
   X_k      branch chosen by Eq. 6 (close and good agents are more likely),
   X_r      uniformly random other agent.
   The step is a difference of population members, so its size follows the
   spread of the population and shrinks as the population contracts.
2. Binomial crossover with rate CR between v and X_i.
3. Greedy one-to-one selection: the trial replaces X_i only if it is not
   worse. This replaces the unconditional move of Eq. 12.

Energy (Eq. 9) is updated in dimensionless form: a successful jump costs
alpha * distance / domain diagonal and earns beta * improvement / S0, where S0
is the standard deviation of the initial fitness values; a failed jump costs
0.01. An agent that does not jump loses `rest_cost`, which removes the
absorbing full-energy state of the published gate.

F = 0.5 and CR = 0.9 are the standard DE values (the same as the DE baseline)
and were not tuned.

Switches for ablation: use_diff (False -> Eq. 7 leap + Eq. 12 elite term),
use_crossover, use_greedy (False -> unconditional move).
"""

from __future__ import annotations

import numpy as np

from algorithms.mjo_sa import MJOResult

_EPS = 1e-12


class MJODE:
    def __init__(
        self,
        obj_func,
        dim: int,
        lb,
        ub,
        pop_size: int = 55,
        max_iter: int = 2500,
        alpha: float = 0.7,          # jump-gate coefficient (Eq. 5)
        beta: float = 0.3,           # energy replenishment coefficient (Eq. 9)
        gamma: float = 1.0,          # Eq. 6 distance sensitivity
        f_scale: float = 0.5,        # DE scale factor F
        cr: float = 0.9,             # DE crossover rate
        seed: int | None = None,
        *,
        max_evals: int | None = None,
        rest_cost: float = 0.02,
        memory_frac: float = 0.1,
        use_diff: bool = True,
        use_crossover: bool = True,
        use_greedy: bool = True,
        record_trace: bool = False,
    ) -> None:
        if pop_size < 4:
            raise ValueError("pop_size must be at least 4")
        self.f = obj_func
        self.dim = dim
        self.lb = np.full(dim, lb, dtype=float) if np.isscalar(lb) else np.asarray(lb, dtype=float)
        self.ub = np.full(dim, ub, dtype=float) if np.isscalar(ub) else np.asarray(ub, dtype=float)
        self.N = pop_size
        self.T_iter = max_iter
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.f_scale = f_scale
        self.cr = cr
        # Default budget: the same number of evaluations as a classical
        # population method, pop_size * max_iter after initialization.
        self.max_evals = pop_size * max_iter if max_evals is None else max_evals
        self.rest_cost = rest_cost
        self.use_diff = use_diff
        self.use_crossover = use_crossover
        self.use_greedy = use_greedy
        self.record_trace = record_trace
        self.mem_cap = max(1, round(memory_frac * pop_size))
        self.rng = np.random.default_rng(seed)

    def _select_branch(self, X, F, i) -> int:
        """Eq. 6: probability proportional to exp(-gamma d) / (F - F_min + 1)."""
        rng = self.rng
        d = np.linalg.norm(X - X[i], axis=1)
        w = np.exp(-self.gamma * d) / (F - F.min() + 1.0)
        w[i] = 0.0
        w[~np.isfinite(w)] = 0.0
        s = w.sum()
        if not np.isfinite(s) or s <= _EPS:        # weights underflow: uniform choice
            k = int(rng.integers(self.N - 1))
            return k + (k >= i)
        return int(rng.choice(self.N, p=w / s))

    def optimize(self) -> MJOResult:
        rng = self.rng
        span = self.ub - self.lb
        diag = float(np.linalg.norm(span))

        X = self.lb + rng.random((self.N, self.dim)) * span
        F = np.array([self.f(x) for x in X], dtype=float)
        F[~np.isfinite(F)] = np.finfo(np.float64).max
        n_eval = self.N
        E = rng.random(self.N)
        s0 = max(float(np.std(F)), _EPS)           # fitness scale for the energy reward

        bi = int(np.argmin(F))
        gbest, gbest_fit = X[bi].copy(), float(F[bi])

        order = np.argsort(F)[: self.mem_cap]
        M_pos, M_fit = X[order].copy(), F[order].copy()

        history: list[float] = []
        trace: list[tuple] = []
        budget = self.max_evals
        max_t = 200 * max(1, budget // self.N)     # safety bound on iterations
        used = 0
        t = 0

        while t < max_t and used < budget:
            jumps = 0
            for i in range(self.N):
                if used >= budget:
                    break
                # Eq. (4)-(5): energy-gated jump decision
                if rng.random() >= self.alpha * (1.0 - E[i]):
                    E[i] = max(E[i] - self.rest_cost, 0.0)
                    continue
                jumps += 1

                k = self._select_branch(X, F, i)
                X_elite = M_pos[int(rng.integers(len(M_pos)))]

                if self.use_diff:
                    # DE ingredient 1: current-to-pbest/1 with MJO vectors
                    r = int(rng.integers(self.N))
                    while r == i or r == k:
                        r = int(rng.integers(self.N))
                    v = (X[i] + self.f_scale * (X_elite - X[i])
                         + self.f_scale * (X[k] - X[r]))
                else:
                    # MJO leap (Eq. 7) with elite attraction (Eq. 12)
                    lam = rng.uniform(0.0, 0.5)
                    v = (X[i] + (1.0 + E[i]) * rng.random(self.dim) * (X[k] - X[i])
                         + lam * (X_elite - X[i]))

                if self.use_crossover:
                    # DE ingredient 2: binomial crossover
                    cross = rng.random(self.dim) < self.cr
                    cross[int(rng.integers(self.dim))] = True
                    v = np.where(cross, v, X[i])
                X_new = np.clip(v, self.lb, self.ub)

                f_new = float(self.f(X_new))
                n_eval += 1
                used += 1
                if not np.isfinite(f_new):
                    f_new = np.finfo(np.float64).max

                # DE ingredient 3: greedy one-to-one selection
                df = f_new - F[i]
                if df <= 0.0 or not self.use_greedy:
                    dist = float(np.linalg.norm(X_new - X[i]))
                    E[i] = float(np.clip(E[i] - self.alpha * dist / diag
                                         + self.beta * max(-df, 0.0) / s0, 0.0, 1.0))
                    X[i] = X_new
                    F[i] = f_new
                    if f_new < gbest_fit:
                        gbest, gbest_fit = X_new.copy(), f_new
                    worst = int(np.argmax(M_fit))
                    if f_new < M_fit[worst]:
                        M_pos[worst] = X_new
                        M_fit[worst] = f_new
                else:
                    E[i] = float(np.clip(E[i] - 0.01, 0.0, 1.0))

            history.append(gbest_fit)
            if self.record_trace:
                trace.append((n_eval, gbest_fit, jumps / self.N, float(E.mean()), 0.0))
            t += 1

        return MJOResult(gbest, gbest_fit, history, n_eval, trace)
