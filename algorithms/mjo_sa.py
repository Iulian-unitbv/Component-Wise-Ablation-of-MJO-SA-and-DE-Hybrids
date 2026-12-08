"""
MJO-SA: Monkey Jumping Optimization hybridized with Simulated Annealing.

Keeps the MJO skeleton from the paper (population, Eq. 6 branch selection,
Eq. 7 energy-scaled leap, Eq. 12 elite attraction, 10% canopy memory) and
imports three SA ingredients that repair its two diagnosed defects:

1. Metropolis acceptance replaces Eq. 12's unconditional move:
   accept improvement always; accept a worse move with exp(-df/T).
2. Temperature T is calibrated from the initial population fitness spread
   (T0 = std of initial F) and cooled geometrically. Dividing fitness
   changes by T0 makes Eq. 9's energy update dimensionless, fixing the
   distance-vs-fitness unit clash that froze/starved the troop.
3. Reheating: if the global best stagnates for `reheat_after` iterations,
   T is multiplied back up (bounded by T0) so search activity resumes.

With the default arguments the behaviour (and the random-number stream) is
identical to the first MJO-SA release. The optional arguments below exist for
the experiments in the paper:

  max_evals         run until this many evaluations are used (after
                    initialization) instead of a fixed number of iterations.
                    The jump gate skips agents, so a fixed iteration count
                    uses far fewer evaluations than pop_size * max_iter.
  t0_mode           temperature calibration: 'std' (default), 'floor',
                    'pairdiff', 'accept' (see `_calibrate_t0`).
  rest_cost         energy lost per iteration by an agent that does not jump.
                    0 reproduces the original gate, where an agent at full
                    energy has jump probability exactly 0 forever (absorbing
                    state). A small positive value removes that state.
  gate              'low'  : P_jump = alpha (1 - E)   (printed Eq. 5)
                    'high' : P_jump = alpha max(E, 0.05)  (the paper's prose)
  neighbors         sample this many candidate targets instead of all agents
                    (cheaper Eq. 6: O(k D) instead of O(N D) per jump).
  memory_frac       canopy memory size as a fraction of the population.
  use_metropolis, normalize_energy, use_cooling, use_reheat
                    switches for the component ablation.
  record_trace      store per-iteration (evaluations, best, jump rate,
                    mean energy, temperature) in result.trace.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

_EPS = 1e-12


@dataclass
class MJOResult:
    best_position: np.ndarray
    best_fitness: float
    history: list[float] = field(default_factory=list)
    n_evaluations: int = 0
    trace: list[tuple] = field(default_factory=list)


def _calibrate_t0(F: np.ndarray, mode: str) -> float:
    """Initial temperature from the initial population's fitness values.

    std       standard deviation of F (original MJO-SA).
    floor     max(std, 5% of |median F|): guards against plateau landscapes
              whose initial spread is tiny relative to their level.
    pairdiff  mean absolute difference between all pairs of F.
    accept    temperature at which an uphill move of the mean pairwise size is
              accepted with probability 0.8:  T0 = -mean|dF| / ln(0.8).
    """
    std = float(np.std(F))
    if mode == "std":
        t0 = std
    elif mode == "floor":
        t0 = max(std, 0.05 * abs(float(np.median(F))))
    elif mode in ("pairdiff", "accept"):
        d = np.abs(F[:, None] - F[None, :])
        mean_diff = float(d.sum() / max(F.size * (F.size - 1), 1))
        t0 = mean_diff if mode == "pairdiff" else -mean_diff / np.log(0.8)
    else:
        raise ValueError(f"unknown t0_mode: {mode!r}")
    return max(t0, _EPS)


class MJOSA:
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
        t_end_ratio: float = 1e-6,   # final temperature as fraction of T0
        reheat_after: int = 100,     # stagnation window before reheating
        reheat_factor: float = 5.0,  # temperature multiplier on reheat
        seed: int | None = None,
        *,
        max_evals: int | None = None,
        t0_mode: str = "std",
        rest_cost: float = 0.0,
        gate: str = "low",
        neighbors: int | None = None,
        memory_frac: float = 0.1,
        use_metropolis: bool = True,
        normalize_energy: bool = True,
        use_cooling: bool = True,
        use_reheat: bool = True,
        record_trace: bool = False,
    ) -> None:
        if gate not in ("low", "high"):
            raise ValueError("gate must be 'low' or 'high'")
        self.f = obj_func
        self.dim = dim
        self.lb = np.full(dim, lb, dtype=float) if np.isscalar(lb) else np.asarray(lb, dtype=float)
        self.ub = np.full(dim, ub, dtype=float) if np.isscalar(ub) else np.asarray(ub, dtype=float)
        self.N = pop_size
        self.T_iter = max_iter
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.t_end_ratio = t_end_ratio
        self.reheat_after = reheat_after
        self.reheat_factor = reheat_factor
        self.max_evals = max_evals
        self.t0_mode = t0_mode
        self.rest_cost = rest_cost
        self.gate = gate
        self.neighbors = neighbors
        self.use_metropolis = use_metropolis
        self.normalize_energy = normalize_energy
        self.use_cooling = use_cooling
        self.use_reheat = use_reheat
        self.record_trace = record_trace
        self.mem_cap = max(1, round(memory_frac * pop_size))
        self.rng = np.random.default_rng(seed)

    def _p_jump(self, e: float) -> float:
        if self.gate == "low":
            return self.alpha * (1.0 - e)
        return self.alpha * max(e, 0.05)

    def optimize(self) -> MJOResult:
        rng = self.rng
        span = self.ub - self.lb
        diag = float(np.linalg.norm(span))  # domain diagonal, for dimensionless cost

        X = self.lb + rng.random((self.N, self.dim)) * span
        F = np.array([self.f(x) for x in X])
        n_eval = self.N
        E = rng.random(self.N)  # energy in [0, 1]

        T0 = _calibrate_t0(F, self.t0_mode)
        T = T0
        cool = (self.t_end_ratio) ** (1.0 / self.T_iter)  # geometric cooling

        bi = int(np.argmin(F))
        gbest, gbest_fit = X[bi].copy(), float(F[bi])
        t_best = 0

        order = np.argsort(F)[: self.mem_cap]
        M_pos = X[order].copy()
        M_fit = F[order].copy()

        history: list[float] = []
        trace: list[tuple] = []
        budget = self.max_evals                    # None -> fixed iteration count
        max_t = self.T_iter if budget is None else 200 * max(1, budget // self.N)
        used = 0                                   # evaluations after initialization
        t = 0

        while t < max_t and (budget is None or used < budget):
            jumps = 0
            for i in range(self.N):
                if budget is not None and used >= budget:
                    break
                # Eq. (4)-(5): energy-gated jump decision
                if rng.random() >= self._p_jump(E[i]):
                    if self.rest_cost:
                        E[i] = max(E[i] - self.rest_cost, 0.0)
                    continue
                jumps += 1

                # Eq. (6): branch selection
                if self.neighbors is None:
                    d = np.linalg.norm(X - X[i], axis=1)
                    w = np.exp(-self.gamma * d) / (F - F.min() + 1.0)
                    w[i] = 0.0
                    w[~np.isfinite(w)] = 0.0
                    s = w.sum()
                    k = (int(rng.integers(self.N)) if (not np.isfinite(s) or s <= _EPS)
                         else int(rng.choice(self.N, p=w / s)))
                else:
                    cand = rng.choice(self.N - 1, size=min(self.neighbors, self.N - 1),
                                      replace=False)
                    cand = cand + (cand >= i)          # skip index i
                    d = np.linalg.norm(X[cand] - X[i], axis=1)
                    w = np.exp(-self.gamma * d) / (F[cand] - F.min() + 1.0)
                    w[~np.isfinite(w)] = 0.0
                    s = w.sum()
                    k = (int(cand[rng.integers(cand.size)]) if (not np.isfinite(s) or s <= _EPS)
                         else int(rng.choice(cand, p=w / s)))

                # Eq. (7): energy-scaled leap
                r = rng.random(self.dim)
                dX = (1.0 + E[i]) * r * (X[k] - X[i])

                # Eq. (12) move proposal with elite attraction
                lam = rng.uniform(0.0, 0.5)
                X_elite = M_pos[int(rng.integers(len(M_pos)))]
                X_new = np.clip(X[i] + dX + lam * (X_elite - X[i]), self.lb, self.ub)

                f_new = float(self.f(X_new))
                n_eval += 1
                used += 1
                if not np.isfinite(f_new):
                    f_new = np.finfo(np.float64).max

                # --- SA ingredient 1: Metropolis acceptance ---------------
                df = f_new - F[i]
                if self.use_metropolis:
                    accept = df <= 0.0 or rng.random() < np.exp(-df / max(T, _EPS))
                else:
                    accept = True                      # paper: unconditional move
                if accept:
                    # --- SA ingredient 2: dimensionless Eq. (9) -----------
                    dist = float(np.linalg.norm(X_new - X[i]))
                    if self.normalize_energy:
                        move_cost = self.alpha * dist / diag
                        reward = self.beta * max(-df, 0.0) / T0
                    else:                              # raw units, as printed
                        move_cost = self.alpha * dist
                        reward = self.beta * max(-df, 0.0)
                    E[i] = float(np.clip(E[i] - move_cost + reward, 0.0, 1.0))

                    X[i] = X_new
                    F[i] = f_new

                    if f_new < gbest_fit:
                        gbest, gbest_fit = X_new.copy(), f_new
                        t_best = t

                    worst = int(np.argmax(M_fit))
                    if f_new < M_fit[worst]:
                        M_pos[worst] = X_new
                        M_fit[worst] = f_new
                else:
                    # rejected: the trip still tires the monkey a little
                    E[i] = float(np.clip(E[i] - 0.01, 0.0, 1.0))

            history.append(gbest_fit)
            if self.record_trace:
                trace.append((n_eval, gbest_fit, jumps / self.N, float(E.mean()), T))

            if self.use_cooling:
                if budget is None:
                    T *= cool
                else:
                    # Cool in proportion to the evaluations used this iteration,
                    # so that without reheating T = T0 * ratio^(used / budget).
                    T = max(T * self.t_end_ratio ** (jumps / budget), _EPS)

            # --- SA ingredient 3: reheating on stagnation -----------------
            if self.use_reheat and (t - t_best) > self.reheat_after:
                T = min(T0, T * self.reheat_factor)
                t_best = t  # restart the stagnation clock

            # Frozen population with nothing that can wake it: stop early.
            if (budget is not None and jumps == 0 and not self.rest_cost
                    and self.gate == "low" and bool(np.all(E >= 1.0))):
                break
            t += 1

        return MJOResult(gbest, gbest_fit, history, n_eval, trace)
