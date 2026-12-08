# Monkey Jumping Optimization (MJO): Simulated Annealing and Differential Evolution Hybrids

This repository contains the experiments for the **component-wise ablation analysis of Monkey Jumping Optimization (MJO) and its Simulated Annealing (MJO-SA) and Differential Evolution (MJO-DE) hybrids**.

The baseline is the MJO algorithm from the paper *Sci. Rep. 16:22842 (2026)*, <https://doi.org/10.1038/s41598-026-52280-6>.

---

## Repository layout

```
.
├── algorithms/
│   ├── mjo_paper.py        # MJOPaper : faithful Eqs. (1)-(13) implementation
│   ├── mjo_sa.py           # MJOSA    : MJO + Simulated Annealing (many switches for ablation)
│   └── mjo_de.py           # MJODE    : MJO + Differential Evolution (use_diff / use_crossover / use_greedy)
├── benchmarks/
│   ├── benchmarks_fct.py   # the 7 classical functions of Table 1 (BENCHMARKS)
│   ├── benchmarks_extra.py # 18 extra scalable functions + 8 shifted/rotated stress problems
│   ├── benchmarks_mo.py    # BF1-BF6, multi-party environments E1-E11, scalarization
│   └── benchmarks_eng.py   # 4 constrained engineering design problems
├── compare_algorithms.py   # equal-budget comparison / ablation on 33 functions
├── run_benchmarks.py       # one implementation on every paper suite (with paper reference columns)
├── run_mjo_de.py           # MJO-DE and its ablation variants on every suite
├── run_apps_compare.py     # application problems E1-E11
└── run_eng_compare.py      # constrained engineering design problems
├── stats_analysis.py       # statistical tests on the per-run results of compare_cache.csv

```
---

## Algorithms

Notation: `N` agents `X_i` with fitness `f_i` and an "energy" `E_i` in [0,1]. `alpha`, `beta`, `gamma` are the MJO parameters, `rho` is the rest cost, `B` the evaluation budget, and `M` an elite memory holding the best `ceil(0.1 N)` agents. `g` is the global best.

### MJO (`mjo_paper`)

The baseline. Each agent jumps towards a neighbour chosen with probability proportional to branch weights `w_ik`. The jump size is scaled by the agent's energy, and the move is pulled towards a member of the elite memory. All of this follows Eqs. (1)-(13) of the paper.

### MJO-SA (`mjo_sa`)

MJO hybridized with Simulated Annealing. Moves are accepted by a Metropolis criterion, the temperature is cooled and reheated, and the energy update depends on the accepted move.

```
Input: f, bounds lb/ub, N, alpha, beta, gamma, Tmax or B, T0 mode, rest cost rho
 1. Initialize X_i ~ U(lb, ub), f_i = f(X_i), E_i ~ U(0,1)
 2. T0 <- calibrate(f_1..f_N); T <- T0; M <- best ceil(0.1N) agents;
    g <- best agent; t_best <- 0
 3. for t = 0,1,... while t < Tmax (or evaluations < B):
 4.   for i = 1..N:
 5.     if U(0,1) >= alpha (1 - E_i):          # jump gate, Eq. (mjo_gate)
 6.         E_i <- max(E_i - rho, 0); continue
 7.     choose branch k with probability ∝ w_ik          # Eq. (branch)
 8.     dX <- (1 + E_i) * r ⊙ (X_k - X_i),  r ~ U(0,1)^D # leap, Eq. (mjo_leap)
 9.     Y  <- clip(X_i + dX + lambda (X_elite - X_i)),
           lambda ~ U(0, 0.5), X_elite ∈ M                # Eq. (mjo_move)
10.     df <- f(Y) - f_i
11.     if df <= 0 or U(0,1) < exp(-df / T):             # Metropolis, Eq. (metropolis)
12.         update E_i (Eq. energy-sa); X_i <- Y; f_i <- f(Y)
13.         if f_i < f(g): g <- X_i; t_best <- t
14.         if f_i better than worst of M: replace it by X_i
15.     else: E_i <- max(E_i - 0.01, 0)
16.   cool T (per iteration or per evaluations used)
17.   if t - t_best > 100: T <- min(T0, 5T); t_best <- t   # reheating
18.   if budget mode and rho = 0 and all E_i = 1: stop     # frozen population
19. return g
```

Registered variants (see `compare_algorithms.ALGORITHMS`):

| Name | Description |
|---|---|
| `mjo-paper` | Faithful MJO, Eqs. (1)-(13) |
| `mjo-sa` | Original MJO-SA, fixed number of iterations. The jump gate skips agents, so it uses only part of the evaluation budget. |
| `mjo-sa-eb` | Original MJO-SA run to the full evaluation budget |
| `mjo-sa+` | MJO-SA to the full budget, with rest cost `rho = 0.02` (removes the absorbing full-energy state) and `T0` calibrated for an initial acceptance rate of 0.8 |
| `mjo-rest` | MJO with the rest cost only: raw Eq. 9 energy, unconditional moves, no temperature. Tests whether the SA components are needed. |
| `abl-no-metropolis` | `mjo-sa+` without Metropolis acceptance |
| `abl-no-energy-norm` | `mjo-sa+` without energy normalization |
| `abl-no-cooling` | `mjo-sa+` without cooling |
| `abl-no-reheat` | `mjo-sa+` without reheating |
| `abl-no-rest-cost` | `mjo-sa+` without the rest cost |
| `abl-t0-std` | `mjo-sa+` with the standard `T0` instead of acceptance calibration |
| `t0-floor`, `t0-pairdiff` | alternative `T0` calibrations |
| `gate-high` | alternative gate direction |
| `knn-8` | neighbours sampled from the 8 nearest agents |

### MJO-DE (`mjo_de`)

MJO's gate, branch selection and energy bookkeeping, with the continuous move replaced by DE mutation, binomial crossover and greedy selection. Runs to the full evaluation budget.

```
Input: f, bounds lb/ub, N, alpha, beta, gamma, F, CR, rest cost rho, budget B
 1. Initialize X_i ~ U(lb, ub), f_i = f(X_i), E_i ~ U(0,1)
 2. S0 <- std(f_1..f_N); M <- best ceil(0.1N) agents; g <- best agent
 3. while evaluations < B:
 4.   for i = 1..N:
 5.     if U(0,1) >= alpha (1 - E_i):                    # jump gate
 6.         E_i <- max(E_i - rho, 0); continue
 7.     choose branch k ∝ w_ik; r ≠ i,k uniformly; X_elite ∈ M
 8.     v <- X_i + F (X_elite - X_i) + F (X_k - X_r)       # mutation
 9.     j_rand ~ {1..D}; u_j <- v_j if U(0,1) < CR or j = j_rand else x_ij  # crossover
10.     u <- clip(u); df <- f(u) - f_i
11.     if df <= 0:                                          # greedy selection
12.         E_i <- clip01(E_i - alpha ||u - X_i|| / diag + beta max(-df, 0) / S0)
13.         X_i <- u; f_i <- f(u); update g
14.         if f_i better than worst of M: replace it by X_i
15.     else: E_i <- max(E_i - 0.01, 0)
16. return g
```

Ablation variants (`VARIANTS` in `run_mjo_de.py`):

| Name | Switch |
|---|---|
| `mjo-de` | full MJO-DE |
| `de-no-diff` | `use_diff=False`: no `F (X_k - X_r)` difference term |
| `de-no-crossover` | `use_crossover=False`: the mutant replaces the target directly |
| `de-no-greedy` | `use_greedy=False`: no greedy selection |

Reference optimizers `de`, `cmaes` and `pso-sa` are registered in `compare_algorithms.ALGORITHMS` for use in the comparison scripts.

---

## Benchmark suites

| Suite | Contents | Where |
|---|---|---|
| `classical` | 7 Table 1 functions (Sphere, Rosenbrock, Rastrigin, Griewank, Ackley, Schwefel, Zakharov). The paper's Table 2 MJO values are shown as reference. | `benchmarks_fct.py` |
| `extra` | 18 additional scalable literature functions (not in the paper, optimum 0) | `benchmarks_extra.py` |
| `stress` | 8 shifted + rotated problems (optimum off-centre, coupled variables) | `benchmarks_extra.py` |
| `bf` | BF1-BF6 (Eqs. 17-28), scalarized at snapshot t = 1 | `benchmarks_mo.py` |
| `mpmop` | 11 multi-party environments E1-E11 (Eqs. 29-39), scalarized | `benchmarks_mo.py` |
| Engineering | welded beam, tension/compression spring, speed reducer, cantilever beam | `benchmarks_eng.py` |

---

## How to run each file

Every script checkpoints each finished run to a CSV cache immediately. If a run is interrupted, **re-run the same command** and only the missing runs are computed.

### 1. `compare_algorithms.py`: equal-budget comparison and ablation

Gives every algorithm the same budget of `pop * iters` evaluations, the same seeds and the same problems (33 functions). It reports the mean final error per function, the average rank, the mean evaluations used, and the ms per 1000 evaluations.

```bash
python compare_algorithms.py                              # main group, all suites
python compare_algorithms.py --group ablation --runs 30   # leave-one-out ablation of mjo-sa+
python compare_algorithms.py --algos mjo-sa+ de cmaes --dim 52
python compare_algorithms.py --suite stress --latex generated/table_stress.tex
```

| Option | Meaning | Default |
|---|---|---|
| `--suite` | `classical`, `extra`, `stress`, `all` | `all` |
| `--group` | `main`, `ablation`, `variants`, `all` | `all` |
| `--algos` | explicit algorithm list (overrides `--group`) | none |
| `--dim`, `--pop`, `--iters`, `--runs` | dimension, population, iterations, runs | 28, 55, 2500, 10 |
| `--latex PATH` | also write a LaTeX table | off |
| `--fresh` | ignore the cache | off |

Output: `compare_cache.csv`, the raw per-run results also used by `stats_analysis.py`.

### 2. `run_benchmarks.py`: one implementation on every paper suite

Runs a single implementation (`--impl paper` or `--impl sa`) on each suite. For the classical functions it prints Best/Mean/Std next to the paper's Table 2 and a best-vs-best verdict (`BETTER`, `~tie` within 5%, `worse`, `n/a`).

```bash
python run_benchmarks.py                          # all suites, MJO-SA, 30 runs
python run_benchmarks.py --impl paper --suite classical
python run_benchmarks.py --suite mpmop --runs 10
python run_benchmarks.py --fresh                  # recompute everything
```

Paper budgets are applied by default: `Tmax = 2500` for `classical`, `extra` and `stress`, and 1200 evaluations for `bf` and `mpmop`. Override with `--iters`.
Output: `results_cache.csv`.

### 3. `run_mjo_de.py`: MJO-DE and its ablations

Runs MJO-DE (or an ablation variant) on every suite. It writes its own files and compares against the references already in `compare_cache.csv` and `results_cache.csv`, including the best other algorithm and the rank of MJO-DE.

```bash
python run_mjo_de.py --variant mjo-de --out mjo_de_results.csv   # full MJO-DE, all suites
python run_mjo_de.py --suite stress --variant mjo-de --runs 30
python run_mjo_de.py --variant mjo-de --iters 2500 --runs 30     # paper budget
python run_mjo_de.py --variant de-no-greedy --out mjo_de_no_greedy_results.csv
```

> **Note:** in this script `--variant` defaults to `de-no-crossover` and `--out` defaults to `de-no-crossover_results.csv`. Pass `--variant mjo-de` for the full algorithm. Also, `mjo_de_runs.csv` is shared by all variants and is keyed by the algorithm name, so different variants do not overwrite each other.

Reference columns are empty when the reference runs are not in the cache for the same `dim`, `pop`, `iters` and `runs`.
Outputs: `mjo_de_runs.csv` (per run) and the file given by `--out` (summary per function).

### 4. `run_apps_compare.py`: application problems E1-E11

Compares the variants on the multi-party environments (scalarized, 1200 evaluations, so 21 iterations of N = 55) and on the BP-UAVPP surrogate (110,000 evaluations, so 2000 iterations of N = 55). It prints one table with the paper's MJO value as reference. For E1-E11 it is `n/a` because the paper uses MPIGD/MPHV.

```bash
python run_apps_compare.py                          # all problems, 10 runs
python run_apps_compare.py --suite env              # E1-E11 only (fast)
python run_apps_compare.py --runs 30
python run_apps_compare.py --algos mjo-paper mjo-sa+ mjo-de de
```

Default algorithms: `mjo-paper mjo-sa mjo-sa+ mjo-rest mjo-de` (`de`, `cmaes` and `pso-sa` can be added with `--algos`).
MJO-DE runs already stored in `mjo_de_runs.csv` with identical settings are reused instead of recomputed.
Outputs: `apps_cache.csv`, `apps_results.csv` and `generated/apps_table.tex`.

### 5. `run_eng_compare.py`: constrained engineering design

Uses the paper's protocol: N = 55, 2500 iterations (137,500 evaluations), a static penalty `F(x) = f(x) + rho * sum(max(0, g_i(x)))` with `rho = 1e6`, and no early stopping. For every algorithm and problem it reports Mean, SD, Best and Worst of the returned design (feasible runs only, violation <= `--tol`) and the number of feasible runs, next to the paper's MJO values and the best-known literature value. It also recomputes the designs reported in the paper with the standard formulations.

```bash
python run_eng_compare.py                          # paper protocol, 30 runs
python run_eng_compare.py --iters 300 --runs 10    # quick check
python run_eng_compare.py --algos mjo-paper mjo-de de cmaes
python run_eng_compare.py --problems <name> ...    # subset of problems
python run_eng_compare.py --check-only             # only verify the paper's designs
```

Outputs: `eng_cache.csv`, `eng_results.csv`, `generated/eng_table.tex` and `generated/eng_paper_check.tex`.

