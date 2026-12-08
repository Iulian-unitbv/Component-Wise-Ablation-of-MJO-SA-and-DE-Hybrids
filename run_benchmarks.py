"""
Benchmark the MJO implementations on every suite defined in the paper
(Sci. Rep. 16:22842, 2026, https://doi.org/10.1038/s41598-026-52280-6):

  --suite classical  the 7 Table 1 functions, with the paper's Table 2 MJO
                     values as reference columns
  --suite extra      18 additional scalable literature functions
                     (benchmarks_extra.py; not in the paper)
  --suite stress     8 shifted + rotated problems (optimum off-centre,
                     variables coupled; not in the paper)
  --suite bf         BF1-BF6 (Eqs. 17-28), scalarized at snapshot t = 1
  --suite mpmop      the 11 MPMOP environments E1-E11 (Eqs. 29-39),
                     scalarized over all parties/objectives
  --suite all        every suite above, in order (default)

Paper budgets, applied as per-suite iteration defaults (override via --iters):
classical Tmax = 2500; bf/mpmop 1200 evaluations.

Every individual run is checkpointed to a cache file (default
results_cache.csv) as soon as it finishes. If the process dies mid-sweep
(e.g. a native numpy crash), simply re-run the same command: completed runs
are loaded from the cache and only the missing ones are recomputed.
Use --fresh to ignore the cache and recompute everything.
"""

import argparse
import csv
import os
import time

import numpy as np

from benchmarks.benchmarks_classical import BENCHMARKS
from benchmarks.benchmarks_extra import BENCHMARKS_EXTRA, stress_suite
from benchmarks.benchmarks_mo import BF_SUITE, ENVIRONMENTS, environment, scalarize
from algorithms.mjo_paper import MJOPaper
from algorithms.mjo_sa import MJOSA

# MJO rows of Table 2 in the paper: name -> (Best, Mean, Std)
PAPER_TABLE2_MJO: dict[str, tuple[float, float, float]] = {
    "Sphere":     (1.396e04, 1.657e04, 1.541e03),
    "Rosenbrock": (1.179e03, 6.261e03, 3.707e03),
    "Rastrigin":  (2.072e02, 2.552e02, 2.323e01),
    "Griewank":   (4.142e02, 5.390e02, 5.104e01),
    "Ackley":     (1.993e01, 2.033e01, 1.907e-01),
    "Schwefel":   (8.922e03, 1.015e04, 5.266e02),
    "Zakharov":   (1.339e02, 4.805e02, 2.529e02),
}

BF_SNAPSHOT_T = 1.0  # time snapshot used to scalarize BF1-BF6 in --suite bf

_FIELDS = ["impl", "dim", "pop", "iters", "function", "seed", "fitness"]


def _load_cache(path: str) -> dict[tuple, float]:
    """Read finished runs from the checkpoint file: key -> fitness."""
    done: dict[tuple, float] = {}
    if not os.path.exists(path):
        return done
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            try:
                key = (row["impl"], int(row["dim"]), int(row["pop"]),
                       int(row["iters"]), row["function"], int(row["seed"]))
                done[key] = float(row["fitness"])
            except (KeyError, ValueError):
                continue  # skip malformed / partially written lines
    return done


def _append_cache(path: str, key: tuple, fitness: float) -> None:
    """Append one finished run and flush immediately (crash-safe)."""
    new = not os.path.exists(path)
    with open(path, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(_FIELDS)
        w.writerow([*key, repr(fitness)])
        fh.flush()
        os.fsync(fh.fileno())


def _verdict(our_best: float, paper_best) -> str:
    """Best-vs-best comparison with the paper: BETTER = our best is lower
    (minimization); ~tie = within 5% of the paper's best; n/a = the paper
    publishes no comparable scalar for this row."""
    if paper_best is None:
        return "n/a"
    if abs(our_best - paper_best) <= 0.05 * abs(paper_best):
        return "~tie"
    return "BETTER" if our_best < paper_best else "worse"


def _run_function(args, algo, iters, name, f, lb, ub, cache) -> np.ndarray:
    """Run one benchmark function for args.runs seeds (cache-aware)."""
    vals = []
    for run in range(args.runs):
        key = (args.impl, args.dim, args.pop, iters, name, run)
        if key in cache:
            vals.append(cache[key])
            continue
        print(f"\r{name}: run {run + 1}/{args.runs} ...", end="", flush=True)
        fitness = algo(f, dim=args.dim, lb=lb, ub=ub, pop_size=args.pop,
                       max_iter=iters, seed=run).optimize().best_fitness
        vals.append(fitness)
        _append_cache(args.cache, key, fitness)  # checkpoint immediately
    print("\r" + " " * 44 + "\r", end="")
    return np.array(vals)


def run_classical(args, algo, cache) -> None:
    """The 7 Table 1 functions, side by side with the paper's Table 2."""
    iters = args.iters if args.iters is not None else 2500
    header = (f"{'Function':<11} {'Range':<15} | "
              f"{'Best':>11} {'Mean':>11} {'Std':>11} | "
              f"{'Paper Best':>11} {'Paper Mean':>11} {'Paper Std':>11} | "
              f"{'vs paper':>8}")
    print(f"\nMJO on Table 1 benchmarks  (impl={args.impl}, dim={args.dim}, "
          f"pop={args.pop}, iters={iters}, runs={args.runs})")
    print("Right-hand columns: MJO values reported in Table 2 of the paper "
          "(30 runs, N=55, Tmax=2500).\n")
    print(header)
    print("-" * len(header))

    for name, (f, lb, ub, xopt, fopt) in BENCHMARKS.items():
        finals = _run_function(args, algo, iters, name, f, lb, ub, cache)
        pb, pm, ps = PAPER_TABLE2_MJO[name]
        print(f"{name:<11} {f'[{lb:g},{ub:g}]^n':<15} | "
              f"{finals.min():>11.3e} {finals.mean():>11.3e} {finals.std():>11.3e} | "
              f"{pb:>11.3e} {pm:>11.3e} {ps:>11.3e} | "
              f"{_verdict(finals.min(), pb):>8}")


def run_bf(args, algo, cache) -> None:
    """BF1-BF6 (Eqs. 17-28), each scalarized as the sum of its objectives at
    the fixed snapshot t = BF_SNAPSHOT_T. The paper only evaluates the BFs
    inside the E1-E11 environments, so there are no reference columns."""
    iters = args.iters if args.iters is not None else max(1, 1200 // args.pop)
    header = (f"{'Function':<9} {'objs':>4} | {'Best':>12} {'Mean':>12} {'Std':>12} | "
              f"{'Paper Best':>10} {'Paper Mean':>10} {'Paper Std':>10} | "
              f"{'vs paper':>8}")
    print(f"\nMJO on BF1-BF6 at t={BF_SNAPSHOT_T:g}  (impl={args.impl}, dim={args.dim}, "
          f"pop={args.pop}, iters={iters}, runs={args.runs})")
    print("Scalarized (sum of objectives at one snapshot); the paper publishes no "
          "scalar values for standalone BFs, so the paper columns are n/a.\n")
    print(header)
    print("-" * len(header))

    for name, (fn, n_obj, build) in BF_SUITE.items():
        lb, ub = build(args.dim)
        f = (lambda fn_: lambda x: float(np.sum(fn_(x, BF_SNAPSHOT_T))))(fn)
        finals = _run_function(args, algo, iters, name, f, lb, ub, cache)
        print(f"{name:<9} {n_obj:>4} | "
              f"{finals.min():>12.4e} {finals.mean():>12.4e} {finals.std():>12.4e} | "
              f"{'n/a':>10} {'n/a':>10} {'n/a':>10} | {_verdict(finals.min(), None):>8}")


def run_mpmop(args, algo, cache) -> None:
    """The scalarized MPMOP environments E1-E11 (Eqs. 29-39).

    The paper scores this suite with MPIGD/MPHV against true Pareto fronts;
    those metrics are not reproducible from the paper, so this table reports
    the equal-weight scalarized objective instead (lower is better, no
    known optimum). Paper protocol: dims 12/28/52, 30 runs, 1200 evaluations.
    """
    iters = args.iters if args.iters is not None else max(1, 1200 // args.pop)
    header = (f"{'Env':<5} {'BF':<5} {'parties':>7} | "
              f"{'Best':>12} {'Mean':>12} {'Std':>12} | "
              f"{'Paper Best':>10} {'Paper Mean':>10} {'Paper Std':>10} | "
              f"{'vs paper':>8}")
    print(f"\nMJO on MPMOP environments E1-E11  (impl={args.impl}, dim={args.dim}, "
          f"pop={args.pop}, iters={iters}, runs={args.runs})")
    print("Scalarized (equal-weight sum over parties/objectives); the paper scores "
          "this suite with MPIGD/MPHV, not scalar fitness, so the paper columns are n/a.\n")
    print(header)
    print("-" * len(header))

    for name in ENVIRONMENTS:
        fn_name, times = ENVIRONMENTS[name]
        _, _, _, build = environment(name)
        lb, ub = build(args.dim)
        finals = _run_function(args, algo, iters, name, scalarize(name), lb, ub, cache)
        print(f"{name:<5} {fn_name:<5} {len(times):>7} | "
              f"{finals.min():>12.4e} {finals.mean():>12.4e} {finals.std():>12.4e} | "
              f"{'n/a':>10} {'n/a':>10} {'n/a':>10} | {_verdict(finals.min(), None):>8}")

def _run_plain(args, algo, cache, title, note, problems) -> None:
    """Shared table for suites that have no paper reference values."""
    iters = args.iters if args.iters is not None else 2500
    header = (f"{'Function':<15} | {'Best':>12} {'Mean':>12} {'Std':>12} | "
              f"{'Paper Best':>10} {'Paper Mean':>10} {'Paper Std':>10} | "
              f"{'vs paper':>8}")
    print(f"\n{title}  (impl={args.impl}, dim={args.dim}, "
          f"pop={args.pop}, iters={iters}, runs={args.runs})")
    print(note + "\n")
    print(header)
    print("-" * len(header))
    for name, (f, lb, ub) in problems.items():
        finals = _run_function(args, algo, iters, name, f, lb, ub, cache)
        print(f"{name:<15} | "
              f"{finals.min():>12.4e} {finals.mean():>12.4e} {finals.std():>12.4e} | "
              f"{'n/a':>10} {'n/a':>10} {'n/a':>10} | {_verdict(finals.min(), None):>8}")


def run_extra(args, algo, cache) -> None:
    """18 additional scalable literature functions (benchmarks_extra.py)."""
    _run_plain(args, algo, cache, "MJO on extra literature functions",
               "Not part of the MJO paper, so the paper columns are n/a. "
               "All optima are 0.",
               {k: v[:3] for k, v in BENCHMARKS_EXTRA.items()})


def run_stress(args, algo, cache) -> None:
    """Shifted + rotated stress problems (benchmarks_extra.stress_suite)."""
    _run_plain(args, algo, cache, "MJO on shifted + rotated stress problems",
               "Optimum moved off-centre and variables coupled by a rotation; "
               "not in the MJO paper (paper columns n/a). All optima are 0.",
               {k: v[:3] for k, v in stress_suite(args.dim).items()})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dim", type=int, default=28,
                    help="problem dimension (paper uses 12, 28, 52)")
    ap.add_argument("--runs", type=int, default=30,
                    help="independent runs (paper: 30)")
    ap.add_argument("--iters", type=int, default=None,
                    help="max iterations (default: the paper budget of the "
                         "chosen suite; see module docstring)")
    ap.add_argument("--pop", type=int, default=55,
                    help="population size (paper: N = 55)")
    ap.add_argument("--impl", choices=("paper", "sa"), default="sa",
                    help="'paper' = faithful Eqs. (1)-(13) implementation "
                         "(mjo_paper.MJOPaper); 'sa' = MJO hybridized "
                         "with Simulated Annealing (mjo_sa.MJOSA)")
    ap.add_argument("--suite",
                    choices=("classical", "extra", "stress", "bf", "mpmop", "all"),
                    default="all",
                    help="which benchmark suite to run (default: all)")
    ap.add_argument("--cache", default="results_cache.csv",
                    help="checkpoint file for finished runs")
    ap.add_argument("--fresh", action="store_true",
                    help="ignore the cache and recompute every run")
    args = ap.parse_args()

    algo = {"paper": MJOPaper, "sa": MJOSA}[args.impl]
    cache = {} if args.fresh else _load_cache(args.cache)
    if cache:
        print(f"\nLoaded {len(cache)} completed run(s) from {args.cache}")

    runners = {"classical": run_classical, "extra": run_extra, "stress": run_stress,
               "bf": run_bf, "mpmop": run_mpmop}
    suites = list(runners) if args.suite == "all" else [args.suite]

    t0 = time.time()
    for suite in suites:
        runners[suite](args, algo, cache)
    print(f"\nTotal wall time: {time.time() - t0:.1f}s")

    if args.suite in ("classical", "all"):
        print("\nNote: the MJO implementations are reconstructions (the paper's")
        print("reference code is not public); differences from the paper's tables")
        print("are expected. Table 2 aggregates dims 12/28/52; adjust --dim to compare.")


if __name__ == "__main__":
    main()
