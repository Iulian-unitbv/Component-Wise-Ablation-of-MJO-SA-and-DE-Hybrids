"""
Run MJO-DE (mjo_de.py) on every function tested by the other algorithms and
save its results in separate files.

Suites (the same problems as compare_algorithms.py and run_benchmarks.py):

  classical  7 Table 1 functions                  (+ paper Table 2 reference)
  extra      18 additional literature functions
  stress     8 shifted + rotated problems
  bf         BF1-BF6, scalarized at t = 1
  mpmop      MPMOP environments E1-E11, scalarized
  all        every suite above (default)

Budgets:
  classical / extra / stress : pop * iters evaluations (default iters 300, the
                               reduced setting of the shipped compare_cache.csv;
                               use --iters 2500 for the paper budget)
  bf / mpmop                 : 1200 evaluations (paper), --mo-evals to change

Output files (nothing else is modified):
  mjo_de_runs.csv     one line per run (checkpoint: re-running the same command
                      resumes and only computes the missing runs)
  mjo_de_results.csv  one line per function: Best / Mean / Std / Median of
                      MJO-DE, plus reference values read (read-only) from
                      compare_cache.csv, results_cache.csv and the paper

Reference columns:
  classical / extra / stress  means of de, mjo-paper, mjo-sa+, mjo-rest, cmaes
                              from compare_cache.csv at the same dim / pop /
                              iters / runs; the best other algorithm and the
                              rank of MJO-DE among all algorithms in the cache
  bf / mpmop                  means of mjo-paper, mjo-sa from
                              results_cache.csv (run_benchmarks.py) at the same
                              settings, when present
  classical                  paper Best / Mean and best-vs-best verdict

Empty cells mean the reference run is not in the cache for these settings.

Usage:
  python run_mjo_de.py                          # all suites, 10 runs
  python run_mjo_de.py --suite stress --runs 30
  python run_mjo_de.py --iters 2500 --runs 30   # paper budget for the 33 functions
  python run_mjo_de.py --variant de-no-greedy --out mjo_de_no_greedy_results.csv
"""

from __future__ import annotations

import argparse
import csv
import os
import time

import numpy as np

from benchmarks.benchmarks_classical import BENCHMARKS
from benchmarks.benchmarks_extra import BENCHMARKS_EXTRA, stress_suite
from benchmarks.benchmarks_mo import BF_SUITE, ENVIRONMENTS, environment, scalarize
from algorithms.mjo_de import MJODE

# MJO rows of Table 2 in the paper (Best, Mean, Std); same values as run_benchmarks.py
PAPER_TABLE2_MJO = {
    "Sphere":     (1.396e04, 1.657e04, 1.541e03),
    "Rosenbrock": (1.179e03, 6.261e03, 3.707e03),
    "Rastrigin":  (2.072e02, 2.552e02, 2.323e01),
    "Griewank":   (4.142e02, 5.390e02, 5.104e01),
    "Ackley":     (1.993e01, 2.033e01, 1.907e-01),
    "Schwefel":   (8.922e03, 1.015e04, 5.266e02),
    "Zakharov":   (1.339e02, 4.805e02, 2.529e02),
}

VARIANTS = {
    "mjo-de": {},
    "de-no-diff": {"use_diff": False},
    "de-no-crossover": {"use_crossover": False},
    "de-no-greedy": {"use_greedy": False},
}

EQUAL_BUDGET_SUITES = ("classical", "extra", "stress")
ALL_SUITES = ("classical", "extra", "stress", "bf", "mpmop")
COMPARE_REFS = ("de", "mjo-paper", "mjo-sa+", "mjo-rest", "cmaes")
RESULTS_REFS = {"paper": "mjo-paper", "sa": "mjo-sa"}
BF_SNAPSHOT_T = 1.0

_RUN_FIELDS = ["algo", "suite", "function", "dim", "pop", "iters", "seed",
               "fitness", "evals", "seconds"]
_OUT_FIELDS = (["algo", "suite", "function", "dim", "pop", "budget", "runs",
                "best", "mean", "std", "median", "mean_evals", "sec_per_run"]
               + [f"{a}_mean" for a in COMPARE_REFS]
               + ["mjo-sa_mean", "best_other", "best_other_mean",
                  "rank", "paper_best", "paper_mean", "vs_paper"])


# ------------------------------ problems ------------------------------ #
def _problems(suite: str, dim: int):
    """name -> (f, lb, ub) for one suite."""
    if suite == "classical":
        return {k: v[:3] for k, v in BENCHMARKS.items()}
    if suite == "extra":
        return {k: v[:3] for k, v in BENCHMARKS_EXTRA.items()}
    if suite == "stress":
        return {k: v[:3] for k, v in stress_suite(dim).items()}
    if suite == "bf":
        out = {}
        for name, (fn, _n_obj, build) in BF_SUITE.items():
            lb, ub = build(dim)
            out[name] = ((lambda g: lambda x: float(np.sum(g(x, BF_SNAPSHOT_T))))(fn), lb, ub)
        return out
    if suite == "mpmop":
        out = {}
        for name in ENVIRONMENTS:
            lb, ub = environment(name)[3](dim)
            out[name] = (scalarize(name), lb, ub)
        return out
    raise ValueError(suite)


def _iters_for(suite: str, args) -> int:
    if suite in EQUAL_BUDGET_SUITES:
        return args.iters
    return max(1, args.mo_evals // args.pop)


# ------------------------------- caches ------------------------------- #
def _load_runs(path: str) -> dict:
    done = {}
    if not os.path.exists(path):
        return done
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            try:
                key = (r["algo"], r["function"], int(r["dim"]), int(r["pop"]),
                       int(r["iters"]), int(r["seed"]))
                done[key] = (float(r["fitness"]), int(r["evals"]), float(r["seconds"]))
            except (KeyError, ValueError, TypeError):
                continue                       # skip a partially written line
    return done


def _append_run(path: str, row: list) -> None:
    new = not os.path.exists(path)
    with open(path, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(_RUN_FIELDS)
        w.writerow(row)
        fh.flush()
        os.fsync(fh.fileno())


def _load_reference(path: str, algo_col: str, rename: dict | None = None) -> dict:
    """(algo, function, dim, pop, iters) -> {seed: fitness}, read-only."""
    ref: dict = {}
    if not os.path.exists(path):
        return ref
    with open(path, newline="") as fh:
        for r in csv.DictReader(fh):
            try:
                algo = r[algo_col]
                algo = rename.get(algo, algo) if rename else algo
                key = (algo, r["function"], int(r["dim"]), int(r["pop"]), int(r["iters"]))
                ref.setdefault(key, {})[int(r["seed"])] = float(r["fitness"])
            except (KeyError, ValueError, TypeError):
                continue
    return ref


def _ref_mean(ref: dict, algo: str, fn: str, dim: int, pop: int, iters: int, runs: int):
    """Mean over seeds 0..runs-1, or None when any of them is missing."""
    seeds = ref.get((algo, fn, dim, pop, iters))
    if not seeds or any(s not in seeds for s in range(runs)):
        return None
    return float(np.mean([seeds[s] for s in range(runs)]))


def _verdict(our_best: float, paper_best: float | None) -> str:
    if paper_best is None:
        return ""
    if abs(our_best - paper_best) <= 0.05 * abs(paper_best):
        return "~tie"
    return "BETTER" if our_best < paper_best else "worse"


def _fmt(v) -> str:
    return "" if v is None else repr(float(v))


# -------------------------------- main -------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", choices=(*ALL_SUITES, "all"), default="all")
    ap.add_argument("--variant", choices=list(VARIANTS), default="de-no-crossover")
    ap.add_argument("--dim", type=int, default=28)
    ap.add_argument("--pop", type=int, default=55)
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--iters", type=int, default=300,
                    help="iterations for classical/extra/stress (budget = pop * iters)")
    ap.add_argument("--mo-evals", type=int, default=1200, help="budget for bf / mpmop")
    ap.add_argument("--runs-file", default="mjo_de_runs.csv")
    ap.add_argument("--out", default="de-no-crossover_results.csv")
    ap.add_argument("--compare-cache", default="compare_cache.csv")
    ap.add_argument("--results-cache", default="results_cache.csv")
    args = ap.parse_args()

    suites = ALL_SUITES if args.suite == "all" else (args.suite,)
    done = _load_runs(args.runs_file)
    cmp_ref = _load_reference(args.compare_cache, "algo")
    res_ref = _load_reference(args.results_cache, "impl", RESULTS_REFS)
    kw = VARIANTS[args.variant]
    algo = args.variant
    if done:
        print(f"Loaded {len(done)} finished run(s) from {args.runs_file}")

    rows = []
    t_start = time.time()
    for suite in suites:
        iters = _iters_for(suite, args)
        budget = args.pop * iters
        print(f"\n{algo} on suite '{suite}'  (dim={args.dim}, pop={args.pop}, "
              f"budget={budget} evaluations, runs={args.runs})")
        head = (f"{'Function':<15}{'Best':>11}{'Mean':>11}{'Std':>11}"
                f"{'DE mean':>11}{'best other':>22}{'rank':>7}{'vs paper':>9}")
        print(head)
        print("-" * len(head))

        for name, (f, lb, ub) in _problems(suite, args.dim).items():
            fits, evs, secs = [], [], []
            for seed in range(args.runs):
                key = (algo, name, args.dim, args.pop, iters, seed)
                if key not in done:
                    print(f"\r{name}: run {seed + 1}/{args.runs} ...", end="", flush=True)
                    ts = time.perf_counter()
                    r = MJODE(f, dim=args.dim, lb=lb, ub=ub, pop_size=args.pop,
                              max_iter=iters, seed=seed, **kw).optimize()
                    done[key] = (float(r.best_fitness), int(r.n_evaluations),
                                 time.perf_counter() - ts)
                    _append_run(args.runs_file, [algo, suite, name, args.dim, args.pop, iters,
                                                 seed, repr(done[key][0]), done[key][1],
                                                 f"{done[key][2]:.4f}"])
                fit, ev, sec = done[key]
                fits.append(fit)
                evs.append(ev)
                secs.append(sec)
            print("\r" + " " * 50 + "\r", end="")
            a = np.array(fits)
            mean = float(a.mean())

            refs = {}
            best_other, best_other_mean, rank = "", None, ""
            if suite in EQUAL_BUDGET_SUITES:
                others = {}
                for (ra, rf, rd, rp, ri) in cmp_ref:
                    if (rf, rd, rp, ri) == (name, args.dim, args.pop, iters) and ra != algo:
                        m = _ref_mean(cmp_ref, ra, name, args.dim, args.pop, iters, args.runs)
                        if m is not None:
                            others[ra] = m
                refs = {a_: others.get(a_) for a_ in COMPARE_REFS}
                refs["mjo-sa"] = others.get("mjo-sa")
                if others:
                    best_other = min(others, key=others.get)
                    best_other_mean = others[best_other]
                    rank = f"{1 + sum(m < mean for m in others.values())}/{len(others) + 1}"
            else:
                for ra in RESULTS_REFS.values():
                    refs[ra] = _ref_mean(res_ref, ra, name, args.dim, args.pop, iters,
                                         args.runs)
                present = {k: v for k, v in refs.items() if v is not None}
                if present:
                    best_other = min(present, key=present.get)
                    best_other_mean = present[best_other]
                    rank = f"{1 + sum(m < mean for m in present.values())}/{len(present) + 1}"

            paper = (PAPER_TABLE2_MJO.get(name) if suite == "classical" else None)
            verdict = _verdict(float(a.min()), paper[0] if paper else None)

            rows.append([algo, suite, name, args.dim, args.pop, budget, args.runs,
                         repr(float(a.min())), repr(mean), repr(float(a.std())),
                         repr(float(np.median(a))), f"{np.mean(evs):.0f}",
                         f"{np.mean(secs):.3f}"]
                        + [_fmt(refs.get(x)) for x in COMPARE_REFS]
                        + [_fmt(refs.get("mjo-sa")),
                           best_other, _fmt(best_other_mean), rank,
                           _fmt(paper[0] if paper else None),
                           _fmt(paper[1] if paper else None), verdict])

            de = refs.get("de")
            other = (f"{best_other} {best_other_mean:.2e}" if best_other_mean is not None
                     else "-")
            print(f"{name:<15}{a.min():>11.3e}{mean:>11.3e}{a.std():>11.3e}"
                  f"{(f'{de:.3e}' if de is not None else '-'):>11}{other:>22}"
                  f"{rank or '-':>7}{verdict or '-':>9}")

    with open(args.out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(_OUT_FIELDS)
        w.writerows(rows)

    print(f"\nTotal wall time: {time.time() - t_start:.1f}s")
    print(f"Per-run results: {args.runs_file}")
    print(f"Summary per function: {args.out}")
    print("rank = position of the variant by mean error among the algorithms found in the "
          "cache for the same settings (1 = best). '-' = no reference run in the cache.")


if __name__ == "__main__":
    main()
