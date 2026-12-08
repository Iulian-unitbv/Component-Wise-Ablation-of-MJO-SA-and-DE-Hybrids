"""
Compare the MJO variants with reference optimizers under one evaluation budget.

Every algorithm gets the same budget of pop * iters objective evaluations
(after initialization), the same seeds, and the same problems. Reports the
mean final error per function, the average rank of each algorithm (1 = best),
the mean number of evaluations actually used, and the wall-clock cost per
1000 evaluations.

Algorithm groups (--group):
  main      mjo-paper, mjo-sa, mjo-sa+, mjo-rest
  ablation  mjo-sa+, the six variants that each remove one component, and
            mjo-rest (MJO with the rest cost only, no SA component)
  variants  calibration, gate-direction and neighbour-sampling variants
  all       everything

  mjo-sa    original MJO-SA: fixed number of iterations. Its jump gate skips
            agents, so it uses only a fraction of the evaluation budget.
  mjo-sa+   MJO-SA run to the full evaluation budget, with a rest cost that
            removes the absorbing full-energy state and T0 calibrated for an
            initial acceptance rate of 0.8.

Suites (--suite): classical (7), extra (18), stress (8 shifted + rotated), all.

Usage:
  python compare_algorithms.py                       # main group, all suites
  python compare_algorithms.py --group ablation --runs 30
  python compare_algorithms.py --algos mjo-sa+ pso de --dim 52
  python compare_algorithms.py --latex generated/table_main.tex

Runs are checkpointed in compare_cache.csv; re-running resumes. The cache is
also the raw per-run result file used by stats_analysis.py.
"""

import argparse
import csv
import os
import time

import numpy as np

from benchmarks.benchmarks_classical import BENCHMARKS
from benchmarks.benchmarks_extra import BENCHMARKS_EXTRA, stress_suite
from algorithms.mjo_paper import MJOPaper
from algorithms.mjo_sa import MJOSA

PLUS = dict(rest_cost=0.02, t0_mode="accept")   # the components added in mjo-sa+


def _sa(**kw):
    """MJO-SA factory run to the full evaluation budget (pop_size * max_iter)."""
    def make(f, dim, lb, ub, pop_size, max_iter, seed):
        return MJOSA(f, dim=dim, lb=lb, ub=ub, pop_size=pop_size, max_iter=max_iter,
                     seed=seed, max_evals=pop_size * max_iter, **kw)
    return make

ALGORITHMS = {
    # --- main ---
    "mjo-paper": MJOPaper,                 # faithful Eqs. (1)-(13)
    "mjo-sa":    MJOSA,                    # original MJO-SA (iteration budget)
    "mjo-sa+":   _sa(**PLUS),              # evaluation budget + rest cost + T0 'accept'
    # --- leave-one-out ablation of mjo-sa+ ---
    "abl-no-metropolis": _sa(use_metropolis=False, **PLUS),
    "abl-no-energy-norm": _sa(normalize_energy=False, **PLUS),
    "abl-no-cooling":    _sa(use_cooling=False, **PLUS),
    "abl-no-reheat":     _sa(use_reheat=False, **PLUS),
    "abl-no-rest-cost":  _sa(t0_mode="accept"),
    "abl-t0-std":        _sa(rest_cost=0.02),
    # MJO with the rest cost only: raw Eq. 9 energy, unconditional moves, no
    # temperature at all. Tests whether the SA components are needed.
    "mjo-rest":          _sa(rest_cost=0.02, normalize_energy=False, use_metropolis=False,
                             use_cooling=False, use_reheat=False),
    # --- variants ---
    "mjo-sa-eb":   _sa(),                  # original MJO-SA, evaluation budget only
    "t0-floor":    _sa(rest_cost=0.02, t0_mode="floor"),
    "t0-pairdiff": _sa(rest_cost=0.02, t0_mode="pairdiff"),
    "gate-high":   _sa(gate="high", **PLUS),
    "knn-8":       _sa(neighbors=8, **PLUS),
}

GROUPS = {
    "main": ["mjo-paper", "mjo-sa", "mjo-sa+", "mjo-rest"],
    "ablation": ["mjo-sa+", "abl-no-metropolis", "abl-no-energy-norm", "abl-no-cooling",
                 "abl-no-reheat", "abl-no-rest-cost", "abl-t0-std", "mjo-rest"],
    "variants": ["mjo-sa", "mjo-sa-eb", "mjo-sa+", "t0-floor", "t0-pairdiff",
                 "gate-high", "knn-8"],
}
GROUPS["all"] = list(ALGORITHMS)

_FIELDS = ["algo", "dim", "pop", "iters", "function", "seed", "fitness", "evals", "seconds"]


def load_cache(path):
    done = {}
    if os.path.exists(path):
        with open(path, newline="") as fh:
            for r in csv.DictReader(fh):
                try:
                    key = (r["algo"], int(r["dim"]), int(r["pop"]), int(r["iters"]),
                           r["function"], int(r["seed"]))
                    done[key] = (float(r["fitness"]), int(r["evals"]),
                                 float(r.get("seconds") or "nan"))
                except (KeyError, ValueError, TypeError):
                    continue
    return done


def _append(path, key, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(_FIELDS)
        w.writerow([*key, repr(row[0]), row[1], f"{row[2]:.4f}"])
        fh.flush()
        os.fsync(fh.fileno())


def problems(suite, dim):
    probs = {}
    if suite in ("classical", "all"):
        probs.update({k: v[:3] for k, v in BENCHMARKS.items()})
    if suite in ("extra", "all"):
        probs.update({k: v[:3] for k, v in BENCHMARKS_EXTRA.items()})
    if suite in ("stress", "all"):
        probs.update({k: v[:3] for k, v in stress_suite(dim).items()})
    return probs


def _sci(v):
    """Compact scientific notation: 1.9e3, 3.4e-4, 0."""
    if v == 0:
        return "0"
    m, e = f"{v:.1e}".split("e")
    return f"{m}e{int(e)}"


def _write_latex(path, args, algos, rows, ranks, used, secs):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    n = len(rows)
    with open(path, "w") as fh:
        fh.write("% generated by compare_algorithms.py - do not edit by hand\n")
        fh.write("\\begin{table}[ht]\\centering\\scriptsize\\setlength{\\tabcolsep}{3pt}\n")
        fh.write(f"\\caption{{Mean final error, suite \\emph{{{args.suite}}}, group "
                 f"\\emph{{{args.group}}}: $D={args.dim}$, budget "
                 f"${args.pop * args.iters}$ evaluations, {args.runs} runs. Best value per "
                 f"row in bold. ``Evals'' is the mean number of evaluations used.}}\n")
        fh.write(f"\\label{{tab:cmp-{args.group}-{args.suite}}}\n")
        fh.write("\\resizebox{\\linewidth}{!}{%\n")
        fh.write("\\begin{tabular}{l" + "r" * len(algos) + "}\\toprule\n")
        fh.write("Function & " + " & ".join(a.replace("_", "\\_") for a in algos) + " \\\\\\midrule\n")
        for name, means in rows:
            b = int(np.argmin(means))
            cells = [f"\\textbf{{{_sci(m)}}}" if i == b else _sci(m) for i, m in enumerate(means)]
            fh.write(name.replace("_", "\\_") + " & " + " & ".join(cells) + " \\\\\n")
        fh.write("\\midrule\nAverage rank & " + " & ".join(f"{r / n:.2f}" for r in ranks) + " \\\\\n")
        fh.write("Evals (\\% of budget) & " + " & ".join(
            f"{100 * u / n / (args.pop * args.iters + args.pop):.0f}" for u in used) + " \\\\\n")
        fh.write("ms per 1000 evals & " + " & ".join(
            ("--" if not np.isfinite(s) else f"{s:.0f}") for s in secs) + " \\\\\n")
        fh.write("\\bottomrule\\end{tabular}}\n\\end{table}\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", choices=("classical", "extra", "stress", "all"), default="all")
    ap.add_argument("--group", choices=list(GROUPS), default="all")
    ap.add_argument("--algos", nargs="+", choices=list(ALGORITHMS), default=None,
                    help="explicit algorithm list (overrides --group)")
    ap.add_argument("--dim", type=int, default=28)
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--iters", type=int, default=2500)
    ap.add_argument("--pop", type=int, default=55)
    ap.add_argument("--cache", default="compare_cache.csv")
    ap.add_argument("--latex", default=None, help="also write a LaTeX table to this path")
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()

    cache = {} if args.fresh else load_cache(args.cache)
    probs = problems(args.suite, args.dim)
    algos = args.algos or GROUPS[args.group]

    print(f"\nEqual-budget comparison  (dim={args.dim}, pop={args.pop}, iters={args.iters}, "
          f"budget={args.pop * args.iters} evaluations, runs={args.runs})")
    print("Entries: mean final error over runs (lower is better). * marks the best per row.\n")
    width = max(12, max(len(a) for a in algos) + 2)
    head = f"{'Function':<15}" + "".join(f"{a:>{width}}" for a in algos)
    print(head)
    print("-" * len(head))

    ranks = np.zeros(len(algos))
    used = np.zeros(len(algos))
    sec_sum = np.zeros(len(algos))
    ev_sum = np.zeros(len(algos))
    rows = []
    t0 = time.time()
    for name, (f, lb, ub) in probs.items():
        means = []
        for ai, a in enumerate(algos):
            vals, ev = [], []
            for run in range(args.runs):
                key = (a, args.dim, args.pop, args.iters, name, run)
                if key not in cache:
                    print(f"\r{name} / {a}: run {run + 1}/{args.runs} ...", end="", flush=True)
                    ts = time.perf_counter()
                    r = ALGORITHMS[a](f, dim=args.dim, lb=lb, ub=ub, pop_size=args.pop,
                                      max_iter=args.iters, seed=run).optimize()
                    cache[key] = (float(r.best_fitness), int(r.n_evaluations),
                                  time.perf_counter() - ts)
                    _append(args.cache, key, cache[key])
                fit, e, s = cache[key]
                vals.append(fit)
                ev.append(e)
                if np.isfinite(s):
                    sec_sum[ai] += s
                    ev_sum[ai] += e
            means.append(float(np.mean(vals)))
            used[ai] += float(np.mean(ev))
        print("\r" + " " * 70 + "\r", end="")
        means = np.array(means)
        order = means.argsort()
        rk = np.empty(len(algos))
        rk[order] = np.arange(1, len(algos) + 1)
        ranks += rk
        best = int(order[0])
        rows.append((name, means))
        print(f"{name:<15}" + "".join(
            f"{(f'{m:.3e}' + ('*' if i == best else ' ')):>{width}}" for i, m in enumerate(means)))

    n = len(probs)
    secs = np.where(ev_sum > 0, 1e6 * sec_sum / np.maximum(ev_sum, 1), np.nan)
    print("-" * len(head))
    print(f"{'Average rank':<15}" + "".join(f"{r / n:>{width}.2f}" for r in ranks))
    print(f"{'Mean evals':<15}" + "".join(f"{u / n:>{width}.0f}" for u in used))
    print(f"{'ms / 1k evals':<15}" + "".join(
        f"{('-' if not np.isfinite(s) else f'{s:.0f}'):>{width}}" for s in secs))
    print(f"\nTotal wall time: {time.time() - t0:.1f}s")
    if args.latex:
        _write_latex(args.latex, args, algos, rows, ranks, used, secs)
        print(f"LaTeX table written to {args.latex}")


if __name__ == "__main__":
    main()
