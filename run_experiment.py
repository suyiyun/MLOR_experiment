#!/usr/bin/env python3
"""
Runs the Section-3-style small-scale validation on one or more problem
instances: exhaustive search, greedy selection, random selection, and
truncation, all compared on the same subset-evaluation budget.

Examples
--------
Smoke-test the harness with no API calls at all (uses the mock backend,
which always says INSUFFICIENT -- confirms the plumbing works, produces no
real data):

    python run_experiment.py --problem bakery --backend mock

Run for real against OpenAI:

    export OPENAI_API_KEY=sk-...
    python run_experiment.py --problem bakery --backend openai --model gpt-4o-mini

Run against a self-hosted vLLM server (OpenAI-compatible endpoint):

    export OPENAI_API_KEY=unused
    export OPENAI_BASE_URL=http://localhost:8000/v1
    python run_experiment.py --problem bakery --backend openai --model <your-served-model-name>

Run against DeepSeek's API (also OpenAI-compatible, just a different endpoint):

    export DEEPSEEK_API_KEY=sk-...
    python run_experiment.py --problem bakery --backend deepseek

Run against Anthropic, repeating each query 5 times to get an agreement
rate instead of a single noisy 0/1 label (the "repeated-query sampling"
step from the next-stage design):

    export ANTHROPIC_API_KEY=sk-ant-...
    python run_experiment.py --problem bakery --backend anthropic --n-repeats 5

Run every registered problem instance in one go (the "multi-instance
replication" step):

    python run_experiment.py --problem all --backend openai
"""

import argparse
import csv
import os
import sys

from algorithms import (
    SubsetEvaluator,
    enumerate_subsets,
    exhaustive_search,
    greedy_select,
    random_baseline,
    truncation_baseline,
)
from problems import PROBLEMS


def run_one(problem_id: str, backend_name: str, model_override: str, k_max: int,
            n_repeats: int, n_random_trials: int, lam: float, seed: int, out_csv: str):
    from llm_backend import get_backend

    if model_override:
        env_var = {"openai": "OPENAI_MODEL", "deepseek": "DEEPSEEK_MODEL"}.get(backend_name, "ANTHROPIC_MODEL")
        os.environ[env_var] = model_override

    problem = PROBLEMS[problem_id]
    backend = get_backend(backend_name)
    evaluator = SubsetEvaluator(problem, backend, n_repeats=n_repeats)

    print(f"\n=== {problem.id} ===  (m={len(problem.steps)} steps, k_max={k_max}, "
          f"n_repeats={n_repeats}, backend={backend_name})")
    for i, s in enumerate(problem.steps):
        print(f"  s{i+1}: {s}")

    # 1. Exhaustive search over everything -- also populates the cache that
    #    greedy / random / truncation then reuse.
    subsets = enumerate_subsets(len(problem.steps), k_max)
    print(f"\nQuerying all {len(subsets)} subsets of size 1..{k_max} "
          f"({len(subsets) * n_repeats} total model calls)...")
    for s in subsets:
        evaluator.evaluate(s)

    best_subsets, best_f = exhaustive_search(evaluator, k_max)
    print(f"\nExhaustive optimum: F={best_f:.3f}, attained by "
          f"{len(best_subsets)} subset(s): "
          f"{[tuple(i+1 for i in sorted(s)) for s in best_subsets]}")

    # 2. Greedy
    z_greedy, trace = greedy_select(evaluator, k_max, lam=lam)
    print(f"\nGreedy selected z = {tuple(i+1 for i in z_greedy)} "
          f"(F={evaluator.evaluate(z_greedy).F if z_greedy else 0.0:.3f})")
    for round_info in trace:
        chosen = round_info["chosen"]
        stopped = round_info.get("stopped", False)
        tag = " -> STOPPED (no positive marginal gain)" if stopped else f" -> added s{chosen+1}"
        print(f"  round {round_info['round']}: "
              + ", ".join(f"s{s+1}:delta={v['delta']:+.3f}" for s, v in round_info["scores"].items())
              + tag)

    # 3. Random baseline
    mean_random_f, drawn = random_baseline(evaluator, k_max, n_trials=n_random_trials, seed=seed)
    print(f"\nRandom baseline ({n_random_trials} draws of size {min(k_max, len(problem.steps))}): "
          f"mean F={mean_random_f:.3f}")

    # 4. Truncation
    trunc = truncation_baseline(evaluator, k_max)
    for name, (subset, f) in trunc.items():
        print(f"Truncation [{name}] = {tuple(i+1 for i in subset)}: F={f:.3f}")

    # Dump full subset table to CSV
    all_results = evaluator.all_cached()
    with open(out_csv, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["problem", "subset", "size", "F", "raw_answers"])
        for key, result in sorted(all_results.items(), key=lambda kv: (len(kv[0]), sorted(kv[0]))):
            subset_label = "{" + ",".join(f"s{i+1}" for i in sorted(key)) + "}"
            writer.writerow([problem.id, subset_label, len(key), f"{result.F:.3f}", result.raw_answers])
    print(f"\nFull subset table written to {out_csv}  "
          f"({evaluator.n_queries_made} model calls made)")

    return dict(
        problem=problem.id,
        exhaustive_best_f=best_f,
        greedy_f=evaluator.evaluate(z_greedy).F if z_greedy else 0.0,
        greedy_z=z_greedy,
        random_f=mean_random_f,
        truncation=trunc,
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--problem", default="bakery",
                     help=f"Problem id ({', '.join(PROBLEMS)}) or 'all'.")
    ap.add_argument("--backend", default="mock", choices=["openai", "anthropic", "deepseek", "mock"])
    ap.add_argument("--model", default=None, help="Override the backend's default model name.")
    ap.add_argument("--k-max", type=int, default=2)
    ap.add_argument("--n-repeats", type=int, default=1,
                     help="Repeat each subset query this many times; F becomes an agreement rate.")
    ap.add_argument("--n-random-trials", type=int, default=20)
    ap.add_argument("--lam", type=float, default=0.0, help="Stability trade-off weight (0 = faithfulness only).")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default=".")
    args = ap.parse_args()

    ids = list(PROBLEMS) if args.problem == "all" else [args.problem]
    for pid in ids:
        if pid not in PROBLEMS:
            print(f"Unknown problem id: {pid!r}. Known: {list(PROBLEMS)}", file=sys.stderr)
            sys.exit(1)

    summaries = []
    for pid in ids:
        out_csv = os.path.join(args.out_dir, f"results_{pid}.csv")
        summaries.append(run_one(pid, args.backend, args.model, args.k_max, args.n_repeats,
                                  args.n_random_trials, args.lam, args.seed, out_csv))

    if len(summaries) > 1:
        print("\n=== Cross-instance summary ===")
        for s in summaries:
            print(f"{s['problem']:12s}  exhaustive_best={s['exhaustive_best_f']:.3f}  "
                  f"greedy={s['greedy_f']:.3f}  random={s['random_f']:.3f}")


if __name__ == "__main__":
    main()
