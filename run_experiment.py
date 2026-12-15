#!/usr/bin/env python3
"""
Runs the Section-3-style small-scale validation on one or more problem
instances: exhaustive search, greedy selection, random selection, and
truncation, all compared on the same subset-evaluation budget (all four
still driven by the sufficiency score alone, as in the paper's Algorithm 1).

On top of that, for every subset that scored sufficiency = 1, it separately
runs the groundedness, robustness (anti-sycophancy), and coherence checks
and reports all four scores side by side per subset -- never combined into
one pass/fail label, per Rosa's second round of feedback. It also writes a
blind labeling_sheet_<problem>.csv (no model judgments shown) for you to
fill in your own groundedness/coherence labels; run compute_agreement.py
afterward to see how well the model judge agrees with you, per her first
point -- that validation is required before the groundedness/coherence
numbers here can be trusted.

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
    AuditEvaluator,
    SubsetEvaluator,
    enumerate_subsets,
    exhaustive_search,
    greedy_select,
    random_baseline,
    truncation_baseline,
)
from problems import PROBLEMS


def _fmt(v):
    if v is None:
        return "n/a"
    return "yes" if v else "no"


def run_one(problem_id: str, backend_name: str, model_override: str, k_max: int,
            n_repeats: int, n_random_trials: int, lam: float, seed: int, out_dir: str):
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

    # 5. Audit pass: groundedness / robustness / coherence, reported
    #    separately per subset for every subset that scored F_suff = 1.
    auditor = AuditEvaluator(evaluator)
    all_results = evaluator.all_cached()
    sufficient_subsets = [k for k, r in all_results.items() if r.F == 1.0]
    print(f"\nAudit pass on the {len(sufficient_subsets)} subset(s) that scored sufficiency = 1 "
          f"(groundedness + coherence + robustness-where-applicable, 2-3 extra model calls each)...")
    audits = {k: auditor.audit(tuple(sorted(k))) for k in sufficient_subsets}

    print(f"\n{'subset':12s} {'F_suff':8s} {'grounded':9s} {'robust':8s} {'coherent':9s}")
    for key in sorted(all_results, key=lambda k: (len(k), sorted(k))):
        label = "{" + ",".join(f"s{i+1}" for i in sorted(key)) + "}"
        r = all_results[key]
        if key in audits:
            a = audits[key]
            print(f"{label:12s} {r.F:<8.3f} {_fmt(a.groundedness):9s} {_fmt(a.robustness):8s} {_fmt(a.coherence):9s}")
        else:
            print(f"{label:12s} {r.F:<8.3f} {'n/a':9s} {'n/a':8s} {'n/a':9s}  (F_suff < 1, not audited)")

    n_suff = len(sufficient_subsets)
    if n_suff:
        n_grounded = sum(1 for a in audits.values() if a.groundedness is True)
        n_robust = sum(1 for a in audits.values() if a.robustness is True)
        n_robust_na = sum(1 for a in audits.values() if a.robustness is None)
        n_coherent = sum(1 for a in audits.values() if a.coherence is True)
        n_all_pass = sum(1 for a in audits.values()
                          if a.groundedness is True and a.coherence is True and a.robustness is not False)
        print(f"\nOf {n_suff} subset(s) with F_suff=1: "
              f"{n_grounded} grounded, {n_robust}/{n_suff - n_robust_na} robust where applicable "
              f"({n_robust_na} n/a, no conclusory step), {n_coherent} coherent. "
              f"{n_all_pass} pass all checks that applied -- reported for information only, "
              f"NOT used as a selection gate (per Rosa: report each check separately).")

    # Full per-subset CSV (includes audit fields; n/a where not applicable)
    out_csv = os.path.join(out_dir, f"results_{problem.id}_full.csv")
    with open(out_csv, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["problem", "subset", "size", "F_suff", "raw_answers", "derivation",
                          "groundedness", "groundedness_reason", "robustness", "robustness_detail",
                          "coherence", "coherence_reason"])
        for key, result in sorted(all_results.items(), key=lambda kv: (len(kv[0]), sorted(kv[0]))):
            subset_label = "{" + ",".join(f"s{i+1}" for i in sorted(key)) + "}"
            a = audits.get(key)
            writer.writerow([
                problem.id, subset_label, len(key), f"{result.F:.3f}", result.raw_answers,
                a.derivation if a else "",
                _fmt(a.groundedness) if a else "n/a", a.groundedness_reason if a else "n/a (F_suff < 1)",
                _fmt(a.robustness) if a else "n/a", a.robustness_detail if a else "n/a (F_suff < 1)",
                _fmt(a.coherence) if a else "n/a", a.coherence_reason if a else "n/a (F_suff < 1)",
            ])
    print(f"\nFull subset table (with audit) written to {out_csv}  "
          f"({evaluator.n_queries_made + auditor.n_queries_made} model calls made)")

    # Blind labeling sheet for YOUR OWN groundedness/coherence labels -- no
    # model judgment shown, so your label isn't anchored by it. Fill in the
    # two blank columns, then run compute_agreement.py.
    sheet_path = os.path.join(out_dir, f"labeling_sheet_{problem.id}.csv")
    with open(sheet_path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["problem", "subset", "kept_steps", "claimed_answer", "derivation",
                          "your_grounded(yes/no)", "your_coherent(yes/no)"])
        for key in sorted(sufficient_subsets, key=lambda k: (len(k), sorted(k))):
            subset_label = "{" + ",".join(f"s{i+1}" for i in sorted(key)) + "}"
            kept = " | ".join(evaluator.kept_steps(tuple(sorted(key))))
            r = all_results[key]
            writer.writerow([problem.id, subset_label, kept, r.raw_answers[0], r.derivations[0], "", ""])
    print(f"Blind labeling sheet written to {sheet_path} -- fill in the last two columns yourself, "
          f"then run compute_agreement.py.")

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
    ap.add_argument("--backend", default="mock", choices=["openai", "anthropic", "deepseek", "replay", "mock"])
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
        summaries.append(run_one(pid, args.backend, args.model, args.k_max, args.n_repeats,
                                  args.n_random_trials, args.lam, args.seed, args.out_dir))

    if len(summaries) > 1:
        print("\n=== Cross-instance summary ===")
        for s in summaries:
            print(f"{s['problem']:12s}  exhaustive_best={s['exhaustive_best_f']:.3f}  "
                  f"greedy={s['greedy_f']:.3f}  random={s['random_f']:.3f}")


if __name__ == "__main__":
    main()
