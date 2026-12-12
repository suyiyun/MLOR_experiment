"""
Selection methods compared in Section 3: exhaustive search, the greedy
marginal-gain procedure (Algorithm 1 in the paper), random selection, and
truncation (first-k / last-k).

All of them go through SubsetEvaluator, which queries the model backend for
a given subset of step indices, optionally repeating the query n_repeats
times (this is the "turn a noisy single-shot 0/1 label into an agreement
rate" fix from the next-stage experimental design) and caches the result so
exhaustive search, random baselines, and greedy never re-query the same
subset twice.
"""

import itertools
import random
from dataclasses import dataclass, field
from typing import Callable, Dict, FrozenSet, List, Optional, Tuple

from metrics import compute_F
from problems import Problem


@dataclass
class SubsetResult:
    indices: FrozenSet[int]
    raw_answers: List[Optional[str]]  # one per repeat, already extracted (None = insufficient)
    F: float  # mean F across repeats -- an agreement RATE when n_repeats > 1


class SubsetEvaluator:
    """Caches F(z) per subset so every selection method shares one query budget."""

    def __init__(self, problem: Problem, backend: Callable[[List[str]], str], n_repeats: int = 1):
        self.problem = problem
        self.backend = backend
        self.n_repeats = n_repeats
        self._cache: Dict[FrozenSet[int], SubsetResult] = {}
        self.n_queries_made = 0  # for tracking API spend

    def evaluate(self, indices: Tuple[int, ...]) -> SubsetResult:
        key = frozenset(indices)
        if key in self._cache:
            return self._cache[key]

        kept_steps = [self.problem.steps[i] for i in sorted(indices)]
        raw_answers = []
        for _ in range(self.n_repeats):
            from llm_backend import parse_answer  # local import keeps modules decoupled

            response_text = self.backend(kept_steps)
            self.n_queries_made += 1
            raw_answers.append(parse_answer(response_text))

        f_values = [compute_F(a, self.problem.true_answer) for a in raw_answers]
        f_mean = sum(f_values) / len(f_values)
        result = SubsetResult(indices=key, raw_answers=raw_answers, F=f_mean)
        self._cache[key] = result
        return result

    def all_cached(self) -> Dict[FrozenSet[int], SubsetResult]:
        return dict(self._cache)


def enumerate_subsets(m: int, k_max: int) -> List[Tuple[int, ...]]:
    """All subsets of {0, ..., m-1} of size 1..k_max (the empty set is
    never queried -- it is trivially insufficient)."""
    subsets = []
    for size in range(1, k_max + 1):
        subsets.extend(itertools.combinations(range(m), size))
    return subsets


def exhaustive_search(evaluator: SubsetEvaluator, k_max: int) -> Tuple[List[Tuple[int, ...]], float]:
    """Evaluates every subset of size 1..k_max and returns the subset(s)
    attaining the maximum F, plus that max F value."""
    m = len(evaluator.problem.steps)
    subsets = enumerate_subsets(m, k_max)
    results = {s: evaluator.evaluate(s) for s in subsets}
    best_f = max(r.F for r in results.values())
    best_subsets = [s for s, r in results.items() if r.F == best_f]
    return best_subsets, best_f


def greedy_select(
    evaluator: SubsetEvaluator,
    k_max: int,
    lam: float = 0.0,
    instability_fn: Optional[Callable[[Tuple[int, ...]], float]] = None,
) -> Tuple[Tuple[int, ...], List[dict]]:
    """Algorithm 1 from the paper. instability_fn(z), if given, should return
    the mean instability of keeping indices z over a sampled set of
    paraphrases (Delta I(s) in the paper is the marginal change in this when
    s is added). Pass None (default) to run with lambda effectively 0,
    i.e. faithfulness only, matching the paper's Section-3 pilot.

    Returns (z, trace) where trace logs every round's candidate scores, so
    you can see exactly why greedy stopped -- the "stops early at budget 1
    of 2" behavior reported in the paper came from inspecting this trace.
    """
    m = len(evaluator.problem.steps)
    z: Tuple[int, ...] = tuple()
    remaining = set(range(m))
    trace = []

    base_result = evaluator.evaluate(z) if z else None
    f_z = 0.0  # F(emptyset) is 0 by construction (no steps -> insufficient)
    inst_z = instability_fn(z) if instability_fn else 0.0

    while len(z) < k_max and remaining:
        round_scores = {}
        for s in remaining:
            candidate = tuple(sorted(z + (s,)))
            f_candidate = evaluator.evaluate(candidate).F
            delta_f = f_candidate - f_z
            if instability_fn is not None:
                inst_candidate = instability_fn(candidate)
                delta_i = inst_candidate - inst_z
            else:
                inst_candidate, delta_i = 0.0, 0.0
            delta = delta_f - lam * delta_i
            round_scores[s] = dict(delta_f=delta_f, delta_i=delta_i, delta=delta,
                                    f_candidate=f_candidate, inst_candidate=inst_candidate)

        best_s = max(round_scores, key=lambda s: round_scores[s]["delta"])
        best = round_scores[best_s]
        trace.append(dict(round=len(z) + 1, z_before=z, scores=round_scores,
                           chosen=best_s, chosen_delta=best["delta"]))

        if best["delta"] <= 0:
            trace[-1]["stopped"] = True
            break

        z = tuple(sorted(z + (best_s,)))
        remaining.discard(best_s)
        f_z = best["f_candidate"]
        inst_z = best["inst_candidate"]

    return z, trace


def random_baseline(evaluator: SubsetEvaluator, k_max: int, n_trials: int = 20,
                     seed: Optional[int] = None) -> Tuple[float, List[Tuple[int, ...]]]:
    """Draws n_trials random subsets of size k_max (reusing cached
    evaluations where possible) and returns the mean F plus the subsets
    drawn -- the baseline a reader would get by picking blindly."""
    rng = random.Random(seed)
    m = len(evaluator.problem.steps)
    drawn = []
    f_values = []
    for _ in range(n_trials):
        subset = tuple(sorted(rng.sample(range(m), min(k_max, m))))
        drawn.append(subset)
        f_values.append(evaluator.evaluate(subset).F)
    return sum(f_values) / len(f_values), drawn


def truncation_baseline(evaluator: SubsetEvaluator, k_max: int) -> Dict[str, Tuple[Tuple[int, ...], float]]:
    """first-k and last-k slices of the step order -- no selection logic,
    just 'keep the beginning' / 'keep the end'."""
    m = len(evaluator.problem.steps)
    k = min(k_max, m)
    first_k = tuple(range(0, k))
    last_k = tuple(range(m - k, m))
    return {
        "first_k": (first_k, evaluator.evaluate(first_k).F),
        "last_k": (last_k, evaluator.evaluate(last_k).F),
    }
