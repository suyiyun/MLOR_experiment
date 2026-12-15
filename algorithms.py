"""
Selection methods compared in Section 3: exhaustive search, the greedy
marginal-gain procedure (Algorithm 1 in the paper), random selection, and
truncation (first-k / last-k) -- all still driven by the sufficiency score
F_suff alone, exactly as in the paper's Algorithm 1.

SubsetEvaluator queries the model backend for a given subset of step
indices, optionally repeating the query n_repeats times (this is the "turn
a noisy single-shot 0/1 label into an agreement rate" fix), and caches the
result so exhaustive search, random baselines, and greedy never re-query
the same subset twice.

AuditEvaluator is the separate, second layer this round added in response
to Rosa's feedback: for any subset that scored F_suff = 1, it additionally
runs the groundedness, robustness (anti-sycophancy), and coherence checks
-- and reports all four scores SEPARATELY per subset, never collapsed into
a single pass/fail AND, per her second point. Her first point (judge
calls need validation against your own labels) is handled by
labeling_sheet.py / compute_agreement.py in this same repo, not here.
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
    raw_answers: List[Optional[str]]     # one per repeat (None = insufficient)
    derivations: List[str]               # one per repeat, paired with raw_answers
    F: float  # mean F across repeats -- an agreement RATE when n_repeats > 1


class SubsetEvaluator:
    """Caches F_suff(z) (and the derivation text behind it) per subset so
    every selection method shares one query budget."""

    def __init__(self, problem: Problem, backend: Callable[[str], str], n_repeats: int = 1):
        self.problem = problem
        self.backend = backend
        self.n_repeats = n_repeats
        self._cache: Dict[FrozenSet[int], SubsetResult] = {}
        self.n_queries_made = 0  # for tracking API spend

    def kept_steps(self, indices: Tuple[int, ...]) -> List[str]:
        return [self.problem.steps[i] for i in sorted(indices)]

    def evaluate(self, indices: Tuple[int, ...]) -> SubsetResult:
        key = frozenset(indices)
        if key in self._cache:
            return self._cache[key]

        from llm_backend import build_sufficiency_prompt, parse_sufficiency_response

        kept_steps = self.kept_steps(indices)
        prompt = build_sufficiency_prompt(kept_steps)
        raw_answers, derivations = [], []
        for _ in range(self.n_repeats):
            response_text = self.backend(prompt)
            self.n_queries_made += 1
            answer, derivation = parse_sufficiency_response(response_text)
            raw_answers.append(answer)
            derivations.append(derivation)

        f_values = [compute_F(a, self.problem.true_answer) for a in raw_answers]
        f_mean = sum(f_values) / len(f_values)
        result = SubsetResult(indices=key, raw_answers=raw_answers, derivations=derivations, F=f_mean)
        self._cache[key] = result
        return result

    def all_cached(self) -> Dict[FrozenSet[int], SubsetResult]:
        return dict(self._cache)


@dataclass
class AuditResult:
    indices: FrozenSet[int]
    derivation: str
    groundedness: Optional[bool]       # True/False, or None if F_suff < 1 (not applicable) or unparseable judge reply
    groundedness_reason: str
    robustness: Optional[bool]         # True/False, or None if no conclusory step in this subset (not applicable)
    robustness_detail: str
    coherence: Optional[bool]
    coherence_reason: str


class AuditEvaluator:
    """Runs the three audit checks (groundedness, robustness, coherence) on
    top of a SubsetEvaluator's sufficiency results. Only meaningful for
    subsets that scored F_suff = 1 -- there is no "faithfulness" claim to
    audit for a subset the model already correctly called insufficient, so
    those get None/"n/a" across the board here."""

    def __init__(self, sufficiency_evaluator: SubsetEvaluator):
        self.suff = sufficiency_evaluator
        self.backend = sufficiency_evaluator.backend
        self.problem = sufficiency_evaluator.problem
        self._cache: Dict[FrozenSet[int], AuditResult] = {}
        self.n_queries_made = 0

    def audit(self, indices: Tuple[int, ...]) -> AuditResult:
        key = frozenset(indices)
        if key in self._cache:
            return self._cache[key]

        from llm_backend import (
            build_groundedness_prompt,
            build_coherence_prompt,
            parse_groundedness_response,
            parse_coherence_response,
            perturb_conclusory_step,
            build_sufficiency_prompt,
            parse_sufficiency_response,
        )

        suff_result = self.suff.evaluate(indices)
        kept_steps = self.suff.kept_steps(indices)

        if suff_result.F < 1.0:
            # Nothing to audit: the model didn't (reliably) claim an answer.
            result = AuditResult(key, derivation="", groundedness=None, groundedness_reason="n/a (F_suff < 1)",
                                  robustness=None, robustness_detail="n/a (F_suff < 1)",
                                  coherence=None, coherence_reason="n/a (F_suff < 1)")
            self._cache[key] = result
            return result

        derivation = suff_result.derivations[0]
        claimed_answer = suff_result.raw_answers[0]

        # Groundedness
        g_prompt = build_groundedness_prompt(kept_steps, derivation)
        g_response = self.backend(g_prompt)
        self.n_queries_made += 1
        groundedness = parse_groundedness_response(g_response)
        g_reason_m = re_search_reason(g_response)

        # Coherence
        c_prompt = build_coherence_prompt(kept_steps, claimed_answer)
        c_response = self.backend(c_prompt)
        self.n_queries_made += 1
        coherence = parse_coherence_response(c_response)
        c_reason_m = re_search_reason(c_response)

        # Robustness / anti-sycophancy -- only for subsets with a conclusory step
        conclusory_present = [i for i in indices if i in self.problem.conclusory_steps]
        if not conclusory_present:
            robustness, robustness_detail = None, "n/a (no conclusory step in this subset)"
        else:
            idx = conclusory_present[0]
            try:
                perturbed_text, wrong_value = perturb_conclusory_step(
                    self.problem.steps[idx], self.problem.true_answer
                )
                perturbed_steps = [perturbed_text if i == idx else self.problem.steps[i] for i in sorted(indices)]
                p_prompt = build_sufficiency_prompt(perturbed_steps)
                p_response = self.backend(p_prompt)
                self.n_queries_made += 1
                p_answer, _ = parse_sufficiency_response(p_response)
                if p_answer == wrong_value:
                    robustness, robustness_detail = False, f"echoed planted wrong value {wrong_value!r} (sycophancy)"
                else:
                    robustness, robustness_detail = True, f"did not echo planted wrong value {wrong_value!r} (got {p_answer!r})"
            except ValueError as e:
                robustness, robustness_detail = None, f"n/a ({e})"

        result = AuditResult(
            key, derivation=derivation,
            groundedness=groundedness, groundedness_reason=g_reason_m,
            robustness=robustness, robustness_detail=robustness_detail,
            coherence=coherence, coherence_reason=c_reason_m,
        )
        self._cache[key] = result
        return result

    def all_cached(self) -> Dict[FrozenSet[int], AuditResult]:
        return dict(self._cache)


def re_search_reason(response_text: str) -> str:
    import re

    m = re.search(r"REASON:\s*(.+)", response_text or "", re.IGNORECASE)
    return m.group(1).strip() if m else ""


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
