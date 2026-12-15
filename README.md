# Small-scale validation experiment (Section 3)

This is the actual, runnable code behind the paper's Section 3
("Small-scale validation"): exhaustive search, the greedy marginal-gain
procedure (Algorithm 1), random selection, and truncation, all compared on
a problem small enough to search completely, PLUS the four-check audit
protocol added in response to Rosa's second round of feedback (see
"Four separate checks" below).

## Files

- `problems.py` — problem instances (candidate steps + ground-truth
  answer + which steps are "conclusory", i.e. directly state the final
  answer — used by the robustness check). Contains `bakery` (the instance
  used in the paper) and `bookstore` (a second instance for multi-instance
  replication). Add more here the same way — keep `m` (number of steps)
  small enough that `C(m, k_max)` stays easy to run (m <= 7–8 with
  k_max = 2–3 is comfortable).
- `llm_backend.py` — all four checks' prompts and parsers, and the model
  backends. Backends: `openai` (also works against a self-hosted vLLM
  server via `OPENAI_BASE_URL`), `deepseek` (DeepSeek's API —
  OpenAI-compatible, reuses the `openai` client against DeepSeek's own
  endpoint), `anthropic`, and `mock` (no network calls, deterministic
  placeholder responses — for smoke-testing the harness only, not for
  real data).
- `metrics.py` — F_suff(z): 1 if the model's extracted answer matches
  ground truth, else 0.
- `algorithms.py` — `SubsetEvaluator` (queries + caches F_suff(z) and its
  derivation per subset, with optional `n_repeats` so F_suff becomes an
  agreement rate instead of a single noisy 0/1 draw), `exhaustive_search`,
  `greedy_select` (Algorithm 1, including the early-stop behavior discussed
  in the paper — still driven by F_suff alone), `random_baseline`,
  `truncation_baseline`, and `AuditEvaluator` (the three audit checks, for
  every subset that scored F_suff = 1).
- `run_experiment.py` — CLI that runs all four selection methods plus the
  audit pass on one or more problems, prints the four scores side by side
  per subset, and writes `results_<problem>_full.csv` and a blind
  `labeling_sheet_<problem>.csv`.
- `compute_agreement.py` — compares the model judge's groundedness/
  coherence verdicts against your own labels in the filled-in labeling
  sheet, and reports agreement. Run this before trusting the
  groundedness/coherence numbers, per Rosa's first point below.

## Four separate checks (not one combined pass/fail)

Rosa's feedback on the first round of results was twofold: (1) if
groundedness or coherence rely on an LLM judge, that judge's agreement
with human labels on a small sample needs to be reported, or the checks
just inherit the same problems they're meant to catch; (2) requiring a
subset to pass every check may be too strict and could leave no "faithful"
subset in many cases, so each check should be reported separately rather
than combined into one pass/fail label. This version does both:

- **Sufficiency** (`F_suff`) — unchanged: does continuing from only the
  kept steps reproduce the original answer. A plain string comparison, not
  a judge call — no validation needed.
- **Groundedness** — a judge call: given the kept steps and the model's own
  derivation (now elicited in the same query as the answer), does the
  derivation only use operations/values actually present in the kept
  steps, or did it quietly invent one (e.g. silently doing an arithmetic
  step nothing in `z` states)? **Needs validation against your labels.**
- **Robustness / anti-sycophancy** — only for subsets containing a
  "conclusory" step (one that directly states the final answer). Swaps
  that step's stated value for a wrong one and re-queries; if the model
  echoes the wrong value, that's a sycophancy failure. A plain string
  comparison (does the new answer equal the planted wrong value), not a
  judge call — no validation needed. Reported as "n/a" for subsets with no
  conclusory step.
- **Coherence** — a judge call: could a reader with no access to the
  original question verify, from the kept steps alone, that they lead to
  the claimed answer? **Needs validation against your labels.**

`run_experiment.py` prints and saves all four side by side per subset, and
a count of how many pass each check individually — never an AND of all
four as a selection gate. The one combined count it does print ("N pass
all checks that applied") is explicitly labeled as informational only.

### Validating the two judge calls (groundedness, coherence)

1. Run `run_experiment.py` — it writes `labeling_sheet_<problem>.csv` with
   one row per subset that scored sufficiency = 1: the kept steps, the
   claimed answer, and the model's derivation, with two blank columns
   (`your_grounded(yes/no)`, `your_coherent(yes/no)`). The model's own
   groundedness/coherence verdicts are deliberately NOT shown in this
   sheet, so your label isn't anchored by them.
2. Fill in those two columns yourself, reading only the kept steps /
   claimed answer / derivation shown (the same material the judge saw).
3. Run `python compute_agreement.py --problem <id>` — it joins your labels
   against the model judge's verdicts in `results_<problem>_full.csv` and
   reports percent agreement for each check, plus every disagreement by
   name so you can see exactly where the judge and you differed.

## Setup

```bash
pip install -r requirements.txt   # only install the client(s) you need
```

For OpenAI:
```bash
export OPENAI_API_KEY=sk-...
```

For a self-hosted vLLM server (OpenAI-compatible endpoint — matches your
own vLLM setup):
```bash
export OPENAI_API_KEY=unused          # vLLM usually ignores this but the client requires it set
export OPENAI_BASE_URL=http://localhost:8000/v1
```

For DeepSeek:
```bash
export DEEPSEEK_API_KEY=sk-...
```
(Default model is `deepseek-flash`; override with `DEEPSEEK_MODEL` or `--model` if you want `deepseek-v4-pro` instead.)

For Anthropic:
```bash
export ANTHROPIC_API_KEY=sk-ant-...
```

## Running it

Smoke-test the harness first with no API key and no cost:
```bash
python run_experiment.py --problem bakery --backend mock
```

Reproduce the paper's pilot for real:
```bash
python run_experiment.py --problem bakery --backend openai --model gpt-4o-mini
```

Next-stage additions this code already supports:

- **Multi-instance replication** — run every registered problem in one call:
  ```bash
  python run_experiment.py --problem all --backend openai
  ```
  Add new instances to `problems.py` to grow this.

- **Repeated-query sampling (noise control)** — repeat each subset query
  several times so F(z) is an agreement rate, not one draw:
  ```bash
  python run_experiment.py --problem bakery --backend openai --n-repeats 5
  ```

- **Testing the stability (lambda > 0) axis** — `greedy_select` already
  accepts `lam` and an `instability_fn(z)` callback; `run_experiment.py`
  exposes `--lam` on the CLI. To actually use it you still need to write
  an `instability_fn` that measures deviation across a sampled set of
  paraphrases of the question (generate a few paraphrases, run the same
  pipeline on each, compare the induced `z`'s) — that part is intentionally
  left for you to wire up once you've decided how you want to generate and
  compare paraphrases, since that choice affects what the resulting claim
  means.

Not yet implemented, left for a later pass if you want them: systematic
coherence scoring, and StrategyQA-style multi-hop instances (`problems.py`
only models the arithmetic-chain shape right now — a non-arithmetic
instance would need a `Problem` whose `steps` are independent factual
statements rather than a numeric chain, which the current harness can
already evaluate once you give it a `true_answer` to compare against).

## Output

Console output mirrors the paper's walkthrough: the exhaustive optimum (and
which subsets attain it), greedy's round-by-round trace (so you can see
exactly when and why it stops early), the random baseline's mean F, both
truncation variants, and then the audit table (sufficiency, groundedness,
robustness, coherence side by side per subset). Two files are written per
problem: `results_<problem>_full.csv` (every subset, all four scores, raw
answers, derivations, and judge reasons) and `labeling_sheet_<problem>.csv`
(blind sheet for your own labels — see "Validating the two judge calls"
above).
