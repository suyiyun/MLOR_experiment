# Small-scale validation experiment (Section 3)

This is the actual, runnable code behind the paper's Section 3
("Small-scale validation"): exhaustive search, the greedy marginal-gain
procedure (Algorithm 1), random selection, and truncation, all compared on
a problem small enough to search completely.

## Files

- `problems.py` — problem instances (candidate steps + ground-truth
  answer). Contains `bakery` (the instance used in the paper) and
  `bookstore` (a second instance for multi-instance replication). Add more
  here the same way — keep `m` (number of steps) small enough that
  `C(m, k_max)` stays easy to run (m <= 7–8 with k_max = 2–3 is comfortable).
- `llm_backend.py` — sends the ablation query ("here are only the kept
  steps, never the original question — what final answer do they
  establish, or say INSUFFICIENT") to a model. Backends: `openai` (also
  works against a self-hosted vLLM server via `OPENAI_BASE_URL`),
  `deepseek` (DeepSeek's API — OpenAI-compatible, reuses the `openai`
  client against DeepSeek's own endpoint), `anthropic`, and `mock` (no
  network calls, always answers INSUFFICIENT — for smoke-testing the
  harness only, not for real data).
- `metrics.py` — F(z): 1 if the model's extracted answer matches ground
  truth, else 0.
- `algorithms.py` — `SubsetEvaluator` (queries + caches F(z) per subset,
  with optional `n_repeats` so F becomes an agreement rate instead of a
  single noisy 0/1 draw), `exhaustive_search`, `greedy_select` (Algorithm 1,
  including the early-stop behavior discussed in the paper), `random_baseline`,
  `truncation_baseline`.
- `run_experiment.py` — CLI that runs all four methods on one or more
  problems and writes a full subset table to CSV.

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
exactly when and why it stops early), the random baseline's mean F, and
both truncation variants. `results_<problem>.csv` has every subset's F and
raw model answers, for your own further analysis.
