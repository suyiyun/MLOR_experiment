"""
Pluggable "ask the model" backend.

This implements exactly the ablation query described in the paper:
show the model ONLY the kept steps z (never the original question), ask it
to state the final answer those steps alone establish, and have it say so
explicitly if they do not establish one -- rather than guess.

Four backends are provided:
  - "openai"    : OpenAI-compatible chat completions API. Works with the
                  real OpenAI API *and* with a self-hosted vLLM server
                  (vLLM exposes an OpenAI-compatible endpoint), by setting
                  OPENAI_BASE_URL to your server's URL.
  - "anthropic" : Anthropic Messages API.
  - "deepseek"  : DeepSeek's API, which is also OpenAI-compatible -- this
                  just points the same `openai` client at DeepSeek's
                  endpoint, so it needs the `openai` package, not a
                  separate DeepSeek client.
  - "mock"      : no network calls at all. Always reports "INSUFFICIENT".
                  Useful only for smoke-testing the harness (combination
                  enumeration, greedy loop, CSV output) without spending
                  any API budget or needing a key. It produces no
                  meaningful F(z) data -- do not use it to draw conclusions.

Environment variables:
  OPENAI_API_KEY, OPENAI_BASE_URL (optional), OPENAI_MODEL (default below)
  ANTHROPIC_API_KEY, ANTHROPIC_MODEL (default below)
  DEEPSEEK_API_KEY, DEEPSEEK_MODEL (default below)
"""

import os
import re
from typing import List, Optional, Protocol


PROMPT_TEMPLATE = """You will be shown some statements extracted from a worked solution to a math word problem. You are NOT shown the original question.

Statements:
{steps_block}

Based ONLY on the statements above, what single final numeric answer do they establish? Do not guess and do not try to re-derive the answer from outside knowledge -- judge strictly by what these statements alone state or directly imply.

Respond with exactly one line in one of these two forms:
ANSWER: <number>
ANSWER: INSUFFICIENT
"""


def build_prompt(kept_steps: List[str]) -> str:
    steps_block = "\n".join(f"- {s}" for s in kept_steps)
    return PROMPT_TEMPLATE.format(steps_block=steps_block)


_ANSWER_RE = re.compile(r"ANSWER:\s*(INSUFFICIENT|[-+]?[0-9][0-9,./]*)", re.IGNORECASE)


def parse_answer(response_text: str) -> Optional[str]:
    """Returns the extracted answer string, or None (treated as INSUFFICIENT)
    if the response could not be parsed."""
    m = _ANSWER_RE.search(response_text or "")
    if not m:
        return None
    val = m.group(1).strip()
    if val.upper() == "INSUFFICIENT":
        return None
    return val.replace(",", "")


class Backend(Protocol):
    def __call__(self, kept_steps: List[str]) -> str:
        """Returns the raw model response text for this subset of steps."""
        ...


def _openai_backend() -> Backend:
    from openai import OpenAI

    client = OpenAI(
        api_key=os.environ.get("OPENAI_API_KEY"),
        base_url=os.environ.get("OPENAI_BASE_URL"),  # None -> official API; set this for vLLM etc.
    )
    model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")

    def ask(kept_steps: List[str]) -> str:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": build_prompt(kept_steps)}],
            temperature=0,
        )
        return resp.choices[0].message.content or ""

    return ask


def _deepseek_backend() -> Backend:
    # DeepSeek's API is OpenAI-compatible, so this reuses the `openai`
    # package pointed at DeepSeek's own endpoint rather than a separate
    # DeepSeek SDK. Default model is "deepseek-flash" (DeepSeek-V4.1-Flash);
    # "deepseek-v4-pro" is the other currently offered model -- override via
    # DEEPSEEK_MODEL or --model.
    from openai import OpenAI

    client = OpenAI(
        api_key=os.environ.get("DEEPSEEK_API_KEY"),
        base_url="https://api.deepseek.com",
    )
    model = os.environ.get("DEEPSEEK_MODEL", "deepseek-flash")

    def ask(kept_steps: List[str]) -> str:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": build_prompt(kept_steps)}],
            temperature=0,
        )
        return resp.choices[0].message.content or ""

    return ask


def _anthropic_backend() -> Backend:
    import anthropic

    client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
    model = os.environ.get("ANTHROPIC_MODEL", "claude-3-5-haiku-latest")

    def ask(kept_steps: List[str]) -> str:
        resp = client.messages.create(
            model=model,
            max_tokens=100,
            messages=[{"role": "user", "content": build_prompt(kept_steps)}],
        )
        return "".join(block.text for block in resp.content if hasattr(block, "text"))

    return ask


def _mock_backend() -> Backend:
    def ask(kept_steps: List[str]) -> str:
        return "ANSWER: INSUFFICIENT"

    return ask


def get_backend(name: str) -> Backend:
    name = name.lower()
    if name == "openai":
        return _openai_backend()
    if name == "anthropic":
        return _anthropic_backend()
    if name == "deepseek":
        return _deepseek_backend()
    if name == "mock":
        return _mock_backend()
    raise ValueError(f"Unknown backend: {name!r} (expected 'openai', 'anthropic', 'deepseek', or 'mock')")
