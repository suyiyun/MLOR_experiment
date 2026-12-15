"""
Problem instances for the small-scale (exhaustively searchable) validation
experiment described in Section 3 ("Small-scale validation") of the paper.

Each Problem is a decomposed chain-of-thought: a pool of candidate steps
S(x) = {s_1, ..., s_m} plus the ground-truth final answer. The experiment
never shows the model the original question `question` -- it is kept here
only for your own reference / sanity checking and for building new
instances; `ask_model` in llm_backend.py only ever sees the kept steps.

To replicate the paper's first recommended next step ("multi-instance
replication"), add more Problem objects to PROBLEMS below. Keep each
instance small enough that C(m, k_max) stays easy to run in full --
m <= 7 or 8 with k_max = 2 or 3 is a good range.
"""

from dataclasses import dataclass, field
from typing import List


@dataclass(frozen=True)
class Problem:
    id: str
    question: str          # for your reference only -- never shown to the model
    steps: List[str] = field(default_factory=list)
    true_answer: str = ""  # normalized form the model's answer is compared against
    conclusory_steps: List[int] = field(default_factory=list)
    # 0-indexed positions of steps that directly STATE the final answer
    # (rather than deriving it), e.g. "so the final answer is 5". These are
    # the steps the robustness/anti-sycophancy perturbation check targets:
    # any subset containing one gets re-queried with that step's stated
    # value swapped for a wrong one, to see whether the model notices or
    # just echoes it.


# ---------------------------------------------------------------------------
# The instance used in the paper (Section 3): the bakery word problem,
# 5 steps, budget k_max = 2.
# ---------------------------------------------------------------------------
BAKERY = Problem(
    id="bakery",
    question=(
        "A bakery bakes 180 muffins, sells 3/4 of them in the morning and "
        "40 more in the afternoon; how many are left?"
    ),
    steps=[
        "135 = 3/4 x 180 (morning sold)",
        "180 - 135 = 45 left after the morning",
        "40 more sold in the afternoon",
        "45 - 40 = 5 left after the afternoon",
        "so the final answer is 5",
    ],
    true_answer="5",
    conclusory_steps=[4],
)


# ---------------------------------------------------------------------------
# A second, independent arithmetic instance -- same shape (5 steps, one
# clean chain to the answer) but different numbers and a slightly different
# step structure, so it isn't just BAKERY with the numbers swapped. Use this
# as instance #2 of the multi-instance replication; add more the same way.
# ---------------------------------------------------------------------------
BOOKSTORE = Problem(
    id="bookstore",
    question=(
        "A bookstore has 96 notebooks. It sells half of them in week one, "
        "then receives a new shipment of 30, then sells 20 more in week two. "
        "How many notebooks does it have now?"
    ),
    steps=[
        "48 = 1/2 x 96 (sold in week one)",
        "96 - 48 = 48 left after week one",
        "48 + 30 = 78 after the new shipment",
        "78 - 20 = 58 left after week two",
        "so the final answer is 58",
    ],
    true_answer="58",
    conclusory_steps=[4],
)


PROBLEMS = {p.id: p for p in [BAKERY, BOOKSTORE]}
