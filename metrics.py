"""F(z): the sufficiency/comprehensiveness-style faithfulness score."""

from typing import Optional


def normalize(answer: Optional[str]) -> Optional[str]:
    if answer is None:
        return None
    a = answer.strip().rstrip(".").replace(",", "")
    # treat "5" and "5.0" as equal
    try:
        f = float(a)
        if f == int(f):
            return str(int(f))
        return str(f)
    except ValueError:
        return a


def compute_F(model_answer: Optional[str], true_answer: str) -> int:
    """1 if the model's extracted answer matches the ground truth, else 0.
    None (unparseable / INSUFFICIENT) always scores 0."""
    return int(normalize(model_answer) == normalize(true_answer))
