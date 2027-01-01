"""Retrieval and abstention metrics.

Relevance is defined by *evidence strings*: a retrieved chunk is relevant if it
contains any gold evidence substring (case/whitespace-insensitive). This keeps
the golden set independent of chunking, so different chunk configs can be
compared on the same labels.
"""
from __future__ import annotations

import math
import re
from statistics import mean

_WS = re.compile(r"\s+")


def normalize(text: str) -> str:
    return _WS.sub(" ", text).strip().lower()


def relevance_flags(chunks: list[str], evidence: list[str]) -> list[bool]:
    ev = [normalize(e) for e in evidence]
    return [any(e in normalize(c) for e in ev) for c in chunks]


def recall_at_k(chunks: list[str], evidence: list[str], k: int) -> float:
    """Fraction of gold evidence strings found in the top-k chunks."""
    if not evidence:
        raise ValueError("recall undefined for questions without evidence")
    top = [normalize(c) for c in chunks[:k]]
    return sum(any(normalize(e) in c for c in top) for e in evidence) / len(evidence)


def first_relevant_rank(flags: list[bool]) -> int | None:
    """Return the one-based rank of the first evidence hit, if any."""
    for i, rel in enumerate(flags, start=1):
        if rel:
            return i
    return None


def reciprocal_rank(flags: list[bool]) -> float:
    rank = first_relevant_rank(flags)
    return 1.0 / rank if rank is not None else 0.0


def percentile(values: list[float], p: float) -> float:
    """Nearest-rank percentile (p in [0, 100])."""
    if not values:
        raise ValueError("percentile of empty list")
    if not 0 <= p <= 100:
        raise ValueError("p must be in [0, 100]")
    ordered = sorted(values)
    rank = max(1, math.ceil(p / 100 * len(ordered)))
    return ordered[rank - 1]


def abstention_scores(results: list[dict]) -> dict:
    """Correct-abstention rate on unanswerable items and false-abstention rate
    on answerable ones. Each result needs ``answerable`` and ``abstained``."""
    unans = [r for r in results if not r["answerable"]]
    ans = [r for r in results if r["answerable"]]
    return {
        "correct_abstention": mean(r["abstained"] for r in unans) if unans else float("nan"),
        "false_abstention": mean(r["abstained"] for r in ans) if ans else float("nan"),
    }
