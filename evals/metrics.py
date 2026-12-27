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


def _plain(text: str) -> str:
    """Lower case, with the spellings of a number or range made alike."""
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text.lower().replace("**", ""))
    return normalize(re.sub(r"%|\bpercent\b|[-\u2010-\u2015]", " ", text))


def answer_correct(answer: str, required: list[list[str]]) -> bool:
    """True if ``answer`` has at least one term from every group in ``required``.

    Whole terms only, with an optional plural "s", so "0.5" is not found in
    "0.55". A term match cannot see a wrong claim made next to the right one.
    """
    if not required:
        raise ValueError("no reference answer")
    text = _plain(answer)
    return all(any(re.search(rf"(?<![\w.]){re.escape(_plain(term))}s?(?!\w|\.\d)", text) for term in group)
               for group in required)


def mcnemar_p(fixed: int, broke: int) -> float:
    """Exact two-sided McNemar test on the questions whose result changed."""
    n = fixed + broke
    tail = sum(math.comb(n, i) for i in range(min(fixed, broke) + 1)) / 2**n
    return min(1.0, 2 * tail)


def reciprocal_rank(flags: list[bool]) -> float:
    for i, rel in enumerate(flags, start=1):
        if rel:
            return 1.0 / i
    return 0.0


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
