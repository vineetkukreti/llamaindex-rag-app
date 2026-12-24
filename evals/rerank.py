"""Post-retrieval mitigations for near-duplicate crowding.

Both classes wrap any object with ``retrieve(question, k) -> [(text, score)]``,
over-fetch ``fetch_k`` candidates and return at most ``k`` of them. They always
keep the top-1 candidate, so top-1-score abstention is unaffected.

Similarity is Jaccard overlap of token sets: cheap and deterministic, but it
sees lexical overlap only, not paraphrase.
"""
from __future__ import annotations

from evals.retriever import tokenize


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    return len(a & b) / len(a | b) if a | b else 1.0


def _candidates(base, question: str, k: int, fetch_k: int):
    hits = base.retrieve(question, max(k, fetch_k))
    return [(text, score, frozenset(tokenize(text))) for text, score in hits]


class NearDupFilter:
    """Drop a candidate whose similarity to an already kept one is >= ``threshold``.

    The best-scoring member of each near-duplicate group survives. May return
    fewer than ``k`` hits when the candidate pool holds fewer distinct chunks.
    """

    def __init__(self, base, threshold: float, fetch_k: int = 20):
        if not 0 < threshold <= 1:
            raise ValueError("threshold must be in (0, 1]")
        self.base, self.threshold, self.fetch_k = base, threshold, fetch_k

    def retrieve(self, question: str, k: int) -> list[tuple[str, float]]:
        kept: list[tuple[str, float, frozenset[str]]] = []
        for cand in _candidates(self.base, question, k, self.fetch_k):
            if len(kept) == k:
                break
            if all(jaccard(cand[2], other[2]) < self.threshold for other in kept):
                kept.append(cand)
        return [(text, score) for text, score, _ in kept]


class MMRReranker:
    """Maximal Marginal Relevance (Carbonell & Goldstein, SIGIR 1998).

    Greedily picks ``argmax lam * rel - (1 - lam) * max_sim_to_selected``.
    Relevance is the score divided by the top score, to put it on the same
    [0, 1] scale as Jaccard. ``lam=1`` keeps the base ranking. Ties go to the
    better base rank.
    """

    def __init__(self, base, lam: float, fetch_k: int = 20):
        if not 0 <= lam <= 1:
            raise ValueError("lam must be in [0, 1]")
        self.base, self.lam, self.fetch_k = base, lam, fetch_k

    def retrieve(self, question: str, k: int) -> list[tuple[str, float]]:
        pool = _candidates(self.base, question, k, self.fetch_k)
        top = pool[0][1] if pool and pool[0][1] > 0 else 1.0
        selected: list[tuple[str, float, frozenset[str]]] = []

        def mmr(cand) -> float:
            redundancy = max((jaccard(cand[2], s[2]) for s in selected), default=0.0)
            return self.lam * cand[1] / top - (1 - self.lam) * redundancy

        while pool and len(selected) < k:
            # max() returns the first maximum, i.e. the better base rank
            best = max(range(len(pool)), key=lambda i: mmr(pool[i]))
            selected.append(pool.pop(best))
        return [(text, score) for text, score, _ in selected]
