"""Faithfulness judges and judge-reliability (agreement with human labels).

LLM-judged faithfulness is only as trustworthy as the judge, so we measure
judge-vs-human agreement with Cohen's kappa (Cohen, 1960):

    kappa = (p_o - p_e) / (1 - p_e)

where p_o is observed agreement and p_e is chance agreement from each rater's
marginal label rates.

Two judges share one interface, ``judge(answer, context) -> bool``:

- ``LexicalJudge``: offline, deterministic baseline. An answer is faithful if
  every sentence has at least ``threshold`` of its content tokens in the context.
- ``LLMJudge``: wraps any ``complete(prompt) -> str`` callable (e.g. a
  LlamaIndex LLM). Tests pass a stub; no paid API is called offline.
"""
from __future__ import annotations

import random
import re
from typing import Callable

_TOKEN = re.compile(r"[a-z0-9$.]+(?:-[a-z0-9]+)*")
_SENT = re.compile(r"(?<=[.!?])\s+")
STOPWORDS = frozenset(
    "a an and are as at be by can for from has have in is it its of on or that the "
    "this to was were which with you your it's into than then so such use used".split()
)


def cohen_kappa(a: list[bool], b: list[bool]) -> float:
    """Cohen's kappa for two binary raters. Returns 1.0 if both raters are
    constant and identical (p_e == 1, perfect but degenerate agreement)."""
    if len(a) != len(b) or not a:
        raise ValueError("need two equal-length, non-empty label lists")
    n = len(a)
    p_o = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    p_e = pa * pb + (1 - pa) * (1 - pb)
    if p_e == 1:
        return 1.0 if p_o == 1 else 0.0
    return (p_o - p_e) / (1 - p_e)


def bootstrap_kappa_ci(
    a: list[bool], b: list[bool], n_boot: int = 2000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float]:
    """Percentile bootstrap CI for Cohen's kappa (Efron & Tibshirani, 1993).

    Resamples item pairs with replacement; deterministic for a fixed seed.
    With n~30 the interval is wide, which is the point: it makes the
    uncertainty of a small hand-labelled set explicit.
    """
    if len(a) != len(b) or not a:
        raise ValueError("need two equal-length, non-empty label lists")
    if n_boot < 1 or not 0 < alpha < 1:
        raise ValueError("n_boot must be >= 1 and 0 < alpha < 1")
    rng = random.Random(seed)
    n = len(a)
    stats = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        stats.append(cohen_kappa([a[i] for i in idx], [b[i] for i in idx]))
    stats.sort()
    lo = stats[int((alpha / 2) * n_boot)]
    hi = stats[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return lo, hi


def confusion(human: list[bool], judge: list[bool]) -> dict:
    """Counts with human as reference and 'unfaithful' as the positive class."""
    pairs = list(zip(human, judge))
    return {
        "tp": sum(not h and not j for h, j in pairs),  # both say unfaithful
        "fn": sum(not h and j for h, j in pairs),      # judge missed a hallucination
        "fp": sum(h and not j for h, j in pairs),      # judge flagged a faithful answer
        "tn": sum(h and j for h, j in pairs),
    }


def _content_tokens(text: str) -> set[str]:
    return {t.strip(".") for t in _TOKEN.findall(text.lower())} - STOPWORDS - {""}


class LexicalJudge:
    def __init__(self, threshold: float = 0.8):
        if not 0 < threshold <= 1:
            raise ValueError("threshold must be in (0, 1]")
        self.threshold = threshold

    def judge(self, answer: str, context: str) -> bool:
        ctx = _content_tokens(context)
        for sent in _SENT.split(answer.strip()):
            toks = _content_tokens(sent)
            if toks and len(toks & ctx) / len(toks) < self.threshold:
                return False
        return True


JUDGE_PROMPT = (
    "You are grading a RAG answer for faithfulness. Reply with exactly one word: "
    "FAITHFUL if every claim in the answer is supported by the context, otherwise "
    "UNFAITHFUL.\n\nContext:\n{context}\n\nAnswer:\n{answer}\n\nVerdict:"
)


class LLMJudge:
    def __init__(self, complete: Callable[[str], str]):
        self.complete = complete

    def judge(self, answer: str, context: str) -> bool:
        reply = self.complete(JUDGE_PROMPT.format(context=context, answer=answer))
        word = reply.strip().split()[0].strip(".:").upper() if reply.strip() else ""
        if word not in {"FAITHFUL", "UNFAITHFUL"}:
            raise ValueError(f"unparseable judge verdict: {reply!r}")
        return word == "FAITHFUL"


def agreement_report(items: list[dict], judge, n_boot: int = 2000, seed: int = 0) -> dict:
    """Score a judge against hand labels. Items need answer, context, human_faithful.

    Includes a seeded 95% percentile-bootstrap CI for kappa (``kappa_ci``).
    """
    human = [bool(i["human_faithful"]) for i in items]
    pred = [judge.judge(i["answer"], i["context"]) for i in items]
    return {
        "n": len(items),
        "accuracy": sum(h == p for h, p in zip(human, pred)) / len(items),
        "kappa": cohen_kappa(human, pred),
        "kappa_ci": bootstrap_kappa_ci(human, pred, n_boot=n_boot, seed=seed),
        **confusion(human, pred),
    }
