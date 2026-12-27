"""Deterministic offline baseline: character chunker + BM25 retriever.

Used so the harness and its benchmark table are reproducible without network
access or API keys. The same harness accepts any object with
``retrieve(question, k) -> list[(text, score)]`` (e.g. a LlamaIndex retriever
adapter, see ``LlamaIndexRetriever``).
"""
from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path

_TOKEN = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    "a an the of and or to in on for is are was be by with as at it its this that "
    "what which who how does do can from into via such".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """Split on whitespace into chunks of <= ``size`` chars with ``overlap``
    chars of trailing context carried into the next chunk."""
    if size <= 0 or not 0 <= overlap < size:
        raise ValueError("require size > 0 and 0 <= overlap < size")
    words = text.split()
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for w in words:
        add = len(w) + (1 if cur else 0)
        if cur and cur_len + add > size:
            chunks.append(" ".join(cur))
            tail: list[str] = []
            tail_len = 0
            for t in reversed(cur):
                if tail_len + len(t) + 1 > overlap:
                    break
                tail.insert(0, t)
                tail_len += len(t) + 1
            cur, cur_len = tail, max(0, tail_len - 1)
            add = len(w) + (1 if cur else 0)
        cur.append(w)
        cur_len += add
    if cur:
        chunks.append(" ".join(cur))
    return chunks


class BM25Retriever:
    def __init__(self, chunks: list[str], k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(c)) for c in chunks]
        self.lens = [sum(d.values()) for d in self.docs]
        self.avgdl = (sum(self.lens) / len(self.lens)) if self.lens else 0.0
        df: Counter = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def rank(self, question: str, k: int) -> list[tuple[int, float]]:
        """The top ``k`` as (chunk position, score)."""
        q = tokenize(question)
        scored = []
        for i, d in enumerate(self.docs):
            s = 0.0
            for t in q:
                tf = d.get(t, 0)
                if tf:
                    denom = tf + self.k1 * (1 - self.b + self.b * self.lens[i] / (self.avgdl or 1))
                    s += self.idf[t] * tf * (self.k1 + 1) / denom
            scored.append((s, i))
        # stable tie-break on chunk index keeps runs deterministic
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [(i, s) for s, i in scored[:k]]

    def retrieve(self, question: str, k: int) -> list[tuple[str, float]]:
        return [(self.chunks[i], s) for i, s in self.rank(question, k)]


def load_corpus(directory: Path) -> list[tuple[str, str]]:
    return [(p.name, p.read_text(encoding="utf-8"))
            for p in sorted(directory.glob("*")) if p.suffix in {".txt", ".md"}]


class LlamaIndexRetriever:  # pragma: no cover - requires llama_index + API key
    """Adapter so the same harness can score the production LlamaIndex index."""

    def __init__(self, index):
        self.index = index

    def retrieve(self, question: str, k: int) -> list[tuple[str, float]]:
        nodes = self.index.as_retriever(similarity_top_k=k).retrieve(question)
        return [(n.node.get_content(), n.score or 0.0) for n in nodes]
