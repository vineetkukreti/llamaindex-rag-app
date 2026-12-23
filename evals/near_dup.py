"""Near-duplicate corpus stress test.

Fixed benchmark corpora rarely contain near-duplicates, yet real document
stores do (stale versions, copied pages, edited drafts). This module adds
``n`` near-duplicate *distractor* copies of every corpus document and reports
how much retrieval quality drops.

Each distractor is the original document with every gold evidence span
minimally corrupted: one content word of the span is deleted (copy ``j`` deletes
content word ``j mod n_content``). The distractor is therefore lexically almost identical to
the original but no longer contains the evidence, so under the harness's
evidence-span relevance definition it is a non-relevant chunk that competes
for the top-k slots. This is a deterministic, synthetic construction (no
randomness, no API calls); it stresses lexical near-duplicates only, not
paraphrased or semantically conflicting versions.

    python -m evals.near_dup            # or: make neardup
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

from evals.retriever import BM25Retriever, chunk_text, load_corpus
from evals.run_bench import HERE, evaluate, load_golden

COPIES = (0, 1, 3)


def _span_pattern(span: str) -> re.Pattern:
    return re.compile(r"\s+".join(re.escape(w) for w in span.split()), re.IGNORECASE)


def corrupt_span(span: str, j: int) -> str:
    """Delete one content word (one containing a letter or digit). Pure-punctuation
    tokens such as table pipes are never chosen, because deleting a pipe lets
    the neighbouring pipe in the document recreate the span."""
    words = span.split()
    content = [i for i, w in enumerate(words) if any(ch.isalnum() for ch in w)] or list(range(len(words)))
    drop = content[j % len(content)]
    return " ".join(w for i, w in enumerate(words) if i != drop)


def make_distractor(text: str, evidence: list[str], j: int) -> str:
    """Return ``text`` with every evidence span it contains corrupted (copy ``j``)."""
    # longest first so a span nested in a longer one is handled by the longer edit
    for span in sorted(set(evidence), key=len, reverse=True):
        text = _span_pattern(span).sub(lambda m: corrupt_span(m.group(0), j), text)
    return text


def build_corpus(docs: list[tuple[str, str]], evidence: list[str], copies: int) -> list[tuple[str, str]]:
    out = list(docs)
    for j in range(copies):
        out += [(f"{name}~dup{j}", make_distractor(text, evidence, j)) for name, text in docs]
    return out


def run(copies_list=COPIES, size: int = 400, overlap: int = 60, k: int = 3,
        threshold: float = 3.0) -> list[dict]:
    docs = load_corpus(HERE / "corpus")
    golden = load_golden(HERE / "golden.jsonl")
    evidence = [e for g in golden for e in g["evidence"]]
    results = []
    for n in copies_list:
        corpus = build_corpus(docs, evidence, n)
        chunks = [c for _, t in corpus for c in chunk_text(t, size, overlap)]
        s = evaluate(BM25Retriever(chunks), golden, k, threshold)["summary"]
        results.append({"copies": n, "chunks": len(chunks), **s})
    return results


def main(argv: list[str] | None = None) -> str:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=3)
    args = ap.parse_args(argv)
    res = run(k=args.k)
    base = res[0]
    lines = [f"| near-dup copies/doc | chunks | recall@{args.k} | Δ recall | MRR | Δ MRR | table recall |",
             "|---|---|---|---|---|---|---|"]
    for r in res:
        rk = f"recall@{args.k}"
        lines.append(f"| {r['copies']} | {r['chunks']} | {r[rk]:.3f} | {r[rk] - base[rk]:+.3f} | "
                     f"{r['mrr']:.3f} | {r['mrr'] - base['mrr']:+.3f} | {r['table_recall']:.3f} |")
    report = "\n".join(lines)
    print(report)
    return report


if __name__ == "__main__":
    main()
