"""Do near-duplicate filtering or MMR fix the crowding shown by ``near_dup``?

Every strategy is scored on the clean corpus and on two kinds of copies:

* ``corrupted``: the copies from ``near_dup``, which lost the evidence. Keeping
  one chunk per near-duplicate group only helps if the *right* one is kept.
* ``harmless``: the document plus a one-line banner, evidence intact. Any copy
  is as good as the original.

BM25 breaks score ties by index position, so each stressed corpus is scored
with the originals indexed first and last. A result that holds in only one
order comes from the tie-break, not from the strategy.

    python -m evals.mitigations         # or: make mitigations
"""
from __future__ import annotations

import argparse

from evals.near_dup import build_corpus
from evals.rerank import MMRReranker, NearDupFilter
from evals.retriever import BM25Retriever, chunk_text, load_corpus
from evals.run_bench import HERE, evaluate, load_golden

# Fixed grid, not tuned: 15 questions are too few to select a setting on.
STRATEGIES = {
    "none": lambda r: r,
    "near-dup filter, t=0.9": lambda r: NearDupFilter(r, 0.9),
    "near-dup filter, t=0.7": lambda r: NearDupFilter(r, 0.7),
    "MMR, λ=0.9": lambda r: MMRReranker(r, 0.9),
    "MMR, λ=0.7": lambda r: MMRReranker(r, 0.7),
    "MMR, λ=0.5": lambda r: MMRReranker(r, 0.5),
}


def harmless_corpus(docs: list[tuple[str, str]], copies: int) -> list[tuple[str, str]]:
    return list(docs) + [(f"{name}~copy{j}", f"Mirror {j} of {name}.\n{text}")
                         for j in range(copies) for name, text in docs]


def originals_last(corpus: list[tuple[str, str]], n_docs: int) -> list[tuple[str, str]]:
    return corpus[n_docs:] + corpus[:n_docs]


def conditions(copies: int) -> dict[str, list[tuple[str, str]]]:
    docs = load_corpus(HERE / "corpus")
    evidence = [e for g in load_golden(HERE / "golden.jsonl") for e in g["evidence"]]
    corrupted, harmless = build_corpus(docs, evidence, copies), harmless_corpus(docs, copies)
    return {
        "clean": docs,
        "corrupted, orig. first": corrupted,
        "corrupted, orig. last": originals_last(corrupted, len(docs)),
        "harmless, orig. first": harmless,
        "harmless, orig. last": originals_last(harmless, len(docs)),
    }


def run(copies: int = 3, k: int = 3, size: int = 400, overlap: int = 60,
        threshold: float = 3.0) -> dict[str, dict[str, dict]]:
    """Return ``{strategy: {condition: summary}}``.

    The last row is plain BM25 with ``k * (copies + 1)`` chunks: room for every
    copy of ``k`` chunks, at that many times the context.
    """
    golden = load_golden(HERE / "golden.jsonl")
    wide = k * (copies + 1)
    out: dict[str, dict[str, dict]] = {name: {} for name in [*STRATEGIES, f"none, k={wide}"]}
    for cond, corpus in conditions(copies).items():
        base = BM25Retriever([c for _, t in corpus for c in chunk_text(t, size, overlap)])
        for name, wrap in STRATEGIES.items():
            s = evaluate(wrap(base), golden, k, threshold)["summary"]
            out[name][cond] = {"recall": s[f"recall@{k}"], **s}
        s = evaluate(base, golden, wide, threshold)["summary"]
        out[f"none, k={wide}"][cond] = {"recall": s[f"recall@{wide}"], **s}
    return out


def main(argv: list[str] | None = None) -> str:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--copies", type=int, default=3)
    args = ap.parse_args(argv)
    res = run(copies=args.copies, k=args.k)
    conds = list(res["none"])
    lines = ["| strategy (recall / MRR) | " + " | ".join(conds) + " |", "|---" * (len(conds) + 1) + "|"]
    for name, row in res.items():
        cells = [f"{row[c]['recall']:.3f} / {row[c]['mrr']:.3f}" for c in conds]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    report = "\n".join(lines)
    print(report)
    return report


if __name__ == "__main__":
    main()
