"""Run the retrieval benchmark over chunking configs and print a markdown table.

    python -m evals.run_bench            # or: make bench

Deterministic: BM25 baseline, fixed corpus, fixed golden set, no randomness.
Abstention = top-1 score below ``--abstain-threshold`` (retriever-level proxy;
generator-level abstention needs an LLM and is out of scope offline).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from statistics import mean

from evals.metrics import abstention_scores, first_relevant_rank, percentile, recall_at_k, relevance_flags
from evals.retriever import BM25Retriever, chunk_text, load_corpus

HERE = Path(__file__).parent
CONFIGS = [(200, 0), (400, 60), (800, 120)]  # (chunk_size chars, overlap chars)


def load_golden(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def evaluate(retriever, golden: list[dict], k: int, threshold: float) -> dict:
    rows, lat = [], []
    for item in golden:
        t0 = time.perf_counter()
        hits = retriever.retrieve(item["question"], k)
        lat.append((time.perf_counter() - t0) * 1000)
        chunks = [c for c, _ in hits[:k]]
        top = hits[0][1] if hits else 0.0
        row = {"id": item["id"], "slice": item["slice"], "answerable": bool(item["evidence"]),
               "abstained": top < threshold}
        if item["evidence"]:
            row["recall"] = recall_at_k(chunks, item["evidence"], k)
            rank = first_relevant_rank(relevance_flags(chunks, item["evidence"]))
            row["first_rank"] = rank
            row["rr"] = 1.0 / rank if rank is not None else 0.0
        rows.append(row)
    ans = [r for r in rows if r["answerable"]]
    table = [r for r in ans if r["slice"] == "table"]
    out = {
        f"recall@{k}": mean(r["recall"] for r in ans),
        "first": sum(r["first_rank"] == 1 for r in ans),
        "answerable": len(ans),
        "mrr": mean(r["rr"] for r in ans),
        "table_recall": mean(r["recall"] for r in table) if table else float("nan"),
        "p50_ms": percentile(lat, 50),
        "p95_ms": percentile(lat, 95),
        **abstention_scores(rows),
    }
    return {"summary": out, "rows": rows}


def main(argv: list[str] | None = None) -> str:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--abstain-threshold", type=float, default=3.0)
    ap.add_argument("--corpus", type=Path, default=HERE / "corpus")
    ap.add_argument("--golden", type=Path, default=HERE / "golden.jsonl")
    args = ap.parse_args(argv)

    docs = load_corpus(args.corpus)
    golden = load_golden(args.golden)
    lines = [f"| chunk/overlap | chunks | recall@{args.k} | first | MRR | table recall | correct abstain | false abstain | p50 ms | p95 ms | deeper hits |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for size, overlap in CONFIGS:
        chunks = [c for _, text in docs for c in chunk_text(text, size, overlap)]
        result = evaluate(BM25Retriever(chunks), golden, args.k, args.abstain_threshold)
        s = result["summary"]
        deeper_hits = ", ".join(
            f"{row['id']} (#{row['first_rank']})"
            for row in result["rows"]
            if row.get("first_rank") not in (None, 1)
        )
        lines.append(f"| {size}/{overlap} | {len(chunks)} | {s[f'recall@{args.k}']:.3f} | "
                     f"{s['first']}/{s['answerable']} | {s['mrr']:.3f} | "
                     f"{s['table_recall']:.3f} | {s['correct_abstention']:.2f} | {s['false_abstention']:.2f} | "
                     f"{s['p50_ms']:.3f} | {s['p95_ms']:.3f} | {deeper_hits or '—'} |")
    report = "\n".join(lines)
    print(report)
    return report


if __name__ == "__main__":
    main()
