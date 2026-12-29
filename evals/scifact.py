"""Score the app's splitter and vector search on SciFact, a public benchmark.

    python -m evals.scifact                                  # shows the plan, sends nothing
    python -m evals.scifact --download --fastembed BAAI/bge-small-en-v1.5   # free, local
    python -m evals.scifact --download --openai text-embedding-3-small      # paid

The repo's own corpus is so small that the app would split it into three chunks,
so its default ``top_k`` of 3 returns everything. SciFact (Wadden et al., 2020,
in the BEIR version of Thakur et al., 2021) has 5,183 abstracts and 300 test
claims, each labelled with the abstracts that bear on it.

Every ranker sees the same chunks, made by LlamaIndex's default splitter as in
the app. ``k`` counts chunks, like the app's ``top_k``.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import random
import urllib.request
import zipfile
from collections.abc import Callable, Sequence
from pathlib import Path
from statistics import mean

from evals.retriever import BM25Retriever

URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
SHA256 = "536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165"
CACHE = Path(__file__).parent / ".cache"
KS = (1, 3, 5, 10, 20)
DEPTH = 100  # chunks fetched from each ranker; also the input to the fusion
RRF_K = 60

Embed = Callable[[list[str]], Sequence[Sequence[float]]]


def load_dataset(archive: bytes) -> tuple[dict[str, str], dict[str, str], dict[str, set[str]]]:
    """(documents, test queries, relevant document IDs per query), keyed by ID.

    Reads the archive in memory and never extracts it.
    """
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        def rows(name: str) -> list[dict]:
            return [json.loads(line) for line in z.read(f"scifact/{name}").splitlines() if line.strip()]

        docs = {d["_id"]: f"{d['title']}\n{d['text']}".strip() for d in rows("corpus.jsonl")}
        texts = {q["_id"]: q["text"] for q in rows("queries.jsonl")}
        judged = z.read("scifact/qrels/test.tsv").decode().splitlines()[1:]

    relevant: dict[str, set[str]] = {}
    for line in judged:
        query_id, doc_id, score = line.split("\t")
        if int(score) > 0:
            if doc_id not in docs:
                raise ValueError(f"query {query_id} is labelled with unknown document {doc_id}")
            relevant.setdefault(query_id, set()).add(doc_id)
    return docs, {q: texts[q] for q in relevant}, relevant


def fetch_archive(cache: Path, download: bool) -> bytes:
    path = cache / "scifact.zip"
    if path.exists():
        data = path.read_bytes()
    elif download:
        with urllib.request.urlopen(URL, timeout=60) as response:
            data = response.read()
    else:
        raise SystemExit(f"{path} not found. Add --download to fetch it (2.8 MB) from {URL}")
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise SystemExit("scifact.zip is not the expected file (SHA-256 differs), so it was not used.")
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    return data


def split(docs: dict[str, str]) -> list[tuple[str, str]]:
    """(document ID, chunk text) for every chunk, using the app's default splitter."""
    from llama_index.core import Document
    from llama_index.core.node_parser import SentenceSplitter

    nodes = SentenceSplitter()([Document(id_=i, text=text) for i, text in docs.items()])
    return [(node.ref_doc_id, node.text) for node in nodes]


def cached(embed: Embed, label: str, cache: Path) -> Embed:
    """Keep vectors on disk, so a repeat run is quick and is not paid for twice."""
    def run(texts: list[str]):
        import numpy as np

        key = hashlib.sha256(json.dumps([label, texts]).encode()).hexdigest()[:24]
        path = cache / f"{key}.npy"
        if path.exists():
            return np.load(path, allow_pickle=False)
        vectors = np.asarray(embed(texts), dtype="float32")
        if len(vectors) != len(texts):
            raise ValueError(f"expected {len(texts)} vectors, got {len(vectors)}")
        cache.mkdir(parents=True, exist_ok=True)
        np.save(path, vectors)
        return vectors
    return run


def rank_dense(chunks: list[str], queries: list[str], embed_chunks: Embed, embed_queries: Embed,
               depth: int = DEPTH) -> list[list[int]]:
    """Chunk positions per query, best first, from the app's kind of index."""
    from llama_index.core import MockEmbedding, QueryBundle, VectorStoreIndex
    from llama_index.core.schema import TextNode

    nodes = [TextNode(id_=str(i), text=text, embedding=[float(x) for x in vector])
             for i, (text, vector) in enumerate(zip(chunks, embed_chunks(chunks), strict=True))]
    # Every vector is supplied, so the mock model is never called. It stops
    # LlamaIndex from setting up its default, which is OpenAI.
    index = VectorStoreIndex(nodes, embed_model=MockEmbedding(embed_dim=len(nodes[0].embedding)))
    retriever = index.as_retriever(similarity_top_k=depth)
    return [
        [int(hit.node.node_id) for hit in
         retriever.retrieve(QueryBundle(query, embedding=[float(x) for x in vector]))]
        for query, vector in zip(queries, embed_queries(queries), strict=True)
    ]


def fuse(rankings: Sequence[list[int]], k: int = RRF_K) -> list[int]:
    """Reciprocal rank fusion (Cormack et al., SIGIR 2009): sum of 1 / (k + rank)."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1 / (k + rank)
    return sorted(scores, key=lambda item: (-scores[item], item))


def recall(ranked: list[str], relevant: set[str], k: int) -> float:
    """Fraction of the relevant documents with a chunk in the top ``k`` chunks."""
    return len(set(ranked[:k]) & relevant) / len(relevant)


def ndcg(ranked: list[str], relevant: set[str], k: int = 10) -> float:
    """nDCG@k over documents, each at the rank of its best chunk, as BEIR reports it."""
    documents = list(dict.fromkeys(ranked))[:k]
    gain = sum(1 / math.log2(rank + 1) for rank, d in enumerate(documents, start=1) if d in relevant)
    return gain / sum(1 / math.log2(rank + 1) for rank in range(1, min(k, len(relevant)) + 1))


def paired_interval(a: list[float], b: list[float], resamples: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean of ``a - b`` and its 95% percentile bootstrap interval over queries.

    Pairing matters: both rankers get the same queries, and some are harder.
    """
    diffs = [x - y for x, y in zip(a, b, strict=True)]
    rng, n = random.Random(seed), len(diffs)
    means = sorted(math.fsum(rng.choices(diffs, k=n)) / n for _ in range(resamples))
    return mean(diffs), means[int(0.025 * resamples)], means[math.ceil(0.975 * resamples) - 1]


def report(rankings: dict[str, list[list[str]]], relevant: list[set[str]], baseline: str) -> str:
    """Two markdown tables: each ranker's scores, then the differences that matter."""
    scores = {name: {k: [recall(r, rel, k) for r, rel in zip(ranked, relevant, strict=True)] for k in KS}
              for name, ranked in rankings.items()}
    lines = ["| ranker | " + " | ".join(f"recall@{k}" for k in KS) + " | nDCG@10 |",
             "|---" * (len(KS) + 2) + "|"]
    for name, ranked in rankings.items():
        cells = [mean(scores[name][k]) for k in KS]
        cells.append(mean(ndcg(r, rel) for r, rel in zip(ranked, relevant, strict=True)))
        lines.append(f"| {name} | " + " | ".join(f"{c:.3f}" for c in cells) + " |")

    lines += ["", "| recall difference | mean | 95% interval |", "|---|---|---|"]
    pairs = [(f"{baseline}: k={b} minus k={a}", scores[baseline][b], scores[baseline][a])
             for a, b in zip(KS, KS[1:])]
    pairs += [(f"{name} minus {baseline}, k={k}", scores[name][k], scores[baseline][k])
              for name in rankings if name != baseline for k in KS]
    for label, a, b in pairs:
        diff, low, high = paired_interval(a, b)
        lines.append(f"| {label} | {diff:+.3f} | [{low:+.3f}, {high:+.3f}] |")
    return "\n".join(lines)


def fastembed_model(name: str) -> tuple[Embed, Embed]:  # pragma: no cover - downloads a model
    try:
        from fastembed import TextEmbedding
    except ImportError:
        raise SystemExit("Local embeddings need an extra package: pip install fastembed") from None
    model = TextEmbedding(name)

    def embed_chunks(texts: list[str]):
        # Texts in a batch are padded to the longest, so batch similar lengths.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        vectors = dict(zip(order, model.embed([texts[i] for i in order], batch_size=16), strict=True))
        return [vectors[i] for i in range(len(texts))]

    return embed_chunks, lambda texts: list(model.query_embed(texts))


def openai_model(name: str) -> tuple[Embed, Embed]:  # pragma: no cover - paid
    from llama_index.embeddings.openai import OpenAIEmbedding

    from app.config import OPENAI_API_KEY

    model = OpenAIEmbedding(model=name, api_key=OPENAI_API_KEY)
    return model.get_text_embedding_batch, lambda texts: [model.get_query_embedding(t) for t in texts]


def main(argv: list[str] | None = None) -> str:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    backend = ap.add_mutually_exclusive_group()
    backend.add_argument("--fastembed", metavar="MODEL", help="local embedding model (free)")
    backend.add_argument("--openai", metavar="MODEL", help="OpenAI embedding model (paid)")
    ap.add_argument("--download", action="store_true", help="fetch SciFact (2.8 MB) if it is not cached")
    ap.add_argument("--cache", type=Path, default=CACHE)
    args = ap.parse_args(argv)

    if not (args.fastembed or args.openai):
        out = ("Plan: embed 5,183 abstracts and 300 claims, then compare BM25, dense and hybrid search.\n"
               "Nothing was sent. Choose --fastembed MODEL (free, local) or --openai MODEL (paid).")
        print(out)
        return out

    docs, queries, relevant = load_dataset(fetch_archive(args.cache, args.download))
    chunks = split(docs)
    texts, questions = [text for _, text in chunks], list(queries.values())
    name = args.fastembed or args.openai
    embed_chunks, embed_queries = fastembed_model(name) if args.fastembed else openai_model(name)

    bm25 = BM25Retriever(texts)
    lexical = [[i for i, _ in bm25.rank(q, DEPTH)] for q in questions]
    dense = rank_dense(texts, questions, cached(embed_chunks, f"{name} chunks", args.cache),
                       cached(embed_queries, f"{name} queries", args.cache))
    hybrid = [fuse(pair) for pair in zip(lexical, dense, strict=True)]

    def documents(rankings: list[list[int]]) -> list[list[str]]:
        return [[chunks[i][0] for i in ranking] for ranking in rankings]

    out = (f"SciFact test: {len(docs)} documents, {len(chunks)} chunks, {len(questions)} queries, {name}\n\n"
           + report({"BM25": documents(lexical), "dense": documents(dense), "hybrid": documents(hybrid)},
                    list(relevant.values()), baseline="dense"))
    print(out)
    return out


if __name__ == "__main__":
    main()
