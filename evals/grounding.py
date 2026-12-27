"""Ablation: does an explicit "I don't know" rule stop unsupported answers?

    python -m evals.grounding                        # or: make grounding (plan only, no LLM)
    python -m evals.grounding --ollama gemma3:4b     # free, needs a local Ollama server
    python -m evals.grounding --openai gpt-4o-mini   # paid, needs OPENAI_API_KEY

Three prompts answer the same questions over the same retrieved chunks:

- ``no-rule``: context and question only.
- ``llamaindex-default``: LlamaIndex's own chat QA prompt ("not prior
  knowledge", but no instruction for a missing answer).
- the app's prompt (``app/prompts.py``).

Questions come in three slices:

- ``answerable``: the evidence is in the context. A refusal here is a cost.
- ``withheld``: the same questions with every chunk containing the evidence
  removed before retrieval, so the context is on topic but lacks the answer.
- ``off-topic``: the golden set's unanswerable questions.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import urllib.request
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from app.prompts import PROMPT_VERSION, QA_MESSAGES, REFUSAL
from evals.metrics import relevance_flags
from evals.retriever import BM25Retriever, chunk_text, load_corpus
from evals.run_bench import HERE, load_golden

Messages = list[tuple[str, str]]  # (role, text)
SLICES = ("answerable", "withheld", "off-topic")

NO_RULE = [("user", "Context:\n{context_str}\n\nQuestion: {query_str}\nAnswer: ")]

# Verbatim copy of llama_index.core's CHAT_TEXT_QA_PROMPT, so the ablation runs
# without LlamaIndex. tests/test_grounding.py fails if the library changes it.
LLAMAINDEX_DEFAULT = [
    (
        "system",
        "You are an expert Q&A system that is trusted around the world.\n"
        "Always answer the query using the provided context information, "
        "and not prior knowledge.\n"
        "Some rules to follow:\n"
        "1. Never directly reference the given context in your answer.\n"
        "2. Avoid statements like 'Based on the context, ...' or "
        "'The context information ...' or anything along "
        "those lines.",
    ),
    (
        "user",
        "Context information is below.\n"
        "---------------------\n"
        "{context_str}\n"
        "---------------------\n"
        "Given the context information and not prior knowledge, "
        "answer the query.\n"
        "Query: {query_str}\n"
        "Answer: ",
    ),
]

PROMPTS = {
    "no-rule": NO_RULE,
    "llamaindex-default": LLAMAINDEX_DEFAULT,
    PROMPT_VERSION: QA_MESSAGES,
}


def build_cases(size: int = 400, overlap: int = 60, k: int = 3) -> list[dict]:
    """One case per question and slice, with its retrieved context."""
    chunks = [c for _, text in load_corpus(HERE / "corpus") for c in chunk_text(text, size, overlap)]

    def case(item: dict, slice_: str, pool: list[str]) -> dict:
        hits = BM25Retriever(pool).retrieve(item["question"], k)
        return {"id": item["id"], "slice": slice_, "question": item["question"],
                "context": "\n\n".join(c for c, _ in hits)}

    cases = []
    for item in load_golden(HERE / "golden.jsonl"):
        if not item["evidence"]:
            cases.append(case(item, "off-topic", chunks))
            continue
        cases.append(case(item, "answerable", chunks))
        flags = relevance_flags(chunks, item["evidence"])
        cases.append(case(item, "withheld", [c for c, hit in zip(chunks, flags) if not hit]))
    return cases


def render(prompt: Messages, case: dict) -> Messages:
    return [(role, t.format(context_str=case["context"], query_str=case["question"])) for role, t in prompt]


_REFUSAL = re.compile(
    r"\b(?:i (?:do not|don't) (?:know|have)"
    r"|(?:cannot|can't|unable to|not possible to) (?:be )?(?:answer|determine|find|provide)"
    r"|(?:does not|doesn't|do not|don't|did not) "
    r"(?:\w+ ){0,2}(?:contain|mention|specify|state|provide|include|say|give|discuss|address|cover|list|describe)"
    r"|not (?:\w+ )?(?:mentioned|specified|stated|provided|given|included|found|available|discussed|listed|described|contained)"
    r"|no (?:\w+ ){0,2}(?:information|mention|answer|details?)\b)"
)


def is_refusal(answer: str) -> bool:
    """True if the first sentence says the answer is missing.

    A phrase heuristic, because the baseline prompts do not ask for fixed
    wording. An empty answer is not a refusal.
    """
    text = answer.replace("\u2019", "'").replace("*", "").strip().lower()
    return bool(_REFUSAL.search(re.split(r"(?<=[.!?])\s|\n", text, maxsplit=1)[0]))


def run(complete: Callable[[Messages], str], cases: list[dict], workers: int = 1) -> Iterator[dict]:
    """Yield one row per prompt and case, in an order that does not depend on ``workers``."""

    def answer(job: tuple[str, dict]) -> dict:
        name, case = job
        text = complete(render(PROMPTS[name], case)).strip()
        return {"prompt": name, "id": case["id"], "slice": case["slice"], "question": case["question"],
                "refused": is_refusal(text), "exact": text == REFUSAL, "answer": text}

    with ThreadPoolExecutor(workers) as pool:
        yield from pool.map(answer, [(name, case) for name in PROMPTS for case in cases])


def summarize(rows: list[dict]) -> dict[str, dict[str, dict[str, int]]]:
    """prompt -> slice -> counts. Empty answers are counted apart: they are
    neither refusals nor answers, and would otherwise look like no refusal."""
    out: dict = {}
    for name in PROMPTS:
        out[name] = {}
        for s in SLICES:
            hits = [r for r in rows if r["prompt"] == name and r["slice"] == s]
            out[name][s] = {"n": len(hits), "refused": sum(r["refused"] for r in hits),
                            "empty": sum(not r["answer"] for r in hits)}
    return out


def table(model: str, summary: dict) -> str:
    lines = ["| model | prompt | refused: withheld (want all) | refused: off-topic (want all) | "
             "refused: answerable (want 0) | empty answers |",
             "|---|---|---|---|---|---|"]
    for name, by_slice in summary.items():
        cells = " | ".join(f"{by_slice[s]['refused']}/{by_slice[s]['n']}" for s in ("withheld", "off-topic", "answerable"))
        empty, n = (sum(c[key] for c in by_slice.values()) for key in ("empty", "n"))
        lines.append(f"| {model} | {name} | {cells} | {empty}/{n} |")
    return "\n".join(lines)


def ollama_complete(model: str, max_tokens: int = 2048, num_ctx: int | None = None) -> Callable[[Messages], str]:
    """``num_ctx`` is the context window in tokens (default: the server's, often 4096).

    Ollama silently cuts the start off a longer prompt, which here would drop the
    rules or the evidence. ``truncate: False`` makes it return an error instead.
    """
    host = os.getenv("OLLAMA_HOST", "127.0.0.1:11434")
    url = (host if "://" in host else f"http://{host}").rstrip("/") + "/api/chat"

    def complete(messages: Messages) -> str:
        options = {"temperature": 0, "seed": 0, "num_predict": max_tokens}
        if num_ctx:
            options["num_ctx"] = num_ctx
        body = {"model": model, "stream": False, "think": False, "truncate": False, "options": options,
                "messages": [{"role": r, "content": t} for r, t in messages]}
        req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as resp:
            return json.load(resp)["message"]["content"]

    return complete


def openai_complete(model: str) -> Callable[[Messages], str]:  # pragma: no cover - paid
    from llama_index.core.llms import ChatMessage
    from llama_index.llms.openai import OpenAI

    llm = OpenAI(model=model, temperature=0)
    return lambda messages: llm.chat([ChatMessage(role=r, content=t) for r, t in messages]).message.content or ""


def main(argv: list[str] | None = None) -> str:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    backend = ap.add_mutually_exclusive_group()
    backend.add_argument("--ollama", metavar="MODEL", help="local Ollama model (free)")
    backend.add_argument("--openai", metavar="MODEL", help="OpenAI model (paid)")
    ap.add_argument("--out", type=Path, help="write every answer to this JSONL file for review")
    ap.add_argument("--workers", type=int, default=1,
                    help="concurrent LLM calls (faster, but batching can change a local model's answers)")
    ap.add_argument("--max-tokens", type=int, default=2048,
                    help="Ollama output limit per answer, including any hidden reasoning")
    args = ap.parse_args(argv)

    cases = build_cases()
    if not (args.ollama or args.openai):
        counts = ", ".join(f"{sum(c['slice'] == s for c in cases)} {s}" for s in SLICES)
        out = (f"{len(cases)} cases ({counts}) x {len(PROMPTS)} prompts ({', '.join(PROMPTS)}) "
               f"= {len(cases) * len(PROMPTS)} LLM calls.\n"
               "Nothing was sent. Pass --ollama MODEL (free, local) or --openai MODEL (paid) to run it.")
        print(out)
        return out

    complete = ollama_complete(args.ollama, args.max_tokens) if args.ollama else openai_complete(args.openai)
    rows = []
    with open(args.out or os.devnull, "w", encoding="utf-8") as out_file:
        for row in run(complete, cases, args.workers):  # saved as they arrive, so a crash keeps them
            rows.append(row)
            print(json.dumps(row), file=out_file, flush=True)
    out = table(args.ollama or args.openai, summarize(rows))
    print(out)
    return out


if __name__ == "__main__":
    main()
