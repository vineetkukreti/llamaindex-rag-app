"""Does sending more context to the LLM fix answers or break them?

    python -m evals.context_size                      # or: make context (plan only, no LLM)
    python -m evals.context_size --ollama MODEL --out answers.jsonl       # free, local
    python -m evals.context_size --openai gpt-4o-mini --out answers.jsonl # paid
    python -m evals.context_size --rescore answers.jsonl                  # no LLM calls

Every answerable golden question is asked with the app's prompt under each
condition, and compared with the app's default of 3 chunks:

- ``k=N``: the N best chunks (BM25). More chunks can add missing evidence, and
  also add passages that do not help.
- ``k=3 + filler to ~N tokens``: the same 3 chunks, followed by unrelated
  passages. The evidence does not change, so only the length can matter.
- ``k=3 again``: a control. Answers that change here are noise.

The average hides what happens to single questions, so the table also counts
the answers that were fixed and broken relative to the default.

Answers are saved to ``--out`` as they arrive. Running the same command again
asks only the questions that are missing, so a stopped run is not paid for twice.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

from app.prompts import PROMPT_VERSION, QA_MESSAGES
from evals.grounding import Messages, is_refusal, ollama_complete, openai_complete, render
from evals.metrics import answer_correct, mcnemar_p, recall_at_k
from evals.retriever import BM25Retriever, chunk_text, load_corpus
from evals.run_bench import HERE, load_golden

BASELINE = "k=3"
CONTROL = "k=3 again"
KS = (1, 5, 8)  # the corpus has 8 chunks
# About what the app sends for top_k 1, 5 and 20 with LlamaIndex's 1024-token chunks.
FILLER_TOKENS = (1_000, 5_000, 20_000)
CHARS_PER_TOKEN = 4  # rough, for English

_PLACES = ("Harlow", "Pendrick", "Osmere", "Calder", "Winsford", "Tarrow", "Lindell", "Brackley")
_THINGS = ("lanterns", "rowing boats", "wool blankets", "clay tiles", "apple trees", "brass bells", "maps", "bicycles")
_SITES = ("harbour", "museum", "orchard", "railway yard", "library", "market hall", "lighthouse", "bakery")
_MONTHS = ("January", "March", "April", "June", "August", "October", "November")
_TEMPLATES = (
    "The {place} {site} recorded {n} {thing} in {month}.",
    "Visitors to the {place} {site} asked mostly about the {thing}.",
    "In {month}, heavy rain closed the {site} at {place} for {d} days.",
    "The keeper of the {place} {site} repaired {d} {thing} before the winter.",
    "A new roof for the {site} was paid for by selling {n} {thing}.",
    "Nobody in {place} remembers who first brought the {thing} to the {site}.",
)


def filler_passage(rng: random.Random, chars: int = 400) -> str:
    """An invented passage about places that do not exist."""
    sentences: list[str] = []
    while sum(map(len, sentences)) + len(sentences) < chars:
        sentences.append(rng.choice(_TEMPLATES).format(
            place=rng.choice(_PLACES), site=rng.choice(_SITES), thing=rng.choice(_THINGS),
            month=rng.choice(_MONTHS), n=rng.randint(100, 999), d=rng.randint(2, 9)))
    return " ".join(sentences)


def pad(context: str, tokens: int, rng: random.Random) -> str:
    """Add filler passages after ``context`` until it is about ``tokens`` long."""
    parts, size = [context], len(context)
    while size < tokens * CHARS_PER_TOKEN:
        parts.append(filler_passage(rng))
        size += len(parts[-1]) + 2
    return "\n\n".join(parts)


def build_cases(size: int = 400, overlap: int = 60) -> list[dict]:
    """One case per answerable question and condition, baseline first.

    Grouped by question, because servers can reuse the start of the last prompt.
    """
    chunks = [c for _, text in load_corpus(HERE / "corpus") for c in chunk_text(text, size, overlap)]
    retriever = BM25Retriever(chunks)
    golden = [item for item in load_golden(HERE / "golden.jsonl") if item["evidence"]]

    def case(condition: str, item: dict, k: int, tokens: int = 0) -> dict:
        hits = [c for c, _ in retriever.retrieve(item["question"], k)]
        # Seeded per question, so a longer context extends the shorter one.
        context = pad("\n\n".join(hits), tokens, random.Random(item["id"]))
        return {"condition": condition, "id": item["id"], "question": item["question"], "context": context,
                "recall": recall_at_k(hits, item["evidence"], k)}

    plan = [(BASELINE, 3, 0), (CONTROL, 3, 0)] + [(f"k={k}", k, 0) for k in KS]
    plan += [(f"k=3 + filler to ~{n} tokens", 3, n) for n in FILLER_TOKENS]
    return [case(name, item, k, tokens) for item in golden for name, k, tokens in plan]


def score(row: dict, required: dict[str, list[list[str]]]) -> dict:
    """Add ``correct`` to a row. A refusal is never correct."""
    answer = row["answer"]
    return {**row, "correct": not is_refusal(answer) and answer_correct(answer, required[row["id"]])}


def _key(row: dict) -> tuple:
    return tuple(row[k] for k in ("model", "max_tokens", "prompt_sha", "condition", "id"))


def run(complete: Callable[[Messages], str], cases: list[dict], model: str, max_tokens: int | None,
        saved: Iterable[dict] = ()) -> Iterator[tuple[dict, bool]]:
    """Yield ``(row, is_new)`` per case, calling the LLM only if no saved row fits.

    A saved row fits if the model, output limit and exact prompt are the same.
    One call at a time: batching can change a local model's answers.
    """
    done = {_key(r): r for r in saved}
    for case in cases:
        messages = render(QA_MESSAGES, case)
        row = {"model": model, "max_tokens": max_tokens, "prompt": PROMPT_VERSION,
               "prompt_sha": hashlib.sha256(json.dumps(messages).encode()).hexdigest()[:16],
               "condition": case["condition"], "id": case["id"], "question": case["question"],
               "recall": case["recall"], "context_chars": len(case["context"])}
        if old := done.get(_key(row)):
            yield old, False
        else:
            yield {**row, "answer": complete(messages).strip()}, True


def summarize(rows: list[dict]) -> list[dict]:
    """One entry per condition, in the order they were run."""
    groups: dict[str, dict[str, dict]] = {}
    for r in rows:
        groups.setdefault(r["condition"], {})[r["id"]] = r
    base = groups.get(BASELINE, {})
    out = []
    for name, by_id in groups.items():
        if by_id.keys() != base.keys():
            raise ValueError(f"incomplete run: {name!r} and {BASELINE!r} cover different questions")
        fixed = sorted(i for i, r in by_id.items() if r["correct"] and not base[i]["correct"])
        broke = sorted(i for i, r in by_id.items() if not r["correct"] and base[i]["correct"])
        n = len(by_id)
        out.append({"condition": name, "n": n,
                    "tokens": round(sum(r["context_chars"] for r in by_id.values()) / n / CHARS_PER_TOKEN),
                    "recall": sum(r["recall"] for r in by_id.values()) / n,
                    "correct": sum(r["correct"] for r in by_id.values()),
                    "empty": sum(not r["answer"] for r in by_id.values()),
                    "fixed": fixed, "broke": broke, "p": mcnemar_p(len(fixed), len(broke))})
    return out


def table(model: str, summary: list[dict]) -> str:
    lines = ["| model | context | ~tokens | recall | correct | empty | fixed | broke | p |",
             "|---|---|---|---|---|---|---|---|---|"]
    for s in summary:
        change = ("– | – | –" if s["condition"] == BASELINE
                  else f"{len(s['fixed'])} | {len(s['broke'])} | {s['p']:.2f}")
        lines.append(f"| {model} | {s['condition']} | {s['tokens']} | {s['recall']:.3f} | "
                     f"{s['correct']}/{s['n']} | {s['empty']} | {change} |")
    return "\n".join(lines)


def load_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def main(argv: list[str] | None = None) -> str:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = ap.add_mutually_exclusive_group()
    source.add_argument("--ollama", metavar="MODEL", help="local Ollama model (free)")
    source.add_argument("--openai", metavar="MODEL", help="OpenAI model (paid)")
    source.add_argument("--rescore", type=Path, metavar="FILE", help="score answers saved with --out; no LLM calls")
    ap.add_argument("--out", type=Path, help="save every answer to this JSONL file, and reuse those already in it")
    ap.add_argument("--max-tokens", type=int, default=2048,
                    help="Ollama output limit per answer, including any hidden reasoning")
    ap.add_argument("--num-ctx", type=int, default=32_768, help="Ollama context window in tokens")
    args = ap.parse_args(argv)
    model = args.ollama or args.openai
    if model and not args.out:
        ap.error("--out FILE is required, so that no answer has to be generated twice")

    required = {i["id"]: i["answer"] for i in load_golden(HERE / "golden.jsonl") if i["evidence"]}
    if args.rescore:
        saved = load_rows(args.rescore)
        if len(models := {r["model"] for r in saved}) != 1:
            ap.error(f"expected answers from one model, found {sorted(models)}")
        out = table(models.pop(), summarize([score(r, required) for r in saved]))
        print(out)
        return out

    cases = build_cases()
    if not model:
        tokens = sum(len(c["context"]) for c in cases) // CHARS_PER_TOKEN
        names = list(dict.fromkeys(c["condition"] for c in cases))
        out = (f"{len(cases)} LLM calls: {len(required)} questions x {len(names)} conditions ({', '.join(names)}), "
               f"about {tokens:,} context tokens in total.\n"
               "Nothing was sent. Pass --ollama MODEL (free, local) or --openai MODEL (paid) to run it.")
        print(out)
        return out

    complete = (ollama_complete(args.ollama, args.max_tokens, args.num_ctx) if args.ollama
                else openai_complete(args.openai))
    saved = load_rows(args.out) if args.out.exists() else []
    max_tokens = args.max_tokens if args.ollama else None
    rows = []
    with open(args.out, "a", encoding="utf-8") as out_file:
        for row, is_new in run(complete, cases, model, max_tokens, saved):
            rows.append(score(row, required))
            if is_new:
                print(json.dumps(row, ensure_ascii=False), file=out_file, flush=True)
    out = table(model, summarize(rows))
    print(out)
    return out


if __name__ == "__main__":
    main()
