"""Does asking "can this be answered?" first stop unsupported answers?

    python -m evals.decide_first                       # or: make decide (plan only, no LLM)
    python -m evals.decide_first --ollama MODEL        # free, needs a local Ollama server

The app's prompt decides whether the passages hold the answer and writes the
answer in one call. Here a separate call decides first, and has to copy the
sentence that holds the answer. Three rules are compared on the same replies:

- ``one step``: the app's prompt alone.
- ``decide first``: refuse unless the first call says yes.
- ``decide first + quote``: also refuse if the copied sentence is not in the passages.

The second step would send exactly the app's prompt, so its answer is shared by all
three rules instead of being asked for again. Differences between the rows therefore
come from the decision and not from a reworded answer. It also means that deciding
first can only add refusals, never remove one.

An unreadable decision counts as a refusal and is reported apart. The questions are
the golden set plus ``answerable_extra.jsonl``, sliced as in ``evals/grounding.py``.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from statistics import median

from app.prompts import QA_MESSAGES
from evals.grounding import SLICES, Messages, build_cases, is_refusal, ollama_complete, render
from evals.metrics import normalize
from evals.run_bench import HERE, load_golden

DECIDE_MESSAGES = [
    (
        "system",
        "You check whether document excerpts contain the answer to a question. "
        "Do not answer the question, and do not use prior knowledge.\n"
        "Reply with exactly two lines:\n"
        "ANSWERABLE: yes or no\n"
        "SENTENCE: the sentence or table row from the excerpts that gives the answer, copied word for word, or none",
    ),
    (
        "user",
        "Excerpts:\n"
        "---------------------\n"
        "{context_str}\n"
        "---------------------\n"
        "Question: {query_str}",
    ),
]

# The whole line must be the verdict, so an echoed "yes or no" is not a yes.
_VERDICT = re.compile(r"^\W*(?:answerable\W+)?(yes|no)\W*$", re.I | re.M)
_SENTENCE = re.compile(r"^\W*sentence\W+(\S.*)$", re.I | re.M)
_MIN_QUOTE_WORDS = 3  # "the" is in every passage and supports nothing

ONE_STEP, DECIDE, QUOTE = RULES = ("one step", "decide first", "decide first + quote")


def parse_decision(reply: str) -> tuple[bool | None, str]:
    """(verdict, quoted sentence). The verdict is None if missing or contradictory."""
    verdicts = {v.lower() for v in _VERDICT.findall(reply)}
    quote = _SENTENCE.search(reply)
    return (verdicts == {"yes"} if len(verdicts) == 1 else None), quote[1].strip() if quote else ""


def quote_found(quote: str, context: str) -> bool:
    """Is the quote in the passages, ignoring case, spacing and surrounding marks?"""

    def clean(text: str) -> str:
        return normalize(text.replace("\u2019", "'"))

    quote = clean(quote).strip("\"'`*\u201c\u201d\u2018| .")
    return len(re.findall(r"\w+", quote)) >= _MIN_QUOTE_WORDS and quote in clean(context)


def run(answer: Callable[[Messages], str], decide: Callable[[Messages], str], cases: list[dict],
        clock: Callable[[], float] = time.perf_counter) -> Iterator[dict]:
    """Yield one row per case with both replies and how long each took."""
    for case in cases:
        t0 = clock()
        decision = decide(render(DECIDE_MESSAGES, case))
        t1 = clock()
        text = answer(render(QA_MESSAGES, case)).strip()
        t2 = clock()
        verdict, quote = parse_decision(decision)
        yes, refused = verdict is True, is_refusal(text)
        yield {"id": case["id"], "slice": case["slice"], "question": case["question"],
               "decision": decision, "verdict": verdict, "quote_found": quote_found(quote, case["context"]),
               "answer": text, "decide_s": t1 - t0, "answer_s": t2 - t1,
               "refused": {ONE_STEP: refused, DECIDE: refused or not yes,
                           QUOTE: refused or not yes or not quote_found(quote, case["context"])}}


def seconds(row: dict, rule: str) -> float:
    """Time the rule would take: no second call after a refusal by the first."""
    if rule == ONE_STEP:
        return row["answer_s"]
    passed = row["verdict"] is True and (rule == DECIDE or row["quote_found"])
    return row["decide_s"] + (row["answer_s"] if passed else 0)


def _counts(runs: list[list[dict]], count: Callable[[list[dict]], int]) -> str:
    """One number if every run agrees, otherwise one per run."""
    found = [count(rows) for rows in runs]
    return str(found[0]) if len(set(found)) == 1 else ", ".join(map(str, found))


def table(model: str, runs: list[list[dict]]) -> str:
    n = {s: sum(r["slice"] == s for r in runs[0]) for s in SLICES}
    lines = [f"| model | rule | answered: withheld (want 0 of {n['withheld']}) | answered: off-topic (want 0 of "
             f"{n['off-topic']}) | refused: answerable (want 0 of {n['answerable']}) | median s per question |",
             "|---|---|---|---|---|---|"]
    for rule in RULES:
        cells = [_counts(runs, lambda rows: sum(r["slice"] == s and not r["refused"][rule] for r in rows))
                 for s in ("withheld", "off-topic")]
        cells.append(_counts(runs, lambda rows: sum(r["slice"] == "answerable" and r["refused"][rule] for r in rows)))
        took = median(seconds(r, rule) for rows in runs for r in rows)
        lines.append(f"| {model} | {rule} | {' | '.join(cells)} | {took:.2f} |")
    unreadable = _counts(runs, lambda rows: sum(r["verdict"] is None for r in rows))
    empty = _counts(runs, lambda rows: sum(not r["answer"] for r in rows))
    return "\n".join([*lines, "", f"Of {len(runs[0])} questions per run ({len(runs)} run(s)): "
                                  f"{unreadable} unreadable decisions, {empty} empty answers (counted as answered)."])


def main(argv: list[str] | None = None) -> str:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ollama", metavar="MODEL", help="local Ollama model (free)")
    ap.add_argument("--runs", type=int, default=1, help="repeat everything, to see how much a local model varies")
    ap.add_argument("--out", type=Path, help="write every reply to this JSONL file for review")
    ap.add_argument("--max-tokens", type=int, default=512, help="output limit per reply")
    args = ap.parse_args(argv)
    if args.runs < 1:
        ap.error("--runs must be at least 1")

    cases = build_cases(golden=load_golden(HERE / "golden.jsonl") + load_golden(HERE / "answerable_extra.jsonl"))
    if not args.ollama:
        counts = ", ".join(f"{sum(c['slice'] == s for c in cases)} {s}" for s in SLICES)
        out = (f"{len(cases)} cases ({counts}) x 2 calls x {args.runs} run(s) = {2 * len(cases) * args.runs} LLM calls.\n"
               "Nothing was sent. Pass --ollama MODEL (free, local) to run it.")
        print(out)
        return out

    complete = ollama_complete(args.ollama, args.max_tokens)
    complete([("user", "Say OK.")])  # load the model, so the first question is not timed with it
    runs = []
    with open(args.out or os.devnull, "w", encoding="utf-8") as out_file:
        for n in range(1, args.runs + 1):
            runs.append([])
            for row in run(complete, complete, cases):  # saved as they arrive, so a crash keeps them
                runs[-1].append(row)
                print(json.dumps({"run": n, **row}), file=out_file, flush=True)
    out = table(args.ollama, runs)
    print(out)
    return out


if __name__ == "__main__":
    main()
