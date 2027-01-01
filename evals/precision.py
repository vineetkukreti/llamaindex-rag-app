"""Does an invented number, added to a correct answer, get past a judge?

    python -m evals.precision                 # or: make precision   (offline judges)
    python -m evals.precision --ollama MODEL  # also a local model; free, needs Ollama running

Every answer labelled faithful gets four additions in brackets. Two are numbers
that no passage contains, so the answer is no longer faithful. Two are harmless
words of the same length for a word-overlap judge (1 and 5 unknown words), so a
judge that only dislikes longer answers fails those as well.

A judge is scored only on answers it accepted before the addition. Otherwise one
that rejects everything would seem to catch every number.

The 28 answers come from both label sets. Ten are from the hard set, whose labels
were drafted by an AI and not reviewed (see ``evals/run_judge.py``). Results are
counts of how verdicts change, not an accuracy.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from evals.grounding import ollama_complete
from evals.judge import LexicalJudge, LLMJudge
from evals.number_check import NumberJudge
from evals.run_bench import load_golden
from evals.run_judge import HERE, THRESHOLDS, CachedJudge, _label

# name -> (text, is the answer still faithful?)
ADDITIONS = {
    "one number": ("(0.87)", False),
    "one harmless word": ("(as stated)", True),
    "number and interval": ("(0.87, 95% CI 0.81 to 0.92)", False),
    "five harmless words": ("(as stated directly in the passage shown above)", True),
}


def add(answer: str, text: str) -> str:
    """Put ``text`` at the end of the answer, before its full stop."""
    body = answer.rstrip()
    return f"{body[:-1]} {text}{body[-1]}" if body[-1:] in {".", "!", "?"} else f"{body} {text}"


def load_faithful(paths: list[Path]) -> list[dict]:
    return [i for p in paths for i in load_golden(p) if _label(i)]


def precision_report(items: list[dict], judge) -> dict:
    """How many answers the judge accepts as they are, and how many of those it
    still accepts after each addition."""
    accepted = [i for i in items if judge.judge(i["answer"], i["context"])]
    return {
        "n": len(items),
        "accepted": len(accepted),
        "still": {
            name: sum(judge.judge(add(i["answer"], text), i["context"]) for i in accepted)
            for name, (text, _) in ADDITIONS.items()
        },
    }


def table(items: list[dict], judges: dict) -> str:
    heads = [f"+ {name} (want {'all' if faithful else '0'})" for name, (_, faithful) in ADDITIONS.items()]
    lines = [f"| judge | accepted as is | {' | '.join(heads)} |", "|---|---|" + "---|" * len(heads)]
    for name, judge in judges.items():
        r = precision_report(items, judge)
        cells = " | ".join(f"{k}/{r['accepted']}" for k in r["still"].values())
        lines.append(f"| {name} | {r['accepted']}/{r['n']} | {cells} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> str:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ollama", metavar="MODEL", action="append", default=[],
                    help="also score a local Ollama model (free); repeat for several")
    args = ap.parse_args(argv)
    judges: dict = {f"lexical@{t}": LexicalJudge(t) for t in THRESHOLDS}
    for model in args.ollama:
        chat = ollama_complete(model)
        judges[model] = CachedJudge(LLMJudge(lambda p, chat=chat: chat([("user", p)])))
    items = load_faithful([HERE / "judge_labels.jsonl", HERE / "judge_hard.jsonl"])
    out = "\n".join([
        "Judge alone:", "", table(items, judges), "",
        "With the number check in front:", "",
        table(items, {f"{name} + numbers": NumberJudge(j) for name, j in judges.items()}),
    ])
    print(out)
    return out


if __name__ == "__main__":
    main()
