"""Report faithfulness-judge agreement with hand labels (Cohen's kappa).

    python -m evals.run_judge             # or: make judge   (offline lexical judge)
    python -m evals.run_judge --llm       # gpt-4o-mini judge; needs OPENAI_API_KEY, costs money

Labels in ``judge_labels.jsonl`` are hand-written by the author over the eval
corpus: 30 answers, 18 faithful / 12 unfaithful (numbers, swapped entities,
negations, table lookups).
"""
from __future__ import annotations

import argparse
from pathlib import Path

from evals.judge import LexicalJudge, LLMJudge, agreement_report
from evals.run_bench import load_golden

HERE = Path(__file__).parent
THRESHOLDS = [0.6, 0.8, 1.0]


def _row(name: str, r: dict) -> str:
    return f"| {name} | {r['n']} | {r['accuracy']:.3f} | {r['kappa']:.3f} | [{r['kappa_ci'][0]:.2f}, {r['kappa_ci'][1]:.2f}] | {r['tp']} | {r['fn']} | {r['fp']} |"


def main(argv: list[str] | None = None) -> str:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, default=HERE / "judge_labels.jsonl")
    ap.add_argument("--llm", action="store_true", help="also score the OpenAI LLM judge (paid)")
    args = ap.parse_args(argv)
    items = load_golden(args.labels)
    lines = ["| judge | n | accuracy | kappa | kappa 95% CI | caught | missed | false flag |", "|---|---|---|---|---|---|---|---|"]
    for t in THRESHOLDS:
        lines.append(_row(f"lexical@{t}", agreement_report(items, LexicalJudge(t))))
    if args.llm:  # pragma: no cover - network
        from llama_index.llms.openai import OpenAI

        llm = OpenAI(model="gpt-4o-mini", temperature=0)
        lines.append(_row("llm:gpt-4o-mini", agreement_report(items, LLMJudge(lambda p: llm.complete(p).text))))
    out = "\n".join(lines)
    print(out)
    return out


if __name__ == "__main__":
    main()
