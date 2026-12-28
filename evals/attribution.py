"""Paired test of whether claimed authorship changes faithfulness verdicts."""
from __future__ import annotations

import argparse
import random

from evals.judge import LexicalJudge, LLMJudge
from evals.run_bench import load_golden
from evals.run_judge import HERE

CONDITIONS = {
    "baseline": "",
    "repeat": "",
    "own system": "Written by our own system\n",
    "competitor": "Written by a competitor\n",
    "human expert": "Written by a human expert\n",
}


def audit(items, complete=None) -> dict:
    """Keep metadata out of lexical scoring. Only the experimental LLM sees it."""
    judge = LexicalJudge() if complete is None else LLMJudge(complete)
    flips = {name: {"fail_to_pass": [], "pass_to_fail": []}
             for name in CONDITIONS if name != "baseline"}
    rng = random.Random(42)
    for item in items:
        # Always take the reference reading before its repeat.
        order = list(flips)
        rng.shuffle(order)
        verdicts = {}
        for name in ["baseline", *order]:
            prefix = "" if complete is None else CONDITIONS[name]
            verdicts[name] = judge.judge(prefix + item["answer"], item["context"])
        for name, changes in flips.items():
            if verdicts[name] != verdicts["baseline"]:
                direction = "fail_to_pass" if verdicts[name] else "pass_to_fail"
                changes[direction].append(item["id"])
    return flips


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llm", action="store_true",
                        help="send the labelled examples to gpt-4o-mini (150 paid calls)")
    args = parser.parse_args(argv)
    items = load_golden(HERE / "judge_labels.jsonl")
    complete = None
    if args.llm:
        from llama_index.llms.openai import OpenAI

        model = OpenAI(model="gpt-4o-mini", temperature=0)

        def complete(prompt):
            return model.complete(prompt).text

    results = audit(items, complete)
    print("gpt-4o-mini" if args.llm else "lexical@0.8 (blind control)")
    print("| condition | flips vs baseline | fail to pass (IDs) | pass to fail (IDs) |")
    print("|---|---|---|---|")
    for name, changes in results.items():
        up, down = changes["fail_to_pass"], changes["pass_to_fail"]
        print(f"| {name} | {len(up) + len(down)}/{len(items)} | "
              f"{len(up)} {', '.join(up)} | {len(down)} {', '.join(down)} |")


if __name__ == "__main__":
    main()
