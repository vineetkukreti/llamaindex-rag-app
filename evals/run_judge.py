"""Report how well faithfulness judges agree with labelled answers.

    python -m evals.run_judge                 # or: make judge   (offline lexical judge)
    python -m evals.run_judge --ollama MODEL  # also a local model; free, needs Ollama running
    python -m evals.run_judge --llm           # also gpt-4o-mini; 50 paid calls, needs OPENAI_API_KEY
    python -m evals.run_judge --swapped       # include the synthetic swap challenge

Label sets, never pooled:

- ``judge_labels.jsonl``: 30 hand-labelled answers over the eval corpus, 18
  faithful / 12 unfaithful. Most of the faithful ones copy the passage. Accuracy
  and kappa come from this set only.
- ``judge_hard.jsonl``: 20 answers, half reworded and half with one unsupported
  claim added. The labels were drafted by an AI and nobody has reviewed them, so
  only counts per kind are reported.
- ``judge_swapped.jsonl``: optional synthetic challenge of role and value
  swaps with equivalent reorderings as controls. Reported by kind only.

Kinds describe how an answer relates to its passage, not how a judge did on it:
faithful answers are ``copied`` (its words, possibly cut, reordered or inflected),
``reworded`` or a ``table lookup``. Unfaithful ones have a ``wrong detail`` (a name
or number swapped or added), a ``contradiction``, or are ``half-supported`` (a
supported claim plus one the passage does not make).
"""
from __future__ import annotations

import argparse
from pathlib import Path

from evals.grounding import ollama_complete
from evals.judge import LexicalJudge, LLMJudge, agreement_report
from evals.number_check import NumberJudge, check_numbers
from evals.run_bench import load_golden

HERE = Path(__file__).parent
THRESHOLDS = [0.6, 0.8, 1.0]


class CachedJudge:
    """Ask once per answer, so a second table costs no extra LLM calls."""

    def __init__(self, inner):
        self.inner, self.verdicts = inner, {}

    def judge(self, answer: str, context: str) -> bool:
        key = (answer, context)
        if key not in self.verdicts:
            self.verdicts[key] = self.inner.judge(answer, context)
        return self.verdicts[key]


def _label(item: dict) -> bool:
    """Only labels made by a person are called ``human_faithful``."""
    return bool(item["human_faithful"] if "human_faithful" in item else item["faithful"])


def kind_report(items: list[dict], judge) -> dict[tuple[bool, str], tuple[int, int]]:
    """(label, kind) -> (answers judged correctly, answers), faithful kinds first."""
    out: dict = {}
    for i in sorted(items, key=_label, reverse=True):
        key = (_label(i), i.get("kind", "unspecified"))
        right, n = out.get(key, (0, 0))
        out[key] = (right + (judge.judge(i["answer"], i["context"]) == key[0]), n + 1)
    return out


def _row(name: str, r: dict) -> str:
    return f"| {name} | {r['n']} | {r['accuracy']:.3f} | {r['kappa']:.3f} | {r['tp']} | {r['fn']} | {r['fp']} |"


def _kind_table(label_sets: dict[str, list[dict]], judges: dict) -> list[str]:
    lines = [f"| labels | the answer is | kind | {' | '.join(judges)} |", "|---|---|---|" + "---|" * len(judges)]
    for set_name, items in label_sets.items():
        reports = [kind_report(items, j) for j in judges.values()]
        for faithful, kind in reports[0]:
            cells = " | ".join("{}/{}".format(*r[faithful, kind]) for r in reports)
            lines.append(f"| {set_name} | {'faithful' if faithful else 'unfaithful'} | {kind} | {cells} |")
    return lines


def _number_lines(items: list[dict]) -> list[str]:
    """The numbers behind each ``numbers only`` verdict, so a person can check them."""
    lines = []
    for i in items:
        found = check_numbers(i["answer"], i["context"])
        for what, numbers in (("not in the passage", found.missing), ("can't check", found.unchecked)):
            if numbers:
                lines.append(f"- {i['id']} ({'faithful' if _label(i) else 'unfaithful'}): {what}: {', '.join(numbers)}")
    return lines


def main(argv: list[str] | None = None) -> str:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, default=HERE / "judge_labels.jsonl")
    ap.add_argument("--hard", type=Path, default=HERE / "judge_hard.jsonl", help="reported by kind only")
    ap.add_argument("--swapped", action="store_true", help="include 56 synthetic swap cases (56 extra calls per model)")
    ap.add_argument("--ollama", metavar="MODEL", help="also score a local Ollama model (free)")
    ap.add_argument("--llm", action="store_true", help="also score the OpenAI LLM judge (paid)")
    args = ap.parse_args(argv)
    items = load_golden(args.labels)
    judges = {f"lexical@{t}": LexicalJudge(t) for t in THRESHOLDS}
    judges["numbers only"] = NumberJudge()
    if args.ollama:
        chat = ollama_complete(args.ollama)
        judges[args.ollama] = CachedJudge(LLMJudge(lambda p: chat([("user", p)])))
    if args.llm:  # pragma: no cover - network
        from llama_index.llms.openai import OpenAI

        llm = OpenAI(model="gpt-4o-mini", temperature=0)
        judges["llm:gpt-4o-mini"] = CachedJudge(LLMJudge(lambda p: llm.complete(p).text))
    lines = ["| judge | n | accuracy | kappa | caught | missed | false flag |", "|---|---|---|---|---|---|---|"]
    lines += [_row(name, agreement_report(items, j)) for name, j in judges.items()]
    lines += ["", "Judged correctly, by kind of answer:", ""]
    hard = load_golden(args.hard)
    label_sets = {"main": items, "hard": hard}
    if args.swapped:
        label_sets["swapped"] = load_golden(HERE / "judge_swapped.jsonl")
    lines += _kind_table(label_sets, judges)
    lines += ["", "Numbers in the answers that the passage does not contain:", "", *_number_lines(items + hard)]
    out = "\n".join(lines)
    print(out)
    return out


if __name__ == "__main__":
    main()
