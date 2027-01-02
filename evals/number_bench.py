"""How often is the number check wrong on answers that a model wrote?

    python -m evals.number_bench              # or: make numbers   (offline)

``number_answers.jsonl`` holds 24 answers by translategemma:4b about 12 invented
passages, half reworded and half as a numbered list. Every number in them is
supported by its passage (read by an AI, not reviewed by a person), although other
details may be wrong. Two counts follow:

- **false alarms**: answers with a number reported as missing. Wanted: 0.
- **changed numbers caught**: each number of each answer is changed in turn, by
  raising its first digit by one (9 becomes 1), and should be reported as missing.
  Numbers that a list, a sum or rounding could explain are reported as "can't
  check" instead, so this stays below 100%.
"""
from __future__ import annotations

import re

from evals.number_check import check_numbers
from evals.run_bench import load_golden
from evals.run_judge import HERE

ANSWERS = HERE / "number_answers.jsonl"
_LIST_NUMBER = re.compile(r"^\s*\d+\.\s", re.M)
_ANY_NUMBER = re.compile(r"\d+(?:[.,:-]\d+)*")


def changed_answers(answer: str) -> list[str]:
    """Copies of ``answer`` with one number changed in each."""
    marks = {i for m in _LIST_NUMBER.finditer(answer) for i in range(*m.span())}
    return [
        answer[:m.start()] + str(int(m[0][0]) % 9 + 1) + answer[m.start() + 1:]
        for m in _ANY_NUMBER.finditer(answer) if m.start() not in marks
    ]


def number_report(items: list[dict], check=check_numbers) -> dict:
    changed = [(a, i["context"]) for i in items for a in changed_answers(i["answer"])]
    results = [check(a, c) for a, c in changed]
    return {
        "answers": len(items),
        "false_alarms": [i["id"] for i in items if check(i["answer"], i["context"]).missing],
        "changed": len(changed),
        "caught": sum(bool(r.missing) for r in results),
        "not_caught": [a for (a, _), r in zip(changed, results) if not r.missing],
    }


def main() -> str:
    items = load_golden(ANSWERS)
    lines = ["| answers | false alarms (want 0) | changed numbers caught |", "|---|---|---|"]
    for kind in dict.fromkeys(i["kind"] for i in items):
        r = number_report([i for i in items if i["kind"] == kind])
        lines.append(f"| {kind} | {len(r['false_alarms'])}/{r['answers']} | {r['caught']}/{r['changed']} |")
    out = "\n".join(lines)
    print(out)
    return out


if __name__ == "__main__":
    main()
