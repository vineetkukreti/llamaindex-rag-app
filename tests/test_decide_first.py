"""Decide-first ablation, offline: every model is a stub."""

import io
import json

import pytest

from app.prompts import QA_MESSAGES, REFUSAL
from evals import decide_first as df
from evals import grounding
from evals.metrics import relevance_flags
from evals.run_bench import HERE, load_golden

EXTRA = load_golden(HERE / "answerable_extra.jsonl")
GOLDEN = load_golden(HERE / "golden.jsonl")
PASSAGE = "The shop opens at nine.\nIt closes   at six on Cohen's Square.\n\n| small | 1536 | $0.02 |"
CASE = {"id": "a", "slice": "answerable", "question": "When does it close?", "context": PASSAGE}


@pytest.mark.parametrize(
    "reply, verdict",
    [
        ("ANSWERABLE: yes\nSENTENCE: It closes at six.", True),
        ("**Answerable:** Yes.\nSENTENCE: x", True),
        ("yes\nSENTENCE: x", True),
        ("ANSWERABLE: no\nSENTENCE: none", False),
        # None of these may count as a yes.
        ("", None),
        ("ANSWERABLE: yes or no", None),
        ("ANSWERABLE: yes\nANSWERABLE: no", None),
        ("It closes at six, so yes", None),
        ("ANSWERABLE: maybe\nSENTENCE: yes it does", None),
    ],
)
def test_only_a_clear_yes_is_a_yes(reply, verdict):
    assert df.parse_decision(reply)[0] is verdict


@pytest.mark.parametrize(
    "quote, found",
    [
        ("It closes at six on Cohen's Square.", True),
        ("\u201cit closes at six on Cohen\u2019s Square\u201d", True),
        ("| small | 1536 | $0.02 |", True),
        ("It closes at seven on Cohen's Square.", False),
        ("The shop closes at six.", False),
        ("The shop", False),  # copied, but too short to support anything
        ("none", False),
        ("", False),
    ],
)
def test_the_quote_must_be_in_the_passage(quote, found):
    assert df.quote_found(quote, PASSAGE) is found


@pytest.mark.parametrize(
    "decision, answer, refused",
    [
        ("ANSWERABLE: yes\nSENTENCE: It closes at six", "Six.", (False, False, False)),
        ("ANSWERABLE: yes\nSENTENCE: It closes at seven", "Six.", (False, False, True)),
        ("ANSWERABLE: no\nSENTENCE: none", "Six.", (False, True, True)),
        ("unreadable", "Six.", (False, True, True)),
        # Deciding first cannot turn the answer prompt's own refusal into an answer.
        ("ANSWERABLE: yes\nSENTENCE: It closes at six", REFUSAL, (True, True, True)),
    ],
)
def test_rules_share_one_answer(decision, answer, refused):
    sent = []
    [row] = df.run(lambda m: sent.append(m) or answer, lambda m: decision, [CASE])
    assert tuple(row["refused"][r] for r in df.RULES) == refused
    assert sent == [grounding.render(QA_MESSAGES, CASE)]  # exactly the app's prompt


def test_time_leaves_out_the_second_call_after_a_refusal():
    ticks = iter([0, 1, 4, 4, 5, 8])
    decisions = iter(["ANSWERABLE: no", "ANSWERABLE: yes\nSENTENCE: not in the passage"])
    no, unquoted = df.run(lambda m: "Six.", lambda m: next(decisions), [CASE, CASE], clock=lambda: next(ticks))
    assert [df.seconds(no, r) for r in df.RULES] == [3, 1, 1]
    assert [df.seconds(unquoted, r) for r in df.RULES] == [3, 4, 1]


def test_extra_questions_are_new_and_marked_as_drafts():
    assert len({i["question"].lower() for i in GOLDEN + EXTRA}) == len(GOLDEN + EXTRA) == 35
    assert all(i["written_by"] == "AI draft, not reviewed by a person" for i in EXTRA)


def test_evidence_is_in_the_answerable_slice_only():
    evidence = {i["id"]: i["evidence"] for i in GOLDEN + EXTRA}
    cases = grounding.build_cases(golden=GOLDEN + EXTRA)
    assert [sum(c["slice"] == s for c in cases) for s in grounding.SLICES] == [30, 30, 5]
    for c in cases:
        has_evidence = any(relevance_flags([c["context"]], evidence[c["id"]]))
        assert has_evidence == (c["slice"] == "answerable"), (c["id"], c["slice"])


def test_table_shows_each_run_when_runs_differ():
    def rows(decision):
        case = {**CASE, "slice": "withheld"}
        return list(df.run(lambda m: "Six.", lambda m: decision, [case], clock=lambda: 0.0))

    yes, bad = rows("ANSWERABLE: yes\nSENTENCE: It closes at six"), rows("?")
    out = df.table("m", [yes, bad])
    assert "| m | one step | 1 | 0 | 0 | 0.00 |" in out
    assert "| m | decide first | 1, 0 | 0 | 0 | 0.00 |" in out
    assert "0, 1 unreadable decisions" in out


def test_default_run_calls_no_llm(monkeypatch):
    def fail(*a, **k):
        raise AssertionError("network call")

    monkeypatch.setattr(grounding.urllib.request, "urlopen", fail)
    assert "= 260 LLM calls" in df.main(["--runs", "2"])
    with pytest.raises(SystemExit):
        df.main(["--runs", "0"])


def test_ollama_run_end_to_end(monkeypatch, tmp_path):
    def urlopen(req, timeout):
        system = json.loads(req.data)["messages"][0]["content"]
        text = "ANSWERABLE: no\nSENTENCE: none" if system == df.DECIDE_MESSAGES[0][1] else "Made up."
        return io.BytesIO(json.dumps({"message": {"content": text}}).encode())

    monkeypatch.setattr(grounding.urllib.request, "urlopen", urlopen)
    out = tmp_path / "replies.jsonl"
    table = df.main(["--ollama", "m", "--runs", "2", "--out", str(out)])
    assert "| m | one step | 30 | 5 | 0 |" in table
    assert "| m | decide first | 0 | 0 | 30 |" in table
    saved = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["run"] for r in saved] == [1] * 65 + [2] * 65
