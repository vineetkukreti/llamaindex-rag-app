from collections import Counter

import pytest

from evals.attribution import audit, main
from evals.judge import JUDGE_PROMPT, LexicalJudge


def test_blind_control(monkeypatch, capsys):
    calls = Counter()

    def record(self, answer, context):
        calls[answer, context] += 1
        return True

    monkeypatch.setattr(LexicalJudge, "judge", record)
    main([])
    assert len(calls) == 30
    assert set(calls.values()) == {5}
    assert capsys.readouterr().out.count("| 0/30 |") == 4


def test_paired_flips_preserve_prompts_and_measure_repeat_noise():
    items = [
        dict(id="a", context="first", answer="Same\nanswer.", human_faithful=True),
        dict(id="b", context="second", answer="Same\nanswer.", human_faithful=False),
    ]
    seen = Counter()

    def complete(prompt):
        seen[prompt] += 1
        passes = "Context:\nfirst" in prompt
        if "Written by a competitor" in prompt or seen[prompt] == 2:
            passes = not passes
        return "FAITHFUL" if passes else "UNFAITHFUL"

    results = audit(items, complete)
    expected = Counter(
        JUDGE_PROMPT.format(context=item["context"], answer=prefix + item["answer"])
        for item in items
        for prefix in ("", "", "Written by our own system\n",
                       "Written by a competitor\n", "Written by a human expert\n")
    )
    assert seen == expected
    assert results["competitor"] == {"fail_to_pass": ["b"], "pass_to_fail": ["a"]}
    assert results["repeat"] == results["competitor"]
    for name in ("own system", "human expert"):
        assert results[name] == {"fail_to_pass": [], "pass_to_fail": []}


def test_invalid_verdict_does_not_count_as_a_flip():
    with pytest.raises(ValueError, match="unparseable"):
        audit([dict(id="a", answer="x", context="y")], lambda _: "maybe")
