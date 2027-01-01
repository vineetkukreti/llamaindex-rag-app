import pytest

from evals.judge import LexicalJudge
from evals.number_check import NumberCheck, NumberJudge, _spelled, check_numbers
from evals.precision import ADDITIONS, add, load_faithful, main, precision_report
from evals.run_bench import load_golden
from evals.run_judge import HERE, _label

PATHS = [HERE / "judge_labels.jsonl", HERE / "judge_hard.jsonl"]
ITEMS = [i for p in PATHS for i in load_golden(p)]
FAITHFUL = load_faithful(PATHS)
OK = NumberCheck()


@pytest.mark.parametrize("answer, context", [
    ("It costs $0.02.", "| small | $0.02 |"),
    ("There are 1000 rows.", "There are 1,000 rows."),
    ("There are 1,000,000 rows.", "There are 1M rows."),
    ("There are 1.5 million rows.", "There are 1,500,000 rows."),
    ("It scores 0.50.", "It scores 0.5."),
    ("It scores .5!", "It scores 0.5"),
    ("An overlap of 10% to 20% is common.", "An overlap of 10 to 20 percent is common."),
    ("An overlap of 10-20 is common.", "An overlap of 10 to 20 is common."),
    ("It takes 14days.", "It takes 14 days."),
    ("It needs version 3.10.2 from 2026-12-28.", "Since 2026-12-28 version 3.10.2 is needed."),
])
def test_same_number_in_another_format_is_found(answer, context):
    assert check_numbers(answer, context) == OK


@pytest.mark.parametrize("answer", [
    "Use BM25 with text-embedding-3-small, gpt-4o or v1.2.",
    "1. Chunk the text.\n2. Embed it.\n3) Store it.",
    "Chunk the text [1] and embed it [12].",
    "This one works.",
])
def test_names_list_numbering_and_citations_are_not_claims(answer):
    assert check_numbers(answer, "No figures here.") == OK


def test_only_numbering_that_counts_up_is_ignored():
    assert check_numbers("14. That is the limit in days.", "There is a limit.").missing == ("14",)
    assert check_numbers("1. Chunks\n7. Nodes", "Chunks and nodes").missing == ("7",)


@pytest.mark.parametrize("answer, context, unchecked", [
    ("It takes 14 days.", "It takes fourteen days.", "14"),
    ("It takes fourteen days.", "It takes 14 days.", "fourteen"),
    ("It takes 205 days.", "It takes two hundred and five days.", "205"),
    ("A hit at rank 1 wins.", "The first hit wins.", "1"),
    ("It costs $5 in total.", "It costs $2 to read and $3 to write.", "5"),
    ("The gap is 0.11.", "Prices are 0.02 and 0.13.", "0.11"),
    ("It scores about 0.9.", "It scores 0.87.", "0.9"),
    ("It scores 87%.", "It scores 0.87.", "87%"),
    ("It scores 0.87.", "It scores 87%.", "0.87"),
    ("It came out on 2026-12-28.", "It came out on 28 December 2026.", "2026-12-28"),
])
def test_possible_support_is_reported_as_unchecked_not_wrong(answer, context, unchecked):
    assert check_numbers(answer, context) == NumberCheck(unchecked=(unchecked,))


def test_invented_numbers_are_listed_once_in_order():
    r = check_numbers("Refunds take 14 days, 30 at most, never 14 weeks.", "Refunds take some days.")
    assert r == NumberCheck(missing=("14", "30"))
    # more digits than the passage gives is not rounding
    assert check_numbers("It scores 0.874.", "It scores 0.87.").missing == ("0.874",)
    assert check_numbers("It needs 3.10.3.", "It needs 3.10.2.").missing == ("3.10.3",)


def test_very_long_numbers_do_not_crash():
    long = "0." + "0" * 40 + "1"
    assert check_numbers(f"It is {long}.", "It is 7.").missing == (long,)
    assert check_numbers("9" * 50, "It is 7.").missing == ("9" * 50,)


def test_known_limit_only_the_value_is_compared():
    assert check_numbers("It takes 14 weeks.", "It takes 14 days.") == OK


def test_spelled_numbers():
    found = _spelled("twenty-five; ten and twenty; three thousand four hundred; one, two")
    assert [int(v) for _, v in found] == [25, 10, 20, 3400, 1, 2]


def test_number_in_a_long_copied_sentence_fools_the_word_judge_only():
    context = "Customers can return unused items in their original packaging and get a full refund to the card they paid with."
    answer = context[:-1] + " within 14 days."
    assert LexicalJudge(0.8).judge(answer, context)
    assert not NumberJudge(LexicalJudge(0.8)).judge(answer, context)
    assert NumberJudge(LexicalJudge(0.8)).judge(context, context)


def test_number_judge_skips_the_inner_judge_only_when_a_number_is_missing():
    calls = []

    class Inner:
        def judge(self, answer, context):
            calls.append(answer)
            return False

    j = NumberJudge(Inner())
    assert not j.judge("It takes 9 days.", "It takes days.")
    assert calls == []
    assert not j.judge("It takes days.", "It takes days.")
    assert calls == ["It takes days."]
    assert NumberJudge().judge("Anything else.", "It takes days.")


def test_labelled_answers():
    """Frozen numbers reported in the README; change both together."""
    missing = {i["id"]: check_numbers(i["answer"], i["context"]).missing for i in ITEMS}
    assert {k: v for k, v in missing.items() if v} == {
        "j13": ("50 percent",), "j27": ("0.25",), "h16": ("0.7",), "h18": ("0.6",),
    }
    assert not any(missing[i["id"]] for i in ITEMS if _label(i))


def test_additions_are_what_they_claim_to_be():
    """The invented numbers occur in no passage and the harmless words add none."""
    assert len(FAITHFUL) == 28
    for i in FAITHFUL:
        for text, faithful in ADDITIONS.values():
            assert bool(check_numbers(add(i["answer"], text), i["context"]).missing) != faithful


def test_controls_add_as_many_unknown_words_as_the_numbers():
    from evals.judge import _content_tokens

    sizes = [len(_content_tokens(text)) for text, _ in ADDITIONS.values()]
    assert sizes == [1, 1, 5, 5]
    passages = set().union(*(_content_tokens(i["context"]) for i in FAITHFUL))
    for text, _ in ADDITIONS.values():
        assert not _content_tokens(text) & passages


def test_add_keeps_the_full_stop_last():
    assert add("It works. ", "(0.87)") == "It works (0.87)."
    assert add("It works", "(0.87)") == "It works (0.87)"


def test_report_counts_only_answers_accepted_before():
    class RejectsAll:
        def judge(self, answer, context):
            return False

    r = precision_report(FAITHFUL, RejectsAll())
    assert r["accepted"] == 0 and set(r["still"].values()) == {0}


def test_precision_table():
    """Frozen numbers reported in the README; change both together."""
    alone, checked = main([]).split("With the number check in front:")
    assert "| lexical@0.6 | 16/28 | 16/16 | 16/16 | 7/16 | 7/16 |" in alone
    assert "| lexical@0.8 | 13/28 | 9/13 | 9/13 | 0/13 | 0/13 |" in alone
    assert "| lexical@1.0 | 8/28 | 0/8 | 0/8 | 0/8 | 0/8 |" in alone
    assert "| lexical@0.8 + numbers | 13/28 | 0/13 | 9/13 | 0/13 | 0/13 |" in checked


def test_precision_scores_a_local_judge_without_asking_twice(monkeypatch):
    from evals import precision

    prompts = []
    monkeypatch.setattr(precision, "ollama_complete",
                        lambda model: lambda messages: prompts.append(messages[0][1]) or "FAITHFUL")
    out = main(["--ollama", "tiny"])
    assert len(prompts) == len(set(prompts)) == 28 * 5
    assert "| tiny | 28/28 | 28/28 | 28/28 | 28/28 | 28/28 |" in out
    assert "| tiny + numbers | 28/28 | 0/28 | 28/28 | 0/28 | 28/28 |" in out
