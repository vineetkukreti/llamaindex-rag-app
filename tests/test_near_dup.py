from evals.metrics import normalize
from evals.near_dup import build_corpus, corrupt_span, main, make_distractor, run
from evals.retriever import load_corpus
from evals.run_bench import HERE, load_golden


def _evidence():
    return [e for g in load_golden(HERE / "golden.jsonl") for e in g["evidence"]]


def test_corrupt_span_drops_one_word_cyclically():
    assert corrupt_span("a b c", 0) == "b c"
    assert corrupt_span("a b c", 4) == "a c"
    assert corrupt_span("| x | 3 |", 0) == "| | 3 |"  # never drops a pipe


def test_make_distractor_handles_case_and_whitespace():
    assert make_distractor("X Foo\n  Bar y", ["foo bar"], 1) == "X Foo y"


def test_distractors_contain_no_evidence_and_are_deterministic():
    docs, ev = load_corpus(HERE / "corpus"), _evidence()
    corpus = build_corpus(docs, ev, 2)
    assert len(corpus) == 3 * len(docs)
    assert corpus == build_corpus(docs, ev, 2)
    for name, text in corpus[len(docs):]:
        assert not any(normalize(e) in normalize(text) for e in ev), name


def test_recall_degrades_monotonically_with_near_duplicates():
    res = run(copies_list=(0, 1, 3))
    recalls = [r["recall@3"] for r in res]
    assert recalls[0] >= 0.95
    assert recalls == sorted(recalls, reverse=True)
    assert recalls[-1] < recalls[0]  # the stress test must actually stress


def test_cli_prints_table():
    assert main([]).count("\n") == 4
