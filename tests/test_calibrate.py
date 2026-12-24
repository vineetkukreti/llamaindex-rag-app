import pytest

from evals.calibrate import (
    HERE,
    Calibration,
    UninformativeJudge,
    corrected_rate,
    exact_coverage,
    main,
    plan_labels,
)
from evals.judge import LexicalJudge, agreement_report
from evals.run_bench import load_golden

PAPER = Calibration(97, 100, 35, 100)
STRONG = Calibration(17, 18, 1, 12)


def test_matches_published_worked_example():
    """Rizzuto et al. (2026), Section 3: 87.0% becomes 83.9% [78.5, 89.2]."""
    r = corrected_rate(4350, 5000, PAPER, method="delta")
    assert r["raw"] == 0.87
    assert r["estimate"] == pytest.approx(0.839, abs=5e-4)
    # The paper prints three decimals; these differ only by rounding.
    assert r["low"] == pytest.approx(0.785, abs=1e-3)
    assert r["high"] == pytest.approx(0.892, abs=1e-3)


def test_adjusted_interval_matches_hand_calculation():
    """Lee et al. Eqs. 8-12 worked by hand for n=1000, 600 passes, TPR .9, FPR .3."""
    r = corrected_rate(600, 1000, Calibration(90, 100, 30, 100))
    assert r["estimate"] == pytest.approx(0.5)
    assert r["low"] == pytest.approx(0.3935, abs=5e-4)
    assert r["high"] == pytest.approx(0.6032, abs=5e-4)


@pytest.mark.parametrize("threshold", [0.6, 0.8, 1.0])
def test_correcting_the_labelled_set_returns_the_human_rate(threshold):
    """Algebraic identity, and a check that confusion counts map to TPR/FPR."""
    r = agreement_report(load_golden(HERE / "judge_labels.jsonl"), LexicalJudge(threshold))
    cal = Calibration.from_report(r)
    assert (cal.n_faithful, cal.n_unfaithful) == (18, 12)
    passed = cal.passed_faithful + cal.passed_unfaithful
    assert corrected_rate(passed, 30, cal)["estimate"] == pytest.approx(18 / 30)


def test_perfect_judge_on_few_labels_is_not_treated_as_certain():
    few = Calibration(5, 5, 0, 5)
    adjusted = corrected_rate(160, 200, few)
    delta = corrected_rate(160, 200, few, method="delta")
    assert adjusted["estimate"] == delta["estimate"] == pytest.approx(0.8)
    assert adjusted["high"] - adjusted["low"] > 2 * (delta["high"] - delta["low"])


def test_impossible_raw_rate_is_clipped_and_flagged():
    high = corrected_rate(99, 100, Calibration(90, 100, 10, 100))
    low = corrected_rate(1, 100, Calibration(90, 100, 10, 100))
    assert high["estimate"] == 1.0 and high["out_of_range"]
    assert low["estimate"] == 0.0 and low["out_of_range"]
    assert not corrected_rate(50, 100, Calibration(90, 100, 10, 100))["out_of_range"]


def test_uninformative_judge_is_refused():
    for cal in (Calibration(5, 10, 5, 10), Calibration(2, 10, 8, 10)):
        with pytest.raises(UninformativeJudge):
            corrected_rate(50, 100, cal)
        with pytest.raises(UninformativeJudge):
            plan_labels(50, 100, cal, 0.1)


def test_invalid_inputs():
    for bad in ((3, 2, 0, 1), (0, 0, 0, 1), (-1, 2, 0, 1), (1, 1, 2, 1)):
        with pytest.raises(ValueError):
            Calibration(*bad)
    for passed, total in ((1, 0), (-1, 10), (11, 10)):
        with pytest.raises(ValueError):
            corrected_rate(passed, total, STRONG)
        with pytest.raises(ValueError):
            plan_labels(passed, total, STRONG, 0.1)
    with pytest.raises(ValueError):
        corrected_rate(5, 10, STRONG, method="bootstrap")
    with pytest.raises(ValueError):
        plan_labels(5, 10, STRONG, 0)


def test_adjusted_interval_holds_coverage_where_delta_fails():
    """The reason ``adjusted`` is the default at this repo's 18/12 labels."""
    args = (0.95, 0.95, 0.05, 200, 18, 12)
    assert exact_coverage(*args, method="delta") == pytest.approx(0.750, abs=2e-3)
    assert exact_coverage(*args, method="adjusted") > 0.95


@pytest.mark.parametrize("passed,half_width", [(170, 0.10), (100, 0.10), (40, 0.12)])
def test_plan_is_the_cheapest_that_reaches_the_target(passed, half_width):
    """Compare the closed form with brute force over total label counts."""
    from evals.calibrate import Z95

    total = 400
    plan = plan_labels(passed, total, STRONG, half_width)
    assert plan["reachable"]
    tpr, fpr = STRONG.smoothed()
    s = passed / total
    p = min(1.0, max(0.0, (s - fpr) / (tpr - fpr)))

    def ok(m1, m0):
        var = s * (1 - s) / total + p * p * tpr * (1 - tpr) / m1 + (1 - p) ** 2 * fpr * (1 - fpr) / m0
        return Z95 * var**0.5 / (tpr - fpr) <= half_width

    planned = plan["faithful"] + plan["unfaithful"]
    assert ok(18 + plan["faithful"], 12 + plan["unfaithful"])
    best = next(n for n in range(1000) if any(ok(18 + i, 12 + n - i) for i in range(n + 1)))
    # Rounding both classes up may cost one label over the integer optimum.
    assert best <= planned <= best + 1


def test_plan_says_when_labels_cannot_help():
    tight = plan_labels(170, 200, STRONG, 0.03)
    assert not tight["reachable"] and tight["faithful"] is None
    assert tight["min_total"] > 200
    assert plan_labels(170 * 50, 200 * 50, STRONG, 0.03)["reachable"]


def test_plan_needs_nothing_when_target_is_already_met():
    plan = plan_labels(4350, 5000, PAPER, 0.2)
    assert (plan["faithful"], plan["unfaithful"]) == (0, 0)


def test_cli_with_own_counts(capsys):
    out = main(["--passed", "170", "--total", "200", "--tpr", "17/18", "--fpr", "1/12"])
    assert "| yours | 17/18 | 1/12 | 0.850 | 0.890 |" in out
    assert "lexical" not in out and "Hypothetical" not in out
    assert "n/a" in main(["--passed", "5", "--total", "10", "--tpr", "1/4", "--fpr", "3/4"])


@pytest.mark.parametrize(
    "argv",
    [
        ["--passed", "5"],
        ["--tpr", "1/2", "--passed", "1", "--total", "2"],
        ["--tpr", "1/2", "--fpr", "0/2"],
        ["--passed", "11", "--total", "10"],
        ["--passed", "1", "--total", "2", "--tpr", "0.9", "--fpr", "0/2"],
        ["--target", "0"],
    ],
)
def test_cli_rejects_bad_arguments(argv, capsys):
    with pytest.raises(SystemExit):
        main(argv)
