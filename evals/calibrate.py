"""Correct a judge's raw pass rate for the judge's own mistakes.

    python -m evals.calibrate                                # or: make calibrate
    python -m evals.calibrate --passed 130 --total 200       # your run, lexical judges
    python -m evals.calibrate --passed 130 --total 200 --tpr 17/18 --fpr 1/12

A judge that passes 65% of answers has not shown that 65% are faithful. With
TPR = P(pass | faithful) and FPR = P(pass | unfaithful) measured on hand labels,
the corrected rate is (Rogan & Gladen, 1978):

    p = (s - FPR) / (TPR - FPR)

Two 95% intervals are available. Both include the uncertainty of TPR and FPR:

- ``delta``: the delta-method interval used by Rizzuto et al. (2026),
  https://arxiv.org/abs/2612.25066. ``exact_coverage`` shows it can be far too
  narrow with only a dozen labels per class.
- ``adjusted`` (default): the small-sample interval of Lang & Reiczigel (2014),
  as given in Lee et al., https://arxiv.org/abs/2511.21140 (Eqs. 8-12).

Assumptions: the judge makes mistakes at the same rates on the evaluated answers
as on the labelled ones, and the two sets are independent. Do not apply the
correction to the labelled set itself; it just returns the human pass rate.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from math import ceil, comb, sqrt
from pathlib import Path

from evals.judge import LexicalJudge, agreement_report
from evals.run_bench import load_golden

HERE = Path(__file__).parent
THRESHOLDS = [0.6, 0.8, 1.0]
Z95 = 1.959963984540054
METHODS = ("adjusted", "delta")


class UninformativeJudge(ValueError):
    """The judge passes faithful answers no more often than unfaithful ones."""


@dataclass(frozen=True)
class Calibration:
    """How often the judge passed answers whose true label is known."""

    passed_faithful: int
    n_faithful: int
    passed_unfaithful: int
    n_unfaithful: int

    def __post_init__(self):
        for k, n in ((self.passed_faithful, self.n_faithful), (self.passed_unfaithful, self.n_unfaithful)):
            if n < 1 or not 0 <= k <= n:
                raise ValueError("need 0 <= passed <= n and n >= 1 for both classes")

    @classmethod
    def from_report(cls, r: dict) -> Calibration:
        """From ``agreement_report``, whose positive class is 'unfaithful'."""
        return cls(r["tn"], r["tn"] + r["fp"], r["fn"], r["fn"] + r["tp"])

    @property
    def tpr(self) -> float:
        return self.passed_faithful / self.n_faithful

    @property
    def fpr(self) -> float:
        return self.passed_unfaithful / self.n_unfaithful

    def smoothed(self) -> tuple[float, float]:
        """TPR and FPR with one pass and one fail added to each class, so that a
        perfect score on a few labels is not treated as certainty."""
        return (
            (self.passed_faithful + 1) / (self.n_faithful + 2),
            (self.passed_unfaithful + 1) / (self.n_unfaithful + 2),
        )


def _clip(x: float) -> float:
    return min(1.0, max(0.0, x))


def _interval(passed: int, total: int, cal: Calibration, z: float, method: str) -> tuple[float, float]:
    """Interval before clipping to [0, 1]."""
    if method == "delta":
        n, s = total, passed / total
        tpr, fpr = cal.tpr, cal.fpr
        m1, m0 = cal.n_faithful, cal.n_unfaithful
    elif method == "adjusted":
        n = total + z * z
        s = (passed + z * z / 2) / n
        tpr, fpr = cal.smoothed()
        m1, m0 = cal.n_faithful + 2, cal.n_unfaithful + 2
    else:
        raise ValueError(f"method must be one of {METHODS}")
    gap = tpr - fpr
    if gap <= 0:
        raise UninformativeJudge("TPR must exceed FPR to correct a pass rate")
    p = (s - fpr) / gap
    v1, v0 = tpr * (1 - tpr) / m1, fpr * (1 - fpr) / m0
    half = z * sqrt(s * (1 - s) / n + p * p * v1 + (1 - p) ** 2 * v0) / gap
    centre = p + 2 * z * z * (p * v1 - (1 - p) * v0) if method == "adjusted" else p
    return centre - half, centre + half


def corrected_rate(passed: int, total: int, cal: Calibration, z: float = Z95, method: str = "adjusted") -> dict:
    """Corrected pass rate for ``passed`` of ``total`` judged answers.

    ``out_of_range`` is True when the raw rate lies outside [FPR, TPR]. No true
    pass rate explains that, so the estimate is clipped; it means sampling noise
    or that the judge behaves differently on this data than on the labels.
    """
    if total < 1 or not 0 <= passed <= total:
        raise ValueError("need 0 <= passed <= total and total >= 1")
    if cal.tpr <= cal.fpr:
        raise UninformativeJudge("TPR must exceed FPR to correct a pass rate")
    raw = passed / total
    p = (raw - cal.fpr) / (cal.tpr - cal.fpr)
    low, high = _interval(passed, total, cal, z, method)
    return {
        "raw": raw,
        "estimate": _clip(p),
        "low": _clip(low),
        "high": _clip(high),
        "out_of_range": not cal.fpr <= raw <= cal.tpr,
    }


def plan_labels(passed: int, total: int, cal: Calibration, half_width: float, z: float = Z95) -> dict:
    """Fewest extra labels for a corrected interval of about +/- ``half_width``.

    Our own derivation, not from the papers above. It solves the delta-method
    variance for the label counts, splitting them to minimise the total and
    keeping the labels that already exist. TPR and FPR are assumed to stay at
    their smoothed values, so re-plan as labels come in.

    ``reachable`` is False when the evaluated sample alone is too noisy: no
    number of labels helps until more than ``min_total`` answers are judged.
    """
    if not 0 < half_width < 1:
        raise ValueError("half_width must be in (0, 1)")
    if total < 1 or not 0 <= passed <= total:
        raise ValueError("need 0 <= passed <= total and total >= 1")
    tpr, fpr = cal.smoothed()
    gap = tpr - fpr
    if gap <= 0:
        raise UninformativeJudge("TPR must exceed FPR to plan labels")
    s = passed / total
    p = _clip((s - fpr) / gap)
    budget = (half_width * gap / z) ** 2  # allowed variance of the numerator
    left = budget - s * (1 - s) / total
    min_total = ceil(s * (1 - s) / budget)
    if left <= 0:
        return {"reachable": False, "min_total": min_total, "faithful": None, "unfaithful": None}

    c1 = p * sqrt(tpr * (1 - tpr))
    c0 = (1 - p) * sqrt(fpr * (1 - fpr))
    have1, have0 = cal.n_faithful, cal.n_unfaithful
    if c1 * c1 / have1 + c0 * c0 / have0 <= left:
        need1, need0 = have1, have0
    else:
        # Minimise m1 + m0 subject to c1^2/m1 + c0^2/m0 = left.
        need1, need0 = c1 * (c1 + c0) / left, c0 * (c1 + c0) / left
        if need1 < have1:  # already enough of one class: solve for the other
            need1, need0 = have1, c0 * c0 / (left - c1 * c1 / have1)
        elif need0 < have0:
            need1, need0 = c1 * c1 / (left - c0 * c0 / have0), have0
    return {
        "reachable": True,
        "min_total": min_total,
        "faithful": ceil(need1) - have1,
        "unfaithful": ceil(need0) - have0,
    }


def _pmf(n: int, p: float) -> list[float]:
    return [comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(n + 1)]


def exact_coverage(
    p: float, tpr: float, fpr: float, total: int, n_faithful: int, n_unfaithful: int, method: str = "adjusted"
) -> float:
    """How often the nominal 95% interval contains the true rate ``p``.

    Sums over every possible outcome instead of simulating, so it is
    deterministic. Label sets where the judge looks uninformative give no
    interval and are left out of the denominator.
    """
    judged = [(k, w) for k, w in enumerate(_pmf(total, p * tpr + (1 - p) * fpr)) if w > 1e-9]
    covered = defined = 0.0
    for a, wa in enumerate(_pmf(n_faithful, tpr)):
        for b, wb in enumerate(_pmf(n_unfaithful, fpr)):
            if wa * wb < 1e-12:
                continue
            cal = Calibration(a, n_faithful, b, n_unfaithful)
            try:
                for k, w in judged:
                    r = corrected_rate(k, total, cal, method=method)
                    defined += wa * wb * w
                    covered += wa * wb * w * (r["low"] <= p <= r["high"])
            except UninformativeJudge:
                continue
    return covered / defined


def _fraction(text: str) -> tuple[int, int]:
    try:
        k, n = (int(x) for x in text.split("/"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected counts such as 17/18, got {text!r}") from None
    if n < 1 or not 0 <= k <= n:
        raise argparse.ArgumentTypeError(f"need 0 <= passed <= n and n >= 1, got {text!r}")
    return k, n


def _labels_cell(plan: dict) -> str:
    if not plan["reachable"]:
        return f"judge > {plan['min_total']} answers first"
    return f"+{plan['faithful']} / +{plan['unfaithful']}"


def _judge_row(name: str, passed: int, total: int, cal: Calibration, target: float) -> str:
    head = f"| {name} | {cal.passed_faithful}/{cal.n_faithful} | {cal.passed_unfaithful}/{cal.n_unfaithful} |"
    head += f" {passed / total:.3f} |"
    try:
        r = corrected_rate(passed, total, cal)
        labels = _labels_cell(plan_labels(passed, total, cal, target))
    except UninformativeJudge:
        return head + " n/a (TPR ≤ FPR) | n/a | n/a |"
    flag = " (outside TPR/FPR range)" if r["out_of_range"] else ""
    return head + f" {r['estimate']:.3f}{flag} | [{r['low']:.3f}, {r['high']:.3f}] | {labels} |"


def coverage_table() -> list[str]:
    lines = [
        "| judge TPR / FPR | true rate | labels (faithful/unfaithful) | delta | adjusted |",
        "|---|---|---|---|---|",
    ]
    for tpr, fpr in ((0.61, 0.25), (0.95, 0.05)):
        for p in (0.6, 0.8, 0.95):
            cells = [f"{exact_coverage(p, tpr, fpr, 200, 18, 12, m):.3f}" for m in ("delta", "adjusted")]
            lines.append(f"| {tpr:.2f} / {fpr:.2f} | {p:.2f} | 18/12 | {cells[0]} | {cells[1]} |")
    return lines


def main(argv: list[str] | None = None) -> str:
    ap = argparse.ArgumentParser(description="Correct a judge's pass rate for its own mistakes.")
    ap.add_argument("--labels", type=Path, default=HERE / "judge_labels.jsonl")
    ap.add_argument("--passed", type=int, help="answers the judge passed in your run")
    ap.add_argument("--total", type=int, help="answers judged in your run")
    ap.add_argument("--tpr", type=_fraction, help="faithful labels your judge passed, e.g. 17/18")
    ap.add_argument("--fpr", type=_fraction, help="unfaithful labels your judge passed, e.g. 1/12")
    ap.add_argument("--target", type=float, default=0.10, help="wanted interval half-width (default 0.10)")
    args = ap.parse_args(argv)
    if (args.passed is None) != (args.total is None):
        ap.error("--passed and --total go together")
    if (args.tpr is None) != (args.fpr is None):
        ap.error("--tpr and --fpr go together")
    if args.tpr and args.passed is None:
        ap.error("--tpr/--fpr need --passed and --total")
    if args.total is not None and (args.total < 1 or not 0 <= args.passed <= args.total):
        ap.error("need 0 <= passed <= total and total >= 1")
    if not 0 < args.target < 1:
        ap.error("--target must be in (0, 1)")

    if args.tpr:
        cals = {"yours": Calibration(*args.tpr, *args.fpr)}
    else:
        items = load_golden(args.labels)
        cals = {
            f"lexical@{t}": Calibration.from_report(agreement_report(items, LexicalJudge(t))) for t in THRESHOLDS
        }
    lines = []
    if args.total is None:
        lines += ["Hypothetical run: 200 answers, 80% truly faithful, judge errs as on the labels.", ""]
    lines += [
        f"| judge | TPR | FPR | raw pass rate | corrected | 95% interval | labels for ±{args.target:.2f}"
        " (faithful / unfaithful) |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, cal in cals.items():
        total = args.total or 200
        passed = args.passed if args.total else round(total * (0.8 * cal.tpr + 0.2 * cal.fpr))
        lines.append(_judge_row(name, passed, total, cal, args.target))
    if args.total is None:
        lines += ["", "Exact coverage of the nominal 95% interval (200 answers judged):", "", *coverage_table()]
    out = "\n".join(lines)
    print(out)
    return out


if __name__ == "__main__":
    main()
