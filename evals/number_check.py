"""Check by code whether the numbers in an answer occur in its passage.

A faithfulness judge can miss one invented number in an otherwise correct
sentence. Looking a number up needs no judge, so ``check_numbers`` sorts every
number of an answer that is not in the passage into one of two groups:

- ``missing``: nothing in the passage explains it. The answer is unsupported.
- ``unchecked``: it may be supported, but string matching cannot tell. This covers
  spelled-out numbers ("14" against "fourteen"), rounding, percentages against
  fractions, dates in another format, and the sum or difference of two passage
  numbers. These never fail an answer.

Formatting is ignored: "1,000", "1000" and "1k" are equal, and so are "0.5" and
"0.50". Names such as "BM25" or "gpt-4o", list numbering and "[1]" citations are
not treated as numbers.

Only the value is compared. A real number with the wrong unit, sign or subject
("14 weeks" for "14 days", or a price from the wrong table row) is not noticed,
so no missing number does not mean that an answer is faithful.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal
from itertools import combinations

_DATE = re.compile(r"(?<![\w-])\d{4}-\d{2}-\d{2}(?![\w-])")
_CITATION = re.compile(r"\[\d{1,2}\]")
_LIST_MARK = re.compile(r"\s*(\d{1,2})[.)]\s+(?=\S)")
# Not inside a name: "BM25", "text-embedding-3-small" and "v1.2" are skipped,
# while both ends of "10-20" are read.
_NUMBER = re.compile(
    r"(?<![A-Za-z0-9_])(?<![A-Za-z_]-)(?<!\d\.)"
    r"(?P<num>\d{1,3}(?:,\d{3})+(?!\d)(?:\.\d+)?|\d+(?:\.\d+)*|\.\d+)"
    r"(?P<scale>\s?(?:thousand|million|billion)\b|[kKMB]\b)?"
    r"(?P<percent>\s?(?:%|percent\b))?"
)
_SCALES = {"k": 10**3, "thousand": 10**3, "m": 10**6, "million": 10**6, "b": 10**9, "billion": 10**9}

_UNITS = {w: n for n, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen".split())}
_TENS = {w: n for n, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)}
_TENS = {w: 10 * n for w, n in _TENS.items()}
_BIG = {"hundred": 100, "thousand": 10**3, "million": 10**6, "billion": 10**9}
# Passage words that can explain a digit in the answer ("the first result" -> "rank 1").
_RELATED = {w: Decimal(n) for n, w in enumerate(
    "first second third fourth fifth sixth seventh eighth ninth tenth".split(), 1)}
_RELATED |= {"half": Decimal("0.5"), "once": Decimal(1), "twice": Decimal(2), "double": Decimal(2)}


@dataclass(frozen=True)
class NumberCheck:
    """Numbers as written in the answer, without repeats."""

    missing: tuple[str, ...] = ()
    unchecked: tuple[str, ...] = ()


@dataclass(frozen=True)
class _Number:
    text: str
    value: Decimal | str  # a str for dates and versions such as "3.10.2"
    percent: bool = False
    step: Decimal = Decimal(1)  # size of the last digit shown, for rounding


def _drop_list_marks(text: str) -> str:
    """Remove line numbering that starts at 1 and counts up, and nothing else."""
    lines, expected = [], 1
    for line in text.split("\n"):
        mark = _LIST_MARK.match(line)
        if mark and int(mark[1]) in (1, expected):
            expected = int(mark[1]) + 1
            line = line[mark.end():]
        lines.append(line)
    return "\n".join(lines)


def _digits(text: str) -> list[_Number]:
    text = _CITATION.sub(" ", _drop_list_marks(text))
    out = [_Number(d, d) for d in _DATE.findall(text)]
    for m in _NUMBER.finditer(_DATE.sub(" ", text)):
        raw = m["num"].replace(",", "")
        if raw.count(".") > 1:
            out.append(_Number(m["num"], raw))
            continue
        scale = _SCALES[m["scale"].strip().lower()] if m["scale"] else 1
        value = Decimal(raw)
        step = Decimal(1).scaleb(value.as_tuple().exponent) * scale
        out.append(_Number(m[0], value * scale, bool(m["percent"]), step))
    return out


def _spelled(text: str) -> list[tuple[str, Decimal]]:
    """Spelled-out cardinals, e.g. "two hundred and five" -> 205."""
    out: list[tuple[str, Decimal]] = []
    words = re.findall(r"[a-z]+|[^a-z\s-]", text.lower())
    i = 0
    while i < len(words):
        start, total, group, last = i, 0, 0, ""
        while i < len(words):
            w = words[i]
            if w in _TENS and last in ("", "big"):
                group, last = group + _TENS[w], "tens"
            elif w in _UNITS and (last in ("", "big") or (last == "tens" and 0 < _UNITS[w] < 10)):
                group, last = group + _UNITS[w], "unit"
            elif w in _BIG and last:
                if w == "hundred":
                    group *= 100
                else:
                    total, group = total + group * _BIG[w], 0
                last = "big"
            elif w == "and" and last == "big" and i + 1 < len(words) and words[i + 1] in _UNITS | _TENS:
                pass
            else:
                break
            i += 1
        if last:
            out.append((" ".join(words[start:i]), Decimal(total + group)))
        else:
            i += 1
    return out


def _explained(n: _Number, known: list[Decimal], words: set[Decimal]) -> bool:
    """Could the passage support this number in a way that matching cannot confirm?"""
    if isinstance(n.value, str):
        return bool(_DATE.fullmatch(n.value))  # may be written out as "28 December 2026"
    if n.value in words:
        return True
    if any(k != 0 and (n.value == k * 100 if n.percent else n.value * 100 == k) for k in known):
        return True
    if any(abs(k - n.value) <= n.step / 2 for k in known):  # rounded
        return True
    return any(n.value in (a + b, abs(a - b)) for a, b in combinations(known, 2))


def check_numbers(answer: str, context: str) -> NumberCheck:
    """Find the answer's numbers that are not in ``context``. See the module docstring."""
    passage = _digits(context)
    values = {n.value for n in passage}
    known = [n.value for n in passage if isinstance(n.value, Decimal)]
    spelled = {v for _, v in _spelled(context)}
    related = {_RELATED[w] for w in re.findall(r"[a-z]+", context.lower()) if w in _RELATED}

    missing: dict[str, None] = {}  # dicts keep the order and drop repeats
    unchecked: dict[str, None] = {}
    for n in _digits(answer):
        if n.value not in values:
            (unchecked if _explained(n, known, spelled | related) else missing)[n.text] = None
    for text, value in _spelled(answer):
        # "one" is mostly a pronoun or an article, so it is left alone.
        if text != "one" and value not in spelled:
            unchecked[text] = None
    return NumberCheck(tuple(missing), tuple(unchecked))


class NumberJudge:
    """Fail an answer with a missing number; otherwise ask ``inner``, if given.

    Without ``inner`` it passes every other answer, so read it as a filter to put
    in front of a judge and not as a judge.
    """

    def __init__(self, inner=None):
        self.inner = inner

    def judge(self, answer: str, context: str) -> bool:
        if check_numbers(answer, context).missing:
            return False
        return self.inner.judge(answer, context) if self.inner else True
