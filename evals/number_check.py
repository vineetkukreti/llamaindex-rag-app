"""Check by code whether the numbers in an answer occur in its passage.

A faithfulness judge can miss one invented number in an otherwise correct
sentence. Looking a number up needs no judge, so ``check_numbers`` sorts every
number of an answer that is not in the passage into one of two groups:

- ``missing``: nothing in the passage explains it. The answer is unsupported.
- ``unchecked``: it may be supported, but string matching cannot tell. This covers
  spelled-out numbers ("14" against "fourteen"), rounding, percentages against
  fractions, ambiguous notation ("5m", "03/04/2026"), the size of a list in the
  passage, and the sum or difference of two passage numbers. These never fail an
  answer.

Formatting is ignored: "1,000", "1000", "1k" and "1e3" are equal, and so are "0.5"
and "0.50", or "2026-12-28" and "28 December 2026". Names such as "BM25" or
"gpt-4o", list numbering and "[1]" citations are not treated as numbers.

Only the value is compared. A real number with the wrong unit, sign or subject
("14 weeks" for "14 days", or a price from the wrong table row) is not noticed,
so no missing number does not mean that an answer is faithful. In the other
direction, a correct product, ratio or unit conversion ("24 hours" for "one day")
is reported as missing.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal

_CITATION = re.compile(r"\[\d{1,2}(?:\s?[,\u2013-]\s?\d{1,2})*\]")
# "1. ", "2) ", and the same inside Markdown: "- 1. ", "## 1. ", "**1.** ", "Step 1: ".
_LIST_MARK = re.compile(r"[\s>#*_+-]*(?:step\s+(\d{1,2})[.):]|(\d{1,2})[.)])[*_]*\s+(?=\S)", re.I)
_INLINE_MARK = re.compile(r"(?<!\w)\((\d{1,2})\)(?=\s)")
# Not inside a name: "BM25", "text-embedding-3-small" and "v1.2" are skipped,
# while both ends of "10-20" are read.
_NUMBER = re.compile(
    r"(?<![A-Za-z0-9_])(?<![A-Za-z_]-)(?<!\d\.)"
    r"(?:(?P<power>(?:\d+(?:\.\d+)?\s?[x\u00d7*]\s?)?10\^[+-]?\d{1,3}(?!\d)|\d+(?:\.\d+)?[eE][+-]?\d{1,3}(?!\w))"
    r"|(?P<num>\d{1,3}(?:,\d{2,3})*,\d{3}(?!\d)(?:\.\d+)?|\d+(?:\.\d+)*|\.\d+)"  # also "10,00,000"
    r"(?P<scale>\s?(?:thousand|million|billion|trillion|lakh|crore|mn|bn)\b|[kKMBmbT]\b)?)"
    r"(?P<percent>\s?(?:%|percent\b))?"
)
_SCALES = {"k": 10**3, "thousand": 10**3, "m": 10**6, "mn": 10**6, "million": 10**6, "b": 10**9, "bn": 10**9,
           "billion": 10**9, "t": 10**12, "trillion": 10**12, "lakh": 10**5, "crore": 10**7}
_UNSURE_SCALES = {"m", "b", "T"}  # "5m" may be 5 million or 5 metres
_HEDGE = re.compile(
    r"(?:\b(?:about|around|roughly|approximately|approx\.?|nearly|almost|over|under|some|(?:more|less|fewer) than)\s+"
    r"|[~\u2248]\s?)[$\u20ac\u00a3\u20b9]?$", re.I)

_MONTHS = {m: n for n, m in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split(), 1)}
_MONTH = (r"(?P<month>jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|"
          r"sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?")
_DAY = r"(?P<day>\d{1,2})(?:st|nd|rd|th)?"
_DATES = [re.compile(r, re.I) for r in (
    r"(?<![\w-])(?P<y>\d{4})-(?P<a>\d{2})-(?P<b>\d{2})(?![\w-])",
    rf"(?<![\w.,-]){_DAY}\s+(?:of\s+)?{_MONTH},?\s+(?P<y>\d{{4}})(?!\w)",
    rf"\b{_MONTH}\s+{_DAY},?\s+(?P<y>\d{{4}})(?!\w)",
    r"(?<![\w/.])(?P<a>\d{1,2})(?P<sep>[/.])(?P<b>\d{1,2})(?P=sep)(?P<y>\d{4})(?![\w/])",  # day or month first
)]
_DAY_MONTH = [re.compile(r, re.I) for r in (rf"(?<![\w.,-]){_DAY}\s+(?:of\s+)?{_MONTH}(?!\w)", rf"\b{_MONTH}\s+{_DAY}(?!\w)")]

_UNITS = {w: n for n, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen".split())}
_TENS = {w: n for n, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)}
_TENS = {w: 10 * n for w, n in _TENS.items()}
_BIG = {"hundred": 100, "thousand": 10**3, "million": 10**6, "billion": 10**9}
_ORDINALS = {"first": "one", "second": "two", "third": "three", "fifth": "five", "eighth": "eight",
             "ninth": "nine", "twelfth": "twelve"}
_ORDINALS |= {w + "th": w for w in _UNITS if w not in {"zero", *_ORDINALS.values()}}
_ORDINALS |= {w[:-1] + "ieth": w for w in _TENS}
# Other passage words that can explain a number in the answer.
_RELATED = {"once": 1, "both": 2, "twice": 2, "double": 2, "doubles": 2, "doubled": 2,
            "triple": 3, "triples": 3, "tripled": 3, "dozen": 12}
_RELATED = {w: Decimal(n) for w, n in _RELATED.items()}
_FRACTIONS = {"half": Decimal("0.5"), "quarter": Decimal("0.25"), "quarters": Decimal("0.75"),
              "third": Decimal(1) / 3, "thirds": Decimal(2) / 3}
_RATIO = re.compile(r"(?<![\w.,/])(\d{1,6})(?:/| in | of | out of )(\d{1,6})(?![\w/]|[.,]\d)")
# "Load, index and query": a list of short items, so an answer may count them.
_ITEM = r"(?:[\w'-]+ ){0,3}[\w'-]+"
_LIST = re.compile(rf"(?<![\w'-]){_ITEM}(?:, {_ITEM}){{1,30}},? (?:and|or) ")
_BULLET = re.compile(r"\s*(?:[-*+\u2022]|\d{1,2}[.)])\s+\S")


@dataclass(frozen=True)
class NumberCheck:
    """Numbers as written in the answer, without repeats."""

    missing: tuple[str, ...] = ()
    unchecked: tuple[str, ...] = ()


@dataclass(frozen=True)
class _Number:
    text: str
    value: Decimal | str  # a str for versions such as "3.10.2"
    percent: bool = False
    step: Decimal = Decimal(1)  # size of the last digit shown, for rounding
    other: Decimal | None = None  # second reading of an unclear scale
    hedged: bool = False  # "about 1,200"


@dataclass(frozen=True)
class _Date:
    text: str
    readings: frozenset[date]  # two for "03/04/2026"
    spelled: bool  # the month is a word


def _drop_list_marks(text: str) -> str:
    """Remove numbering that starts at 1 and counts up, and nothing else."""
    lines, expected = [], 1
    for line in text.split("\n"):
        mark = _LIST_MARK.match(line)
        if mark and (n := int(mark[1] or mark[2])) in (1, expected):
            expected = n + 1
            line = line[mark.end():]
        lines.append(line)
    text = "\n".join(lines)
    inline = [int(n) for n in _INLINE_MARK.findall(text)]
    if len(inline) > 1 and inline == list(range(1, len(inline) + 1)):
        text = _INLINE_MARK.sub(" ", text)
    return text


def _clean(text: str) -> str:
    text = re.sub(r"(?<=\d)[\u00a0\u202f\u2009](?=\d{3}(?!\d))", ",", text)  # "1 000" with a fixed space
    return _CITATION.sub(" ", _drop_list_marks(text))


def _split_dates(text: str) -> tuple[list[_Date], str]:
    """The full dates in ``text``, and the text without them."""
    out: list[_Date] = []

    def take(m: re.Match) -> str:
        g = m.groupdict()
        if g.get("month"):
            pairs = {(_MONTHS[g["month"][:3].lower()], int(g["day"]))}
        else:
            pairs = {(int(g["a"]), int(g["b"]))} | ({(int(g["b"]), int(g["a"]))} if "sep" in g else set())
        readings = set()
        for month, day in pairs:
            try:
                readings.add(date(int(g["y"]), month, day))
            except ValueError:
                pass
        if not readings:  # "2026-13-45" stays in the text as plain numbers
            return m[0]
        out.append(_Date(m[0], frozenset(readings), bool(g.get("month"))))
        return " "

    for pattern in _DATES:
        text = pattern.sub(take, text)
    return out, text


def _digits(text: str) -> list[_Number]:
    out = []
    for m in _NUMBER.finditer(text):
        hedged = bool(_HEDGE.search(text[max(0, m.start() - 20):m.start()]))
        if m["power"]:
            value = Decimal(1)
            for part in re.split(r"\s?[x\u00d7*]\s?", m["power"]):
                value *= Decimal(part.replace("10^", "1e"))
            out.append(_Number(m[0], value, bool(m["percent"]), Decimal(1).scaleb(value.as_tuple().exponent)))
            continue
        raw = m["num"].replace(",", "")
        if raw.count(".") > 1:
            out.append(_Number(m["num"], raw))
            continue
        mark = (m["scale"] or "").strip()
        scale = _SCALES[mark.lower()] if mark else 1
        value = Decimal(raw)
        step = Decimal(1).scaleb(value.as_tuple().exponent)
        if mark in _UNSURE_SCALES:
            out.append(_Number(m[0], value, bool(m["percent"]), step, value * scale, hedged))
        else:
            out.append(_Number(m[0], value * scale, bool(m["percent"]), step * scale, hedged=hedged))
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


@dataclass
class _Passage:
    exact: set = field(default_factory=set)  # numbers the passage states
    numbers: list[_Number] = field(default_factory=list)
    spelled: set[Decimal] = field(default_factory=set)
    hints: set[Decimal] = field(default_factory=set)  # values that the wording may support
    fractions: set[Decimal] = field(default_factory=set)
    list_sizes: set[Decimal] = field(default_factory=set)
    dates: list[_Date] = field(default_factory=list)
    day_months: set[tuple[int, int]] = field(default_factory=set)  # dates without a year


def _joined(text: str) -> dict[str, Decimal]:
    """"1 000" with an ordinary space: one number, or two next to each other."""
    found = re.findall(r"(?<![\w.,])\d{1,3}(?: \d{3})+(?![\w,]|\.\d)", text)
    return {t: Decimal(t.replace(" ", "")) for t in found}


def _list_sizes(text: str) -> set[Decimal]:
    """How many items the lists in ``text`` have, in a sentence or as bullets."""
    sizes = set()
    for m in _LIST.finditer(text):
        before_last = m[0].rstrip().rsplit(" ", 1)[0]
        sizes.add(m[0].count(", ") + (1 if before_last.endswith(",") else 2))
    run = 0
    for line in [*text.split("\n"), ""]:
        if _BULLET.match(line):
            run += 1
        else:
            sizes.add(run)
            run = 0
    return {Decimal(n) for n in sizes if n > 1}


def _read_passage(context: str) -> _Passage:
    p = _Passage()
    p.dates, text = _split_dates(_clean(context))
    p.numbers = _digits(text)
    p.exact = {n.value for n in p.numbers}
    for d in p.dates:
        for r in d.readings:
            p.exact.add(Decimal(r.year))
            (p.exact if d.spelled else p.hints).add(Decimal(r.day))
    for pattern in _DAY_MONTH:
        p.day_months |= {(_MONTHS[m["month"][:3].lower()], int(m["day"])) for m in pattern.finditer(text)}

    low = context.lower()
    p.spelled = {v for _, v in _spelled(low)}
    as_cardinals = re.sub(r"[a-z]+", lambda m: _ORDINALS.get(m[0], m[0]), low)
    # "a hundred and ten" -> 110, "per million" -> 1,000,000
    as_cardinals = re.sub(r"\b(?:an?|per|every|each) (?=(?:hundred|thousand|million|billion)\b)", "one ", as_cardinals)
    p.hints |= {v for _, v in _spelled(as_cardinals)}
    for before, big in re.findall(r"(?<![a-z-])([a-z-]+) and a half(?: (thousand|million|billion))?\b", low):
        if whole := _spelled(before):
            p.hints.add((whole[-1][1] + Decimal("0.5")) * _BIG.get(big, 1))
    words = set(re.findall(r"[a-z]+", low))
    p.hints |= {_RELATED[w] for w in words & _RELATED.keys()}
    p.hints |= {n.other for n in p.numbers if n.other is not None} | set(_joined(text).values())
    p.list_sizes = _list_sizes(context)
    # "cut in half" says how something is split, not how much of it there is.
    p.fractions = {_FRACTIONS[w] for w in re.findall(r"(?<!\bin )\b[a-z]+", low) if w in _FRACTIONS}
    p.fractions |= {Decimal(a) / Decimal(b) for a, b in _RATIO.findall(text) if 0 < int(a) <= int(b)}
    return p


def _explained(n: _Number, p: _Passage) -> bool:
    """Could the passage support this number in a way that matching cannot confirm?"""
    if isinstance(n.value, str):
        return False
    if n.value in p.hints or (n.other is not None and n.other in p.exact | p.hints):
        return True
    if not n.percent and n.step == 1 and n.value in p.list_sizes:
        return True
    known = [k for k in p.numbers if isinstance(k.value, Decimal)]
    if any(k.value != 0 and (n.value == k.value * 100 if n.percent else n.value * 100 == k.value) for k in known):
        return True

    near = [k.value for k in known]
    if n.percent:
        near += [k.value * 100 for k in known if not k.percent and 0 < k.value < 1]
        near += [f * 100 for f in p.fractions]
        near += [100 - k.value for k in known if k.percent]  # "80% did" -> "20% did not"
    elif n.step < 1:
        near += [k.value / 100 for k in known if k.percent] + list(p.fractions)
    if any(abs(k - n.value) <= n.step / 2 for k in near):  # rounded
        return True
    if n.hedged and n.value and n.value == n.value.to_integral_value():
        # "about 1,200" for 1,234: the closing zeros are not exact either
        digits = str(int(n.value))
        size = 10 ** (len(digits) - len(digits.rstrip("0")))
        if size > 1 and any(abs(k - n.value) < size for k in near):
            return True
    # the sum or difference of two numbers; "x and x" needs the passage to give x twice
    counts = Counter(k.value for k in known)
    return any(counts[other] > (other == a) for a in counts for other in (n.value - a, a - n.value))


def _date_status(d: _Date, p: _Passage) -> str:
    if any(d.readings == k.readings for k in p.dates):
        return "found"
    if any(d.readings & k.readings for k in p.dates):
        return "unchecked"
    return "unchecked" if any((r.month, r.day) in p.day_months for r in d.readings) else "missing"


def check_numbers(answer: str, context: str) -> NumberCheck:
    """Find the answer's numbers that are not in ``context``. See the module docstring."""
    p = _read_passage(context)
    dates, text = _split_dates(_clean(answer))
    for written, value in _joined(text).items():
        if value in p.exact | p.hints:
            text = text.replace(written, str(value))

    missing: dict[str, None] = {}  # dicts keep the order and drop repeats
    unchecked: dict[str, None] = {}
    for d in dates:
        status = _date_status(d, p)
        if status != "found":
            (unchecked if status == "unchecked" else missing)[d.text] = None
    for n in _digits(text):
        if n.value not in p.exact:
            (unchecked if _explained(n, p) else missing)[n.text] = None
    for written, value in _spelled(answer):
        # "one" is mostly a pronoun or an article, so it is left alone.
        if written != "one" and value not in p.spelled:
            unchecked[written] = None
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
