"""Answer normalization and matching.

Exact match is computed after light normalization: case, whitespace, surrounding
quotes and trailing periods are ignored, numbers are compared by value
("$145,000" == "145000"), dates are compared by their parts ("05/2027" ==
"May 2027" == "2027-05"), and multi-select answers are compared as sets.
"""

from __future__ import annotations

import re

UNKNOWN = "UNKNOWN"

MONTHS = [
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
]
_MONTH_INDEX = {m: i + 1 for i, m in enumerate(MONTHS)}
_MONTH_INDEX.update({m[:3]: i + 1 for i, m in enumerate(MONTHS)})
_MONTH_INDEX["sept"] = 9

_THINK_RE = re.compile(r"<think>.*?</think>", re.S)


def norm(s: str) -> str:
    """Lowercase, collapse whitespace, strip quotes and a trailing period."""
    s = _THINK_RE.sub("", s or "")
    s = s.strip().strip("\"'`").strip()
    s = re.sub(r"\s+", " ", s).lower()
    if s.endswith(".") and not re.search(r"\d\.$", s):
        s = s[:-1].rstrip()
    return s


def clean_prediction(s: str) -> str:
    """Strip reasoning blocks and surrounding noise from a raw model reply."""
    s = _THINK_RE.sub("", s or "").strip()
    # Some models prefix the answer ("Answer: ...").
    s = re.sub(r"^(answer|value)\s*:\s*", "", s, flags=re.I)
    return s.strip()


def is_unknown(s: str) -> bool:
    return norm(s) in {"unknown", "[unknown]", "<unknown>"}


def parse_number(s: str) -> float | None:
    t = norm(s).replace(",", "").replace("usd", "").replace("$", "").strip()
    if re.fullmatch(r"-?\d+(\.\d+)?", t):
        return float(t)
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*k", t)
    if m:
        return float(m.group(1)) * 1000
    return None


def parse_date(s: str) -> tuple[int, ...] | None:
    """Parse common date formats into (year, month) or (year, month, day)."""
    t = norm(s)
    m = re.fullmatch(r"(\d{4})-(\d{1,2})(?:-(\d{1,2}))?", t)
    if m:
        y, mo, d = m.groups()
        return (int(y), int(mo)) + ((int(d),) if d else ())
    m = re.fullmatch(r"(\d{1,2})/(\d{4})", t)
    if m:
        return (int(m.group(2)), int(m.group(1)))
    m = re.fullmatch(r"(\d{1,2})/(\d{1,2})/(\d{4})", t)
    if m:
        return (int(m.group(3)), int(m.group(1)), int(m.group(2)))
    m = re.fullmatch(r"([a-z]+)\.? (\d{1,2}), (\d{4})", t)
    if m and m.group(1) in _MONTH_INDEX:
        return (int(m.group(3)), _MONTH_INDEX[m.group(1)], int(m.group(2)))
    m = re.fullmatch(r"([a-z]+)\.?,? (\d{4})", t)
    if m and m.group(1) in _MONTH_INDEX:
        return (int(m.group(2)), _MONTH_INDEX[m.group(1)])
    return None


def split_multi(s: str) -> frozenset[str]:
    return frozenset(p for p in (norm(x) for x in s.split(";")) if p)


def answers_match(pred: str, gold: str, kind: str = "text") -> bool:
    pred = clean_prediction(pred)
    if is_unknown(gold) or is_unknown(pred):
        return is_unknown(gold) and is_unknown(pred)
    if kind == "multiselect":
        return split_multi(pred) == split_multi(gold)
    if norm(pred) == norm(gold):
        return True
    gd, pd = parse_date(gold), parse_date(pred)
    if gd is not None and pd is not None:
        return gd == pd
    gn, pn = parse_number(gold), parse_number(pred)
    if gn is not None and pn is not None:
        return abs(gn - pn) < 1e-9
    return False
