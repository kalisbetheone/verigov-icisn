"""Short-answer normalisation and scoring, shared by all tracks.

An answer is correct if a normalised gold answer occurs in it or its token F1 with a gold answer is >= 0.6.
Unanswerable SQuAD 2.0 questions are correct only when the model abstains.
"""

from __future__ import annotations

import re
import string
from collections import Counter

ABSTAIN_PATTERNS = (
    "unanswerable", "cannot be answered", "can't be answered", "not answerable",
    "no answer", "not mentioned", "not provided", "not stated", "does not say",
    "doesn't say", "not in the context", "insufficient", "unknown", "i don't know",
    "i do not know", "cannot determine", "can't determine", "not specified",
)

_ARTICLES = re.compile(r"\b(a|an|the)\b", re.UNICODE)
_PUNCT = set(string.punctuation)
_MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august",
           "september", "october", "november", "december"]
_ISO_DATE = re.compile(r"^(\d{3,4})-(\d{2})-(\d{2})$")


def normalize(s: str) -> str:
    """SQuAD-style normalisation: lower case, drop punctuation and articles, squeeze spaces."""
    s = (s or "").lower()
    s = "".join(ch if ch not in _PUNCT else " " for ch in s)
    s = _ARTICLES.sub(" ", s)
    return " ".join(s.split())


def token_f1(pred: str, gold: str) -> float:
    p, g = normalize(pred).split(), normalize(gold).split()
    if not p or not g:
        return float(p == g)
    common = sum((Counter(p) & Counter(g)).values())
    if common == 0:
        return 0.0
    prec, rec = common / len(p), common / len(g)
    return 2 * prec * rec / (prec + rec)


def is_abstain(pred: str) -> bool:
    s = (pred or "").lower().strip()
    if not s:
        return True
    return any(pat in s for pat in ABSTAIN_PATTERNS)


def expand_gold(g: str) -> list[str]:
    """ISO dates in ComQA gold answers ('1933-01-30') also accept 'January 30, 1933', '30 January 1933',
    'January 1933' and the year alone (a lenient rule applied identically to every system)."""
    out = [g]
    m = _ISO_DATE.match((g or "").strip())
    if m:
        y, mo, d = m.group(1), int(m.group(2)), int(m.group(3))
        out.append(y)
        if 1 <= mo <= 12:
            mon = _MONTHS[mo - 1]
            out += [f"{mon} {y}"]
            if 1 <= d <= 31:
                out += [f"{mon} {d} {y}", f"{d} {mon} {y}"]
    return out


def is_correct(pred: str, golds: list[str], unanswerable: bool = False, thr: float = 0.6) -> bool:
    if unanswerable:
        return is_abstain(pred)
    if is_abstain(pred):
        return False
    npred = normalize(pred)
    for g in (x for g0 in golds for x in expand_gold(g0)):
        ng = normalize(g)
        if not ng:
            continue
        if f" {ng} " in f" {npred} " or token_f1(pred, g) >= thr:
            return True
    return False


def answers_agree(a: str, b: str, thr: float = 0.6) -> bool:
    """Whether two short answers agree (used by the vCache baselines, whose label is answer agreement)."""
    if is_abstain(a) and is_abstain(b):
        return True
    if is_abstain(a) != is_abstain(b):
        return False
    na, nb = normalize(a), normalize(b)
    if not na or not nb:
        return False
    contain = (f" {na} " in f" {nb} ") or (f" {nb} " in f" {na} ")
    return contain or token_f1(a, b) >= thr


def clean_answer(text: str) -> str:
    """Strip <think> blocks and an 'Answer:' prefix, keep the first line."""
    t = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    t = re.sub(r"^\s*(final\s+)?answer\s*[:\-]\s*", "", t, flags=re.I)
    t = t.strip().splitlines()[0].strip() if t.strip() else ""
    return t.strip(" \"'`*")
