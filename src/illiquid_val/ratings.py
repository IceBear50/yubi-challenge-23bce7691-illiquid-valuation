"""Rating scale, best to worst, and normalisation of the spellings found in real term sheets."""
from __future__ import annotations

import re

RATINGS = ["AAA", "AA+", "AA", "AA-", "A+", "A", "A-", "BBB+", "BBB", "BBB-", "BB", "B"]
RATING_ORD = {r: i for i, r in enumerate(RATINGS)}

# "[ICRA]AA+ (CE)", "CRISIL AA/Stable", "BWR A+ (SO)", "aa plus", "IND AA-; Negative" -> core rating + modifier
_BRACKETS = re.compile(r"\[[^\]]*\]|\([^)]*\)")
_AGENCY = re.compile(r"^(?:CRISIL|ICRA|CARE|CAREEDGE|IND|INDIA RATINGS|BWR|BRICKWORK|ACUITE|INFOMERICS|SMERA|FITCH)\b[\s:\-]*")
_CORE = re.compile(r"^(AAA|AA|A|BBB|BB|B|CCC|CC|C|D)\s*(\+|-|–|PLUS\b|MINUS\b)?(?![A-Z])")
# the scale has one bucket per grade down to BB and one for everything weaker
_COLLAPSE = {"BB+": "BB", "BB-": "BB", "B+": "B", "B-": "B", "CCC": "B", "CC": "B", "C": "B", "D": "B",
             "AAA+": "AAA", "AAA-": "AAA", "CCC+": "B", "CCC-": "B"}


def normalize_rating(value) -> str | None:
    """Canonical rating label, or None if the text is not a recognisable rating."""
    if not isinstance(value, str):
        return None
    s = _AGENCY.sub("", _BRACKETS.sub(" ", value.upper()).strip())
    m = _CORE.match(s.strip())
    if not m:
        return None
    mod = {"PLUS": "+", "MINUS": "-", "–": "-"}.get(m.group(2), m.group(2) or "")
    label = m.group(1) + mod
    label = _COLLAPSE.get(label, label)
    return label if label in RATING_ORD else None


# ---------------------------------------------------------------- day count and frequency spellings
_DAY_COUNTS = {
    "ACT/365": "ACT/365F", "ACTUAL/365": "ACT/365F", "ACT/365F": "ACT/365F", "ACTUAL/365F": "ACT/365F",
    "ACT/365FIXED": "ACT/365F", "ACTUAL/365FIXED": "ACT/365F",
    "ACT/360": "ACT/360", "ACTUAL/360": "ACT/360",
    "30/360": "30/360", "30/360US": "30/360", "30U/360": "30/360", "BONDBASIS": "30/360",
    "30E/360": "30E/360", "30/360EUROPEAN": "30E/360", "EUROBONDBASIS": "30E/360",
    # the bond-market reading of plain "Actual/Actual" is the ICMA (coupon-period) variant
    "ACT/ACT": "ACT/ACT-ICMA", "ACTUAL/ACTUAL": "ACT/ACT-ICMA", "ACT/ACTICMA": "ACT/ACT-ICMA",
    "ACTUAL/ACTUALICMA": "ACT/ACT-ICMA", "ACT/ACTISMA": "ACT/ACT-ICMA",
}
_FREQUENCIES = {"ANNUAL": 1, "ANNUALLY": 1, "YEARLY": 1, "SEMIANNUAL": 2, "SEMIANNUALLY": 2, "HALFYEARLY": 2,
                "QUARTERLY": 4, "MONTHLY": 12}


def normalize_day_count(value) -> str | None:
    if not isinstance(value, str):
        return None
    return _DAY_COUNTS.get(re.sub(r"[\s_\-()]+", "", value.upper()))


def normalize_frequency(value) -> float:
    """Coupons per year as a number (NaN if unrecognised). Accepts 2, '2', '2.0', 'Semi-Annual'."""
    if isinstance(value, str):
        word = re.sub(r"[^A-Za-z]", "", value).upper()
        if word in _FREQUENCIES:
            return float(_FREQUENCIES[word])
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")
