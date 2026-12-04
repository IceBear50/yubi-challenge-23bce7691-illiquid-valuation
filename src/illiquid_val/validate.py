"""Row-level validation of bond terms: one bad bond must never take down the whole valuation run.

File-level problems (missing columns, duplicate ids) are ambiguous and still raise. Everything that
is wrong with a *single row* sends that row to the rejected list, with every reason that applies.
"""
from __future__ import annotations

from datetime import date, datetime

import numpy as np
import pandas as pd

from .bond import VALID_FREQUENCIES
from .daycount import CONVENTIONS
from .ratings import RATING_ORD

REQUIRED_COLUMNS = ("bond_id", "issuer_id", "sector", "rating", "issue_date", "maturity",
                    "coupon_rate", "frequency", "day_count", "issue_size_cr")
MAX_TERM_YEARS = 100  # longer terms are almost certainly typos and can overflow discounting
MAX_COUPON = 1.0      # decimal; above this the file is probably quoting percent


def check_schema(df: pd.DataFrame) -> None:
    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"bonds file missing columns: {sorted(missing)}")
    if df.bond_id.dropna().duplicated().any():
        raise ValueError("duplicate bond_id in bonds file")


def _as_date(value) -> date | None:
    if isinstance(value, str):
        try:
            return date.fromisoformat(value.strip()[:10])
        except ValueError:
            return None
    if pd.isna(value):
        return None
    if isinstance(value, datetime):  # includes pandas.Timestamp
        return value.date()
    return value if isinstance(value, date) else None


def _as_number(value) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _reasons(row, issue: date | None, maturity: date | None, valuation_date: date) -> list[str]:
    out = []
    if pd.isna(row.bond_id):
        out.append("missing bond_id")
    if pd.isna(row.issuer_id):
        out.append("missing issuer_id")
    if row.rating not in RATING_ORD:
        out.append(f"unknown rating {row.rating!r}")
    if issue is None:
        out.append("missing or non-ISO issue_date")
    elif issue > valuation_date:
        out.append("not yet issued at valuation date")
    if maturity is None:
        out.append("missing or non-ISO maturity")
    elif maturity <= valuation_date:
        out.append("matured at valuation date")
    if issue is not None and maturity is not None:
        if maturity <= issue:
            out.append("maturity not after issue_date")
        elif maturity.year - issue.year > MAX_TERM_YEARS:
            out.append(f"term exceeds {MAX_TERM_YEARS} years")
    coupon = _as_number(row.coupon_rate)
    if not (np.isfinite(coupon) and 0 <= coupon <= MAX_COUPON):
        out.append("coupon_rate must be a decimal in [0, 1]")
    if _as_number(row.frequency) not in VALID_FREQUENCIES:
        out.append(f"frequency must be one of {VALID_FREQUENCIES}")
    if row.day_count not in CONVENTIONS:
        out.append(f"unknown day_count {row.day_count!r}")
    size = _as_number(row.issue_size_cr)
    if not (np.isfinite(size) and size > 0):
        out.append("issue_size_cr must be a positive number")
    return out


def validate_bonds(bonds: pd.DataFrame, valuation_date: date) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split ``bonds`` into (valid rows with normalised types, rejected rows with a ``reason``)."""
    check_schema(bonds)
    bonds = bonds.reset_index(drop=True)
    issues = [_as_date(v) for v in bonds.issue_date]
    maturities = [_as_date(v) for v in bonds.maturity]
    reasons = ["; ".join(_reasons(row, i, m, valuation_date))
               for row, i, m in zip(bonds.itertuples(index=False), issues, maturities)]
    ok = np.array([not r for r in reasons], dtype=bool)

    valid = bonds[ok].copy()
    valid["issue_date"] = pd.Series([d for d, k in zip(issues, ok) if k], index=valid.index, dtype=object)
    valid["maturity"] = pd.Series([d for d, k in zip(maturities, ok) if k], index=valid.index, dtype=object)
    for col in ("coupon_rate", "issue_size_cr"):
        valid[col] = valid[col].astype(float)
    valid["frequency"] = valid.frequency.astype(float).astype(int)

    rejected = bonds[~ok].copy()
    rejected["reason"] = [r for r in reasons if r]
    return valid.reset_index(drop=True), rejected.reset_index(drop=True)
