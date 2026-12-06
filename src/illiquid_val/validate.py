"""Row-level validation of bond terms: one bad bond must never take down the whole valuation run.

File-level problems (missing columns, duplicate ids) are ambiguous and still raise. Everything that
is wrong with a *single row* sends that row to the rejected list, with every reason that applies.
"""
from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal, InvalidOperation

import numpy as np
import pandas as pd

from .bond import VALID_FREQUENCIES
from .ratings import normalize_day_count, normalize_frequency, normalize_rating

REQUIRED_COLUMNS = ("bond_id", "issuer_id", "sector", "rating", "issue_date", "maturity",
                    "coupon_rate", "frequency", "day_count", "issue_size_cr")
MAX_TERM_YEARS = 100  # longer terms are almost certainly typos and can overflow discounting
MAX_COUPON = 1.0      # decimal; above this the file is probably quoting percent


def read_csv(path, **kwargs) -> pd.DataFrame:
    """CSV reader tolerant of Excel exports: strips a UTF-8 BOM and normalises header case and spacing."""
    df = pd.read_csv(path, encoding="utf-8-sig", **kwargs)
    df.columns = [str(c).strip().lower() for c in df.columns]
    return df


def check_schema(df: pd.DataFrame) -> None:
    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"bonds file missing columns: {sorted(missing)}")
    if df.bond_id.dropna().duplicated().any():
        raise ValueError("duplicate bond_id in bonds file")


def parse_date(value) -> date | None:
    """ISO dates first (unambiguous), then day-first formats such as 15/03/2030 or 15-Mar-2030."""
    if isinstance(value, str):
        text = value.strip()
        try:
            return date.fromisoformat(text[:10]) if text[4:5] == "-" and text[:4].isdigit() else _day_first(text)
        except ValueError:
            return _day_first(text)
    return _as_date(value)


def _day_first(text: str) -> date | None:
    ts = pd.to_datetime(text, dayfirst=True, format="mixed", errors="coerce")
    return None if pd.isna(ts) else ts.date()


def _as_date(value) -> date | None:
    if isinstance(value, str):
        return parse_date(value)
    if pd.isna(value):
        return None
    if isinstance(value, datetime):  # includes pandas.Timestamp
        return value.date()
    return value if isinstance(value, date) else None


def _as_number(value) -> float:
    """A float; '8.5%' is read as 0.085."""
    try:
        if isinstance(value, str) and value.strip().endswith("%"):
            return float(Decimal(value.strip()[:-1]) / 100)  # exact: 8.25% -> 0.0825, not 0.08250000000000002
        return float(value)
    except (TypeError, ValueError, InvalidOperation):
        return float("nan")


def _reasons(row, issue: date | None, maturity: date | None, valuation_date: date) -> list[str]:
    """Every reason this row cannot be priced (empty list = valid)."""
    out = []
    if pd.isna(row.bond_id):
        out.append("missing bond_id")
    if pd.isna(row.issuer_id):
        out.append("missing issuer_id")
    if normalize_rating(row.rating) is None:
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
    if normalize_frequency(row.frequency) not in VALID_FREQUENCIES:
        out.append(f"frequency must be one of {VALID_FREQUENCIES}")
    if normalize_day_count(row.day_count) is None:
        out.append(f"unknown day_count {row.day_count!r}")
    size = _as_number(row.issue_size_cr)
    if not (np.isfinite(size) and size > 0):
        out.append("issue_size_cr must be a positive number")
    return out


def validate_bonds(bonds: pd.DataFrame, valuation_date: date) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split ``bonds`` into (valid rows with normalised types, rejected rows with a ``reason``)."""
    check_schema(bonds)
    bonds = bonds.reset_index(drop=True)
    issues = [parse_date(v) for v in bonds.issue_date]
    maturities = [parse_date(v) for v in bonds.maturity]
    reasons = ["; ".join(_reasons(row, i, m, valuation_date))
               for row, i, m in zip(bonds.itertuples(index=False), issues, maturities)]
    ok = np.array([not r for r in reasons], dtype=bool)

    valid = bonds[ok].copy()
    valid["issue_date"] = pd.Series([d for d, k in zip(issues, ok) if k], index=valid.index, dtype=object)
    valid["maturity"] = pd.Series([d for d, k in zip(maturities, ok) if k], index=valid.index, dtype=object)
    valid["issue_size_cr"] = valid.issue_size_cr.astype(float)
    valid["coupon_rate"] = [_as_number(v) for v in valid.coupon_rate]
    valid["frequency"] = [int(normalize_frequency(v)) for v in valid.frequency]
    valid["rating"] = [normalize_rating(v) for v in valid.rating]
    valid["day_count"] = [normalize_day_count(v) for v in valid.day_count]

    rejected = bonds[~ok].copy()
    rejected["reason"] = [r for r in reasons if r]
    return valid.reset_index(drop=True), rejected.reset_index(drop=True)
