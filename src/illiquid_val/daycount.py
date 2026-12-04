"""Day-count conventions.

All functions are pure and deterministic. Dates are ``datetime.date``.

Supported conventions
---------------------
- ``30/360``      : US bond basis (ISDA 30/360). D1 capped at 30; D2 capped at 30 only if D1 is 30.
- ``30E/360``     : Eurobond basis. Both D1 and D2 capped at 30.
- ``ACT/360``     : actual days / 360.
- ``ACT/365F``    : actual days / 365 (fixed), the common Indian corporate-bond convention.
- ``ACT/ACT-ICMA``: actual days / (frequency * actual days in the reference coupon period).
"""
from __future__ import annotations

import calendar
from datetime import date

CONVENTIONS = ("30/360", "30E/360", "ACT/360", "ACT/365F", "ACT/ACT-ICMA")


def _days_30_360(d1: date, d2: date, european: bool) -> int:
    y1, m1, dd1 = d1.year, d1.month, d1.day
    y2, m2, dd2 = d2.year, d2.month, d2.day
    if european:
        dd1 = min(dd1, 30)
        dd2 = min(dd2, 30)
    else:
        dd1 = min(dd1, 30)
        if dd1 == 30:
            dd2 = min(dd2, 30)
    return 360 * (y2 - y1) + 30 * (m2 - m1) + (dd2 - dd1)


def day_count(d1: date, d2: date, convention: str) -> int:
    """Number of days between d1 and d2 under the convention's day-counting rule."""
    if convention == "30/360":
        return _days_30_360(d1, d2, european=False)
    if convention == "30E/360":
        return _days_30_360(d1, d2, european=True)
    if convention in ("ACT/360", "ACT/365F", "ACT/ACT-ICMA"):
        return (d2 - d1).days
    raise ValueError(f"Unknown day-count convention: {convention!r}")


def year_fraction(
    d1: date,
    d2: date,
    convention: str,
    ref_start: date | None = None,
    ref_end: date | None = None,
    frequency: int | None = None,
) -> float:
    """Year fraction between d1 and d2.

    ACT/ACT-ICMA needs the reference coupon period (ref_start, ref_end) and the coupon frequency.
    """
    if d2 < d1:
        raise ValueError("d2 must not be before d1")
    if convention in ("30/360", "30E/360", "ACT/360"):
        return day_count(d1, d2, convention) / 360.0
    if convention == "ACT/365F":
        return (d2 - d1).days / 365.0
    if convention == "ACT/ACT-ICMA":
        if ref_start is None or ref_end is None or not frequency:
            raise ValueError("ACT/ACT-ICMA requires ref_start, ref_end and frequency")
        period_days = (ref_end - ref_start).days
        if period_days <= 0:
            raise ValueError("Reference period must be positive")
        return (d2 - d1).days / (frequency * period_days)
    raise ValueError(f"Unknown day-count convention: {convention!r}")


def is_month_end(d: date) -> bool:
    return d.day == calendar.monthrange(d.year, d.month)[1]


def add_months(d: date, months: int, eom: bool = False) -> date:
    """Shift a date by whole months, clamping to month end.

    If ``eom`` is True and ``d`` is a month end, the result is forced to the month end too
    (the standard end-of-month rule for coupon schedules).
    """
    total = d.year * 12 + (d.month - 1) + months
    y, m = divmod(total, 12)
    m += 1
    last = calendar.monthrange(y, m)[1]
    if eom and is_month_end(d):
        return date(y, m, last)
    return date(y, m, min(d.day, last))
