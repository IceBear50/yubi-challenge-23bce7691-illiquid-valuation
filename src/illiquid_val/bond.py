"""Deterministic fixed-rate bond pricing.

Conventions (documented so they can be defended):
- Coupon schedule is generated *backwards* from maturity, each date computed directly from
  maturity (``maturity - k * period``) so day-of-month never drifts (31 -> 30 -> 30 ...).
  End-of-month rule applies when maturity is a month end.
- A short first coupon (stub) when issue date is not on the regular schedule: the first coupon is
  scaled by the accrued fraction of the notional period.
- Regular coupons pay ``face * coupon_rate / frequency``.
- Accrued interest = regular coupon * accrual fraction of the current period, where the fraction
  is year_fraction(prev, settle) / year_fraction(prev, next) under the bond's day count.
- Dirty price uses street convention: PV = sum CF_k / (1 + y/f)^(w + k), with w the unaccrued
  fraction of the current period. Clean = dirty - accrued.
- Settlement exactly on a coupon date: that coupon belongs to the seller (excluded), accrued = 0.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from functools import cached_property

from scipy.optimize import brentq

from .daycount import CONVENTIONS, add_months, is_month_end, year_fraction

VALID_FREQUENCIES = (1, 2, 4, 12)


@dataclass(frozen=True)
class Bond:
    issue_date: date
    maturity: date
    coupon_rate: float  # annual, decimal (0.085 = 8.5%)
    frequency: int = 2
    face: float = 100.0
    day_count: str = "ACT/365F"

    def __post_init__(self) -> None:
        if self.maturity <= self.issue_date:
            raise ValueError("maturity must be after issue_date")
        if self.frequency not in VALID_FREQUENCIES:
            raise ValueError(f"frequency must be one of {VALID_FREQUENCIES}")
        if self.coupon_rate < 0:
            raise ValueError("coupon_rate must be non-negative")
        if self.face <= 0:
            raise ValueError("face must be positive")
        if self.day_count not in CONVENTIONS:
            raise ValueError(f"unknown day count {self.day_count!r}")

    # ------------------------------------------------------------------ schedule
    @property
    def months_per_period(self) -> int:
        return 12 // self.frequency

    @property
    def regular_coupon(self) -> float:
        return self.face * self.coupon_rate / self.frequency

    @cached_property
    def coupon_dates(self) -> tuple[date, ...]:
        """All coupon payment dates after issue, ascending (last one == maturity)."""
        eom = is_month_end(self.maturity)
        dates = []
        k = 0
        while True:
            d = add_months(self.maturity, -k * self.months_per_period, eom=eom)
            if d <= self.issue_date:
                break
            dates.append(d)
            k += 1
        return tuple(reversed(dates))

    def _notional_prev(self, idx: int) -> date:
        """Regular (notional) start of the period ending at coupon_dates[idx]."""
        eom = is_month_end(self.maturity)
        n = len(self.coupon_dates)
        return add_months(self.maturity, -(n - idx) * self.months_per_period, eom=eom)

    def _yf(self, d1: date, d2: date, ref_start: date, ref_end: date) -> float:
        return year_fraction(d1, d2, self.day_count, ref_start, ref_end, self.frequency)

    def coupon_amount(self, idx: int) -> float:
        """Coupon paid on coupon_dates[idx] (handles a short first stub)."""
        c = self.regular_coupon
        if idx == 0:
            nprev = self._notional_prev(0)
            end = self.coupon_dates[0]
            if self.issue_date > nprev:  # short stub
                frac = self._yf(self.issue_date, end, nprev, end) / self._yf(nprev, end, nprev, end)
                c *= frac
        return c

    def _period_bounds(self, settle: date) -> tuple[int, date, date]:
        """Index of next coupon strictly after settle, plus (accrual start, notional prev)."""
        if settle < self.issue_date:
            raise ValueError("settlement before issue date")
        if settle >= self.maturity:
            raise ValueError("settlement on/after maturity: bond has no remaining cash flows")
        for i, d in enumerate(self.coupon_dates):
            if d > settle:
                accrual_start = self.coupon_dates[i - 1] if i > 0 else self.issue_date
                nprev = self.coupon_dates[i - 1] if i > 0 else self._notional_prev(0)
                return i, accrual_start, nprev
        raise AssertionError("unreachable")  # pragma: no cover

    # ------------------------------------------------------------------ analytics
    def accrual_fraction(self, settle: date) -> float:
        """Fraction of the current (notional) coupon period that has accrued at settle."""
        i, start, nprev = self._period_bounds(settle)
        nxt = self.coupon_dates[i]
        return self._yf(start, settle, nprev, nxt) / self._yf(nprev, nxt, nprev, nxt)

    def accrued_interest(self, settle: date) -> float:
        return self.regular_coupon * self.accrual_fraction(settle)

    def cashflows(self, settle: date) -> list[tuple[float, float]]:
        """Remaining cash flows as (time in coupon periods from settle, amount)."""
        i, start, nprev = self._period_bounds(settle)
        nxt = self.coupon_dates[i]
        # unaccrued fraction of the current notional period
        w = self._yf(settle, nxt, nprev, nxt) / self._yf(nprev, nxt, nprev, nxt)
        flows = []
        last = len(self.coupon_dates) - 1
        for k, idx in enumerate(range(i, last + 1)):
            amt = self.coupon_amount(idx)
            if idx == last:
                amt += self.face
            flows.append((w + k, amt))
        return flows

    def dirty_price(self, ytm: float, settle: date) -> float:
        f = self.frequency
        base = 1.0 + ytm / f
        if base <= 0:
            raise ValueError("yield too negative for periodic compounding")
        return sum(amt / base**t for t, amt in self.cashflows(settle))

    def clean_price(self, ytm: float, settle: date) -> float:
        return self.dirty_price(ytm, settle) - self.accrued_interest(settle)

    def yield_from_clean(self, clean: float, settle: date, lo: float = -0.5, hi: float = 5.0) -> float:
        """Solve for yield-to-maturity. Price is strictly decreasing in yield, so the root is unique."""
        if clean <= 0:
            raise ValueError("clean price must be positive")
        target = clean + self.accrued_interest(settle)
        flows = self.cashflows(settle)
        f = self.frequency

        def g(y: float) -> float:
            b = 1.0 + y / f
            return sum(a / b**t for t, a in flows) - target

        if g(lo) * g(hi) > 0:
            raise ValueError("price outside solvable yield range [-50%, 500%]")
        return brentq(g, lo, hi, xtol=1e-12, maxiter=200)

    def modified_duration(self, ytm: float, settle: date) -> float:
        f = self.frequency
        b = 1.0 + ytm / f
        flows = self.cashflows(settle)
        pv = [a / b**t for t, a in flows]
        price = sum(pv)
        macaulay = sum((t / f) * p for (t, _), p in zip(flows, pv)) / price
        return macaulay / b

    def convexity(self, ytm: float, settle: date, h: float = 1e-4) -> float:
        p0 = self.dirty_price(ytm, settle)
        return (self.dirty_price(ytm + h, settle) + self.dirty_price(ytm - h, settle) - 2 * p0) / (p0 * h * h)

    def years_to_maturity(self, settle: date) -> float:
        return (self.maturity - settle).days / 365.25
