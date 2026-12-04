from datetime import date

import numpy as np
import pytest

from illiquid_val.bond import Bond
from illiquid_val.daycount import add_months, day_count, year_fraction


# ----------------------------------------------------------------- day counts
def test_30_360_us_rules():
    assert day_count(date(2024, 1, 31), date(2024, 3, 1), "30/360") == 31  # D1->30, D2 stays 1
    assert day_count(date(2024, 1, 30), date(2024, 3, 31), "30/360") == 60  # D1=30 so D2 capped
    assert day_count(date(2024, 1, 15), date(2024, 3, 31), "30/360") == 76  # D2 not capped


def test_30e_360_caps_both():
    assert day_count(date(2024, 1, 15), date(2024, 3, 31), "30E/360") == 75


def test_act_conventions_leap_year():
    assert year_fraction(date(2024, 1, 1), date(2025, 1, 1), "ACT/365F") == pytest.approx(366 / 365)
    assert year_fraction(date(2024, 1, 1), date(2025, 1, 1), "ACT/360") == pytest.approx(366 / 360)


def test_icma_full_period_is_one_over_frequency():
    s, e = date(2024, 2, 15), date(2024, 8, 15)
    assert year_fraction(s, e, "ACT/ACT-ICMA", s, e, 2) == pytest.approx(0.5)


def test_unknown_convention_rejected():
    with pytest.raises(ValueError):
        day_count(date(2024, 1, 1), date(2024, 2, 1), "ACT/999")


def test_add_months_eom_rule():
    assert add_months(date(2024, 2, 29), 6, eom=True) == date(2024, 8, 31)
    assert add_months(date(2024, 8, 31), -6, eom=True) == date(2024, 2, 29)
    assert add_months(date(2024, 8, 31), -6, eom=False) == date(2024, 2, 29)  # clamped
    assert add_months(date(2024, 3, 15), -3) == date(2023, 12, 15)


# ----------------------------------------------------------------- schedules
def test_schedule_no_day_drift_from_31st():
    b = Bond(date(2020, 3, 31), date(2025, 3, 31), 0.08, frequency=4)
    assert all(d.day == 30 or d.day == 31 for d in b.coupon_dates)
    assert date(2024, 9, 30) in b.coupon_dates and date(2024, 12, 31) in b.coupon_dates
    assert b.coupon_dates[-1] == b.maturity
    assert len(b.coupon_dates) == 20


def test_short_first_stub_coupon_is_scaled():
    b = Bond(date(2024, 5, 15), date(2027, 8, 15), 0.10, frequency=2, day_count="ACT/ACT-ICMA")
    assert b.coupon_dates[0] == date(2024, 8, 15)
    stub = b.coupon_amount(0)
    assert 0 < stub < b.regular_coupon
    # notional period 2024-02-15 -> 2024-08-15 is 182 days (leap Feb); stub accrues 92 of them
    assert stub == pytest.approx(5.0 * 92 / 182)


# ----------------------------------------------------------------- pricing invariants
CONVS = ["30/360", "30E/360", "ACT/360", "ACT/365F", "ACT/ACT-ICMA"]


@pytest.mark.parametrize("dc", CONVS)
@pytest.mark.parametrize("freq", [1, 2, 4])
def test_par_bond_on_coupon_date_prices_at_par(dc, freq):
    b = Bond(date(2020, 1, 15), date(2030, 1, 15), 0.075, frequency=freq, day_count=dc)
    settle = b.coupon_dates[3]
    assert b.accrued_interest(settle) == pytest.approx(0.0, abs=1e-12)
    assert b.clean_price(0.075, settle) == pytest.approx(100.0, abs=1e-9)


@pytest.mark.parametrize("dc", CONVS)
def test_price_yield_round_trip(dc):
    b = Bond(date(2021, 6, 30), date(2033, 6, 30), 0.0915, frequency=2, day_count=dc)
    settle = date(2026, 11, 3)
    for y in [-0.01, 0.0, 0.03, 0.0915, 0.2, 1.5]:
        p = b.clean_price(y, settle)
        assert b.yield_from_clean(p, settle) == pytest.approx(y, abs=1e-9)


def test_price_strictly_decreasing_and_convex_in_yield():
    b = Bond(date(2022, 1, 1), date(2035, 1, 1), 0.08)
    s = date(2026, 12, 4)
    ys = np.linspace(-0.02, 0.4, 60)
    ps = np.array([b.dirty_price(y, s) for y in ys])
    assert np.all(np.diff(ps) < 0)
    assert np.all(np.diff(ps, 2) > 0)


def test_zero_coupon_matches_closed_form():
    b = Bond(date(2024, 1, 1), date(2029, 1, 1), 0.0, frequency=1, day_count="ACT/ACT-ICMA")
    s = date(2024, 1, 1)
    assert b.dirty_price(0.07, s) == pytest.approx(100 / 1.07**5, rel=1e-12)


def test_dirty_price_continuous_across_coupon_date():
    """Clean price must not jump when a coupon is paid (dirty drops by the coupon)."""
    b = Bond(date(2020, 1, 15), date(2030, 1, 15), 0.09, frequency=2, day_count="ACT/ACT-ICMA")
    cd = date(2025, 7, 15)
    before, after = date(2025, 7, 14), cd
    assert abs(b.clean_price(0.09, before) - b.clean_price(0.09, after)) < 0.01


def test_accrued_interest_mid_period():
    b = Bond(date(2024, 1, 15), date(2029, 1, 15), 0.08, frequency=2, day_count="30/360")
    assert b.accrued_interest(date(2024, 4, 15)) == pytest.approx(4.0 * 90 / 180)


def test_duration_matches_finite_difference():
    b = Bond(date(2022, 3, 1), date(2032, 3, 1), 0.085)
    s, y, h = date(2026, 12, 4), 0.09, 1e-6
    fd = -(b.dirty_price(y + h, s) - b.dirty_price(y - h, s)) / (2 * h * b.dirty_price(y, s))
    assert b.modified_duration(y, s) == pytest.approx(fd, rel=1e-6)
    assert b.convexity(y, s) > 0


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(issue_date=date(2025, 1, 1), maturity=date(2024, 1, 1), coupon_rate=0.05),
        dict(issue_date=date(2024, 1, 1), maturity=date(2030, 1, 1), coupon_rate=-0.01),
        dict(issue_date=date(2024, 1, 1), maturity=date(2030, 1, 1), coupon_rate=0.05, frequency=3),
        dict(issue_date=date(2024, 1, 1), maturity=date(2030, 1, 1), coupon_rate=0.05, day_count="X"),
    ],
)
def test_invalid_bonds_rejected(kwargs):
    with pytest.raises(ValueError):
        Bond(**kwargs)


def test_settlement_outside_life_rejected():
    b = Bond(date(2024, 1, 1), date(2026, 1, 1), 0.05)
    with pytest.raises(ValueError):
        b.clean_price(0.05, date(2023, 12, 31))
    with pytest.raises(ValueError):
        b.clean_price(0.05, date(2026, 1, 1))


def test_nonpositive_price_rejected():
    b = Bond(date(2024, 1, 1), date(2030, 1, 1), 0.05)
    with pytest.raises(ValueError):
        b.yield_from_clean(0.0, date(2025, 1, 1))
