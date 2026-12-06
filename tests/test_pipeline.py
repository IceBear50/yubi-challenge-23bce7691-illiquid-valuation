"""End-to-end and I/O edge cases."""
import codecs
import json
from datetime import timedelta
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from illiquid_val.cli import main
from illiquid_val.curve import NelsonSiegelCurve, fit_nelson_siegel, load_curve
from illiquid_val.data import DEFAULT_VALUATION_DATE as VD
from illiquid_val.data import generate_universe, load_bonds, write_universe
from illiquid_val.features import build_features, observed_spreads
from illiquid_val.model import ConformalSpreadModel, effective_sample_size
from illiquid_val.pipeline import MIN_ESS, VALUATION_COLUMNS, value_portfolio, wilson_interval
from illiquid_val.validate import validate_bonds


@pytest.fixture(scope="module")
def universe():
    return generate_universe(n_issuers=500, seed=4)


def test_cli_demo_end_to_end(tmp_path):
    rc = main(["demo", "--data", str(tmp_path / "d"), "--out", str(tmp_path / "o"), "--issuers", "400"])
    assert rc == 0
    v = pd.read_csv(tmp_path / "o" / "valuations.csv")
    metrics = json.loads((tmp_path / "o" / "metrics.json").read_text())
    assert len(v) == metrics["timings"]["n_targets"] > 0
    assert "evaluation" in metrics


def test_price_interval_invariants(universe):
    bonds, trades, _, _ = universe
    v = value_portfolio(bonds, trades, VD).valuations
    assert (v.price_lo <= v.clean_price + 1e-9).all()
    assert (v.clean_price <= v.price_hi + 1e-9).all()
    assert (v.price_lo >= 0).all()
    # every non-traded bond is valued exactly once; no traded bond is re-valued
    assert v.bond_id.is_unique
    assert set(v.bond_id) == set(bonds.bond_id) - set(trades.bond_id)
    assert (v.mod_duration > 0).all() and np.isfinite(v.ytm).all()


def test_duplicate_and_garbage_trades_are_handled(universe):
    bonds, trades, _, _ = universe
    dirty = pd.concat([
        trades,
        trades.head(20).assign(clean_price=lambda d: d.clean_price + 0.01),  # duplicate prints
        pd.DataFrame({"bond_id": ["NOPE1", trades.bond_id[0]], "clean_price": [100.0, np.nan]}),
        pd.DataFrame({"bond_id": [trades.bond_id[1]], "clean_price": [-5.0]}),
    ])
    s = observed_spreads(bonds, dirty, VD, NelsonSiegelCurve())
    assert s.index.is_unique and np.isfinite(s).all()
    assert "NOPE1" not in s.index


def test_load_bonds_validates_schema(tmp_path, universe):
    bonds = universe[0]
    bonds.drop(columns=["rating"]).to_csv(tmp_path / "a.csv", index=False)
    with pytest.raises(ValueError, match="missing columns"):
        load_bonds(tmp_path / "a.csv")
    pd.concat([bonds, bonds.head(1)]).to_csv(tmp_path / "b.csv", index=False)
    with pytest.raises(ValueError, match="duplicate"):
        load_bonds(tmp_path / "b.csv")


def test_generated_csv_round_trip(tmp_path):
    write_universe(tmp_path, n_issuers=50, seed=1)
    valid, rejected = validate_bonds(load_bonds(tmp_path / "bonds.csv"), VD)
    assert len(valid) > 0 and rejected.empty and valid.maturity.map(lambda d: d > VD).all()


# ---------------------------------------------------------------- bad rows never sink the run
@pytest.fixture(scope="module")
def small_universe():
    return generate_universe(n_issuers=150, seed=4)


BAD_ROWS = [
    ("maturity", VD - timedelta(days=10), "matured"),
    ("maturity", VD, "matured"),
    ("maturity", "not-a-date", "non-ISO maturity"),
    ("maturity", VD + timedelta(days=365 * 400), "term exceeds"),
    ("issue_date", VD + timedelta(days=10), "not yet issued"),
    ("issue_date", None, "issue_date"),
    ("coupon_rate", np.nan, "coupon_rate"),
    ("coupon_rate", 8.5, "coupon_rate"),  # percent instead of decimal
    ("coupon_rate", -0.01, "coupon_rate"),
    ("frequency", 3, "frequency"),
    ("day_count", "XYZ/999", "unknown day_count"),
    ("rating", "ZZZ", "unknown rating"),
    ("issue_size_cr", 0.0, "issue_size_cr"),
    ("issuer_id", None, "issuer_id"),
]


def _corrupt(bonds, index, column, value):
    out = bonds.copy()
    out[column] = out[column].astype(object)
    out.loc[index, column] = value
    return out


@pytest.mark.parametrize("column,value,reason", BAD_ROWS)
def test_one_bad_bond_is_rejected_and_the_rest_are_valued(small_universe, column, value, reason):
    bonds, trades, _, _ = small_universe
    victim = bonds.index[~bonds.bond_id.isin(trades.bond_id)][0]
    res = value_portfolio(_corrupt(bonds, victim, column, value), trades, VD)
    assert list(res.rejected.bond_id) == [bonds.bond_id[victim]]
    assert reason in res.rejected.reason.iloc[0]
    assert set(res.valuations.bond_id) == set(bonds.bond_id) - set(trades.bond_id) - {bonds.bond_id[victim]}
    assert np.isfinite(res.valuations[["clean_price", "price_lo", "price_hi"]].to_numpy(float)).all()


def test_bad_traded_bond_is_rejected_and_its_trade_ignored(universe):
    bonds, trades, _, _ = universe
    victim = bonds.index[bonds.bond_id == trades.bond_id[0]][0]
    res = value_portfolio(_corrupt(bonds, victim, "maturity", VD), trades, VD)
    assert trades.bond_id[0] not in res.train_spreads.index
    assert len(res.rejected) == 1


def test_all_reasons_reported(universe):
    bad = _corrupt(universe[0].head(1), 0, "rating", "ZZZ")
    bad = _corrupt(bad, 0, "frequency", 5)
    valid, rejected = validate_bonds(bad, VD)
    assert valid.empty
    assert "rating" in rejected.reason[0] and "frequency" in rejected.reason[0]


def test_every_bond_traded_gives_empty_valuations(universe):
    bonds, trades, _, _ = universe
    v = value_portfolio(bonds[bonds.bond_id.isin(trades.bond_id)], trades, VD).valuations
    assert v.empty and list(v.columns) == VALUATION_COLUMNS


def test_no_trades_fails_with_clear_message(universe):
    bonds, trades, _, _ = universe
    with pytest.raises(ValueError, match="at least 50 traded bonds"):
        value_portfolio(bonds, trades.head(0), VD)


def test_text_price_is_dropped(universe):
    bonds, trades, _, _ = universe
    dirty = trades.astype({"clean_price": object})
    dirty.loc[0, "clean_price"] = "N/A"
    s = observed_spreads(validate_bonds(bonds, VD)[0], dirty, VD, NelsonSiegelCurve())
    assert dirty.bond_id[0] not in s.index and len(s) == len(trades) - 1


# ---------------------------------------------------------------- files, determinism
def test_cli_on_external_data_without_truth_and_with_bad_rows(tmp_path):
    write_universe(tmp_path / "d", n_issuers=200, seed=3)
    (tmp_path / "d" / "truth.csv").unlink()
    bonds = pd.read_csv(tmp_path / "d" / "bonds.csv").astype({"maturity": object, "coupon_rate": object})
    bonds.loc[0, "maturity"] = "31/31/2030"
    bonds.loc[1, "coupon_rate"] = "abc"
    bonds.to_csv(tmp_path / "d" / "bonds.csv", index=False)
    assert main(["value", "--data", str(tmp_path / "d"), "--out", str(tmp_path / "o")]) == 0
    metrics = json.loads((tmp_path / "o" / "metrics.json").read_text())
    assert "evaluation" not in metrics and metrics["timings"]["n_rejected"] == 2
    rejected = pd.read_csv(tmp_path / "o" / "rejected.csv")
    assert set(rejected.bond_id) == set(bonds.bond_id[:2])


def test_same_seed_gives_byte_identical_output(tmp_path):
    write_universe(tmp_path / "d", n_issuers=300, seed=9)
    for name in ("a", "b"):
        assert main(["value", "--data", str(tmp_path / "d"), "--out", str(tmp_path / name)]) == 0
    for f in ("valuations.csv", "rejected.csv"):
        assert (tmp_path / "a" / f).read_bytes() == (tmp_path / "b" / f).read_bytes()


# ---------------------------------------------------------------- statistical claims, end to end
@pytest.mark.slow
def test_price_interval_coverage_end_to_end():
    """The headline claim is about prices; average over universes to damp sampling noise."""
    coverage = []
    for seed in (51, 52, 53):
        bonds, trades, truth, _ = generate_universe(n_issuers=900, seed=seed)
        v = value_portfolio(bonds, trades, VD, seed=seed).valuations.set_index("bond_id")
        y = truth.set_index("bond_id").clean_price.loc[v.index]
        coverage.append(((y >= v.price_lo) & (y <= v.price_hi)).mean())
    assert 0.86 <= np.mean(coverage) <= 0.95, coverage


@pytest.mark.slow
def test_shift_correction_improves_coverage_under_strong_selection_bias():
    """With selection bias doubled, weighting must help on average (not in every single universe)."""
    curve, weighted, unweighted = NelsonSiegelCurve(), [], []
    for seed in range(40, 48):
        bonds, trades, truth, _ = generate_universe(n_issuers=900, seed=seed, selection_strength=2.0)
        s = observed_spreads(bonds, trades, VD, curve)
        y = observed_spreads(bonds, truth, VD, curve)
        F = build_features(bonds, s, VD, curve)
        X = F.loc[y.index]
        m = ConformalSpreadModel(seed=seed).fit(F.loc[s.index], s, X)
        for flag, bucket in ((True, weighted), (False, unweighted)):
            p = m.predict(X, weighted=flag)
            bucket.append(((y >= p.spread_lo) & (y <= p.spread_hi)).mean())
    assert np.mean(weighted) >= 0.87, weighted
    assert np.mean(weighted) - np.mean(unweighted) >= 0.008, (weighted, unweighted)


# ---------------------------------------------------------------- bad prints and benchmark curve
def test_one_impossible_print_does_not_stop_the_run(small_universe):
    """A price far above what any plausible spread allows used to abort the whole valuation."""
    bonds, trades, _, _ = small_universe
    maturity = bonds.set_index("bond_id").maturity
    victim = min(trades.bond_id, key=lambda i: maturity[i])  # shortest bond: most sensitive
    bad = trades.copy()
    bad.loc[bad.bond_id == victim, "clean_price"] = 130.0
    res = value_portfolio(bonds, bad, VD)
    assert victim not in res.train_spreads.index
    assert victim in set(res.valuations.bond_id)  # still gets a model price


TENORS = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 30], dtype=float)
LOW_RATES = NelsonSiegelCurve(0.040, -0.008, 0.006, 2.5)


@pytest.mark.parametrize("market", [NelsonSiegelCurve(), LOW_RATES, NelsonSiegelCurve(0.060, 0.025, -0.010, 1.5)])
def test_curve_fit_recovers_the_market_curve(market):
    fitted, rmse = fit_nelson_siegel(TENORS, market.yield_at(TENORS))
    grid = np.linspace(0.1, 30, 100)
    assert rmse < 0.01
    assert np.max(np.abs(fitted.yield_at(grid) - market.yield_at(grid))) < 1e-6


@pytest.mark.parametrize("rows,message", [
    ("1,0.06\n2,0.065\n3,0.07", "at least 4"),
    ("1,6.0\n2,6.5\n3,7.0\n5,7.1", "decimals"),
    ("-1,0.06\n2,0.065\n3,0.07\n5,0.071", "positive"),
    ("1,abc\n2,0.065\n3,0.07\n5,0.071", "finite"),
])
def test_bad_curve_file_is_rejected(tmp_path, rows, message):
    (tmp_path / "curve.csv").write_text("tenor_years,yield\n" + rows + "\n")
    with pytest.raises(ValueError, match=message):
        load_curve(tmp_path / "curve.csv")


def test_curve_file_makes_a_low_rate_market_work(tmp_path):
    write_universe(tmp_path / "d", n_issuers=200, seed=6, curve=LOW_RATES)
    args = ["value", "--data", str(tmp_path / "d"), "--out", str(tmp_path / "o")]
    assert main(args) == 0
    info = json.loads((tmp_path / "o" / "metrics.json").read_text())["curve"]
    assert info["source"] == "curve.csv" and info["beta0"] == pytest.approx(0.040, abs=1e-6)
    (tmp_path / "d" / "curve.csv").unlink()  # the default curve is far too high for this market
    with pytest.raises(ValueError, match="supply curve.csv"):
        main(args)


# ---------------------------------------------------------------- messy spellings, ESS, Wilson
def test_messy_spellings_give_identical_valuations(small_universe):
    """Same bonds written the way term sheets write them must be valued exactly as the clean file."""
    bonds, trades, _, _ = small_universe
    messy = bonds.copy()
    messy["rating"] = messy.rating.map(lambda r: f"[ICRA]{r} (CE)")
    messy["day_count"] = messy.day_count.map({"ACT/365F": "Actual/365 (Fixed)", "ACT/ACT-ICMA": "ACT/ACT",
                                              "30/360": "30U/360", "ACT/360": "actual/360",
                                              "30E/360": "Eurobond basis"})
    messy["frequency"] = messy.frequency.map({1: "Annual", 2: "Semi-Annual", 4: "Quarterly", 12: "Monthly"})
    messy["coupon_rate"] = messy.coupon_rate.map(lambda c: f"{Decimal(repr(c)) * 100}%")  # exact, no rounding
    clean = value_portfolio(bonds, trades, VD).valuations
    got = value_portfolio(messy, trades, VD).valuations
    pd.testing.assert_frame_equal(clean, got, atol=1e-6, rtol=1e-9)


def test_wilson_interval_matches_reference_values():
    lo, hi = wilson_interval(90, 100)
    assert (lo, hi) == pytest.approx((0.8256, 0.9448), abs=1e-4)
    assert wilson_interval(0, 50)[0] == 0.0 and wilson_interval(50, 50)[1] == 1.0
    assert np.isnan(wilson_interval(0, 0)).all()


def test_wilson_interval_narrows_with_sample_size():
    small, large = wilson_interval(90, 100), wilson_interval(900, 1000)
    assert (large[1] - large[0]) < (small[1] - small[0]) / 2


def test_effective_sample_size_formula():
    ones = np.ones(10)
    assert effective_sample_size(ones, np.array([1.0]))[0] == pytest.approx(11.0)  # equal weights: n + 1
    assert effective_sample_size(ones, np.array([1e6]))[0] == pytest.approx(1.0, abs=1e-3)  # one weight dominates
    skewed = effective_sample_size(np.r_[np.ones(9), 50.0], np.array([1.0]))[0]
    assert 1.0 < skewed < 11.0


def test_valuations_report_ess_and_flag(universe):
    bonds, trades, _, _ = universe
    v = value_portfolio(bonds, trades, VD).valuations
    assert np.isfinite(v.calib_ess).all() and (v.calib_ess > 0).all()
    assert (v.low_ess == (v.calib_ess < MIN_ESS)).all()


def test_ess_is_exact_calibration_size_without_weights(universe):
    bonds, trades, _, _ = universe
    res = value_portfolio(bonds, trades, VD, shift_correction=False)
    assert (res.valuations.calib_ess == res.model.n_cal_).all()


def test_metrics_carry_coverage_interval(tmp_path):
    assert main(["demo", "--data", str(tmp_path / "d"), "--out", str(tmp_path / "o"), "--issuers", "300"]) == 0
    ev = json.loads((tmp_path / "o" / "metrics.json").read_text())["evaluation"]
    for m in (*ev["spread_bps"].values(), ev["price"]):
        lo, hi = m["coverage_ci95"]
        assert 0 <= lo <= m["coverage"] <= hi <= 1


def test_excel_style_files_give_identical_valuations(tmp_path):
    """BOM, shouting headers, padded ids and dd/mm/yyyy dates must not change a single output byte."""
    write_universe(tmp_path / "clean", n_issuers=150, seed=8)
    messy = tmp_path / "messy"
    messy.mkdir()
    bonds = pd.read_csv(tmp_path / "clean" / "bonds.csv", dtype=str)
    for col in ("issue_date", "maturity"):
        bonds[col] = pd.to_datetime(bonds[col]).dt.strftime("%d/%m/%Y")
    bonds["bond_id"] = " " + bonds.bond_id + " "
    bonds.columns = [c.upper() + " " for c in bonds.columns]
    trades = pd.read_csv(tmp_path / "clean" / "trades.csv", dtype=str)
    trades["bond_id"] = " " + trades.bond_id + " "
    trades.columns = ["Bond_ID", "Clean_Price"]
    bonds.to_csv(messy / "bonds.csv", index=False, encoding="utf-8-sig")
    trades.to_csv(messy / "trades.csv", index=False, encoding="utf-8-sig")
    (messy / "curve.csv").write_bytes(codecs.BOM_UTF8 + (tmp_path / "clean" / "curve.csv").read_bytes())
    for name in ("clean", "messy"):
        assert main(["value", "--data", str(tmp_path / name), "--out", str(tmp_path / ("out_" + name))]) == 0
    a = (tmp_path / "out_clean" / "valuations.csv").read_bytes()
    assert a == (tmp_path / "out_messy" / "valuations.csv").read_bytes()
    assert (tmp_path / "out_messy" / "rejected.csv").read_text().strip() == (tmp_path / "out_clean" / "rejected.csv").read_text().strip()
