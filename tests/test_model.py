"""Statistical and structural invariants of the valuation model."""
import numpy as np
import pandas as pd
import pytest

from illiquid_val.curve import NelsonSiegelCurve
from illiquid_val.data import DEFAULT_VALUATION_DATE as VD
from illiquid_val.data import generate_universe
from illiquid_val.features import FEATURES, build_features, observed_spreads
from illiquid_val.model import (ConformalSpreadModel, MatrixPricingBaseline, conformal_quantile,
                                from_z, to_z, weighted_conformal_quantiles)

CURVE = NelsonSiegelCurve()


def _setup(seed, n_issuers=900, **kw):
    b, tr, tru, _ = generate_universe(n_issuers=n_issuers, seed=seed, **kw)
    s = observed_spreads(b, tr, VD, CURVE)
    st = observed_spreads(b, tru, VD, CURVE)
    F = build_features(b, s, VD, CURVE)
    return b, s, st, F.loc[s.index], F.loc[st.index]


@pytest.fixture(scope="module")
def fitted():
    b, s, st, Xl, Xt = _setup(seed=11)
    m = ConformalSpreadModel(seed=0).fit(Xl, s, Xt)
    return m, s, st, Xl, Xt


# ---------------------------------------------------------------- conformal math
def test_conformal_quantile_rank():
    scores = np.arange(1, 20, dtype=float)  # n = 19, alpha = .1 -> ceil(20*.9)=18th smallest
    assert conformal_quantile(scores, 0.1) == 18.0


def test_conformal_quantile_too_few_points_is_infinite():
    assert conformal_quantile(np.array([1.0, 2.0, 3.0]), 0.05) == np.inf


def test_weighted_quantile_equals_unweighted_with_uniform_weights():
    rng = np.random.default_rng(0)
    s = rng.normal(size=500)
    q = weighted_conformal_quantiles(s, np.ones(500), np.ones(7), 0.1)
    assert np.allclose(q, conformal_quantile(s, 0.1))


def test_weighted_quantile_infinite_when_test_weight_dominates():
    s = np.arange(10, dtype=float)
    q = weighted_conformal_quantiles(s, np.ones(10), np.array([1e6]), 0.1)
    assert np.isinf(q[0])


def test_transform_round_trip_and_domain():
    x = np.array([-49.0, 0.0, 35.5, 2500.0])
    assert np.allclose(from_z(to_z(x)), x)
    with pytest.raises(ValueError):
        to_z(np.array([-100.0]))


# ---------------------------------------------------------------- structural invariants
def test_interval_ordering_and_finiteness(fitted):
    m, s, st, Xl, Xt = fitted
    for weighted in (True, False):
        p = m.predict(Xt, weighted=weighted)
        assert (p.spread_lo <= p.spread + 1e-9).all() and (p.spread <= p.spread_hi + 1e-9).all()
        assert np.isfinite(p.spread).all() and (p.spread_lo > -100).all()


def test_intervals_nested_in_alpha(fitted):
    m, _, _, _, Xt = fitted
    wide, narrow = m.predict(Xt, alpha=0.05), m.predict(Xt, alpha=0.3)
    assert (wide.spread_lo <= narrow.spread_lo + 1e-9).all()
    assert (wide.spread_hi >= narrow.spread_hi - 1e-9).all()


def test_deterministic_given_seed():
    _, s, _, Xl, Xt = _setup(seed=5, n_issuers=400)
    a = ConformalSpreadModel(seed=3).fit(Xl, s, Xt).predict(Xt)
    b = ConformalSpreadModel(seed=3).fit(Xl, s, Xt).predict(Xt)
    pd.testing.assert_frame_equal(a, b)


def test_no_label_leakage_in_features():
    """A traded bond's own spread must not appear in its own comparable features."""
    b, tr, _, _ = generate_universe(n_issuers=300, seed=2)
    s = observed_spreads(b, tr, VD, CURVE)
    F1 = build_features(b, s, VD, CURVE)
    victim = s.index[0]
    s2 = s.copy()
    s2[victim] = s2[victim] + 500.0
    F2 = build_features(b, s2, VD, CURVE)
    pd.testing.assert_series_equal(F1.loc[victim], F2.loc[victim])


def test_rejects_bad_inputs(fitted):
    m, s, st, Xl, Xt = fitted
    with pytest.raises(ValueError):
        ConformalSpreadModel(alpha=1.5).fit(Xl, s)
    with pytest.raises(ValueError):
        ConformalSpreadModel().fit(Xl.iloc[:20], s)
    with pytest.raises(RuntimeError):
        ConformalSpreadModel().predict(Xt)
    with pytest.raises(ValueError):
        ConformalSpreadModel(shift_correction=False).fit(Xl, s).predict(Xt, weighted=True)


# ---------------------------------------------------------------- statistical guarantees
@pytest.mark.parametrize("seed", [21, 22, 23])
def test_marginal_coverage_on_illiquid_targets(seed):
    """Weighted CQR must deliver ~90% coverage on bonds that never traded (out of sample)."""
    _, s, st, Xl, Xt = _setup(seed)
    p = ConformalSpreadModel(seed=seed).fit(Xl, s, Xt).predict(Xt)
    y = st.loc[Xt.index]
    cov = ((y >= p.spread_lo) & (y <= p.spread_hi)).mean()
    # 1800 targets -> sampling sd ~0.7pp; tolerance covers that plus weight-estimation error
    assert 0.87 <= cov <= 0.95, cov


def test_beats_matrix_pricing(fitted):
    m, s, st, Xl, Xt = fitted
    y = st.loc[Xt.index]
    p = m.predict(Xt)
    base = MatrixPricingBaseline().fit(Xl, s).predict(Xt)
    assert (y - p.spread).abs().mean() < 0.85 * (y - base.spread).abs().mean()
    assert (p.spread_hi - p.spread_lo).median() < (base.spread_hi - base.spread_lo).median()


# ---------------------------------------------------------------- adversarial / edge inputs
def test_unseen_sector_and_no_comparables_still_valued(fitted):
    m, _, _, _, Xt = fitted
    X = Xt.head(5).copy()
    X["sector_code"] = np.nan            # sector never seen in training
    X[["iss_n", "peer_n"]] = 0.0
    X[["iss_mean_spread", "iss_tenor_gap", "iss_nearest_spread", "peer_mean_spread"]] = np.nan
    p = m.predict(X)
    assert np.isfinite(p.spread).all() and (p.spread_lo <= p.spread_hi).all()


def test_extreme_out_of_range_features_do_not_crash(fitted):
    m, _, _, _, Xt = fitted
    X = Xt.head(3).copy()
    X["tenor"] = [0.01, 40.0, 100.0]
    X["log_size"] = [-5.0, 15.0, 0.0]
    X["coupon_spread_bps"] = [-500.0, 3000.0, 0.0]
    p = m.predict(X)
    assert (p.spread_lo <= p.spread).all() and (p.spread <= p.spread_hi).all()


def test_robust_to_fat_finger_prints():
    """5% fat-finger trades in training must not destroy coverage (CQR + median loss)."""
    _, s, st, Xl, Xt = _setup(seed=31, fat_finger_rate=0.05)
    p = ConformalSpreadModel(seed=0).fit(Xl, s, Xt).predict(Xt)
    y = st.loc[Xt.index]
    assert ((y >= p.spread_lo) & (y <= p.spread_hi)).mean() >= 0.85


def test_features_have_expected_columns(fitted):
    _, _, _, Xl, _ = fitted
    assert list(Xl.columns) == FEATURES
