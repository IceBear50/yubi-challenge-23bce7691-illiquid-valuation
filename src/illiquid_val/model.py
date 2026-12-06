"""Spread inference with distribution-free uncertainty.

Pipeline
--------
1. Target transform  z = log(spread_bps + SHIFT). Spreads are multiplicative / heteroscedastic
   (a BB bond's uncertainty is much wider than AAA's); log space makes the residuals closer to
   homoscedastic. The transform is strictly monotone, so an interval in z maps exactly to an
   interval in spread and (since price is strictly decreasing in spread) to an interval in price.
   Coverage is therefore preserved end-to-end.
2. Gradient-boosted median (point) + lower/upper quantile regressors on a *proper training* split.
3. Conformalized Quantile Regression (Romano et al., 2019) on a held-out *calibration* split:
       score_i = max(q_lo(x_i) - z_i, z_i - q_hi(x_i))
       interval(x) = [q_lo(x) - qhat, q_hi(x) + qhat]
   With exchangeable data: P(z in interval) >= 1 - alpha (finite-sample, model-agnostic).
4. Covariate-shift correction (Tibshirani et al., 2019, "Conformal prediction under covariate
   shift"). Bonds that did NOT trade are systematically older / smaller / riskier than bonds that
   did, so exchangeability between calibration rows and targets is violated. We estimate the
   likelihood ratio w(x) = dP_target/dP_traded with a probabilistic classifier and use a
   per-target weighted quantile of the calibration scores.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import CATEGORICAL, FEATURES, MIN_SPREAD_BPS, TENOR_BUCKETS

SHIFT = -MIN_SPREAD_BPS  # bps; lower spreads are filtered out earlier, so z is always defined
W_CLIP = (0.02, 50.0)   # bound on likelihood-ratio weights (documented trade-off: variance vs bias)


def to_z(spread_bps):
    s = np.asarray(spread_bps, dtype=float)
    if np.any(s <= -SHIFT):
        raise ValueError(f"spread must exceed {-SHIFT} bps")
    return np.log(s + SHIFT)


def from_z(z):
    return np.exp(np.asarray(z, dtype=float)) - SHIFT


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Unweighted split-conformal quantile: the ceil((n+1)(1-alpha))-th smallest score."""
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    if k > n:
        return np.inf  # not enough calibration points for this alpha
    return float(np.sort(scores)[k - 1])


def weighted_conformal_quantiles(scores: np.ndarray, w_cal: np.ndarray, w_test: np.ndarray,
                                 alpha: float) -> np.ndarray:
    """Per-test-point weighted quantile (Tibshirani et al. 2019, Cor. 1), vectorised.

    The test point contributes mass w_test at +inf. qhat(x) = inf{s : sum_{s_i<=s} p_i >= 1-alpha}.
    """
    order = np.argsort(scores)
    s_sorted = scores[order]
    cum = np.cumsum(w_cal[order])
    total = cum[-1] + w_test
    need = (1 - alpha) * total
    idx = np.searchsorted(cum, need, side="left")
    out = np.full(len(w_test), np.inf)
    ok = idx < len(s_sorted)
    out[ok] = s_sorted[idx[ok]]
    return out


def effective_sample_size(w_cal: np.ndarray, w_test: np.ndarray) -> np.ndarray:
    """Kish effective sample size of the weighted calibration set seen by each target.

    The target itself carries mass ``w_test``. Equal weights give n + 1; one dominant weight gives ~1,
    i.e. the conformal quantile for that target rests on almost no calibration evidence.
    """
    w_test = np.asarray(w_test, dtype=float)
    return (w_cal.sum() + w_test) ** 2 / ((w_cal ** 2).sum() + w_test ** 2)


def _hgb(loss: str, seed: int, quantile: float | None = None) -> HistGradientBoostingRegressor:
    kw = dict(loss=loss, learning_rate=0.05, max_iter=400, max_leaf_nodes=15, min_samples_leaf=20,
              l2_regularization=1.0, categorical_features=[FEATURES.index(c) for c in CATEGORICAL],
              early_stopping=True, validation_fraction=0.15, n_iter_no_change=30, random_state=seed)
    if quantile is not None:
        kw["quantile"] = quantile
    return HistGradientBoostingRegressor(**kw)


@dataclass
class ConformalSpreadModel:
    alpha: float = 0.10
    cal_frac: float = 0.30
    shift_correction: bool = True
    seed: int = 0
    _fitted: bool = field(default=False, init=False, repr=False)

    def fit(self, X: pd.DataFrame, spread_bps: pd.Series, X_target: pd.DataFrame | None = None):
        if not 0 < self.alpha < 1:
            raise ValueError("alpha must be in (0, 1)")
        X = X[FEATURES]
        z = to_z(spread_bps.loc[X.index].to_numpy())
        n = len(X)
        if n < 50:
            raise ValueError(f"need at least 50 traded bonds to fit, got {n}")
        rng = np.random.default_rng(self.seed)
        perm = rng.permutation(n)
        n_cal = int(round(self.cal_frac * n))
        cal, tr = perm[:n_cal], perm[n_cal:]

        Xtr, ztr = X.iloc[tr].to_numpy(), z[tr]
        self.point_ = _hgb("absolute_error", self.seed).fit(Xtr, ztr)
        self.lo_ = _hgb("quantile", self.seed, self.alpha / 2).fit(Xtr, ztr)
        self.hi_ = _hgb("quantile", self.seed, 1 - self.alpha / 2).fit(Xtr, ztr)

        Xcal = X.iloc[cal]
        lo, hi = self._raw_bounds(Xcal.to_numpy())
        self.cal_scores_ = np.maximum(lo - z[cal], z[cal] - hi)
        self.n_cal_ = n_cal

        self.shift_clf_ = None
        if self.shift_correction and X_target is not None and len(X_target) > 0:
            Xt = X_target[FEATURES]
            clf = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                                LogisticRegression(C=0.5, max_iter=2000))
            Xall = pd.concat([X, Xt]).to_numpy()
            yall = np.r_[np.zeros(len(X)), np.ones(len(Xt))]
            clf.fit(Xall, yall)
            self.shift_clf_ = clf
            self.prior_ratio_ = len(X) / len(Xt)
            self.w_cal_ = self._weights(Xcal.to_numpy())
        self._fitted = True
        return self

    def _raw_bounds(self, Xa: np.ndarray):
        lo, hi = self.lo_.predict(Xa), self.hi_.predict(Xa)
        return np.minimum(lo, hi), np.maximum(lo, hi)  # repair quantile crossing

    def _weights(self, Xa: np.ndarray) -> np.ndarray:
        p = np.clip(self.shift_clf_.predict_proba(Xa)[:, 1], 1e-6, 1 - 1e-6)
        return np.clip(p / (1 - p) * self.prior_ratio_, *W_CLIP)

    def predict(self, X: pd.DataFrame, alpha: float | None = None, weighted: bool | None = None
                ) -> pd.DataFrame:
        """Return point / lower / upper spread (bps). ``alpha`` may differ from the fit alpha:
        conformal validity holds for any level since the score function is fixed."""
        if not self._fitted:
            raise RuntimeError("model not fitted")
        alpha = self.alpha if alpha is None else alpha
        weighted = (self.shift_clf_ is not None) if weighted is None else weighted
        if weighted and self.shift_clf_ is None:
            raise ValueError("weighted prediction requested but no shift classifier was fitted")
        if len(X) == 0:
            return pd.DataFrame({c: pd.Series(dtype=float) for c in ("spread_lo", "spread", "spread_hi", "qhat", "ess")}
                                | {"unbounded": pd.Series(dtype=bool)}, index=X.index)
        Xa = X[FEATURES].to_numpy()
        lo, hi = self._raw_bounds(Xa)
        if weighted:
            w_test = self._weights(Xa)
            qhat = weighted_conformal_quantiles(self.cal_scores_, self.w_cal_, w_test, alpha)
            ess = effective_sample_size(self.w_cal_, w_test)
        else:
            qhat = np.full(len(X), conformal_quantile(self.cal_scores_, alpha))
            ess = np.full(len(X), float(self.n_cal_))
        zlo, zhi = lo - qhat, hi + qhat
        zpt = np.clip(self.point_.predict(Xa), zlo, zhi)  # invariant: lower <= point <= upper
        # z-space floor keeps spread > -SHIFT; +inf qhat -> unbounded upper spread
        zlo = np.maximum(zlo, np.log(1e-6))
        return pd.DataFrame({
            "spread_lo": from_z(zlo), "spread": from_z(zpt), "spread_hi": from_z(zhi),
            "qhat": qhat, "ess": ess, "unbounded": ~np.isfinite(qhat),
        }, index=X.index)


@dataclass
class MatrixPricingBaseline:
    """Industry-standard 'matrix pricing': median spread of rating x tenor-bucket peers, with a
    plain split-conformal interval on |log residual| (no shift correction)."""
    alpha: float = 0.10
    cal_frac: float = 0.30
    seed: int = 0

    def _key(self, X):
        b = pd.cut(X.tenor, TENOR_BUCKETS, labels=False).astype(str)
        return X.rating_ord.astype(int).astype(str) + "_" + b

    def _lookup(self, X):
        k = self._key(X)
        pred = k.map(self.bucket_).astype(float)
        pred = pred.fillna(X.rating_ord.map(self.rating_).astype(float)).fillna(self.global_)
        return pred.to_numpy()

    def fit(self, X: pd.DataFrame, spread_bps: pd.Series):
        z = pd.Series(to_z(spread_bps.loc[X.index].to_numpy()), index=X.index)
        rng = np.random.default_rng(self.seed)
        perm = rng.permutation(len(X))
        n_cal = int(round(self.cal_frac * len(X)))
        cal, tr = X.index[perm[:n_cal]], X.index[perm[n_cal:]]
        self.bucket_ = z[tr].groupby(self._key(X.loc[tr])).median()
        self.rating_ = z[tr].groupby(X.loc[tr].rating_ord).median()
        self.global_ = float(z[tr].median())
        self.cal_scores_ = np.abs(z[cal].to_numpy() - self._lookup(X.loc[cal]))
        return self

    def predict(self, X: pd.DataFrame, alpha: float | None = None) -> pd.DataFrame:
        alpha = self.alpha if alpha is None else alpha
        zp = self._lookup(X)
        q = conformal_quantile(self.cal_scores_, alpha)
        return pd.DataFrame({"spread_lo": from_z(np.maximum(zp - q, np.log(1e-6))),
                             "spread": from_z(zp), "spread_hi": from_z(zp + q)}, index=X.index)
