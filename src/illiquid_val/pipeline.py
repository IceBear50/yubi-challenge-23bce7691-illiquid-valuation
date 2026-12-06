"""End-to-end valuation: trades + bond terms -> priced targets with calibrated intervals."""
from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from .curve import NelsonSiegelCurve, load_curve
from .data import load_bonds, load_trades
from .features import build_features, observed_spreads, to_bond
from .model import ConformalSpreadModel, MatrixPricingBaseline
from .validate import validate_bonds

log = logging.getLogger(__name__)
CAL_ALPHAS = [0.5, 0.4, 0.3, 0.2, 0.1, 0.05]
VALUATION_COLUMNS = [
    "bond_id", "rating", "sector", "tenor_years", "spread_bps", "spread_lo_bps", "spread_hi_bps", "ytm",
    "clean_price", "price_lo", "price_hi", "accrued", "mod_duration", "confidence", "interval_unbounded",
    "calib_ess", "low_ess",
]
MIN_ESS = 50.0  # below this the conformal quantile rests on too little calibration evidence to trust


@dataclass
class ValuationResult:
    valuations: pd.DataFrame
    model: ConformalSpreadModel
    baseline: MatrixPricingBaseline
    features: pd.DataFrame
    train_spreads: pd.Series
    timings: dict
    rejected: pd.DataFrame
    bonds: pd.DataFrame  # validated bonds (typed dates, canonical labels)


def spread_to_clean(bond_row, spread_bps: float, valuation_date: date, curve: NelsonSiegelCurve) -> float:
    b = to_bond(bond_row)
    if not np.isfinite(spread_bps):
        return 0.0  # unbounded upper spread -> price lower bound of 0 (trivially valid)
    y = curve.yield_at(b.years_to_maturity(valuation_date)) + spread_bps / 1e4
    return b.clean_price(y, valuation_date)


def value_portfolio(bonds: pd.DataFrame, trades: pd.DataFrame, valuation_date: date,
                    alpha: float = 0.10, seed: int = 0, shift_correction: bool = True,
                    curve: NelsonSiegelCurve | None = None) -> ValuationResult:
    curve = curve or NelsonSiegelCurve()
    t0 = time.perf_counter()
    bonds, rejected = validate_bonds(bonds, valuation_date)
    if len(rejected):
        log.warning("rejected %d of %d bonds with invalid terms", len(rejected), len(rejected) + len(bonds))
    spreads = observed_spreads(bonds, trades, valuation_date, curve)
    t1 = time.perf_counter()
    F = build_features(bonds, spreads, valuation_date, curve)
    X_lab = F.loc[spreads.index]
    X_tgt = F.drop(index=spreads.index)
    t2 = time.perf_counter()
    model = ConformalSpreadModel(alpha=alpha, seed=seed, shift_correction=shift_correction)
    model.fit(X_lab, spreads, X_tgt)
    baseline = MatrixPricingBaseline(alpha=alpha, seed=seed).fit(X_lab, spreads)
    t3 = time.perf_counter()

    pred = model.predict(X_tgt)
    lookup = bonds.set_index("bond_id")
    rows = []
    for bid, p in pred.iterrows():
        r = lookup.loc[bid]
        b = to_bond(r)
        tenor = b.years_to_maturity(valuation_date)
        y = curve.yield_at(tenor) + p.spread / 1e4
        price = b.clean_price(y, valuation_date)
        # price is strictly decreasing in spread: spread_hi -> price_lo
        price_lo = spread_to_clean(r, p.spread_hi, valuation_date, curve)
        price_hi = spread_to_clean(r, p.spread_lo, valuation_date, curve)
        rows.append(dict(
            bond_id=bid, rating=r.rating, sector=r.sector, tenor_years=round(tenor, 3),
            spread_bps=p.spread, spread_lo_bps=p.spread_lo, spread_hi_bps=p.spread_hi,
            ytm=y, clean_price=price, price_lo=price_lo, price_hi=price_hi,
            accrued=b.accrued_interest(valuation_date), mod_duration=b.modified_duration(y, valuation_date),
            confidence=1 - alpha, interval_unbounded=bool(p.unbounded),
            calib_ess=p.ess, low_ess=bool(p.ess < MIN_ESS),
        ))
    val = pd.DataFrame(rows, columns=VALUATION_COLUMNS)
    t4 = time.perf_counter()
    timings = dict(spread_extraction_s=t1 - t0, features_s=t2 - t1, fit_s=t3 - t2, pricing_s=t4 - t3,
                   total_s=t4 - t0, n_traded=len(spreads), n_targets=len(X_tgt),
                   n_rejected=len(rejected))
    return ValuationResult(val, model, baseline, F, spreads, timings, rejected, bonds)


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion (well behaved near 0 and 1, unlike the normal one)."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (float(centre - half), float(centre + half))


def _interval_metrics(y, lo, hi, pt, alpha):
    y, lo, hi, pt = map(np.asarray, (y, lo, hi, pt))
    inside = (y >= lo) & (y <= hi)
    width = hi - lo
    # Winkler / interval score (lower is better): width + 2/alpha * miss distance
    # np.where (not multiply-by-mask) so an unbounded side (inf) never produces inf*0 = nan
    winkler = width + (2 / alpha) * (np.where(y < lo, lo - y, 0.0) + np.where(y > hi, y - hi, 0.0))
    ci = wilson_interval(int(inside.sum()), len(inside))
    return dict(coverage=float(inside.mean()), coverage_ci95=list(ci), median_width=float(np.median(width)),
                mean_winkler=float(np.mean(winkler)), mae=float(np.mean(np.abs(y - pt))),
                rmse=float(np.sqrt(np.mean((y - pt) ** 2))))


def evaluate(res: ValuationResult, bonds: pd.DataFrame, truth: pd.DataFrame, valuation_date: date,
             alpha: float, curve: NelsonSiegelCurve | None = None) -> dict:
    """Score target valuations against hidden realised prices (synthetic ground truth)."""
    curve = curve or NelsonSiegelCurve()
    bonds = res.bonds  # validated rows only: rejected bonds cannot be scored
    true_s = observed_spreads(bonds, truth, valuation_date, curve)
    v = res.valuations.set_index("bond_id")
    common = v.index.intersection(true_s.index)
    v, ys = v.loc[common], true_s.loc[common]
    X = res.features.loc[common]
    truth_price = truth.groupby("bond_id").clean_price.median().loc[common]

    out = {"n_evaluated": int(len(common)), "alpha": alpha}
    out["price"] = _interval_metrics(truth_price, v.price_lo, v.price_hi, v.clean_price, alpha)

    methods = {
        "conformal_weighted": lambda a: res.model.predict(X, alpha=a, weighted=True),
        "conformal_unweighted": lambda a: res.model.predict(X, alpha=a, weighted=False),
        "matrix_baseline": lambda a: res.baseline.predict(X, alpha=a),
    }
    if res.model.shift_clf_ is None:
        methods.pop("conformal_weighted")
    out["spread_bps"] = {}
    out["calibration_curve"] = {}
    for name, fn in methods.items():
        p = fn(alpha)
        out["spread_bps"][name] = _interval_metrics(ys, p.spread_lo, p.spread_hi, p.spread, alpha)
        curve_pts = []
        for a in CAL_ALPHAS:
            q = fn(a)
            curve_pts.append({"nominal": 1 - a,
                              "empirical": float(((ys >= q.spread_lo) & (ys <= q.spread_hi)).mean())})
        out["calibration_curve"][name] = curve_pts

    # conditional coverage diagnostics (the guarantee is marginal; we show where it is weaker)
    inside = (ys >= v.spread_lo_bps) & (ys <= v.spread_hi_bps)
    grade = np.where(X.rating_ord <= 9, "investment_grade", "high_yield")
    out["coverage_by_grade"] = {str(k): float(inside[grade == k].mean()) for k in np.unique(grade)}
    out["coverage_by_age_tercile"] = {}
    if X.age.nunique() >= 3:
        age_bin = pd.qcut(X.age.rank(method="first"), 3, labels=["young", "mid", "old"])
        out["coverage_by_age_tercile"] = {str(k): float(inside[age_bin == k].mean()) for k in age_bin.cat.categories}
    return out


def pricing_throughput(bonds: pd.DataFrame, valuation_date: date, n: int = 2000) -> dict:
    """Bonds priced per second (schedule + PV + accrued), and yield solves per second."""
    rows = list(bonds.head(n).itertuples())
    objs = [to_bond(r) for r in rows]
    t = time.perf_counter()
    prices = [b.clean_price(0.09, valuation_date) for b in objs]
    t_price = time.perf_counter() - t
    t = time.perf_counter()
    for b, p in zip(objs, prices):
        b.yield_from_clean(p, valuation_date)
    t_solve = time.perf_counter() - t
    return {"n": len(objs), "prices_per_s": len(objs) / t_price, "yield_solves_per_s": len(objs) / t_solve}


def run(data_dir: Path, out_dir: Path, valuation_date: date, alpha: float, seed: int,
        shift_correction: bool = True) -> dict:
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bonds = load_bonds(data_dir / "bonds.csv")
    trades = load_trades(data_dir / "trades.csv")
    curve_path = data_dir / "curve.csv"
    if curve_path.exists():
        curve, rmse = load_curve(curve_path)
        curve_info = {"source": "curve.csv", "fit_rmse_bps": rmse, **asdict(curve)}
    else:
        log.warning("no curve.csv in %s: using the built-in default benchmark curve", data_dir)
        curve = NelsonSiegelCurve()
        curve_info = {"source": "built-in default", **asdict(curve)}
    res = value_portfolio(bonds, trades, valuation_date, alpha, seed, shift_correction, curve)
    res.valuations.to_csv(out_dir / "valuations.csv", index=False, float_format="%.6f")
    res.rejected.to_csv(out_dir / "rejected.csv", index=False)
    report = {"curve": curve_info, "timings": res.timings, "pricing_throughput": pricing_throughput(validate_bonds(bonds, valuation_date)[0], valuation_date)}
    truth_path = data_dir / "truth.csv"
    if truth_path.exists():
        truth = load_trades(truth_path)
        if truth.bond_id.isin(res.valuations.bond_id).any():  # nothing to score otherwise
            report["evaluation"] = evaluate(res, bonds, truth, valuation_date, alpha, curve)
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2))
    return report
