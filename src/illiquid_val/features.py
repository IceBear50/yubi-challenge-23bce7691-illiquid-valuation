"""Price -> spread conversion and feature engineering.

Features are *observable* at valuation time only: bond terms, rating, sector, size, age, and
comparable-bond information (issuer curve, rating/tenor peers). Latent quantities used by the
simulator (issuer effect, illiquidity score) are never exposed.

Comparable features are leave-one-out (LOO) for bonds that traded, so a bond's own print never
leaks into its own features.
"""
from __future__ import annotations

import logging
from datetime import date

import numpy as np
import pandas as pd

from .bond import Bond
from .curve import NelsonSiegelCurve
from .data import SECTORS
from .ratings import RATING_ORD

log = logging.getLogger(__name__)

SECTOR_CODE = {s: i for i, s in enumerate(SECTORS)}
DC_CODE = {"ACT/365F": 0, "ACT/ACT-ICMA": 1, "30/360": 2, "ACT/360": 3, "30E/360": 4}
TENOR_BUCKETS = [0, 1, 3, 5, 10, np.inf]
MIN_SPREAD_BPS = -100.0  # a credit spread at or below this is a bad print, not a market level
MAX_BAD_SHARE = 0.10     # more bad prints than this means the benchmark curve itself is wrong

FEATURES = [
    "rating_ord", "tenor", "age", "log_size", "coupon_rate", "coupon_spread_bps", "frequency",
    "dc_code", "sector_code",
    "iss_n", "iss_mean_spread", "iss_tenor_gap", "iss_nearest_spread",
    "peer_n", "peer_mean_spread",
]
CATEGORICAL = ["sector_code", "dc_code"]


def to_bond(row) -> Bond:
    return Bond(row.issue_date, row.maturity, float(row.coupon_rate), int(row.frequency), 100.0, row.day_count)


def observed_spreads(bonds: pd.DataFrame, trades: pd.DataFrame, valuation_date: date,
                     curve: NelsonSiegelCurve) -> pd.Series:
    """Implied credit spread (bps) for each traded bond, from its clean price.

    Multiple prints for one bond are collapsed to the median (robust to a single bad print).
    Unknown bond_ids, non-positive prices and prices with no solvable yield are dropped and logged.
    """
    t = trades.copy()
    t["clean_price"] = pd.to_numeric(t.clean_price, errors="coerce")  # text -> NaN
    t = t[np.isfinite(t.clean_price)]
    t = t.groupby("bond_id", as_index=True).clean_price.median()
    known = t.index.intersection(bonds.bond_id)
    if len(known) < len(t):
        log.warning("dropping %d trades for unknown or rejected bond_ids", len(t) - len(known))
    lookup = bonds.set_index("bond_id")
    out = {}
    dropped = implausible = 0
    for bid in known:
        row = lookup.loc[bid]
        try:
            b = to_bond(row)
            y = b.yield_from_clean(float(t[bid]), valuation_date)
        except ValueError:
            dropped += 1
            continue
        spread = (y - curve.yield_at(b.years_to_maturity(valuation_date))) * 1e4
        if spread <= MIN_SPREAD_BPS:
            implausible += 1
            continue
        out[bid] = spread
    if implausible > max(5, MAX_BAD_SHARE * len(known)):
        raise ValueError(f"{implausible} of {len(known)} prints imply spreads below {MIN_SPREAD_BPS:.0f} bps: "
                         "the benchmark curve does not match this market (supply curve.csv)")
    if implausible:
        log.warning("dropped %d prints implying spreads below %.0f bps", implausible, MIN_SPREAD_BPS)
    if dropped:
        log.warning("dropped %d unpriceable trades", dropped)
    return pd.Series(out, name="spread_bps", dtype=float)


def build_features(bonds: pd.DataFrame, spreads: pd.Series, valuation_date: date,
                   curve: NelsonSiegelCurve) -> pd.DataFrame:
    """One row per bond (indexed by bond_id) with FEATURES columns."""
    df = bonds.copy().set_index("bond_id")
    if (df.maturity <= valuation_date).any():
        raise ValueError("bonds file contains matured bonds")
    tenor = np.array([(m - valuation_date).days / 365.25 for m in df.maturity])
    age = np.array([(valuation_date - i).days / 365.25 for i in df.issue_date])
    f = pd.DataFrame(index=df.index)
    f["rating_ord"] = df.rating.map(RATING_ORD).astype(float)
    f["tenor"] = tenor
    f["age"] = age
    f["log_size"] = np.log(np.clip(df.issue_size_cr.astype(float), 1e-3, None))
    f["coupon_rate"] = df.coupon_rate.astype(float)
    f["coupon_spread_bps"] = (f.coupon_rate - curve.yield_at(np.clip(tenor + age, 0.05, None))) * 1e4
    f["frequency"] = df.frequency.astype(float)
    f["dc_code"] = df.day_count.map(DC_CODE).astype(float)
    # unseen sector -> its own code (model treats as an unknown category -> NaN path)
    f["sector_code"] = df.sector.map(SECTOR_CODE).astype(float)

    s = spreads.reindex(df.index)  # NaN for non-traded
    has = s.notna()

    # ---- issuer comparables (LOO) ----
    iss = df.issuer_id
    obs = pd.DataFrame({"issuer": iss, "s": s, "tenor": tenor, "has": has})
    traded = obs[obs.has]
    iss_n = np.zeros(len(df))
    iss_mean = np.full(len(df), np.nan)
    iss_gap = np.full(len(df), np.nan)
    iss_near = np.full(len(df), np.nan)
    groups = {k: g for k, g in traded.groupby("issuer")}
    for k, (bid, row) in enumerate(obs.iterrows()):
        g = groups.get(row.issuer)
        if g is None:
            continue
        g = g.drop(index=bid, errors="ignore")  # leave-one-out
        if g.empty:
            continue
        iss_n[k] = len(g)
        iss_mean[k] = g.s.mean()
        gaps = (g.tenor - row.tenor).to_numpy()
        iss_gap[k] = np.mean(gaps)
        j = int(np.argmin(np.abs(gaps)))
        iss_near[k] = g.s.iloc[j]
    f["iss_n"] = iss_n
    f["iss_mean_spread"] = iss_mean
    f["iss_tenor_gap"] = iss_gap
    f["iss_nearest_spread"] = iss_near

    # ---- rating x tenor-bucket peers (LOO mean) ----
    bucket = pd.cut(tenor, TENOR_BUCKETS, labels=False)
    key = f.rating_ord.astype(int).astype(str) + "_" + pd.Series(bucket, index=df.index).astype(str)
    sums = s.groupby(key).sum(min_count=1)
    cnts = s.groupby(key).count()
    tot_sum = key.map(sums).fillna(0).to_numpy()
    tot_cnt = key.map(cnts).fillna(0).to_numpy()
    own = s.fillna(0).to_numpy()
    n_loo = tot_cnt - has.to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        peer_mean = np.where(n_loo > 0, (tot_sum - own) / n_loo, np.nan)
    f["peer_n"] = n_loo
    f["peer_mean_spread"] = peer_mean
    return f[FEATURES]
