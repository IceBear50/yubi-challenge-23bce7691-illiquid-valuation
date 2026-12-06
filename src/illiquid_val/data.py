"""Synthetic Indian corporate-bond universe with a known ground truth.

Why synthetic: no public dataset gives both (a) bond terms and (b) the price an illiquid bond
*would* have traded at. Simulating lets us measure coverage of our intervals exactly.

Generative story (every component is something the model has to *discover*, not read off):
  fair_spread = credit_base(rating) * term_factor(rating, tenor) * issuer_effect
                + sector_premium(sector, rating) + illiquidity_premium(latent)
  traded?     ~ Bernoulli(p(latent illiquidity))           -> selection bias / covariate shift
  trade       = fair_spread + heteroscedastic fat-tailed noise (+ rare fat-finger prints)

Output schema (also the schema accepted for external data):
  bonds.csv  : bond_id, issuer_id, sector, rating, issue_date, maturity, coupon_rate, frequency,
               day_count, issue_size_cr
  trades.csv : bond_id, clean_price              (observed prints on the valuation date)
  truth.csv  : bond_id, clean_price              (hidden; only for evaluating target bonds)
  curve.csv  : tenor_years, yield                (benchmark G-sec points; optional)
"""
from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .bond import Bond
from .curve import NelsonSiegelCurve
from .ratings import RATINGS
from .validate import check_schema

RATING_WEIGHTS = np.array([18, 10, 12, 9, 8, 8, 6, 6, 6, 5, 7, 5], dtype=float)

SECTORS = {  # sector -> additive premium in bps
    "Banking": -10.0, "NBFC": 35.0, "Infrastructure": 20.0, "RealEstate": 80.0,
    "Manufacturing": 0.0, "Power": 15.0, "Microfinance": 60.0, "Healthcare": 5.0,
}
FREQUENCIES, FREQ_P = [1, 2, 4, 12], [0.5, 0.35, 0.1, 0.05]
DAY_COUNTS = ["ACT/365F", "ACT/ACT-ICMA", "30/360", "ACT/360", "30E/360"]
DC_P = [0.6, 0.2, 0.1, 0.05, 0.05]

DEFAULT_VALUATION_DATE = date(2026, 12, 4)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def fair_spread_bps(rating_ord, tenor, sector_prem, issuer_eff, illiq):
    r = np.asarray(rating_ord, dtype=float)
    base = 40.0 * np.exp(0.30 * r)
    slope = 0.35 - 0.045 * r  # IG curves upward-sloping, HY curves inverted
    term = np.exp(slope * (np.log1p(tenor) - np.log1p(3.0)))
    illiq_prem = (10.0 + 0.25 * base) * illiq
    return base * term * np.exp(issuer_eff) + sector_prem * (1 + 0.08 * r) + illiq_prem


def generate_universe(
    n_issuers: int = 1500,
    seed: int = 7,
    valuation_date: date = DEFAULT_VALUATION_DATE,
    curve: NelsonSiegelCurve | None = None,
    fat_finger_rate: float = 0.005,
    noise_scale: float = 1.0,
    selection_strength: float = 1.0,
):
    """Return (bonds, trades, truth, latent) DataFrames. ``latent`` is for diagnostics only."""
    rng = np.random.default_rng(seed)
    curve = curve or NelsonSiegelCurve()
    sector_names = list(SECTORS)

    iss_rating = rng.choice(len(RATINGS), size=n_issuers, p=RATING_WEIGHTS / RATING_WEIGHTS.sum())
    iss_sector = rng.choice(len(sector_names), size=n_issuers)
    iss_eff = rng.normal(0.0, 0.22, size=n_issuers)
    iss_scale = rng.normal(0.0, 0.6, size=n_issuers)  # big issuers issue big bonds
    n_bonds = np.minimum(1 + rng.poisson(2.0, size=n_issuers), 7)

    rows = []
    bid = 0
    for i in range(n_issuers):
        for _ in range(n_bonds[i]):
            r = int(iss_rating[i])
            max_tenor = 15.0 if r <= 6 else 7.0
            tenor = rng.uniform(0.4, max_tenor)
            age = rng.uniform(0.05, 6.0)
            size = float(np.exp(rng.normal(np.log(300) + iss_scale[i] - 0.08 * r, 0.7)))
            rows.append(dict(
                bond_id=f"B{bid:05d}", issuer_id=f"I{i:04d}", sector=sector_names[iss_sector[i]],
                rating=RATINGS[r], rating_ord=r, tenor=tenor, age=age, issue_size_cr=round(size, 1),
                issuer_eff=iss_eff[i],
                frequency=int(rng.choice(FREQUENCIES, p=FREQ_P)),
                day_count=str(rng.choice(DAY_COUNTS, p=DC_P)),
            ))
            bid += 1
    df = pd.DataFrame(rows)
    n = len(df)

    df["issue_date"] = [valuation_date - timedelta(days=int(a * 365.25)) for a in df.age]
    df["maturity"] = [valuation_date + timedelta(days=max(int(t * 365.25), 30)) for t in df.tenor]
    df["tenor"] = [(m - valuation_date).days / 365.25 for m in df.maturity]

    sector_prem = df.sector.map(SECTORS).to_numpy()
    # latent illiquidity: old, small, lower-rated bonds trade less
    illiq = _sigmoid(
        1.1 * selection_strength * (df.age.to_numpy() / 3.0 - 1.0)
        - 1.0 * selection_strength * (np.log(df.issue_size_cr.to_numpy()) - np.log(300))
        + 0.12 * (df.rating_ord.to_numpy() - 4)
        + rng.normal(0, 0.7, n)
    )
    fair = fair_spread_bps(df.rating_ord, df.tenor, sector_prem, df.issuer_eff, illiq)

    # coupon reflects credit at issue: benchmark(original term) + (noisy) spread then
    orig_term = (df.tenor + df.age).to_numpy()
    spread_at_issue = fair * np.exp(rng.normal(0, 0.15, n))
    coupon = curve.yield_at(orig_term) + spread_at_issue / 1e4 + rng.normal(0, 0.002, n)
    df["coupon_rate"] = np.round(np.clip(coupon, 0.03, None) / 0.0005) * 0.0005

    # observation process: heteroscedastic, fat-tailed (Student-t, 4 dof)
    traded = rng.uniform(size=n) < 0.08 + 0.87 * (1 - illiq)
    sd = noise_scale * (3.0 + 0.05 * fair) * (0.6 + illiq)
    noise = sd * rng.standard_t(4, size=n) / np.sqrt(2.0)  # t4 has variance 2
    fat = rng.uniform(size=n) < fat_finger_rate
    noise = noise + fat * rng.choice([-1, 1], n) * rng.uniform(80, 200, n)
    observed_spread = np.maximum(fair + noise, -50.0)

    prices = np.empty(n)
    for k, row in enumerate(df.itertuples()):
        b = Bond(row.issue_date, row.maturity, row.coupon_rate, row.frequency, 100.0, row.day_count)
        y = curve.yield_at(row.tenor) + observed_spread[k] / 1e4
        prices[k] = round(b.clean_price(y, valuation_date), 4)

    bonds = df[["bond_id", "issuer_id", "sector", "rating", "issue_date", "maturity", "coupon_rate",
                "frequency", "day_count", "issue_size_cr"]].copy()
    trades = pd.DataFrame({"bond_id": df.bond_id[traded], "clean_price": prices[traded]})
    truth = pd.DataFrame({"bond_id": df.bond_id[~traded], "clean_price": prices[~traded]})
    latent = pd.DataFrame({"bond_id": df.bond_id, "fair_spread_bps": fair, "illiquidity": illiq,
                           "observed_spread_bps": observed_spread, "traded": traded})
    return bonds, trades.reset_index(drop=True), truth.reset_index(drop=True), latent


def write_universe(out_dir: Path, **kwargs) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bonds, trades, truth, latent = generate_universe(**kwargs)
    bonds.to_csv(out_dir / "bonds.csv", index=False)
    trades.to_csv(out_dir / "trades.csv", index=False)
    truth.to_csv(out_dir / "truth.csv", index=False)
    latent.to_csv(out_dir / "latent.csv", index=False)
    curve = kwargs.get("curve") or NelsonSiegelCurve()
    tenors = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 30], dtype=float)
    pd.DataFrame({"tenor_years": tenors, "yield": curve.yield_at(tenors)}).to_csv(out_dir / "curve.csv", index=False)


def load_bonds(path: Path) -> pd.DataFrame:
    """Read a bonds file and check its schema. Row-level checks happen in ``validate_bonds``."""
    df = pd.read_csv(path, dtype={"bond_id": str, "issuer_id": str})
    check_schema(df)
    for col in ("issue_date", "maturity"):
        # unparseable dates become NaT, so the row is rejected later instead of failing the file
        df[col] = pd.to_datetime(df[col], errors="coerce", format="ISO8601").dt.date
    return df


def load_trades(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"bond_id": str})
    missing = {"bond_id", "clean_price"} - set(df.columns)
    if missing:
        raise ValueError(f"trades file missing columns: {sorted(missing)}")
    return df
