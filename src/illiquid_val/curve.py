"""Risk-free benchmark curve (Nelson-Siegel), INR G-sec-like levels.

The benchmark is the reference off which credit spreads are measured:
    bond_yield(T) = benchmark_yield(T) + spread(T)

The curve for a valuation date is fitted from observed G-sec yields (``curve.csv``). For a fixed
``tau`` Nelson-Siegel is linear in the betas, so we search ``tau`` in one dimension and solve the
betas by least squares: deterministic, and no starting guess to get wrong.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from .validate import read_csv

TAU_RANGE = (0.25, 10.0)  # wider than this the loadings become collinear and extrapolate wildly
MIN_POINTS = 4
SANE_YIELDS = (-0.05, 0.50)


@dataclass(frozen=True)
class NelsonSiegelCurve:
    beta0: float = 0.0700   # long-run level
    beta1: float = -0.0080  # slope (short end below long end)
    beta2: float = 0.0060   # curvature
    tau: float = 2.5

    def yield_at(self, t):
        """Annualised yield (decimal) at maturity t (years). Vectorised; t must be > 0."""
        t = np.asarray(t, dtype=float)
        if np.any(t <= 0):
            raise ValueError("maturity must be positive")
        x = t / self.tau
        f1 = (1 - np.exp(-x)) / x
        f2 = f1 - np.exp(-x)
        y = self.beta0 + self.beta1 * f1 + self.beta2 * f2
        return float(y) if y.ndim == 0 else y


def _fit_betas(tau: float, t: np.ndarray, y: np.ndarray):
    x = t / tau
    f1 = (1 - np.exp(-x)) / x
    design = np.column_stack([np.ones_like(t), f1, f1 - np.exp(-x)])
    betas = np.linalg.lstsq(design, y, rcond=None)[0]
    return betas, float(np.sum((design @ betas - y) ** 2))


def fit_nelson_siegel(tenors, yields) -> tuple[NelsonSiegelCurve, float]:
    """Least-squares fit to benchmark points. Returns (curve, RMSE in bps)."""
    t, y = np.asarray(tenors, dtype=float), np.asarray(yields, dtype=float)
    if not (np.isfinite(t).all() and np.isfinite(y).all()):
        raise ValueError("curve points must be finite numbers")
    if np.any(t <= 0):
        raise ValueError("curve tenors must be positive")
    if len(np.unique(t)) < MIN_POINTS:
        raise ValueError(f"curve needs at least {MIN_POINTS} distinct tenors")
    if np.any((y < SANE_YIELDS[0]) | (y > SANE_YIELDS[1])):
        raise ValueError("curve yields must be decimals (0.07 = 7%)")

    sse = lambda tau: _fit_betas(tau, t, y)[1]
    grid = np.geomspace(*TAU_RANGE, 200)
    k = int(np.argmin([sse(g) for g in grid]))
    bounds = (grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)])
    tau = float(minimize_scalar(sse, bounds=bounds, method="bounded", options={"xatol": 1e-10}).x)
    betas, err = _fit_betas(tau, t, y)
    curve = NelsonSiegelCurve(*(float(b) for b in betas), tau=tau)

    check = curve.yield_at(np.geomspace(0.05, 100, 200))  # must also behave where there are no points
    if np.any((check < SANE_YIELDS[0]) | (check > SANE_YIELDS[1])):
        raise ValueError("fitted curve extrapolates to implausible yields; supply more tenors")
    return curve, float(np.sqrt(err / len(t)) * 1e4)


def load_curve(path: Path) -> tuple[NelsonSiegelCurve, float]:
    """Read ``tenor_years, yield`` points and fit them."""
    df = read_csv(path)
    missing = {"tenor_years", "yield"} - set(df.columns)
    if missing:
        raise ValueError(f"curve file missing columns: {sorted(missing)}")
    return fit_nelson_siegel(pd.to_numeric(df.tenor_years, errors="coerce"),
                             pd.to_numeric(df["yield"], errors="coerce"))
