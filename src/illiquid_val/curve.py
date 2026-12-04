"""Risk-free benchmark curve (Nelson-Siegel), INR G-sec-like levels.

The benchmark is the reference off which credit spreads are measured:
    bond_yield(T) = benchmark_yield(T) + spread(T)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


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
