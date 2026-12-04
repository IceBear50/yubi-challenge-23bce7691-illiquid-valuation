**Submission Header:** Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration
**Candidate Name:** [FULL NAME]
**Institution & Roll Identifier:** [COLLEGE] | [ROLL NO]
**GitHub Repository Link:** [URL]
**Target Commit Hash:** [SHA]

## 1. Problem Definition
Most Indian corporate bonds don't trade on a given day, yet must still be marked with an honest error bar. From bond terms and today's prints, the system prices every untraded bond with an interval containing its realisable price at a stated probability (e.g. 90%).

## 2. Solution Approach
1. Load terms and trades; reject invalid bonds with reasons (`rejected.csv`), drop bad prints, take the median of duplicates.
2. Convert traded prices to spreads over the G-sec curve.
3. Learn spread from rating, tenor, sector, size, age, coupon at issue, and issuer and peer comparables.
4. Predict a spread interval per illiquid bond and map it to price (`valuations.csv`).

**Trade-offs**
- Spread, not price: comparable across coupons and maturities.
- Conformal, not Bayesian: validity does not depend on the model being right.

## 3. User Interface
CLI (`generate | value | demo`) over a CSV schema; outputs `valuations.csv`, `rejected.csv` and `metrics.json`.

## 4. Architecture & Technical Approach
- **Pricer:** five day-count conventions, backward schedules with end-of-month rule and short stubs, street-convention PV; Brent yield solve (unique root, as price decreases in yield).
- **Target transform:** z = log(spread + 100). Spread uncertainty is multiplicative (wider for BB than for AAA).
- **Model:** gradient boosting with median loss (robust to fat fingers) plus 5%/95% quantile regressors; captures rating×tenor effects and missing comparables; trains in under 2 s.
- **Conformalized Quantile Regression (CQR):** calibration scores s = max(q_lo − z, z − q_hi). Under exchangeability, coverage is at least 1−α in finite samples.
- **Covariate shift:** untraded bonds are older, smaller and riskier, so they are not exchangeable with calibration rows. A logistic classifier estimates w(x) = p(target|x)/p(traded|x); each target gets a weighted conformal quantile (Tibshirani et al., 2019).
- z → spread → price are monotone maps, so coverage carries over exactly to price.

## 5. Invariants & Edge Conditions
Tested invariants (85 tests): par prices at 100 on coupon dates; price↔yield round trip to 1e-9; price decreasing and convex in yield; no clean-price jump across coupons; lower ≤ point ≤ upper; intervals nested in α; price ≥ 0; each valid target valued exactly once; no label leakage; byte-identical output per seed; one bad bond never stops the run.

Edge cases: unseen sectors, no comparables, tenors 0.01–100y, 5% fat-finger prints, bad or duplicate trades, leap-year stubs, 31st-of-month schedules, invalid bond rows, all bonds traded, doubled selection bias.

## 6. Empirical Benchmarks
Linux container. 10 independent synthetic universes (seeds 100–109), about 4,500 bonds each, of which about 45% traded. α = 0.10, valuation date 2026-12-04, Nelson-Siegel benchmark curve around 6.2–7.0%.

| Method | Coverage | Median width (bps) | MAE (bps) | Winkler score |
|---|---|---|---|---|
| **Weighted CQR (ours)** | **0.899 ± 0.012** | 130 | **49.8** | **319** |
| Unweighted CQR | 0.880 ± 0.009 | 122 | 49.8 | 324 |
| Matrix pricing + conformal | 0.895 ± 0.011 | 209 | 79.0 | 421 |

Price space: coverage 0.899, MAE 1.57 per 100 face. Calibration tracks the diagonal from 50% to 95%; without shift correction coverage falls to 0.88. Throughput: about 29k prices/s and 22k yield solves/s in pure Python; full pipeline 4 s.

## 7. Trade-Offs & Scalability Limits
- The guarantee is marginal, and approximate with estimated weights. Smaller universes (900 issuers, seeds 40–47) range 0.85–0.92. With doubled selection bias, mean coverage is 0.887 weighted vs 0.871 unweighted.
- Weights are clipped to [0.02, 50]: a little bias for much lower variance.
- The benchmark curve is treated as known; its uncertainty is not propagated.
- Data are synthetic (no public data shows what an illiquid bond would have traded at), with selection bias, heteroscedastic Student-t noise and inverted high-yield curves.
- **At 10× scale** the bottleneck is per-bond Python loops (pricing, issuer comparables). Fix: a vectorised cash-flow matrix (NumPy/Numba), a groupby issuer curve, and partitioning by issuer across workers. Calibration is O(n log n), cheap to refresh intraday.

## 8. AI Assistance Audit Log
Tools used: Claude (Anthropic) for scaffolding, code and test generation; every output was reviewed and run.

1. **Wrong test expectation:** AI asserted a 92/184-day stub, but the leap-year period is 182 days. The pricer was right; I fixed the test.
2. **Incomplete lockfile:** two transitive dependencies were missing; a clean-venv `pip check` caught it.
3. **NaN metric:** masking by multiplication gave inf × 0 = NaN for unbounded intervals; replaced with `np.where`.
4. **False robustness claim:** the AI-written report listed matured bonds as handled, but one aborted the whole run. Probing bad inputs exposed it; validation is now per row.
