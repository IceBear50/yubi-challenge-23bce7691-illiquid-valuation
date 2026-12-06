**Submission Header:** Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration
**Candidate Name:** [FULL NAME]
**Institution & Roll Identifier:** [COLLEGE] | [ROLL NO]
**GitHub Repository Link:** [URL]
**Target Commit Hash:** [SHA]

## 1. Problem Definition
Most Indian corporate bonds don't trade daily, yet need an honest error bar. From bond terms and today's prints, the system prices every untraded bond with an interval containing its realisable price at a stated probability.

## 2. Solution Approach
1. Load terms and trades; normalise spellings (`[ICRA]AA+ (CE)`, dd/mm/yyyy), reject invalid bonds with reasons (`rejected.csv`), drop bad prints, median duplicates.
2. Convert traded prices to spreads over the fitted G-sec curve (`curve.csv`).
3. Learn spread from rating, tenor, sector, size, age, coupon at issue, and issuer and peer comparables.
4. Predict a spread interval per illiquid bond and map it to price (`valuations.csv`).

**Trade-offs**
- Spread, not price: comparable across coupons and maturities.
- Conformal, not Bayesian: validity does not depend on the model being right.

## 3. User Interface
CLI (`generate`, `value`, `demo`) over a CSV schema; outputs `valuations.csv`, `rejected.csv` and `metrics.json`.

## 4. Architecture & Technical Approach
- **Pricer:** five day counts, backward schedules (end-of-month rule, short stubs), street-convention PV, Brent yield solve (price is monotone in yield).
- **Curve:** Nelson-Siegel: search tau, least-squares betas.
- **Target transform:** z = log(spread + 100). Spread noise is multiplicative.
- **Model:** gradient boosting: median loss (robust to fat fingers) plus 5%/95% quantile regressors; handles rating×tenor effects and missing comparables.
- **Conformalized Quantile Regression (CQR):** calibration scores s = max(q_lo − z, z − q_hi). Under exchangeability, coverage is at least 1−α in finite samples.
- **Covariate shift:** untraded bonds are older, smaller and riskier, so they are not exchangeable with calibration rows. A logistic classifier estimates w(x) = p(target|x)/p(traded|x); each target gets a weighted conformal quantile (Tibshirani et al., 2019) and a calibration effective sample size (Σw)²/Σw², flagged below 50.
- z → spread → price are monotone maps, so coverage carries over exactly to price.

## 5. Invariants & Edge Conditions
Tested invariants (159 tests): par prices at 100 on coupon dates; price↔yield round trip to 1e-9; price decreasing and convex in yield; no clean-price jump across coupons; lower ≤ point ≤ upper; intervals nested in α; each valid target valued once; no label leakage; byte-identical output per seed; one bad row never stops the run.

Edge cases: unseen sectors, no comparables, tenors 0.01–100y, 5% fat-finger prints, bad or duplicate trades, leap-year and 31st-of-month schedules, invalid rows, messy spellings, BOM/Excel files, all bonds traded, doubled selection bias, impossible prices, wrong-market curve.

## 6. Empirical Benchmarks
Linux container. 10 independent synthetic universes (seeds 100–109), about 4,500 bonds each, of which about 45% traded. α = 0.10, valuation date 2026-12-04, Nelson-Siegel benchmark curve around 6.2–7.0%.

| Method | Coverage | Median width (bps) | MAE (bps) | Winkler score |
|---|---|---|---|---|
| **Weighted CQR (ours)** | **0.899 ± 0.012** | 130 | **49.8** | **319** |
| Unweighted CQR | 0.880 ± 0.009 | 122 | 49.8 | 324 |
| Matrix pricing + conformal | 0.895 ± 0.011 | 209 | 79.0 | 421 |

Price space: coverage 0.899, MAE 1.57 per 100 face. `metrics.json` has Wilson 95% intervals. Calibration tracks the diagonal from 50% to 95%; unweighted coverage falls to 0.88. Throughput: about 29k prices/s and 22k yield solves/s in pure Python; full pipeline 4 s.

## 7. Trade-Offs & Scalability Limits
- The guarantee is marginal and approximate, since weights are estimated (clipped to [0.02, 50]). Over 16 universes of 400 issuers, 90% intervals covered 0.916 on average (sd 0.031, min 0.85); low ESS flags weak cases. Doubled selection bias: 0.887 weighted vs 0.871 unweighted. Curve uncertainty is ignored.
- Data are synthetic (no public data reveals unrealised prices), with selection bias and Student-t noise.
- **At 10× scale** (45k bonds) the run takes 66 s, scaling linearly: issuer-comparable features 54%, pricing 25%, model fit 9%. Fix: vectorised cash flows (NumPy/Numba), groupby features, issuer partitioning.

## 8. AI Assistance Audit Log
Tools: Claude (Anthropic) for code and test generation.

1. **Wrong test expectation:** AI asserted a 92/184-day stub, but the leap-year period is 182 days. The pricer was right; I fixed the test.
2. **Incomplete lockfile:** two transitive dependencies missing; clean-venv `pip check` caught it.
3. **NaN metric:** mask multiplication gave inf × 0 = NaN for unbounded intervals; used `np.where`.
4. **False robustness claim:** AI said bad inputs were handled, but a matured bond or an impossible price aborted the run. Probing exposed both.
5. **Float parsing:** AI parsed `8.25%` as 8.25/100 = 0.08250000000000002; the one-bit difference shifted tree bin edges and 2% of prices. A parity test caught it; now `Decimal`.
