# Illiquid Bond Valuation with Calibrated Uncertainty

Problem 2: Illiquid Asset Valuation & Uncertainty Calibration.

The engine prices corporate bonds that **did not trade** on the valuation date. For each bond it gives a
point price and a **90% prediction interval**. The interval is calibrated with conformal prediction,
re-weighted for the fact that illiquid bonds differ systematically from bonds that trade (the weights are estimated,
so coverage on them is approximate and measured empirically).

## One-command run

```bash
docker build -t yubi-illiquid-val . && docker run --rm yubi-illiquid-val
```

This builds the pinned container, runs the invariant tests, generates sample data, values it and prints the evaluation.
The two slow statistical tests (multi-universe coverage, about 30 s) are skipped here to stay inside the time limit;
run everything with `docker run --rm yubi-illiquid-val pytest` (159 tests, about 65 s).
`make run` does the same and also copies the outputs to `./output`.

Without Docker (Python 3.13): `make local`, or after installing `requirements.lock`, run `make test && make demo`.
On a 20-core laptop under Docker, a no-cache build takes about 80 s and the default run (tests + demo) about 40 s. The evaluation is printed to the terminal. With `make run` (or `-v "$PWD/output:/app/output"` added to `docker run`),
the files `valuations.csv`, `rejected.csv` and `metrics.json` are also written to `./output`.

## Execution flow

```
bonds.csv + trades.csv
   │
   ├─ 1. Bond pricer (src/illiquid_val/bond.py, daycount.py)
   │     day counts 30/360, 30E/360, ACT/360, ACT/365F, ACT/ACT-ICMA; backward schedules with
   │     EOM rule and short stubs; accrued; price <-> yield (Brent); duration, convexity
   │
   ├─ 2. Spread extraction (features.py): trade price -> YTM -> spread over the NS G-sec curve
   │
   ├─ 3. Features: bond terms, rating, sector, size, age, coupon-at-issue spread,
   │     leave-one-out issuer curve and rating x tenor peer comparables
   │
   ├─ 4. Model (model.py): z = log(spread + 100)
   │     GBM median + GBM 5%/95% quantiles  ->  Conformalized Quantile Regression
   │     + likelihood-ratio weighting for covariate shift (traded != illiquid population)
   │
   └─ 5. Interval in z -> spread -> price (monotone maps, so coverage is preserved)
         -> valuations.csv: price, [price_lo, price_hi], YTM, spread, accrued, duration
```

## Commands

```bash
python -m illiquid_val generate --out data/sample --seed 7     # synthetic universe + hidden truth
python -m illiquid_val value --data data/sample --out output   # value any dataset in this schema
python -m illiquid_val demo --alpha 0.05                       # generate + value + evaluate
python -m illiquid_val value --no-shift-correction             # ablation
```

### Input schema (works with external data)

| file | columns |
|---|---|
| `bonds.csv` | bond_id, issuer_id, sector, rating, issue_date, maturity, coupon_rate (decimal), frequency (1/2/4/12), day_count, issue_size_cr |
| `trades.csv` | bond_id, clean_price (per 100 face). Duplicate prints are collapsed to their median; invalid prints are dropped and logged |
| `truth.csv` (optional) | bond_id, clean_price. If present, out-of-sample metrics are computed |
| `curve.csv` (recommended) | tenor_years, yield (decimal), at least 4 tenors. G-sec benchmark for the valuation date, fitted with Nelson-Siegel. Without it a built-in default is used |

Real-world spellings are accepted: ratings such as `[ICRA]AA+ (CE)`, `CRISIL AA/Stable` or `AA PLUS` (anything weaker
than BB+ is bucketed with B), day counts such as `Actual/365 (Fixed)` or `ACT/ACT` (read as ICMA), frequencies such as
`Semi-Annual`, coupons such as `8.25%`, ISO or day-first dates (`15/03/2030`), Excel CSVs with a BOM, and any header case.
Each valuation row also carries `calib_ess`, the effective calibration sample size behind its interval, and
`low_ess` when it is below 50. `metrics.json` reports Wilson 95% intervals around every coverage figure.
A bond with invalid terms (matured, not yet issued, unknown rating or day count,
missing or out-of-range numbers) is listed with its reasons in `output/rejected.csv`; all other bonds are still valued.
A print implying a spread at or below -100 bps is dropped and logged, and that bond gets a model price. Missing
columns, duplicate `bond_id`s, an unusable `curve.csv`, fewer than 50 usable traded bonds, or so many impossible
prints that the curve must be wrong stop the run with an error.

## Layout

```
src/illiquid_val/  daycount.py  bond.py  curve.py  data.py  features.py  model.py  validate.py  ratings.py
                   pipeline.py  cli.py
tests/             test_bond.py (pricing invariants)  test_model.py (statistical guarantees,
                   leakage, adversarial inputs)  test_pipeline.py (end-to-end, I/O validation)
```
