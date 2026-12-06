"""Command line: ``python -m illiquid_val <command>``.

  generate  -> write a synthetic universe (bonds.csv, trades.csv, truth.csv)
  value     -> value every non-traded bond in a data dir, write valuations.csv + metrics.json
  demo      -> generate + value + print the evaluation summary (the one-command run)
"""
from __future__ import annotations

import argparse
import logging
import sys
from datetime import date
from pathlib import Path

from .data import DEFAULT_VALUATION_DATE, write_universe
from .pipeline import run


def _print_summary(report: dict) -> None:
    t = report["timings"]
    print(f"\nTraded bonds (training): {t['n_traded']}   Illiquid targets valued: {t['n_targets']}")
    if t["n_rejected"]:
        print(f"Rejected bonds (invalid terms, see rejected.csv): {t['n_rejected']}")
    print(f"End-to-end valuation time: {t['total_s']:.2f}s  (fit {t['fit_s']:.2f}s)")
    tp = report["pricing_throughput"]
    print(f"Pricer: {tp['prices_per_s']:,.0f} prices/s, {tp['yield_solves_per_s']:,.0f} yield solves/s")
    ev = report.get("evaluation")
    if not ev:
        return
    a = ev["alpha"]
    print(f"\nOut-of-sample evaluation on {ev['n_evaluated']} illiquid bonds (target coverage {1 - a:.0%})")
    print(f"{'method':<24}{'coverage':>10}{'95% CI':>17}{'med width':>12}{'MAE':>9}{'Winkler':>10}   (spread, bps)")
    for name, m in ev["spread_bps"].items():
        lo, hi = m["coverage_ci95"]
        print(f"{name:<24}{m['coverage']:>10.3f}{f'[{lo:.3f}, {hi:.3f}]':>17}{m['median_width']:>12.1f}"
              f"{m['mae']:>9.1f}{m['mean_winkler']:>10.1f}")
    p = ev["price"]
    print(f"\nPrice space: coverage {p['coverage']:.3f} (95% CI {p['coverage_ci95'][0]:.3f}-{p['coverage_ci95'][1]:.3f}), MAE {p['mae']:.3f}, median width {p['median_width']:.3f} (per 100 face)")
    print("\nCalibration curve (nominal -> empirical):")
    for name, pts in ev["calibration_curve"].items():
        print(f"  {name:<22} " + "  ".join(f"{q['nominal']:.2f}->{q['empirical']:.3f}" for q in pts))
    print(f"\nCoverage by grade: {ev['coverage_by_grade']}")
    print(f"Coverage by age:   {ev['coverage_by_age_tercile']}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="illiquid_val")
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate")
    g.add_argument("--out", type=Path, default=Path("data/sample"))
    g.add_argument("--seed", type=int, default=7)
    g.add_argument("--issuers", type=int, default=1500)

    for name in ("value", "demo"):
        p = sub.add_parser(name)
        p.add_argument("--data", type=Path, default=Path("data/sample"))
        p.add_argument("--out", type=Path, default=Path("output"))
        p.add_argument("--alpha", type=float, default=0.10)
        p.add_argument("--seed", type=int, default=7)
        p.add_argument("--valuation-date", type=date.fromisoformat, default=DEFAULT_VALUATION_DATE)
        p.add_argument("--no-shift-correction", action="store_true")
        if name == "demo":
            p.add_argument("--issuers", type=int, default=1500)

    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    if args.cmd == "generate":
        write_universe(args.out, n_issuers=args.issuers, seed=args.seed)
        print(f"wrote synthetic universe to {args.out}")
        return 0
    if args.cmd == "demo":
        write_universe(args.data, n_issuers=args.issuers, seed=args.seed, valuation_date=args.valuation_date)
    report = run(args.data, args.out, args.valuation_date, args.alpha, args.seed,
                 shift_correction=not args.no_shift_correction)
    _print_summary(report)
    print(f"\nwrote {args.out / 'valuations.csv'} and {args.out / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
