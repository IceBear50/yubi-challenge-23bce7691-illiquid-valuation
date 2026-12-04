"""Repeat the full pipeline over independent synthetic universes; report mean ± sd of metrics.

    PYTHONPATH=src python benchmarks/multi_seed.py --seeds 10
"""
import argparse
import json

import numpy as np
import pandas as pd

from illiquid_val.data import DEFAULT_VALUATION_DATE as VD
from illiquid_val.data import generate_universe
from illiquid_val.pipeline import evaluate, value_portfolio

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, default=10)
ap.add_argument("--alpha", type=float, default=0.10)
args = ap.parse_args()

rows = []
for seed in range(100, 100 + args.seeds):
    bonds, trades, truth, _ = generate_universe(seed=seed)
    res = value_portfolio(bonds, trades, VD, alpha=args.alpha, seed=seed)
    ev = evaluate(res, bonds, truth, VD, args.alpha)
    for m, d in ev["spread_bps"].items():
        rows.append({"seed": seed, "method": m, **d})
    rows.append({"seed": seed, "method": "price_space(weighted)", **ev["price"]})
df = pd.DataFrame(rows)
summary = df.groupby("method")[["coverage", "median_width", "mae", "mean_winkler"]].agg(["mean", "std"])
print(summary.round(3).to_string())
print(json.dumps({"seeds": args.seeds, "alpha": args.alpha}))
