"""Step 1: freeze the annotator A/B split.

For every example with n_i >= 2 annotators, partition the annotators into two
disjoint sides: |A_i| = ceil(n_i/2) (A-priority on odd n), |B_i| = floor(n_i/2).
Deterministic: annotation records are sorted by (example_id, rater_id); a single
default_rng(SEED_SPLIT=20260723) permutes each example's annotators in ascending
example_id order; the first ceil(n/2) go to A. The table (example_id, rater_id,
side) is written once to results/ab_split.csv and every downstream experiment
READS this table (never regenerates it).

Read-only on the data CSVs.
"""
from __future__ import annotations

import glob
import math
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "..", "data")
RESULTS_DIR = os.path.join(HERE, "..", "results")
SEED_SPLIT = 20260723


def load_records() -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(DATA_DIR, "goemotions_*.csv")))
    dfs = [pd.read_csv(f, usecols=["id", "rater_id"]) for f in files]
    df = pd.concat(dfs, ignore_index=True)
    return df.rename(columns={"id": "example_id"})


def build_split(records: pd.DataFrame, seed: int = SEED_SPLIT):
    records = records.sort_values(["example_id", "rater_id"]).reset_index(drop=True)
    rng = np.random.default_rng(seed)
    ex_ids = records["example_id"].values
    rater_ids = records["rater_id"].values
    uniq_ex, first_idx, counts = np.unique(ex_ids, return_index=True, return_counts=True)
    order = np.argsort(first_idx)
    out_ex, out_rater, out_side = [], [], []
    n_excluded_ni1 = 0
    for gi in order:
        start = first_idx[gi]
        n = counts[gi]
        if n < 2:
            n_excluded_ni1 += 1
            continue
        sl = slice(start, start + n)
        raters = rater_ids[sl]
        perm = rng.permutation(n)
        nA = math.ceil(n / 2)
        side = np.array(["B"] * n, dtype=object)
        side[perm[:nA]] = "A"
        out_ex.extend([uniq_ex[gi]] * n)
        out_rater.extend(raters.tolist())
        out_side.extend(side.tolist())
    table = pd.DataFrame({"example_id": out_ex, "rater_id": out_rater, "side": out_side})
    return table, n_excluded_ni1


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    rec = load_records()
    n_rows = len(rec)
    dup = int(rec.duplicated(subset=["example_id", "rater_id"]).sum())
    print(f"[load] {n_rows:,} annotation rows | duplicate (example,rater) pairs: {dup}")

    table, n_excl = build_split(rec)
    out_path = os.path.join(RESULTS_DIR, "ab_split.csv")
    table.to_csv(out_path, index=False)
    print(f"[written] {os.path.abspath(out_path)}  rows={len(table):,}")
    print(f"[examples] n_i=1 excluded (no split)={n_excl:,} | "
          f"examples split={table['example_id'].nunique():,}")

    vc = table["side"].value_counts()
    print(f"[side counts] A={vc.get('A',0):,}  B={vc.get('B',0):,}  "
          f"A-fraction={vc.get('A',0)/len(table):.4f}")

    ratio = table.assign(isA=(table["side"] == "A").astype(float)) \
                 .groupby("rater_id")["isA"].mean()
    print(f"[annotator A-side ratio] n_raters={ratio.size} "
          f"min={ratio.min():.3f} max={ratio.max():.3f} "
          f"mean={ratio.mean():.3f} std={ratio.std():.4f}")
    worst = (ratio - 0.5).abs().sort_values(ascending=False).head(5)
    print("  most-biased raters (|ratio-0.5|):")
    for rid, dev in worst.items():
        print(f"    rater {rid}: A-ratio={ratio[rid]:.3f} (dev {dev:+.3f})")


if __name__ == "__main__":
    main()
