"""Data audit for GoEmotions full dataset (raw per-annotation rows).

Confirms methodology-v1 Section 2.4 prerequisites:
- raw per-annotator labels present (rater_id)
- annotators-per-example distribution (n_i)
- label format (multi-label, 27 emotions + neutral)
- example counts
This is a read-only audit. No files are modified.
"""
from __future__ import annotations
import glob
import os
import numpy as np
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")

EMOTIONS = [
    "admiration", "amusement", "anger", "annoyance", "approval", "caring",
    "confusion", "curiosity", "desire", "disappointment", "disapproval",
    "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief",
    "joy", "love", "nervousness", "optimism", "pride", "realization",
    "relief", "remorse", "sadness", "surprise", "neutral",
]


def load() -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(DATA_DIR, "goemotions_*.csv")))
    dfs = [pd.read_csv(f) for f in files]
    return pd.concat(dfs, ignore_index=True)


def main() -> None:
    df = load()
    print(f"[shape] total annotation rows: {len(df):,}  columns: {len(df.columns)}")
    print(f"[columns] {list(df.columns)}")

    has_rater = "rater_id" in df.columns
    print(f"[rater_id present] {has_rater}")
    if has_rater:
        print(f"[unique raters] {df['rater_id'].nunique()}")

    id_col = "id" if "id" in df.columns else df.columns[0]
    n_examples = df[id_col].nunique()
    print(f"[unique examples] {n_examples:,}  (id col = '{id_col}')")

    ann_per_ex = df.groupby(id_col).size()
    print("[annotators per example n_i] "
          f"min={ann_per_ex.min()} max={ann_per_ex.max()} "
          f"mean={ann_per_ex.mean():.2f} median={int(ann_per_ex.median())}")
    vc = ann_per_ex.value_counts().sort_index()
    print("[n_i distribution]")
    for k, v in vc.items():
        print(f"    n_i={k}: {v:,} examples ({100*v/n_examples:.1f}%)")

    emo_cols = [c for c in EMOTIONS if c in df.columns]
    print(f"[emotion label cols present] {len(emo_cols)}/28")

    if emo_cols:
        labels_per_row = df[emo_cols].sum(axis=1)
        print("[labels per annotation row] "
              f"mean={labels_per_row.mean():.3f} "
              f"max={int(labels_per_row.max())} "
              f"pct_multi={100*(labels_per_row>1).mean():.1f}%")
        rates = df[emo_cols].mean().sort_values(ascending=False)
        print("[top emotion base rates]")
        for e, r in rates.head(8).items():
            print(f"    {e}: {r:.4f}")
        print("[rarest emotion base rates]")
        for e, r in rates.tail(5).items():
            print(f"    {e}: {r:.4f}")

    for flag in ("example_very_unclear",):
        if flag in df.columns:
            print(f"[{flag}] {df[flag].mean():.4f} of rows flagged")


if __name__ == "__main__":
    main()
