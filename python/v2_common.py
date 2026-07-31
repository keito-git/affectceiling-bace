"""Shared loaders for the methodology-v2 experiments (E1').

Centralises: raw-annotation loading, the frozen A/B split join, granularity
maps (reused from run_e1_ceiling), categorical count-matrix construction with a
side filter, and annotation-record extraction for deconvolution. Read-only on
data CSVs and on results/ab_split.csv.
"""
from __future__ import annotations

import glob
import os

import numpy as np
import pandas as pd

from run_e1_ceiling import (EMOTIONS, L1_GROUPS, L1_LABELS, L2_GROUPS,
                            L2_LABELS, build_maps, dominant_category)

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "..", "data")
RESULTS_DIR = os.path.join(HERE, "..", "results")

L1_NU = np.array([len(L1_GROUPS[l]) for l in L1_LABELS], dtype=float) / 28.0
L2_NU = np.array([len(L2_GROUPS[l]) for l in L2_LABELS], dtype=float) / 28.0


def load_annotations() -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(DATA_DIR, "goemotions_*.csv")))
    cols = ["id", "rater_id", "example_very_unclear"] + EMOTIONS
    df = pd.concat([pd.read_csv(f, usecols=cols) for f in files],
                   ignore_index=True)
    bad = df[EMOTIONS].isna().any(axis=1)
    if bad.any():
        df = df[~bad].reset_index(drop=True)
    return df


def load_ab_split() -> pd.DataFrame:
    p = os.path.join(RESULTS_DIR, "ab_split.csv")
    return pd.read_csv(p).rename(columns={"example_id": "id"})


def attach_side(df: pd.DataFrame, ab: pd.DataFrame) -> pd.DataFrame:
    """Left-join the frozen side label onto each annotation row.

    Rows from n_i=1 examples get side=NaN and are dropped by side filters.
    """
    return df.merge(ab[["id", "rater_id", "side"]], on=["id", "rater_id"], how="left")


def side_mask(df: pd.DataFrame, side: str) -> np.ndarray:
    if side == "all":
        return df["side"].notna().values
    return (df["side"] == side).values


def granularity_maps(name: str):
    if name == "L1":
        labels, groups = L1_LABELS, L1_GROUPS
    elif name == "L2":
        labels, groups = L2_LABELS, L2_GROUPS
    else:
        raise ValueError(name)
    K = len(labels)
    neutral_idx = labels.index("neutral")
    emo_to_cat = build_maps(labels, groups)
    return labels, groups, K, neutral_idx, emo_to_cat


def categorical_counts(df: pd.DataFrame, name: str):
    """(counts (M,K), example_ids (M,), n_i (M,), tie_frac, n_dropped).

    Dominant-category collapse per annotation row, then aggregate per example.
    Only examples with n_i>=2 (after dropping no-emotion rows) are returned.
    """
    labels, groups, K, neutral_idx, emo_to_cat = granularity_maps(name)
    multihot = df[EMOTIONS].values.astype(float)
    dom, n_dropped, n_tie = dominant_category(multihot, emo_to_cat, K, neutral_idx)
    mask = dom >= 0
    ids = df["id"].values[mask]
    y = dom[mask]
    uniq, inv = np.unique(ids, return_inverse=True)
    counts = np.zeros((uniq.size, K))
    np.add.at(counts, (inv, y), 1.0)
    n_i = counts.sum(axis=1)
    keep = n_i >= 2
    tie_frac = n_tie / max(multihot.shape[0], 1)
    return counts[keep], uniq[keep], n_i[keep], tie_frac, n_dropped


def annotation_records(df: pd.DataFrame, name: str):
    """Per-annotation records for deconvolution (dominant category per row).

    Returns dict: rec_i (example idx), rec_a (annotator idx), rec_y (category),
    counts (M,K raw), example_ids (M,), n_annotators, K, nu.
    """
    labels, groups, K, neutral_idx, emo_to_cat = granularity_maps(name)
    multihot = df[EMOTIONS].values.astype(float)
    dom = dominant_category(multihot, emo_to_cat, K, neutral_idx)[0]
    mask = dom >= 0
    ids = df["id"].values[mask]
    raters = df["rater_id"].values[mask]
    y = dom[mask].astype(int)
    ex_uniq, rec_i = np.unique(ids, return_inverse=True)
    a_uniq, rec_a = np.unique(raters, return_inverse=True)
    counts = np.zeros((ex_uniq.size, K))
    np.add.at(counts, (rec_i, y), 1.0)
    n_i = counts.sum(axis=1)
    nu = L1_NU if name == "L1" else L2_NU
    return {"rec_i": rec_i, "rec_a": rec_a, "rec_y": y, "counts": counts,
            "example_ids": ex_uniq, "n_i": n_i, "K": K, "nu": nu,
            "n_annotators": a_uniq.size, "annotator_ids": a_uniq}


def binary_counts(df: pd.DataFrame, min_n: int = 2):
    """Per-label binary counts: c (M,28) marks per emotion, n_i (M,), ids (M,).

    Examples with n_i >= min_n are returned. Use min_n=2 for per-example floors;
    use min_n=1 for the B-side F1 evaluation (per-annotation, n_B=1 is valid).
    """
    multihot = df[EMOTIONS].values.astype(float)
    ids = df["id"].values
    uniq, inv = np.unique(ids, return_inverse=True)
    c = np.zeros((uniq.size, len(EMOTIONS)))
    np.add.at(c, inv, multihot)
    n_i = np.zeros(uniq.size)
    np.add.at(n_i, inv, 1.0)
    keep = n_i >= min_n
    return c[keep], n_i[keep], uniq[keep]
