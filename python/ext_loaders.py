"""Loaders for the extension corpora (C2 cross-dataset predictability map).

Read-only on data/ext/*. Each loader returns per-example count vectors plus, when
per-annotator identity is available (MD-Agreement, EPIC), long-form annotation
records suitable for build_ab_split.build_split and deconvolution.deconvolve.

Corpora
-------
- MD-Agreement (offensiveness, binary): 5 fixed annotators/example, 819-annotator
  pool, 10,753 examples across train/dev/test json.  category 0=not, 1=offensive.
- EPIC (irony, binary): long-form (1 row = 1 annotator x 1 example), 74 annotators,
  3,000 examples.  label 'iro'->1 (positive), 'not'->0.
- BRIGHTER eng (6 emotions, ordinal 0-3): per-annotator intensity lists, NO
  annotator ids (full-annotation only).  Two views are exposed:
    * binary : intensity>=1 => "emotion present" (threshold 1; 0 is the only
               "absent" level on the 0-3 ordinal scale).
    * ordinal: intensity level 0..3 as a K=4 category.

The binary noise distribution for deconvolution is uniform over the two classes
nu=[0.5,0.5] ("inattentive annotator picks a class at random"), the standalone-
binary analogue of the group-size-proportional nu used for GoEmotions granularities.
"""
from __future__ import annotations

import csv
import glob
import json
import os
from collections import defaultdict

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
EXT_DIR = os.path.join(HERE, "..", "data", "ext")

BINARY_NU = np.array([0.5, 0.5])


def load_md_agreement():
    """Return (records_df, counts2 (M,2), n_i (M,), example_ids (M,)).

    records_df columns: example_id, rater_id, y (0/1).  counts2[:,1] = #offensive.
    """
    files = sorted(glob.glob(os.path.join(EXT_DIR, "md_agreement", "MD-Agreement_*.json")))
    ex_id, rater_id, y = [], [], []
    for f in files:
        split = os.path.basename(f).replace("MD-Agreement_", "").replace(".json", "")
        d = json.load(open(f))
        for k, v in d.items():
            eid = f"{split}:{k}"
            anns = [a for a in str(v["annotations"]).split(",") if a != ""]
            who = [a for a in str(v["annotators"]).split(",") if a != ""]
            for lab, w in zip(anns, who):
                ex_id.append(eid); rater_id.append(w); y.append(int(lab))
    df = pd.DataFrame({"example_id": ex_id, "rater_id": rater_id, "y": y})
    counts2, n_i, ids = _binary_counts_from_records(df)
    return df, counts2, n_i, ids


def load_epic():
    """Return (records_df, counts2 (M,2), n_i (M,), example_ids (M,)).

    label 'iro'->1, 'not'->0.  id column = id_original, annotator column = user.
    """
    f = os.path.join(EXT_DIR, "epic", "EPICorpus.csv")
    rows = list(csv.DictReader(open(f, newline="")))
    ex_id = [r["id_original"] for r in rows]
    rater_id = [r["user"] for r in rows]
    y = [1 if r["label"] == "iro" else 0 for r in rows]
    df = pd.DataFrame({"example_id": ex_id, "rater_id": rater_id, "y": y})
    counts2, n_i, ids = _binary_counts_from_records(df)
    return df, counts2, n_i, ids


def _binary_counts_from_records(df: pd.DataFrame):
    """Per-example [c0, c1] counts and n_i from long-form binary records."""
    ids, inv = np.unique(df["example_id"].values, return_inverse=True)
    counts2 = np.zeros((ids.size, 2))
    np.add.at(counts2, (inv, df["y"].values.astype(int)), 1.0)
    n_i = counts2.sum(axis=1)
    return counts2, n_i, ids


def binary_records_dict(df: pd.DataFrame, min_n: int = 2):
    """Records dict for deconvolution.deconvolve (binary, nu=[0.5,0.5]).

    Restricted to examples with n_i >= min_n. Returns the same key layout as
    v2_common.annotation_records.
    """
    ex_uniq, rec_i = np.unique(df["example_id"].values, return_inverse=True)
    a_uniq, rec_a = np.unique(df["rater_id"].values, return_inverse=True)
    rec_y = df["y"].values.astype(int)
    counts = np.zeros((ex_uniq.size, 2))
    np.add.at(counts, (rec_i, rec_y), 1.0)
    n_i = counts.sum(axis=1)
    keep_ex = n_i >= min_n
    keep_rec = keep_ex[rec_i]
    old2new = -np.ones(ex_uniq.size, dtype=int)
    old2new[keep_ex] = np.arange(keep_ex.sum())
    rec_i2 = old2new[rec_i[keep_rec]]
    rec_a2 = rec_a[keep_rec]
    rec_y2 = rec_y[keep_rec]
    a_present, rec_a2 = np.unique(rec_a2, return_inverse=True)
    counts2 = counts[keep_ex]
    return {"rec_i": rec_i2, "rec_a": rec_a2, "rec_y": rec_y2,
            "counts": counts2, "example_ids": ex_uniq[keep_ex],
            "n_i": n_i[keep_ex], "K": 2, "nu": BINARY_NU,
            "n_annotators": a_present.size,
            "annotator_ids": a_uniq[a_present]}


BRIGHTER_EMOTIONS = ["anger", "sadness", "fearanx", "happiness",
                     "surprise", "social_warmth"]


def load_brighter():
    """Return dict: per-emotion binary counts and ordinal (K=4) counts.

    binary[e]  = (counts2 (M,2), n_i (M,))  with c1 = #(intensity>=1).
    ordinal[e] = (counts4 (M,4), n_i (M,))  over intensity levels 0..3.
    example_ids (M,) shared across emotions (all examples fully rated on all 6).
    """
    f = os.path.join(EXT_DIR, "brighter", "eng.csv")
    per = defaultdict(dict)
    with open(f, newline="") as fh:
        r = csv.reader(fh)
        next(r)
        for row in r:
            _id, emo = row[0], row[2]
            ratings = [int(x) for x in row[3:] if x != ""]
            per[_id][emo] = ratings
    ids = sorted(per.keys())
    M = len(ids)
    binary, ordinal = {}, {}
    for e in BRIGHTER_EMOTIONS:
        c2 = np.zeros((M, 2)); c4 = np.zeros((M, 4)); ni = np.zeros(M)
        for i, eid in enumerate(ids):
            rr = np.asarray(per[eid][e])
            ni[i] = rr.size
            c2[i, 1] = (rr >= 1).sum()
            c2[i, 0] = (rr == 0).sum()
            for lvl in range(4):
                c4[i, lvl] = (rr == lvl).sum()
        binary[e] = (c2, ni)
        ordinal[e] = (c4, ni)
    return {"example_ids": np.array(ids), "n_i": binary[BRIGHTER_EMOTIONS[0]][1],
            "binary": binary, "ordinal": ordinal, "emotions": BRIGHTER_EMOTIONS}
