"""Generate 28-label sigmoid predictions for an additional GoEmotions classifier
on the official TEST examples, for the multi-model reach-ratio (C1) analysis.

This is INFERENCE ONLY (no fine-tuning). It writes a new
results/e2_<tag>_predictions.csv with the SAME schema as e2_sota_predictions.csv
(column 'id' + the 28 EMOTIONS columns, in EMOTIONS order). Text is taken from
the official GoEmotions test split (data/ext/goemotions_splits/test.tsv). Only
ids that are also present in the reference SOTA prediction file are scored, so
the downstream eval intersection (official-test AND B-side AND model-scored) is
byte-identical to E2's for every model.

Read-only on data/ and on results/e2_sota_predictions.csv. Writes only
results/e2_<tag>_predictions.csv. Does not touch any existing python module.

Usage:
    python gen_model_predictions.py <hf_model_name> <tag>
"""
from __future__ import annotations

import os
import sys
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from run_e1_ceiling import EMOTIONS, DATA_DIR, RESULTS_DIR

SPLITS_DIR = os.path.join(DATA_DIR, "ext", "goemotions_splits")
MAX_LEN = 64
BATCH = 32


def load_test_texts():
    """id -> text for official-test examples (text \t labels \t id)."""
    path = os.path.join(SPLITS_DIR, "test.tsv")
    id2txt = {}
    with open(path) as fh:
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 3:
                id2txt[parts[2]] = parts[0]
    return id2txt


def load_reference_ids():
    df = pd.read_csv(os.path.join(RESULTS_DIR, "e2_sota_predictions.csv"),
                     usecols=["id"])
    return set(df["id"].tolist())


def build_model(name):
    tok = AutoTokenizer.from_pretrained(name)
    last = None
    for kw in (dict(), dict(trust_remote_code=True)):
        try:
            mod = AutoModelForSequenceClassification.from_pretrained(name, **kw)
            i2l = mod.config.id2label
            order = [i2l[i] for i in range(len(i2l))]
            if set(order) != set(EMOTIONS):
                raise ValueError(f"label set mismatch: {sorted(order)}")
            reidx = [order.index(e) for e in EMOTIONS]
            return tok, mod, reidx, ("trust_remote_code" in kw)
        except Exception as e:
            last = e
    raise RuntimeError(f"could not load {name}: {last!r}")


def main():
    name, tag = sys.argv[1], sys.argv[2]
    id2txt = load_test_texts()
    ref_ids = load_reference_ids()
    ids = sorted(i for i in id2txt if i in ref_ids)
    texts = [id2txt[i] for i in ids]
    print(f"[{tag}] model={name}  test-ids-with-text={len(id2txt)}  "
          f"scored(intersect ref SOTA)={len(ids)}", flush=True)

    tok, mod, reidx, remote = build_model(name)
    mod.eval()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mod.to(dev)
    print(f"[{tag}] loaded (trust_remote_code={remote}) on {dev}; "
          f"reidx[:5]={reidx[:5]}", flush=True)

    out = np.empty((len(ids), len(EMOTIONS)), dtype=np.float64)
    with torch.no_grad():
        for s in range(0, len(ids), BATCH):
            chunk = texts[s:s + BATCH]
            enc = tok(chunk, return_tensors="pt", padding=True,
                      truncation=True, max_length=MAX_LEN).to(dev)
            logits = mod(**enc).logits
            probs = torch.sigmoid(logits).cpu().numpy()
            out[s:s + BATCH] = probs[:, reidx]
            if s % (BATCH * 40) == 0:
                print(f"[{tag}] {s}/{len(ids)}", flush=True)

    df = pd.DataFrame(out, columns=EMOTIONS)
    df.insert(0, "id", ids)
    path = os.path.join(RESULTS_DIR, f"e2_{tag}_predictions.csv")
    df.to_csv(path, index=False)
    top = np.array(EMOTIONS)[out.argmax(axis=1)]
    vc = pd.Series(top).value_counts().head(5)
    print(f"[{tag}] WROTE {os.path.abspath(path)}  rows={len(df)}", flush=True)
    print(f"[{tag}] top-1 label freq (head): {dict(vc)}", flush=True)


if __name__ == "__main__":
    main()
