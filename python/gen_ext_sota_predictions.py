"""C2 cross-task SOTA inference: score public, INFERENCE-ONLY classifiers on the
three extension corpora so their error can be decomposed against the fixed
e_ext_ceiling ceilings (run_e_crosstask_decomp.py).

Models (all real, HF-hosted, no fine-tuning here -- inference only):
  - MD-Agreement (offensiveness, binary):
        cardiffnlp/twitter-roberta-base-offensive
        id2label {0: non-offensive, 1: offensive}. positive=offensive -> task y=1.
  - EPIC (irony, binary):
        cardiffnlp/twitter-roberta-base-irony
        id2label {0: non_irony, 1: irony}. positive=irony -> task y=1 ('iro').
  - BRIGHTER eng (6 emotions, per-emotion binary presence):
        SamLowe/roberta-base-go_emotions  (28-label multi-label sigmoid)
        mapped to BRIGHTER's 6 emotions (mapping below; social_warmth and
        fearanx are COMPOSITE / approximate -- documented, not exact 1:1).

Writes results/e2_ext_{md,epic,brighter}_predictions.csv (id + prob columns).
Read-only on data/ext/*. Creates new files only; touches no existing CSV.

cardiffnlp preprocessing: user mentions -> "@user", urls -> "http" (their
official convention). MD-Agreement's pre-anonymised "<user>" tokens are mapped
to "@user" so the text matches the classifier's training distribution.
"""
from __future__ import annotations

import csv
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np
import torch
from transformers import (AutoModelForSequenceClassification, AutoTokenizer)

HERE = os.path.dirname(os.path.abspath(__file__))
EXT_DIR = os.path.join(HERE, "..", "data", "ext")
RESULTS_DIR = os.path.join(HERE, "..", "results")

DEVICE = ("mps" if torch.backends.mps.is_available()
          else "cuda" if torch.cuda.is_available() else "cpu")
BATCH = 64
MAXLEN = 128

BRIGHTER_EMOTIONS = ["anger", "sadness", "fearanx", "happiness",
                     "surprise", "social_warmth"]
BRIGHTER_MAP = {
    "anger": ["anger", "annoyance"],
    "sadness": ["sadness", "grief", "disappointment", "remorse"],
    "fearanx": ["fear", "nervousness"],
    "happiness": ["joy", "excitement", "amusement"],
    "surprise": ["surprise"],
    "social_warmth": ["love", "caring", "gratitude", "admiration", "desire"],
}


def cardiff_preprocess(text: str) -> str:
    text = text.replace("<user>", "@user").replace("<url>", "http")
    out = []
    for tok in text.split(" "):
        if tok.startswith("@") and len(tok) > 1:
            tok = "@user"
        elif tok.startswith("http"):
            tok = "http"
        out.append(tok)
    return " ".join(out)


@torch.no_grad()
def score_binary(model_name, texts, positive_label_substr):
    tok = AutoTokenizer.from_pretrained(model_name)
    mod = AutoModelForSequenceClassification.from_pretrained(model_name).to(DEVICE)
    mod.eval()
    id2label = {int(k): v for k, v in mod.config.id2label.items()}
    pos_idx = [i for i, v in id2label.items()
               if positive_label_substr.lower() in v.lower()
               and not v.lower().replace("-", "_").startswith(("non_", "not_"))]
    assert len(pos_idx) == 1, f"{model_name}: positive index ambiguous {id2label}"
    pos = pos_idx[0]
    print(f"  [{model_name}] id2label={id2label}  positive_idx={pos}")
    probs = np.empty(len(texts), dtype=float)
    for s in range(0, len(texts), BATCH):
        batch = texts[s:s + BATCH]
        enc = tok(batch, return_tensors="pt", truncation=True,
                  max_length=MAXLEN, padding=True).to(DEVICE)
        logits = mod(**enc).logits
        p = torch.softmax(logits, dim=-1)[:, pos].detach().cpu().numpy()
        probs[s:s + len(batch)] = p
    return probs


@torch.no_grad()
def score_multilabel_goemotions(model_name, texts):
    tok = AutoTokenizer.from_pretrained(model_name)
    mod = AutoModelForSequenceClassification.from_pretrained(model_name).to(DEVICE)
    mod.eval()
    id2label = {int(k): v for k, v in mod.config.id2label.items()}
    label2id = {v: k for k, v in id2label.items()}
    print(f"  [{model_name}] n_labels={len(id2label)}")
    emo_idx = {e: [label2id[g] for g in gs if g in label2id]
               for e, gs in BRIGHTER_MAP.items()}
    for e, gs in BRIGHTER_MAP.items():
        missing = [g for g in gs if g not in label2id]
        if missing:
            print(f"    WARN {e}: labels not in model -> {missing}")
    P = np.empty((len(texts), len(BRIGHTER_EMOTIONS)), dtype=float)
    for s in range(0, len(texts), BATCH):
        batch = texts[s:s + BATCH]
        enc = tok(batch, return_tensors="pt", truncation=True,
                  max_length=MAXLEN, padding=True).to(DEVICE)
        sig = torch.sigmoid(mod(**enc).logits).detach().cpu().numpy()
        for j, e in enumerate(BRIGHTER_EMOTIONS):
            idx = emo_idx[e]
            P[s:s + len(batch), j] = 1.0 - np.prod(1.0 - sig[:, idx], axis=1)
    return P, emo_idx


def load_md_texts():
    files = sorted(glob.glob(os.path.join(EXT_DIR, "md_agreement",
                                          "MD-Agreement_*.json")))
    ids, texts = [], []
    for f in files:
        split = os.path.basename(f).replace("MD-Agreement_", "").replace(".json", "")
        d = json.load(open(f))
        for k, v in d.items():
            ids.append(f"{split}:{k}")
            texts.append(cardiff_preprocess(str(v["text"])))
    return ids, texts


def load_epic_texts():
    f = os.path.join(EXT_DIR, "epic", "EPICorpus.csv")
    txt = {}
    for r in csv.DictReader(open(f, newline="")):
        txt.setdefault(r["id_original"], cardiff_preprocess(str(r["text"])))
    ids = sorted(txt.keys())
    return ids, [txt[i] for i in ids]


def load_brighter_texts():
    f = os.path.join(EXT_DIR, "brighter", "eng.csv")
    txt = {}
    with open(f, newline="") as fh:
        r = csv.reader(fh)
        next(r)
        for row in r:
            txt.setdefault(row[0], str(row[1]))
    ids = sorted(txt.keys())
    return ids, [txt[i] for i in ids]


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    print(f"[device] {DEVICE}")

    ids, texts = load_md_texts()
    print(f"\n== MD-Agreement offensiveness  N={len(ids)} texts")
    p = score_binary("cardiffnlp/twitter-roberta-base-offensive", texts, "offensive")
    import pandas as pd
    pd.DataFrame({"example_id": ids, "prob_offensive": p}).to_csv(
        os.path.join(RESULTS_DIR, "e2_ext_md_predictions.csv"), index=False)
    print(f"  base-rate pred>=0.5 = {(p >= 0.5).mean():.3f}")

    ids, texts = load_epic_texts()
    print(f"\n== EPIC irony  N={len(ids)} texts")
    p = score_binary("cardiffnlp/twitter-roberta-base-irony", texts, "irony")
    pd.DataFrame({"example_id": ids, "prob_irony": p}).to_csv(
        os.path.join(RESULTS_DIR, "e2_ext_epic_predictions.csv"), index=False)
    print(f"  base-rate pred>=0.5 = {(p >= 0.5).mean():.3f}")

    ids, texts = load_brighter_texts()
    print(f"\n== BRIGHTER emotion (6, per-emotion presence)  N={len(ids)} texts")
    P, emo_idx = score_multilabel_goemotions("SamLowe/roberta-base-go_emotions", texts)
    out = {"example_id": ids}
    for j, e in enumerate(BRIGHTER_EMOTIONS):
        out[f"prob_{e}"] = P[:, j]
    pd.DataFrame(out).to_csv(
        os.path.join(RESULTS_DIR, "e2_ext_brighter_predictions.csv"), index=False)
    for j, e in enumerate(BRIGHTER_EMOTIONS):
        print(f"  {e:<14} mapped_idx={emo_idx[e]}  pred>=0.5 rate={(P[:, j] >= 0.5).mean():.3f}")

    print("\n[done] wrote e2_ext_{md,epic,brighter}_predictions.csv")


if __name__ == "__main__":
    main()
