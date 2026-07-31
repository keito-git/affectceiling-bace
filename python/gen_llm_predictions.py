"""Generate 28-label GoEmotions predictions from a *few-shot LLM* (a distinct
capability class from the fine-tuned transformer classifiers) on the official
GoEmotions TEST examples, for the multi-model reach-ratio (C1) analysis.

This is FEW-SHOT PROMPTING (no fine-tuning). Each test text is classified by an
LLM into the 28 GoEmotions labels (multi-label allowed). The LLM sees the fixed
label list with short glosses and a small set of hand-written few-shot examples
(NOT drawn from the test split). The returned labels are written as a hard 0/1
multi-hot vector, with the SAME schema/columns as e2_sota_predictions.csv
('id' + 28 EMOTIONS columns in EMOTIONS order). Only ids also present in the
reference SOTA prediction file are scored, so the downstream eval intersection
(official-test AND B-side AND model-scored) is byte-identical to E2's.

The API key is read from the OPENROUTER_API_KEY environment variable and never
logged. Read-only on data/ and on results/e2_sota_predictions.csv. Writes only
results/e2_<tag>_predictions.csv and results/e2_<tag>_meta.json. Does not touch
any existing python module.

Usage:
    python gen_llm_predictions.py [openrouter_model_id] [tag] [max_workers]
    (defaults: openai/gpt-4o-mini  gpt4omini_fewshot  12)
"""
from __future__ import annotations

import json
import os
import re
import ssl
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

from run_e1_ceiling import EMOTIONS, DATA_DIR, RESULTS_DIR

SPLITS_DIR = os.path.join(DATA_DIR, "ext", "goemotions_splits")
API_URL = "https://openrouter.ai/api/v1/chat/completions"
_CTX = ssl.create_default_context()
_CTX.check_hostname = False
_CTX.verify_mode = ssl.CERT_NONE

GLOSS = {
    "admiration": "finding something impressive or worthy of respect",
    "amusement": "finding something funny or entertaining",
    "anger": "strong displeasure or antagonism",
    "annoyance": "mild anger, irritation",
    "approval": "favorable opinion, agreement",
    "caring": "kindness and concern for others",
    "confusion": "lack of understanding, uncertainty",
    "curiosity": "interest, wanting to know more",
    "desire": "wanting something, wishing",
    "disappointment": "sadness from unmet expectations",
    "disapproval": "unfavorable opinion, disagreement",
    "disgust": "revulsion, strong distaste",
    "embarrassment": "self-conscious discomfort, shame",
    "excitement": "great enthusiasm and eagerness",
    "fear": "being afraid, worried about a threat",
    "gratitude": "thankfulness, appreciation",
    "grief": "intense sorrow, especially at a loss",
    "joy": "happiness, pleasure",
    "love": "strong affection",
    "nervousness": "anxiety, worry, unease",
    "optimism": "hopefulness about the future",
    "pride": "satisfaction from one's own achievements",
    "realization": "becoming aware of something",
    "relief": "reassurance after anxiety or distress",
    "remorse": "regret, guilt",
    "sadness": "unhappiness, sorrow",
    "surprise": "being astonished by something unexpected",
    "neutral": "no clear emotion expressed",
}

FEWSHOT = [
    ("Thank you so much, this genuinely made my whole day!", ["gratitude", "joy"]),
    ("Wait, I don't get it, how does that even work?", ["confusion", "curiosity"]),
    ("They cancelled the show again. I was really looking forward to it.",
     ["disappointment", "sadness"]),
    ("lmao that is the funniest thing I've seen all week", ["amusement"]),
    ("Congratulations on the promotion, you totally earned it!",
     ["admiration", "approval"]),
    ("The meeting is scheduled for 3pm in room B.", ["neutral"]),
    ("Honestly this is disgusting and whoever did it should be ashamed.",
     ["disgust", "disapproval"]),
    ("I'm so nervous about the results, I can barely sit still.",
     ["nervousness", "fear"]),
]

LABEL_LIST = ", ".join(EMOTIONS)


def build_messages(text: str):
    gl = "\n".join(f"- {e}: {GLOSS[e]}" for e in EMOTIONS)
    ex = "\n".join(
        f'TEXT: {t}\nLABELS: {json.dumps(ls)}' for t, ls in FEWSHOT)
    system = (
        "You are an expert annotator for the GoEmotions taxonomy. You label a "
        "short English text (often a Reddit comment) with every emotion that is "
        "clearly expressed. You must choose ONLY from this fixed label set of 28 "
        f"labels:\n{gl}\n\n"
        "Rules: multiple labels are allowed when several emotions are clearly "
        "present. If no emotion is clearly expressed, output exactly "
        '["neutral"]. Do not output "neutral" together with other emotions. '
        "Respond with ONLY a JSON array of label strings, nothing else."
    )
    user = (
        f"Here are examples:\n{ex}\n\n"
        f"Now label this text. Valid labels: {LABEL_LIST}.\n"
        f"TEXT: {text}\nLABELS:"
    )
    return [{"role": "system", "content": system},
            {"role": "user", "content": user}]


def load_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("Set the OPENROUTER_API_KEY environment variable.")
    return key


def load_test_texts():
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


_EMO_SET = set(EMOTIONS)


def parse_labels(content: str):
    """Extract label strings from the LLM reply -> set of valid EMOTIONS."""
    labels = None
    m = re.search(r"\[.*\]", content, re.S)
    if m:
        try:
            arr = json.loads(m.group(0))
            if isinstance(arr, list):
                labels = [str(x).strip().lower() for x in arr]
        except Exception:
            labels = None
    if labels is None:
        toks = re.findall(r"[a-z]+", content.lower())
        labels = toks
    keep = [l for l in labels if l in _EMO_SET]
    return set(keep)


def call_one(key, model, text, max_retries=4):
    body = json.dumps({
        "model": model,
        "messages": build_messages(text),
        "max_tokens": 60,
        "temperature": 0,
    }).encode()
    last = None
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(
                API_URL, data=body,
                headers={"Authorization": f"Bearer {key}",
                         "Content-Type": "application/json",
                         "HTTP-Referer": "https://local.research",
                         "X-Title": "AffectCeiling-C1"})
            with urllib.request.urlopen(req, timeout=60, context=_CTX) as r:
                d = json.load(r)
            content = d["choices"][0]["message"]["content"]
            cost = float(d.get("usage", {}).get("cost", 0.0) or 0.0)
            return parse_labels(content), cost, None
        except Exception as e:
            last = repr(e)[:200]
            time.sleep(1.5 * (attempt + 1))
    return None, 0.0, last


def main():
    model = sys.argv[1] if len(sys.argv) > 1 else "openai/gpt-4o-mini"
    tag = sys.argv[2] if len(sys.argv) > 2 else "gpt4omini_fewshot"
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 12

    key = load_key()
    id2txt = load_test_texts()
    ref_ids = load_reference_ids()
    ids = sorted(i for i in id2txt if i in ref_ids)
    print(f"[{tag}] model={model} test-ids-with-text={len(id2txt)} "
          f"scored(intersect ref SOTA)={len(ids)} workers={workers}", flush=True)

    out = np.zeros((len(ids), len(EMOTIONS)), dtype=np.float64)
    ncol = {e: k for k, e in enumerate(EMOTIONS)}
    total_cost = 0.0
    failed = []
    done = 0
    t0 = time.time()

    def work(j):
        labs, cost, err = call_one(key, model, id2txt[ids[j]])
        return j, labs, cost, err

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(work, j) for j in range(len(ids))]
        for fut in as_completed(futs):
            j, labs, cost, err = fut.result()
            total_cost += cost
            if labs is None:
                failed.append(ids[j])
            else:
                if not labs:
                    labs = {"neutral"}
                for l in labs:
                    out[j, ncol[l]] = 1.0
            done += 1
            if done % 250 == 0:
                rate = done / (time.time() - t0)
                print(f"[{tag}] {done}/{len(ids)} cost=${total_cost:.4f} "
                      f"fail={len(failed)} {rate:.1f}/s", flush=True)

    for fid in failed:
        j = ids.index(fid)
        if out[j].sum() == 0:
            out[j, ncol["neutral"]] = 1.0

    df = pd.DataFrame(out, columns=EMOTIONS)
    df.insert(0, "id", ids)
    path = os.path.join(RESULTS_DIR, f"e2_{tag}_predictions.csv")
    df.to_csv(path, index=False)

    meta = {
        "model": model, "tag": tag, "provider": "openrouter",
        "method": "few-shot prompting (no fine-tuning)",
        "n_fewshot_exemplars": len(FEWSHOT), "temperature": 0,
        "multilabel": True, "n_labels": len(EMOTIONS),
        "n_scored": len(ids), "n_failed_all_retries": len(failed),
        "failed_ids": failed[:50], "total_cost_usd": round(total_cost, 4),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(os.path.join(RESULTS_DIR, f"e2_{tag}_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)

    top = np.array(EMOTIONS)[out.argmax(axis=1)]
    vc = pd.Series(top).value_counts().head(6)
    mean_labels = out.sum(axis=1).mean()
    print(f"[{tag}] WROTE {os.path.abspath(path)} rows={len(df)} "
          f"cost=${total_cost:.4f} failed={len(failed)} "
          f"mean_labels/ex={mean_labels:.2f}", flush=True)
    print(f"[{tag}] top-1 label freq (head): {dict(vc)}", flush=True)


if __name__ == "__main__":
    main()
