"""Data audit for AffectCeiling extension datasets (raw per-annotation labels).

Mirrors python/audit_goemotions.py: confirms methodology-v1 Section 2.4
prerequisites for each extension corpus:
- raw per-annotator labels present (annotator ids or disaggregated label lists)
- annotators-per-example distribution (n_i: min/max/mean/median)
- label format / number of categories
- example counts and total annotator pool

Read-only audit. No source files are modified.

Covered:
- MD-Agreement (LeWiDi 2023, offensiveness, binary, ~5 fixed annotators)
- EPIC (irony, per-annotator rows with demographics)
- BRIGHTER / SemEval-2025 Task 11 eng subset (emotions, per-annotator intensities)
"""
from __future__ import annotations
import csv
import glob
import json
import os
import statistics as st
from collections import Counter, defaultdict

EXT_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "ext")


def _dist(ni: list[int]) -> str:
    return (f"min={min(ni)} max={max(ni)} "
            f"mean={sum(ni)/len(ni):.2f} median={int(st.median(ni))}")


def audit_md_agreement() -> None:
    print("=" * 70)
    print("MD-Agreement (LeWiDi 2023, offensiveness detection)")
    print("=" * 70)
    base = os.path.join(EXT_DIR, "md_agreement")
    files = sorted(glob.glob(os.path.join(base, "MD-Agreement_*.json")))
    if not files:
        print("[MISSING] no MD-Agreement_*.json found")
        return
    examples: dict[str, dict] = {}
    per_split = Counter()
    for f in files:
        split = os.path.basename(f).replace("MD-Agreement_", "").replace(".json", "")
        d = json.load(open(f))
        for k, v in d.items():
            examples[f"{split}:{k}"] = v
            per_split[split] += 1
    n_ex = len(examples)
    print(f"[files] {[os.path.basename(f) for f in files]}")
    print(f"[examples per split] {dict(per_split)}")
    print(f"[unique examples total] {n_ex:,}")

    ni = []
    raters = set()
    label_vals = Counter()
    for v in examples.values():
        anns = [a for a in str(v["annotations"]).split(",") if a != ""]
        who = [a for a in str(v["annotators"]).split(",") if a != ""]
        ni.append(len(anns))
        raters.update(who)
        for a in anns:
            label_vals[a] += 1
    print(f"[raw per-annotator labels present] annotations + annotators fields: True")
    print(f"[annotators per example n_i] {_dist(ni)}")
    vc = Counter(ni)
    print("[n_i distribution] " + ", ".join(f"{k}:{v}" for k, v in sorted(vc.items())))
    print(f"[label format] binary offensiveness; label values seen: "
          f"{dict(sorted(label_vals.items()))}")
    print(f"[number of categories] 2 (0=not offensive, 1=offensive)")
    print(f"[total distinct annotators] {len(raters)}")


def audit_epic() -> None:
    print("=" * 70)
    print("EPIC (English Perspectivist Irony Corpus)")
    print("=" * 70)
    f = os.path.join(EXT_DIR, "epic", "EPICorpus.csv")
    if not os.path.exists(f):
        print("[MISSING] EPICorpus.csv not found")
        return
    rows = list(csv.DictReader(open(f, newline="")))
    print(f"[annotation rows] {len(rows):,}")
    print(f"[columns] {list(rows[0].keys())}")
    id_col = "id_original"
    ann_col = "user"
    lab_col = "label"
    per_ex = defaultdict(list)
    raters = set()
    labels = Counter()
    for r in rows:
        per_ex[r[id_col]].append(r[ann_col])
        raters.add(r[ann_col])
        labels[r[lab_col]] += 1
    n_ex = len(per_ex)
    ni = [len(v) for v in per_ex.values()]
    print(f"[raw per-annotator rows present] annotator id col='{ann_col}': True")
    print(f"[unique examples] {n_ex:,} (id col='{id_col}')")
    print(f"[annotators per example n_i] {_dist(ni)}")
    vc = Counter(ni)
    print("[n_i distribution] " + ", ".join(f"{k}:{v}" for k, v in sorted(vc.items())))
    print(f"[label format] categorical irony label col='{lab_col}': {dict(labels)}")
    print(f"[number of categories] {len(labels)}")
    print(f"[total distinct annotators] {len(raters)}")


def audit_brighter_eng() -> None:
    print("=" * 70)
    print("BRIGHTER / SemEval-2025 Task 11 -- eng subset")
    print("=" * 70)
    f = os.path.join(EXT_DIR, "brighter", "eng.csv")
    if not os.path.exists(f):
        print("[MISSING] eng.csv not found")
        return
    per_ex = defaultdict(dict)
    emotions = set()
    val_counts = Counter()
    with open(f, newline="") as fh:
        r = csv.reader(fh)
        next(r)
        for row in r:
            _id, _text, emo = row[0], row[1], row[2]
            ratings = row[3:]
            per_ex[_id][emo] = ratings
            emotions.add(emo)
            for x in ratings:
                val_counts[x] += 1
    n_ex = len(per_ex)
    ni = [max(len(lst) for lst in em.values()) for em in per_ex.values()]
    consistent = sum(1 for em in per_ex.values()
                     if len(set(len(l) for l in em.values())) == 1)
    print(f"[unique examples] {n_ex:,}")
    print(f"[emotions per example] {sorted(set(len(v) for v in per_ex.values()))} "
          f"-> categories: {sorted(emotions)}")
    print(f"[per-example annotator count identical across emotions] "
          f"{consistent}/{n_ex}")
    print(f"[raw per-annotator ratings present] disaggregated intensity lists: True")
    print(f"[annotators per example n_i] {_dist(ni)}")
    vc = Counter(ni)
    print("[n_i distribution] " + ", ".join(f"{k}:{v}" for k, v in sorted(vc.items())))
    print(f"[label format] per-annotator ordinal intensity 0-3 per emotion; "
          f"values seen: {dict(sorted(val_counts.items(), key=lambda x: x[0]))}")
    print(f"[number of emotion categories] {len(emotions)}")
    print("[note] no global annotator-id column in this file; annotations are "
          "disaggregated (ordered rating lists), annotator identity not tracked "
          "across examples")


def main() -> None:
    audit_md_agreement()
    print()
    audit_epic()
    print()
    audit_brighter_eng()


if __name__ == "__main__":
    main()
