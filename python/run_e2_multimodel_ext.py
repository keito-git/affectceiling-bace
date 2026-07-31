"""C1 multi-model reach-ratio EXTENSION : widen the
capability span beyond the three base-size transformers (bhadresh/SamLowe/
monologg) by adding at least one stronger model and one different capability
class, and re-check that the reach ratio R = C / Err_SOTA tracks the *model*.

New models scored on the official GoEmotions TEST split (identical eval
intersection as E2: official-test AND B-side AND model-scored):
  - modernbert_large : cirimus/modernbert-large-go-emotions  (ModernBERT-large
    fine-tuned on GoEmotions; inference only) -- a STRONGER classifier.
  - gpt4omini_fewshot: openai/gpt-4o-mini via few-shot prompting (8 exemplars,
    temp=0, 28-label multi-label) -- a DIFFERENT capability class (no GoEmotions
    fine-tuning).

Nothing about the ceiling C or the eval set is re-estimated: this script imports
run_e2_decomp.run_granularity / run_binary_f1 UNCHANGED (identical ceiling,
identical eval instances, identical bootstrap SEED) and swaps only the model
whose Err_SOTA forms the denominator of R. It then APPENDS the new models' rows
to results/e2_multimodel.csv (existing base-model rows are preserved byte-for-
byte) and to results/e2_multimodel_full.csv.

Read-only on data/ and on the prediction CSVs. Existing python modules are
imported, not modified. Idempotent: re-running replaces only the new tags' rows.
"""
from __future__ import annotations

import os

import pandas as pd

from run_e2_decomp import (RESULTS_DIR, load_test_ids, run_binary_f1,
                           run_granularity)
from run_e2_multimodel import load_pred, summarise
from v2_common import attach_side, load_ab_split, load_annotations

NEW_MODELS = [
    ("modernbert_large", "cirimus/modernbert-large-go-emotions",
     "e2_modernbert_large_predictions.csv"),
    ("gpt4omini_fewshot", "openai/gpt-4o-mini (few-shot 8-shot, temp=0)",
     "e2_gpt4omini_fewshot_predictions.csv"),
]

SUMMARY_PATH = os.path.join(RESULTS_DIR, "e2_multimodel.csv")
FULL_PATH = os.path.join(RESULTS_DIR, "e2_multimodel_full.csv")


def main():
    df = load_annotations()
    ab = load_ab_split()
    dfs = attach_side(df, ab)
    test_ids = load_test_ids()

    new_summary = []
    new_full = []
    added_tags = []
    for tag, name, fname in NEW_MODELS:
        path = os.path.join(RESULTS_DIR, fname)
        if not os.path.exists(path):
            print(f"[SKIP] {tag}: predictions file missing ({fname}) -- NOT RUN")
            continue
        idx, P = load_pred(fname)
        print(f"\n########## NEW MODEL = {tag}  ({name})  scored ids={len(idx)}")
        rows = []
        eps_by_rater, _ = run_granularity(dfs, "L2", test_ids, idx, P, rows)
        run_granularity(dfs, "L1", test_ids, idx, P, rows,
                        eps_by_rater=eps_by_rater)
        try:
            run_binary_f1(dfs, test_ids, idx, P, rows)
        except KeyError:
            print(f"[{tag}] binary macro-F1 SKIPPED: predictions cover the "
                  f"official test set only (non-test scores required for the "
                  f"A-tuned SOTA threshold). P1 reach unaffected.")
        for r in rows:
            r2 = dict(r); r2["model"] = tag; r2["hf_name"] = name
            new_full.append(r2)
        new_summary.extend(summarise(tag, name, rows))
        added_tags.append(tag)

    if not added_tags:
        print("\n[ABORT] no new predictions available; nothing appended.")
        return

    old = pd.read_csv(SUMMARY_PATH)
    cols = list(old.columns)
    old = old[~old["model"].isin(added_tags)]
    add = pd.DataFrame(new_summary)
    for c in cols:
        if c not in add.columns:
            add[c] = pd.NA
    add = add[cols]
    out = pd.concat([old, add], ignore_index=True)
    out.to_csv(SUMMARY_PATH, index=False)

    oldf = pd.read_csv(FULL_PATH)
    fcols = list(oldf.columns)
    oldf = oldf[~oldf["model"].isin(added_tags)]
    addf = pd.DataFrame(new_full)
    for c in fcols:
        if c not in addf.columns:
            addf[c] = pd.NA
    addf = addf[fcols]
    outf = pd.concat([oldf, addf], ignore_index=True)
    outf.to_csv(FULL_PATH, index=False)

    print(f"\n{'='*90}\n[C1 EXTENDED MULTI-MODEL]  ceiling & eval FIXED; only "
          f"Err_SOTA (denominator of R) varies\n{'='*90}")
    for gran in ("L2", "L1"):
        g = out[(out.granularity == gran) & (out.protocol == "P1")].copy()
        g = g.sort_values("Err_SOTA")
        print(f"\n--- {gran} (P1)  strongest -> weakest by Err_SOTA:")
        print(f"    {'model':<20}{'n':>6}{'Err_SOTA':>10}"
              f"{'R_cons[lo,hi]':>22}{'R_EB_raw[lo,hi]':>24}{'R_NSB_raw':>11}")
        for _, r in g.iterrows():
            print(f"    {r.model:<20}{int(r.n_eval):>6}{r.Err_SOTA:>10.4f}"
                  f"   {r.R_cons:.3f}[{r.R_cons_lo:.3f},{r.R_cons_hi:.3f}]"
                  f"   {r.R_EB_raw:.3f}[{r.R_EB_raw_lo:.3f},{r.R_EB_raw_hi:.3f}]"
                  f"   {r.R_NSB_raw:>8.3f}")
    print(f"\n[written] {SUMMARY_PATH}  ({len(out)} rows, +{len(add)} new)")
    print(f"[written] {FULL_PATH}  ({len(outf)} rows)")


if __name__ == "__main__":
    main()
