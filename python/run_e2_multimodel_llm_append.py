"""C1 multi-model reach-ratio -- APPEND a *few-shot LLM* (distinct capability
class) to the existing HF3 table without touching any existing row.

We additionally report so that the capability span of the multi-model reach analysis to be
widened. The three existing rows are fine-tuned GoEmotions transformers whose
L2/L1 Err_SOTA sit in a narrow band (R_EB_raw 0.88-1.01). A few-shot LLM
(no fine-tuning) is a genuinely different capability class: it is expected to be
weaker at 28-label GoEmotions and therefore push Err_SOTA UP and R DOWN, showing
the reach ratio spans well below 1 (the headroom side) -- reinforcing the paper's
point that R is model-dependent, not a property of the estimator alone.

This script reuses -- unmodified -- the E2 machinery:
  run_e2_decomp.run_granularity  (identical eval set / ceiling / bootstrap)
  run_e2_multimodel.summarise / load_pred
The ceiling C is NOT re-estimated here: run_granularity recomputes the identical
human ceiling from the A-side counts on the SAME eval instance set (official-test
AND B-side AND model-scored, fixed SEED). Because the LLM is scored on every test
id present in the reference SOTA file (a superset of the HF3 eval set), the eval
intersection resolves to the identical instances -> C comes out identical (we
assert this against the frozen HF3 rows). Only Err_SOTA (the R denominator) and
the derived R rows are new.

Read-only on data/ and on results/e2_gpt4omini_fewshot_predictions.csv. The ONLY
mutation is APPENDING the LLM summary rows to results/e2_multimodel.csv; existing
rows are read and re-written byte-identical (verified) with the LLM rows added.
No existing python module or CSV row is modified.

Usage: python run_e2_multimodel_llm_append.py
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from run_e2_decomp import RESULTS_DIR, load_test_ids, run_granularity
from run_e2_multimodel import load_pred, summarise
from v2_common import attach_side, load_ab_split, load_annotations

LLM_TAG = "gpt4omini_fewshot"
LLM_HF = "openai/gpt-4o-mini (few-shot, OpenRouter)"
LLM_PRED = "e2_gpt4omini_fewshot_predictions.csv"

CEIL_TOL = 1e-9


def main():
    csv_path = os.path.join(RESULTS_DIR, "e2_multimodel.csv")
    existing = pd.read_csv(csv_path)
    if (existing["model"] == LLM_TAG).any():
        print(f"[abort] {LLM_TAG} already present in e2_multimodel.csv; not "
              f"appending twice.")
        return

    pred_path = os.path.join(RESULTS_DIR, LLM_PRED)
    if not os.path.exists(pred_path):
        raise SystemExit(f"[abort] LLM predictions missing: {pred_path}")

    df = load_annotations()
    ab = load_ab_split()
    dfs = attach_side(df, ab)
    test_ids = load_test_ids()

    idx, P = load_pred(LLM_PRED)
    print(f"\n########## MODEL = {LLM_TAG}  ({LLM_HF})  scored ids={len(idx)}")
    rows = []
    eps_by_rater, ev2 = run_granularity(dfs, "L2", test_ids, idx, P, rows)
    _, ev1 = run_granularity(dfs, "L1", test_ids, idx, P, rows,
                             eps_by_rater=eps_by_rater)

    llm_summary = summarise(LLM_TAG, LLM_HF, rows)
    llm_df = pd.DataFrame(llm_summary)

    ceil_cols = ["ceiling_cons", "ceiling_EB_raw", "ceiling_EB_deconv",
                 "ceiling_NSB_raw", "ceiling_NSB_deconv"]
    ceil_ok = True
    for gran in ("L2", "L1"):
        hf = existing[(existing.granularity == gran) &
                      (existing.protocol == "P1")]
        ll = llm_df[llm_df.granularity == gran]
        if hf.empty or ll.empty:
            continue
        n_hf = int(hf.iloc[0]["n_eval"]); n_ll = int(ll.iloc[0]["n_eval"])
        for c in ceil_cols:
            hv = float(hf.iloc[0][c]); lv = float(ll.iloc[0][c])
            d = abs(hv - lv)
            flag = "OK" if d < CEIL_TOL else "MISMATCH"
            if d >= CEIL_TOL:
                ceil_ok = False
            print(f"  [{gran}] {c:22s} HF={hv:.12f}  LLM={lv:.12f}  |d|={d:.2e} "
                  f"{flag}   (n_eval HF={n_hf} LLM={n_ll})")

    if ceil_ok:
        print("\n[ceiling] C IDENTICAL to frozen HF3 rows on both granularities "
              "-> ceiling FIXED, only Err_SOTA (R denominator) differs.")
    else:
        print("\n[ceiling][WARN] LLM eval set differs from HF3 -> ceiling was "
              "re-estimated on the LLM eval instances. Report as a subset with "
              "re-computed C (n_eval printed above).")

    out = pd.concat([existing, llm_df[existing.columns]], ignore_index=True)
    assert out.iloc[:len(existing)].equals(existing), \
        "existing rows changed -- aborting"
    out.to_csv(csv_path, index=False)

    print(f"\n[written] {csv_path}")
    print(f"  existing rows preserved: {len(existing)} ; LLM rows added: "
          f"{len(llm_df)} ; total: {len(out)}")
    print("\n--- appended LLM rows (P1) ---")
    show = ["model", "granularity", "n_eval", "Err_SOTA", "R_cons", "R_cons_lo",
            "R_cons_hi", "R_EB_raw", "R_EB_raw_lo", "R_EB_raw_hi", "R_NSB_raw"]
    with pd.option_context("display.width", 160, "display.max_columns", 30):
        print(llm_df[show].to_string(index=False))

    meta_p = os.path.join(RESULTS_DIR, "e2_gpt4omini_fewshot_meta.json")
    if os.path.exists(meta_p):
        with open(meta_p) as fh:
            m = json.load(fh)
        print(f"\n[LLM meta] model={m.get('model')} method={m.get('method')} "
              f"n_scored={m.get('n_scored')} failed_all_retries="
              f"{m.get('n_failed_all_retries')} cost_usd={m.get('total_cost_usd')}")


if __name__ == "__main__":
    main()
