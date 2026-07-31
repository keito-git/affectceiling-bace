"""C1 multi-model reach-ratio: is the reach ratio R = C / Err_SOTA a property of
the *estimator alone*, or does it also depend on the evaluated model?

A single non-SOTA classifier (SamLowe/roberta-base) cannot decide
"is emotion classification saturated?". We hold the human ceiling C(P), the eval
instance set, the aggregation and the bootstrap EXACTLY as in E2 (import
run_e2_decomp.run_granularity / run_binary_f1 unchanged), and swap ONLY the
model whose error Err_SOTA forms the denominator of R. Stronger models push
Err_SOTA down and R -> 1; weaker models leave R well below 1. That R moves with
the model -- not just the estimator -- is the point: a single R value cannot
adjudicate saturation.

Ceiling C is NOT re-estimated: run_granularity recomputes the identical mixEB /
deconvolution ceiling from the A-side human counts on the identical eval set
(fixed SEED), independent of the model. Only the P1/P2/P3 SOTA-error and R rows
change per model.

Inputs (read-only): results/e2_<tag>_predictions.csv (one per model; the
reference SamLowe file is results/e2_sota_predictions.csv). Writes only
results/e2_multimodel.csv. Existing python modules are imported, not modified.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from run_e1_ceiling import EMOTIONS
from run_e2_decomp import (RESULTS_DIR, load_test_ids, run_binary_f1,
                           run_granularity)
from v2_common import attach_side, load_ab_split, load_annotations

MODELS = [
    ("SamLowe_roberta_base", "SamLowe/roberta-base-go_emotions",
     "e2_sota_predictions.csv"),
    ("bhadresh_bert", "bhadresh-savani/bert-base-go-emotion",
     "e2_bhadresh_bert_predictions.csv"),
    ("monologg_bert", "monologg/bert-base-cased-goemotions-original",
     "e2_monologg_bert_predictions.csv"),
]


def load_pred(fname):
    path = os.path.join(RESULTS_DIR, fname)
    df = pd.read_csv(path)
    P = df[EMOTIONS].values.astype(float)
    idx = {i: r for r, i in enumerate(df["id"].values)}
    return idx, P


def summarise(tag, hf_name, rows):
    """Collapse the full per-protocol decomposition rows of one model into the
    headline table row(s). We keep the L2 P1 protocol (primary) plus L1 P1 and
    the binary macro-F1 reach, all conservative-end (deconv x plug-in for the
    reach floor) alongside the mixEB / NSB ceilings."""
    df = pd.DataFrame(rows)
    out = []
    for gran in ("L2", "L1"):
        sub = df[(df.granularity == gran) & (df.protocol == "P1")]
        if sub.empty:
            continue
        err = float(sub.iloc[0]["Err_SOTA"])
        elo = float(sub.iloc[0]["Err_lo"])
        ehi = float(sub.iloc[0]["Err_hi"])
        n_eval = int(sub.iloc[0]["n_eval"])

        def pick(est, track):
            r = sub[(sub.estimator == est) & (sub.ceiling_track == track)].iloc[0]
            return r

        cons = pick("plugin", "deconv")
        eb_raw = pick("mixEB", "raw")
        eb_dec = pick("mixEB", "deconv")
        ns_raw = pick("nsb", "raw")
        ns_dec = pick("nsb", "deconv")
        out.append(dict(
            model=tag, hf_name=hf_name, granularity=gran, protocol="P1",
            n_eval=n_eval,
            Err_SOTA=err, Err_lo=elo, Err_hi=ehi,
            ceiling_cons=float(cons["ceiling"]),
            R_cons=float(cons["R"]), R_cons_lo=float(cons["R_lo"]),
            R_cons_hi=float(cons["R_hi"]),
            ceiling_EB_raw=float(eb_raw["ceiling"]),
            R_EB_raw=float(eb_raw["R"]), R_EB_raw_lo=float(eb_raw["R_lo"]),
            R_EB_raw_hi=float(eb_raw["R_hi"]),
            ceiling_EB_deconv=float(eb_dec["ceiling"]),
            R_EB_deconv=float(eb_dec["R"]),
            ceiling_NSB_raw=float(ns_raw["ceiling"]),
            R_NSB_raw=float(ns_raw["R"]), R_NSB_raw_lo=float(ns_raw["R_lo"]),
            R_NSB_raw_hi=float(ns_raw["R_hi"]),
            ceiling_NSB_deconv=float(ns_dec["ceiling"]),
            R_NSB_deconv=float(ns_dec["R"]),
        ))
    b = df[(df.granularity == "binary28") & (df.protocol == "F1")]
    if not b.empty:
        floor = b[b.estimator == "oracle_floor"].iloc[0]
        s05 = b[b.estimator == "SOTA@0.5"].iloc[0]
        out.append(dict(
            model=tag, hf_name=hf_name, granularity="binary28", protocol="F1_macro",
            n_eval=int(s05["n_eval"]),
            Err_SOTA=float(s05["ceiling"]),
            Err_lo=np.nan, Err_hi=np.nan,
            ceiling_cons=float(floor["ceiling"]),
            R_cons=float(s05["R"]), R_cons_lo=np.nan, R_cons_hi=np.nan,
            ceiling_EB_raw=np.nan, R_EB_raw=np.nan, R_EB_raw_lo=np.nan,
            R_EB_raw_hi=np.nan, ceiling_EB_deconv=np.nan, R_EB_deconv=np.nan,
            ceiling_NSB_raw=np.nan, R_NSB_raw=np.nan, R_NSB_raw_lo=np.nan,
            R_NSB_raw_hi=np.nan, ceiling_NSB_deconv=np.nan, R_NSB_deconv=np.nan,
        ))
    return out


def main():
    df = load_annotations()
    ab = load_ab_split()
    dfs = attach_side(df, ab)
    test_ids = load_test_ids()

    all_summary = []
    full_rows = []
    for tag, hf_name, fname in MODELS:
        path = os.path.join(RESULTS_DIR, fname)
        if not os.path.exists(path):
            print(f"[SKIP] {tag}: predictions file missing ({fname})")
            continue
        idx, P = load_pred(fname)
        print(f"\n########## MODEL = {tag}  ({hf_name})  scored ids={len(idx)}")
        rows = []
        eps_by_rater, ev2 = run_granularity(dfs, "L2", test_ids, idx, P, rows)
        _, ev1 = run_granularity(dfs, "L1", test_ids, idx, P, rows,
                                 eps_by_rater=eps_by_rater)
        try:
            run_binary_f1(dfs, test_ids, idx, P, rows)
        except KeyError:
            print(f"[{tag}] binary macro-F1 SKIPPED: predictions cover the "
                  f"official test set only (non-test scores required for the "
                  f"A-tuned SOTA threshold). P1/P2/P3 reach unaffected.")
        for r in rows:
            r2 = dict(r); r2["model"] = tag; r2["hf_name"] = hf_name
            full_rows.append(r2)
        all_summary.extend(summarise(tag, hf_name, rows))

    summ = pd.DataFrame(all_summary)
    order = (summ[summ.granularity == "L2"].sort_values("Err_SOTA")["model"]
             .tolist())
    rank = {m: i for i, m in enumerate(order)}
    summ["_r"] = summ["model"].map(rank).fillna(99)
    gran_ord = {"L2": 0, "L1": 1, "binary28": 2}
    summ["_g"] = summ["granularity"].map(gran_ord).fillna(9)
    summ = summ.sort_values(["_g", "_r"]).drop(columns=["_r", "_g"])

    out_path = os.path.join(RESULTS_DIR, "e2_multimodel.csv")
    summ.to_csv(out_path, index=False)
    full_path = os.path.join(RESULTS_DIR, "e2_multimodel_full.csv")
    pd.DataFrame(full_rows).to_csv(full_path, index=False)

    print(f"\n{'='*84}\n[C1 MULTI-MODEL SUMMARY]  ceiling & eval FIXED across models; "
          f"only Err_SOTA (denominator of R) varies\n{'='*84}")
    for gran in ("L2", "L1", "binary28"):
        g = summ[summ.granularity == gran]
        if g.empty:
            continue
        proto = g.iloc[0]["protocol"]
        print(f"\n--- {gran} ({proto})  models ordered strongest->weakest by "
              f"Err_SOTA:")
        hdr = (f"    {'model':<22}{'n':>6}{'Err_SOTA':>10}"
               f"{'R_cons':>9}{'R_EB_raw':>10}{'R_NSB_raw':>11}")
        print(hdr)
        for _, r in g.iterrows():
            if gran == "binary28":
                print(f"    {r.model:<22}{r.n_eval:>6}{r.Err_SOTA:>10.4f}"
                      f"{r.R_cons:>9.3f}{'-':>10}{'-':>11}"
                      f"   (Err=macroF1, R=macroF1/oracle floor)")
            else:
                print(f"    {r.model:<22}{r.n_eval:>6}{r.Err_SOTA:>10.4f}"
                      f"{r.R_cons:>9.3f}{r.R_EB_raw:>10.3f}{r.R_NSB_raw:>11.3f}")
    print(f"\n[written] {os.path.abspath(out_path)}  ({len(summ)} rows)")
    print(f"[written] {os.path.abspath(full_path)}  ({len(full_rows)} rows)")


if __name__ == "__main__":
    main()
