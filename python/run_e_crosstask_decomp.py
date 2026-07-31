"""C2 cross-task SOTA decomposition: reach ratio R = C / Err_SOTA on the three
extension corpora (MD-Agreement offensiveness, EPIC irony, BRIGHTER emotion),
mirroring the GoEmotions E2 decomposition so the core claim -- an irreducible
aleatoric component C, and an R whose value is ESTIMATOR-dependent -- can be
checked ACROSS TASKS, not just on GoEmotions.

Err_SOTA uses the SAME P1 framing as run_e2_decomp: the classifier's error
against a RANDOMLY drawn annotator.  For example i with pos-vote fraction
phat_i = c1_i / n_i and hard prediction yhat_i in {0,1}:

    err_i = (1 - phat_i)   if yhat_i = 1      # frac. of annotators voting 0
          =  phat_i        if yhat_i = 0      # frac. of annotators voting 1

The Bayes-error ceiling for that same P1 error is E[min(p,1-p)] per instance
(plug-in / Beta-Binomial-EB / NSB), exactly the floors in run_ext_ceiling /
e_ext_ceiling.csv.  Ceilings are RE-COMPUTED here on the identical eval set via
the unchanged run_ext_ceiling.binary_floors and the unchanged deconvolution EM,
and the reproduced means are asserted against e_ext_ceiling.csv (the fixed
ceilings are reused, not re-derived independently).

R brackets reported (same names as e2_multimodel.csv):
    R_cons  = C_conservative / Err_SOTA
              conservative end = deconv x plug-in   (MD-Agreement, EPIC)
                               = full plug-in        (BRIGHTER: no annotator ids
                                 => no deconvolution; plug-in is the smallest end)
    R_EB    = C_EB (raw full Beta-Binomial-EB) / Err_SOTA
    R_NSB   = C_NSB (raw full NSB)             / Err_SOTA
All with instance paired bootstrap 95% CIs (ceiling & error resampled together).

Label correspondence (model output -> task label):
  MD-Agreement : twitter-roberta-base-offensive  offensive->1 (EXACT).
  EPIC         : twitter-roberta-base-irony       irony->1='iro' (EXACT).
  BRIGHTER     : roberta-base-go_emotions(28) -> 6 emotions via BRIGHTER_MAP;
                 anger/sadness/happiness/surprise ~EXACT (unions of near-synonym
                 GoEmotions labels); fearanx & social_warmth are COMPOSITE /
                 APPROXIMATE (no clean 1:1) -- flagged per row.

Read-only on data/ and on results/e2_ext_*_predictions.csv, e_ext_ceiling.csv.
Writes only results/e_crosstask_decomp.csv.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from binary_decomp import closed_form_Emin, fit_beta_binomial
from deconvolution import deconvolve
from ext_loaders import (BRIGHTER_EMOTIONS, binary_records_dict, load_brighter,
                         load_epic, load_md_agreement)
from mixture_eb import fit_dm_mixture
from run_ext_ceiling import RESULTS_DIR, SEED, binary_floors

B_BOOT = 1000
BRIGHTER_MAP_NOTE = {
    "anger": "GoEmo{anger,annoyance} ~exact",
    "sadness": "GoEmo{sadness,grief,disappointment,remorse} ~exact",
    "fearanx": "GoEmo{fear,nervousness} COMPOSITE",
    "happiness": "GoEmo{joy,excitement,amusement} ~exact",
    "surprise": "GoEmo{surprise} exact",
    "social_warmth": "GoEmo{love,caring,gratitude,admiration,desire} APPROX",
}


def p1_error_per_instance(c1, n, pred):
    """P1 error vs a random annotator, per instance (see module docstring)."""
    phat = c1 / n
    return np.where(pred == 1, 1.0 - phat, phat)


def paired_R(ceil_vec, err_vec, seed):
    """Point R = mean(ceil)/mean(err) with instance paired bootstrap 95% CI."""
    C = float(ceil_vec.mean()); E = float(err_vec.mean())
    R = C / E if E > 0 else np.nan
    rng = np.random.default_rng(seed)
    M = len(err_vec)
    Rs = np.empty(B_BOOT)
    for b in range(B_BOOT):
        idx = rng.integers(0, M, M)
        ee = err_vec[idx].mean()
        Rs[b] = ceil_vec[idx].mean() / ee if ee > 0 else np.nan
    lo, hi = np.nanpercentile(Rs, [2.5, 97.5])
    return R, float(lo), float(hi), C, E


def err_ci(err_vec, seed):
    E = float(err_vec.mean())
    rng = np.random.default_rng(seed)
    M = len(err_vec)
    means = np.array([err_vec[rng.integers(0, M, M)].mean() for _ in range(B_BOOT)])
    lo, hi = np.percentile(means, [2.5, 97.5])
    return E, float(lo), float(hi)


def _assert_close(name, got, want, tol=5e-3):
    ok = abs(got - want) <= tol
    flag = "OK " if ok else "!! MISMATCH"
    print(f"    [ceiling-repro {flag}] {name}: reproduced={got:.4f} "
          f"e_ext_ceiling={want:.4f}  (|d|={abs(got-want):.4f})")
    return ok


def deconv_plugin_floors(df, min_n, seed):
    """Reproduce run_ext_ceiling's deconv x plug-in per-instance floors.

    Returns (example_ids, pl_d) aligned to the denoised (n_i>=min_n) example set.
    """
    rec = binary_records_dict(df, min_n=min_n)
    mixfit = fit_dm_mixture(rec["counts"], 2, S=1, seed=seed)
    dec = deconvolve(rec, mixfit, estimate_eps=True)
    ctilde = dec["ctilde"]
    nt = ctilde.sum(axis=1)
    phat = ctilde[:, 1] / nt
    pl_d = np.minimum(phat, 1.0 - phat)
    return rec["example_ids"], pl_d


def run_binary_task(dataset, task, model, load_fn, pred_csv, prob_col,
                    ceil_ref, out_rows, min_n=2):
    df, counts2, n_i, ids = load_fn()
    keep = n_i >= min_n
    c1 = counts2[keep, 1]; n = n_i[keep]; ids_k = ids[keep]

    pr = pd.read_csv(os.path.join(RESULTS_DIR, pred_csv))
    prob = dict(zip(pr["example_id"].astype(str), pr[prob_col].astype(float)))
    have = np.array([str(i) in prob for i in ids_k])
    if not have.all():
        print(f"  [{dataset}] {int((~have).sum())} eval ids lack a prediction "
              f"-> dropped from eval")
    c1, n, ids_k = c1[have], n[have], ids_k[have]
    p_pos = np.array([prob[str(i)] for i in ids_k])
    pred = (p_pos >= 0.5).astype(int)
    M = len(ids_k)

    err = p1_error_per_instance(c1, n, pred)
    fl = binary_floors(c1, n, seed=SEED)

    print(f"\n{'='*74}\n{dataset} ({task})  model={model}  eval N={M}")
    ref_full = ceil_ref[(ceil_ref.dataset == dataset) & (ceil_ref.track == "full")].iloc[0]
    _assert_close("full plug-in", fl["pl"].mean(), float(ref_full.ceil_plugin))
    _assert_close("full EB", fl["eb"].mean(), float(ref_full.ceil_EB))
    _assert_close("full NSB", fl["ns"].mean(), float(ref_full.ceil_NSB))

    ex_dec, pl_d = deconv_plugin_floors(df, min_n=min_n, seed=SEED)
    dec_pos = {str(i): r for r, i in enumerate(ex_dec)}
    pl_d_eval = np.array([pl_d[dec_pos[str(i)]] for i in ids_k])
    ref_dec = ceil_ref[(ceil_ref.dataset == dataset) & (ceil_ref.track == "deconv")].iloc[0]
    _assert_close("deconv plug-in (conservative)", pl_d_eval.mean(),
                  float(ref_dec.ceil_plugin))

    E, Elo, Ehi = err_ci(err, SEED + 20)
    acc = float((pred == (c1 / n >= 0.5)).mean())
    Rc, Rclo, Rchi, Cc, _ = paired_R(pl_d_eval, err, SEED + 11)
    Reb, Reblo, Rebhi, Ceb, _ = paired_R(fl["eb"], err, SEED + 12)
    Rns, Rnslo, Rnshi, Cns, _ = paired_R(fl["ns"], err, SEED + 13)

    print(f"  Err_SOTA={E:.4f}[{Elo:.4f},{Ehi:.4f}]  acc-vs-majority={acc:.3f}  "
          f"pred_pos_rate={pred.mean():.3f}  base_rate_pos={float(c1.sum()/n.sum()):.3f}")
    print(f"  ceiling cons(deconvxPI)={Cc:.4f}  EB={Ceb:.4f}  NSB={Cns:.4f}")
    print(f"  R_cons={Rc:.3f}[{Rclo:.3f},{Rchi:.3f}]  "
          f"R_EB={Reb:.3f}[{Reblo:.3f},{Rebhi:.3f}]  R_NSB={Rns:.3f}[{Rnslo:.3f},{Rnshi:.3f}]")

    out_rows.append(dict(
        dataset=dataset, task=task, model=model, label_map=f"{prob_col}->pos exact",
        unit="overall", n_eval=M,
        base_rate_pos=float(c1.sum() / n.sum()), pred_pos_rate=float(pred.mean()),
        acc_vs_majority=acc,
        Err_SOTA=E, Err_lo=Elo, Err_hi=Ehi,
        ceiling_cons=Cc, cons_kind="deconvxPI",
        ceiling_EB=Ceb, ceiling_NSB=Cns,
        R_cons=Rc, R_cons_lo=Rclo, R_cons_hi=Rchi,
        R_EB=Reb, R_EB_lo=Reblo, R_EB_hi=Rebhi,
        R_NSB=Rns, R_NSB_lo=Rnslo, R_NSB_hi=Rnshi))


def run_brighter_task(model, ceil_ref, out_rows):
    d = load_brighter()
    ids = d["example_ids"]
    pr = pd.read_csv(os.path.join(RESULTS_DIR, "e2_ext_brighter_predictions.csv"))
    prob = {e: dict(zip(pr["example_id"].astype(str), pr[f"prob_{e}"].astype(float)))
            for e in BRIGHTER_EMOTIONS}

    print(f"\n{'='*74}\nBRIGHTER (emotion, per-emotion binary)  model={model}  "
          f"N={ids.size} examples x 6 emotions")
    per = {}
    macro_rows_ceil = {"pl": [], "eb": [], "ns": []}
    for e in BRIGHTER_EMOTIONS:
        c2, ni = d["binary"][e]
        c1 = c2[:, 1]
        p_pos = np.array([prob[e].get(str(i), np.nan) for i in ids])
        if np.isnan(p_pos).any():
            raise SystemExit(f"BRIGHTER {e}: missing predictions")
        pred = (p_pos >= 0.5).astype(int)
        err = p1_error_per_instance(c1, ni, pred)
        fl = binary_floors(c1, ni, seed=SEED)
        ref = ceil_ref[(ceil_ref.dataset == "BRIGHTER") & (ceil_ref.view == "binary")
                       & (ceil_ref.label == e)].iloc[0]
        okpl = abs(fl["pl"].mean() - float(ref.ceil_plugin)) <= 5e-3
        per[e] = (fl, err, c1, ni, pred)
        for k in ("pl", "eb", "ns"):
            macro_rows_ceil[k].append(fl[k].mean())

        E, Elo, Ehi = err_ci(err, SEED + 20)
        acc = float((pred == (c1 / ni >= 0.5)).mean())
        Rc, Rclo, Rchi, Cc, _ = paired_R(fl["pl"], err, SEED + 11)
        Reb, Reblo, Rebhi, Ceb, _ = paired_R(fl["eb"], err, SEED + 12)
        Rns, Rnslo, Rnshi, Cns, _ = paired_R(fl["ns"], err, SEED + 13)
        print(f"  {e:<14} Err={E:.4f}  acc={acc:.3f}  C_pl={Cc:.4f} EB={Ceb:.4f} "
              f"NSB={Cns:.4f}  R_cons={Rc:.3f}[{Rclo:.3f},{Rchi:.3f}] "
              f"R_EB={Reb:.3f} R_NSB={Rns:.3f}  reproPL={'ok' if okpl else 'DIFF'}")
        out_rows.append(dict(
            dataset="BRIGHTER", task="emotion", model=model,
            label_map=BRIGHTER_MAP_NOTE[e], unit=f"emotion:{e}", n_eval=int(ids.size),
            base_rate_pos=float(c1.sum() / ni.sum()), pred_pos_rate=float(pred.mean()),
            acc_vs_majority=acc,
            Err_SOTA=E, Err_lo=Elo, Err_hi=Ehi,
            ceiling_cons=Cc, cons_kind="plugin(no-deconv)",
            ceiling_EB=Ceb, ceiling_NSB=Cns,
            R_cons=Rc, R_cons_lo=Rclo, R_cons_hi=Rchi,
            R_EB=Reb, R_EB_lo=Reblo, R_EB_hi=Rebhi,
            R_NSB=Rns, R_NSB_lo=Rnslo, R_NSB_hi=Rnshi))

    rng = np.random.default_rng(SEED + 30)
    M = ids.size
    errs = {e: per[e][1] for e in BRIGHTER_EMOTIONS}
    ceils = {est: {e: per[e][0][est] for e in BRIGHTER_EMOTIONS}
             for est in ("pl", "eb", "ns")}
    macro_E = float(np.mean([errs[e].mean() for e in BRIGHTER_EMOTIONS]))
    macro_C = {est: float(np.mean([ceils[est][e].mean() for e in BRIGHTER_EMOTIONS]))
               for est in ("pl", "eb", "ns")}
    Rb = {est: np.empty(B_BOOT) for est in ("pl", "eb", "ns")}
    Eb = np.empty(B_BOOT)
    for b in range(B_BOOT):
        idx = rng.integers(0, M, M)
        me = np.mean([errs[e][idx].mean() for e in BRIGHTER_EMOTIONS])
        Eb[b] = me
        for est in ("pl", "eb", "ns"):
            mc = np.mean([ceils[est][e][idx].mean() for e in BRIGHTER_EMOTIONS])
            Rb[est][b] = mc / me if me > 0 else np.nan
    Elo, Ehi = np.percentile(Eb, [2.5, 97.5])
    def ci(est):
        R = macro_C[est] / macro_E
        lo, hi = np.nanpercentile(Rb[est], [2.5, 97.5])
        return R, float(lo), float(hi)
    Rc, Rclo, Rchi = ci("pl"); Reb, Reblo, Rebhi = ci("eb"); Rns, Rnslo, Rnshi = ci("ns")
    print(f"  {'MACRO_6emo':<14} Err={macro_E:.4f}  C_pl={macro_C['pl']:.4f} "
          f"EB={macro_C['eb']:.4f} NSB={macro_C['ns']:.4f}  "
          f"R_cons={Rc:.3f}[{Rclo:.3f},{Rchi:.3f}] R_EB={Reb:.3f} R_NSB={Rns:.3f}")
    out_rows.append(dict(
        dataset="BRIGHTER", task="emotion", model=model,
        label_map="macro over 6 emotions (fearanx/social_warmth composite)",
        unit="macro_6emo", n_eval=int(ids.size),
        base_rate_pos=np.nan, pred_pos_rate=np.nan, acc_vs_majority=np.nan,
        Err_SOTA=macro_E, Err_lo=float(Elo), Err_hi=float(Ehi),
        ceiling_cons=macro_C["pl"], cons_kind="plugin(no-deconv)",
        ceiling_EB=macro_C["eb"], ceiling_NSB=macro_C["ns"],
        R_cons=Rc, R_cons_lo=Rclo, R_cons_hi=Rchi,
        R_EB=Reb, R_EB_lo=Reblo, R_EB_hi=Rebhi,
        R_NSB=Rns, R_NSB_lo=Rnslo, R_NSB_hi=Rnshi))


def main():
    ceil_ref = pd.read_csv(os.path.join(RESULTS_DIR, "e_ext_ceiling.csv"))
    out_rows = []

    run_binary_task("MD-Agreement", "offensiveness",
                    "cardiffnlp/twitter-roberta-base-offensive",
                    load_md_agreement, "e2_ext_md_predictions.csv", "prob_offensive",
                    ceil_ref, out_rows, min_n=2)
    run_binary_task("EPIC", "irony",
                    "cardiffnlp/twitter-roberta-base-irony",
                    load_epic, "e2_ext_epic_predictions.csv", "prob_irony",
                    ceil_ref, out_rows, min_n=2)
    run_brighter_task("SamLowe/roberta-base-go_emotions", ceil_ref, out_rows)

    out = pd.DataFrame(out_rows)
    path = os.path.join(RESULTS_DIR, "e_crosstask_decomp.csv")
    out.to_csv(path, index=False)
    print(f"\n{'='*74}\n[CROSS-TASK REACH TABLE]  R = C / Err_SOTA")
    print(f"  {'dataset/unit':<26}{'Err':>8}{'R_cons[CI]':>22}{'R_EB':>8}{'R_NSB':>8}")
    for _, r in out.iterrows():
        tag = f"{r.dataset}:{r.unit}"
        print(f"  {tag:<26}{r.Err_SOTA:>8.3f}"
              f"   {r.R_cons:.2f}[{r.R_cons_lo:.2f},{r.R_cons_hi:.2f}]"
              f"   {r.R_EB:>6.2f}{r.R_NSB:>8.2f}")
    print(f"\n[written] {os.path.abspath(path)}  ({len(out)} rows)")


if __name__ == "__main__":
    main()
