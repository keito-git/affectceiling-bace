"""C2 cross-dataset predictability map: P1 exact-Bayes-error ceiling on the
three extension corpora (MD-Agreement, EPIC, BRIGHTER eng), in the GoEmotions
E1' bracket form {plug-in, EB, NSB} with instance-bootstrap 95% CIs.

- MD-Agreement / EPIC: single binary task.  Floor = exact Bayes error
  E[min(p,1-p)].  Bracket = plug-in min(phat,1-phat)  /  Beta-Binomial EB closed
  form (binary_decomp.closed_form_Emin)  /  NSB K=2 (1 - nsb_posterior_maxp).
  Annotator ids present => also A/B split ceiling C^A (build_ab_split.build_split)
  and deconvolution [deconv, raw] end (deconvolution.deconvolve, nu=[0.5,0.5]).
- BRIGHTER eng: 6 emotions x ordinal 0-3, no annotator ids (full-annotation only).
  view (a) binary: intensity>=1 => present, per-emotion Beta-Binomial EB bracket.
  view (b) ordinal: intensity level as K=4 category, plug-in / mixture-EB / NSB
  with an item fit/report split.

Reuses (unmodified): estimators, binary_decomp, mixture_eb, build_ab_split,
deconvolution, ext_loaders.  Writes results/e_ext_ceiling.csv (+ per-label csvs).
Read-only on data/ext/*.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from binary_decomp import closed_form_Emin, fit_beta_binomial
from build_ab_split import build_split
from deconvolution import deconvolve
from estimators import H_plugin, nsb_posterior_maxp
from ext_loaders import (BRIGHTER_EMOTIONS, binary_records_dict, load_brighter,
                         load_epic, load_md_agreement)
from mixture_eb import eb_mixture_posterior, fit_dm_mixture, select_S

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(HERE, "..", "results")
SEED = 20260723
S_DRAW = 500


def bootstrap_ci(values, B, seed, alpha=0.05):
    rng = np.random.default_rng(seed)
    M = len(values)
    means = np.array([values[rng.integers(0, M, M)].mean() for _ in range(B)])
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def binary_floors(c1, n, a=None, b=None, seed=SEED):
    """Per-instance plug-in / Beta-Binomial-EB / NSB Bayes-error floors.

    c1 = positive-class counts, n = totals.  If (a,b) not given, Beta-Binomial is
    fit on (c1,n).  Returns dict of arrays pl/eb/ns and the fitted (a,b).
    """
    c1 = np.asarray(c1, dtype=float); n = np.asarray(n, dtype=float)
    if a is None:
        a, b = fit_beta_binomial(c1, n)
    phat = c1 / n
    pl = np.minimum(phat, 1.0 - phat)
    eb = closed_form_Emin(c1, n, a, b)
    rng = np.random.default_rng(seed)
    ns = np.empty(len(c1)); cache = {}
    for i in range(len(c1)):
        key = (float(c1[i]), float(n[i]))
        if key in cache:
            ns[i] = cache[key]
        else:
            v = 1.0 - nsb_posterior_maxp(np.array([c1[i], n[i] - c1[i]]),
                                         S=S_DRAW, rng=rng)
            cache[key] = v; ns[i] = v
    return {"pl": pl, "eb": eb, "ns": ns, "a": a, "b": b}


def bracket_row(fl, B, seed, **meta):
    row = dict(meta)
    for e, name in (("pl", "plugin"), ("eb", "EB"), ("ns", "NSB")):
        v = fl[e]
        row[f"ceil_{name}"] = float(v.mean())
        lo, hi = bootstrap_ci(v, B, seed)
        row[f"ceil_{name}_lo"] = lo; row[f"ceil_{name}_hi"] = hi
    return row


def categorical_floors(counts, K, mixfit, seed=SEED):
    M = counts.shape[0]
    rng = np.random.default_rng(seed)
    pl = np.empty(M); eb = np.empty(M); ns = np.empty(M)
    cache = {}
    for i in range(M):
        c = counts[i]; nsum = c.sum()
        key = tuple(c.tolist())
        if key in cache:
            pl[i], eb[i], ns[i] = cache[key]; continue
        p_pl = 1.0 - (c / nsum).max()
        _, c_eb = eb_mixture_posterior(c, mixfit, S_draw=S_DRAW, rng=rng)
        c_ns = 1.0 - nsb_posterior_maxp(c, S=S_DRAW, rng=rng)
        cache[key] = (p_pl, c_eb, c_ns)
        pl[i], eb[i], ns[i] = p_pl, c_eb, c_ns
    return {"pl": pl, "eb": eb, "ns": ns}


def run_binary_dataset(name, task, df, counts2, n_i, ids, out_rows, per_label_rows,
                       min_n=2, do_ab=True, do_deconv=True):
    keep = n_i >= min_n
    c1 = counts2[keep, 1]; n = n_i[keep]
    n_drop = int((~keep).sum())
    print(f"\n{'='*78}\n{name} ({task})  M={keep.sum():,} examples (n_i>={min_n}; "
          f"{n_drop} dropped n_i<{min_n})\n{'='*78}")

    fl = binary_floors(c1, n, seed=SEED)
    row = bracket_row(fl, 1000, SEED + 1, dataset=name, task=task, view="binary",
                      unit="overall", label="", K=2, track="full",
                      n_examples=int(keep.sum()), base_rate_pos=float(c1.sum() / n.sum()),
                      beta_a=fl["a"], beta_b=fl["b"], eps_mean=np.nan)
    out_rows.append(row)
    _print_bracket("full ", row)

    if do_ab:
        split, _ = build_split(df)
        merged = df.merge(split, on=["example_id", "rater_id"], how="left")
        A = merged[merged["side"] == "A"]
        idsA, invA = np.unique(A["example_id"].values, return_inverse=True)
        cA = np.zeros((idsA.size, 2))
        np.add.at(cA, (invA, A["y"].values.astype(int)), 1.0)
        nA = cA.sum(axis=1)
        keepA = nA >= 1
        flA = binary_floors(cA[keepA, 1], nA[keepA], seed=SEED + 5)
        rowA = bracket_row(flA, 1000, SEED + 6, dataset=name, task=task, view="binary",
                           unit="overall", label="", K=2, track="AB_Aside",
                           n_examples=int(keepA.sum()),
                           base_rate_pos=float(cA[keepA, 1].sum() / nA[keepA].sum()),
                           beta_a=flA["a"], beta_b=flA["b"], eps_mean=np.nan)
        out_rows.append(rowA)
        _print_bracket("A-side", rowA)

    if do_deconv:
        rec = binary_records_dict(df, min_n=min_n)
        mixfit = fit_dm_mixture(rec["counts"], 2, S=1, seed=SEED)
        dec = deconvolve(rec, mixfit, estimate_eps=True)
        N_a = dec["N_a"]
        frac_small = float((N_a < 200).mean())
        ctilde = dec["ctilde"]
        nt = ctilde.sum(axis=1)
        c1d = ctilde[:, 1]
        pl_d = np.minimum(c1d / nt, 1.0 - c1d / nt)
        a_d, b_d = fit_beta_binomial(c1d, nt)
        eb_d = closed_form_Emin(c1d, nt, a_d, b_d)
        rowd = dict(dataset=name, task=task, view="binary", unit="overall", label="",
                    K=2, track="deconv", n_examples=int(nt.size),
                    base_rate_pos=float(c1d.sum() / nt.sum()),
                    beta_a=a_d, beta_b=b_d, eps_mean=float(dec["eps"].mean()))
        rowd["ceil_plugin"] = float(pl_d.mean())
        lo, hi = bootstrap_ci(pl_d, 200, SEED + 8)
        rowd["ceil_plugin_lo"], rowd["ceil_plugin_hi"] = lo, hi
        rowd["ceil_EB"] = float(eb_d.mean())
        lo, hi = bootstrap_ci(eb_d, 200, SEED + 9)
        rowd["ceil_EB_lo"], rowd["ceil_EB_hi"] = lo, hi
        rowd["ceil_NSB"] = np.nan
        rowd["ceil_NSB_lo"] = np.nan; rowd["ceil_NSB_hi"] = np.nan
        out_rows.append(rowd)
        print(f"  deconv: eps mean={dec['eps'].mean():.4f} median="
              f"{np.median(dec['eps']):.4f} max={dec['eps'].max():.4f} "
              f"pooled-backoff frac(N_a<200)={frac_small:.2f} converged={dec['converged']} "
              f"iters={dec['n_iter']}")
        print(f"    conservative-end (deconv x plug-in) ceiling = {rowd['ceil_plugin']:.4f}"
              f"  [{rowd['ceil_plugin_lo']:.4f},{rowd['ceil_plugin_hi']:.4f}]  "
              f"(raw plug-in was {row['ceil_plugin']:.4f})")


def _print_bracket(tag, row):
    print(f"  [{tag}] ceiling (Bayes error)  plug-in={row['ceil_plugin']:.4f} "
          f"[{row['ceil_plugin_lo']:.4f},{row['ceil_plugin_hi']:.4f}]   "
          f"EB={row['ceil_EB']:.4f} [{row['ceil_EB_lo']:.4f},{row['ceil_EB_hi']:.4f}]   "
          f"NSB={row['ceil_NSB']:.4f} [{row['ceil_NSB_lo']:.4f},{row['ceil_NSB_hi']:.4f}]")


def run_brighter(out_rows, per_label_rows):
    d = load_brighter()
    print(f"\n{'='*78}\nBRIGHTER eng (emotion intensity)  M={d['example_ids'].size:,} "
          f"examples x 6 emotions  (mean n_i={d['n_i'].mean():.2f}); full-annotation only "
          f"(no annotator ids => no A/B, no deconvolution)\n{'='*78}")

    print("\n  view (a) BINARY  (intensity>=1 => emotion present):")
    bin_floors_mean = {"pl": [], "eb": [], "ns": []}
    for e in BRIGHTER_EMOTIONS:
        c2, ni = d["binary"][e]
        fl = binary_floors(c2[:, 1], ni, seed=SEED)
        row = bracket_row(fl, 1000, SEED + 1, dataset="BRIGHTER", task="emotion",
                          view="binary", unit="per_emotion", label=e, K=2,
                          track="full", n_examples=int(ni.size),
                          base_rate_pos=float(c2[:, 1].sum() / ni.sum()),
                          beta_a=fl["a"], beta_b=fl["b"], eps_mean=np.nan)
        out_rows.append(row); per_label_rows.append(row)
        for k in ("pl", "eb", "ns"):
            bin_floors_mean[k].append(fl[k].mean())
        print(f"    {e:<14} base={row['base_rate_pos']:.3f}  plug-in={row['ceil_plugin']:.4f}"
              f"  EB={row['ceil_EB']:.4f}  NSB={row['ceil_NSB']:.4f}")
    macro = dict(dataset="BRIGHTER", task="emotion", view="binary", unit="macro_6emo",
                 label="", K=2, track="full", n_examples=int(d["n_i"].size),
                 base_rate_pos=np.nan, beta_a=np.nan, beta_b=np.nan, eps_mean=np.nan)
    macro["ceil_plugin"] = float(np.mean(bin_floors_mean["pl"]))
    macro["ceil_EB"] = float(np.mean(bin_floors_mean["eb"]))
    macro["ceil_NSB"] = float(np.mean(bin_floors_mean["ns"]))
    for c in ("plugin", "EB", "NSB"):
        macro[f"ceil_{c}_lo"] = np.nan; macro[f"ceil_{c}_hi"] = np.nan
    out_rows.append(macro)
    print(f"    -> MACRO binary floor (mean over 6 emotions): plug-in="
          f"{macro['ceil_plugin']:.4f}  EB={macro['ceil_EB']:.4f}  NSB={macro['ceil_NSB']:.4f}")

    print("\n  view (b) ORDINAL K=4  (intensity level 0..3 as category):")
    ord_mean = {"pl": [], "eb": [], "ns": []}
    for e in BRIGHTER_EMOTIONS:
        c4, ni = d["ordinal"][e]
        rng = np.random.default_rng(SEED)
        perm = rng.permutation(c4.shape[0])
        fit_idx = perm[: c4.shape[0] // 2]; rep_idx = perm[c4.shape[0] // 2:]
        sel = select_S(c4[fit_idx], 4, seed=SEED)
        mixfit = fit_dm_mixture(c4[fit_idx], 4, S=sel["chosen_S"], seed=SEED)
        fl = categorical_floors(c4[rep_idx], 4, mixfit, seed=SEED + 3)
        row = bracket_row(fl, 500, SEED + 4, dataset="BRIGHTER", task="emotion",
                          view="ordinal_K4", unit="per_emotion", label=e, K=4,
                          track="full", n_examples=int(rep_idx.size),
                          base_rate_pos=np.nan, beta_a=np.nan, beta_b=np.nan,
                          eps_mean=np.nan)
        row["S_chosen"] = sel["chosen_S"]
        out_rows.append(row); per_label_rows.append(row)
        for k in ("pl", "eb", "ns"):
            ord_mean[k].append(fl[k].mean())
        print(f"    {e:<14} S={sel['chosen_S']}  plug-in={row['ceil_plugin']:.4f}"
              f"  EB={row['ceil_EB']:.4f}  NSB={row['ceil_NSB']:.4f}")
    macro2 = dict(dataset="BRIGHTER", task="emotion", view="ordinal_K4", unit="macro_6emo",
                  label="", K=4, track="full", n_examples=int(d["n_i"].size),
                  base_rate_pos=np.nan, beta_a=np.nan, beta_b=np.nan, eps_mean=np.nan)
    macro2["ceil_plugin"] = float(np.mean(ord_mean["pl"]))
    macro2["ceil_EB"] = float(np.mean(ord_mean["eb"]))
    macro2["ceil_NSB"] = float(np.mean(ord_mean["ns"]))
    for c in ("plugin", "EB", "NSB"):
        macro2[f"ceil_{c}_lo"] = np.nan; macro2[f"ceil_{c}_hi"] = np.nan
    out_rows.append(macro2)
    print(f"    -> MACRO ordinal floor (mean over 6 emotions): plug-in="
          f"{macro2['ceil_plugin']:.4f}  EB={macro2['ceil_EB']:.4f}  NSB={macro2['ceil_NSB']:.4f}")


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out_rows, per_label_rows = [], []

    md_df, md_c2, md_ni, md_ids = load_md_agreement()
    run_binary_dataset("MD-Agreement", "offensiveness", md_df, md_c2, md_ni, md_ids,
                       out_rows, per_label_rows, min_n=2, do_ab=True, do_deconv=True)

    ep_df, ep_c2, ep_ni, ep_ids = load_epic()
    run_binary_dataset("EPIC", "irony", ep_df, ep_c2, ep_ni, ep_ids,
                       out_rows, per_label_rows, min_n=2, do_ab=True, do_deconv=True)

    run_brighter(out_rows, per_label_rows)

    df_out = pd.DataFrame(out_rows)
    path = os.path.join(RESULTS_DIR, "e_ext_ceiling.csv")
    df_out.to_csv(path, index=False)
    print(f"\n[written] {os.path.abspath(path)}  ({len(df_out)} rows)")
    if per_label_rows:
        pl = pd.DataFrame(per_label_rows)
        p2 = os.path.join(RESULTS_DIR, "e_ext_brighter_perlabel.csv")
        pl.to_csv(p2, index=False)
        print(f"[written] {os.path.abspath(p2)}  ({len(pl)} rows)")


if __name__ == "__main__":
    main()
