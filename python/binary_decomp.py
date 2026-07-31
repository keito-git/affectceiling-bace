"""Step 3: per-label Beta-Binomial EB + exact floors.

For each of the 28 emotions k, the binary event Y_k=1[annotator marks k] with
c_ik ~ Binomial(n_i, p_ik), p_ik ~ Beta(a_k,b_k). The Beta-Binomial prior is the
K=2 Dirichlet-multinomial, so fit_dirichlet_multinomial applied to [c_ik, n-c_ik]
gives (a_k,b_k). Because K=2 with n>=2 has no undersampling, the entropy-path
floor and the exact Bayes error coincide, and the per-instance Bayes-error floor
has a CLOSED FORM (no MC):

  E[min(p,1-p)|c] = mu * I_{1/2}(a'+1,b') + (1-mu) * (1 - I_{1/2}(a',b'+1))

with a'=c+a_k, b'=n-c+b_k, mu=a'/(a'+b'), I = scipy.special.betainc.

Aggregation: Hamming* floor (exact, main), macro/micro label-error floor,
per-label e*_k map. F1 floor = oracle marginal-thresholding reference: per-label
thresholds chosen on split A (expected-F1 maximisation), evaluated on split B
realised label rows. This is NOT a joint-distribution upper bound.
"""
from __future__ import annotations

import os

import numpy as np
from scipy.special import betainc, digamma

from v2_common import (EMOTIONS, RESULTS_DIR, attach_side, binary_counts,
                       load_ab_split, load_annotations, side_mask)

TAU_CAP = 1e4


def fit_beta_binomial(c, n, max_iter=1000, tol=1e-9):
    """Robust Minka fixed-point MLE of a Beta-Binomial (a,b) for one label.

    counts2 = [c, n-c]. The shared fit_dirichlet_multinomial diverges to +inf
    (overflow -> nan) on low-overdispersion (near-binomial) labels where the MLE
    concentration tau -> inf. Here alpha is clipped to [1e-8, TAU_CAP] each step
    and a non-finite step reverts to the last finite iterate, so a legitimate
    large-but-finite concentration is returned instead of nan.
    """
    c = np.asarray(c, dtype=float)
    n = np.asarray(n, dtype=float)
    counts = np.stack([c, n - c], axis=1)
    alpha = np.array([1.0, 1.0])
    last_finite = alpha.copy()
    for _ in range(max_iter):
        A = alpha.sum()
        S_den = float((digamma(n + A) - digamma(A)).sum())
        if S_den <= 0 or not np.isfinite(S_den):
            break
        S_num = (digamma(counts + alpha[None, :]) - digamma(alpha[None, :])).sum(axis=0)
        new = alpha * S_num / S_den
        new = np.clip(new, 1e-8, TAU_CAP)
        if not np.all(np.isfinite(new)):
            alpha = last_finite
            break
        last_finite = new.copy()
        if np.max(np.abs(new - alpha)) < tol:
            alpha = new
            break
        alpha = new
    return float(alpha[0]), float(alpha[1])


def closed_form_Emin(c, n, a, b):
    """E[min(p,1-p) | c] under Beta(c+a, n-c+b), closed form (vectorised)."""
    c = np.asarray(c, dtype=float)
    n = np.asarray(n, dtype=float)
    ap = c + a
    bp = n - c + b
    mu = ap / (ap + bp)
    I1 = betainc(ap + 1.0, bp, 0.5)
    I2 = betainc(ap, bp + 1.0, 0.5)
    return mu * I1 + (1.0 - mu) * (1.0 - I2)


def fit_all_labels(c_mat, n_i):
    """Fit Beta-Binomial (a_k,b_k) for every label. Returns (a (28,), b (28,))."""
    K = c_mat.shape[1]
    a = np.empty(K)
    b = np.empty(K)
    for k in range(K):
        a[k], b[k] = fit_beta_binomial(c_mat[:, k], n_i)
    return a, b


def bayes_floor_table(c_mat, n_i, a, b):
    """Per-instance per-label E[min] floor (M,28) and aggregates."""
    M, K = c_mat.shape
    E = np.empty((M, K))
    for k in range(K):
        E[:, k] = closed_form_Emin(c_mat[:, k], n_i, a[k], b[k])
    e_star_k = E.mean(axis=0)
    hamming = float(E.mean())
    macro = float(e_star_k.mean())
    micro = hamming
    return {"E": E, "e_star_k": e_star_k, "hamming": hamming,
            "macro": macro, "micro": micro}


def _f1_from_counts(tp, pp, ap):
    denom = pp + ap
    return np.where(denom > 0, 2.0 * tp / np.maximum(denom, 1e-12), 0.0)


def oracle_f1(cA, nA, cB, nB, grid_points=101):
    """Per-label thresholds maximise expected F1 on A; evaluate on B.

    Predictor for label k on example i: yhat = 1[phatA_ik >= theta_k],
    phatA = cA/nA. Empirical F1 on A uses A realised label counts; final F1 on B
    uses B realised label counts. Threshold candidates = 101-pt grid U realised
    phatA values.  Returns macro/micro F1 on B and chosen thresholds.
    """
    M, K = cA.shape
    phatA = np.divide(cA, nA[:, None], out=np.zeros_like(cA), where=nA[:, None] > 0)
    base_grid = np.linspace(0.0, 1.0, grid_points)
    theta_macro = np.empty(K)
    APk_A = cA.sum(axis=0)
    for k in range(K):
        cand = np.unique(np.concatenate([base_grid, phatA[:, k]]))
        best_f1, best_t = -1.0, 0.5
        for t in cand:
            pred = phatA[:, k] >= t
            tp = float((pred * cA[:, k]).sum())
            pp = float((pred * nA).sum())
            f1 = _f1_from_counts(tp, pp, APk_A[k])
            if f1 > best_f1:
                best_f1, best_t = f1, t
        theta_macro[k] = best_t
    cand = np.unique(np.concatenate([base_grid, phatA.ravel()]))
    AP_all_A = float(cA.sum())
    best_f1, theta_micro = -1.0, 0.5
    for t in cand:
        pred = phatA >= t
        tp = float((pred * cA).sum())
        pp = float((pred * nA[:, None]).sum())
        f1 = _f1_from_counts(tp, pp, AP_all_A)
        if f1 > best_f1:
            best_f1, theta_micro = f1, t

    def eval_macro(theta):
        f1s = np.empty(K)
        for k in range(K):
            pred = phatA[:, k] >= theta[k]
            tp = float((pred * cB[:, k]).sum())
            pp = float((pred * nB).sum())
            ap = float(cB[:, k].sum())
            f1s[k] = _f1_from_counts(tp, pp, ap)
        return float(f1s.mean()), f1s

    macro_f1_B, f1_per_label_B = eval_macro(theta_macro)
    predm = phatA >= theta_micro
    tp = float((predm * cB).sum())
    pp = float((predm * nB[:, None]).sum())
    ap = float(cB.sum())
    micro_f1_B = float(_f1_from_counts(tp, pp, ap))
    return {"macro_f1_B": macro_f1_B, "micro_f1_B": micro_f1_B,
            "theta_macro": theta_macro, "theta_micro": theta_micro,
            "f1_per_label_B": f1_per_label_B}


def run(track="full"):
    """track: 'full' (all annotations) or 'ab' (fit A / F1 evaluate B)."""
    df = load_annotations()
    ab = load_ab_split()
    dfs = attach_side(df, ab)

    if track == "full":
        sub = dfs[side_mask(dfs, "all")]
    else:
        sub = dfs[side_mask(dfs, "all")]
    c_mat, n_i, ids = binary_counts(sub)
    a, b = fit_all_labels(c_mat, n_i)
    fl = bayes_floor_table(c_mat, n_i, a, b)

    print(f"\n{'='*78}\nBINARY DECOMPOSITION  (track={track})  M={c_mat.shape[0]:,} examples\n{'='*78}")
    print(f"  Hamming* floor (exact Bayes error) = {fl['hamming']:.4f}")
    print(f"  macro label-error floor            = {fl['macro']:.4f}")
    print(f"  micro label-error floor (==Hamming*) = {fl['micro']:.4f}")
    print(f"  identity check |micro-Hamming|     = {abs(fl['micro']-fl['hamming']):.2e}")

    order = np.argsort(fl["e_star_k"])
    print("\n  per-label irreducible error floor e*_k (LOWEST = most predictable):")
    for k in order[:6]:
        print(f"    {EMOTIONS[k]:<14} e*={fl['e_star_k'][k]:.4f}  base_rate={c_mat[:,k].sum()/n_i.sum():.4f}")
    print("  per-label e*_k (HIGHEST = most irreducibly hard):")
    for k in order[::-1][:6]:
        print(f"    {EMOTIONS[k]:<14} e*={fl['e_star_k'][k]:.4f}  base_rate={c_mat[:,k].sum()/n_i.sum():.4f}")

    subA = dfs[side_mask(dfs, "A")]
    subB = dfs[side_mask(dfs, "B")]
    cA, nA, idA = binary_counts(subA, min_n=1)
    cB, nB, idB = binary_counts(subB, min_n=1)
    common = np.intersect1d(idA, idB)
    ia = np.searchsorted(idA, common)
    ibx = np.searchsorted(idB, common)
    f1 = oracle_f1(cA[ia], nA[ia], cB[ibx], nB[ibx])
    print(f"\n  oracle marginal-thresholding F1 reference (theta on A, eval on B; "
          f"{common.size:,} common examples):")
    print(f"    macro-F1 (B) = {f1['macro_f1_B']:.4f}")
    print(f"    micro-F1 (B) = {f1['micro_f1_B']:.4f}")

    return {"a": a, "b": b, "floor": fl, "f1": f1, "emotions": EMOTIONS,
            "M": c_mat.shape[0], "n_common": int(common.size)}


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    res = run("full")
    import pandas as pd
    tab = pd.DataFrame({"emotion": EMOTIONS, "a_k": res["a"], "b_k": res["b"],
                        "e_star_k": res["floor"]["e_star_k"],
                        "f1_per_label_B": res["f1"]["f1_per_label_B"],
                        "theta_macro": res["f1"]["theta_macro"]})
    out = os.path.join(RESULTS_DIR, "e1prime_binary.csv")
    tab.to_csv(out, index=False)
    print(f"\n[written] {os.path.abspath(out)}")


if __name__ == "__main__":
    main()
