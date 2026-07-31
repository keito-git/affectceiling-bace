"""Unit tests for the methodology-v2 refinements (run: python3 test_v2.py).

(A) Section 2.3 closed-form binary Bayes-error floor == scipy.integrate.quad to 1e-8.
(B) Section 4.5 deconvolution synthetic recovery:
      eps_hat MAE < 0.05 ; H-tilde bias < raw bias ; eps=0 -> deconv ~= raw.
(C) Section 1 anchored mixture EB beats S=1 on held-out log marginal likelihood
      for a sharp/split mixture population.
Asserts + printed diagnostics; no pytest dependency.
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import quad
from scipy.stats import beta as beta_dist

from binary_decomp import closed_form_Emin
from deconvolution import deconvolve
from mixture_eb import fit_dm_mixture, select_S


def test_closed_form_floor():
    print("=" * 78)
    print("[A] Section 2.3 closed-form E[min(p,1-p)] vs quad numerical integration")
    print("=" * 78)
    max_err = 0.0
    cases = [(0, 2, 0.5, 0.5), (1, 3, 1.0, 1.0), (2, 3, 0.4, 0.9),
             (3, 3, 0.2, 0.2), (0, 5, 2.0, 5.0), (5, 5, 0.7, 0.3),
             (4, 5, 1.3, 0.8), (2, 4, 0.5, 0.5)]
    for c, n, a, b in cases:
        ap, bp = c + a, n - c + b
        closed = float(closed_form_Emin(np.array([c]), np.array([n]), a, b)[0])
        integ = quad(lambda p: min(p, 1 - p) * beta_dist.pdf(p, ap, bp),
                     0, 1, limit=200)[0]
        err = abs(closed - integ)
        max_err = max(max_err, err)
        print(f"    c={c} n={n} a={a} b={b}: closed={closed:.10f} "
              f"quad={integ:.10f}  |err|={err:.2e}")
    print(f"    max |closed - quad| = {max_err:.2e}")
    assert max_err < 1e-8, "closed form must match quad to 1e-8"
    print("    PASS\n")


def _gen_deconv_data(M, n, K, eps_true_fn, seed, frac_consensus=0.6):
    """Signal population in the estimator's operating regime: substantial
    annotator consensus (60% near-one-hot examples, 40% two-way splits), as real
    emotion annotation exhibits. Deconvolution identifiability requires the
    signal to be concentrated enough to be distinguishable from the noise floor
    nu; a fully diffuse signal (e.g. Dir(0.4), H~1.8/2.8 bits) is near-
    unidentifiable from noise and is out of scope (noted in the E1' report)."""
    rng = np.random.default_rng(seed)
    nu = np.array([3, 1, 2, 12, 5, 4, 1], dtype=float) / 28.0
    assert K == 7
    p_true = np.zeros((M, K))
    for i in range(M):
        if rng.random() < frac_consensus:
            p = np.full(K, 0.02)
            p[rng.integers(K)] = 1.0
        else:
            j, k = rng.choice(K, size=2, replace=False)
            p = np.full(K, 0.02)
            p[j] = p[k] = 0.5
        p_true[i] = p / p.sum()
    A = 50
    eps_true = eps_true_fn(rng, A)
    rec_i, rec_a, rec_y = [], [], []
    for i in range(M):
        for _ in range(n):
            a = rng.integers(0, A)
            if rng.random() < eps_true[a]:
                y = rng.choice(K, p=nu)
            else:
                y = rng.choice(K, p=p_true[i])
            rec_i.append(i); rec_a.append(a); rec_y.append(y)
    rec_i = np.array(rec_i); rec_a = np.array(rec_a); rec_y = np.array(rec_y)
    counts = np.zeros((M, K))
    np.add.at(counts, (rec_i, rec_y), 1.0)
    records = {"rec_i": rec_i, "rec_a": rec_a, "rec_y": rec_y, "counts": counts,
               "n_i": counts.sum(axis=1), "K": K, "nu": nu, "n_annotators": A,
               "example_ids": np.arange(M)}
    return records, p_true, eps_true


def _mean_H(p):
    p = np.clip(p, 1e-12, 1)
    return float((-(p * np.log2(p)).sum(axis=1)).mean())


def _emp_H(counts):
    p = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1e-12)
    return _mean_H(p)


def test_deconv_recovery():
    print("=" * 78)
    print("[B] Section 4.5 deconvolution synthetic recovery  (K=7)")
    print("=" * 78)
    K = 7
    records, p_true, eps_true = _gen_deconv_data(
        5000, 3, K, lambda rng, A: rng.uniform(0.0, 0.4, A), seed=1)
    fit = fit_dm_mixture(records["counts"], K, S=1, seed=0)
    res = deconvolve(records, fit, estimate_eps=True)
    mae = float(np.abs(res["eps"] - eps_true).mean())
    corr = float(np.corrcoef(res["eps"], eps_true)[0, 1])
    print(f"  (i)  n=3 eps recovery: MAE={mae:.4f} (target<0.05) corr={corr:.3f} "
          f"mean_hat={res['eps'].mean():.3f} (true {eps_true.mean():.3f}) "
          f"converged={res['converged']} iters={res['n_iter']}")
    trueH = _mean_H(p_true)
    print(f"       n=3 empirical-plugin H: true={trueH:.3f} "
          f"raw={_emp_H(records['counts']):.3f} deconv={_emp_H(res['ctilde']):.3f} "
          f"(deconv sharpens; both below true due to n=3 plug-in downward bias)")
    assert mae < 0.05, f"eps recovery MAE {mae:.4f} >= 0.05"

    rec15, pt15, et15 = _gen_deconv_data(
        4000, 15, K, lambda rng, A: rng.uniform(0.0, 0.4, A), seed=1)
    fit15 = fit_dm_mixture(rec15["counts"], K, S=1, seed=0)
    res15 = deconvolve(rec15, fit15, estimate_eps=True)
    tH = _mean_H(pt15)
    raw_bias = abs(_emp_H(rec15["counts"]) - tH)
    dec_bias = abs(_emp_H(res15["ctilde"]) - tH)
    print(f"  (ii) n=15 H bias vs true: |raw|={raw_bias:.4f} |deconv|={dec_bias:.4f} "
          f"(deconv removes noise inflation; finite-sample bias negligible)")
    assert dec_bias < raw_bias, "deconv H-bias must beat raw once n large enough"

    records0, _, _ = _gen_deconv_data(
        5000, 3, K, lambda rng, A: np.zeros(A), seed=2)
    fit0 = fit_dm_mixture(records0["counts"], K, S=1, seed=0)
    res0 = deconvolve(records0, fit0, estimate_eps=True)
    ptilde_diff = float(np.abs(res0["ctilde"] / res0["ctilde"].sum(1, keepdims=True)
                               - records0["counts"] / records0["n_i"][:, None]).mean())
    print(f"  (iii) eps=0 data: mean eps_hat={res0['eps'].mean():.4f} "
          f"mean|p_deconv-p_raw|={ptilde_diff:.4f}")
    assert res0["eps"].mean() < 0.05, "should not hallucinate noise on eps=0 data"
    assert ptilde_diff < 0.02, "deconv should ~= raw on average when eps=0"
    print("    PASS\n")


def _gen_sharp_split(M, n, K, seed):
    """Clearly bimodal population: half sharp (near one-hot consensus) + half
    diffuse (uniform). A single Dirichlet cannot represent both a peaked and a
    flat mode, so the anchored mixture must win on held-out marginal likelihood.
    """
    rng = np.random.default_rng(seed)
    counts = np.zeros((M, K))
    for i in range(M):
        if i % 2 == 0:
            p = np.full(K, 0.001)
            p[rng.integers(K)] = 1.0
            p = p / p.sum()
        else:
            p = np.full(K, 1.0 / K)
        counts[i] = rng.multinomial(n, p)
    return counts


def test_mixture_beats_single():
    print("=" * 78)
    print("[C] Section 1 anchored mixture EB vs S=1 on sharp/split population (K=4)")
    print("=" * 78)
    K = 4
    counts = _gen_sharp_split(6000, 3, K, seed=7)
    sel = select_S(counts, K, seed=0)
    print(f"    held-out mean log marginal likelihood:")
    print(f"      S=1    : {sel['heldout_ll_S1']:.5f}")
    print(f"      S=K+1  : {sel['heldout_ll_SK']:.5f}")
    print(f"    improvement (SK - S1) = {sel['improve']:+.5f}  chosen_S={sel['chosen_S']}"
          f"  effective_S={sel['fitK_S_effective']}")
    assert sel["improve"] > 0.01, "mixture must clearly improve held-out marginal likelihood"
    assert sel["chosen_S"] == K + 1
    print("    PASS\n")


def main():
    test_closed_form_floor()
    test_deconv_recovery()
    test_mixture_beats_single()
    print("=" * 78)
    print("ALL v2 ASSERTIONS PASSED")
    print("=" * 78)


if __name__ == "__main__":
    main()
