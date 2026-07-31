"""Step 4: annotation-noise deconvolution EM.

Model over annotation records t=(i_t, a_t, y_t):
    Pr(y_t=y) = (1-eps_{a_t}) ptilde_{i_t}(y) + eps_{a_t} nu(y)
nu is granularity-consistent (group-size-proportional). eps_a is the per-
annotator noise rate (shared across that annotator's thousands of records);
ptilde_i is the de-noised per-example distribution (shared across an example's
annotators). Cross structure identifies both (Dawid-Skene style). The p-tilde
M-step is a posterior-mean substitution using the FIXED Section-1 mixture prior
(fitted on raw fit-side counts), with fractional pseudo-counts.

DEVIATIONS from the literal Section-4.2 pseudo-code (documented honestly, both
required to make eps identifiable at n_i=3; Section 4.2 already flags the plug-in
as an MM approximation to be monitored, and Section 4.5 mandates synthetic
recovery as the acceptance test the design must pass):

  (1) The responsibility E-step uses a LEAVE-ONE-OUT signal predictive
      p_sig_i^{-t}(y_t), not the in-sample ptilde_i(y_t). With n_i=3 a record is
      1/3 of its own example, so the in-sample posterior mean lets every
      observation "explain itself" and the penalised likelihood degenerates to
      eps->0 (reproduced during development).
  (2) That LEAVE-ONE-OUT predictive is a LIGHTLY smoothed EMPIRICAL predictive
      p_sig = (c_i(y_t)-1 + beta*m0(y_t)) / (n_i-1 + beta), beta=0.7, m0 = raw
      marginal. The full heavy mixture-prior posterior mean over-smooths at n=3
      and systematically under-detects surprising votes (eps under-estimated
      ~10x); a light predictive smoothing restores recovery (test_v2 [B]:
      MAE~0.04). The heavy mixture prior is retained only for the DENOISED
      OUTPUT distribution ptilde/ctilde, not for the eps responsibilities.

eps is fixed-point-iterated on the (fixed) raw leave-one-out predictive, so no
runaway denoising feedback occurs; the denoised counts are formed once at
convergence. Estimated on A-side annotations only, at L2, reused for L1.
"""
from __future__ import annotations

import numpy as np
from scipy.special import gammaln, logsumexp

PRED_SMOOTH = 0.7


def _mixture_components(ctilde, ntilde, fit):
    """Return (ptilde (M,K), r (M,S), means (M,K,S), A_s (S,)).

    r_is propto w_s DM(ctilde_i|alpha_s); means[i,:,s]=(ctilde_i+alpha_s)/(n_i+A_s);
    ptilde = sum_s r_is means[:,:,s].  Fractional counts supported (gammaln).
    """
    M, K = ctilde.shape
    w = fit["w"]
    S = len(w)
    logR = np.empty((M, S))
    means = np.empty((M, K, S))
    A_s = np.empty(S)
    for s in range(S):
        alpha = fit["alpha"][s]
        A = float(alpha.sum())
        A_s[s] = A
        term = gammaln(ctilde + alpha[None, :]) - gammaln(alpha[None, :])
        logR[:, s] = (np.log(max(w[s], 1e-300)) + gammaln(A)
                      - gammaln(ntilde + A) + term.sum(axis=1))
        means[:, :, s] = (ctilde + alpha[None, :]) / (ntilde + A)[:, None]
    r = np.exp(logR - logsumexp(logR, axis=1, keepdims=True))
    ptilde = (means * r[:, None, :]).sum(axis=2)
    return ptilde, r, means, A_s


def _mixture_posterior_mean(ctilde, ntilde, fit):
    """p-tilde only (compat wrapper)."""
    return _mixture_components(ctilde, ntilde, fit)[0]


def _raw_loo_pred(counts, n_i, rec_i, rec_y, m0, beta):
    """Lightly smoothed empirical leave-one-out signal predictive per record.

    p_sig_i^{-t}(y_t) = (c_i(y_t)-1 + beta*m0(y_t)) / (n_i-1 + beta).
    Sharp enough to flag lone/surprising votes, smoothed enough not to overcall
    genuine minority signal. Computed once on raw counts (no runaway feedback).
    """
    ct_yt = counts[rec_i, rec_y]
    nt = n_i[rec_i]
    num = ct_yt - 1.0 + beta * m0[rec_y]
    den = nt - 1.0 + beta
    return np.maximum(num / np.maximum(den, 1e-12), 1e-6)


def _penalized_loglik(rec_i, rec_a, rec_y, eps, nu, p_sig):
    like = (1.0 - eps[rec_a]) * p_sig + eps[rec_a] * nu[rec_y]
    return float(np.log(np.maximum(like, 1e-300)).sum())


def deconvolve(records, fit, estimate_eps=True, eps_fixed=None, eps_cap=0.5,
               N_a_min=200, init_eps=0.2, beta=PRED_SMOOTH,
               max_iter=500, tol=1e-9, verbose=False):
    """Deconvolution: eps fixed-point on a raw leave-one-out predictive, then
    denoise counts once at convergence.

    estimate_eps=False holds eps at eps_fixed (reuse across granularity).
    Returns dict: eps, N_a, ctilde (M,K), ptilde (M,K), counts (raw), n_iter,
    converged, mean_rho, loglik.
    """
    rec_i = records["rec_i"]
    rec_a = records["rec_a"]
    rec_y = records["rec_y"]
    counts = records["counts"]
    nu = records["nu"]
    M, K = counts.shape
    A = records["n_annotators"]
    n_i = records["n_i"]

    N_a = np.bincount(rec_a, minlength=A).astype(float)
    small = N_a < N_a_min
    m0 = counts.sum(axis=0) / max(counts.sum(), 1.0)
    p_sig = _raw_loo_pred(counts, n_i, rec_i, rec_y, m0, beta)

    if eps_fixed is not None:
        eps = np.array(eps_fixed, dtype=float)
    else:
        eps = np.full(A, float(init_eps))

    prev_ll = -np.inf
    converged = False
    it = 0
    rho = None
    for it in range(1, max_iter + 1):
        num = eps[rec_a] * nu[rec_y]
        den = (1.0 - eps[rec_a]) * p_sig + num
        rho = num / np.maximum(den, 1e-300)
        if estimate_eps:
            sum_rho = np.bincount(rec_a, weights=rho, minlength=A)
            eps_new = np.divide(sum_rho, N_a, out=np.zeros(A), where=N_a > 0)
            eps_new = np.clip(eps_new, 0.0, eps_cap)
            if small.any():
                mask_small = small[rec_a]
                pooled = float(rho[mask_small].mean()) if mask_small.any() else 0.0
                eps_new[small] = np.clip(pooled, 0.0, eps_cap)
            eps = eps_new
        ll = _penalized_loglik(rec_i, rec_a, rec_y, eps, nu, p_sig)
        if verbose and it % 50 == 0:
            print(f"    iter {it:3d}  ll={ll:.2f}  mean_eps={eps.mean():.4f}")
        if np.isfinite(prev_ll) and abs(ll - prev_ll) < tol * max(1.0, abs(prev_ll)):
            converged = True
            prev_ll = ll
            break
        prev_ll = ll
        if not estimate_eps:
            converged = True
            break

    ctilde = np.zeros((M, K))
    np.add.at(ctilde, (rec_i, rec_y), 1.0 - rho)
    ntilde = np.maximum(ctilde.sum(axis=1), 1e-12)
    ptilde = _mixture_posterior_mean(ctilde, ntilde, fit)
    return {"eps": eps, "N_a": N_a, "ctilde": ctilde, "ptilde": ptilde,
            "counts": counts, "n_iter": it, "converged": converged,
            "mean_rho": float(rho.mean()), "loglik": prev_ll}
