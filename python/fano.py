"""Fano lower bound and exact Bayes error.

Fano inequality for a deterministic predictor over K classes:
    H_i <= h_b(e_i) + e_i * log2(K-1),        phi_K(t) := h_b(t)+t*log2(K-1)
phi_K is monotone increasing on [0,(K-1)/K]; its inverse f_K gives the
per-instance model-agnostic error lower bound e_i >= f_K(H_i).

For K=2, log2(K-1)=0 so phi_K(t)=h_b(t) and f_2(H)=h_b^{-1}(H)=min(p,1-p):
the entropy-path Fano lower bound coincides with the exact binary Bayes error.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

LN2 = np.log(2.0)


def h_b(t: float) -> float:
    """Binary entropy in bits."""
    t = float(t)
    if t <= 0.0 or t >= 1.0:
        return 0.0
    return float(-(t * np.log2(t) + (1 - t) * np.log2(1 - t)))


def phi_K(t: float, K: int) -> float:
    """phi_K(t) = h_b(t) + t*log2(K-1)."""
    if K < 2:
        raise ValueError("K must be >= 2")
    extra = t * np.log2(K - 1) if K > 2 else 0.0
    return h_b(t) + extra


def fano_inverse(H: float, K: int) -> float:
    """Invert phi_K(t)=H on [0,(K-1)/K]  ->  Fano error lower bound f_K(H).

    Monotone increasing, so solved by bisection (brentq). Clamps H to
    [0, log2 K]. For K=2 this returns min(p,1-p) for the p with h_b(p)=H.
    """
    if K < 2:
        raise ValueError("K must be >= 2")
    Hmax = np.log2(K)
    H = float(np.clip(H, 0.0, Hmax))
    hi = (K - 1) / K
    if H <= 0.0:
        return 0.0
    if H >= Hmax:
        return hi
    f = lambda t: phi_K(t, K) - H
    return float(brentq(f, 1e-15, hi, xtol=1e-12, rtol=1e-12))


def bayes_error_from_p(p) -> float:
    """Exact 0-1 Bayes error for a known categorical p: 1 - max_y p_y."""
    p = np.asarray(p, dtype=float)
    return float(1.0 - p.max())


def dataset_error_lower_bounds(H_i, K: int):
    """Fano dataset-level error lower bounds from per-instance entropies.

    Returns (tight, weak):
      tight = (1/M) sum_i f_K(H_i)             instance-wise then averaged
      weak  = f_K( (1/M) sum_i H_i )           one Fano on the aggregate H
    tight >= weak by convexity of f_K (Jensen); tight is the reported bound.
    """
    H_i = np.asarray(H_i, dtype=float)
    tight = float(np.mean([fano_inverse(h, K) for h in H_i]))
    weak = fano_inverse(float(H_i.mean()), K)
    return tight, weak
