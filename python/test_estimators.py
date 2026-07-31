"""Synthetic unit tests for the entropy estimators and Fano inverse.

Correctness checks:
  (1) plug-in negative bias shrinks with n
  (2) Miller-Madow / NSB / Dirichlet have smaller |bias| than plug-in at small n
  (3) fano_inverse(K=2) == min(p,1-p)
  (4) at large K, small n the plug-in bias can reach the ~1-bit scale

No pytest needed: asserts + printed bias/variance tables.
"""
from __future__ import annotations

import numpy as np

from estimators import H_plugin, H_miller_madow, H_nsb, H_dirichlet
from fano import fano_inverse, h_b

RNG = np.random.default_rng(20260723)


def true_entropy(p: np.ndarray) -> float:
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def sample_counts(p: np.ndarray, n: int) -> np.ndarray:
    return RNG.multinomial(n, p)


def bias_variance(p, n, estimator, reps=4000, **kw):
    Htrue = true_entropy(p)
    vals = np.empty(reps)
    for r in range(reps):
        c = sample_counts(p, n)
        vals[r] = estimator(c, **kw)
    return float(vals.mean() - Htrue), float(vals.var()), Htrue


def uniform(K):
    return np.full(K, 1.0 / K)


def dirichlet_skew(K, conc=0.3):
    p = RNG.dirichlet(np.full(K, conc))
    return p


def main():
    print("=" * 78)
    print("SYNTHETIC ESTIMATOR VALIDATION  (bias = E[H_hat] - H_true, bits)")
    print("=" * 78)

    print("\n[Check 3] fano_inverse(K=2) vs min(p,1-p):")
    max_err = 0.0
    for p in [0.02, 0.1, 0.25, 0.4, 0.5, 0.73, 0.9]:
        H = h_b(p)
        f = fano_inverse(H, 2)
        ref = min(p, 1 - p)
        max_err = max(max_err, abs(f - ref))
        print(f"    p={p:.2f}  H=h_b={H:.4f}  fano_inv={f:.5f}  min(p,1-p)={ref:.5f}")
    print(f"    max |fano_inv - min(p,1-p)| = {max_err:.2e}")
    assert max_err < 1e-6, "fano_inverse(K=2) must match min(p,1-p)"

    for K in (4, 7):
        assert abs(fano_inverse(0.0, K)) < 1e-9
        assert abs(fano_inverse(np.log2(K), K) - (K - 1) / K) < 1e-6
    print("    fano_inverse endpoints for K=4,7 OK (0 -> 0 ; log2K -> (K-1)/K)")

    estimators = {
        "plugin": (H_plugin, {}),
        "miller_madow": (H_miller_madow, {}),
        "nsb": (H_nsb, {}),
        "dirichlet(a=0.5)": (H_dirichlet, {"alpha": 0.5}),
    }

    scenarios = [
        ("uniform K=4", uniform(4)),
        ("uniform K=7", uniform(7)),
        ("uniform K=28", uniform(28)),
        ("skew Dir K=7", dirichlet_skew(7, 0.3)),
        ("binary p=0.3", np.array([0.3, 0.7])),
    ]

    plugin_bias_by_n = {}
    for name, p in scenarios:
        K = len(p)
        Htrue = true_entropy(p)
        print(f"\n--- {name}  (K={K}, H_true={Htrue:.4f} bits) ---")
        header = "  n |" + "".join(f" {e:>17}" for e in estimators)
        print(header)
        for n in (3, 5, 10, 20):
            row = f"{n:3d} |"
            biases = {}
            for ename, (est, kw) in estimators.items():
                b, v, _ = bias_variance(p, n, est, reps=3000, **kw)
                biases[ename] = b
                row += f"  {b:+.4f}/{v:.3f} "
            print(row + "   (bias/var)")
            if name == "uniform K=7":
                plugin_bias_by_n[n] = biases["plugin"]

        n = 3
        pb, _, _ = bias_variance(p, n, H_plugin, reps=6000)
        for ename, (est, kw) in estimators.items():
            if ename == "plugin":
                continue
            cb, _, _ = bias_variance(p, n, est, reps=6000, **kw)
            assert abs(cb) <= abs(pb) + 0.03, (
                f"[{name} n=3] {ename} bias {cb:+.4f} worse than plugin {pb:+.4f}")
        if Htrue > 0.5:
            assert pb < 0.02, f"[{name}] plug-in should be ~<=0 biased, got {pb:+.4f}"

    print("\n[Check 1] plug-in bias shrinks with n (uniform K=7):")
    for n in (3, 5, 10, 20):
        print(f"    n={n:2d}: plugin bias = {plugin_bias_by_n[n]:+.4f}")
    ns = sorted(plugin_bias_by_n)
    for a, b in zip(ns, ns[1:]):
        assert abs(plugin_bias_by_n[b]) < abs(plugin_bias_by_n[a]) + 1e-3, \
            "plug-in |bias| should not grow with n"
    assert abs(plugin_bias_by_n[3]) > abs(plugin_bias_by_n[20]), \
        "plug-in |bias| at n=3 must exceed that at n=20"

    print("\n[Check 4] plug-in bias magnitude, uniform K=28, n=3:")
    pb28, _, Ht28 = bias_variance(uniform(28), 3, H_plugin, reps=6000)
    print(f"    H_true={Ht28:.3f}  plug-in bias = {pb28:+.4f} bits")
    assert pb28 < -0.8, "plug-in bias at K=28,n=3 should reach ~1-bit scale"

    print("\n" + "=" * 78)
    print("ALL ASSERTIONS PASSED")
    print("=" * 78)


if __name__ == "__main__":
    main()
