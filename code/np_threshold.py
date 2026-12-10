"""
Neyman-Pearson order-statistic threshold (Tong, Feng & Li 2018): flag score > t, and P(test FPR > alpha) <= delta
over the draw of the legitimate calibration scores. Ties are broken by jitter(), which keeps the bound exact
for discrete scores.
"""
import numpy as np
from scipy.stats import binom


def jitter(scores, rng):
    """Random tie-break far below any gap between distinct scores. Reuse the same draw for a row's attacked score."""
    return rng.uniform(0, 1e-9, size=len(scores))


def np_threshold(legit_scores, alpha, delta):
    s = np.sort(legit_scores)
    n = len(s)
    violation = binom.sf(np.arange(1, n + 1) - 1, n, 1 - alpha)  # violation[k-1] if t = k-th smallest
    ok = np.flatnonzero(violation <= delta)
    return s[ok[0]] if len(ok) else np.inf  # too few rows for this alpha: flag nothing


if __name__ == "__main__":
    rng = np.random.RandomState(0)
    assert np_threshold(rng.rand(50), 0.01, 0.05) == np.inf
    for ties in (False, True):
        bad = 0
        for _ in range(2000):
            cal, test = rng.rand(500), rng.rand(5000)
            if ties:
                cal, test = np.floor(cal * 4), np.floor(test * 4)
            cal, test = cal + jitter(cal, rng), test + jitter(test, rng)
            bad += (test > np_threshold(cal, 0.05, 0.05)).mean() > 0.05
        assert 0.01 < bad / 2000 < 0.07, (ties, bad / 2000)
        print("ties" if ties else "continuous", "violation rate", bad / 2000, "(target <= 0.05)")
