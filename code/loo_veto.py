"""
R4-A: leave-one-out vetoes against one unknown faked signal. Protocol: EXPERIMENTS.md.
    python3 loo_veto.py [SEED ...]     default 0-19; writes results_loo.csv. Needs runs/ from run_np.py.
"""
import sys

import numpy as np
import pandas as pd

import r2_common as R
from np_threshold import np_threshold
from run_np import ALPHAS, DELTA, forest

NAMES = ["hannousse-age+rank+index", "hannousse-age+rank", "uci", "ucidedup"]


def fit(c, cols):
    """forest on the hard columns `cols`, returning raw score fn and its out-of-bag legitimate-quantile map g"""
    v = forest(c.seed, oob_score=True, **c.kw_veto).fit(c.A[c.tr][:, cols], c.ytr)
    ref = np.sort(v.oob_decision_function_[:, 1][c.ytr == 0])
    v.n_jobs = 1  # many small predict calls
    return lambda A: np.searchsorted(ref, v.predict_proba(A[:, cols])[:, 1]) / len(ref)


def certified_under_one_fake(scores, A, H, values):
    """lowest max_i g_i(x') over every x' that changes ONE signal j to any observed value; per row"""
    low = np.full(len(A), np.inf)
    for j in H:
        for v in values[j]:
            B = A.copy()
            B[:, j] = v
            low = np.minimum(low, np.max([g(B) for g in scores], axis=0))
    return low


def main(seeds):
    rows = []
    for seed in seeds:
        for name in NAMES:
            c = R.ctx(name, seed)
            j = R.joint(c)
            H = list(c.hard)
            # attacker's values: the observed ones for discrete UCI, every observed value for Hannousse (exact for forests)
            values = {h: np.unique(c.A[:, h]) for h in H}
            single = [fit(c, H)]
            loo = [fit(c, [h for h in H if h != drop]) for drop in H]
            base_g = j.gb(c.run["all"])
            ph, y = c.phish, c.y
            pages = c.A[ph]
            for model, scores in (("single veto", single), ("leave-one-out", loo)):
                g = np.max([f(c.A) for f in scores], axis=0)
                z = np.maximum(base_g, g) + j.u
                low = certified_under_one_fake(scores, pages, H, values) + j.u[ph]
                for alpha in ALPHAS:
                    t = np_threshold(z[c.cal], alpha, DELTA)
                    clean = z[c.te] > t
                    rows.append(dict(data=name, alpha=alpha, model=model, seed=seed,
                                     clean=(clean == y[c.te]).mean(), fpr=clean[y[c.te] == 0].mean(),
                                     certified=((g + j.u)[ph] > t).mean(), one_faked=(low > t).mean()))
                    if model == "leave-one-out":  # reference: the faked signal is known and dropped
                        known = [np.maximum(base_g, f(c.A)) + j.u for f in loo]
                        rows.append(dict(data=name, alpha=alpha, model="known signal dropped", seed=seed,
                                         certified=np.nan, one_faked=np.mean(
                                             [(f(pages) + j.u[ph] > np_threshold(k[c.cal], alpha, DELTA)).mean()
                                              for f, k in zip(loo, known)])))
            d = pd.DataFrame(rows)
            d.to_csv("results_loo.csv", index=False)
            print(f"seed {seed} {name} done", flush=True)
            print((100 * d[(d.seed == seed) & (d.data == name) & (d.alpha == 0.05)].set_index("model")
                   [["certified", "one_faked", "clean", "fpr"]]).round(1).to_string(), flush=True)


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or range(20))
