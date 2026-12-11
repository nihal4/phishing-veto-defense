"""R8 (EXPERIMENTS.md): how much of the veto depends on day-level domain_age? Run from code/v2 with HSPLIT=v2."""
import numpy as np
import pandas as pd

import r2_common as R
from np_threshold import np_threshold
from run_np import DELTA, forest

rows = []
for seed in range(20):
    for name in ("hannousse-age+rank", "hannousse-age+rank+index"):
        c = R.ctx(name, seed)
        j = R.joint(c)
        age = c.names.index("domain_age")
        ph, legit = c.phish, c.legit
        for label, unit in (("days", None), ("months", 30), ("years", 365)):
            A = c.A.copy()
            if unit:
                A[:, age] = np.where(A[:, age] < 0, A[:, age], np.floor(A[:, age] / unit))
            v = forest(seed, oob_score=True, **c.kw_veto).fit(A[c.tr][:, c.hard], c.ytr)
            ref = np.sort(v.oob_decision_function_[:, 1][c.ytr == 0])
            gv = np.searchsorted(ref, v.predict_proba(A[:, c.hard])[:, 1]) / len(ref)
            z = np.maximum(j.gb(c.run["all"]), gv) + j.u
            for alpha in (0.02, 0.05):
                t = np_threshold(z[c.cal], alpha, DELTA)
                rows.append(dict(data=name, age=label, alpha=alpha, seed=seed, certified=((gv + j.u)[ph] > t).mean(),
                                 fpr=(z[legit] > t).mean()))
    pd.DataFrame(rows).to_csv("results_r8.csv", index=False)
    print("seed", seed, "done", flush=True)
print((100 * pd.DataFrame(rows).groupby(["data", "alpha", "age"])[["certified", "fpr"]].mean()).round(1).to_string())
