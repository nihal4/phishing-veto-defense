"""R6-1 permuted-label sanity check (EXPERIMENTS.md). Run from code/v2 with HSPLIT=v2."""
import numpy as np
from imblearn.over_sampling import SMOTE
from sklearn.metrics import roc_auc_score

import r2_common as R
from run_np import forest

for name in ("uci", "hannousse-age+rank"):
    auc = {"base": [], "veto": []}
    for seed in range(5):
        c = R.ctx(name, seed)
        rng = np.random.RandomState(100 + seed)
        y = c.ytr.copy()
        if c.groups is None:
            y = rng.permutation(y)
        else:  # swap whole domains' labels so groups stay intact
            g, first = np.unique(c.groups[c.tr], return_index=True)
            new = dict(zip(g, rng.permutation(y[first])))
            y = np.array([new[k] for k in c.groups[c.tr]])
        Xb, yb = SMOTE(random_state=seed).fit_resample(c.A[c.tr], y)
        base = forest(seed).fit(Xb, yb)
        veto = forest(seed, **c.kw_veto).fit(c.A[c.tr][:, c.hard], y)
        for k, p in (("base", base.predict_proba(c.A[c.te])[:, 1]), ("veto", veto.predict_proba(c.A[c.te][:, c.hard])[:, 1])):
            auc[k].append(roc_auc_score(c.y[c.te], p))
    print(name, {k: (round(float(np.mean(v)), 3), [round(x, 3) for x in v]) for k, v in auc.items()},
          "PASS" if all(abs(np.mean(v) - 0.5) <= 0.03 for v in auc.values()) else "FAIL", flush=True)
