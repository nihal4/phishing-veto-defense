"""R4-X addition (EXPERIMENTS.md): the same trial under joint calibration. python3 xgb_trial_joint.py"""
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

import r2_common as R
from final_hannousse import attack
from np_threshold import np_threshold
from run_np import DELTA

new = lambda seed: XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.1, random_state=seed, n_jobs=-1)


class Average:
    """R4-Y: plain average of two fitted models' probabilities"""
    def __init__(self, *models):
        self.models = models

    def predict_proba(self, X):
        return np.mean([m.predict_proba(X) for m in self.models], axis=0)


rows = []
for name in ["hannousse-age+rank", "uci"]:
    for seed in range(3):
        c = R.ctx(name, seed)
        j = R.joint(c)
        X, y = c.A[c.tr], c.ytr
        def reference(*makers):  # same out-of-fold reference for every learner
            oof = np.zeros(len(y))
            for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
                Xb, yb = SMOTE(random_state=seed).fit_resample(X[a], y[a])
                oof[b] = np.mean([m(seed).fit(Xb, yb).predict_proba(X[b])[:, 1] for m in makers], axis=0)
            ref = np.sort(oof[y == 0])
            return lambda s: np.searchsorted(ref, s) / len(ref)
        rf = lambda sd: RandomForestClassifier(200, random_state=sd, n_jobs=-1)
        g_rf, g_en = reference(rf), reference(rf, new)
        gx, xgb = reference(new), new(seed).fit(c.Xbal, c.ybal)
        mutable = [k for k in range(c.A.shape[1]) if k not in c.hard]
        ph, phish, v = c.te[c.y[c.te] == 1], c.y[c.te] == 1, j.gv(c.run["veto"])
        for model, clf, g in (("random forest", c.bases["all"].clf, g_rf), ("xgboost", xgb, gx),
                              ("ensemble", Average(c.bases["all"].clf, xgb), g_en)):
            clean_s = clf.predict_proba(c.A)[:, 1]
            hit_s = attack(clf, c.A[ph], mutable, c.donors, c.values)[1]
            for kind, z, att, cert in (
                    ("single", g(clean_s) + j.u, g(hit_s) + j.u[ph], None),
                    ("cascade", np.maximum(g(clean_s), v) + j.u, np.maximum(g(hit_s), v[ph]) + j.u[ph], v[ph] + j.u[ph])):
                for alpha in (0.01, 0.02, 0.05):
                    t = np_threshold(z[c.cal], alpha, DELTA)
                    clean = z[c.te] > t
                    rows.append(dict(data=name, alpha=alpha, kind=kind, model=model, seed=seed, clean_acc=(clean == phish).mean(),
                                     fpr=clean[~phish].mean(), attacked=(att > t).mean(),
                                     certified=0.0 if cert is None else (cert > t).mean()))
        print(name, "seed", seed, "done", flush=True)
print((100 * pd.DataFrame(rows).groupby(["data", "alpha", "kind", "model"])[["clean_acc", "fpr", "attacked", "certified"]].mean())
      .round(1).to_string())
