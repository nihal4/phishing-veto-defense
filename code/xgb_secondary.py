"""
R4-X secondary (EXPERIMENTS.md): random forest vs XGBoost vs monotone XGBoost as the base model, joint rule, out-of-fold
reference scores for every arm. python3 xgb_secondary.py [SEED ...]; writes results_xgb.csv. Needs runs/ from run_np.py.
"""
import sys

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

import r2_common as R
from final_hannousse import attack
from np_threshold import jitter, np_threshold
from run_np import ALPHAS, DELTA


def main(seeds):
    rows = []
    for seed in seeds:
        for name in R.NAMES:
            c = R.ctx(name, seed)
            X, y = c.A[c.tr], c.ytr
            mono = tuple(-1 if k in c.hard else 0 for k in range(c.A.shape[1]))
            xgb = lambda **kw: XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.1, random_state=seed, n_jobs=-1, **kw)
            makers = {"random forest": lambda: RandomForestClassifier(200, random_state=seed, n_jobs=-1), "xgboost": xgb,
                      "monotone xgboost": lambda: xgb(monotone_constraints=mono)}
            folds = [(a, b, SMOTE(random_state=seed).fit_resample(X[a], y[a]))
                     for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y)]
            mutable = [k for k in range(c.A.shape[1]) if k not in c.hard]
            ph, phish = c.te[c.y[c.te] == 1], c.y[c.te] == 1
            v = R.joint(c).gv(c.run["veto"])
            u = jitter(c.y, np.random.RandomState(seed))
            for model, make in makers.items():
                oof = np.zeros(len(y))
                for a, b, (Xb, yb) in folds:
                    oof[b] = make().fit(Xb, yb).predict_proba(X[b])[:, 1]
                ref = np.sort(oof[y == 0])
                g = lambda s: np.searchsorted(ref, s) / len(ref)
                clf = c.bases["all"].clf if model == "random forest" else make().fit(c.Xbal, c.ybal)
                clean_s = g(clf.predict_proba(c.A)[:, 1])
                hit_s = g(attack(clf, c.A[ph], mutable, c.donors, c.values)[1])
                for kind, z, att, cert in (
                        ("single", clean_s + u, hit_s + u[ph], None),
                        ("cascade", np.maximum(clean_s, v) + u, np.maximum(hit_s, v[ph]) + u[ph], v[ph] + u[ph])):
                    for alpha in ALPHAS:
                        t = np_threshold(z[c.cal], alpha, DELTA)
                        clean = z[c.te] > t
                        rows.append(dict(data=name, alpha=alpha, kind=kind, model=model, seed=seed,
                                         clean=(clean == phish).mean(), fpr=clean[~phish].mean(), attacked=(att > t).mean(),
                                         certified=0.0 if cert is None else (cert > t).mean()))
            pd.DataFrame(rows).to_csv("results_xgb.csv", index=False)
            print("seed", seed, name, "done", flush=True)


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or range(20))
