"""R4-X trial (EXPERIMENTS.md): XGBoost vs random forest as the base model. python3 xgb_trial.py"""
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

import r2_common as R
from final_hannousse import attack
from np_threshold import np_threshold
from run_np import BETA, DELTA

rows = []
for name in ["hannousse-age+rank", "uci"]:
    for seed in range(3):
        c = R.ctx(name, seed)
        xgb = XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.1, random_state=seed, n_jobs=-1).fit(c.Xbal, c.ybal)
        t, u = R.thresholds(c, 0.05)
        mutable = [k for k in range(c.A.shape[1]) if k not in c.hard]
        ph = c.te[c.y[c.te] == 1]
        phish = c.y[c.te] == 1
        veto = (c.run["veto"] + u["veto"])[c.te] > t["veto"]
        for model, clf in (("random forest", c.bases["all"].clf), ("xgboost", xgb)):
            s = clf.predict_proba(c.A)[:, 1].astype(float) + u["all"]
            hit = attack(clf, c.A[ph], mutable, c.donors, c.values)[1] + u["all"][ph]
            one = np_threshold(s[c.cal], 0.05, DELTA)
            two = np_threshold(s[c.cal], 0.05 * BETA, DELTA / 2)
            for kind, clean, caught in (("single", s[c.te] > one, hit > one),
                                        ("cascade", (s[c.te] > two) | veto, (hit > two) | veto[phish])):
                rows.append(dict(data=name, model=model, kind=kind, seed=seed, clean_acc=(clean == phish).mean(),
                                 clean_recall=clean[phish].mean(), fpr=clean[~phish].mean(), attacked_recall=caught.mean()))
        print(name, "seed", seed, "done", flush=True)
print((100 * pd.DataFrame(rows).groupby(["data", "kind", "model"])[["clean_acc", "clean_recall", "fpr", "attacked_recall"]].mean())
      .round(1).to_string())
