"""R6-2: GWO feature selection redone on each seed's own training rows (UCI). Run from code/v2: python3 ../r6_gwo.py [SEED ...]"""
import sys

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE

import final_experiment as fe
from data import feature_value_sets, load_raw, split_data
from gwo import binary_gwo_feature_select
from np_threshold import jitter, np_threshold
from run_np import DELTA, HARD, forest


def main(seeds):
    X, y = load_raw()
    names, A, vs = list(X.columns), X.values, feature_value_sets(X)
    fe.IMMUTABLE[:] = HARD
    keep = ~X.assign(_y=y).duplicated().values
    rows = []
    for seed in seeds:
        for name, idx in (("uci", np.arange(len(y))), ("ucidedup", np.where(keep)[0])):
            tr, va, te, ytr, _, _ = split_data(idx, y[idx], seed)
            Xbal, ybal = SMOTE(random_state=seed).fit_resample(A[tr], ytr)
            rng = np.random.RandomState(seed)
            sub = np.concatenate([rng.choice(np.where(ybal == c)[0], min(1500, (ybal == c).sum()), replace=False) for c in (0, 1)])
            mask, _ = binary_gwo_feature_select(Xbal[sub], ybal[sub], seed=seed)
            cols = [names[k] for k in np.where(mask)[0]]
            c = [names.index(f) for f in cols]
            clf = forest(seed).fit(Xbal[:, c], ybal)
            s = clf.predict_proba(A[:, c])[:, 1]
            ph = te[y[te] == 1]
            hit = s.copy()
            hit[ph] = fe.greedy_attack(clf, A[ph][:, c], cols, vs)[max(fe.BUDGETS)]
            u = jitter(y, np.random.RandomState(seed))
            legit = te[y[te] == 0]
            for rule, t, jit in (("default 0.5", 0.5, 0 * u), ("NP 5%", np_threshold((s + u)[va[y[va] == 0]], 0.05, DELTA), u)):
                clean = (s + jit)[te] >= t if rule == "default 0.5" else (s + jit)[te] > t
                caught = (hit + jit)[ph] >= t if rule == "default 0.5" else (hit + jit)[ph] > t
                ok = (~((s + jit)[legit] >= t if rule == "default 0.5" else (s + jit)[legit] > t)).sum()
                rows.append(dict(data=name, rule=rule, seed=seed, n_features=len(cols), clean=(clean == (y[te] == 1)).mean(),
                                 acc_attack=(ok + caught.sum()) / len(te), attacked=caught.mean(), features=" ".join(cols)))
        pd.DataFrame(rows).to_csv("results_r6_gwo.csv", index=False)
        print("seed", seed, "done", flush=True)
    d = pd.DataFrame(rows)
    d["drop"] = d.clean - d.acc_attack
    print((100 * d.groupby(["data", "rule"])[["clean", "acc_attack", "drop", "attacked"]].mean()).round(1).to_string())
    print(d.groupby("data").n_features.describe().round(1).to_string())


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or range(20))
