"""
Veto hyperparameter sensitivity (trees x min_samples_leaf) for the joint-calibration cascade (all-features base) and for
the veto alone (whole budget), on the saved splits of code/v3/runs. No attack is rerun: the saved base scores on clean and
attacked pages are used, and the veto reads only the costly-to-fake features, which the attacker cannot change.

Checks: the base refit must reproduce the saved scores (as in joint_np.py), and the default veto setting must reproduce the
saved veto scores. Run from code/v3:

    cd code/v3
    HSPLIT=v2 HAGE=years ../../.venv/bin/python ../veto_sensitivity.py

Writes code/v3/results_veto_sensitivity.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE

from joint_np import datasets, oob_fit
from np_threshold import jitter, np_threshold
from run_np import ALPHAS, DELTA

TREES, LEAVES = (100, 300, 500), (1, 3, 5, 10, 20)
rows = []
for seed in range(20):
    for name, A, y, tr, bases, veto_cols, groups in datasets(seed):
        run = np.load(f"runs/{name}_{seed}.npz")
        va, te = run["va"], run["te"]
        default = (300, 10 if name.startswith("hannousse") else 3)
        Xbal, ybal = SMOTE(random_state=seed).fit_resample(A[tr], y[tr])
        rng = np.random.RandomState(seed)
        jitter(y, rng)  # joint_np draws the gwo base's jitter first, then the all-features base's
        u = jitter(y, rng)
        clf, oob = oob_fit(seed, Xbal[:, bases["all"]], ybal, len(tr))
        assert np.allclose(clf.predict_proba(A[:, bases["all"]])[:, 1], run["all"]), "base refit differs"
        ref_b = np.sort(oob[y[tr] == 0])
        gb = lambda s: np.searchsorted(ref_b, s) / len(ref_b)
        cal, phish = va[y[va] == 0], y[te] == 1
        for n in TREES:
            for leaf in LEAVES:
                veto, veto_oob = oob_fit(seed, A[tr][:, veto_cols], y[tr], len(tr), n=n, min_samples_leaf=leaf)
                sv = veto.predict_proba(A[:, veto_cols])[:, 1]
                if (n, leaf) == default and not np.allclose(sv, run["veto"]):
                    print(f"WARNING {name} seed {seed}: default veto refit differs from the saved one by "
                          f"{np.abs(sv - run['veto']).max():.4f}", flush=True)
                key = dict(data=name, trees=n, leaf=leaf, default=(n, leaf) == default, seed=seed)
                # veto alone: its own threshold on the raw veto score, whole budget (run_np draws gwo, all, then veto)
                rv = np.random.RandomState(seed)
                jitter(y, rv); jitter(y, rv)
                sva = sv + jitter(y, rv)
                for alpha in ALPHAS:
                    fl = sva[te] > np_threshold(sva[cal], alpha, DELTA)
                    rows.append(dict(key, model="veto alone", alpha=alpha, clean=(fl == phish).mean(), fpr=fl[~phish].mean(),
                                     acc_attack=(fl == phish).mean(), tpr_attack=fl[phish].mean(), certified=fl[phish].mean()))
                # cascade, joint calibration (joint_np.py)
                ref_v = np.sort(veto_oob[y[tr] == 0])
                gv = np.searchsorted(ref_v, sv) / len(ref_v)
                score = np.maximum(gb(run["all"]), gv) + u
                attacked = np.maximum(gb(run["all_att"]), gv) + u
                for alpha in ALPHAS:
                    t = np_threshold(score[cal], alpha, DELTA)
                    clean, hit = score[te] > t, attacked[te][phish] > t
                    rows.append(dict(key, model="cascade (joint)", alpha=alpha, clean=(clean == phish).mean(),
                                     fpr=clean[~phish].mean(), acc_attack=((~clean[~phish]).sum() + hit.sum()) / len(te),
                                     tpr_attack=hit.mean(), certified=((gv + u)[te][phish] > t).mean()))
        print("seed", seed, name, flush=True)
    pd.DataFrame(rows).to_csv("results_veto_sensitivity.csv", index=False)

# the default setting must match the paper's joint results
d = pd.DataFrame(rows)
ref = pd.read_csv("results_joint.csv").query("model == 'all + veto (joint)'")
mine = d[(d.model == "cascade (joint)") & d.default].groupby(["data", "alpha"])[["clean", "certified"]].mean()
theirs = ref.groupby(["data", "alpha"])[["clean", "certified"]].mean()
gap = (mine - theirs).abs().max().max()
print("largest gap to results_joint.csv at the default setting:", round(100 * gap, 3), "pp")
if gap > 5e-4:
    print("WARNING: the default setting does not reproduce results_joint.csv; compare settings with the default row of this run")
print("done: results_veto_sensitivity.csv")
