"""
Revision analyses (panel review, December 2026). Run from code/v3:

    cd code/v3
    HSPLIT=v2 HAGE=years ../../.venv/bin/python ../r10_revision.py

Writes code/v3/results_r10.csv. Three analyses, all on the saved splits of runs/ (no attack is rerun):

1. Simple-rule baselines. Rules that read only the costly-to-fake signals, ordered by hand rather than learnt:
   Hannousse: lexicographic "rank first" (lowest rank, then youngest domain) and "age first" (youngest, then lowest rank);
   with the index, not-indexed pages come first. UCI: the number of suspicious third-party signals. The direction of each
   signal is taken from the training split. Each rule is scored (a) alone, with its own order-statistic threshold at
   (alpha, delta), and (b) as the veto of the joint cascade in place of the forest. A rule reads only x_H, so its recall
   under attack equals its clean recall (certified).
2. Cross-fitted ceiling. Value combinations of x_H ranked by their smoothed phishing rate on the TRAINING split, the cut
   placed on the test split at the cap: an estimate of R*(alpha) whose ranking does not use test labels.
3. One calibration page per domain (Hannousse): the threshold set on one random legitimate validation page per
   registrable domain instead of all of them, for the veto alone and for the cascade.

The cascade parts refit the all-features base with OOB scores and assert that it reproduces the saved scores, as
joint_np.py does. Pass --no-base to skip them (veto alone, rules alone and the ceiling need no base).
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

NO_BASE = "--no-base" in sys.argv


def directions(H, y, tr):
    """+1 if larger values are more phishing-like on the training split, else -1 (per column)"""
    return np.array([1.0 if np.corrcoef(H[tr, j], y[tr])[0, 1] > 0 else -1.0 for j in range(H.shape[1])])


def lex_score(H, order, sign):
    """a single score that orders pages lexicographically by the columns in `order` (most suspicious = highest)"""
    keys = [sign[j] * H[:, j] for j in order]
    ranks = np.lexsort(keys[::-1])  # last key is primary for np.lexsort
    score = np.empty(len(H))
    sorted_keys = np.stack([k[ranks] for k in keys], 1)
    new_group = np.r_[True, (np.diff(sorted_keys, axis=0) != 0).any(1)]
    score[ranks] = np.cumsum(new_group)  # ties keep the same score
    return score.astype(float)


def rules(name, A, y, tr, veto_cols, feature_names):
    H = A[:, veto_cols]
    sign = directions(H, y, tr)
    cols = [feature_names[j] for j in veto_cols]
    if name.startswith("uci"):
        return {"rule: count of suspicious signals": (H * sign).sum(1)}
    age, rank = cols.index("domain_age"), cols.index("page_rank")
    first = [cols.index("google_index")] if "google_index" in cols else []
    return {"rule: rank first": lex_score(H, first + [rank, age], sign),
            "rule: age first": lex_score(H, first + [age, rank], sign)}


def metrics(flag_te, phish):
    return dict(clean=(flag_te == phish).mean(), fpr=flag_te[~phish].mean(), certified=flag_te[phish].mean())


def ceilings(H, y, tr, te, alpha):
    cells = np.unique(H, axis=0, return_inverse=True)[1].ravel()
    n_cell = cells.max() + 1
    p = np.bincount(cells[te][y[te] == 1], minlength=n_cell) / (y[te] == 1).sum()
    q = np.bincount(cells[te][y[te] == 0], minlength=n_cell) / (y[te] == 0).sum()

    def cut(order):
        order = order[p[order] + q[order] > 0]
        return float(np.interp(alpha, np.r_[0, np.cumsum(q[order])], np.r_[0, np.cumsum(p[order])]))

    n1 = np.bincount(cells[tr][y[tr] == 1], minlength=n_cell)
    n = np.bincount(cells[tr], minlength=n_cell)
    crossfit = cut(np.argsort(-(n1 + 0.5) / (n + 1), kind="stable"))
    insample = cut(np.lexsort((-p, q / np.maximum(p, 1e-12))))
    return crossfit, insample


def feature_names_of(name):
    if name.startswith("uci"):
        from data import load_raw
        return list(load_raw()[0].columns)
    from final_hannousse import DATA
    return [c for c in pd.read_csv(DATA, nrows=1).columns if c not in ("url", "status", "web_traffic")]


rows = []
NAMES = {}
for seed in range(20):
    for name, A, y, tr, bases, veto_cols, groups in datasets(seed):
        if name not in NAMES:
            NAMES[name] = feature_names_of(name)
        run = np.load(f"runs/{name}_{seed}.npz")
        va, te = run["va"], run["te"]
        cal, phish = va[y[va] == 0], y[te] == 1
        leaf = 10 if name.startswith("hannousse") else 3
        key = dict(data=name, seed=seed)
        # one legitimate validation page per registrable domain (Hannousse); UCI rows are their own unit
        rs = np.random.RandomState(500 + seed)
        if name.startswith("hannousse"):
            dom = groups[cal]
            perm = rs.permutation(len(cal))
            _, first = np.unique(dom[perm], return_index=True)
            cal_one = np.sort(cal[perm[first]])
        else:
            cal_one = cal
        # veto alone (forest), same jitter draw order as run_np: gwo, all, veto
        veto, veto_oob = oob_fit(seed, A[tr][:, veto_cols], y[tr], len(tr), n=300, min_samples_leaf=leaf)
        sv = veto.predict_proba(A[:, veto_cols])[:, 1]
        if not np.allclose(sv, run["veto"]):
            print(f"WARNING {name} seed {seed}: veto refit differs from the saved one by {np.abs(sv - run['veto']).max():.4f}", flush=True)
        rv = np.random.RandomState(seed)
        jitter(y, rv); jitter(y, rv)
        uv = jitter(y, rv)
        detectors = {"veto alone (forest)": sv}
        detectors.update(rules(name, A, y, tr, veto_cols, NAMES[name]))
        for alpha in ALPHAS:
            for det, s in detectors.items():
                sj = s + uv
                for calib, c in (("all pages", cal), ("one per domain", cal_one)):
                    if calib == "one per domain" and not name.startswith("hannousse"):
                        continue
                    t = np_threshold(sj[c], alpha, DELTA)
                    rows.append(dict(key, alpha=alpha, model=det, calibration=calib, n_cal=len(c), **metrics(sj[te] > t, phish)))
            cf, ins = ceilings(A[:, veto_cols], y, tr, te, alpha)
            rows.append(dict(key, alpha=alpha, model="ceiling, cross-fitted", calibration="-", certified=cf))
            rows.append(dict(key, alpha=alpha, model="ceiling, in-sample", calibration="-", certified=ins))
        if not NO_BASE:
            Xbal, ybal = SMOTE(random_state=seed).fit_resample(A[tr], y[tr])
            rng = np.random.RandomState(seed)
            jitter(y, rng)  # joint_np: gwo base first, then all
            u = jitter(y, rng)
            clf, oob = oob_fit(seed, Xbal[:, bases["all"]], ybal, len(tr))
            assert np.allclose(clf.predict_proba(A[:, bases["all"]])[:, 1], run["all"]), "base refit differs"
            ref_b = np.sort(oob[y[tr] == 0])
            gb = lambda s: np.searchsorted(ref_b, s) / len(ref_b)
            legit_tr = tr[y[tr] == 0]
            ref_v = np.sort(veto_oob[y[tr] == 0])
            gvs = {"cascade (forest veto)": np.searchsorted(ref_v, sv) / len(ref_v)}
            for det, s in detectors.items():
                if det.startswith("rule"):
                    ref = np.sort(s[legit_tr])  # a rule is not fitted, so its training scores are already out of sample
                    gvs[f"cascade ({det})"] = np.searchsorted(ref, s) / len(ref)
            for alpha in ALPHAS:
                for det, gv in gvs.items():
                    score = np.maximum(gb(run["all"]), gv) + u
                    attacked = np.maximum(gb(run["all_att"]), gv) + u
                    for calib, c in (("all pages", cal), ("one per domain", cal_one)):
                        if calib == "one per domain" and not name.startswith("hannousse"):
                            continue
                        t = np_threshold(score[c], alpha, DELTA)
                        clean, hit = score[te] > t, attacked[te][phish] > t
                        rows.append(dict(key, alpha=alpha, model=det, calibration=calib, n_cal=len(c),
                                         clean=(clean == phish).mean(), fpr=clean[~phish].mean(),
                                         acc_attack=((~clean[~phish]).sum() + hit.sum()) / len(te),
                                         tpr_attack=hit.mean(), certified=((gv + u)[te][phish] > t).mean()))
        print("seed", seed, name, flush=True)
    pd.DataFrame(rows).to_csv("results_r10.csv", index=False)
print("done: results_r10.csv")
