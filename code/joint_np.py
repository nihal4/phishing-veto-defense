"""
Secondary E2/E8 analysis on the saved runs. Needs `run_np.py run` first.
1. Joint NP calibration of the OR rule (one threshold, full alpha and delta). Refits the forests with the same
   seed to get out-of-bag training scores, and asserts they reproduce the saved scores.
2. Null for "test FPR > alpha": re-split the pooled calibration+test legitimate rows, by row and by domain.
Writes results_joint.{csv,txt}.
"""
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from scipy.stats import binomtest
from sklearn.model_selection import StratifiedGroupKFold

import final_experiment as fe
from data import load_raw, split_data
from final_hannousse import DATA, VETOES
from np_threshold import jitter, np_threshold
from run_np import ALPHAS, DELTA, HARD, forest, mean_ci

SEEDS, NULLS = range(20), 200


def oob_fit(seed, X, y, n_real, **kw):
    clf = forest(seed, oob_score=True, **kw).fit(X, y)
    return clf, clf.oob_decision_function_[:n_real, 1]  # SMOTE appends synthetic rows after the real ones


def datasets(seed):
    """yield (name, A, y, train idx, base column sets, veto columns, domain ids)"""
    X, y = load_raw()
    names, A = list(X.columns), X.values
    keep = ~X.assign(_y=y).duplicated().values
    for name, rows in (("uci", np.arange(len(y))), ("ucidedup", np.where(keep)[0])):
        tr = split_data(rows, y[rows], seed)[0]
        bases = {"gwo": [names.index(f) for f in names if f in fe.GWO7], "all": list(range(len(names)))}
        yield name, A, y, tr, bases, [names.index(f) for f in HARD], np.arange(len(y))
    d = pd.read_csv(DATA)
    y = (d.status == "phishing").astype(int).values
    groups = pd.factorize(d.url.map(lambda u: ".".join((urlsplit(u).hostname or u).split(".")[-2:])))[0]
    frame = d.drop(columns=["url", "status", "web_traffic"])
    names, A = list(frame.columns), frame.values.astype(float)
    folds = [te for _, te in StratifiedGroupKFold(20, shuffle=True, random_state=seed).split(A, y, groups)]
    tr = np.concatenate(folds[6:])
    for veto_name, cols in VETOES.items():
        name = f"hannousse-{veto_name}"
        mask = np.load(f"runs/{name}_{seed}.npz")["gwo_mask"]
        bases = {"gwo": list(np.where(mask)[0]), "all": list(range(len(names)))}
        yield name, A, y, tr, bases, [names.index(f) for f in cols], groups


def violation_null(scores, cal, test, groups, alpha, rng):
    """share of random re-splits of the pooled legitimate rows in which test FPR exceeds alpha"""
    pool = np.r_[cal, test]
    unit = np.unique(groups[pool], return_inverse=True)[1]
    share = len(cal) / len(pool)
    bad = []
    for _ in range(NULLS):
        order = rng.permutation(unit.max() + 1)
        rank = np.empty_like(order)
        rank[order] = np.arange(len(order))
        idx = np.argsort(rank[unit], kind="stable")
        c, t = pool[idx[:int(share * len(pool))]], pool[idx[int(share * len(pool)):]]
        bad.append((scores[t] > np_threshold(scores[c], alpha, DELTA)).mean() > alpha)
    return np.mean(bad)


def main():
    rows, nulls = [], []
    for seed in SEEDS:
        for name, A, y, tr, bases, veto_cols, groups in datasets(seed):
            run = np.load(f"runs/{name}_{seed}.npz")
            va, te = run["va"], run["te"]
            kw = dict(n=300, min_samples_leaf=10 if name.startswith("hannousse") else 3)
            veto, veto_oob = oob_fit(seed, A[tr][:, veto_cols], y[tr], len(tr), **kw)
            assert np.allclose(veto.predict_proba(A[:, veto_cols])[:, 1], run["veto"]), "veto refit differs"
            Xbal, ybal = SMOTE(random_state=seed).fit_resample(A[tr], y[tr])
            rng = np.random.RandomState(seed)
            cal, legit_te, phish = va[y[va] == 0], te[y[te] == 0], y[te] == 1
            for base, c in bases.items():
                clf, oob = oob_fit(seed, Xbal[:, c], ybal, len(tr))
                assert np.allclose(clf.predict_proba(A[:, c])[:, 1], run[base]), "base refit differs"
                ref_b, ref_v = np.sort(oob[y[tr] == 0]), np.sort(veto_oob[y[tr] == 0])
                gb = lambda s: np.searchsorted(ref_b, s) / len(ref_b)
                gv = np.searchsorted(ref_v, run["veto"]) / len(ref_v)
                u = jitter(y, rng)
                score, attacked = np.maximum(gb(run[base]), gv) + u, np.maximum(gb(run[base + "_att"]), gv) + u
                single, single_att = run[base] + u, run[base + "_att"] + u
                for alpha in ALPHAS:
                    for model, s, a, certified_from in ((f"{base} + veto (joint)", score, attacked, gv + u),
                                                        (base, single, single_att, None)):
                        t = np_threshold(s[cal], alpha, DELTA)
                        clean, hit = s[te] > t, a[te][phish] > t
                        rows.append(dict(data=name, alpha=alpha, model=model, seed=seed, clean=(clean == phish).mean(),
                                         fpr=clean[~phish].mean(), acc_attack=((~clean[~phish]).sum() + hit.sum()) / len(te),
                                         tpr_attack=hit.mean(),
                                         certified=0.0 if certified_from is None else (certified_from[te][phish] > t).mean(),
                                         violated=clean[~phish].mean() > alpha, n_cal=len(cal)))
                        for unit, g in (("row", np.arange(len(y))), ("domain", groups)):
                            if unit == "domain" and not name.startswith("hannousse"):
                                continue
                            nulls.append(dict(data=name, alpha=alpha, model=model, unit=unit, seed=seed,
                                              p=violation_null(s, cal, legit_te, g, alpha, rng)))
        print("seed", seed, flush=True)
    d, n = pd.DataFrame(rows), pd.DataFrame(nulls)
    d.to_csv("results_joint.csv", index=False)
    g = d.groupby(["data", "alpha", "model"])
    table = g[["clean", "fpr", "acc_attack", "tpr_attack", "certified"]].agg(lambda x: mean_ci(x, 0.15 / 0.70))
    table["n_cal"] = g.n_cal.mean().round()
    table["violated_k_of_20"] = g.violated.sum()
    for unit, part in n.groupby("unit"):
        rate = part.groupby(["data", "alpha", "model"]).p.mean()
        table[f"null_rate_{unit}"] = rate.round(3)
        table[f"p_excess_{unit}"] = [np.nan if pd.isna(rate.get(i)) else round(binomtest(
            int(table.violated_k_of_20[i]), len(SEEDS), rate[i], alternative="greater").pvalue, 3) for i in table.index]
    Path("results_joint.txt").write_text(table.to_string() + "\n")
    print(table.to_string())


if __name__ == "__main__":
    main()
