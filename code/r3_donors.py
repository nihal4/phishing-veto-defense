"""
R3-5: does the donor source explain the 0.0% attacked recall? Protocol: EXPERIMENTS.md.
    cd code && ../.venv/bin/python r3_donors.py     writes results_r3_donors.{csv,txt}
"""
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE

from final_hannousse import attack
from joint_np import datasets
from np_threshold import jitter, np_threshold
from run_np import ALPHAS, DELTA, RUNS, forest

NAME = "hannousse-age+rank"


def main():
    rows = []
    for seed in range(20):
        _, A, y, tr, bases, veto_cols, _ = next(d for d in datasets(seed) if d[0] == NAME)
        saved, run = np.load(RUNS / f"{NAME}_{seed}.npz"), np.load(RUNS / f"cfr-all-{NAME}_{seed}.npz")
        va, te = saved["va"], saved["te"]
        cal, ph = va[y[va] == 0], te[y[te] == 1]
        cols = bases["all"]
        mutable = [k for k, j in enumerate(cols) if j not in veto_cols]
        values = [np.unique(np.quantile(A[tr, j], np.linspace(0, 1, 7), method="nearest")) for j in range(A.shape[1])]
        Xbal, ybal = SMOTE(random_state=seed).fit_resample(A[tr], y[tr])
        test_legit = np.random.RandomState(2000 + seed).choice(te[y[te] == 0], 300, replace=False)

        legit = np.random.RandomState(1000 + seed).permutation(tr[y[tr] == 0])  # cfr.py's first draw
        rng = np.random.RandomState(seed)  # replay run_np.run_hannousse up to its donor draw
        for c in (0, 1):
            rng.choice(np.where(ybal == c)[0], 1500, replace=False)
        single_donors = rng.choice(tr[y[tr] == 0], 300, replace=False)

        fit = np.sort(tr)  # cfr.py fits on setdiff1d(tr, held), held empty, so rows are sorted before SMOTE
        Xr, yr = SMOTE(random_state=seed).fit_resample(A[fit], y[fit])
        retrained = forest(seed, oob_score=True).fit(np.vstack([Xr[:, cols], run["added"]]),
                                                     np.r_[yr, np.ones(len(run["added"]), yr.dtype)])
        single = forest(seed).fit(Xbal[:, cols], ybal)
        assert np.allclose(retrained.predict_proba(A[:, cols])[:, 1], run["scores"]), "retrained refit differs"
        assert np.allclose(single.predict_proba(A[:, cols])[:, 1], saved["all"]), "single refit differs"

        u = np.random.RandomState(seed)  # run_np's draws: gwo, all
        u_cfr = jitter(y, np.random.RandomState(seed))
        jitter(y, u)
        u_single = jitter(y, u)
        jobs = (("retrained", retrained, run["scores"] + u_cfr, u_cfr, 0.0,
                 {"augmentation": legit[:300], "training": legit[300:600], "test": test_legit}),
                ("single", single, saved["all"] + u_single, u_single, 0.05,
                 {"training": single_donors, "test": test_legit}))
        for model, clf, scores, noise, stop, sources in jobs:
            for source, donors in sources.items():
                if model == "retrained":
                    low = attack(clf, A[ph][:, cols], mutable, A[donors][:, cols], [values[j] for j in cols], stop, keep=True)[0]
                    copy = attack(clf, A[ph][:, cols], mutable, A[donors][:, cols], [[] for _ in cols], stop)[0]
                else:
                    copy, low = attack(clf, A[ph][:, cols], mutable, A[donors][:, cols], [values[j] for j in cols], stop)
                for alpha in ALPHAS:
                    t = np_threshold(scores[cal], alpha, DELTA)
                    rows.append(dict(model=model, source=source, alpha=alpha, seed=seed,
                                     recall_attack=(low + noise[ph] > t).mean(), recall_copy=(copy + noise[ph] > t).mean()))
        d = pd.DataFrame(rows)
        d.to_csv("results_r3_donors.csv", index=False)
        print("seed", seed, d[(d.seed == seed) & (d.alpha == 0.05)][["model", "source", "recall_attack", "recall_copy"]]
              .to_string(index=False), sep="\n", flush=True)
    table = (100 * d.groupby(["model", "source", "alpha"])[["recall_attack", "recall_copy"]].mean()).round(2)
    open("results_r3_donors.txt", "w").write(table.to_string() + "\n")
    print(table.to_string())


if __name__ == "__main__":
    main()
