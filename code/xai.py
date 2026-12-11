"""
E5: do clean-data SHAP explanations overstate what survives an attack? Pre-registration in EXPERIMENTS.md.
Needs run_np.py's runs/ and cfr.py's retrained models.

    python3 xai.py run SEED [SEED ...]     saves runs/xai_<seed>.csv
    python3 xai.py report                  results_xai.{csv,txt}
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from scipy.stats import spearmanr
from scipy.stats import t as student_t

from final_hannousse import attack
from joint_np import datasets
from np_threshold import jitter, np_threshold
from run_np import DELTA, forest, mean_ci

ROWS, BACKGROUND, TOP, DRAWS, ALPHA, RUNS = 200, 50, 5, 20, 0.05, Path("runs")
USE = {"uci", "ucidedup", "hannousse-age+rank"}


def explain(clf, background, X):
    """(base value, SHAP of P(phishing)) per row; checks that they add up to the model output."""
    ex = shap.TreeExplainer(clf, background, feature_perturbation="interventional")
    phi = ex.shap_values(X, check_additivity=False)[..., 1]
    base = ex.expected_value[1]
    err = np.abs(base + phi.sum(1) - clf.predict_proba(X)[:, 1])
    # a float32 split tie flips one of the 200 trees on a row = 0.005 (median error is 4e-9); more than two trees' votes is a real bug (third relaxation, EXPERIMENTS.md)
    assert err.max() < 0.0125, f"SHAP does not add up: max err {err.max():.4f}, {(err > 1e-3).sum()}/{len(err)} rows over 1e-3"
    if err.max() > 1e-3:
        print(f"  note: SHAP additivity max err {err.max():.4f} on {(err > 1e-3).sum()}/{len(err)} rows", flush=True)
    return base, phi


def faithfulness(clf, X, phi, donors, rng):
    """comprehensiveness and sufficiency of the TOP features by |SHAP|, and of TOP random ones"""
    n, d = X.shape
    p = clf.predict_proba(X)[:, 1]
    out = {}
    for label, order in (("top", np.argsort(-np.abs(phi), 1)[:, :TOP]), ("random", np.argsort(rng.rand(n, d), 1)[:, :TOP])):
        chosen = np.zeros((n, d), bool)
        np.put_along_axis(chosen, order, True, 1)
        fill = donors[rng.randint(len(donors), size=(DRAWS, n))]
        removed = np.where(chosen, fill, X).reshape(-1, d)
        kept = np.where(chosen, X, fill).reshape(-1, d)
        out[f"comprehensiveness_{label}"] = (p - clf.predict_proba(removed)[:, 1].reshape(DRAWS, n).mean(0)).mean()
        out[f"sufficiency_{label}"] = (p - clf.predict_proba(kept)[:, 1].reshape(DRAWS, n).mean(0)).mean()
    return out


def run(seed):
    rows = []
    for name, A, y, tr, bases, veto_cols, _ in datasets(seed):
        if name not in USE:
            continue
        saved = np.load(RUNS / f"{name}_{seed}.npz")
        retrained = np.load(RUNS / f"cfr-all-{name}_{seed}.npz")
        va, te = saved["va"], saved["te"]
        cal = va[y[va] == 0]
        rng = np.random.RandomState(2000 + seed)
        phish = te[y[te] == 1]
        sample = rng.choice(phish, min(ROWS, len(phish)), replace=False)
        legit = tr[y[tr] == 0]
        backgrounds = {"train": rng.choice(tr, BACKGROUND, replace=False), "legit": rng.choice(legit, BACKGROUND, replace=False)}
        donors = rng.choice(legit, 300, replace=False)
        values = [np.unique(A[:, j]) if name.startswith("uci") else
                  np.unique(np.quantile(A[tr, j], np.linspace(0, 1, 7), method="nearest")) for j in range(A.shape[1])]
        Xbal, ybal = SMOTE(random_state=seed).fit_resample(A[tr], y[tr])
        models = {"gwo": bases["gwo"], "all": bases["all"], "retrained": bases["all"]}
        for model, cols in models.items():
            if model == "retrained":
                fit = np.sort(tr)  # cfr.py balances the rows in index order
                Rbal, rbal = SMOTE(random_state=seed).fit_resample(A[fit], y[fit])
                X = np.vstack([Rbal[:, cols], retrained["added"]])
                labels = np.r_[rbal, np.ones(len(retrained["added"]), rbal.dtype)]
                scores, attacked = retrained["scores"], retrained["att"]
            else:
                X, labels = Xbal[:, cols], ybal
                scores, attacked = saved[model], saved[model + "_att"]
            clf = forest(seed).fit(X, labels)
            assert np.allclose(clf.predict_proba(A[:, cols])[:, 1], scores), f"{model} refit differs"
            u = jitter(y, np.random.RandomState(seed))
            thr = np_threshold((scores + u)[cal], ALPHA, DELTA)
            hard = [k for k, j in enumerate(cols) if j in veto_cols]
            mutable = [k for k in range(len(cols)) if k not in hard]
            S = A[sample][:, cols]
            struck = attack(clf, S, mutable, A[donors][:, cols], [values[j] for j in cols], 0.05, keep=True)[1]
            for bg, idx in backgrounds.items():
                base, phi = explain(clf, A[idx][:, cols], S)
                _, phi_attacked = explain(clf, A[idx][:, cols], struck)
                top = lambda m: [set(r) for r in np.argsort(-np.abs(m), 1)[:, :TOP]]
                rows.append(dict(
                    data=name, model=model, background=bg, seed=seed, threshold=thr, hard_in_model=len(hard),
                    explained=((base + phi[:, hard].sum(1) + u[sample]) > thr).mean(),
                    actual=((attacked + u)[sample] > thr).mean(),
                    base_value=base, base_alone=float(base > thr),
                    hard_share=(np.abs(phi[:, hard]).sum(1) / np.abs(phi).sum(1).clip(1e-12)).mean(),
                    spearman=np.nanmean([spearmanr(a, b).statistic for a, b in zip(phi, phi_attacked)]),
                    jaccard=np.mean([len(a & b) / len(a | b) for a, b in zip(top(phi), top(phi_attacked))]),
                    **faithfulness(clf, S, phi, A[donors][:, cols], rng)))
        # control: every veto input is immutable, so its SHAP must reproduce which rows are certified
        veto = forest(seed, n=300, min_samples_leaf=10 if name.startswith("hannousse") else 3).fit(A[tr][:, veto_cols], y[tr])
        assert np.allclose(veto.predict_proba(A[:, veto_cols])[:, 1], saved["veto"]), "veto refit differs"
        u = jitter(y, np.random.RandomState(seed))
        thr = np_threshold((saved["veto"] + u)[cal], ALPHA, DELTA)
        for bg, idx in backgrounds.items():
            base, phi = explain(veto, A[idx][:, veto_cols], A[sample][:, veto_cols])
            rows.append(dict(data=name, model="veto", background=bg, seed=seed, threshold=thr, hard_in_model=len(veto_cols),
                             explained=((base + phi.sum(1) + u[sample]) > thr).mean(), actual=((saved["veto"] + u)[sample] > thr).mean(),
                             base_value=base, base_alone=float(base > thr), hard_share=1.0))
        print(f"seed {seed} {name} done", flush=True)
    pd.DataFrame(rows).to_csv(RUNS / f"xai_{seed}.csv", index=False)


def report():
    d = pd.concat([pd.read_csv(f) for f in sorted(RUNS.glob("xai_*.csv"))])
    d["gap"] = d.explained - d.actual
    d.to_csv("results_xai.csv", index=False)
    ratio = 0.15 / 0.70
    g = d.groupby(["data", "model", "background"])
    cols = ["explained", "actual", "gap", "base_value", "threshold", "base_alone", "hard_share", "spearman", "jaccard", "comprehensiveness_top",
            "comprehensiveness_random", "sufficiency_top", "sufficiency_random"]
    table = g[cols].agg(lambda x: mean_ci(x, ratio))
    table["seeds"] = g.seed.count()
    p = d.query("data == 'hannousse-age+rank' and model == 'gwo' and background == 'train'").gap.values
    line = "\nH3 as registered (CONFOUNDED by the SHAP base value, not counted as support): "
    if len(p) > 1:
        t = (p.mean() - 0.10) / np.sqrt((1 / len(p) + ratio) * p.var(ddof=1))
        line += f"gap {p.mean() * 100:.1f}pp, p={student_t.sf(t, len(p) - 1):.4f} for H0: gap <= 10pp"
    text = table.T.to_string() + line
    Path("results_xai.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report()
    else:
        for seed in map(int, sys.argv[2:]):
            start = time.time()
            run(seed)
            print(f"seed {seed}: {time.time() - start:.0f}s", flush=True)
