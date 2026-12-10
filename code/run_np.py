"""
E2 (+E8): single models vs veto cascade with Neyman-Pearson thresholds, both datasets.

    python3 run_np.py run SEED [SEED ...]    fit, attack the test phishing rows, save runs/<data>_<seed>.npz
    python3 run_np.py report                 metrics from every saved run -> results_np.{csv,txt}

Calibration = the validation split's legitimate rows only; no threshold is tuned for accuracy.
Cascade budget is fixed in advance: base gets alpha*BETA, veto alpha*(1-BETA), delta/2 each (union bound).
Intervals: Nadeau-Bengio corrected resampled t.
"""
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from scipy.stats import t as student_t
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold

import final_experiment as fe
from data import feature_value_sets, load_raw, split_data
from final_hannousse import DATA, VETOES, attack
from gwo import binary_gwo_feature_select
from np_threshold import jitter, np_threshold

HARD = ["web_traffic", "page_rank", "google_index", "age_of_domain", "links_pointing_to_page"]
ALPHAS, DELTA, BETA = [0.01, 0.02, 0.05], 0.05, 0.5
RUNS = Path("runs")


def forest(seed, **kw):
    return RandomForestClassifier(kw.pop("n", 200), random_state=seed, n_jobs=-1, **kw)


def save(name, seed, va, te, y, legit_tail, **scores):
    RUNS.mkdir(exist_ok=True)
    np.savez_compressed(RUNS / f"{name}_{seed}.npz", va=va, te=te, y=y, tail=legit_tail, **scores)


def run_uci(seed):
    X, y = load_raw()
    names, vs = list(X.columns), feature_value_sets(X)
    fe.IMMUTABLE[:] = HARD  # in place: the attack functions read this list
    keep = ~X.assign(_y=y).duplicated().values
    for name, rows in (("uci", np.arange(len(y))), ("ucidedup", np.where(keep)[0])):
        tr, va, te, ytr, _, _ = split_data(rows, y[rows], seed)
        A = X.values
        Xbal, ybal = SMOTE(random_state=seed).fit_resample(A[tr], ytr)
        hard = [names.index(f) for f in HARD]
        veto = forest(seed, n=300, min_samples_leaf=3).fit(A[tr][:, hard], ytr)
        scores = {"veto": veto.predict_proba(A[:, hard])[:, 1]}
        for base, cols in (("gwo", [f for f in names if f in fe.GWO7]), ("all", names)):
            c = [names.index(f) for f in cols]
            clf = forest(seed).fit(Xbal[:, c], ybal)
            scores[base] = clf.predict_proba(A[:, c])[:, 1]
            hit = scores[base].copy()
            ph = te[y[te] == 1]
            strike = fe.exact_attack if base == "gwo" else fe.greedy_attack
            hit[ph] = strike(clf, A[ph][:, c], cols, vs)[max(fe.BUDGETS)]
            scores[base + "_att"] = hit
        save(name, seed, va, te, y, np.zeros(len(y), bool), **scores)


def run_hannousse(seed):
    d = pd.read_csv(DATA)
    y = (d.status == "phishing").astype(int).values
    domain = d.url.map(lambda u: ".".join((urlsplit(u).hostname or u).split(".")[-2:]))
    groups = pd.factorize(domain)[0]
    tail = (y == 0) & ~(domain.map(domain[y == 0].value_counts()).fillna(0).values >= 2)
    frame = d.drop(columns=["url", "status", "web_traffic"])
    names, X = list(frame.columns), frame.values.astype(float)
    folds = [te for _, te in StratifiedGroupKFold(20, shuffle=True, random_state=seed).split(X, y, groups)]
    te, va, tr = np.concatenate(folds[:3]), np.concatenate(folds[3:6]), np.concatenate(folds[6:])
    assert not set(groups[tr]) & set(groups[te]) and not set(groups[tr]) & set(groups[va])
    Xbal, ybal = SMOTE(random_state=seed).fit_resample(X[tr], y[tr])
    rng = np.random.RandomState(seed)
    sub = np.concatenate([rng.choice(np.where(ybal == c)[0], 1500, replace=False) for c in (0, 1)])
    mask, _ = binary_gwo_feature_select(Xbal[sub], ybal[sub], seed=seed)
    donors = X[rng.choice(tr[y[tr] == 0], 300, replace=False)]
    values = [np.unique(np.quantile(X[tr, j], np.linspace(0, 1, 7), method="nearest")) for j in range(len(names))]
    for veto_name, veto_cols in VETOES.items():
        vi = [names.index(f) for f in veto_cols]
        veto = forest(seed, n=300, min_samples_leaf=10).fit(X[tr][:, vi], y[tr])
        scores = {"veto": veto.predict_proba(X[:, vi])[:, 1], "gwo_mask": mask}
        for base, cols in (("gwo", list(np.where(mask)[0])), ("all", list(range(len(names))))):
            clf = forest(seed).fit(Xbal[:, cols], ybal)
            scores[base] = clf.predict_proba(X[:, cols])[:, 1]
            hit = scores[base].copy()
            ph = te[y[te] == 1]
            mutable = [k for k, j in enumerate(cols) if names[j] not in veto_cols]
            hit[ph] = attack(clf, X[ph][:, cols], mutable, donors[:, cols], [values[j] for j in cols])[1]
            scores[base + "_att"] = hit
        save(f"hannousse-{veto_name}", seed, va, te, y, tail, **scores)


def evaluate(run, alpha, legit_tail_only, seed):
    y, va, te = run["y"], run["va"], run["te"]
    if legit_tail_only:
        va, te = (i[(y[i] == 1) | run["tail"][i]] for i in (va, te))
    rng = np.random.RandomState(seed)
    cal = va[y[va] == 0]
    phish = y[te] == 1
    u = {k: jitter(y, rng) for k in ("gwo", "all", "veto")}
    s = {k: run[k] + u[k.split("_")[0]] for k in ("gwo", "gwo_att", "all", "all_att", "veto")}

    def metrics(clean, attacked, certified):
        legit_ok = (~clean[~phish]).sum()
        return dict(clean=(clean == phish).mean(), fpr=clean[~phish].mean(), tpr=clean[phish].mean(),
                    acc_attack=(legit_ok + attacked.sum()) / len(te), tpr_attack=attacked.mean(), certified=certified,
                    violated=float(clean[~phish].mean() > alpha))

    out = {"paper default 0.5": metrics(run["gwo"][te] >= 0.5, run["gwo_att"][te][phish] >= 0.5, 0.0)}
    for base in ("gwo", "all"):
        t = np_threshold(s[base][cal], alpha, DELTA)
        out[f"{base}"] = metrics(s[base][te] > t, s[base + "_att"][te][phish] > t, 0.0)
        tb = np_threshold(s[base][cal], alpha * BETA, DELTA / 2)
        tv = np_threshold(s["veto"][cal], alpha * (1 - BETA), DELTA / 2)
        flag = s["veto"][te] > tv
        out[f"{base} + veto"] = metrics((s[base][te] > tb) | flag, (s[base + "_att"][te][phish] > tb) | flag[phish],
                                        flag[phish].mean())
    return out


def mean_ci(x, ratio):
    """Nadeau-Bengio: variance inflated by n_test / n_train for overlapping random splits."""
    x = np.asarray(x, float)
    if len(x) < 2:
        return f"{x.mean() * 100:.1f}"
    half = student_t.ppf(0.975, len(x) - 1) * np.sqrt((1 / len(x) + ratio) * x.var(ddof=1))
    return f"{x.mean() * 100:.1f}±{half * 100:.1f}"


def report():
    rows = []
    for f in sorted(RUNS.glob("*.npz")):
        name, seed = f.stem.rsplit("_", 1)
        run = np.load(f)
        for protocol in (["all", "longtail"] if name.startswith("hannousse") else ["all"]):
            for alpha in ALPHAS:
                for model, m in evaluate(run, alpha, protocol == "longtail", int(seed)).items():
                    rows.append(dict(data=name, protocol=protocol, alpha=alpha, model=model, seed=int(seed), **m))
    d = pd.DataFrame(rows)
    d.to_csv("results_np.csv", index=False)
    metrics = ["clean", "fpr", "tpr", "acc_attack", "tpr_attack", "certified", "violated"]
    g = d.groupby(["data", "protocol", "alpha", "model"])
    table = g[metrics].agg(lambda x: mean_ci(x, 0.15 / 0.70))
    table["seeds"] = g.seed.count()
    Path("results_np.txt").write_text(table.to_string() + "\n")
    print(table.to_string())


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report()
    else:
        for seed in map(int, sys.argv[2:]):
            for fn in (run_uci, run_hannousse):
                start = time.time()
                fn(seed)
                print(f"seed {seed} {fn.__name__}: {time.time() - start:.0f}s", flush=True)
