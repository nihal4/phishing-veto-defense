"""
Veto cascade vs a paper-style GWO-RF on Hannousse (data_external/hannousse/, dataset_B).

    phishing = (base_RF >= tb) OR (immutable_RF > tv)

Same ablation and threshold rule as final_experiment.py. Differences:
- 70/15/15 split grouped by domain; web_traffic dropped (Alexa, retired).
- GWO is rerun on each split.
- Veto features: age+rank (deployable) and age+rank+index. Everything else is attacker-mutable.
- Attack: mimicry (all mutable columns copied from one of 300 legitimate training pages), then greedy
  single-column edits to observed values until nothing improves. Not exact: it is an upper bound on the
  base model's help; the veto's share of the catch cannot be attacked.
- "longtail" rows: val/test without legit domains that have >=2 URLs (proxy for the Alexa crawl).

Writes results_hannousse.{csv,txt}.
"""
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold

from final_experiment import CAPS, OFF, clean_floor, evaluate, mean_ci, pick_thresholds, tpr_at_fpr
from gwo import binary_gwo_feature_select

DATA = Path(__file__).resolve().parent.parent / "data_external/hannousse/dataset_B_05_2020.csv"
VETOES = {"age+rank": ["domain_age", "page_rank"], "age+rank+index": ["domain_age", "page_rank", "google_index"]}
SEEDS = range(5)


def attack(clf, A, mutable, donors, values, stop=0.05, keep=False):
    """(mimicry-only, mimicry+greedy) lowest P(phishing) per row; A holds the base model's columns.
    keep=True returns (lowest P, the attacked rows) instead."""
    score = lambda M: clf.predict_proba(M.reshape(-1, A.shape[1]))[:, 1].reshape(M.shape[:-1])
    cur, best = A.copy(), score(A)
    for donor in donors:
        cand = A.copy()
        cand[:, mutable] = donor[mutable]
        p = score(cand)
        better = p < best
        cur[better], best[better] = cand[better], p[better]
    mimic = best.copy()
    edits = [(j, v) for j in mutable for v in values[j]]
    live = np.arange(len(A))
    while len(live) and edits:
        # one edit at a time keeps memory flat
        top, pick = best[live].copy(), np.full(len(live), -1)
        for start in range(0, len(edits), 64):
            chunk = edits[start:start + 64]
            cand = np.repeat(cur[live][None], len(chunk), axis=0)
            for k, (j, v) in enumerate(chunk):
                cand[k, :, j] = v
            p = score(cand)
            better = p.min(0) < top - 1e-9
            pick[better], top[better] = start + p.argmin(0)[better], p.min(0)[better]
        for i, k in zip(live[pick >= 0], pick[pick >= 0]):
            j, v = edits[k]
            cur[i, j] = v
        best[live] = top
        live = live[(pick >= 0) & (top >= stop)]  # below `stop` the row is already evaded
    fixed = [j for j in range(A.shape[1]) if j not in mutable]
    assert (cur[:, fixed] == A[:, fixed]).all(), "attack changed an immutable column"
    return (best, cur) if keep else (mimic, best)


def main():
    d = pd.read_csv(DATA)
    y = (d.status == "phishing").astype(int).values
    # shortcut: last two host labels as the registered domain, as in phase2_check.py
    domain = d.url.map(lambda u: ".".join((urlsplit(u).hostname or u).split(".")[-2:]))
    groups = pd.factorize(domain)[0]
    crawl = (y == 0) & (domain.map(domain[y == 0].value_counts()).fillna(0).values >= 2)
    X = d.drop(columns=["url", "status", "web_traffic"])
    names, X = list(X.columns), X.values.astype(float)
    immutable = set(VETOES["age+rank+index"])
    rows, tpr_rows = [], []
    for seed in SEEDS:
        folds = [te for _, te in StratifiedGroupKFold(20, shuffle=True, random_state=seed).split(X, y, groups)]
        te, va, tr = np.concatenate(folds[:3]), np.concatenate(folds[3:6]), np.concatenate(folds[6:])
        assert not set(groups[tr]) & set(groups[te]) and not set(groups[tr]) & set(groups[va])
        Xbal, ybal = SMOTE(random_state=seed).fit_resample(X[tr], y[tr])
        rng = np.random.RandomState(seed)
        sub = np.concatenate([rng.choice(np.where(ybal == c)[0], 1500, replace=False) for c in (0, 1)])
        mask, _ = binary_gwo_feature_select(Xbal[sub], ybal[sub], seed=seed)
        print(f"seed {seed} GWO kept {mask.sum()}: {[n for n, m in zip(names, mask) if m]}", flush=True)
        donor_rows = X[rng.choice(tr[y[tr] == 0], 300, replace=False)]
        values = [np.unique(np.quantile(X[tr, j], np.linspace(0, 1, 7), method="nearest")) for j in range(len(names))]

        for veto_name, veto_cols in VETOES.items():
            # a veto column that is not in this veto is attacker-mutable
            vi = [names.index(f) for f in veto_cols]
            imm = RandomForestClassifier(300, min_samples_leaf=10, random_state=seed, n_jobs=-1).fit(X[tr][:, vi], y[tr])
            q = imm.predict_proba(X[:, vi])[:, 1]
            floors = {}
            for base, cols in {"gwo": list(np.where(mask)[0]), "all": list(range(len(names)))}.items():
                clf = RandomForestClassifier(200, random_state=seed, n_jobs=-1).fit(Xbal[:, cols], ybal)
                p = clf.predict_proba(X[:, cols])[:, 1]
                mutable = [k for k, j in enumerate(cols) if names[j] not in veto_cols]
                hit = {}
                for part, idx in (("va", va), ("te", te)):
                    mimic, full = np.ones(len(X)), np.ones(len(X))
                    ph = idx[y[idx] == 1]
                    mimic[ph], full[ph] = attack(clf, X[ph][:, cols], mutable, donor_rows[:, cols],
                                                 [values[j] for j in cols])
                    hit[part] = mimic, full
                    print(f"seed {seed} {veto_name} {base} {part}: attacked phishing", flush=True)
                for protocol in ("all", "longtail"):
                    v, t = (idx if protocol == "all" else idx[~crawl[idx]] for idx in (va, te))
                    av, at = hit["va"][1][v][y[v] == 1], hit["te"][1][t][y[t] == 1]
                    am = hit["te"][0][t][y[t] == 1]
                    key = dict(protocol=protocol, veto_set=veto_name, seed=seed)

                    def add(model, cap, tb, tv):
                        r = evaluate(tb, tv, p[t], q[t], at, y[t])
                        r["acc_mimic"] = evaluate(tb, tv, p[t], q[t], am, y[t])["acc_attack"]
                        rows.append(dict(key, model=model, cap=cap, feasible=True, **r))

                    if base == "gwo":
                        floors[protocol] = {cap: clean_floor(p[v], y[v], cap) for cap in CAPS}
                        add("paper (published)", "default", 0.5, OFF)
                    for veto in (False, True):
                        model = f"{base} veto {'on' if veto else 'off'}"
                        for cap in CAPS:
                            picked = pick_thresholds(p[v], q[v], [av], y[v], veto, cap, floors[protocol][cap])
                            if picked:
                                add(model, str(cap), *picked)
                            else:
                                rows.append(dict(key, model=model, cap=str(cap), feasible=False))
                        for fpr in (0.01, 0.02):
                            tpr_rows.append(dict(key, model=model, cap=fpr, **tpr_at_fpr(
                                p[v], q[v], av, y[v], p[t], q[t], at, y[t], veto, fpr)))
        pd.DataFrame(rows).to_csv("results_hannousse.csv", index=False)

    out = []
    metrics = ["clean", "fpr", "tpr", "acc_attack", "acc_mimic", "tpr_attack", "certified"]
    for (protocol, veto_name), part in pd.DataFrame(rows).groupby(["protocol", "veto_set"], sort=False):
        g = part.groupby(["cap", "model"])
        table = g[metrics].agg(mean_ci)
        table["feasible_splits"] = g.feasible.sum()
        acc = part.pivot(index="seed", columns=["model", "cap"], values="acc_attack")
        gains = pd.DataFrame([dict(cap=str(c),
                                   vs_published=mean_ci(acc["all veto on", str(c)] - acc["paper (published)", "default"]),
                                   vs_tuned_gwo=mean_ci(acc["all veto on", str(c)] - acc["gwo veto off", str(c)]))
                              for c in CAPS])
        t = pd.DataFrame(tpr_rows)
        t = t[(t.protocol == protocol) & (t.veto_set == veto_name)]
        out += [f"\n=== {protocol}, veto {veto_name}: mean ± 95% CI over {len(SEEDS)} domain-grouped splits (%)",
                table.to_string(), "\nCascade (all veto on) gain in accuracy under attack, pp",
                gains.to_string(index=False), "\nThreshold picked for clean TPR at the FPR in `cap`",
                t.groupby(["cap", "model"])[["fpr", "tpr", "tpr_attack"]].agg(mean_ci).to_string()]
    text = "\n".join(out)
    print(text)
    Path("results_hannousse.txt").write_text(text + "\n")


if __name__ == "__main__":
    main()
