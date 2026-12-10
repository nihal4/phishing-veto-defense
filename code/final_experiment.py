"""
Final Phase-1 experiment: asymmetric veto cascade vs the paper's GWO-RF.

    phishing = (base_RF >= tb) OR (immutable_RF > tv)

2x2 ablation (base GWO-7 / all-30  x  veto off / on), plus the paper RF as published.
Every tuned model gets the same threshold sweep, on validation only.
5 splits, original and deduplicated rows. Attacks: exhaustive (exact) for GWO-7,
batched greedy for all-30, edit budgets 1-6, thresholds fixed from the 4-edit selection.

`python3 final_experiment.py hard`: the cheap-to-fake signals in CHEAP count as attacker-mutable
(left out of the veto, editable in the attack); outputs get a _hard suffix.

Writes results_final.{csv,txt}, results_final_budget.csv, results_final_tpr.csv (about 4 minutes).
"""
import sys
from itertools import product

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from scipy.stats import t as student_t
from sklearn.ensemble import RandomForestClassifier

from data import feature_value_sets, load_raw, split_data

IMMUTABLE = ["web_traffic", "page_rank", "google_index", "dnsrecord", "age_of_domain",
             "domain_registration_length", "statistical_report", "links_pointing_to_page"]
# Pinned to the reported GWO selection; newer library versions make GWO pick a different set.
GWO7 = ["url_length", "having_sub_domain", "sslfinal_state", "url_of_anchor",
        "links_in_tags", "web_traffic", "links_pointing_to_page"]
SEEDS = range(5)
CHEAP = ["dnsrecord", "domain_registration_length", "statistical_report"]
BUDGETS = range(1, 7)
CAPS = [0.01, 0.02, 0.05, 0.08]
OFF = 2.0  # veto threshold no probability can exceed


def greedy_attack(clf, A, cols, vs):
    """{budget: lowest P(phishing) per row}. All non-immutable columns are attacker-mutable."""
    edits = [(j, v) for j, f in enumerate(cols) if f not in IMMUTABLE for v in vs[f]]
    cur, best, out = A.copy(), clf.predict_proba(A)[:, 1], {}
    for budget in BUDGETS:
        cand = np.repeat(cur[None], len(edits), axis=0)
        for k, (j, v) in enumerate(edits):
            cand[k, :, j] = v
        p = clf.predict_proba(cand.reshape(-1, A.shape[1]))[:, 1].reshape(len(edits), len(A))
        for i in np.where(p.min(0) < best)[0]:
            j, v = edits[p[:, i].argmin()]
            cur[i, j] = v
        best = np.minimum(best, p.min(0))
        fixed = [j for j, f in enumerate(cols) if f in IMMUTABLE]
        assert (cur[:, fixed] == A[:, fixed]).all() and ((cur != A).sum(1) <= budget).all()
        out[budget] = best.copy()
    return out


def exact_attack(clf, A, cols, vs):
    """Same output as greedy_attack, but tries every assignment of the mutable columns."""
    mut = [j for j, f in enumerate(cols) if f not in IMMUTABLE]
    out = {b: np.ones(len(A)) for b in BUDGETS}
    for values in product(*[vs[cols[j]] for j in mut]):
        cand = A.copy()
        cand[:, mut] = values
        p = clf.predict_proba(cand)[:, 1]
        n_edits = (cand != A).sum(1)
        for b in BUDGETS:
            out[b] = np.where(n_edits <= b, np.minimum(out[b], p), out[b])
    return out


def evaluate(tb, tv, p, q, attacked, y):
    """p/q: base/immutable scores on clean rows; attacked: base score on the attacked phishing rows."""
    clean = (p >= tb) | (q > tv)
    phish = y == 1
    caught = (attacked >= tb) | (q[phish] > tv)
    legit_ok = (~clean[~phish]).sum()
    return dict(clean=(clean == y).mean(), fpr=clean[~phish].mean(), tpr=clean[phish].mean(),
                acc_attack=(legit_ok + caught.sum()) / len(y), tpr_attack=caught.mean(),
                certified=(q[phish] > tv).mean())


def clean_floor(pv, yv, cap):
    """Paper RF's validation clean accuracy minus 1pp; where the paper RF cannot reach that within the FPR cap,
    its best within the cap minus 1pp."""
    pred = pv[None] >= np.linspace(0.05, 1.01, 97)[:, None]
    ok = pred[:, yv == 0].mean(1) <= cap  # never empty: 1.01 flags nothing
    return min(((pv >= 0.5) == yv).mean(), (pred[ok] == yv).mean(1).max()) - 0.01


def pick_thresholds(pv, qv, avs, yv, veto, cap, floor):
    """Best validation accuracy under attack (mean over the attack arrays in avs) with FPR <= cap
    and clean >= floor; None if no such point."""
    tvs = [OFF, *np.unique(qv.round(3))] if veto else [OFF]
    points = []
    for tb in np.linspace(0.05, 1.01, 97):
        for tv in tvs:
            r = evaluate(tb, tv, pv, qv, avs[0], yv)
            if r["fpr"] <= cap and r["clean"] >= floor:
                score = np.mean([r["acc_attack"]] + [evaluate(tb, tv, pv, qv, a, yv)["acc_attack"] for a in avs[1:]])
                points.append((score, r["clean"], tb, tv))
    return max(points)[2:] if points else None


def tpr_at_fpr(pv, qv, av, yv, pt, qt, at, yt, veto, fpr=0.01):
    """Threshold(s) with the best CLEAN validation TPR at FPR <= fpr, scored on test."""
    tvs = [OFF, *np.unique(qv.round(3))] if veto else [OFF]
    points = [(r["tpr"], -r["fpr"], tb, tv) for tb in np.linspace(0.05, 1.01, 97) for tv in tvs
              for r in [evaluate(tb, tv, pv, qv, av, yv)] if r["fpr"] <= fpr]
    tb, tv = max(points)[2:]
    r = evaluate(tb, tv, pt, qt, at, yt)
    return {k: r[k] for k in ("fpr", "tpr", "tpr_attack")}


def run(X, y, protocol):
    names = list(X.columns)
    vs = feature_value_sets(X)
    imm_idx = [names.index(f) for f in IMMUTABLE]
    bases = {"gwo7": [f for f in names if f in GWO7], "all30": names}  # dataset column order
    rows, budget_rows, tpr_rows = [], [], []
    for seed in SEEDS:
        Xtr, Xva, Xte, ytr, yva, yte = split_data(X.values, y, seed)
        Xbal, ybal = SMOTE(random_state=seed).fit_resample(Xtr, ytr)
        # raw rows: SMOTE would invent fractional values these categorical columns cannot take
        imm = RandomForestClassifier(300, min_samples_leaf=3, random_state=seed, n_jobs=-1)
        imm.fit(Xtr[:, imm_idx], ytr)
        qv, qt = imm.predict_proba(Xva[:, imm_idx])[:, 1], imm.predict_proba(Xte[:, imm_idx])[:, 1]
        floors = None
        for base, cols in bases.items():
            c = [names.index(f) for f in cols]
            clf = RandomForestClassifier(200, random_state=seed, n_jobs=-1).fit(Xbal[:, c], ybal)
            pv, pt = clf.predict_proba(Xva[:, c])[:, 1], clf.predict_proba(Xte[:, c])[:, 1]
            attack = exact_attack if base == "gwo7" else greedy_attack
            av = attack(clf, Xva[yva == 1][:, c], cols, vs)
            at = attack(clf, Xte[yte == 1][:, c], cols, vs)
            if base == "gwo7":
                greedy = greedy_attack(clf, Xte[yte == 1][:, c], cols, vs)
                assert all((at[b] <= greedy[b] + 1e-12).all() for b in BUDGETS), "exact weaker than greedy"
                floors = {cap: clean_floor(pv, yva, cap) for cap in CAPS}
                r = evaluate(0.5, OFF, pt, qt, at[4], yte)
                rows.append(dict(protocol=protocol, seed=seed, model="paper (published)",
                                 cap="default", feasible=True, **r))
                # the published model may move its threshold for this one metric
                tpr_rows.append(dict(protocol=protocol, seed=seed, model="paper RF",
                                     **tpr_at_fpr(pv, qv, av[4], yva, pt, qt, at[4], yte, False)))
                budget_rows += [dict(protocol=protocol, seed=seed, model="paper (published)", budget=b,
                                     acc_attack=evaluate(0.5, OFF, pt, qt, at[b], yte)["acc_attack"])
                                for b in BUDGETS]
            for veto in (False, True):
                model = f"{base} veto {'on' if veto else 'off'}"
                if veto or base == "all30":  # gwo7 veto off is the paper RF row above
                    tpr_rows.append(dict(protocol=protocol, seed=seed, model=model,
                                         **tpr_at_fpr(pv, qv, av[4], yva, pt, qt, at[4], yte, veto)))
                for cap in CAPS:
                    picked = pick_thresholds(pv, qv, [av[4]], yva, veto, cap, floors[cap])
                    if picked is None:
                        rows.append(dict(protocol=protocol, seed=seed, model=model, cap=str(cap),
                                         feasible=False))
                        continue
                    tb, tv = picked
                    r = evaluate(tb, tv, pt, qt, at[4], yte)
                    rows.append(dict(protocol=protocol, seed=seed, model=model, cap=str(cap),
                                     feasible=True, **r))
                    if cap == 0.05:
                        budget_rows += [dict(protocol=protocol, seed=seed, model=model, budget=b,
                                             acc_attack=evaluate(tb, tv, pt, qt, at[b], yte)["acc_attack"])
                                        for b in BUDGETS]
            # second rule for the cascade: thresholds that do well across all budgets, not only 4
            if base == "all30" and (picked := pick_thresholds(pv, qv, list(av.values()), yva, True, 0.05, floors[0.05])):
                for b in BUDGETS:
                    r = evaluate(*picked, pt, qt, at[b], yte)
                    budget_rows.append(dict(protocol=protocol, seed=seed, model="all30 veto on, all-budget rule",
                                            budget=b, acc_attack=r["acc_attack"], clean=r["clean"], fpr=r["fpr"]))
        print(f"{protocol} seed {seed} done", flush=True)
    return rows, budget_rows, tpr_rows


def mean_ci(x):
    """mean +/- 95% t-interval over feasible splits, in percent."""
    x = x.dropna()
    if len(x) < 2:
        return "n/a"
    half = student_t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return f"{x.mean() * 100:.1f}±{half * 100:.1f}"


def report(d, budget, tpr):
    metrics = ["clean", "fpr", "tpr", "acc_attack", "tpr_attack", "certified"]
    out = []
    for protocol, p in d.groupby("protocol", sort=False):
        g = p.groupby(["cap", "model"])
        table = g[metrics].agg(mean_ci)
        table["feasible_splits"] = g.feasible.sum()
        out += [f"\n=== {protocol}: mean ± 95% CI over {len(SEEDS)} splits (%)", table.to_string()]

        # paired per-split gain of the cascade, against both baselines
        acc = p.pivot(index="seed", columns=["model", "cap"], values="acc_attack")
        gains = [dict(cap=str(cap),
                      vs_published=mean_ci(acc["all30 veto on", str(cap)] - acc["paper (published)", "default"]),
                      vs_tuned_gwo7=mean_ci(acc["all30 veto on", str(cap)] - acc["gwo7 veto off", str(cap)]))
                 for cap in CAPS]
        out += ["\nCascade (all30 veto on) gain in accuracy under attack, pp",
                pd.DataFrame(gains).to_string(index=False)]

        t = tpr[tpr.protocol == protocol].groupby("model")[["fpr", "tpr", "tpr_attack"]].agg(mean_ci)
        out += ["\nTPR at 1% FPR (threshold picked for clean TPR on validation)", t.to_string()]

        b = budget[budget.protocol == protocol]
        out += ["\nAccuracy under attack by edit budget (5% FPR cap)",
                b.pivot_table(index="model", columns="budget", values="acc_attack").mul(100).round(1).to_string()]
        alt = b[(b.model == "all30 veto on, all-budget rule") & (b.budget == 4)]
        out += [f"all-budget rule: clean {mean_ci(alt.clean)}, FPR {mean_ci(alt.fpr)} ({len(alt)} feasible splits)"]
    return "\n".join(out)


def main():
    suffix = ""
    if "hard" in sys.argv[1:]:
        suffix = "_hard"
        IMMUTABLE[:] = [f for f in IMMUTABLE if f not in CHEAP]  # in place: every function reads this list
    print("veto features:", IMMUTABLE)
    X, y = load_raw()
    keep = ~X.assign(_y=y).duplicated().values
    rows, budget_rows, tpr_rows = [], [], []
    for protocol, Xp, yp in [("original", X, y), ("dedup", X[keep], y[keep])]:
        r, b, t = run(Xp, yp, protocol)
        rows += r
        budget_rows += b
        tpr_rows += t
    d, budget = pd.DataFrame(rows), pd.DataFrame(budget_rows)
    d.to_csv(f"results_final{suffix}.csv", index=False)
    budget.to_csv(f"results_final_budget{suffix}.csv", index=False)
    tpr = pd.DataFrame(tpr_rows)
    tpr.to_csv(f"results_final_tpr{suffix}.csv", index=False)
    text = report(d, budget, tpr)
    print(text)
    with open(f"results_final{suffix}.txt", "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
