"""
How much does the veto cascade depend on each "immutable" feature? (5% FPR cap, 4-edit attack)

  drop:   remove the feature from the veto, retrain, re-pick thresholds
  tamper: the attacker may also set k immutable features to any real value (on top of the 4 mutable
          edits) while the veto still trusts them. Veto only (base RF ignored): a lower bound.
  curve:  the defender knows which features are fakeable and retrains the veto without them.
          "cheapest first" follows COST_ORDER (a judgment call); "worst case" removes at each step
          whichever feature hurts most. Veto only, so also a lower bound.
"""
from itertools import combinations, product

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier

from data import feature_value_sets, load_raw, split_data
from final_experiment import IMMUTABLE, SEEDS, clean_floor, evaluate, greedy_attack, pick_thresholds


# assumed cheapest to hardest to fake
COST_ORDER = ["dnsrecord", "domain_registration_length", "statistical_report", "age_of_domain",
              "google_index", "links_pointing_to_page", "page_rank", "web_traffic"]
assert sorted(COST_ORDER) == sorted(IMMUTABLE)


def run(X, y, protocol):
    names, vs = list(X.columns), feature_value_sets(X)
    rows = []
    for seed in SEEDS:
        Xtr, Xva, Xte, ytr, yva, yte = split_data(X.values, y, seed)
        Xbal, ybal = SMOTE(random_state=seed).fit_resample(Xtr, ytr)
        base = RandomForestClassifier(200, random_state=seed, n_jobs=-1).fit(Xbal, ybal)
        pv, pt = base.predict_proba(Xva)[:, 1], base.predict_proba(Xte)[:, 1]
        av = greedy_attack(base, Xva[yva == 1], names, vs)[4]
        at = greedy_attack(base, Xte[yte == 1], names, vs)[4]
        # same clean floor as final_experiment
        gwo = [i for i, f in enumerate(names) if f in
               ("url_length", "having_sub_domain", "sslfinal_state", "url_of_anchor",
                "links_in_tags", "web_traffic", "links_pointing_to_page")]
        paper = RandomForestClassifier(200, random_state=seed, n_jobs=-1).fit(Xbal[:, gwo], ybal)
        floor = clean_floor(paper.predict_proba(Xva[:, gwo])[:, 1], yva, 0.05)

        def veto(feats):
            idx = [names.index(f) for f in feats]
            if not feats:
                qv, qt = np.zeros(len(yva)), np.zeros(len(yte))
                return None, idx, pick_thresholds(pv, qv, [av], yva, True, 0.05, floor), qt
            rf = RandomForestClassifier(300, min_samples_leaf=3, random_state=seed, n_jobs=-1).fit(Xtr[:, idx], ytr)
            qv, qt = rf.predict_proba(Xva[:, idx])[:, 1], rf.predict_proba(Xte[:, idx])[:, 1]
            picked = pick_thresholds(pv, qv, [av], yva, True, 0.05, floor)
            return rf, idx, picked, qt

        def add(kind, features, picked, qt):
            r = evaluate(*picked, pt, qt, at, yte) if picked else {}
            rows.append(dict(protocol=protocol, seed=seed, kind=kind, features=features, **r))

        full, idx, picked, qt = veto(IMMUTABLE)
        add("all 8", "-", picked, qt)
        for f in IMMUTABLE:
            _, _, p, q = veto([g for g in IMMUTABLE if g != f])
            add("drop", f, p, q)
        two = ["web_traffic", "links_pointing_to_page"]
        for kind, feats in [("only 2", two), ("only other 6", [f for f in IMMUTABLE if f not in two])]:
            _, _, p, q = veto(feats)
            add(kind, "+".join(feats), p, q)

        def scored(feats):
            """accuracy under attack of a veto restricted to feats, counting the veto only"""
            _, _, p, q = veto(feats)
            if p is None:
                return dict(certified=np.nan, acc_attack=np.nan)
            r = evaluate(*p, pt, q, at, yte)
            n_phish = (yte == 1).sum()
            acc = ((1 - r["fpr"]) * (len(yte) - n_phish) + r["certified"] * n_phish) / len(yte)
            return dict(certified=r["certified"], acc_attack=acc, fpr=r["fpr"], clean=r["clean"])

        for n in range(9):
            left = [f for f in IMMUTABLE if f not in COST_ORDER[:n]]
            rows.append(dict(protocol=protocol, seed=seed, kind="curve cheapest first", features=n, **scored(left)))
        left = list(IMMUTABLE)
        for n in range(9):
            if n:
                options = {f: scored([g for g in left if g != f]) for f in left}
                left.remove(min(options, key=lambda f: np.nan_to_num(options[f]["acc_attack"], nan=1.0)))
            rows.append(dict(protocol=protocol, seed=seed, kind="curve worst case", features=n, **scored(left)))

        # tamper: lowest veto score the attacker can reach per phishing row
        tb, tv = picked
        phish = Xte[yte == 1][:, idx]
        legit_ok = ((pt[yte == 0] < tb) & (qt[yte == 0] <= tv)).sum()
        for k in (1, 2, 3, 8):
            worst = {}
            for cols in combinations(range(len(IMMUTABLE)), k):
                low = full.predict_proba(phish)[:, 1]
                for values in product(*[vs[IMMUTABLE[c]] for c in cols]):
                    cand = phish.copy()
                    cand[:, cols] = values
                    low = np.minimum(low, full.predict_proba(cand)[:, 1])
                worst["+".join(IMMUTABLE[c] for c in cols)] = low
            for label, low in worst.items():
                caught = low > tv
                rows.append(dict(protocol=protocol, seed=seed, kind=f"tamper {k}", features=label,
                                 certified=caught.mean(), acc_attack=(legit_ok + caught.sum()) / len(yte)))
        print(f"{protocol} seed {seed} done", flush=True)
    return rows


def main():
    X, y = load_raw()
    keep = ~X.assign(_y=y).duplicated().values
    d = pd.DataFrame(run(X, y, "original") + run(X[keep], y[keep], "dedup"))
    d.to_csv("results_fragility.csv", index=False)
    m = d.groupby(["protocol", "kind", "features"], sort=False)[["certified", "acc_attack", "fpr", "clean"]].mean() * 100
    for protocol in ["original", "dedup"]:
        t = m.loc[protocol]
        print(f"\n=== {protocol} (mean of {len(SEEDS)} splits, %)")
        kinds = t.index.get_level_values("kind")
        print(t[~kinds.str.startswith(("tamper", "curve"))].round(1).to_string())
        c = d[(d.protocol == protocol) & d.kind.str.startswith("curve")]
        print("\naccuracy under attack when n immutable features are fakeable and removed from the veto")
        print((c.pivot_table(index="kind", columns="features", values="acc_attack") * 100).round(1).to_string())
        print("splits with a feasible threshold:", int(c.acc_attack.notna().groupby([c.kind, c.features]).sum().min()))
        for k in (1, 2, 3, 8):
            worst = t.loc[f"tamper {k}"].sort_values("acc_attack")
            print(f"\nattacker fakes {k} immutable feature(s), 3 most damaging choices:")
            print(worst[["certified", "acc_attack"]].head(3).round(1).to_string())


if __name__ == "__main__":
    main()
