"""
E1: random edits as the non-adaptive baseline (plan and rules: EXPERIMENTS.md, round 2).

    python3 e1_random.py [SEED ...]     default: seeds 0-19; writes results_e1.csv

Feature-space PROXY of the paper's test (random subdomains / changed letters on real URLs, which UCI cannot replay).
Every test phishing page gets k random edits of mutable features (not in H). 'any': the new value is drawn from all allowed
values (it may equal the old one; this is the variant of the old proxy that gave -1.7 pp). 'forced': it differs from the old one.
Models: the published GWO-RF at threshold 0.5, and the all-features RF at the NP 5% cap (Table 3 rows).
"""
import sys

import numpy as np
import pandas as pd

import r2_common as R

DATA = ["uci", "ucidedup", "hannousse-age+rank"]
KS = (1, 3, 5)


def random_edit(rows, mut_pos, cols, values, k, forced, rng):
    out = rows.copy()
    for i in range(len(out)):
        for p in rng.choice(mut_pos, size=min(k, len(mut_pos)), replace=False):
            vals = values[cols[p]]
            if forced:
                vals = vals[vals != out[i, p]] if (vals != out[i, p]).any() else vals
            out[i, p] = rng.choice(vals)
    return out


def main(seeds):
    ref = pd.read_csv("results_np.csv")
    ref = ref[(ref.protocol == "all") & (ref.alpha == 0.05)]
    rows = []
    for seed in seeds:
        for name in DATA:
            c = R.ctx(name, seed)
            t, u = R.thresholds(c, 0.05)
            te, y = c.te, c.y
            lab = y[te] == 1
            phish = c.phish
            rng = np.random.RandomState(5000 + seed)
            for model, base, rule in (("published GWO-RF", "gwo", "default"), ("all features, NP 5%", "all", "np")):
                b = c.bases[base]
                decide = (lambda s, idx: s >= 0.5) if rule == "default" else (lambda s, idx: s + u[base][idx] > t[base])
                s_clean = b.clf.predict_proba(c.A[te][:, b.cols])[:, 1]
                pred = decide(s_clean, te)
                legit_ok = (~pred[~lab]).sum()
                clean = (pred == lab).mean()
                # adaptive reference from the saved attack scores, and a check against Table 3
                hit_ad = decide(c.run[base + "_att"][phish], phish)
                acc_ad = (legit_ok + hit_ad.sum()) / len(te)
                key = {"gwo": "paper default 0.5" if rule == "default" else "gwo", "all": "all"}[base]
                want = ref[(ref.data == name) & (ref.model == key) & (ref.seed == seed)].acc_attack.iloc[0]
                assert abs(acc_ad - want) < 1e-9, f"{name} {model} seed {seed}: adaptive accuracy {acc_ad} != Table 3 {want}"
                mut = [p for p, j in enumerate(b.cols) if j not in c.hard]
                P = c.A[phish][:, b.cols]
                for forced in (False, True):
                    for k in KS:
                        if forced and k != 1:
                            continue
                        Q = random_edit(P, mut, b.cols, c.values, k, forced, rng)
                        hit = decide(b.clf.predict_proba(Q)[:, 1], phish)
                        acc = (legit_ok + hit.sum()) / len(te)
                        rows.append(dict(data=name, model=model, variant="forced" if forced else "any", k=k, seed=seed,
                                         clean=clean, acc_random=acc, drop_random=clean - acc, recall_random=hit.mean(),
                                         acc_adaptive=acc_ad, drop_adaptive=clean - acc_ad, recall_adaptive=hit_ad.mean()))
        pd.DataFrame(rows).to_csv("results_e1.csv", index=False)
        print("seed", seed, "done", flush=True)


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or range(20))
