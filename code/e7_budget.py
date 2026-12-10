"""
E7: edit-budget curves (plan and rules: EXPERIMENTS.md, round 2).

    python3 e7_budget.py [SEED ...]     default: seeds 0-19; writes results_e7.csv

From the ORIGINAL page (no mimicry) apply k greedy single-feature edits over the mutable columns, k = 0..10, recording the
all-features base score after each step. 200 test phishing pages per seed (sampled as in xai.py). Reported: attacked recall of the
single model (NP 5% threshold) and of the cascade (per-component 5%, veto unchanged by the edits), for each k, next to the main
protocol (saved attack scores) on the SAME 200 pages. The no-mimicry greedy search is weaker than the main protocol on Hannousse,
so its k = 10 endpoint is not expected to match Table 3 (stated in advance).
"""
import sys

import numpy as np
import pandas as pd

import r2_common as R

DATA = ["uci", "ucidedup", "hannousse-age+rank"]
K = 10


def greedy_curve(clf, P, mut_pos, cols, values, steps):
    """scores[k] for k = 0..steps, per page; one best single-column edit per step, applied only if it lowers the score"""
    score = lambda M: clf.predict_proba(M.reshape(-1, P.shape[1]))[:, 1].reshape(M.shape[:-1])
    cur, best = P.copy(), clf.predict_proba(P)[:, 1]
    curve = [best.copy()]
    edits = [(p, v) for p in mut_pos for v in values[cols[p]]]
    for _ in range(steps):
        top, pick = best.copy(), np.full(len(P), -1)
        for start in range(0, len(edits), 64):
            chunk = edits[start:start + 64]
            cand = np.repeat(cur[None], len(chunk), axis=0)
            for k, (p, v) in enumerate(chunk):
                cand[k, :, p] = v
            s = score(cand)
            better = s.min(0) < top - 1e-12
            pick[better], top[better] = start + s.argmin(0)[better], s.min(0)[better]
        for i in np.where(pick >= 0)[0]:
            p, v = edits[pick[i]]
            cur[i, p] = v
        best = top
        curve.append(best.copy())
    return np.array(curve)


def main(seeds):
    rows = []
    for seed in seeds:
        for name in DATA:
            c = R.ctx(name, seed)
            t, u = R.thresholds(c, 0.05)
            rng = np.random.RandomState(2000 + seed)  # the sample of xai.py
            sample = rng.choice(c.phish, min(200, len(c.phish)), replace=False)
            b = c.bases["all"]
            mut = [p for p, j in enumerate(b.cols) if j not in c.hard]
            flag_v = (c.run["veto"] + u["veto"])[sample] > t["veto"]
            ref_att = c.run["all_att"][sample] + u["all"][sample]
            curve = greedy_curve(b.clf, c.A[sample][:, b.cols], mut, b.cols, c.values, K) + u["all"][sample][None]
            for k in range(K + 1):
                rows.append(dict(data=name, seed=seed, k=k, single=(curve[k] > t["all"]).mean(),
                                 cascade=((curve[k] > t["all_b"]) | flag_v).mean(), certified=flag_v.mean(),
                                 main_single=(ref_att > t["all"]).mean(), main_cascade=((ref_att > t["all_b"]) | flag_v).mean(),
                                 n=len(sample)))
        pd.DataFrame(rows).to_csv("results_e7.csv", index=False)
        print("seed", seed, "done", flush=True)


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or range(20))
