"""
R3-6: certified recall when the attacker can raise domain age and page rank by a bounded amount. Protocol: EXPERIMENTS.md.
    python3 cost_curve.py [SEED ...]     default 0-19; writes results_cost.csv. Needs runs/ from run_np.py.
"""
import sys

import numpy as np
import pandas as pd

import r2_common as R
from np_threshold import jitter, np_threshold
from run_np import ALPHAS, DELTA, forest

YEARS, RANKS = [0, 0.5, 1, 2, 5, 10], [0, 1, 2, 3]
NAME = "hannousse-age+rank"


def lowest(veto, x, grid_age, grid_rank, days, pts):
    """lowest veto score of each row of x = (age, rank) when age may rise by `days` and rank by `pts`"""
    out = np.empty(len(x))
    for i, (age, rank) in enumerate(x):
        ages = [age] if age < 0 else np.r_[age, grid_age[(grid_age > age) & (grid_age <= age + days)], age + days]
        ranks = np.r_[rank, grid_rank[(grid_rank > rank) & (grid_rank <= rank + pts)], min(rank + pts, grid_rank[-1])]
        box = np.array([(a, r) for a in ages for r in ranks])
        out[i] = veto.predict_proba(box)[:, 1].min()
    return out


def main(seeds):
    rows = []
    for seed in seeds:
        c = R.ctx(NAME, seed)
        veto = forest(seed, **c.kw_veto).fit(c.A[c.tr][:, c.hard], c.ytr)
        veto.n_jobs = 1  # many tiny predict calls
        j = R.joint(c)
        cal = np.maximum(j.gb(c.run["all"]), j.gv(c.run["veto"])) + j.u
        assert [c.names[k] for k in c.hard] == ["domain_age", "page_rank"]
        hard = c.A[:, c.hard]
        grid_age, grid_rank = (np.unique(hard[:, k]) for k in (0, 1))
        pts, back = np.unique(hard[c.phish], axis=0, return_inverse=True)
        joint = pd.read_csv("results_joint.csv").query("data == @NAME and seed == @seed and model == 'all + veto (joint)'")
        intact = dict(zip(joint.alpha, joint.certified))
        for years in YEARS:
            for r in RANKS:
                low = lowest(veto, pts, grid_age, grid_rank, years * 365.25, r)[back.ravel()]
                z = j.gv(low) + j.u[c.phish]
                if years == 0 and r == 0:
                    assert np.allclose(low, c.run["veto"][c.phish]), "zero budget differs from the intact veto"
                for alpha in ALPHAS:
                    got = (z > np_threshold(cal[c.cal], alpha, DELTA)).mean()
                    if years == 0 and r == 0:
                        # joint_np draws its jitter after other uses of the same rng, so ties can break differently:
                        # its value must lie within the range over 200 tie-break draws
                        both = np.maximum(j.gb(c.run["all"]), j.gv(c.run["veto"]))
                        draws = []
                        for k in range(200):
                            u = jitter(c.y, np.random.RandomState(k))
                            draws.append((j.gv(low)[...] + u[c.phish] > np_threshold((both + u)[c.cal], alpha, DELTA)).mean())
                        assert min(draws) - 1e-9 <= intact[alpha] <= max(draws) + 1e-9, (alpha, intact[alpha], min(draws), max(draws))
                        if alpha == 0.05:  # where the certified pages sit, to read what one point of rank means
                            hit = z > np_threshold(cal[c.cal], alpha, DELTA)
                            print("rank of pages certified at zero budget:",
                                  pd.Series(hard[c.phish][hit, 1]).value_counts().sort_index().to_dict(), flush=True)
                    rows.append(dict(seed=seed, alpha=alpha, years=years, rank=r, certified=got))
        pd.DataFrame(rows).to_csv("results_cost.csv", index=False)
        print("seed", seed, "done", flush=True)
    d = pd.DataFrame(rows)
    print((100 * d[d.alpha == 0.05].groupby(["years", "rank"]).certified.mean()).round(1).unstack().to_string())


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or range(20))
