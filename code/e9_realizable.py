"""
E9: realisability sensitivity (plan, labels and rules: EXPERIMENTS.md, round 2).

    python3 e9_realizable.py [SEED ...]     default: seeds 0-19; writes results_e9.csv
    python3 e9_realizable.py --verify 0      also recomputes the main-protocol attack on the sample and asserts it equals the saved one

The attacker may change only website-editable features: everything that is neither in H nor in R.EXTERNAL. Same attacks as the main
protocol, same models and thresholds (no refit). 200 test phishing pages per seed (the xai.py sample); the main-protocol reference is
the saved attack scores on the same pages. 5%: per-component thresholds (Table 3); 2%: joint calibration (Table 4).
"""
import sys

import numpy as np
import pandas as pd

import final_experiment as fe
from final_hannousse import attack
from np_threshold import np_threshold
from run_np import DELTA, HARD
import r2_common as R

DATA = R.NAMES


def attacked_scores(c, base, sample, blocked):
    """base score of the attacked sample pages when the columns in `blocked` cannot change"""
    b = c.bases[base]
    if c.name.startswith("uci"):
        fe.IMMUTABLE[:] = [c.names[j] for j in blocked]
        vs = {c.names[j]: list(c.values[j]) for j in range(len(c.names))}
        fn = fe.exact_attack if base == "gwo" else fe.greedy_attack
        out = fn(b.clf, c.A[sample][:, b.cols], [c.names[j] for j in b.cols], vs)[max(fe.BUDGETS)]
        fe.IMMUTABLE[:] = HARD
        return out
    mutable = [p for p, j in enumerate(b.cols) if j not in blocked]
    return attack(b.clf, c.A[sample][:, b.cols], mutable, c.donors[:, b.cols], [c.values[j] for j in b.cols])[1]


def main(seeds, verify=False):
    rows = []
    for seed in seeds:
        for name in DATA:
            c = R.ctx(name, seed)
            t5, u5 = R.thresholds(c, 0.05)
            rng = np.random.RandomState(2000 + seed)
            sample = rng.choice(c.phish, min(200, len(c.phish)), replace=False)
            flag5 = (c.run["veto"] + u5["veto"])[sample] > t5["veto"]
            for base in ("gwo", "all"):
                j = R.joint(c, base)
                gv_all = j.gv(c.run["veto"])
                z = lambda s, idx: np.maximum(j.gb(s), gv_all[idx]) + j.u[idx]
                t_z = np_threshold(z(c.run[base], np.arange(len(c.y)))[c.cal], 0.02, DELTA)
                t_s = np_threshold((c.run[base] + j.u)[c.cal], 0.02, DELTA)
                flag2 = z(c.run[base], np.arange(len(c.y)))[sample] > t_z  # not used for certified: veto part below
                cert2 = (gv_all[sample] + j.u[sample]) > t_z
                main_att = c.run[base + "_att"][sample]
                if verify:
                    again = attacked_scores(c, base, sample, c.hard)
                    assert np.allclose(again, main_att), f"{name} {base} seed {seed}: main attack not reproduced"
                regimes = {"main": main_att,
                           "website-only": attacked_scores(c, base, sample, set(c.hard) | set(c.external))}
                for regime, s in regimes.items():
                    rows.append(dict(data=name, seed=seed, base=base, regime=regime, cap="5%",
                                     single=(s + u5[base][sample] > t5[base]).mean(),
                                     cascade=((s + u5[base][sample] > t5[base + "_b"]) | flag5).mean(),
                                     certified=flag5.mean()))
                    rows.append(dict(data=name, seed=seed, base=base, regime=regime, cap="2%",
                                     single=(s + j.u[sample] > t_s).mean(),
                                     cascade=(z(s, sample) > t_z).mean(), certified=cert2.mean()))
        pd.DataFrame(rows).to_csv("results_e9.csv", index=False)
        print("seed", seed, "done", flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    verify = "--verify" in args
    main([int(a) for a in args if a != "--verify"] or range(20), verify)
