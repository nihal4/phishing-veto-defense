"""Certified recall of the cascade with and without the tie-break jitter (worst case u = 0), joint rule, 5% cap.
Run from code/v3 with HSPLIT=v2 HAGE=years. Writes results_jitter.csv."""
import numpy as np
import pandas as pd

import r2_common as R
from np_threshold import np_threshold
from run_np import DELTA

rows = []
for name in ("uci", "ucidedup", "hannousse-age+rank", "hannousse-age+rank+index"):
    for seed in range(20):
        c = R.ctx(name, seed)
        j = R.joint(c)
        t = np_threshold((np.maximum(j.gb(c.run["all"]), j.gv(c.run["veto"])) + j.u)[c.cal], 0.05, DELTA)
        v = j.gv(c.run["veto"])[c.phish]
        rows.append(dict(data=name, seed=seed, certified=((v + j.u[c.phish]) > t).mean(), no_jitter=(v > t).mean()))
d = pd.DataFrame(rows)
assert (d.no_jitter <= d.certified).all()  # u >= 0, so dropping it can only lose detections
d.to_csv("results_jitter.csv", index=False)
print((100 * d.groupby("data")[["certified", "no_jitter"]].mean()).round(2))
