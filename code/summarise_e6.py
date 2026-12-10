"""Merge the two E6 workers and evaluate the rules fixed in EXPERIMENTS.md (round 2). Writes results_e6.csv."""
import numpy as np
import pandas as pd

d = pd.concat([pd.read_csv("results_e6_a.csv"), pd.read_csv("results_e6_b.csv")], ignore_index=True)
d.to_csv("results_e6.csv", index=False)
print(len(d), "rows;", d.seed.nunique(), "seeds;", d.groupby("data").seed.nunique().to_dict())
d["gap_sub"] = d.tamper_upper_sub - d.tamper_lower_sub
print("\nBRACKET CHECK (heuristic upper minus exact lower, on the 40-page subsample, in pp):")
print((d.groupby(["data", "cap"]).gap_sub.agg(["mean", "max"]) * 100).round(2).to_string())
# estimated upper end on all 200 pages: exact lower plus the gap seen on the subsample
d["tamper_upper_est"] = d.tamper_lower + d.gap_sub.clip(lower=0)

pd.set_option("display.width", 220)
cols = ["tamper_lower", "tamper_upper_est", "drop_certified", "drop_upper", "single_F_mutable", "f0_certified"]
per_seed = d.groupby(["data", "cap", "seed", "size"])[cols].agg(["mean", "min"])
print("\nBY |F|  (mean over seeds of the per-seed MEAN over subsets of that size), percent:")
m = d.groupby(["data", "cap", "seed", "size"])[cols].mean().groupby(["data", "cap", "size"]).mean() * 100
print(m.round(1).to_string())
print("\nBY |F|  WORST subset (per-seed minimum, then mean over seeds), percent:")
w = d.groupby(["data", "cap", "seed", "size"])[cols].min().groupby(["data", "cap", "size"]).mean() * 100
print(w[["tamper_lower", "drop_certified", "drop_upper"]].round(1).to_string())

print("\nRULE 1 (singletons): does any singleton keep more than half of the F-empty certified recall under tampering?")
s = d[d["size"] == 1].groupby(["data", "cap", "F"])[["tamper_lower", "f0_certified"]].mean() * 100
s["share_kept"] = s.tamper_lower / s.f0_certified
print(s.round(1).to_string())
print("  singletons with share_kept > 0.5:", int((s.share_kept > 0.5).sum()), "of", len(s))

print("\nRULE 2: tamper upper end BELOW the drop arm's at the same F (mean over seeds), count of cells:")
c = d.groupby(["data", "cap", "F"])[["tamper_upper_est", "drop_upper"]].mean() * 100
c["tamper_below_drop"] = c.tamper_upper_est < c.drop_upper - 1e-9
print(c.groupby(["data", "cap"]).tamper_below_drop.agg(["sum", "count"]).to_string())
