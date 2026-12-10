"""
How much accuracy under attack is left above the hard-signal cascade (UCI)? Evaluated at the cascade's own FPR.
Value combinations of the 5 hard signals are ranked by phishing rate, either learned on train (per split, mean of 5)
or taken from all labels (the limit). The rule is randomised so it spends exactly the FPR on the scored rows.
"""
import numpy as np
import pandas as pd

from data import load_raw, split_data

HARD = ["web_traffic", "page_rank", "google_index", "age_of_domain", "links_pointing_to_page"]


def acc(rank_from, scored, fpr):
    g = scored.groupby(HARD).y.agg(["sum", "count"])
    rate = rank_from.groupby(HARD).y.mean().reindex(g.index).fillna(0.5).values
    phish, legit = g["sum"].values.astype(float), (g["count"] - g["sum"]).values.astype(float)
    o = np.argsort(-rate)
    fp, tp = np.r_[0, legit[o].cumsum()], np.r_[0, phish[o].cumsum()]
    spend = fpr * legit.sum()
    return (legit.sum() - spend + np.interp(spend, fp, tp)) / len(scored)


X, y = load_raw()
frame = lambda A, yy: pd.DataFrame(A, columns=X.columns)[HARD].assign(y=np.asarray(yy))
keep = ~X.assign(_y=y).duplicated().values
for name, Xp, yp, fpr in [("original", X, y, 0.044), ("dedup", X[keep], y[keep], 0.049)]:
    splits = [split_data(Xp.values, yp, s) for s in range(5)]
    learned = np.mean([acc(frame(s[0], s[3]), frame(s[2], s[5]), fpr) for s in splits])
    everything = frame(Xp.values, yp)
    print(f"{name} FPR {fpr}: learned on train {learned * 100:.1f}, all labels {acc(everything, everything, fpr) * 100:.1f}, "
          f"value combinations {everything.groupby(HARD).ngroups}")
