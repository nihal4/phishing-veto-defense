"""R8 additions (EXPERIMENTS.md). Run from code/v2 with HSPLIT=v2."""
from urllib.parse import urlsplit

import numpy as np
import pandas as pd

from final_hannousse import DATA
from hsplit import private_suffixes, public_suffix
from np_threshold import np_threshold
from r3_reanalysis import load
from run_np import DELTA, forest

d = pd.read_csv(DATA)
y = (d.status == "phishing").values
host = d.url.map(lambda u: (urlsplit(u).hostname or u).lower().rstrip("."))
ic, pr = private_suffixes()
rules = ic | pr
hosted = host.map(lambda h: public_suffix(h, rules) in pr and public_suffix(h, rules) != h).values
blog = host.str.endswith(".blogspot.com").values

feats = d.drop(columns=["url", "status"])
sep = []
for c in feats.columns:
    a, b = set(feats[c][blog & y]), set(feats[c][blog & ~y])
    if a and b and not a & b:
        sep.append((c, sorted(a)[:5], sorted(b)[:5]))
print("columns whose blogspot values do not overlap between classes:", sep or "none")
for c in feats.columns:  # near-separating: share of rows whose value appears only in one class
    both = set(feats[c][blog & y]) & set(feats[c][blog & ~y])
    share = 1 - feats[c][blog].isin(both).mean()
    if share > 0.5:
        print(f"  {c}: {share:.0%} of blogspot rows carry a value seen in one class only")

rows = []
for name, cols in (("age+rank", ["domain_age", "page_rank"]),):
    X = d[cols].values.astype(float)
    for label, unit in (("days", None), ("years", 365)):
        A = X.copy()
        if unit:
            A[:, 0] = np.where(A[:, 0] < 0, A[:, 0], np.floor(A[:, 0] / unit))
        for seed in range(20):
            run, yy, cal, te, ph, _, _, _ = load(f"hannousse-{name}", seed)
            tr = np.setdiff1d(np.arange(len(y)), np.r_[run["va"], run["te"]])
            v = forest(seed, n=300, min_samples_leaf=10).fit(A[tr], yy[tr])
            s = v.predict_proba(A)[:, 1] + np.random.RandomState(seed).uniform(0, 1e-9, len(y))
            m = np.zeros(len(y), bool)
            m[te] = True
            for alpha, share in ((0.05, "split half"), (0.05, "whole")):
                t = np_threshold(s[cal], alpha * 0.5, DELTA / 2) if share == "split half" else np_threshold(s[cal], alpha, DELTA)
                f = s > t
                rows.append(dict(age=label, seed=seed, budget=share, certified=f[m & y].mean(), fpr=f[m & ~y].mean(),
                                 hosted_ph=f[m & hosted & y].mean(), hosted_legit=f[m & hosted & ~y].mean() if (m & hosted & ~y).any() else np.nan,
                                 blog_ph=f[m & blog & y].mean() if (m & blog & y).any() else np.nan,
                                 blog_legit=f[m & blog & ~y].mean() if (m & blog & ~y).any() else np.nan))
out = pd.DataFrame(rows)
out.to_csv("results_r8_hosted.csv", index=False)
print((100 * out.groupby(["budget", "age"])[["certified", "fpr", "hosted_ph", "hosted_legit", "blog_ph", "blog_legit"]].mean()).round(1).to_string())
