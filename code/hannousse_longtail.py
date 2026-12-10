"""
Is Hannousse's strong result a collection artifact? Legit rows were largely crawled (up to 12 URLs each) from
Alexa's top-500 domains (the paper: about 4,200 of 5,715 legit rows). Proxy for that crawl: legit domains with
>=MIN rows; the rest is the "long tail". MIN=2 matches the paper's count far better than 5; run with 5 to compare.
Usage: python3 hannousse_longtail.py [MIN]
Thresholds are re-picked so the FPR holds on long-tail legit pages, the traffic an extension actually sees.
"""
import sys
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold

d = pd.read_csv(Path(__file__).resolve().parent.parent / "data_external/hannousse/dataset_B_05_2020.csv")
y = (d.status == "phishing").astype(int).values
domain = d.url.map(lambda u: ".".join((urlsplit(u).hostname or u).split(".")[-2:]))
groups = pd.factorize(domain)[0]
per_domain = domain[y == 0].value_counts()
MIN = int(sys.argv[1]) if len(sys.argv) > 1 else 2
crawl = (y == 0) & (domain.map(per_domain).fillna(0).values >= MIN)
tail = (y == 0) & ~crawl
print(f"crawl proxy: {crawl.sum()} rows on {domain[crawl].nunique()} domains; long tail: {tail.sum()} rows")

print("\nfailure / special codes (share of class, %)")
for col, val in [("google_index", -1), ("google_index", 1), ("page_rank", -1), ("page_rank", 0),
                 ("web_traffic", 0), ("domain_age", -1), ("domain_age", -2)]:
    v = d[col].values == val
    print(f"  {col}=={val}: crawl {v[crawl].mean() * 100:.1f}  tail {v[tail].mean() * 100:.1f}  "
          f"phishing {v[y == 1].mean() * 100:.1f}")

rows = []
for label, cols in {
    "age+traffic+rank+index": ["domain_age", "web_traffic", "page_rank", "google_index"],
    "age+rank+index (no Alexa)": ["domain_age", "page_rank", "google_index"],
    "age+index": ["domain_age", "google_index"],
    "age+rank (deployable)": ["domain_age", "page_rank"],
    "age only": ["domain_age"],
}.items():
    q = np.zeros(len(y))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(d, y, groups):
        rf = RandomForestClassifier(300, min_samples_leaf=10, random_state=0, n_jobs=-1)
        q[te] = rf.fit(d[cols].values[tr], y[tr]).predict_proba(d[cols].values[te])[:, 1]
    r = {"signals": label}
    for f in (0.02, 0.05):
        pct = int(f * 100)
        old = np.quantile(q[y == 0], 1 - f, method="higher")
        new = np.quantile(q[tail], 1 - f, method="higher")
        r[f"tpr@{pct}%"] = 100 * (q[y == 1] > old).mean()
        r[f"tail fpr then@{pct}%"] = 100 * (q[tail] > old).mean()
        r[f"tail-calibrated tpr@{pct}%"] = 100 * (q[y == 1] > new).mean()
    rows.append(r)
print("\n" + pd.DataFrame(rows).set_index("signals").round(1).T.to_string())
