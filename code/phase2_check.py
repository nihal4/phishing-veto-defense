"""
Is a candidate dataset worth building on? Score ONLY the signals an attacker cannot cheaply fake:
share of phishing caught at 1/2/5% FPR (= the cascade's worst case, whatever the attacker edits).

Out-of-fold random forest, 5 folds grouped by domain so one domain is never in train and test.
UCI is scored by the same function, so compare rows of this output only (not with final_experiment.py,
where the veto shares the FPR budget with the base model).

Data goes in ../data_external/{vrbancic,hannousse}/ ; a missing file is skipped.
"""
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent / "data_external"
FPRS = [0.01, 0.02, 0.05]


def score(X, y, groups, seed=0):
    q = np.zeros(len(y))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, groups):
        assert not set(groups[tr]) & set(groups[te]), "domain in both train and test"
        rf = RandomForestClassifier(300, min_samples_leaf=10, random_state=seed, n_jobs=-1)
        q[te] = rf.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    # shortcut: thresholds come from the scored rows themselves, slightly optimistic; fine for screening
    out = {}
    for f in FPRS:
        t = np.quantile(q[y == 0], 1 - f, method="higher")
        out[f"tpr@{int(f * 100)}%"] = 100 * (q[y == 1] > t).mean()
        out[f"fpr@{int(f * 100)}%"] = 100 * (q[y == 0] > t).mean()  # tied scores can leave it below target
    return out


def report(name, df, y, groups, feature_sets, lookup_col=None):
    print(f"\n=== {name}: {len(y)} rows, {y.mean():.0%} phishing, {len(set(groups))} domain groups")
    subsets = [("all rows", np.ones(len(y), bool))]
    if lookup_col:
        found = (df[lookup_col] >= 0).values
        print(f"{lookup_col} lookup failed: legit {1 - found[y == 0].mean():.0%}, "
              f"phishing {1 - found[y == 1].mean():.0%}")
        subsets.append(("lookup worked", found))
    rows = []
    for label, cols in feature_sets.items():
        for subset, keep in subsets:
            rows.append(dict(signals=label, rows=subset, **score(df[cols].values[keep], y[keep], groups[keep])))
    print(pd.DataFrame(rows).round(1).to_string(index=False))


def uci():
    code = Path(__file__).resolve().parent
    df = pd.read_csv(code / "uci_features.csv")
    y = (pd.read_csv(code / "uci_targets.csv").iloc[:, 0] == -1).astype(int).values
    hard = ["web_traffic", "page_rank", "google_index", "age_of_domain", "links_pointing_to_page"]
    # no URL column: identical feature rows are treated as one domain
    report("UCI", df, y, df.groupby(list(df.columns), sort=False).ngroup().values, {
        "domain age only": ["age_of_domain"],
        "hard (5)": hard,
        "all outside (8)": hard + ["dnsrecord", "domain_registration_length", "statistical_report"],
    })


def vrbancic(path):
    df = pd.read_csv(path)
    infra = ["asn_ip", "time_domain_activation", "time_domain_expiration", "qty_ip_resolved",
             "qty_nameservers", "qty_mx_servers", "ttl_hostname", "domain_spf"]
    # no domain column: same registration dates and network = same domain (TTL and IP count vary per lookup)
    groups = df.groupby(["time_domain_activation", "time_domain_expiration", "asn_ip"], sort=False).ngroup().values
    report("Vrbancic", df, df["phishing"].values, groups, {
        "domain age only": ["time_domain_activation"],
        # network owner (ASN) is cheap to match (big cloud hosts), decided 2026-12-08; kept only for comparison
        "costly (age, index)": ["time_domain_activation", "url_google_index", "domain_google_index"],
        "+ ASN (not trusted)": ["time_domain_activation", "asn_ip", "url_google_index", "domain_google_index"],
        "all outside (incl. cheap)": infra + ["tls_ssl_certificate", "qty_redirects", "url_google_index",
                                             "domain_google_index"],
    }, "time_domain_activation")


def hannousse(path):
    df = pd.read_csv(path)
    # shortcut: last two host labels as the registered domain; merges e.g. all *.co.uk (stricter split)
    groups = pd.factorize(df["url"].map(lambda u: ".".join((urlsplit(u).hostname or u).split(".")[-2:])))[0]
    hard = ["domain_age", "web_traffic", "page_rank", "google_index"]
    report("Hannousse", df, (df["status"] == "phishing").astype(int).values, groups, {
        "hard + costly": hard,
        "without traffic and rank": ["domain_age", "google_index"],
        "all outside (incl. cheap)": hard + ["whois_registered_domain", "domain_registration_length",
                                            "dns_record", "statistical_report"],
    }, "domain_age")


if __name__ == "__main__":
    uci()
    for name, loader in [("vrbancic", vrbancic), ("hannousse", hannousse)]:
        files = sorted((ROOT / name).glob("*.csv"))
        if files:
            loader(files[0])
        else:
            print(f"\n{name}: no CSV in {ROOT / name}, skipped")
