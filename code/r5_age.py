"""
R5-B trial: first-seen date of each host from Wayback CDX and crt.sh (protocol: EXPERIMENTS.md). Host names only.
    python3 -I r5_age.py fetch wayback|crt [N]   resumable; one cache line per host and service in data_external/r5_age/
    python3 -I r5_age.py report      prints and writes results_r5_age.txt
"""
import ipaddress
import json
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # -I drops the script directory
import numpy as np
import pandas as pd

from final_hannousse import DATA
from hsplit import private_suffixes, public_suffix

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data_external/r5_age/lookups.jsonl"
ASOF, EARLY = datetime(2020, 5, 1), datetime(2019, 11, 1)
SHARED = {"docs.google.com", "sites.google.com", "drive.google.com", "storage.googleapis.com",
          "firebasestorage.googleapis.com", "forms.gle"}
HEAD = {"User-Agent": "research-client/1.0"}


def sample():
    d = pd.read_csv(DATA)
    d["y"] = (d.status == "phishing").astype(int)
    d["host"] = d.url.map(lambda u: (urllib.parse.urlsplit(u).hostname or "").lower().rstrip("."))
    d = d[d.host != ""]
    icann, private = private_suffixes()
    rules = icann | private

    def kind(h):
        try:
            ipaddress.ip_address(h)
            return "ip"
        except ValueError:
            pass
        if h in SHARED:
            return "shared path"
        s = public_suffix(h, rules)
        return "subdomain" if s in private and s != h else "own domain"

    d["kind"] = d.host.map(kind)
    other = d[d.kind != "subdomain"]
    extra = [other[other.y == c].sample(300, random_state=0) for c in (0, 1)]
    return pd.concat([d[d.kind == "subdomain"], *extra])[["host", "y", "kind", "domain_age"]]


def get(url, timeout):
    for attempt in range(2):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=HEAD), timeout=timeout) as r:
                return json.loads(r.read() or b"[]")
        except Exception as e:  # network service: retry, then record the failure as a failure
            last = f"{type(e).__name__} {getattr(e, 'code', '')}".strip()
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(last)


def wayback(host):
    """date (yyyymmdd) of the earliest capture of the host's home page before ASOF (amended protocol)"""
    url = "http://web.archive.org/cdx/search/cdx?output=json&fl=timestamp&limit=1&to=20200501&url=" + urllib.parse.quote(host) + "%2F"
    return [row[0][:8] for row in get(url, 30)[1:]]


def crt(host):
    """sorted start dates (yyyymmdd) of certificates naming the host; crt.sh returns no log date"""
    rows = get("https://crt.sh/?output=json&q=" + urllib.parse.quote(host), 30)
    return sorted({r["not_before"][:10].replace("-", "") for r in rows})  # KeyError = a failure, never "no record"


def cache():
    """host -> {service: [first seen before ASOF, before EARLY], or service_error}; a later success replaces an error"""
    recs = {}
    for line in CACHE.read_text().splitlines() if CACHE.exists() else []:
        r = json.loads(line)
        recs.setdefault(r["host"], {}).update(r)
    return recs


def fetch(name, limit=None):
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    recs = cache()
    hosts = sorted(h for h in set(sample().host) if name not in recs.get(h, {}))
    np.random.RandomState(1).shuffle(hosts)  # so a partial run is a fair sample
    fn = {"wayback": wayback, "crt": crt}[name]
    for i, host in enumerate(hosts[:limit]):
        rec = {"host": host, "queried": time.strftime("%Y-%m-%d")}
        try:
            dates = fn(host)
            rec[name] = [min([x for x in dates if x < cut.strftime("%Y%m%d")], default=None) for cut in (ASOF, EARLY)]
        except Exception as e:
            rec[name + "_error"] = str(e)
        with CACHE.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(i + 1, len(hosts), name, "failed" if name + "_error" in rec else "ok", flush=True)
        time.sleep(1 if name == "wayback" else 3)


def ages(rec, source, k, asof):
    """age in days (0 = no record), NaN = lookup failed"""
    names = ("wayback", "crt") if source == "both" else (source,)
    if any(n not in rec for n in names):
        return np.nan
    first = min([rec[n][k] for n in names if rec[n][k]], default=None)
    return (asof - datetime.strptime(first, "%Y%m%d")).days if first else 0


def gap(d, col, cut, rng):
    """phishing minus legitimate flag rate (age < cut), with a bootstrap over hosts"""
    d = d.dropna(subset=[col])
    g = d.assign(flag=d[col] < cut).groupby(["y", "host"]).flag.agg(["sum", "size"])
    parts = {c: g.loc[c].values for c in (0, 1) if c in g.index.get_level_values(0)}
    if len(parts) < 2:
        return "n/a"
    rate = lambda a: a[:, 0].sum() / a[:, 1].sum()
    boot = [rate(parts[1][rng.randint(0, len(parts[1]), len(parts[1]))]) - rate(parts[0][rng.randint(0, len(parts[0]), len(parts[0]))])
            for _ in range(2000)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return (f"phish {100 * rate(parts[1]):5.1f}  legit {100 * rate(parts[0]):5.1f}  gap {100 * (rate(parts[1]) - rate(parts[0])):5.1f} "
            f"[{100 * lo:.1f}, {100 * hi:.1f}]  n={int(parts[1][:, 1].sum())}/{int(parts[0][:, 1].sum())}")


def report():
    recs = cache()
    s = sample()
    d = s[s.host.isin(recs)].copy()
    out = [f"hosts looked up {len(recs)} of {s.host.nunique()}; pages {len(d)} of {len(s)}"]
    for name in ("wayback", "crt"):
        out.append(f"{name} failures: " + str({c: round(float(d[d.y == c].host.map(lambda h: name not in recs[h]).mean()), 3) for c in (0, 1)}))
    for k, (label, asof) in enumerate((("2020-05-01", ASOF), ("2019-11-01", EARLY))):
        for src in ("both", "wayback", "crt"):
            d[src] = d.host.map(lambda h: ages(recs[h], src, k, asof))
        rng = np.random.RandomState(0)
        sets = [("PSL subdomain", d[d.kind == "subdomain"]), ("blogspot.com", d[d.host.str.endswith(".blogspot.com")]),
                ("not hosted (secondary)", d[d.kind != "subdomain"])]
        out.append(f"\n== as of {label}")
        for title, part in sets:
            for src in ("both", "wayback", "crt"):
                for cut in (30, 90, 365):
                    out.append(f"{title:24s} {src:8s} <{cut:3d}d  {gap(part, src, cut, rng)}")
            if k == 0:
                out.append(f"{title:24s} domain_age <90d  {gap(part.assign(da=part.domain_age.where(part.domain_age >= 0)), 'da', 90, rng)}")
    out.append("\npages by kind and class\n" + pd.crosstab(s.kind, s.y).to_string())
    text = "\n".join(out)
    (ROOT / "code/results_r5_age.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    if sys.argv[1] == "fetch":
        fetch(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else None)
    else:
        report()
