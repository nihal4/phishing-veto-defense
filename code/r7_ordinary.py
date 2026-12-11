"""
R7: sample ordinary hosts from Common Crawl and look up age, rank and first archive date. Protocol: EXPERIMENTS.md.
    python3 -I r7_ordinary.py sample|lookup|rank     files in data_external/r7_ordinary/ (git-ignored)
"""
import gzip
import json
import re
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np

from hsplit import private_suffixes, public_suffix, registrable

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data_external/r7_ordinary"
BASE = "https://data.commoncrawl.org/cc-index/collections/CC-MAIN-2020-16/indexes/"
HEAD = {"User-Agent": "research-client/1.0"}
N = 300


def get(url, rng=None, timeout=60, tries=3):
    h = dict(HEAD, **({"Range": f"bytes={rng[0]}-{rng[1]}"} if rng else {}))
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=timeout) as r:
                return r.read(), r.headers
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise
            last = e
        except Exception as e:
            last = e
        time.sleep(5 * (k + 1))
    raise RuntimeError(f"{type(last).__name__} {getattr(last, 'code', '')}")


def line_at(offset, size):
    """first whole cluster.idx line starting after `offset`"""
    data = get(BASE + "cluster.idx", (offset, min(offset + 4000, size - 1)))[0].decode("utf-8", "replace")
    return data.split("\n")[1 if offset else 0]


def block_hosts(line):
    _, name, off, length = line.split("\t")[:4]
    raw = get(BASE + name, (int(off), int(off) + int(length) - 1))[0]
    hosts = set()
    for row in gzip.decompress(raw).decode("utf-8", "replace").splitlines():
        try:
            url = json.loads(row[row.index("{"):])["url"]
            hosts.add((urllib.parse.urlsplit(url).hostname or "").lower().rstrip("."))
        except (ValueError, KeyError):
            continue
    return sorted(h for h in hosts if "." in h)


def first_offset(key, size):
    """smallest byte offset whose following line sorts >= key (cluster.idx is sorted by SURT)"""
    lo, hi = 0, size - 5000
    while hi - lo > 2000:
        mid = (lo + hi) // 2
        if line_at(mid, size) < key:
            lo = mid
        else:
            hi = mid
    return lo


def sample():
    OUT.mkdir(parents=True, exist_ok=True)
    size = int(get(BASE + "cluster.idx", (0, 1))[1]["Content-Range"].split("/")[1])
    icann, private = private_suffixes()
    rules = icann | private
    lo, hi = first_offset("com,blogspot,", size), first_offset("com,blogspot-", size) + 4000
    hi = max(hi, first_offset("com,blogspou", size))
    print("cluster.idx bytes", size, "blogspot region", lo, hi, flush=True)
    rng = np.random.RandomState(7)
    for kind, (a, b) in (("blogspot", (lo, hi)), ("own domain", (0, size - 5000))):
        path = OUT / f"hosts_{kind.split()[0]}.txt"
        got = path.read_text().split() if path.exists() else []
        draws = 0
        while len(got) < N and draws < 6 * N:
            draws += 1
            offset = int(rng.randint(a, b))
            try:
                hosts = block_hosts(line_at(offset, size))
            except Exception as e:
                print("block failed", e, flush=True)
                continue
            if kind == "blogspot":
                hosts = [h for h in hosts if h.endswith(".blogspot.com") and h != "www.blogspot.com"]
            else:
                hosts = [h for h in hosts if public_suffix(h, rules) not in private and not h.replace(".", "").isdigit()]
            hosts = [h for h in hosts if h not in got]
            if hosts:
                got.append(hosts[rng.randint(len(hosts))])
                path.write_text("\n".join(got) + "\n")
                if len(got) % 25 == 0:
                    print(kind, len(got), "of", N, flush=True)
        print(kind, "done", len(got), flush=True)


def hosts():
    return [(h, "blogspot") for h in (OUT / "hosts_blogspot.txt").read_text().split()] + \
           [(h, "own") for h in (OUT / "hosts_own.txt").read_text().split()]


def rdap_tlds():
    global _RDAP
    if _RDAP is None:
        data = json.loads(get("https://data.iana.org/rdap/dns.json")[0])
        _RDAP = {t for s in data["services"] for t in s[0]}
    return _RDAP


_RDAP = None
DATE = re.compile(r"(\d{4})[-./](\d{2})[-./](\d{2})|(?:(\d{1,2})-|before )([A-Za-z]{3})-(\d{4})")
LABEL = re.compile(r"^\s*(created|creation date|registered on|registered|registration time|registration date|domain registration date|"
                   r"domain name commencement date|\[登録年月日\]|\[接続年月日\])\.*\s*:?\s*(.*)$", re.I)


def parse_whois(text):
    """earliest registration date (yyyy-mm-dd) in a registry's whois answer, or None"""
    found = []
    for line in text.splitlines():
        m = LABEL.match(line)
        d = DATE.search(m.group(2)) if m else None
        if d:
            if d.group(1):
                found.append(f"{d.group(1)}-{d.group(2)}-{d.group(3)}")
            else:
                found.append(datetime.strptime(f"{d.group(4) or 1}-{d.group(5)}-{d.group(6)}", "%d-%b-%Y").strftime("%Y-%m-%d"))
    return min(found) if found else None


def whois(*args):
    return subprocess.run(["whois", *args], capture_output=True, timeout=60).stdout.decode("utf-8", "replace")


def registration(domain):
    """registration date (yyyy-mm-dd) or None when the registry has none; RDAP, else that registry's own whois server.
    The IANA answer is never parsed for dates: its "created" is the country ending's, not the domain's."""
    tld = domain.rsplit(".", 1)[-1]
    if tld in rdap_tlds():
        try:
            data = json.loads(get("https://rdap.org/domain/" + urllib.parse.quote(domain), timeout=30, tries=2)[0])
        except urllib.error.HTTPError:
            return None
        dates = [e["eventDate"][:10] for e in data.get("events", []) if e.get("eventAction") == "registration"]
        return min(dates) if dates else None
    server = re.search(r"^whois:\s*(\S+)", whois("-h", "whois.iana.org", tld), re.M)
    if not server:
        return None
    answer = whois("-h", server.group(1), domain)
    if not answer.strip() or re.search(r"limit exceeded|too many|quota", answer, re.I):
        raise RuntimeError("whois refused or empty")
    return parse_whois(answer)


def first_capture(host):
    url = "http://web.archive.org/cdx/search/cdx?output=json&fl=timestamp&limit=1&to=20200501&url=" + urllib.parse.quote(host) + "%2F"
    rows = json.loads(get(url, timeout=30, tries=2)[0] or b"[]")[1:]
    return rows[0][0][:8] if rows else None


def lookup():
    icann, private = private_suffixes()
    rules = icann | private
    path = OUT / "lookups.jsonl"
    done = {}
    for l in path.read_text().splitlines() if path.exists() else []:
        done.setdefault(json.loads(l)["host"], {}).update(json.loads(l))
    todo = hosts()
    for i, (host, kind) in enumerate(todo):
        have = done.get(host, {})
        rec = {"host": host, "kind": kind, "domain": "blogspot.com" if kind == "blogspot" else registrable(host, rules)}
        for key, fn, arg in (("registered", registration, rec["domain"]), ("archived", first_capture, host)):
            if key in have:
                continue
            try:
                rec[key] = fn(arg)
            except Exception as e:
                rec[key + "_error"] = f"{type(e).__name__} {e}"[:80]
            time.sleep(1)
        with path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        if (i + 1) % 25 == 0:
            print(i + 1, "of", len(todo), flush=True)
    print("lookup done", flush=True)


def rank():
    """needs the key file and the account's allowed address (the user's hotspot)"""
    key = (ROOT / "data_external/openpagerank.key").read_text().strip()
    icann, private = private_suffixes()
    rules = icann | private
    domains = sorted({"blogspot.com" if k == "blogspot" else registrable(h, rules) for h, k in hosts()} | {"wikipedia.org"})
    out = []
    for i in range(0, len(domains), 100):
        body = json.dumps({"domains": domains[i:i + 100], "include_history": True}).encode()
        req = urllib.request.Request("https://openpagerank.keywordseverywhere.com/v1/domains/bulk", data=body,
                                     headers=dict(HEAD, Authorization="Bearer " + key, **{"Content-Type": "application/json"}))
        with urllib.request.urlopen(req, timeout=90) as r:
            out.append(json.loads(r.read()))
        (OUT / "ranks.json").write_text(json.dumps(out))
        print(min(i + 100, len(domains)), "of", len(domains), "ranked", flush=True)


if __name__ == "__main__":
    {"sample": sample, "lookup": lookup, "rank": rank}[sys.argv[1]]()
