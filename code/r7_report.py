"""R7 analysis (EXPERIMENTS.md): veto flags on ordinary sites. Run from code/v2 with HSPLIT=v2."""
import json
from datetime import date
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

import hsplit
import r2_common as R
from final_hannousse import DATA
from hsplit import private_suffixes, registrable
from np_threshold import jitter, np_threshold
from r7_ordinary import OUT, hosts
from run_np import DELTA, forest

ASOF = date(2020, 5, 1)
look = {}
for line in (OUT / "lookups.jsonl").read_text().splitlines():
    r = json.loads(line)
    look.setdefault(r["host"], {}).update(r)
at = {x["domain"]: next((h["open_page_rank"] for h in x.get("history") or [] if h["date"] == "2020-05-01"), None)
      for page in json.load(open(OUT / "ranks.json")) for x in page["results"]}
icann, private = private_suffixes()
rules = icann | private
d = pd.read_csv(DATA)
dom = d.url.map(lambda u: registrable((urlsplit(u).hostname or "").lower().rstrip("."), rules))
rows = []
for host, kind in hosts():
    rec = look[host]
    reg = rec.get("registered")
    days = (ASOF - date.fromisoformat(reg)).days if reg and reg <= ASOF.isoformat() else -1
    first = rec.get("archived")
    seen = (ASOF - date(int(first[:4]), int(first[4:6]), int(first[6:8]))).days if first else 0
    rank = at.get(rec["domain"])
    rows.append(dict(host=host, kind=kind, days=days, rank=rank or 0.0, seen=seen))
s = pd.DataFrame(rows)
y = (d.status == "phishing").astype(int).values
out = []
# the service is on another scale: map its value to the Hannousse integer rank with the sample from r7_map.py
mp = json.load(open(OUT / "ranks_map.json"))
val = {x["domain"]: next((h["open_page_rank"] for h in x.get("history") or [] if h["date"] == "2020-05-01"), None)
       for page in mp["pages"] for x in page["results"]}
new, old = np.array([(val[k], v) for k, v in mp["picked"].items() if val.get(k) is not None]).T
iso = IsotonicRegression(out_of_bounds="clip").fit(new, old)
near = np.array([old[np.argsort(np.abs(new - v), kind="stable")[:25]] for v in s["rank"]])  # 25 nearest on the service scale
for rounding in ("isotonic", "neighbour draw"):
    for age in ("days", "years"):
        coarse = lambda a: np.where(a < 0, a, np.floor(a / 365)) if age == "years" else a
        X = np.c_[coarse(d.domain_age.values.astype(float)), d.page_rank.values]
        Z = np.c_[coarse(s.days.values.astype(float)), np.zeros(len(s))]
        for seed in range(20):
            rk = np.round(iso.predict(s["rank"])) if rounding == "isotonic" else \
                near[np.arange(len(s)), np.random.RandomState(900 + seed).randint(0, 25, len(s))]
            Z[:, 1] = rk
            run = np.load(f"runs/hannousse-age+rank_{seed}.npz")
            va, te = run["va"], run["te"]
            tr = np.setdiff1d(np.arange(len(y)), np.r_[va, te])
            v = forest(seed, n=300, min_samples_leaf=10).fit(X[tr], y[tr])
            u = np.random.RandomState(seed)
            sc, so = v.predict_proba(X)[:, 1], v.predict_proba(Z)[:, 1]
            sc, so = sc + jitter(sc, u), so + jitter(so, u)
            cal = va[y[va] == 0]
            for alpha in (0.01, 0.02, 0.025, 0.05):
                f = so > np_threshold(sc[cal], alpha, DELTA)
                for group, m in (("blogspot", s.kind == "blogspot"), ("other sites", s.kind == "own"),
                                 ("other, rank 0", (s.kind == "own") & (rk < 1)), ("other, rank 1-3", (s.kind == "own") & (rk >= 1) & (rk <= 3)),
                                 ("other, rank >=4", (s.kind == "own") & (rk >= 4)), ("other, age unknown", (s.kind == "own") & (s.days < 0))):
                    rows_m = m.values
                    out.append(dict(rounding=rounding, age=age, alpha=alpha, group=group, n=int(rows_m.sum()), seed=seed,
                                    flagged=f[rows_m].mean() if rows_m.any() else np.nan,
                                    hannousse_legit=(sc[te][y[te] == 0] > np_threshold(sc[cal], alpha, DELTA)).mean()))
# the cascade's own threshold t_z on the veto side (the base model cannot be scored: its page features were not collected), so
# the ordinary-site rate is a lower bound for the cascade. Coding of age = that of the run directory (HAGE).
for rounding in ("isotonic", "neighbour draw"):
    age_run = np.where(s.days.values < 0, s.days.values, np.floor(s.days.values / 365)) if hsplit.YEARS else s.days.values.astype(float)
    for seed in range(20):
        c = R.ctx("hannousse-age+rank", seed)
        j = R.joint(c)
        rk = np.round(iso.predict(s["rank"])) if rounding == "isotonic" else \
            near[np.arange(len(s)), np.random.RandomState(900 + seed).randint(0, 25, len(s))]
        gv_o = j.gv(c.veto.predict_proba(np.c_[age_run, rk])[:, 1])
        gv_d = j.gv(c.run["veto"])
        z = np.maximum(j.gb(c.run["all"]), gv_d) + j.u
        side = gv_o + np.random.RandomState(700 + seed).uniform(0, 1e-9, len(s))
        for alpha in (0.01, 0.02, 0.05):
            t = np_threshold(z[c.cal], alpha, DELTA)
            for group, m in (("blogspot", s.kind == "blogspot"), ("other sites", s.kind == "own"),
                             ("other, rank 0", (s.kind == "own") & (rk < 1)), ("other, rank 1-3", (s.kind == "own") & (rk >= 1) & (rk <= 3)),
                             ("other, rank >=4", (s.kind == "own") & (rk >= 4)), ("other, age unknown", (s.kind == "own") & (s.days < 0))):
                out.append(dict(rounding=rounding, age="run", model="cascade", alpha=alpha, group=group, n=int(m.sum()), seed=seed,
                                flagged=(side[m.values] > t).mean() if m.any() else np.nan,
                                hannousse_legit=((gv_d + j.u)[c.legit] > t).mean(), cascade_fpr=(z[c.legit] > t).mean()))
joint = pd.read_csv("results_joint.csv").query("data == 'hannousse-age+rank' and alpha == 0.05 and model == 'all + veto (joint)'")
mine = pd.DataFrame(out).query("model == 'cascade' and alpha == 0.05 and rounding == 'isotonic' and group == 'blogspot'")
assert abs(mine.cascade_fpr.mean() - joint.fpr.mean()) < 0.005, ("cascade FPR differs from the main run", mine.cascade_fpr.mean(), joint.fpr.mean())
print("check: cascade FPR on dataset pages", round(100 * mine.cascade_fpr.mean(), 2), "vs results_joint", round(100 * joint.fpr.mean(), 2))
o = pd.DataFrame(out)
o["model"] = o.model.fillna("veto alone")
o.to_csv("results_r7.csv", index=False)
o["model"] = o.get("model", "veto alone")
o["model"] = o["model"].fillna("veto alone")
t = (100 * o.groupby(["model", "rounding", "age", "alpha", "group"])[["flagged", "hannousse_legit"]].mean()).round(1)
t["n"] = o.groupby(["model", "rounding", "age", "alpha", "group"]).n.first()
text = [t.to_string(), "\narchive first seen under N days before the as-of date, or never (%)"]
for kind in ("blogspot", "own"):
    x = s[s.kind == kind]
    text.append(f"{kind}: " + ", ".join(f"<{n}d {100 * (x.seen < n).mean():.1f}" for n in (30, 90, 365)) + f" (n={len(x)})")
open("results_r7.txt", "w").write("\n".join(text) + "\n")
print(t.query("alpha == 0.05"))
print("\n".join(text[1:]))
