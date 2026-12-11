"""
Round 3 (review round 1): reanalysis of saved scores, no refits. Protocol: EXPERIMENTS.md "Round 3".
    cd code && ../.venv/bin/python r3_reanalysis.py
Writes results_r3_{beta,matched,precision,assumption}.csv and results_r3.txt.
Public Suffix List used: VERSION 2026-12-08_20-45-04_UTC, COMMIT 46320cb23b6d1c992705ca025e47ff1ec3e2e3a5
(download https://publicsuffix.org/list/public_suffix_list.dat to data_external/psl/).
"""
import json
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from data import load_raw
from final_hannousse import DATA
from hsplit import PSL, V2, private_suffixes, public_suffix, registrable
from np_threshold import jitter, np_threshold
from run_np import ALPHAS, DELTA, HARD, RUNS

NAMES = ["uci", "ucidedup", "hannousse-age+rank", "hannousse-age+rank+index"]
SEEDS = range(20)
BETAS = [round(b / 10, 1) for b in range(11)]


def nb(x):
    """mean and Nadeau-Bengio 95% half-width"""
    x = np.asarray(x, float)
    return x.mean(), student_t.ppf(0.975, len(x) - 1) * np.sqrt((1 / len(x) + 15 / 70) * x.var(ddof=1))


def load(name, seed):
    run = np.load(RUNS / f"{name}_{seed}.npz")
    y, va, te = run["y"], run["va"], run["te"]
    rng = np.random.RandomState(seed)
    u = {k: jitter(y, rng) for k in ("gwo", "all", "veto")}  # same order as run_np.evaluate
    b, a, v = run["all"] + u["all"], run["all_att"] + u["all"], run["veto"] + u["veto"]
    return run, y, va[y[va] == 0], te, y[te] == 1, b, a, v


def metrics(y_te, ph, flag, flag_att, cert):
    """flag, flag_att: alerts on all test rows clean / attacked; cert: veto alerts on test rows"""
    ok = (~flag[~ph]).sum()
    return dict(clean=(flag == ph).mean(), fpr=flag[~ph].mean(), recall=flag[ph].mean(),
                acc_attack=(ok + flag_att[ph].sum()) / len(y_te), recall_attack=flag_att[ph].mean(), certified=cert)


def cascade(b, a, v, te, ph, tb, tv):
    veto = v[te] > tv
    flag_att = (a[te] > tb) | veto
    return metrics(te, ph, (b[te] > tb) | veto, flag_att, veto[ph].mean())


def sweep():
    rows = []
    for name in NAMES:
        for seed in SEEDS:
            _, y, cal, te, ph, b, a, v = load(name, seed)
            for alpha in ALPHAS:
                for beta in BETAS:
                    inner = 0 < beta < 1
                    d = DELTA / 2 if inner else DELTA
                    tb = np_threshold(b[cal], alpha * beta, d) if beta > 0 else np.inf
                    tv = np_threshold(v[cal], alpha * (1 - beta), d) if beta < 1 else np.inf
                    off = (beta > 0 and np.isinf(tb)) or (beta < 1 and np.isinf(tv))
                    m = cascade(b, a, v, te, ph, tb, tv)
                    if beta == 0:
                        m["certified"] = m["recall_attack"]
                    if beta == 1:
                        m["certified"] = 0.0
                    rows.append(dict(data=name, alpha=alpha, beta=beta, seed=seed, switched_off=off, n_cal=len(cal), **m))
    return pd.DataFrame(rows)


def check(d):
    np_ = pd.read_csv("results_np.csv").query("protocol == 'all' and model == 'all + veto'")
    m = d[d.beta == 0.5].merge(np_, on=["data", "alpha", "seed"], suffixes=("", "_np"))
    assert len(m) == len(d[d.beta == 0.5])
    for mine, theirs in (("clean", "clean_np"), ("fpr", "fpr_np"), ("acc_attack", "acc_attack_np"), ("certified", "certified_np")):
        assert np.allclose(m[mine], m[theirs]), ("beta 0.5 differs from results_np", mine)
    cfr = pd.read_csv("results_cfr.csv").query("model == 'veto only'")
    for r in cfr.itertuples():
        run = np.load(RUNS / f"{r.data}_{r.seed}.npz")
        y, va, te = run["y"], run["va"], run["te"]
        veto = run["veto"] + jitter(y, np.random.RandomState(r.seed))  # cfr.py's draw
        t = np_threshold(veto[va[y[va] == 0]], r.alpha, DELTA)
        assert np.isclose(((veto[te] > t) == (y[te] == 1)).mean(), r.clean), ("veto only differs from results_cfr", r.data, r.seed)
    print("checks passed: beta=0.5 = results_np; veto alone = results_cfr")


def dominance(d):
    out = []
    for (name, alpha), cell in d.groupby(["data", "alpha"]):
        ref = cell[cell.beta == 0.5].sort_values("seed")
        found = []
        for beta, other in cell.groupby("beta"):
            if beta == 0.5 or (0 < beta < 1 and other.switched_off.any()):
                continue
            other = other.sort_values("seed")
            diffs = {k: nb(other[k].values - ref[k].values) for k in ("clean", "certified")}
            for a, b in (("clean", "certified"), ("certified", "clean")):
                if diffs[a][0] - diffs[a][1] > 0 and diffs[b][0] - diffs[b][1] > -0.01:
                    found.append(beta)
                    break
        out.append(f"{name} alpha={alpha}: beta=0.5 " + (f"dominated by beta={found}" if found else "not dominated"))
    return out


def matched():
    rows = []
    for name in NAMES:
        for seed in SEEDS:
            _, y, _, te, ph, b, a, v = load(name, seed)
            legit = te[~ph]
            for alpha in ALPHAS:
                k = int(np.floor(alpha * len(legit)))
                above = lambda s, j: np.sort(s)[len(s) - 1 - j]  # exactly j values lie above it (jittered, no ties)
                tv, tb = above(v[legit], k), above(b[legit], k)
                both = (0, np.inf, np.inf)
                for j in range(k + 1):  # largest equal per-component tail whose union stays within k pages
                    tj_b, tj_v = above(b[legit], j), above(v[legit], j)
                    if ((b[legit] > tj_b) | (v[legit] > tj_v)).sum() <= k:
                        both = (j, tj_b, tj_v)
                for model, x, z in (("veto alone", np.inf, tv), ("base alone", tb, np.inf), ("cascade", both[1], both[2])):
                    m = cascade(b, a, v, te, ph, x, z)
                    assert m["fpr"] <= alpha + 1e-12
                    if model == "base alone":
                        m["certified"] = 0.0
                    rows.append(dict(data=name, alpha=alpha, model=model, seed=seed, **m))
    return pd.DataFrame(rows)


def precision(d):
    rows = []
    for r in d[d.beta.isin([0, 0.5, 1])].itertuples():
        for pi in (0.001, 0.01, 0.5):
            for fpr_kind, f in (("test", r.fpr), ("cap", r.alpha)):
                for state, rec in (("clean", r.recall), ("attacked", r.recall_attack)):
                    den = pi * rec + (1 - pi) * f
                    rows.append(dict(data=r.data, alpha=r.alpha, beta=r.beta, seed=r.seed, prevalence=pi, fpr_used=fpr_kind,
                                     state=state, precision=pi * rec / den if den else np.nan))
    return pd.DataFrame(rows)


def assumption():
    out, rows = [], []
    X, y = load_raw()
    for f in HARD:
        out += [f"\nUCI {f} (rows: value, columns: 0 legitimate / 1 phishing; column shares)",
                pd.crosstab(X[f], y, normalize="columns").round(3).to_string()]
    joint = X[HARD].astype(str).agg(",".join, axis=1)
    out += ["\nUCI joint pattern " + ",".join(HARD), pd.crosstab(joint, y, normalize="columns").round(3).to_string()]

    d = pd.read_csv(DATA)
    y = (d.status == "phishing").astype(int).values
    host = d.url.map(lambda u: (urlsplit(u).hostname or u).lower().rstrip("."))
    for q in (0.25, 0.5):
        bars = {f: np.quantile(d[f][(y == 0) & (d[f] >= 0)], q) for f in ("domain_age", "page_rank")}
        for c, label in ((0, "legitimate"), (1, "phishing")):
            sub = d[y == c]
            known = sub.domain_age >= 0
            rows.append(dict(cls=label, quantile=q, age_bar=bars["domain_age"], rank_bar=bars["page_rank"],
                             age_unknown=(~known).mean(), age_at_least=(sub.domain_age[known] >= bars["domain_age"]).mean(),
                             rank_at_least=(sub.page_rank >= bars["page_rank"]).mean(),
                             both=((sub.domain_age >= bars["domain_age"]) & (sub.page_rank >= bars["page_rank"]))[known].mean()))
    out += ["\nHannousse: share at or above the legitimate quantile (age shares among known ages)",
            pd.DataFrame(rows).round(3).to_string(index=False)]

    icann, private = private_suffixes()
    rules = icann | private
    hosted = host.map(lambda h: public_suffix(h, rules) in private and public_suffix(h, rules) != h).values
    for c, label in ((0, "legitimate"), (1, "phishing")):
        s = d[hosted & (y == c)]
        out.append(f"\nhosting platform, {label}: {len(s)} of {(y == c).sum()} ({len(s) / (y == c).sum():.1%}); median known age "
                   f"{s.domain_age[s.domain_age >= 0].median()}, unknown age {(s.domain_age < 0).mean():.1%}, median rank {s.page_rank.median()}")
    top = host[hosted & (y == 1)].map(lambda h: public_suffix(h, rules)).value_counts().head(10)
    out.append("top platforms among phishing: " + ", ".join(f"{k} {v}" for k, v in top.items()))

    # post hoc: large platforms share one domain group, which the splits never put in test, so count over ALL hosted phishing
    blog = host.str.endswith(".blogspot.com").values
    flags, flags_blog, blog_calib = {}, {}, []
    for name in NAMES[2:]:
        got, got_blog = [], []
        for seed in SEEDS:
            run, yy, cal, te, _, _, _, v = load(name, seed)
            assert np.array_equal(yy, y) and (V2 or not blog[te].any())
            flag = v > np_threshold(v[cal], 0.05, DELTA)  # veto alone, whole budget
            rows_in = np.zeros(len(y), bool)
            rows_in[te if V2 else np.arange(len(y))] = True  # v2 splits test every platform: test rows, as declared
            got.append(flag[hosted & (y == 1) & rows_in].mean())
            got_blog.append(flag[blog & (y == 1) & rows_in].mean())
            if name == NAMES[2]:
                blog_calib.append(blog[cal].mean())
        flags[name], flags_blog[name] = np.mean(got), np.mean(got_blog)
        out.append(f"{name}: veto flags {flags[name]:.1%} of all hosted phishing and {flags_blog[name]:.1%} of blogspot.com phishing "
                   f"(veto alone, alpha 5%)")
    out.append(f"blogspot.com is in no test split; it is {np.mean(blog_calib):.1%} of the legitimate calibration rows")
    share = lambda c: (hosted & (y == c)).sum() / (y == c).sum()
    ph_h = d[hosted & (y == 1)]
    known = d.domain_age >= 0
    bars = {f: np.quantile(d[f][(y == 0) & (d[f] >= 0)], 0.25) for f in ("domain_age", "page_rank")}
    ph = (y == 1)
    pct = lambda x: f"{100 * x:.1f}"
    om = pd.read_csv("results_r3_matched.csv").query("data == 'hannousse-age+rank' and alpha == 0.05")
    om = om.groupby("model")[["recall", "certified"]].mean()
    pr = pd.read_csv("results_r3_precision.csv").query("prevalence == 0.01 and fpr_used == 'cap'")
    pr = pr.groupby(["alpha", "state", "data", "beta"]).precision.mean().groupby(["alpha", "state"]).max()
    topn = host[hosted & (y == 1)].map(lambda h: public_suffix(h, rules)).value_counts()
    Path("results_r3_macros.json").write_text(json.dumps({
        "oracleCascRecall": pct(om.recall["cascade"]), "oracleCascCert": pct(om.certified["cascade"]),
        "oracleVetoCert": pct(om.certified["veto alone"]), "oracleBaseRecall": pct(om.recall["base alone"]),
        "precOneClean": f"{100 * pr[0.01, 'clean']:.0f}", "precOneAtt": f"{100 * pr[0.01, 'attacked']:.0f}",
        "precFiveClean": f"{100 * pr[0.05, 'clean']:.0f}", "precFiveAtt": f"{100 * pr[0.05, 'attacked']:.0f}",
        "hostPhishN": str(topn.sum()), "hostBlogspot": str(topn["blogspot.com"]), "blogCalib": pct(np.mean(blog_calib)),
        "hostPhish": pct(share(1)), "hostLegit": pct(share(0)), "hostAge": f"{d.domain_age[blog & (y == 1)].median():.0f}",
        "hostFlag": pct(flags[NAMES[2]]), "hostFlagBlog": pct(flags_blog[NAMES[2]]), "hostFlagIdx": pct(flags[NAMES[3]]),
        "agedPhish": pct((d.domain_age[ph & known] >= bars["domain_age"]).mean()),
        "rankedPhish": pct((d.page_rank[ph] >= bars["page_rank"]).mean()),
        "agedRankedPhish": pct(((d.domain_age >= bars["domain_age"]) & (d.page_rank >= bars["page_rank"]))[ph & known].mean()),
        "ageBar": f"{bars['domain_age']:.0f}", "rankBar": f"{bars['page_rank']:.0f}"}))

    old = host.map(lambda h: ".".join(h.split(".")[-2:]))
    new = host.map(lambda h: registrable(h, rules))
    pairs = pd.DataFrame(dict(old=old, new=new))
    split = pairs.groupby("old").new.nunique()
    merged = pairs.groupby("new").old.nunique()
    out.append(f"\ndomain groups: {old.nunique()} by last two labels, {new.nunique()} by eTLD+1; {(split > 1).sum()} old groups split "
               f"(holding {pairs.old.isin(split[split > 1].index).sum()} rows), {(merged > 1).sum()} new groups merge old ones")
    return out, pd.DataFrame(rows)


def main():
    assert public_suffix("a.b.co.uk", {"uk", "co.uk"}) == "co.uk" and registrable("x.a.github.io", {"io", "github.io"}) == "a.github.io"
    d = sweep()
    check(d)
    d.to_csv("results_r3_beta.csv", index=False)
    m, p = matched(), precision(d)
    m.to_csv("results_r3_matched.csv", index=False)
    p.to_csv("results_r3_precision.csv", index=False)

    cols = ["clean", "fpr", "recall", "acc_attack", "recall_attack", "certified"]
    fmt = lambda x: "{:.1f}±{:.1f}".format(*(100 * np.array(nb(x))))
    g = d.groupby(["data", "alpha", "beta"])
    table = g[cols].agg(fmt)
    table["seeds_switched_off"] = g.switched_off.sum()
    table["n_cal"] = g.n_cal.mean().round()
    out = ["R3-1 beta sweep", table.to_string(), "\nDominance rule"] + dominance(d)
    out += ["\nR3-2 matched realised test FPR", m.groupby(["data", "alpha", "model"])[["fpr", "recall", "certified"]].agg(fmt).to_string()]
    pg = p.groupby(["data", "alpha", "beta", "prevalence", "fpr_used", "state"]).precision.mean()
    out += ["\nR3-3 precision (mean over seeds, %)", (100 * pg).round(1).unstack(["fpr_used", "state"]).to_string()]
    text, rows = assumption()
    rows.to_csv("results_r3_assumption.csv", index=False)
    out += ["\nR3-4 assumption crosstab"] + text
    version = [l for l in PSL.read_text(encoding="utf-8").splitlines() if l.startswith(("// VERSION", "// COMMIT"))]
    out += ["\nPublic Suffix List"] + sorted(set(version))
    Path("results_r3.txt").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
