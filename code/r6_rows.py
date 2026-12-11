"""
R6-3/4/5/6 (EXPERIMENTS.md): false positives by stratum, missing lookups, cluster bootstrap, host-only baseline.
One refit pass. Run from code/v2 with HSPLIT=v2:  python3 ../r6_rows.py [SEED ...]   (report is written after the last seed)
"""
import sys
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE

import r2_common as R
from final_hannousse import DATA, attack
from np_threshold import jitter, np_threshold
from run_np import ALPHAS, DELTA, RUNS, forest

NAMES = ["uci", "ucidedup", "hannousse-age+rank", "hannousse-age+rank+index"]
GENERIC = {"com", "net", "org"}


def strata(c):
    """name -> label per test row"""
    A = c.A[c.te]
    if c.name.startswith("uci"):
        return {c.names[k]: A[:, k].astype(int).astype(str) for k in c.hard}
    age = A[:, c.names.index("domain_age")]
    rank = A[:, c.names.index("page_rank")]
    host = pd.read_csv(DATA).url.map(lambda u: (urlsplit(u).hostname or "").rstrip(".").split(".")[-1]).values[c.te]
    return {"age": np.select([age < 0, age < 365, age < 1825], ["unknown", "<1y", "1-5y"], ">=5y"),
            "rank": np.select([rank == 0, rank <= 3], ["0", "1-3"], ">=4"),
            "tld": np.array(["com/net/org" if t in GENERIC else "country" if len(t) == 2 else "other" for t in host])}


def one_seed(name, seed, fp, miss, boot, host):
    c = R.ctx(name, seed)
    j = R.joint(c)
    te, y, ph = c.te, c.y, c.phish
    legit_te, is_ph = y[te] == 0, y[te] == 1
    veto_g = j.gv(c.run["veto"])
    z = np.maximum(j.gb(c.run["all"]), veto_g) + j.u
    za = np.maximum(j.gb(c.run["all_att"]), veto_g) + j.u
    zv = c.run["veto"] + j.u
    groups = c.groups if c.groups is not None else np.arange(len(y))
    for alpha in ALPHAS:
        t, tv = np_threshold(z[c.cal], alpha, DELTA), np_threshold(zv[c.cal], alpha, DELTA)
        # R6-3
        for model, flag in (("cascade", z[te] > t), ("veto alone", zv[te] > tv)):
            for key, lab in strata(c).items():
                for r in np.flatnonzero(legit_te):
                    fp.append((name, alpha, model, key, lab[r], seed, int(groups[te][r]), bool(flag[r])))
        # R6-4
        veto = forest(seed, **c.kw_veto).fit(c.A[c.tr][:, c.hard], c.ytr)
        unknown = [] if name.startswith("uci") else [-1 if c.names[k] == "domain_age" else 0 for k in c.hard]
        for p in (0.1, 0.2, 0.3):
            gone = np.random.RandomState(500 + seed).rand(len(te), len(c.hard)) < p
            base_only = j.gb(c.run["all"])[te] + j.u[te]
            open_flag = np.where(gone.any(1), base_only > t, z[te] > t)
            miss.append((name, alpha, p, "fail-open", seed, ((veto_g + j.u)[te][is_ph] > t)[~gone.any(1)[is_ph]].sum() / is_ph.sum(),
                         open_flag[legit_te].mean()))
            if unknown:
                H = c.A[te][:, c.hard].copy()
                H[gone] = np.broadcast_to(unknown, H.shape)[gone]
                g = j.gv(veto.predict_proba(H)[:, 1]) + j.u[te]
                flag = np.maximum(j.gb(c.run["all"])[te] + j.u[te], g) > t
                miss.append((name, alpha, p, "impute unknown", seed, (g[is_ph] > t).mean(), flag[legit_te].mean()))
    # R6-5 rows: per test page differences' ingredients
    u_cfr = jitter(y, np.random.RandomState(seed))
    for label, path in (("retrained", RUNS), ("mimicry", Path("../v2m/runs"))):
        if name == "hannousse-age+rank":
            run = np.load(path / f"cfr-all-{name}_{seed}.npz")
            s, a = run["scores"] + u_cfr, run["att"] + u_cfr
            boot[(seed, label)] = a[ph] > np_threshold(s[c.cal], 0.05, DELTA)
    if name == "hannousse-age+rank":
        sa, saa = c.run["all"] + j.u, c.run["all_att"] + j.u
        boot[(seed, "casc5")] = za[ph] > np_threshold(z[c.cal], 0.05, DELTA)
        boot[(seed, "single5")] = saa[ph] > np_threshold(sa[c.cal], 0.05, DELTA)
        t2, s2 = np_threshold(z[c.cal], 0.02, DELTA), np_threshold(sa[c.cal], 0.02, DELTA)
        boot[(seed, "casc2acc")] = np.where(is_ph, za[te] > t2, ~(z[te] > t2))
        boot[(seed, "single2acc")] = np.where(is_ph, saa[te] > s2, ~(sa[te] > s2))
        boot[(seed, "groups_ph")], boot[(seed, "groups_te")] = groups[ph], groups[te]
    # R6-6
    ext = c.external
    Xb, yb = SMOTE(random_state=seed).fit_resample(c.A[c.tr][:, ext], c.ytr)
    clf = forest(seed).fit(Xb, yb)
    mutable = [k for k, col in enumerate(ext) if col not in c.hard]
    s = clf.predict_proba(c.A[:, ext])[:, 1] + j.u
    hit = attack(clf, c.A[ph][:, ext], mutable, c.donors[:, ext], [c.values[k] for k in ext])[1] + j.u[ph]
    for alpha in ALPHAS:
        t = np_threshold(s[c.cal], alpha, DELTA)
        clean = s[te] > t
        host.append((name, alpha, seed, (clean == is_ph).mean(), clean[legit_te].mean(), (hit > t).mean()))
    if seed == 0:  # known-answer check against the main run
        ref = pd.read_csv("results_joint.csv").query("data == @name and seed == 0 and model == 'all + veto (joint)'")
        for r in ref.itertuples():
            t = np_threshold(z[c.cal], r.alpha, DELTA)
            got = (za[ph] > t).mean()
            assert abs(got - r.tpr_attack) < (0.04 if r.alpha == 0.01 else 0.01), ("differs from results_joint", name, r.alpha, got, r.tpr_attack)


def cluster_boot(boot, seeds, a, b, key, B=2000):
    """per-seed domain bootstrap of mean(a) - mean(b)"""
    rng = np.random.RandomState(0)
    draws = []
    for seed in seeds:
        d = boot[(seed, a)].astype(float) - boot[(seed, b)].astype(float)
        g = pd.Series(d).groupby(boot[(seed, key)]).agg(["sum", "size"]).values
        idx = rng.randint(0, len(g), (B, len(g)))
        draws.append(g[idx, 0].sum(1) / g[idx, 1].sum(1))
    return np.array(draws)  # seeds x B


def report(seeds, fp, miss, boot, host):
    out = []
    f = pd.DataFrame(fp, columns=["data", "alpha", "model", "stratum", "value", "seed", "group", "flag"])
    rng = np.random.RandomState(1)
    rows = []
    for key, g in f.groupby(["data", "alpha", "model", "stratum", "value"]):
        d = g.groupby("group").flag.agg(["sum", "size"]).values
        idx = rng.randint(0, len(d), (500, len(d)))
        lo, hi = np.percentile(d[idx, 0].sum(1) / d[idx, 1].sum(1), [2.5, 97.5])
        rows.append((*key, len(g), 100 * g.flag.mean(), 100 * lo, 100 * hi))
    s = pd.DataFrame(rows, columns=["data", "alpha", "model", "stratum", "value", "n", "fpr", "lo", "hi"])
    s.to_csv("results_r6_strata.csv", index=False)
    out += ["R6-3 false-positive rate by stratum (%), pooled test legitimate pages", s.round(1).to_string(index=False)]
    m = pd.DataFrame(miss, columns=["data", "alpha", "p", "policy", "seed", "certified", "fpr"])
    m.to_csv("results_r6_missing.csv", index=False)
    out += ["\nR6-4 missing lookups (%)", (100 * m.groupby(["data", "alpha", "policy", "p"])[["certified", "fpr"]].mean()).round(1).to_string()]
    out.append("\nR6-5 cluster bootstrap by domain (Hannousse age+rank), difference in pp")
    for label, a, b, key, margin in (("C1", "casc5", "single5", "groups_ph", 5), ("C2", "casc5", "mimicry", "groups_ph", 2),
                                     ("C3", "casc5", "retrained", "groups_ph", 2), ("C4", "casc2acc", "single2acc", "groups_te", 0)):
        d = 100 * cluster_boot(boot, seeds, a, b, key)
        per = np.percentile(d, 2.5, axis=1)
        lo, hi = np.percentile(d.mean(0), [2.5, 97.5])
        out.append(f"{label}: mean {d.mean():.1f}, pooled 95% [{lo:.1f}, {hi:.1f}], seeds with lower bound above {margin}: "
                   f"{(per > margin).sum()}/{len(seeds)}")
    h = pd.DataFrame(host, columns=["data", "alpha", "seed", "clean", "fpr", "attacked"])
    h.to_csv("results_r6_hostonly.csv", index=False)
    out += ["\nR6-6 host-only baseline (%)", (100 * h.groupby(["data", "alpha"])[["clean", "fpr", "attacked"]].mean()).round(1).to_string()]
    text = "\n".join(out)
    open("results_r6.txt", "w").write(text + "\n")
    print(text[-3000:])


def main(seeds):
    fp, miss, boot, host = [], [], {}, []
    for seed in seeds:
        for name in NAMES:
            one_seed(name, seed, fp, miss, boot, host)
            print("seed", seed, name, "done", flush=True)
    report(seeds, fp, miss, boot, host)


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or list(range(20)))
