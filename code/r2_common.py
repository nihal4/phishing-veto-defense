"""
Shared setup for the round-2 experiments (E1, E6, E7, E9; plan in EXPERIMENTS.md).

ctx(name, seed) rebuilds one dataset and seed exactly as run_np.py did (same split, same SMOTE, same donors), refits the base
models and the veto, and asserts that the refit scores equal the saved ones. thresholds() reproduces the jitter draw order of
run_np.evaluate, so t_b and t_v match Table 3 exactly. joint() reproduces the joint calibration of joint_np.py (Table 4).
"""
from types import SimpleNamespace
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import StratifiedGroupKFold

import final_experiment as fe
from data import feature_value_sets, load_raw, split_data
from final_hannousse import DATA, VETOES
from np_threshold import jitter, np_threshold
from run_np import BETA, DELTA, HARD, RUNS, forest

NAMES = ["uci", "ucidedup", "hannousse-age+rank", "hannousse-age+rank+index"]
# E9 labels, fixed in EXPERIMENTS.md before any run: not editable by changing the page or URL
EXTERNAL = {
    "uci": ["sslfinal_state", "domain_registration_length", "abnormal_url", "age_of_domain", "dnsrecord", "web_traffic",
            "page_rank", "google_index", "links_pointing_to_page", "statistical_report"],
    "hannousse": ["statistical_report", "whois_registered_domain", "domain_registration_length", "domain_age", "dns_record",
                  "google_index", "page_rank"],
}


def ctx(name, seed):
    run = np.load(RUNS / f"{name}_{seed}.npz")
    va, te = run["va"], run["te"]
    c = SimpleNamespace(name=name, seed=seed, run=run, va=va, te=te)
    if name.startswith("uci"):
        X, y = load_raw()
        names, A = list(X.columns), X.values
        keep = ~X.assign(_y=y).duplicated().values
        rows = np.arange(len(y)) if name == "uci" else np.where(keep)[0]
        tr, va2, te2, ytr, _, _ = split_data(rows, y[rows], seed)
        vs = feature_value_sets(X)
        values = [np.array(vs[f], float) for f in names]
        hard = [names.index(f) for f in HARD]
        gwo = [names.index(f) for f in names if f in fe.GWO7]
        Xbal, ybal = SMOTE(random_state=seed).fit_resample(A[tr], ytr)
        donors = A[np.random.RandomState(1000 + seed).choice(tr[y[tr] == 0], 300, replace=False)]
        veto = forest(seed, n=300, min_samples_leaf=3).fit(A[tr][:, hard], ytr)
        kw_veto = dict(n=300, min_samples_leaf=3)
        groups = None
        external = [names.index(f) for f in EXTERNAL["uci"]]
    else:
        d = pd.read_csv(DATA)
        y = (d.status == "phishing").astype(int).values
        domain = d.url.map(lambda u: ".".join((urlsplit(u).hostname or u).split(".")[-2:]))
        groups = pd.factorize(domain)[0]
        frame = d.drop(columns=["url", "status", "web_traffic"])
        names, A = list(frame.columns), frame.values.astype(float)
        folds = [t for _, t in StratifiedGroupKFold(20, shuffle=True, random_state=seed).split(A, y, groups)]
        te2, va2, tr = np.concatenate(folds[:3]), np.concatenate(folds[3:6]), np.concatenate(folds[6:])
        ytr = y[tr]
        Xbal, ybal = SMOTE(random_state=seed).fit_resample(A[tr], y[tr])
        rng = np.random.RandomState(seed)  # same draw order as run_hannousse: GWO subsample first, then the donors
        for cl in (0, 1):
            rng.choice(np.where(ybal == cl)[0], 1500, replace=False)
        donors = A[rng.choice(tr[y[tr] == 0], 300, replace=False)]
        values = [np.unique(np.quantile(A[tr, j], np.linspace(0, 1, 7), method="nearest")) for j in range(len(names))]
        hard = [names.index(f) for f in VETOES[name.split("-", 1)[1]]]
        gwo = list(np.where(run["gwo_mask"])[0])
        kw_veto = dict(n=300, min_samples_leaf=10)
        veto = forest(seed, **kw_veto).fit(A[tr][:, hard], y[tr])
        external = [names.index(f) for f in EXTERNAL["hannousse"]]
    assert set(va2) == set(va) and set(te2) == set(te), "split differs from the saved run"
    assert np.allclose(veto.predict_proba(A[:, hard])[:, 1], run["veto"]), "veto refit differs"
    bases = {}
    for b, cols in (("gwo", gwo), ("all", list(range(len(names))))):
        clf = forest(seed).fit(Xbal[:, cols], ybal)
        assert np.allclose(clf.predict_proba(A[:, cols])[:, 1], run[b]), f"{b} refit differs"
        bases[b] = SimpleNamespace(clf=clf, cols=cols)
    c.__dict__.update(A=A, y=y, names=names, tr=tr, ytr=ytr, Xbal=Xbal, ybal=ybal, values=values, hard=hard, donors=donors,
                      veto=veto, kw_veto=kw_veto, bases=bases, groups=groups, external=external,
                      cal=va[y[va] == 0], phish=te[y[te] == 1], legit=te[y[te] == 0])
    return c


def thresholds(c, alpha):
    """per-component thresholds of Table 3 and the jitter draws, in run_np.evaluate's order"""
    rng = np.random.RandomState(c.seed)
    u = {k: jitter(c.y, rng) for k in ("gwo", "all", "veto")}
    s = {k: c.run[k] + u[k] for k in ("gwo", "all", "veto")}
    t = {"gwo": np_threshold(s["gwo"][c.cal], alpha, DELTA), "all": np_threshold(s["all"][c.cal], alpha, DELTA),
         "gwo_b": np_threshold(s["gwo"][c.cal], alpha * BETA, DELTA / 2),
         "all_b": np_threshold(s["all"][c.cal], alpha * BETA, DELTA / 2),
         "veto": np_threshold(s["veto"][c.cal], alpha * (1 - BETA), DELTA / 2)}
    return t, u


def table3_check(c, alpha=0.05):
    """cascade values of Table 3 for the all-features base, from the saved scores (full test split)"""
    t, u = thresholds(c, alpha)
    te, y = c.te, c.y
    phish = y[te] == 1
    sb, sv = c.run["all"] + u["all"], c.run["veto"] + u["veto"]
    flag_v = sv[te] > t["veto"]
    clean = (sb[te] > t["all_b"]) | flag_v
    hit = ((c.run["all_att"] + u["all"])[te][phish] > t["all_b"]) | flag_v[phish]
    return dict(clean=(clean == phish).mean(), fpr=clean[~phish].mean(), tpr_attack=hit.mean(),
                acc_attack=((~clean[~phish]).sum() + hit.sum()) / len(te), certified=flag_v[phish].mean())


def joint(c, base="all"):
    """reference arrays of the joint calibration (joint_np.py): returns gb, gv(clean veto scores), the jitter and the score fn"""
    Xb, cols = c.Xbal, c.bases[base].cols
    clf = forest(c.seed, oob_score=True).fit(Xb[:, cols], c.ybal)
    veto = forest(c.seed, oob_score=True, **c.kw_veto).fit(c.A[c.tr][:, c.hard], c.ytr)
    ref_b = np.sort(clf.oob_decision_function_[: len(c.tr), 1][c.ytr == 0])
    ref_v = np.sort(veto.oob_decision_function_[:, 1][c.ytr == 0])
    gb = lambda s: np.searchsorted(ref_b, s) / len(ref_b)
    gv = lambda s: np.searchsorted(ref_v, s) / len(ref_v)
    rng = np.random.RandomState(c.seed)
    u = jitter(c.y, rng)
    if base == "all":  # joint_np draws one jitter per base, gwo first
        u = jitter(c.y, rng)
    return SimpleNamespace(gb=gb, gv=gv, u=u)
