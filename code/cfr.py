"""
E4: constrained adversarial retraining (immutable columns held fixed) vs the veto. Pre-registration and amendment in
EXPERIMENTS.md: reachable-set augmentation (mutable columns copied from legitimate rows), then adaptive rounds.

    python3 cfr.py run SEED [SEED ...]     saves runs/cfr_<data>_<seed>.npz  (needs run_np.py's runs/)
    python3 cfr.py report                  results_cfr.{csv,txt}
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from scipy.stats import t as student_t

from final_hannousse import attack
from joint_np import datasets
from np_threshold import jitter, np_threshold
from run_np import ALPHAS, DELTA, forest, mean_ci

# the registered recipe (v1). v2 / v3 (see EXPERIMENTS.md): COPIES 10 / 30, HELD 0 / 0.1, more rounds, tuned forest
MIN_ROUNDS, MAX_ROUNDS, PATIENCE, PER_ROUND, HELD, RUNS = 5, 5, 2, 1000, 0.0, Path("runs")
COPIES = int(os.environ.get("CFR_COPIES", 0))  # >0: the mimicry-augmented forest (EXPERIMENTS.md, Round 4)
USE = {"uci", "ucidedup", "hannousse-age+rank"}


def run(seed):
    for name, A, y, tr, bases, veto_cols, _ in datasets(seed):
        if name not in USE:
            continue
        saved = np.load(RUNS / f"{name}_{seed}.npz")
        te = saved["te"]
        rng = np.random.RandomState(1000 + seed)
        if name.startswith("uci"):
            values = [np.unique(A[:, j]) for j in range(A.shape[1])]
        else:
            values = [np.unique(np.quantile(A[tr, j], np.linspace(0, 1, 7), method="nearest")) for j in range(A.shape[1])]
        legit = rng.permutation(tr[y[tr] == 0])
        held, legit = legit[:int(HELD * len(legit))], legit[int(HELD * len(legit)):]  # never fitted, never a donor
        train_donors, eval_donors = legit[:300], legit[300:900]
        assert not set(train_donors) & set(eval_donors)
        phish = rng.permutation(tr[y[tr] == 1])
        monitor, pool = phish[:len(phish) // 10], phish[len(phish) // 10:]
        fit = np.setdiff1d(tr, held)
        Xbal, ybal = SMOTE(random_state=seed).fit_resample(A[fit], y[fit])
        veto = forest(seed, n=300, min_samples_leaf=10 if name.startswith("hannousse") else 3, oob_score=True)
        veto.fit(A[tr][:, veto_cols], y[tr])
        assert np.allclose(veto.predict_proba(A[:, veto_cols])[:, 1], saved["veto"]), "veto refit differs"
        cols = bases["all"]
        mutable = [k for k, j in enumerate(cols) if j not in veto_cols]
        donor_pool = np.setdiff1d(legit, eval_donors)

        def strike(clf, idx, donors, keep):
            return attack(clf, A[idx][:, cols], mutable, A[donors][:, cols], [values[j] for j in cols], 0.0, keep=keep)

        reach = A[np.repeat(pool, COPIES)][:, cols]
        reach[:, mutable] = A[rng.choice(donor_pool, len(reach))][:, cols][:, mutable]
        X = np.vstack([Xbal[:, cols], reach])
        labels = np.r_[ybal, np.ones(len(reach), ybal.dtype)]
        trace, worst, stale = [], [], 0
        for r in range(MAX_ROUNDS + 1):
            clf = forest(seed, oob_score=True).fit(X, labels)
            thr = 0.5
            low = strike(clf, monitor, train_donors, True)[0]
            trace.append((low > thr).mean())
            stale = 0 if low.mean() > max(worst, default=-1) else stale + 1
            worst.append(low.mean())
            print(f"  round {r}: monitor caught {trace[-1]:.2f}, mean worst-case score {worst[-1]:.3f}, thr {thr:.3f}", flush=True)
            if r == MAX_ROUNDS or (r >= MIN_ROUNDS and stale >= PATIENCE):
                break
            chosen = rng.choice(pool, min(PER_ROUND, len(pool)), replace=False)
            X = np.vstack([X, strike(clf, chosen, train_donors, True)[1]])
            labels = np.r_[labels, np.ones(len(chosen), labels.dtype)]
        scores = clf.predict_proba(A[:, cols])[:, 1]
        ref = clf.oob_decision_function_[:len(fit), 1][y[fit] == 0]  # legitimate scores for the joint rule
        hit, copied = scores.copy(), scores.copy()
        ph = te[y[te] == 1]
        copied[ph], hit[ph] = strike(clf, ph, eval_donors, False)
        np.savez_compressed(RUNS / f"cfr-all-{name}_{seed}.npz", scores=scores, att=hit, att_copy=copied, tr=tr, ref=ref,
                            veto_oob=veto.oob_decision_function_[:, 1], added=X[len(Xbal):], monitor=trace, worst=worst)
        print(f"seed {seed} {name}: monitor " + " ".join(f"{v:.2f}" for v in trace), flush=True)


def one_sided_p(diff, margin, ratio=0.15 / 0.70):
    """P-value for H0: mean(diff) >= margin (Nadeau-Bengio corrected resampled t)."""
    diff = np.asarray(diff, float)
    if len(diff) < 2:
        return float("nan")
    se = np.sqrt((1 / len(diff) + ratio) * diff.var(ddof=1))
    return float(student_t.cdf((diff.mean() - margin) / se, len(diff) - 1)) if se else float(diff.mean() >= margin)


def report():
    cascade = pd.read_csv("results_np.csv").query("protocol == 'all' and model == 'all + veto'")
    joint = pd.read_csv("results_joint.csv").query("model == 'all + veto (joint)'")
    rows = []
    for f in sorted(RUNS.glob("cfr-*.npz")):
        stem, seed = f.stem.rsplit("_", 1)
        _, base, name = stem.split("-", 2)
        seed = int(seed)
        run_, saved = np.load(f), np.load(RUNS / f"{name}_{seed}.npz")
        y, va, te, tr = saved["y"], saved["va"], saved["te"], run_["tr"]
        cal, ph = va[y[va] == 0], y[te] == 1
        u = jitter(y, np.random.RandomState(seed))
        veto = saved["veto"] + u
        ref_b = np.sort(run_["ref"])
        gb = lambda s: np.searchsorted(ref_b, s) / len(ref_b)
        ref_v = np.sort(run_["veto_oob"][y[tr] == 0])
        gv = np.searchsorted(ref_v, saved["veto"]) / len(ref_v)
        for alpha in ALPHAS:
            def add(model, clean, caught):
                rows.append(dict(data=name, base=base, alpha=alpha, model=model, seed=seed,
                                 clean=(clean[te] == ph).mean(), fpr=clean[te][~ph].mean(), tpr_attack=caught.mean(),
                                 acc_attack=((~clean[te][~ph]).sum() + caught.sum()) / len(te)))

            s, a = run_["scores"] + u, run_["att"] + u
            t = np_threshold(s[cal], alpha, DELTA)
            add("retrained", s > t, a[te][ph] > t)
            # descriptive: lowest threshold whose test clean accuracy still matches the primary cascade's
            ref = cascade[(cascade.data == name) & (cascade.alpha == alpha) & (cascade.seed == seed)].clean.iloc[0]
            order = np.argsort(s[te])
            acc = (np.cumsum(~ph[order]) + ph.sum() - np.cumsum(ph[order])) / len(te)  # flag everything above i
            ok = np.flatnonzero(acc >= ref - 1e-9)
            if len(ok):  # no row at all when no threshold reaches that accuracy
                tm = s[te][order][ok[0]]
                add("retrained, clean matched", s > tm, a[te][ph] > tm)
            add("retrained, page copies only", s > t, (run_["att_copy"] + u)[te][ph] > t)
            tv = np_threshold(veto[cal], alpha, DELTA)
            add("veto only", veto > tv, veto[te][ph] > tv)
            j, ja = np.maximum(gb(run_["scores"]), gv) + u, np.maximum(gb(run_["att"]), gv) + u
            tj = np_threshold(j[cal], alpha, DELTA)
            add("retrained + veto (joint)", j > tj, ja[te][ph] > tj)
    d = pd.DataFrame(rows)
    d.to_csv("results_cfr.csv", index=False)
    g = d.groupby(["data", "base", "alpha", "model"])
    table = g[["clean", "fpr", "tpr_attack", "acc_attack"]].agg(lambda x: mean_ci(x, 0.15 / 0.70))
    table["seeds"] = g.seed.count()
    out = [table.to_string(), "\nretrained minus comparator, attacked TPR (pp); p for H0: difference >= 2pp"]
    for (data, base, alpha), part in d[d.model == "retrained"].groupby(["data", "base", "alpha"]):
        mine = part.set_index("seed").tpr_attack
        others = {"cascade (primary)": cascade, "cascade joint": joint,
                  "veto only": d[(d.model == "veto only") & (d.base == base)]}
        for label, frame in others.items():
            ref = frame[(frame.data == data) & (frame.alpha == alpha)].set_index("seed").tpr_attack
            diff = (mine - ref.loc[mine.index]).values
            out.append(f"{data:20s} {base:4s} {alpha:<5} vs {label:18s} {mean_ci(diff, 0.15 / 0.70):>12s}  p={one_sided_p(diff, 0.02):.4f}")
    Path("results_cfr.txt").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report()
    else:
        for seed in map(int, sys.argv[2:]):
            start = time.time()
            run(seed)
            print(f"seed {seed}: {time.time() - start:.0f}s", flush=True)
