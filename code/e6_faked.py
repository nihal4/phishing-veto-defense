"""
E6: faked hard signals, attacking the cascade's own decision rule (plan and rules: EXPERIMENTS.md, round 2).

    python3 e6_faked.py [SEED ...] [--data NAME ...] [--k K]     default: seeds 0-19, all four datasets, K = 8; writes results_e6.csv

A page evades the cascade iff it falls below BOTH thresholds (5%: s_b <= t_b and s_v <= t_v, per-component as Table 3;
2%: joint score z <= t_z as Table 4). For every non-empty subset F of H the attacker may also set the columns in F.
  tamper arm: the veto still trusts F.
    tamper_lower  EXACT: share of pages for which NO assignment of F brings the veto below its threshold (certified under tampering).
    tamper_upper  heuristic: the pages that do have such an assignment get the base attack (mimicry, then greedy edits) over the
                  mutable columns for the K feasible assignments with the lowest base score; detected if all attempts stay above t_b.
  drop arm: the defender retrains the veto on H minus F and recalibrates; the columns in F become mutable for the base attack.
    drop_certified  share flagged by the retrained veto;  drop_upper  attacked recall of that cascade.
  single_F_mutable: the single all-features model (NP, full budget) attacked with F mutable.
f0_certified: certified recall with F empty. 200 test phishing pages per seed (the xai.py sample).
"""
import sys
from itertools import combinations, product

import numpy as np
import pandas as pd

from final_hannousse import attack
from np_threshold import np_threshold
from run_np import BETA, DELTA, forest
import r2_common as R


def veto_scores_for_assignments(veto, H, idx_F, Fa, pages):
    """veto score of every page under every assignment of F; shape (pages, assignments)"""
    V = np.repeat(pages[:, H][:, None, :], len(Fa), axis=1)
    V[:, :, idx_F] = Fa[None]
    return veto.predict_proba(V.reshape(-1, len(H)))[:, 1].reshape(len(pages), len(Fa))


def run_one(c, seed, K, per_size=None):
    import time
    rows = []
    b = c.bases["all"]
    clf, d = b.clf, c.A.shape[1]
    H = c.hard
    t5, u5 = R.thresholds(c, 0.05)
    j = R.joint(c, "all")
    allidx = np.arange(len(c.y))
    gv_clean = j.gv(c.run["veto"])
    t_z = np_threshold((np.maximum(j.gb(c.run["all"]), gv_clean) + j.u)[c.cal], 0.02, DELTA)
    t_s2 = np_threshold((c.run["all"] + j.u)[c.cal], 0.02, DELTA)
    rng = np.random.RandomState(2000 + seed)
    S = rng.choice(c.phish, min(200, len(c.phish)), replace=False)
    pages = c.A[S]
    mut_M = [p for p in range(d) if p not in H]
    sub = set(np.random.RandomState(8000 + seed).choice(len(pages), min(40, len(pages)), replace=False).tolist())
    sub_idx = np.array(sorted(sub))
    vals = c.values
    cap_cfg = {
        "5%": dict(veto_ok=lambda sv, idx: sv + u5["veto"][idx] <= t5["veto"],
                   base_ok=lambda sb, idx: sb + u5["all"][idx] <= t5["all_b"]),
        "2%": dict(veto_ok=lambda sv, idx: j.gv(sv) + j.u[idx] <= t_z,
                   base_ok=lambda sb, idx: j.gb(sb) + j.u[idx] <= t_z),
    }
    f0 = {"5%": (c.run["veto"] + u5["veto"])[S] > t5["veto"], "2%": (gv_clean + j.u)[S] > t_z}
    for size in range(1, len(H) + 1):
        subsets = list(combinations(range(len(H)), size))
        if per_size and 1 < size < len(H) and len(subsets) > per_size:
            pick = np.random.RandomState(7000 + seed * 10 + size).choice(len(subsets), per_size, replace=False)
            subsets = [subsets[i] for i in sorted(pick)]
        for Fpos in subsets:
            t_sub = time.time()
            Fcols = [H[p] for p in Fpos]
            Fname = "+".join(c.names[x] for x in Fcols)
            Fa = np.array(list(product(*[vals[x] for x in Fcols])), float)
            sv = veto_scores_for_assignments(c.veto, H, list(Fpos), Fa, pages)  # pages x assignments
            # ---------- tamper arm
            tam = {}
            for cap, cfg in cap_cfg.items():
                feas = cfg["veto_ok"](sv, S[:, None])
                lower = (~feas.any(1)).mean()
                detected = ~feas.any(1)
                todo = np.array([i for i in np.where(feas.any(1))[0] if i in sub], int)
                lower_sub = (~feas.any(1))[sub_idx].mean()
                if len(todo):
                    cand, owner = [], []
                    for i in todo:
                        ok = np.where(feas[i])[0]
                        page = np.repeat(pages[i][None], len(ok), axis=0)
                        page[:, Fcols] = Fa[ok]
                        sb0 = clf.predict_proba(page)[:, 1]
                        keep = np.argsort(sb0)[:K]
                        cand.append(page[keep]); owner += [i] * len(keep)
                    cand, owner = np.vstack(cand), np.array(owner)
                    best = attack(clf, cand, mut_M, c.donors, vals)[1]
                    evaded = np.zeros(len(pages), bool)
                    ok_b = cfg["base_ok"](best, S[owner])
                    evaded[np.unique(owner[ok_b])] = True
                    detected[todo] = ~evaded[todo]
                tam[cap] = (lower, detected[sub_idx].mean(), lower_sub)
            # ---------- drop arm
            rest = [p for p in range(len(H)) if p not in Fpos]
            mut_drop = [p for p in range(d) if p not in [H[r] for r in rest]]
            best_drop = attack(clf, pages, mut_drop, c.donors, vals)[1]
            single5 = (best_drop + u5["all"][S] > t5["all"]).mean()
            single2 = (best_drop + j.u[S] > t_s2).mean()
            if rest:
                Hr = [H[r] for r in rest]
                v2 = forest(seed, oob_score=True, **c.kw_veto).fit(c.A[c.tr][:, Hr], c.ytr)
                sv2 = v2.predict_proba(c.A[:, Hr])[:, 1]
                ref_v = np.sort(v2.oob_decision_function_[:, 1][c.ytr == 0])
                g2 = lambda s: np.searchsorted(ref_v, s) / len(ref_v)
                tv2 = np_threshold((sv2 + u5["veto"])[c.cal], 0.05 * (1 - BETA), DELTA / 2)
                tz2 = np_threshold((np.maximum(j.gb(c.run["all"]), g2(sv2)) + j.u)[c.cal], 0.02, DELTA)
                flag5 = (sv2 + u5["veto"])[S] > tv2
                flag2 = (g2(sv2) + j.u)[S] > tz2
                d5 = flag5 | (best_drop + u5["all"][S] > t5["all_b"])
                d2 = (np.maximum(j.gb(best_drop), g2(sv2)[S]) + j.u[S]) > tz2
                drop = {"5%": (flag5.mean(), d5.mean()), "2%": (flag2.mean(), d2.mean())}
            else:  # F = H: no veto is left, the cascade is the single model
                drop = {"5%": (0.0, single5), "2%": (0.0, single2)}
            for cap in ("5%", "2%"):
                rows.append(dict(data=c.name, seed=seed, cap=cap, F=Fname, size=size, tamper_lower=tam[cap][0],
                                 tamper_upper_sub=tam[cap][1], tamper_lower_sub=tam[cap][2], drop_certified=drop[cap][0], drop_upper=drop[cap][1],
                                 single_F_mutable=single5 if cap == "5%" else single2, f0_certified=f0[cap].mean()))
            print(f"   {c.name} F={Fname} {time.time() - t_sub:.1f}s", flush=True)
    return rows


def main(seeds, datasets, K, per_size=None, out="results_e6.csv"):
    rows = []
    for seed in seeds:
        for name in datasets:
            c = R.ctx(name, seed)
            rows += run_one(c, seed, K, per_size)
            pd.DataFrame(rows).to_csv(out, index=False)
            print("seed", seed, name, "done", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    K = int(a[a.index("--k") + 1]) if "--k" in a else 3
    per_size = int(a[a.index("--per-size") + 1]) if "--per-size" in a else None
    out = a[a.index("--out") + 1] if "--out" in a else "results_e6.csv"
    ds = [a[i + 1] for i, x in enumerate(a) if x == "--data"] or R.NAMES
    skip = {i for i, x in enumerate(a) if x in ("--data", "--k", "--per-size", "--out")} | {i + 1 for i, x in enumerate(a) if x in ("--data", "--k", "--per-size", "--out")}
    main([int(x) for i, x in enumerate(a) if i not in skip] or range(20), ds, K, per_size, out)
