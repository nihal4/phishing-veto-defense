"""
Recall ceiling R*(alpha) of paper Proposition 3, estimated with a lookup-table detector on the hard-to-fake features.

Cells = value combinations of the hard features (UCI: the 3-valued features as they are; Hannousse: each feature mapped
to the nearest of its 7 training quantiles, the grid the attack uses). Cells are ranked by smoothed phishing rate on the
TRAIN split, added in order while the legitimate share of the VALIDATION split stays <= alpha, and scored on TEST.
'recall' is realised (needs only held-out rows, a lower estimate of R*); 'oracle' ranks cells with the TEST labels and fills the last
cell fractionally, an upper estimate of R* on that split.
Same splits as run_np.py (rows come from runs/*.npz). Writes results_ceiling.csv.

    python3 ceiling_recall.py
"""
import sys

import numpy as np
import pandas as pd

from data import load_raw
from final_hannousse import DATA, VETOES
import hsplit
from run_np import ALPHAS, DELTA, HARD, RUNS, np_threshold

SEEDS = range(20)
BINS = int(sys.argv[1]) if len(sys.argv) > 1 else 7  # quantile bins per hard feature on Hannousse (7 = the paper's grid)


def cell_ids(A, grids):
    idx = np.stack([np.abs(A[:, [k]] - g[None, :]).argmin(1) for k, g in enumerate(grids)], 1)
    return np.ravel_multi_index(idx.T, [len(g) for g in grids])


def lookup(cells, y, tr, va, te, alpha):
    n_cell = cells.max() + 1
    n1 = np.bincount(cells[tr][y[tr] == 1], minlength=n_cell)
    n = np.bincount(cells[tr], minlength=n_cell)
    order = np.argsort(-(n1 + 0.5) / (n + 1))
    legit_va = np.bincount(cells[va][y[va] == 0], minlength=n_cell) / (y[va] == 0).sum()
    keep = np.cumsum(legit_va[order]) <= alpha
    flagged = np.zeros(n_cell, bool)
    flagged[order[: np.argmin(keep) if not keep.all() else n_cell]] = True
    f = flagged[cells[te]]
    return f[y[te] == 1].mean(), f[y[te] == 0].mean(), int(flagged.sum())


def oracle(cells, y, te, alpha):
    """Upper bound R*(alpha) on the test split: cells ranked by their TEST phishing/legitimate ratio, with the last cell
    included fractionally (an LP relaxation, so it can only overestimate the best deterministic set)."""
    n_cell = cells.max() + 1
    p = np.bincount(cells[te][y[te] == 1], minlength=n_cell) / (y[te] == 1).sum()
    q = np.bincount(cells[te][y[te] == 0], minlength=n_cell) / (y[te] == 0).sum()
    o = np.lexsort((-p, q / np.maximum(p, 1e-12)))  # ascending q/p, i.e. descending likelihood ratio
    o = o[p[o] + q[o] > 0]
    fp, tp = np.r_[0, np.cumsum(q[o])], np.r_[0, np.cumsum(p[o])]
    return float(np.interp(alpha, fp, tp))


def main():
    X, y_uci = load_raw()
    names_uci = list(X.columns)
    d = pd.read_csv(DATA)
    y_h = (d.status == "phishing").astype(int).values
    frame = d.drop(columns=["url", "status", "web_traffic"])
    names_h, A_h = list(frame.columns), frame.values.astype(float)
    A_h = hsplit.coarsen(names_h, A_h)
    keep = ~X.assign(_y=y_uci).duplicated().values
    out = []
    for seed in SEEDS:
        for name in ("uci", "ucidedup", "hannousse-age+rank", "hannousse-age+rank+index"):
            run = np.load(RUNS / f"{name}_{seed}.npz")
            va, te = run["va"], run["te"]
            if name.startswith("uci"):
                rows = np.arange(len(y_uci)) if name == "uci" else np.where(keep)[0]
                y, A, cols = y_uci, X.values, [names_uci.index(f) for f in HARD]
                grids = [np.unique(A[:, j]) for j in cols]
            else:
                rows = np.arange(len(y_h))
                y, A = y_h, A_h
                cols = [names_h.index(f) for f in VETOES[name.split("-", 1)[1]]]
            tr = np.setdiff1d(rows, np.r_[va, te])
            if not name.startswith("uci"):  # whole years make the signals discrete: use every observed value, as on UCI
                grids = [np.unique(A[:, j]) if hsplit.YEARS else np.unique(np.quantile(A[tr, j], np.linspace(0, 1, BINS), method="nearest"))
                         for j in cols]
            cells = cell_ids(A[:, cols], grids)
            coarse = cells if name.startswith("uci") else cell_ids(
                A[:, cols], [np.unique(np.quantile(A[tr, j], np.linspace(0, 1, 7), method="nearest")) for j in cols])
            n1 = np.bincount(cells[tr][y[tr] == 1], minlength=cells.max() + 1)
            score = ((n1 + 0.5) / (np.bincount(cells[tr], minlength=cells.max() + 1) + 1))[cells]
            score = score + np.random.RandomState(seed).uniform(0, 1e-9, len(y))
            for alpha in ALPHAS:
                r, fpr, n_cells = lookup(cells, y, tr, va, te, alpha)
                out.append(dict(data=name, alpha=alpha, seed=seed, recall=r, fpr=fpr, cells=n_cells, oracle=oracle(cells, y, te, alpha),
                                oracle7=oracle(coarse, y, te, alpha),
                                np_recall=(score[te[y[te] == 1]] > np_threshold(score[va[y[va] == 0]], alpha, DELTA)).mean()))
        print("seed", seed, flush=True)
    df = pd.DataFrame(out)
    df.to_csv("results_ceiling.csv" if BINS == 7 else f"results_ceiling_b{BINS}.csv", index=False)
    print(df.groupby(["data", "alpha"])[["recall", "np_recall", "oracle7", "oracle", "fpr"]].mean().round(3))


if __name__ == "__main__":
    main()
