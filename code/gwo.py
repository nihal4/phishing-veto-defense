"""
Binary Grey Wolf Optimizer (GWO) for wrapper-based feature selection,
reproducing the mechanism described in the target paper:

  - population of N "wolves", each a binary mask over the feature set
  - fitness(S) = w1*(1 - F1(S)) + w2*(|S|/|F|)      (paper Eq. 5)
    (we also expose the MCC-regularized variant from Eq. 9,
     J(S) = MCC(S) - lambda*|S|/|F|, used in "Evaluation with MCC" section)
  - position update via alpha/beta/delta wolves (paper Eqs. 3-4)
  - default N=25, T=60 (paper's chosen, justified configuration)

This is a faithful, independent reimplementation from the paper's equations
and prose (no code was published in the paper or its empty GitHub repo).
"""
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, matthews_corrcoef


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def binary_gwo_feature_select(
    X, y, n_wolves=25, n_iter=60, w1=0.9, w2=0.1, lam=None,
    cv_folds=2, seed=0, min_features=3, verbose=False, fitness_n_estimators=20,
):
    """
    Returns: best_mask (bool array over columns), history (list of best fitness per iter)
    If lam is not None, uses the MCC-regularized objective J(S)=MCC(S)-lam*|S|/|F|
    (maximize). Otherwise uses paper's Eq.5 fitness (minimize).
    """
    rng = np.random.RandomState(seed)
    n_features = X.shape[1]
    X = np.asarray(X)
    y = np.asarray(y)

    def fitness(mask):
        if mask.sum() < min_features:
            return 1e6 if lam is None else -1e6
        skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
        scores_f1, scores_mcc = [], []
        for tr_idx, va_idx in skf.split(X, y):
            clf = RandomForestClassifier(n_estimators=fitness_n_estimators, random_state=seed, n_jobs=-1)
            clf.fit(X[tr_idx][:, mask], y[tr_idx])
            pred = clf.predict(X[va_idx][:, mask])
            scores_f1.append(f1_score(y[va_idx], pred))
            scores_mcc.append(matthews_corrcoef(y[va_idx], pred))
        f1 = float(np.mean(scores_f1))
        mcc = float(np.mean(scores_mcc))
        frac = mask.sum() / n_features
        if lam is None:
            return w1 * (1 - f1) + w2 * frac  # minimize
        else:
            return -(mcc - lam * frac)  # minimize negative of J(S)

    # init: continuous positions in [0,1]^d, binarize via sigmoid + threshold 0.5
    positions = rng.uniform(-1, 1, size=(n_wolves, n_features))
    masks = _sigmoid(positions) > 0.5
    fit = np.array([fitness(m) for m in masks])

    order = np.argsort(fit)
    alpha, beta, delta = positions[order[0]].copy(), positions[order[1]].copy(), positions[order[2]].copy()
    alpha_fit = fit[order[0]]
    history = [alpha_fit]

    for t in range(n_iter):
        a = 2 - 2 * t / max(1, n_iter - 1)  # linearly decreases 2 -> 0
        for i in range(n_wolves):
            new_pos = np.zeros(n_features)
            for lead, w in ((alpha, 1), (beta, 1), (delta, 1)):
                r1, r2 = rng.rand(n_features), rng.rand(n_features)
                A = 2 * a * r1 - a
                C = 2 * r2
                D = np.abs(C * lead - positions[i])
                new_pos += lead - A * D
            positions[i] = new_pos / 3.0

        masks = _sigmoid(positions) > 0.5
        fit = np.array([fitness(m) for m in masks])
        order = np.argsort(fit)
        if fit[order[0]] < alpha_fit:
            alpha_fit = fit[order[0]]
            alpha = positions[order[0]].copy()
        beta = positions[order[1]].copy()
        delta = positions[order[2]].copy()
        history.append(alpha_fit)
        if verbose and t % 10 == 0:
            print(f"iter {t}: best fitness {alpha_fit:.4f}, kept {(_sigmoid(alpha)>0.5).sum()}/{n_features}")

    best_mask = _sigmoid(alpha) > 0.5
    if best_mask.sum() < min_features:
        # safety fallback: keep top-k by |alpha| if degenerate
        idx = np.argsort(-np.abs(alpha))[:min_features]
        best_mask = np.zeros(n_features, dtype=bool)
        best_mask[idx] = True
    return best_mask, history
