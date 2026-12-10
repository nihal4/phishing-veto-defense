"""
Reproduce the target paper's reported pipeline on the real public UCI
Phishing Websites dataset:

  1. 70/15/15 stratified train/val/test split
  2. SMOTE on the training split to balance classes
  3. Binary GWO feature selection (fitness = paper Eq.5) with N=25, T=60
  4. Train RF / SVM / DT on GWO-selected features
  5. Report accuracy/precision/recall/F1/AUC/MCC, ablation vs. no-FS

Outputs results.json (used by later attack/defense scripts) and prints a
summary table comparable to the paper's Table 7 / Table 18.
"""
import json
import time
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, matthews_corrcoef, confusion_matrix,
)
from imblearn.over_sampling import SMOTE

from data import load_raw, split_data
from gwo import binary_gwo_feature_select

SEED = 0


def eval_model(clf, X, y):
    pred = clf.predict(X)
    try:
        proba = clf.predict_proba(X)[:, 1]
        auc = roc_auc_score(y, proba)
    except Exception:
        auc = float("nan")
    return dict(
        accuracy=accuracy_score(y, pred),
        precision=precision_score(y, pred),
        recall=recall_score(y, pred),
        f1=f1_score(y, pred),
        mcc=matthews_corrcoef(y, pred),
        auc=auc,
        confusion_matrix=confusion_matrix(y, pred).tolist(),
    )


def make_models(seed=SEED):
    return {
        "RF": RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1),
        "SVM": SVC(probability=True, kernel="rbf", random_state=seed),
        "DT": DecisionTreeClassifier(random_state=seed),
    }


def main():
    t0 = time.time()
    X, y = load_raw()
    feature_names = X.columns.tolist()
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X.values, y, seed=SEED)

    print(f"train {X_train.shape}, val {X_val.shape}, test {X_test.shape}")

    # SMOTE on training split only (paper: addresses 50k/30k imbalance)
    sm = SMOTE(random_state=SEED)
    X_train_bal, y_train_bal = sm.fit_resample(X_train, y_train)
    print("after SMOTE:", np.bincount(y_train_bal))

    results = {"feature_names": feature_names}

    # --- baseline: no feature selection, all 30 features ---
    results["no_fs"] = {}
    for name, clf in make_models().items():
        clf.fit(X_train_bal, y_train_bal)
        results["no_fs"][name] = eval_model(clf, X_test, y_test)
        print(f"[no-FS] {name}: acc={results['no_fs'][name]['accuracy']:.4f} "
              f"f1={results['no_fs'][name]['f1']:.4f} mcc={results['no_fs'][name]['mcc']:.4f}")

    # --- GWO feature selection ---
    # Wrapper FS evaluates a fresh RF at every candidate mask (25 wolves x 60
    # iters x folds), which is the bottleneck of the whole pipeline. We run
    # the search on a stratified subsample of the balanced training set
    # (a standard practical compromise for wrapper FS) and then fit the final
    # classifiers on the *full* balanced training set with the features GWO
    # selected. This keeps the search faithful to the paper's N=25/T=60
    # configuration while keeping runtime in this environment reasonable.
    rng = np.random.RandomState(SEED)
    sub_n = min(3000, len(X_train_bal))
    idx0 = np.where(y_train_bal == 0)[0]
    idx1 = np.where(y_train_bal == 1)[0]
    take0 = rng.choice(idx0, size=min(sub_n // 2, len(idx0)), replace=False)
    take1 = rng.choice(idx1, size=min(sub_n // 2, len(idx1)), replace=False)
    sub_idx = np.concatenate([take0, take1])
    print(f"\nRunning binary GWO feature selection (N=25, T=60) on a "
          f"{len(sub_idx)}-sample stratified subset of the balanced training "
          f"set (wrapper FS cost scales with N*T*folds*fit-time)...")
    mask, history = binary_gwo_feature_select(
        X_train_bal[sub_idx], y_train_bal[sub_idx],
        n_wolves=25, n_iter=60, seed=SEED, verbose=True,
    )
    selected = [f for f, m in zip(feature_names, mask) if m]
    print(f"\nGWO selected {mask.sum()}/{len(feature_names)} features:", selected)
    results["gwo_mask"] = mask.tolist()
    results["gwo_selected_features"] = selected
    results["gwo_fitness_history"] = history

    Xtr_sel = X_train_bal[:, mask]
    Xte_sel = X_test[:, mask]

    results["gwo"] = {}
    fitted_models = {}
    for name, clf in make_models().items():
        clf.fit(Xtr_sel, y_train_bal)
        fitted_models[name] = clf
        results["gwo"][name] = eval_model(clf, Xte_sel, y_test)
        r = results["gwo"][name]
        print(f"[GWO] {name}: acc={r['accuracy']:.4f} prec={r['precision']:.4f} "
              f"rec={r['recall']:.4f} f1={r['f1']:.4f} mcc={r['mcc']:.4f} auc={r['auc']:.4f}")

    results["timing_sec"] = time.time() - t0
    with open("results_baseline.json", "w") as f:
        json.dump(results, f, indent=2)

    # persist fitted models + mask + splits for the attack/defense stages
    import joblib
    joblib.dump(
        dict(models=fitted_models, mask=mask, feature_names=feature_names,
             X_train=X_train, y_train=y_train, X_train_bal=X_train_bal, y_train_bal=y_train_bal,
             X_val=X_val, y_val=y_val, X_test=X_test, y_test=y_test),
        "artifacts_baseline.joblib",
    )
    print(f"\nDone in {results['timing_sec']:.1f}s. Saved results_baseline.json / artifacts_baseline.joblib")


if __name__ == "__main__":
    main()
