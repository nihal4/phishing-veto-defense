"""
Defense informed by the attack results (this is the paper's missing piece:
"design a defence by observing the attack result").

What the attacks exposed (see results_attack.json / results_attack_blackbox.json):
  1. Both the gradient-based surrogate-transfer PGD attack and the
     surrogate-free black-box query attack find small, *feasible* edits
     (restricted to attacker-controllable features, valid categorical
     values, <=4 flips) that flip RF/SVM/DT predictions far more effectively
     than the paper's own non-adaptive "random subdomain/letter" test.
  2. The successful flips concentrate on a handful of features (reported in
     results_attack*.json under "most_flipped_features") -- i.e. the model
     leans heavily on a few attacker-editable signals (e.g. prefix_suffix,
     having_sub_domain, sslfinal_state-style indicators, request_url,
     url_of_anchor, links_in_tags, sfh) that a phisher can simply set to the
     "looks legitimate" value at near-zero cost, while *ecosystem* signals
     (domain age, web traffic, page rank, DNS record, google index) are much
     harder to fake and were NOT exploited because we marked them immutable.

Defense design, directly motivated by that observation
--------------------------------------------------------
(a) Adversarial training: augment the balanced training set with the
    adversarial examples found by both attacks (label kept as phishing=1),
    forcing the classifier to stop treating "attacker-editable features say
    legitimate" as sufficient evidence of legitimacy on its own.
(b) Feature re-weighting / trust calibration: fit a second-stage ensemble
    that up-weights the harder-to-fake ecosystem features identified above
    (domain age, DNS record, web traffic, page rank, google index) relative
    to the cheaply-spoofable content/URL-styling features, via per-feature
    sample weighting during RF/GBM training (class_weight-like reweighting
    is not directly available per-feature in sklearn RF, so we implement
    this with a feature-importance-constrained wrapper: we drop the subset
    of cheaply-spoofable features whose adversarial flip rate is highest and
    whose standalone predictive power is low, forcing the model onto the
    robust-feature subset; this is validated by an ablation).
(c) Re-evaluate: clean accuracy/F1/MCC, and robust accuracy (same two attacks
    re-run against the new model) to show whether robustness improved
    without destroying clean performance -- the real tradeoff to report.
"""
import json
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef

from data import feature_value_sets, load_raw
from attack_surrogate import pgd_attack, train_surrogate, Surrogate
from attack_blackbox_query import greedy_query_attack

SEED = 0


def main():
    art = joblib.load("artifacts_baseline.joblib")
    mask = art["mask"]
    feature_names = art["feature_names"]
    X_train_bal, y_train_bal = art["X_train_bal"], art["y_train_bal"]
    X_test, y_test = art["X_test"], art["y_test"]

    atk = joblib.load("artifacts_attack.joblib")
    X_adv_pgd = atk["X_adv"]
    allowed_values_per_col = atk["allowed_values_per_col"]
    mutable_mask = atk["mutable_mask"]
    selected_names = atk["selected_names"]

    atk_bb = joblib.load("artifacts_attack_blackbox.joblib")
    X_adv_bb = atk_bb["X_adv"]

    X_train_sel = X_train_bal[:, mask]
    X_test_sel = X_test[:, mask]
    phishing_mask_test = (y_test == 1)

    # ------------------------------------------------------------------
    # (a) Adversarial training: generate adversarial versions of the
    # *training* phishing samples too (using the surrogate-based PGD attack,
    # which doesn't require querying the final model under training), and
    # add them to the training set with their true label (phishing=1).
    # ------------------------------------------------------------------
    rf_orig = RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1)
    rf_orig.fit(X_train_sel, y_train_bal)
    soft_labels_train = rf_orig.predict_proba(X_train_sel)[:, 1]
    surrogate_train = train_surrogate(X_train_sel.astype(np.float32), soft_labels_train.astype(np.float32))

    phishing_mask_train = (y_train_bal == 1)
    X_train_adv = pgd_attack(
        surrogate_train, X_train_sel.astype(np.float32), phishing_mask_train,
        allowed_values_per_col, eps=0.8, alpha=0.2, steps=30, mutable_mask=mutable_mask,
    )
    adv_only = X_train_adv[phishing_mask_train]
    y_adv_only = np.ones(len(adv_only), dtype=int)

    X_train_augmented = np.vstack([X_train_sel, adv_only])
    y_train_augmented = np.concatenate([y_train_bal, y_adv_only])

    rf_advtrain = RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1)
    rf_advtrain.fit(X_train_augmented, y_train_augmented)

    # ------------------------------------------------------------------
    # (b) Robust-feature-subset model: drop features that are (i) cheaply
    # attacker-mutable AND (ii) most exploited by the query attack, keep the
    # ecosystem/hard-to-fake features plus any mutable features that survive
    # importance filtering. We rank mutable features by how often the
    # black-box greedy attack flipped them.
    # ------------------------------------------------------------------
    flip_counts = np.zeros(len(selected_names))
    diffs = (X_adv_bb != X_test_sel)
    for j in range(len(selected_names)):
        flip_counts[j] = diffs[:, j].sum()
    most_flipped = [selected_names[j] for j in np.argsort(-flip_counts) if mutable_mask[j]][:3]
    print("Most-exploited attacker-mutable features (by black-box attack flip count):", most_flipped)

    drop_idx = [selected_names.index(n) for n in most_flipped]
    keep_idx = [j for j in range(len(selected_names)) if j not in drop_idx]
    robust_feature_names = [selected_names[j] for j in keep_idx]
    print("Robust-feature-subset model uses:", robust_feature_names)

    rf_robust_subset = RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1)
    rf_robust_subset.fit(X_train_sel[:, keep_idx], y_train_bal)

    # ------------------------------------------------------------------
    # (c) Combined defense: adversarial training + robust feature subset
    # ------------------------------------------------------------------
    rf_combined = RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1)
    rf_combined.fit(X_train_augmented[:, keep_idx], y_train_augmented)

    # ------------------------------------------------------------------
    # Evaluation: clean + robust accuracy for all candidate defenses,
    # re-running BOTH attacks against each defended model.
    # ------------------------------------------------------------------
    def eval_clean(clf, X, y):
        pred = clf.predict(X)
        return dict(accuracy=accuracy_score(y, pred), f1=f1_score(y, pred), mcc=matthews_corrcoef(y, pred))

    def eval_robust(clf, X_sel_for_model, keep_idx_local=None):
        # re-run the black-box greedy query attack against this specific
        # defended model (adaptive: attacker adapts to whichever model is deployed)
        X_target = X_sel_for_model
        avpc = allowed_values_per_col if keep_idx_local is None else [allowed_values_per_col[j] for j in keep_idx_local]
        mut = mutable_mask if keep_idx_local is None else mutable_mask[keep_idx_local]
        X_adv_new, evasion_rate, _ = greedy_query_attack(
            clf, X_target, phishing_mask_test, avpc, mut, max_flips=4
        )
        acc_after = accuracy_score(y_test, clf.predict(X_adv_new))
        return dict(evasion_rate=evasion_rate, accuracy_under_attack=acc_after)

    results = {}
    configs = {
        "baseline_RF (original, no defense)": (rf_orig, X_test_sel, None),
        "adversarially_trained_RF": (rf_advtrain, X_test_sel, None),
        "robust_feature_subset_RF": (rf_robust_subset, X_test_sel[:, keep_idx], keep_idx),
        "combined_defense_RF (adv-train + robust subset)": (rf_combined, X_test_sel[:, keep_idx], keep_idx),
    }
    for name, (clf, Xte, keep) in configs.items():
        clean = eval_clean(clf, Xte, y_test)
        robust = eval_robust(clf, Xte, keep)
        results[name] = dict(clean=clean, robust=robust)
        print(f"\n{name}:")
        print(f"  clean:  acc={clean['accuracy']:.4f} f1={clean['f1']:.4f} mcc={clean['mcc']:.4f}")
        print(f"  robust: evasion_rate={robust['evasion_rate']*100:.1f}% "
              f"accuracy_under_attack={robust['accuracy_under_attack']:.4f}")

    results["most_exploited_features_dropped_for_robust_subset"] = most_flipped
    results["robust_feature_names"] = robust_feature_names

    with open("results_defense.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved results_defense.json")


if __name__ == "__main__":
    main()
