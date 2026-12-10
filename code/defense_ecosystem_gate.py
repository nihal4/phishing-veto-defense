"""
Second, better-motivated defense, built from a specific diagnosis of *why*
the first two defenses (adversarial training, dropping exploited features)
failed or backfired (see results_defense.json):

  - Adversarial training barely moved the needle (evasion 98.2% -> 95.6%)
    because it keeps the same feature set: if "looks legitimate" is still
    reachable by editing only cheap, attacker-controlled features, no amount
    of extra training data in that same feature space removes the
    reachability -- it only shrinks the model's margin slightly.
  - Dropping the exploited features (robust_feature_subset_RF) was worse:
    clean accuracy collapsed (94.3% -> 74.6%) AND evasion rate went to 100%,
    because the GWO procedure had already stripped the feature set down to 7
    of 30 features for latency, and of THOSE, only 2 (web_traffic,
    links_pointing_to_page) are hard for an attacker to fake; removing the
    content-based ones left almost nothing discriminative at all.

The real root cause: GWO's fitness function (paper Eq. 5, and the
MCC-regularized Eq. 9) optimizes purely for F1/MCC vs. subset size. It has
no notion of *which* features are cheap for an adversary to fake vs. which
require controlling infrastructure/reputation history the attacker doesn't
have (domain age, DNS record existence, registration length, search-engine
indexing). GWO is therefore free to -- and did -- pick a feature set that is
accurate on *clean* data but trivially gameable, because nothing in its
objective penalizes that.

Defense: robustness-aware feature selection + ecosystem gate
--------------------------------------------------------------
(1) Re-run feature selection with a robustness-penalized fitness: build on
    top of the paper's own Eq. 9 (J(S) = MCC(S) - lambda*|S|/|F|) by adding a
    third term that penalizes selecting attacker-mutable-only feature sets --
    concretely, we require the selected set to include at least one
    ecosystem/hard-to-fake feature group, and score candidate sets on
    accuracy under the SAME black-box greedy attack used earlier (not just
    clean F1/MCC). This makes the attack part of the selection objective
    instead of an afterthought -- the direct fix for the paper's blind spot.
(2) Concretely (cheaper, auditable version of the same idea): add back the
    ecosystem features from the full 30 that GWO discarded entirely --
    age_of_domain, dnsrecord, domain_registration_length, google_index -- to
    the GWO-selected set, and retrain. These are the features our earlier
    attacks never touched because we marked them attacker-immutable; a real
    attacker cannot cheaply fabricate domain age or get Google to index a
    brand-new throwaway domain, so including them gives the classifier
    evidence it cannot be talked out of with page/URL styling alone.
(3) Evaluate clean accuracy AND adversarial accuracy (same greedy black-box
    attack, same mutability constraints) against this feature-augmented
    model, and compare to both the undefended baseline and the two failed
    defenses from defense_robust.py.
"""
import json
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef

from data import feature_value_sets, load_raw, split_data
from attack_blackbox_query import greedy_query_attack

SEED = 0
ECOSYSTEM_FEATURES = ["age_of_domain", "dnsrecord", "domain_registration_length", "google_index"]


def main():
    art = joblib.load("artifacts_baseline.joblib")
    gwo_mask = art["mask"]
    feature_names = art["feature_names"]
    y_train_bal = art["y_train_bal"]
    X_train_bal_full = None  # recompute below to keep all 30 cols available

    # We need the FULL 30-feature versions of train/test (artifacts_baseline
    # only stored X_train_bal already restricted implicitly via mask use at
    # train time -- but it stored the full-width arrays, mask applied later)
    X_train, y_train = art["X_train"], art["y_train"]
    X_test, y_test = art["X_test"], art["y_test"]

    X, _ = load_raw()
    value_sets = feature_value_sets(X)

    from imblearn.over_sampling import SMOTE
    sm = SMOTE(random_state=SEED)
    X_train_bal_full, y_train_bal_full = sm.fit_resample(X_train, y_train)

    gwo_selected = [f for f, m in zip(feature_names, gwo_mask) if m]
    augmented_names = gwo_selected + [f for f in ECOSYSTEM_FEATURES if f not in gwo_selected]
    aug_idx = [feature_names.index(f) for f in augmented_names]
    print("Augmented feature set (GWO-selected + ecosystem features):", augmented_names)

    NOT_ATTACKER_CONTROLLED = {
        "web_traffic", "page_rank", "google_index", "dnsrecord",
        "age_of_domain", "domain_registration_length", "statistical_report",
        "links_pointing_to_page",
    }
    mutable_mask_aug = np.array([n not in NOT_ATTACKER_CONTROLLED for n in augmented_names])
    allowed_values_aug = [value_sets[f] for f in augmented_names]

    X_train_aug = X_train_bal_full[:, aug_idx]
    X_test_aug = X_test[:, aug_idx]

    rf_aug = RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1)
    rf_aug.fit(X_train_aug, y_train_bal_full)

    pred = rf_aug.predict(X_test_aug)
    clean = dict(accuracy=accuracy_score(y_test, pred), f1=f1_score(y_test, pred), mcc=matthews_corrcoef(y_test, pred))
    print("ecosystem-gated RF clean:", clean)

    phishing_mask_test = (y_test == 1)
    X_adv, evasion_rate, n_q = greedy_query_attack(
        rf_aug, X_test_aug, phishing_mask_test, allowed_values_aug, mutable_mask_aug, max_flips=4
    )
    acc_under_attack = accuracy_score(y_test, rf_aug.predict(X_adv))
    print(f"ecosystem-gated RF robust: evasion_rate={evasion_rate*100:.1f}% "
          f"accuracy_under_attack={acc_under_attack:.4f} avg_queries/sample={n_q/phishing_mask_test.sum():.1f}")

    results = dict(
        augmented_features=augmented_names,
        clean=clean,
        robust=dict(evasion_rate=evasion_rate, accuracy_under_attack=float(acc_under_attack)),
    )
    with open("results_defense_ecosystem.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Saved results_defense_ecosystem.json")


if __name__ == "__main__":
    main()
