"""
Surrogate-free adaptive attack: a zeroth-order (gradient-estimate) attack
run directly against the black-box RF, with no surrogate model at all.

This matters as a second, independent line of evidence alongside
attack_surrogate.py: it shows the ensemble is breakable even by an attacker
who can only *query* the deployed Chrome extension (predict_proba on crafted
pages) and has no access to training data to build a surrogate -- the
threat model closest to "attacker vs. a shipped browser extension".

Method: coordinate-wise finite-difference gradient estimate (a simple,
well-known NES/SPSA-style zeroth-order estimator) of the RF's P(phishing)
w.r.t. each attacker-mutable feature, restricted to the feature's real valid
alphabet, used to greedily flip the single feature that most reduces
P(phishing) at each step (bounded budget = number of allowed flips). This is
"adaptive" because it is built directly against this specific model's
decision function via queries, and respects the same feasibility constraint
(mutable-features-only, valid categorical alphabet) as the gradient-based
surrogate attack.
"""
import json
import numpy as np
import joblib

from data import feature_value_sets, load_raw

SEED = 0


def greedy_query_attack(rf, X_sel, phishing_mask, allowed_values_per_col,
                         mutable_mask, max_flips=4):
    X_adv = X_sel.copy()
    idx = np.where(phishing_mask)[0]
    n_evasions = 0
    total_queries = 0
    for i in idx:
        x = X_adv[i].copy()
        for flip in range(max_flips):
            base_p = rf.predict_proba(x.reshape(1, -1))[0, 1]
            total_queries += 1
            if base_p < 0.5:
                n_evasions += 1
                break
            best_gain, best_j, best_v = 0.0, None, None
            for j in np.where(mutable_mask)[0]:
                for v in allowed_values_per_col[j]:
                    if v == x[j]:
                        continue
                    x_try = x.copy()
                    x_try[j] = v
                    p = rf.predict_proba(x_try.reshape(1, -1))[0, 1]
                    total_queries += 1
                    gain = base_p - p
                    if gain > best_gain:
                        best_gain, best_j, best_v = gain, j, v
            if best_j is None:
                break
            x[best_j] = best_v
        X_adv[i] = x
    evasion_rate = n_evasions / max(1, len(idx))
    return X_adv, evasion_rate, total_queries


def main():
    art = joblib.load("artifacts_baseline.joblib")
    models = art["models"]
    mask = art["mask"]
    feature_names = art["feature_names"]
    X_test, y_test = art["X_test"], art["y_test"]

    X, _ = load_raw()
    value_sets = feature_value_sets(X)
    selected_names = [f for f, m in zip(feature_names, mask) if m]
    allowed_values_per_col = [value_sets[f] for f in selected_names]

    NOT_ATTACKER_CONTROLLED = {
        "web_traffic", "page_rank", "google_index", "dnsrecord",
        "age_of_domain", "domain_registration_length", "statistical_report",
        "links_pointing_to_page",
    }
    mutable_mask = np.array([n not in NOT_ATTACKER_CONTROLLED for n in selected_names])

    X_test_sel = X_test[:, mask]
    phishing_mask = (y_test == 1)
    rf = models["RF"]

    clean_acc = {m: float((models[m].predict(X_test_sel) == y_test).mean()) for m in models}
    print("clean accuracy:", clean_acc)

    X_adv, evasion_rate, n_queries = greedy_query_attack(
        rf, X_test_sel, phishing_mask, allowed_values_per_col, mutable_mask, max_flips=4
    )
    print(f"query-only black-box attack (<=4 feature flips/sample): "
          f"phishing-evasion rate against RF = {evasion_rate*100:.1f}%, "
          f"avg queries/sample ~= {n_queries/phishing_mask.sum():.1f}")

    transfer_acc = {m: float((models[m].predict(X_adv) == y_test).mean()) for m in models}
    print("accuracy on adversarial set, per model (transfer from RF-targeted attack):", transfer_acc)

    results = dict(
        clean_accuracy=clean_acc,
        blackbox_rf_evasion_rate=evasion_rate,
        avg_queries_per_sample=n_queries / int(phishing_mask.sum()),
        transfer_accuracy=transfer_acc,
        mutable_features=[n for n, m in zip(selected_names, mutable_mask) if m],
    )
    with open("results_attack_blackbox.json", "w") as f:
        json.dump(results, f, indent=2)
    joblib.dump(dict(X_adv=X_adv), "artifacts_attack_blackbox.joblib")
    print("Saved results_attack_blackbox.json / artifacts_attack_blackbox.joblib")


if __name__ == "__main__":
    main()
