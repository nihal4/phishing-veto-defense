"""
Third defense attempt, diagnosing why defense_ecosystem_gate.py STILL failed
(evasion 99.7%, even slightly worse than the undefended baseline's 98.2%):
simply handing Random Forest more features, including hard-to-fake ones,
does not force it to USE them as a gate. RF (and any sufficiently flexible
learner) is free to find leaves/paths where the cheap content features alone
are sufficient to predict "legitimate" on the training distribution, because
in real data content-feature-looks-good and ecosystem-looks-good are highly
correlated for genuine legitimate sites -- so the model never had to learn
"don't trust content features alone" during ordinary (non-adversarial)
training. This is exactly the shortcut-learning failure mode well documented
in the adversarial ML literature: a flexible model trained only on clean
accuracy will happily rely on the most convenient correlated feature, even
when a harder, causally-grounded feature is available in the same input.

Fix: stop trusting the learned decision boundary alone. Add an explicit,
non-learned OVERRIDE RULE on top of the ML classifier that an attacker cannot
out-optimize through content/URL styling, because it depends only on
features we have already defined as attacker-immutable:

  If the classifier says "legitimate" BUT >=2 of
  {no DNS record, domain not indexed by Google, short registration length,
   young domain age}
  hold, override the decision to "phishing".

This is deliberately simple and auditable (a defense-in-depth rule layered on
an ML classifier, not a new ML model) -- and, crucially, its effectiveness
does not depend on what the attacker does to the 5 attacker-mutable content
features at all, because the override condition never looks at them.
"""
import json
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef

from data import feature_value_sets, load_raw
from attack_blackbox_query import greedy_query_attack

SEED = 0
ECOSYSTEM_FEATURES = ["age_of_domain", "dnsrecord", "domain_registration_length", "google_index"]


class GatedClassifier:
    """Wraps a fitted sklearn classifier; overrides its "legitimate" calls
    to "phishing" when >=min_suspicious of the ecosystem features look
    suspicious (encoded -1 in the UCI scheme for all four of these columns)."""
    def __init__(self, base_clf, eco_idx, min_suspicious=2):
        self.base_clf = base_clf
        self.eco_idx = eco_idx
        self.min_suspicious = min_suspicious

    def predict(self, X):
        base_pred = self.base_clf.predict(X)
        eco = X[:, self.eco_idx]
        suspicious_count = (eco == -1).sum(axis=1)
        override = (base_pred == 0) & (suspicious_count >= self.min_suspicious)
        pred = base_pred.copy()
        pred[override] = 1
        return pred

    def predict_proba(self, X):
        # needed by greedy_query_attack; make overridden cases report
        # confident phishing probability so the attack "sees" the real
        # deployed decision, not just the base model's raw score.
        proba = self.base_clf.predict_proba(X).copy()
        base_pred = self.base_clf.predict(X)
        eco = X[:, self.eco_idx]
        suspicious_count = (eco == -1).sum(axis=1)
        override = (base_pred == 0) & (suspicious_count >= self.min_suspicious)
        proba[override] = [0.0, 1.0]
        return proba


def main():
    art = joblib.load("artifacts_baseline.joblib")
    gwo_mask = art["mask"]
    feature_names = art["feature_names"]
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
    eco_idx = [augmented_names.index(f) for f in ECOSYSTEM_FEATURES]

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

    gated = GatedClassifier(rf_aug, eco_idx, min_suspicious=2)

    pred_clean = gated.predict(X_test_aug)
    clean = dict(accuracy=accuracy_score(y_test, pred_clean), f1=f1_score(y_test, pred_clean),
                 mcc=matthews_corrcoef(y_test, pred_clean))
    print("gated RF clean:", clean)

    phishing_mask_test = (y_test == 1)
    X_adv, evasion_rate, n_q = greedy_query_attack(
        gated, X_test_aug, phishing_mask_test, allowed_values_aug, mutable_mask_aug, max_flips=4
    )
    acc_under_attack = accuracy_score(y_test, gated.predict(X_adv))
    print(f"gated RF robust: evasion_rate={evasion_rate*100:.1f}% "
          f"accuracy_under_attack={acc_under_attack:.4f} avg_queries/sample={n_q/phishing_mask_test.sum():.1f}")

    # Sanity: how many phishing test samples even HAVE weak ecosystem signal
    # to begin with? (the gate can only help on those)
    eco_vals = X_test_aug[phishing_mask_test][:, eco_idx]
    suspicious_counts = (eco_vals == -1).sum(axis=1)
    coverage = (suspicious_counts >= 2).mean()
    print(f"fraction of phishing test samples with >=2 suspicious ecosystem signals (gate coverage): {coverage*100:.1f}%")

    results = dict(
        augmented_features=augmented_names,
        clean=clean,
        robust=dict(evasion_rate=evasion_rate, accuracy_under_attack=float(acc_under_attack)),
        gate_coverage_on_phishing_test_set=float(coverage),
    )
    with open("results_defense_gated.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Saved results_defense_gated.json")


if __name__ == "__main__":
    main()
