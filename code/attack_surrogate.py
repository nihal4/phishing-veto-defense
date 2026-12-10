"""
Gradient-based adaptive attack against the reproduced GWO+RF/SVM/DT defense.

The paper's own robustness check (section "Robustness against adversarial
attacks") only tries NON-adaptive, attacker-blind perturbations: "adding
random subdomains or changing letters" on real URLs, and reports a modest
1.8% accuracy drop for Random Forest. That is not an adaptive attack -- it
never uses gradient information or any knowledge of the model, so it is a
weak lower bound on what a real adversary who has read this paper (or who
can query the deployed extension) could do.

Gap this script targets
------------------------
RF / SVM(RBF) / DT are not differentiable, so there is no direct gradient to
follow. We use the standard transfer-attack recipe for this exact situation:

  1. Train a differentiable surrogate (a small MLP) on the *same* GWO-selected
     feature space, supervised by the *target ensemble's* predictions (a model
     extraction / Jacobian-based augmentation style surrogate -- the standard
     setup in Papernot et al. 2017 black-box attacks), not the ground-truth
     labels. This is "adaptive" in the precise sense used in the adversarial
     ML literature: the attack is built with knowledge of (an approximation
     of) the defense's decision surface, rather than being defense-agnostic.
  2. Run gradient-based PGD/FGSM on the surrogate in a *continuous relaxation*
     of the feature space, respecting a per-feature L_inf budget.
  3. Project back onto the real, valid discrete feature alphabet used by the
     dataset (each UCI phishing feature only takes values in {-1,0,1} or
     {-1,1}) -- an attacker cannot set "url_length = 0.37", only one of its
     real categorical states, so projection is required for the perturbation
     to correspond to an actual, realizable phishing URL/page.
  4. Transfer the resulting adversarial examples to the black-box RF/SVM/DT
     and measure the real accuracy drop, compared against the paper's 1.8%.

We also report a query-only, zeroth-order (gradient-estimate) attack directly
against the black-box RF in attack_blackbox_query.py for a surrogate-free
adaptive baseline.
"""
import json
import numpy as np
import joblib
import torch
import torch.nn as nn

from data import feature_value_sets, load_raw

SEED = 0
torch.manual_seed(SEED)


class Surrogate(nn.Module):
    def __init__(self, d, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_surrogate(X_sel, soft_labels, epochs=200, lr=1e-3):
    """soft_labels: target ensemble's predicted P(phishing) on X_sel (model
    extraction via label/probability queries -- what an attacker who can
    query the deployed Chrome extension would collect)."""
    Xt = torch.tensor(X_sel, dtype=torch.float32)
    yt = torch.tensor(soft_labels, dtype=torch.float32)
    model = Surrogate(X_sel.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss()
    for ep in range(epochs):
        opt.zero_grad()
        logits = model(Xt)
        loss = lossf(logits, yt)
        loss.backward()
        opt.step()
    with torch.no_grad():
        fidelity = ((torch.sigmoid(model(Xt)) > 0.5).float() == (yt > 0.5).float()).float().mean().item()
    print(f"surrogate train loss {loss.item():.4f}, fidelity to target ensemble labels: {fidelity:.4f}")
    return model


def project_to_valid(x_cont, allowed_values_per_col):
    """Project each continuous feature value to its nearest *actually
    realizable* categorical value for that column (e.g. {-1,0,1})."""
    x_proj = np.zeros_like(x_cont)
    for j, vals in enumerate(allowed_values_per_col):
        vals = np.array(vals)
        col = x_cont[:, j]
        # nearest neighbor projection, vectorized
        d = np.abs(col[:, None] - vals[None, :])
        x_proj[:, j] = vals[np.argmin(d, axis=1)]
    return x_proj


def pgd_attack(model, X0, y_true_phishing_mask, allowed_values_per_col,
               eps=0.6, alpha=0.15, steps=20, mutable_mask=None):
    """
    Untargeted PGD in continuous relaxation: push phishing-labeled examples
    (y=1) toward the "legitimate" decision region (logit < 0), i.e. evasion --
    the realistic attacker goal (make a phishing page classify as legitimate).

    eps: L_inf budget per feature in the *raw categorical scale* (features are
    already in {-1,0,1}, so eps~0.6-1.0 lets the continuous iterate cross
    between adjacent categorical levels before projection).
    mutable_mask: boolean array, True for features the attacker can actually
    control. We restrict perturbations to attacker-controllable features only
    (e.g. a phisher can control their own URL/domain/page layout choices --
    "abnormal_url", "having_sub_domain", "prefix_suffix", "sslfinal_state"-ish
    styling, favicon, request_url/links_in_tags/sfh page composition -- but
    NOT third-party signals like "web_traffic", "page_rank", "google_index",
    "dnsrecord", "age_of_domain", "domain_registration_length" which are
    determined by ecosystem history/infrastructure, not by editing a page).
    This is the crucial "adaptive" ingredient missing from the paper's own
    robustness test, which perturbed URLs with no feasibility constraints
    stated at all.
    """
    X0 = X0.copy()
    idx = np.where(y_true_phishing_mask)[0]
    if len(idx) == 0:
        return X0
    X = X0[idx].copy()
    if mutable_mask is None:
        mutable_mask = np.ones(X.shape[1], dtype=bool)
    x_adv = torch.tensor(X, dtype=torch.float32, requires_grad=True)
    x_orig = torch.tensor(X, dtype=torch.float32)
    mut = torch.tensor(mutable_mask.astype(np.float32))

    for step in range(steps):
        if x_adv.grad is not None:
            x_adv.grad.zero_()
        logits = model(x_adv)
        # we want to DECREASE logit (push toward "legitimate"=0) for phishing
        # examples -> minimize logits.sum() -> ascend -(-logits) = descend logits
        loss = logits.sum()
        loss.backward()
        with torch.no_grad():
            grad = x_adv.grad
            step_dir = -torch.sign(grad) * mut  # move to decrease logits, only on mutable feats
            x_adv_new = x_adv + alpha * step_dir
            # project to L_inf ball around original
            x_adv_new = torch.max(torch.min(x_adv_new, x_orig + eps), x_orig - eps)
            x_adv.data = x_adv_new

    x_adv_np = x_adv.detach().numpy()
    x_adv_valid = project_to_valid(x_adv_np, allowed_values_per_col)
    # enforce immutable features stay exactly at original value post-projection
    x_adv_valid[:, ~mutable_mask] = X[:, ~mutable_mask]
    X0[idx] = x_adv_valid
    return X0


def main():
    art = joblib.load("artifacts_baseline.joblib")
    models = art["models"]  # dict RF/SVM/DT fitted on GWO-selected features
    mask = art["mask"]
    feature_names = art["feature_names"]
    X_test, y_test = art["X_test"], art["y_test"]

    X, y_all = load_raw()
    value_sets = feature_value_sets(X)
    selected_names = [f for f, m in zip(feature_names, mask) if m]
    allowed_values_per_col = [value_sets[f] for f in selected_names]

    X_test_sel = X_test[:, mask]

    # Features an attacker genuinely controls when crafting a phishing
    # page/URL (page content, own domain string choices, SSL/cert choice,
    # etc.) vs. features that reflect third-party/ecosystem signals the
    # attacker cannot directly set at will.
    NOT_ATTACKER_CONTROLLED = {
        "web_traffic", "page_rank", "google_index", "dnsrecord",
        "age_of_domain", "domain_registration_length", "statistical_report",
        "links_pointing_to_page",
    }
    mutable_mask = np.array([n not in NOT_ATTACKER_CONTROLLED for n in selected_names])
    print("selected features:", selected_names)
    print("attacker-mutable subset:", [n for n, m in zip(selected_names, mutable_mask) if m])

    # --- 1. Model extraction: query the RF ensemble for soft labels on the
    # (unlabeled, from the attacker's view) test set to train the surrogate ---
    rf = models["RF"]
    soft_labels = rf.predict_proba(X_test_sel)[:, 1]
    surrogate = train_surrogate(X_test_sel.astype(np.float32), soft_labels.astype(np.float32))

    # --- 2. Paper's own (non-adaptive) baseline attack for comparison: ---
    # random single-feature flips with no gradient / no model knowledge,
    # mirroring "adding random subdomains or changing letters" with no
    # optimization behind it.
    rng = np.random.RandomState(SEED)
    results = {"selected_features": selected_names, "mutable_features": [n for n, m in zip(selected_names, mutable_mask) if m]}

    def accuracy_drop(X_adv, name):
        out = {}
        for mname, m in models.items():
            pred = m.predict(X_adv)
            acc = (pred == y_test).mean()
            out[mname] = acc
        print(f"[{name}] test accuracy per model:", out)
        return out

    clean_acc = accuracy_drop(X_test_sel, "clean (no attack)")
    results["clean_accuracy"] = clean_acc

    # naive random perturbation baseline (paper-style, non-adaptive)
    phishing_mask = (y_test == 1)
    X_naive = X_test_sel.copy()
    idx = np.where(phishing_mask)[0]
    for i in idx:
        j = rng.choice(np.where(mutable_mask)[0])
        vals = allowed_values_per_col[j]
        X_naive[i, j] = rng.choice(vals)
    naive_acc = accuracy_drop(X_naive, "naive random single-feature flip (paper-style)")
    results["naive_random_attack_accuracy"] = naive_acc

    # --- 3. Our gradient-based adaptive PGD attack via the surrogate ---
    X_adv = pgd_attack(
        surrogate, X_test_sel.astype(np.float32), phishing_mask,
        allowed_values_per_col, eps=0.8, alpha=0.2, steps=30, mutable_mask=mutable_mask,
    )
    adv_acc = accuracy_drop(X_adv, "gradient-based adaptive PGD (ours, surrogate-transfer)")
    results["adaptive_pgd_attack_accuracy"] = adv_acc

    for mname in models:
        drop_naive = clean_acc[mname] - naive_acc[mname]
        drop_adv = clean_acc[mname] - adv_acc[mname]
        print(f"{mname}: naive drop={drop_naive*100:.2f}pp | adaptive-PGD drop={drop_adv*100:.2f}pp "
              f"(paper reports 1.8pp drop for RF under non-adaptive perturbation)")

    results["clean_minus_naive_pp"] = {m: float((clean_acc[m]-naive_acc[m])*100) for m in models}
    results["clean_minus_adaptive_pp"] = {m: float((clean_acc[m]-adv_acc[m])*100) for m in models}

    # which features did the gradient attack change most often? (diagnostic
    # used by the defense stage to decide what to harden)
    diffs = (X_adv != X_test_sel)
    flip_counts = diffs.sum(axis=0)
    order = np.argsort(-flip_counts)
    results["most_flipped_features_pgd"] = [
        {"feature": selected_names[j], "times_flipped": int(flip_counts[j])}
        for j in order if flip_counts[j] > 0
    ]

    with open("results_attack.json", "w") as f:
        json.dump(results, f, indent=2)

    joblib.dump(dict(X_adv=X_adv, X_naive=X_naive, mutable_mask=mutable_mask,
                      allowed_values_per_col=allowed_values_per_col,
                      selected_names=selected_names, surrogate_state=surrogate.state_dict()),
                "artifacts_attack.joblib")
    print("\nSaved results_attack.json / artifacts_attack.joblib")


if __name__ == "__main__":
    main()
