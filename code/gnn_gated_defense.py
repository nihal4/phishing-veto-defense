"""
Gated/veto GNN defense -- the fix the previous diagnosis pointed to.

Diagnosis (see gnn_defense.py docstring + REPORT.md section 5): a plain
GraphSAGE layer combines self-features and neighbor-aggregate ADDITIVELY
(logit = f(self) + g(neighbors)), so gradient descent is always free to push
the self branch's weight high enough to dominate the sum on its own,
reproducing the same "ignore the hard-to-fake signal, it's not needed for
clean accuracy" shortcut that broke every flat-classifier defense. We
confirmed this directly: the neighbor-aggregate signal for an attacked
sample is UNCHANGED by the attack (it's built from only the 2 features the
attacker can't touch), and the model still flipped to "legitimate" 100% of
the time anyway -- proof the self branch alone was already sufficient to
override it.

Fix: replace the additive combination with an OR-for-phishing / AND-for-
legitimate combination, learned end-to-end instead of hand-thresholded:

    final_logit = max(self_logit, neighbor_logit)

With "positive logit = phishing" convention, this means: predict
"legitimate" only if BOTH the self branch AND the neighbor branch
independently say legitimate. Either branch alone can veto a "legitimate"
call. This is structurally the same idea as the hand-set hard-gate rule
(defense_hard_gate.py), but:
  (a) the neighbor branch is a learned, graph-aggregated score instead of a
      hand-picked "count of suspicious binary flags" threshold, so it isn't
      as brittle to miscalibration, and
  (b) both branches are trained jointly, so the self branch can specialize
      on what it's actually good at (clean-data discrimination) while the
      neighbor branch specializes on the robust-but-weaker reputation
      signal, instead of a single flat model splitting attention across
      both roles.

The neighbor branch's k-NN graph is still built using ONLY the two features
that empirically separate the classes AND are attacker-immutable
(web_traffic, links_pointing_to_page) -- confirmed by crosstab, not assumed
from the feature name (see gnn_defense.py for why that distinction mattered:
diluting the distance metric with weak "ecosystem" columns hurt the first
GNN attempt).
"""
import json
import time
import numpy as np
import joblib
import torch
import torch.nn as nn
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef
from imblearn.over_sampling import SMOTE

from data import feature_value_sets, load_raw
from attack_blackbox_query import greedy_query_attack
from gnn_defense import ECOSYSTEM_FEATURES, K_NEIGHBORS, build_knn_graph

SEED = 0
torch.manual_seed(SEED)
np.random.seed(SEED)


class GatedGNN(nn.Module):
    def __init__(self, in_dim, hidden=32):
        super().__init__()
        self.self_mlp = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, 1)
        )
        self.neigh_mlp = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, 1)
        )

    def branch_logits(self, x_self, x_neigh_mean):
        self_logit = self.self_mlp(x_self).squeeze(-1)
        neigh_logit = self.neigh_mlp(x_neigh_mean).squeeze(-1)
        return self_logit, neigh_logit

    def forward(self, x_self, x_neigh_mean):
        self_logit, neigh_logit = self.branch_logits(x_self, x_neigh_mean)
        # soft max (log-sum-exp) during training for a usable gradient
        # everywhere; hard max at inference (see predict_proba below) --
        # standard smooth-max relaxation of the same OR-for-phishing rule.
        final_logit = torch.logsumexp(torch.stack([self_logit, neigh_logit], dim=0) * 4.0, dim=0) / 4.0
        return final_logit, self_logit, neigh_logit


def train_gated(X_train, y_train, graph_col_idx, epochs=200, lr=5e-3, hidden=32, k=K_NEIGHBORS):
    neigh_idx = build_knn_graph(X_train, k, graph_col_idx)
    neigh_raw_mean = X_train[neigh_idx].mean(axis=1)

    model = GatedGNN(X_train.shape[1], hidden=hidden)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss()
    Xt = torch.tensor(X_train, dtype=torch.float32)
    Nt = torch.tensor(neigh_raw_mean, dtype=torch.float32)
    yt = torch.tensor(y_train, dtype=torch.float32)

    for ep in range(epochs):
        opt.zero_grad()
        final_logit, self_logit, neigh_logit = model(Xt, Nt)
        loss = lossf(final_logit, yt)
        # small auxiliary losses so each branch is individually a sane
        # classifier too (helps the neighbor branch not collapse to
        # "always says legitimate" just because self usually carries the
        # main loss signal)
        loss = loss + 0.3 * lossf(self_logit, yt) + 0.3 * lossf(neigh_logit, yt)
        loss.backward()
        opt.step()
        if ep % 40 == 0:
            with torch.no_grad():
                acc = ((torch.sigmoid(final_logit) > 0.5).float() == yt).float().mean().item()
            print(f"epoch {ep}: loss {loss.item():.4f} train_acc {acc:.4f}")

    return model


class GatedGNNDefense:
    def __init__(self, model, X_train, graph_col_idx, k=K_NEIGHBORS):
        self.model = model
        self.X_train = X_train
        self.graph_col_idx = graph_col_idx
        self.nn_index = NearestNeighbors(n_neighbors=k).fit(X_train[:, graph_col_idx])

    def predict_proba(self, X_new):
        X_new = np.atleast_2d(X_new).astype(np.float32)
        _, idx = self.nn_index.kneighbors(X_new[:, self.graph_col_idx])
        neigh_mean = self.X_train[idx].mean(axis=1)
        with torch.no_grad():
            self_logit, neigh_logit = self.model.branch_logits(
                torch.tensor(X_new, dtype=torch.float32),
                torch.tensor(neigh_mean, dtype=torch.float32),
            )
            # HARD max at inference: this is the actual deployed rule
            # (either branch can veto "legitimate")
            final_logit = torch.maximum(self_logit, neigh_logit)
            p1 = torch.sigmoid(final_logit).numpy()
        return np.stack([1 - p1, p1], axis=1)

    def predict(self, X_new):
        return (self.predict_proba(X_new)[:, 1] > 0.5).astype(int)


def main():
    t0 = time.time()
    art = joblib.load("artifacts_baseline.joblib")
    gwo_mask = art["mask"]
    feature_names = art["feature_names"]
    X_train, y_train = art["X_train"], art["y_train"]
    X_test, y_test = art["X_test"], art["y_test"]

    X, _ = load_raw()
    value_sets = feature_value_sets(X)

    sm = SMOTE(random_state=SEED)
    X_train_bal, y_train_bal = sm.fit_resample(X_train, y_train)

    gwo_selected = [f for f, m in zip(feature_names, gwo_mask) if m]
    augmented_names = gwo_selected + [f for f in ECOSYSTEM_FEATURES if f not in gwo_selected]
    aug_idx = [feature_names.index(f) for f in augmented_names]

    NOT_ATTACKER_CONTROLLED = {
        "web_traffic", "page_rank", "google_index", "dnsrecord",
        "age_of_domain", "domain_registration_length", "statistical_report",
        "links_pointing_to_page",
    }
    mutable_mask_aug = np.array([n not in NOT_ATTACKER_CONTROLLED for n in augmented_names])
    allowed_values_aug = [value_sets[f] for f in augmented_names]

    X_train_aug = X_train_bal[:, aug_idx].astype(np.float32)
    X_test_aug = X_test[:, aug_idx].astype(np.float32)

    strong_immutable = ["web_traffic", "links_pointing_to_page"]
    graph_col_idx = [augmented_names.index(f) for f in strong_immutable]

    print("Training gated GNN (self MLP + neighbor MLP, max-combination)...")
    model = train_gated(X_train_aug, y_train_bal, graph_col_idx)
    gated = GatedGNNDefense(model, X_train_aug, graph_col_idx)

    pred_clean = gated.predict(X_test_aug)
    clean = dict(
        accuracy=accuracy_score(y_test, pred_clean),
        f1=f1_score(y_test, pred_clean),
        mcc=matthews_corrcoef(y_test, pred_clean),
    )
    print("clean:", clean)

    phishing_mask_test = (y_test == 1)
    rng = np.random.RandomState(SEED)
    idx_phish = np.where(phishing_mask_test)[0]
    sub = rng.choice(idx_phish, size=min(300, len(idx_phish)), replace=False)
    eval_mask = np.zeros(len(y_test), dtype=bool)
    eval_mask[sub] = True

    print(f"Running black-box query attack on {eval_mask.sum()} phishing samples...")
    X_adv, evasion_rate, n_q = greedy_query_attack(
        gated, X_test_aug, eval_mask, allowed_values_aug, mutable_mask_aug, max_flips=4
    )
    acc_under_attack = accuracy_score(y_test[eval_mask], gated.predict(X_adv[eval_mask]))
    print(f"robust: evasion_rate={evasion_rate*100:.1f}% "
          f"accuracy_under_attack={acc_under_attack:.4f} avg_queries/sample={n_q/eval_mask.sum():.1f}")

    # also report FPR on legitimate test samples (the thing that sank the
    # hand-set hard gate) to check this learned version didn't repeat that
    legit_mask_test = (y_test == 0)
    fpr = (gated.predict(X_test_aug[legit_mask_test]) == 1).mean()
    print(f"false positive rate on legitimate test samples: {fpr*100:.2f}%")

    results = dict(
        augmented_features=augmented_names,
        graph_cols=strong_immutable,
        clean=clean,
        false_positive_rate=float(fpr),
        robust=dict(evasion_rate=evasion_rate, accuracy_under_attack=float(acc_under_attack),
                    attack_subset_size=int(eval_mask.sum())),
        timing_sec=time.time() - t0,
    )
    with open("results_gnn_gated.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nDone in {results['timing_sec']:.1f}s. Saved results_gnn_gated.json")


if __name__ == "__main__":
    main()
