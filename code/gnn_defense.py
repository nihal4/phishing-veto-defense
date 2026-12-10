"""
GNN defense: move from a flat point-classifier (RF/SVM/DT, or the ecosystem-
augmented RF / hard-gate RF from defense_ecosystem_gate.py / defense_hard_gate.py)
to an inductive GraphSAGE-style node classifier over a k-NN similarity graph
built on the GWO-selected + ecosystem-augmented feature space (11 features:
5 attacker-mutable + 2 already-hard GWO features [web_traffic,
links_pointing_to_page] + 4 explicit ecosystem features [age_of_domain,
dnsrecord, domain_registration_length, google_index]).

Why this specifically targets the failure mode we found
----------------------------------------------------------
Every defense we tried that was still a flat point classifier (plain RF,
adversarially-trained RF, ecosystem-augmented RF) could be evaded by editing
only the 5 attacker-mutable features, because a flat classifier is free to
find a decision path that depends on those 5 features alone and ignores the
rest, as long as that's sufficient on the *clean* training distribution.

A GraphSAGE node classifier structurally can't take that shortcut as easily:
its prediction for a page is `f(own features, aggregate(neighbor
embeddings))`, where "neighbor" is defined by k-NN distance in the FULL
11-dim feature space (mutable + immutable). An attacker who only edits the
5 mutable features cannot move their nearest neighbors in the 4 immutable
dimensions at all -- so a phishing page that still has e.g. a brand-new,
unindexed, DNS-less domain still gets pulled, via k-NN, toward other
pages that share that immutable signature, which in training data are
overwhelmingly other phishing pages. The aggregated neighbor signal keeps
pointing to "phishing" even after the attacker makes their *own* features
look legitimate.

This also raises the bar for the gradient-based attack specifically: k-NN
neighbor selection is a non-differentiable argmax over the training set, so
there is no end-to-end gradient path an attacker can follow through "which
neighbors will I have after this edit" -- they're forced back to the slower,
weaker black-box query search.

Implementation notes
---------------------
- Inductive (GraphSAGE mean-aggregator), not a fixed transductive GCN,
  because every test/adversarial page is a page the model has never seen
  and must score using only (a) its own features and (b) a live k-NN
  lookup against the fixed training graph -- exactly the real deployment
  setting for a browser extension scoring a newly visited page.
- 2-hop mean aggregation, k=8 neighbors, hand-rolled in plain PyTorch
  (no torch_geometric dependency) since the graph is small enough that a
  dense/looped implementation is simple and fast enough here.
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
from attack_surrogate import project_to_valid

SEED = 0
torch.manual_seed(SEED)
np.random.seed(SEED)

ECOSYSTEM_FEATURES = ["age_of_domain", "dnsrecord", "domain_registration_length", "google_index"]
K_NEIGHBORS = 8


class SAGELayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.self_lin = nn.Linear(in_dim, out_dim)
        self.neigh_lin = nn.Linear(in_dim, out_dim)

    def forward(self, self_feats, neigh_feats_mean):
        return torch.relu(self.self_lin(self_feats) + self.neigh_lin(neigh_feats_mean))


class GraphSAGE(nn.Module):
    def __init__(self, in_dim, hidden=32):
        super().__init__()
        self.layer1 = SAGELayer(in_dim, hidden)
        self.layer2 = SAGELayer(hidden, hidden)
        self.out = nn.Linear(hidden, 1)

    def embed_layer1(self, X, neigh_idx):
        # X: (n,d) raw features of all nodes in this graph; neigh_idx: (n,k) int array
        neigh_mean = X[neigh_idx].mean(axis=1)  # (n,d)
        return self.layer1(torch.tensor(X, dtype=torch.float32),
                            torch.tensor(neigh_mean, dtype=torch.float32))

    def embed_layer2_from_h1(self, h1_self, h1_neigh_mean):
        return self.layer2(h1_self, h1_neigh_mean)

    def logits_from_h2(self, h2):
        return self.out(h2).squeeze(-1)


class GNNDefense:
    """Inductive GraphSAGE wrapper exposing predict / predict_proba on raw
    feature rows, so it's a drop-in replacement for the RF models in
    attack_blackbox_query.greedy_query_attack.

    graph_col_idx: which columns of X define k-NN EDGES (i.e. "who is my
    neighbor"). This is deliberately a SUBSET of the full feature set,
    restricted to columns that (a) the attacker cannot edit and (b) actually
    separate the two classes empirically (verified via crosstab, not
    assumed from the feature name) -- diluting the distance metric with
    weak/noisy "looks hard-to-fake but isn't discriminative in this dataset"
    columns was exactly why the first GNN attempt (all 6 nominally-immutable
    columns) didn't outperform the flat RF defenses."""

    def __init__(self, model, X_train, h1_train, graph_col_idx, k=K_NEIGHBORS):
        self.model = model
        self.X_train = X_train
        self.h1_train = h1_train.detach().numpy()
        self.k = k
        self.graph_col_idx = graph_col_idx
        self.nn_index = NearestNeighbors(n_neighbors=k).fit(X_train[:, graph_col_idx])

    def _forward(self, X_new):
        X_new = np.atleast_2d(X_new).astype(np.float32)
        _, idx = self.nn_index.kneighbors(X_new[:, self.graph_col_idx])  # (n,k)
        neigh_raw_mean = self.X_train[idx].mean(axis=1)
        h1_self = self.model.layer1(
            torch.tensor(X_new, dtype=torch.float32),
            torch.tensor(neigh_raw_mean, dtype=torch.float32),
        )
        h1_neigh_mean = torch.tensor(self.h1_train[idx].mean(axis=1), dtype=torch.float32)
        h2 = self.model.embed_layer2_from_h1(h1_self, h1_neigh_mean)
        logits = self.model.logits_from_h2(h2)
        return logits

    def predict_proba(self, X_new):
        with torch.no_grad():
            logits = self._forward(X_new)
            p1 = torch.sigmoid(logits).numpy()
        return np.stack([1 - p1, p1], axis=1)

    def predict(self, X_new):
        return (self.predict_proba(X_new)[:, 1] > 0.5).astype(int)


def build_knn_graph(X, k, graph_col_idx=None):
    cols = X if graph_col_idx is None else X[:, graph_col_idx]
    nn_idx = NearestNeighbors(n_neighbors=k + 1).fit(cols)
    _, idx = nn_idx.kneighbors(cols)
    return idx[:, 1:]  # drop self


def train_graphsage(X_train, y_train, epochs=150, lr=5e-3, hidden=32, k=K_NEIGHBORS, graph_col_idx=None):
    neigh_idx = build_knn_graph(X_train, k, graph_col_idx)
    model = GraphSAGE(X_train.shape[1], hidden=hidden)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss()
    yt = torch.tensor(y_train, dtype=torch.float32)

    for ep in range(epochs):
        opt.zero_grad()
        h1 = model.embed_layer1(X_train, neigh_idx)
        h1_neigh_mean = h1[torch.tensor(neigh_idx)].mean(dim=1)  # full-batch, gradient flows through both hops
        h2 = model.embed_layer2_from_h1(h1, h1_neigh_mean)
        logits = model.logits_from_h2(h2)
        loss = lossf(logits, yt)
        loss.backward()
        opt.step()
        if ep % 30 == 0:
            with torch.no_grad():
                acc = ((torch.sigmoid(logits) > 0.5).float() == yt).float().mean().item()
            print(f"epoch {ep}: loss {loss.item():.4f} train_acc {acc:.4f}")

    with torch.no_grad():
        h1_final = model.embed_layer1(X_train, neigh_idx)
    return model, h1_final, neigh_idx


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

    phishing_mask_test = (y_test == 1)
    rng = np.random.RandomState(SEED)
    idx_phish = np.where(phishing_mask_test)[0]
    sub = rng.choice(idx_phish, size=min(300, len(idx_phish)), replace=False)
    eval_mask = np.zeros(len(y_test), dtype=bool)
    eval_mask[sub] = True

    # Empirically-verified discriminative, attacker-immutable columns only
    # (checked via crosstab against the label -- NOT assumed from the
    # feature's name). web_traffic and links_pointing_to_page are the two
    # features GWO itself selected for real accuracy gains; the other 4
    # "ecosystem" columns we added for the gate/augmented-RF defenses turn
    # out to barely separate the classes at all in this dataset (dnsrecord
    # is ~50/50 for both labels; domain_registration_length even splits the
    # OPPOSITE way the "harder to fake = safer" story assumed).
    strong_immutable = ["web_traffic", "links_pointing_to_page"]
    strong_graph_idx = [augmented_names.index(f) for f in strong_immutable]
    all_immutable_idx = [j for j, m in enumerate(mutable_mask_aug) if not m]

    configs = {
        "GNN_graph_on_all_6_immutable_cols (first attempt)": all_immutable_idx,
        "GNN_graph_on_2_verified_discriminative_cols_only (fix)": strong_graph_idx,
    }

    results = {"augmented_features": augmented_names}
    for cfg_name, graph_idx in configs.items():
        print(f"\n=== {cfg_name} ===")
        model, h1_train, train_neigh_idx = train_graphsage(
            X_train_aug, y_train_bal, graph_col_idx=graph_idx
        )
        gnn = GNNDefense(model, X_train_aug, h1_train, graph_col_idx=graph_idx)

        pred_clean = gnn.predict(X_test_aug)
        clean = dict(
            accuracy=accuracy_score(y_test, pred_clean),
            f1=f1_score(y_test, pred_clean),
            mcc=matthews_corrcoef(y_test, pred_clean),
        )
        print("clean:", clean)

        X_adv, evasion_rate, n_q = greedy_query_attack(
            gnn, X_test_aug, eval_mask, allowed_values_aug, mutable_mask_aug, max_flips=4
        )
        acc_under_attack = accuracy_score(y_test[eval_mask], gnn.predict(X_adv[eval_mask]))
        print(f"robust: evasion_rate={evasion_rate*100:.1f}% "
              f"accuracy_under_attack(on attacked subset)={acc_under_attack:.4f} "
              f"avg_queries/sample={n_q/eval_mask.sum():.1f}")

        results[cfg_name] = dict(
            clean=clean,
            robust=dict(evasion_rate=evasion_rate, accuracy_under_attack=float(acc_under_attack),
                        attack_subset_size=int(eval_mask.sum())),
        )

    results["timing_sec"] = time.time() - t0
    with open("results_gnn_defense.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nDone in {results['timing_sec']:.1f}s. Saved results_gnn_defense.json")


if __name__ == "__main__":
    main()
