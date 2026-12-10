"""
Data loading / preprocessing for the phishing-detection reproduction.

Source: UCI "Phishing Websites" dataset (Mohammad, Thabtah & McCluskey, 2015),
the same public source cited by the target paper (ref. 48,
https://archive.ics.uci.edu/ml/datasets/Phishing+Websites). 30 lexical /
domain / HTML-JS / abnormal-based features, binary label
(1 = legitimate, -1 = phishing in the original UCI encoding).

We remap the label to {0: legitimate, 1: phishing} to match the paper's
"Result (0: legitimate, 1: phishing)" convention described in the Methods
section, and keep features in their original {-1, 0, 1} categorical coding
(this matters later: the attack code treats these as discrete, valid-value
constrained features rather than free real numbers).
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

FEATURES_CSV = "uci_features.csv"
TARGETS_CSV = "uci_targets.csv"

# Valid values each UCI phishing feature can legitimately take. All of them
# are ternary/binary categorical codes in {-1, 0, 1}; a handful are binary
# {-1, 1}. We detect this empirically from the data instead of hand-coding
# one by one, which also means any attack honors the *actual* value set of
# the data rather than an idealized one.
def load_raw(features_csv=FEATURES_CSV, targets_csv=TARGETS_CSV):
    X = pd.read_csv(features_csv)
    y_raw = pd.read_csv(targets_csv).iloc[:, 0].values
    # UCI: 1 = legitimate, -1 = phishing -> remap to paper convention
    y = (y_raw == -1).astype(int)  # 1 = phishing, 0 = legitimate
    return X, y


def feature_value_sets(X: pd.DataFrame):
    return {c: sorted(X[c].unique().tolist()) for c in X.columns}


def split_data(X, y, seed=0):
    # paper: 70/15/15 stratified train/val/test
    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=seed
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=seed
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


if __name__ == "__main__":
    X, y = load_raw()
    print("features:", X.shape, "label balance:", np.bincount(y))
    vs = feature_value_sets(X)
    for k, v in vs.items():
        print(k, v)
