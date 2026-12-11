"""
Round 4 confirmatory family, exactly as declared in EXPERIMENTS.md (Holm, one-sided Nadeau-Bengio t, Hannousse age+rank).
    python3 r4_family.py     reads v2/ and v2m/, writes v2/results_family.txt
"""
import numpy as np
import pandas as pd

from cfr import one_sided_p
from run_np import mean_ci

NAME = "hannousse-age+rank"


def pick(path, alpha, model, col, base=None):
    d = pd.read_csv(path).query("data == @NAME and alpha == @alpha and model == @model")
    if base:
        d = d[d.base == base]
    s = d.set_index("seed")[col].sort_index()
    assert list(s.index) == list(range(20)), (path, model, len(s))
    return s


casc, single = "all + veto (joint)", "all"
tests = [  # label, difference per seed, margin (H0: diff <= margin)
    ("C1 cascade - single model, attacked recall, 5%",
     pick("v2/results_joint.csv", 0.05, casc, "tpr_attack") - pick("v2/results_joint.csv", 0.05, single, "tpr_attack"), 0.05),
    ("C2 cascade - mimicry RF, attacked recall, 5%",
     pick("v2/results_joint.csv", 0.05, casc, "tpr_attack") - pick("v2m/results_cfr.csv", 0.05, "retrained", "tpr_attack", "all"), 0.02),
    ("C3 cascade - v1 retrained, attacked recall, 5%",
     pick("v2/results_joint.csv", 0.05, casc, "tpr_attack") - pick("v2/results_cfr.csv", 0.05, "retrained", "tpr_attack", "all"), 0.02),
    ("C4 cascade - single model, accuracy under attack, 2%",
     pick("v2/results_joint.csv", 0.02, casc, "acc_attack") - pick("v2/results_joint.csv", 0.02, single, "acc_attack"), 0.0),
]
# one_sided_p tests H0: mean >= margin, so negate to test H0: mean <= margin
p = [one_sided_p(-d.values, -m) for _, d, m in tests]
order = np.argsort(p)
holm, running = np.empty(len(p)), 0.0
for rank, i in enumerate(order):
    running = max(running, min(1.0, (len(p) - rank) * p[i]))
    holm[i] = running
out = [f"{label}: diff {mean_ci(d.values, 0.15 / 0.70)} pp, margin {100 * m:.0f}, p {p[i]:.2g}, Holm {holm[i]:.2g} -> "
       f"{'SUPPORTED' if holm[i] < 0.05 else 'NOT supported'}" for i, (label, d, m) in enumerate(tests)]
assert one_sided_p(-np.array([0.5, 0.51, 0.49]), -0.05) < 0.01 < 0.5 < one_sided_p(-np.array([0.0, 0.01, -0.01]), -0.05)
text = "\n".join(out)
open("v2/results_family.txt", "w").write(text + "\n")
print(text)
