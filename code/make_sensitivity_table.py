"""
Turns code/v3/results_veto_sensitivity.csv into paper/tables/sensitivity.tex and prints a summary. Run from code/:

    ../.venv/bin/python make_sensitivity_table.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

RATIO = 0.15 / 0.70
NAME = {"uci": "UCI", "ucidedup": "UCI dedup", "hannousse-age+rank": "Hannousse (age, rank)",
        "hannousse-age+rank+index": "Hannousse (age, rank, index)"}


def ci(x):
    x = np.asarray(x, float) * 100
    return x.mean(), student_t.ppf(0.975, len(x) - 1) * np.sqrt((1 / len(x) + RATIO) * x.var(ddof=1))


d = pd.read_csv(Path("v3/results_veto_sensitivity.csv"))
body = []
for data in NAME:
    for alpha in (0.02, 0.05):
        q = d[(d.data == data) & np.isclose(d.alpha, alpha)]
        cells = []
        for model, col in (("cascade (joint)", "certified"), ("cascade (joint)", "clean"), ("veto alone", "certified")):
            m = q[q.model == model]
            per_setting = m.groupby(["trees", "leaf"])[col].mean() * 100
            dm, dh = ci(m[m.default].sort_values("seed")[col])
            cells.append(f"{dm:.1f} $\\pm${dh:.1f} & {per_setting.min():.1f}--{per_setting.max():.1f}")
        body.append(f"{NAME[data] if alpha == 0.02 else ''} & {int(alpha * 100)}\\% & " + " & ".join(cells) + " \\\\")
        print(NAME[data], alpha, "|", " | ".join(cells).replace("$\\pm$", "+-"))
lines = ["\\begin{tabular}{llcccccc}", "\\toprule",
         " & & \\multicolumn{2}{c}{Cascade, certified recall} & \\multicolumn{2}{c}{Cascade, clean accuracy} & "
         "\\multicolumn{2}{c}{Veto alone, certified recall} \\\\",
         "Data & Cap & default & range & default & range & default & range \\\\", "\\midrule", *body, "\\bottomrule",
         "\\end{tabular}"]
out = Path("../paper/tables/sensitivity.tex")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text("\n".join(lines) + "\n")
print("wrote", out)
