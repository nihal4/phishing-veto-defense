"""
Turns code/v3/results_r10.csv (r10_revision.py) into paper/tables/rules.tex and paper/tables/r10numbers.tex. Run from code/:

    ../.venv/bin/python make_r10_tables.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

RATIO = 0.15 / 0.70
NAME = {"uci": "UCI", "ucidedup": "UCI dedup", "hannousse-age+rank": "Hannousse (age, rank)",
        "hannousse-age+rank+index": "Hannousse (age, rank, index)"}
d = pd.read_csv(Path("v3/results_r10.csv"))


def ci(x):
    x = np.asarray(x, float) * 100
    return x.mean(), student_t.ppf(0.975, len(x) - 1) * np.sqrt((1 / len(x) + RATIO) * x.var(ddof=1))


def sel(data, alpha, model, calibration=None, col="certified"):
    q = d[(d.data == data) & np.isclose(d.alpha, alpha) & (d.model == model)]
    if calibration is not None:
        q = q[q.calibration == calibration]
    return q.sort_values("seed")[col].values


def rule_name(data):
    return "rule: count of suspicious signals" if data.startswith("uci") else "rule: rank first"


f = lambda v: "%.1f $\\pm$%.1f" % ci(v)
m = lambda v: "%.1f" % ci(v)[0]
body = []
for data in NAME:
    for alpha in (0.01, 0.02, 0.05):
        age_first = f(sel(data, alpha, "rule: age first", "all pages")) if data.startswith("hannousse") else "--"
        body.append(" & ".join([NAME[data] if alpha == 0.01 else "", f"{int(alpha * 100)}\\%",
                                f(sel(data, alpha, "ceiling, in-sample")), f(sel(data, alpha, "ceiling, cross-fitted")),
                                f(sel(data, alpha, "veto alone (forest)", "all pages")),
                                f(sel(data, alpha, rule_name(data), "all pages")), age_first]) + " \\\\")
lines = ["\\begin{tabular}{llccccc}", "\\toprule",
         "Data & Cap & $R^\\star$, in-sample & $R^\\star$, cross-fitted & Veto alone (forest) & Simple rule & Age-first rule \\\\",
         "\\midrule", *body, "\\bottomrule", "\\end{tabular}"]
out = Path("../paper/tables")
out.mkdir(parents=True, exist_ok=True)
(out / "rules.tex").write_text("\n".join(lines) + "\n")

H, HI = "hannousse-age+rank", "hannousse-age+rank+index"
macros = {
    "ceilCfHannFive": m(sel(H, 0.05, "ceiling, cross-fitted")),
    "ceilInHannFive": m(sel(H, 0.05, "ceiling, in-sample")),
    "ceilCfHannOne": m(sel(H, 0.01, "ceiling, cross-fitted")),
    "ceilCfUciFive": m(sel("uci", 0.05, "ceiling, cross-fitted")),
    "ruleHannFive": m(sel(H, 0.05, "rule: rank first", "all pages")),
    "ruleHannTwo": m(sel(H, 0.02, "rule: rank first", "all pages")),
    "ageRuleHannFive": m(sel(H, 0.05, "rule: age first", "all pages")),
    "vetoHannTwo": m(sel(H, 0.02, "veto alone (forest)", "all pages")),
    "vetoHannFiveR": m(sel(H, 0.05, "veto alone (forest)", "all pages")),
    "ruleIdxOne": m(sel(HI, 0.01, "rule: rank first", "all pages")),
    "vetoIdxOne": m(sel(HI, 0.01, "veto alone (forest)", "all pages")),
    "ruleUciFive": m(sel("uci", 0.05, "rule: count of suspicious signals", "all pages")),
    "vetoUciFiveR": m(sel("uci", 0.05, "veto alone (forest)", "all pages")),
    "oneDomCertHann": m(sel(H, 0.05, "veto alone (forest)", "one per domain")),
    "oneDomFprHann": m(sel(H, 0.05, "veto alone (forest)", "one per domain", "fpr")),
    "allDomFprHann": m(sel(H, 0.05, "veto alone (forest)", "all pages", "fpr")),
    "oneDomNCal": "%.0f" % sel(H, 0.05, "veto alone (forest)", "one per domain", "n_cal").mean(),
}
(out / "r10numbers.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items()))
for k, v in macros.items():
    print(k, v)
print("wrote", out / "rules.tex", "and", out / "r10numbers.tex")
