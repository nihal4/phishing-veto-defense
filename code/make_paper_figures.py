"""
Result figures for the paper, as vector PDFs in ../paper/figures/ (caps.pdf, ceiling.pdf, xai.pdf), from the result CSVs.

    python3 make_paper_figures.py
"""
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

OUT = Path(__file__).resolve().parent.parent / "paper" / "figures"
CODE = Path(__file__).resolve().parent
H = Path(os.environ.get("HEADLINE", CODE / "v3")).resolve()
os.chdir(os.environ.get("SECONDARY", CODE / "v2"))
RATIO = 0.15 / 0.70
ACCENT, GREY, DARK = "#C1440E", "#8a8a8a", "#222222"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
                     "mathtext.fontset": "dejavusans", "font.size": 8.5, "axes.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False})
NAME = {"uci": "UCI", "ucidedup": "UCI dedup", "hannousse-age+rank": "Hannousse (age, rank)",
        "hannousse-age+rank+index": "Hannousse (age, rank, index)"}
ALPHAS = [0.01, 0.02, 0.05]
jt, cfr = (pd.read_csv(H / f) for f in ("results_joint.csv", "results_cfr.csv"))
r3b = pd.read_csv(H / "results_r3_beta.csv")
xai, ceil = pd.read_csv("results_xai.csv"), pd.read_csv(H / "results_ceiling.csv")


def ci(x):
    x = np.asarray(x, float) * 100
    return x.mean(), student_t.ppf(0.975, len(x) - 1) * np.sqrt((1 / len(x) + RATIO) * x.var(ddof=1))


def clip(vals):
    """asymmetric error bars that stop at 0 (a recall or a rate cannot be negative)"""
    return [[min(v[1], v[0]) for v in vals], [v[1] for v in vals]]


def stat(df, col, **sel):
    for k, v in sel.items():
        df = df[df[k] == v]
    return ci(df[col])


# ---- accuracy under attack across caps
fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.0), sharey=False)
for pi, (ax, d) in enumerate(zip(axes, NAME)):
    for model, label, color, marker in (("all", "all features", GREY, "o"), ("all + veto (joint)", "all features + veto", ACCENT, "s")):
        m, h = zip(*[stat(jt, "acc_attack", data=d, alpha=a, model=model) for a in ALPHAS])
        ax.errorbar([a * 100 for a in ALPHAS], m, yerr=h, color=color, marker=marker, ms=3.5, lw=1.1, capsize=2, label=label)
    ax.set_title(f"({chr(97 + pi)}) {NAME[d]}", fontsize=8.5)
    ax.set_xticks([1, 2, 5]); ax.set_xticklabels(["1%", "2%", "5%"])
    ax.set_xlabel("false-positive cap $\\alpha$")
axes[0].set_ylabel("accuracy under attack (%)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=2, fontsize=7, bbox_to_anchor=(0.5, 1.04))
fig.tight_layout(w_pad=0.8, rect=(0, 0, 1, 0.93))
fig.savefig(OUT / "caps.pdf", bbox_inches="tight"); plt.close(fig)

# ---- detection ceiling
fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.0), sharey=False)
for pi, (ax, d) in enumerate(zip(axes, NAME)):
    x = np.arange(3)
    series = [("ceiling $R^\\star$", lambda a: stat(ceil, "oracle", data=d, alpha=a), "#d9d9d9", "////"),
              ("veto alone", lambda a: stat(cfr, "tpr_attack", data=d, alpha=a, model="veto only") if d in set(cfr.data) else stat(r3b, "certified", data=d, alpha=a, beta=0.0), GREY, ".."),
              ("cascade, certified", lambda a: stat(jt, "certified", data=d, alpha=a, model="all + veto (joint)"), ACCENT, None)]
    for i, (label, fn, color, hatch) in enumerate(series):
        vals = [fn(a) for a in ALPHAS]
        ax.bar(x + (i - 1) * 0.27, [v[0] for v in vals], 0.25, yerr=clip(vals), color=color, hatch=hatch, edgecolor=DARK,
               linewidth=0.4, error_kw={"lw": 0.7, "capsize": 1.5}, label=label)
    ax.set_title(f"({chr(97 + pi)}) {NAME[d]}", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(["1%", "2%", "5%"])
    ax.set_xlabel("false-positive cap $\\alpha$")
axes[0].set_ylabel("recall of attacked phishing (%)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, 1.04))
fig.tight_layout(w_pad=0.8, rect=(0, 0, 1, 0.93))
fig.savefig(OUT / "ceiling.pdf", bbox_inches="tight"); plt.close(fig)

# ---- explanation audit: explained vs actual survival, by background
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.0), sharey=True)
LAB = {"gwo": "GWO-RF", "all": "all features", "retrained": "retrained"}
for pi, (ax, d) in enumerate(zip(axes, ["uci", "ucidedup", "hannousse-age+rank"])):
    x = np.arange(3)
    for i, (label, bg, color, hatch) in enumerate((("explained, legitimate background", "legit", "#d9d9d9", "////"),
                                                   ("explained, training background", "train", GREY, None))):
        vals = [stat(xai, "explained", data=d, model=m, background=bg) for m in LAB]
        ax.bar(x + (i - 0.5) * 0.3, [v[0] for v in vals], 0.28, yerr=clip(vals), color=color, hatch=hatch, edgecolor=DARK,
               linewidth=0.4, error_kw={"lw": 0.7, "capsize": 1.5}, label=label)
    act = [stat(xai, "actual", data=d, model=m, background="legit") for m in LAB]
    ax.errorbar(x, [v[0] for v in act], yerr=clip(act), fmt="D", color=ACCENT, ms=3.5, lw=0.7, capsize=1.5, label="actual, under attack", zorder=5)
    ax.set_title(f"({chr(97 + pi)}) {NAME[d]}", fontsize=8.5)
    ax.set_xticks(x); ax.set_xticklabels(list(LAB.values()), fontsize=7.5)
    ax.set_ylim(-3, None)
axes[0].set_ylabel("attacked phishing pages\nstill flagged (%)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, 1.04))
fig.tight_layout(w_pad=0.8, rect=(0, 0, 1, 0.93))
fig.savefig(OUT / "xai.pdf", bbox_inches="tight"); plt.close(fig)
# ---- E7: attacked recall against the number of edits
e7 = pd.read_csv("results_e7.csv")
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.0), sharey=True)
for pi, (ax, d) in enumerate(zip(axes, ["uci", "ucidedup", "hannousse-age+rank"])):
    g = e7[e7.data == d]
    ks = sorted(g.k.unique())
    for col, label, color, ls in (("single", "single model", GREY, "--"), ("cascade", "cascade", ACCENT, "-"),
                                  ("certified", "certified (veto)", ACCENT, ":")):
        stats = [stat(g, col, k=k) for k in ks]
        m = np.array([v[0] for v in stats]); h = np.array([v[1] for v in stats])
        ax.plot(ks, m, color=color, ls=ls, lw=1.2, label=label)
        if ls != ":":
            ax.fill_between(ks, np.clip(m - h, 0, None), m + h, color=color, alpha=0.15, lw=0)
    ax.set_title(f"({chr(97 + pi)}) {NAME[d]}", fontsize=8.5)
    ax.set_xlabel("edits to the page")
    ax.set_xticks([0, 2, 4, 6, 8, 10])
axes[0].set_ylabel("attacked recall (%)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, 1.04))
fig.tight_layout(w_pad=0.8, rect=(0, 0, 1, 0.93))
fig.savefig(OUT / "e7.pdf", bbox_inches="tight"); plt.close(fig)

# ---- E6: certified recall when the attacker can fake |F| of the costly-to-fake signals (5% cap)
e6 = pd.read_csv("results_e6.csv")
fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.0), sharey=False)
for pi, (ax, d) in enumerate(zip(axes, NAME)):
    g = e6[(e6.data == d) & (e6.cap == "5%")]
    sizes = sorted(g["size"].unique())
    for col, label, color, marker in (("f0_certified", "no fake", "#bdbdbd", None), ("tamper_lower", "faked, veto trusts it", ACCENT, "s"),
                                      ("drop_upper", "faked, veto retrained", GREY, "o")):
        stats = [ci(g[g["size"] == sz].groupby("seed")[col].mean()) for sz in sizes]
        m = np.array([v[0] for v in stats]); h = np.array([v[1] for v in stats])
        if col == "f0_certified":
            ax.plot(sizes, m, color=color, ls="--", lw=1.1, label=label)
        else:
            ax.errorbar(sizes, m, yerr=[np.minimum(h, m), h], color=color, marker=marker, ms=3.5, lw=1.1, capsize=2, label=label)
    ax.set_title(f"({chr(97 + pi)}) {NAME[d]}", fontsize=8.5)
    ax.set_xticks(sizes)
    ax.set_xlabel("$|F|$")
    ax.set_ylim(bottom=-2)
axes[0].set_ylabel("recall of attacked phishing (%)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, 1.04))
fig.tight_layout(w_pad=0.8, rect=(0, 0, 1, 0.93))
fig.savefig(OUT / "e6.pdf", bbox_inches="tight"); plt.close(fig)
print("wrote", sorted(p.name for p in OUT.glob("*.pdf")))
