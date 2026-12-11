"""
Builds every table and every number quoted in the paper's Results section straight from the result CSVs.
Writes ../paper/tables/*.tex and ../paper/tables/numbers.tex (one \\newcommand per quoted number).
Run after run_np.py, joint_np.py, cfr.py, xai.py and ceiling_recall.py have written their CSVs.

    python3 make_paper_tables.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import json
import os
import re
from scipy.stats import t as student_t

OUT = Path(__file__).resolve().parent.parent / "paper" / "tables"
OUT.mkdir(exist_ok=True)
RATIO = 0.15 / 0.70  # n_test / n_train
CODE = Path(__file__).resolve().parent
# HEADLINE: leak-free rerun (whole-year age, EXPERIMENTS.md R9). SECONDARY: day-level Round 4 analyses. No fallback.
H = Path(os.environ.get("HEADLINE", CODE / "v3")).resolve()
S = Path(os.environ.get("SECONDARY", CODE / "v2")).resolve()
os.chdir(S)
CASC, CASC_GWO = "all + veto (joint)", "gwo + veto (joint)"  # primary rule: joint calibration
np_ = pd.read_csv(H / "results_np.csv")
jt = pd.read_csv(H / "results_joint.csv")
cfr = pd.read_csv(H / "results_cfr.csv")
xai = pd.read_csv("results_xai.csv")
ceil = pd.read_csv(H / "results_ceiling.csv")
NAME = {"uci": "UCI", "ucidedup": "UCI dedup", "hannousse-age+rank": "Hannousse (age, rank)",
        "hannousse-age+rank+index": "Hannousse (age, rank, index)"}
NUMS = {}


def ci(x):
    """(mean, 95% half-width) in percent, Nadeau-Bengio corrected."""
    x = np.asarray(x, float) * 100
    half = student_t.ppf(0.975, len(x) - 1) * np.sqrt((1 / len(x) + RATIO) * x.var(ddof=1))
    return x.mean(), half


def cell(x):
    m, h = ci(x)
    m = m if round(m, 1) != 0 else 0.0  # no "-0.0"
    return f"{m:.1f}\\,{{\\scriptsize$\\pm${h:.1f}}}"


def p_one_sided(q, margin, direction):
    """one-sided corrected resampled t-test on per-seed values q (percent); direction 'greater': H0 mean <= margin."""
    q = np.asarray(q, float) * 100
    se = np.sqrt((1 / len(q) + RATIO) * q.var(ddof=1))
    if se == 0:  # identical values in every seed: the test is decided by the mean alone
        reject = q.mean() > margin if direction == "greater" else q.mean() < margin
        return 0.0 if reject else 1.0
    t = (q.mean() - margin) / se
    return float(student_t.sf(t, len(q) - 1) if direction == "greater" else student_t.cdf(t, len(q) - 1))


def per_seed(df, **sel):
    d = df
    for k, v in sel.items():
        d = d[d[k] == v]
    return d.sort_values("seed")


def write(name, lines):
    (OUT / name).write_text("\n".join(lines) + "\n")


def macro(name, value):
    NUMS[name] = value


# ---------------------------------------------------------------- main table, 5% cap, per-component budget split
MODELS = [("paper default 0.5", "GWO-RF, default threshold"), ("gwo", "GWO-RF, NP threshold"), ("all", "All features, NP threshold"),
          (CASC_GWO, "GWO-RF + veto"), (CASC, "All features + veto")]
rows = ["\\begin{tabular}{llccccc}", "\\toprule",
        "Data & Model & Clean & FPR & Acc.\\ under attack & Attacked recall & Certified recall \\\\", "\\midrule"]
for di, d in enumerate(["uci", "ucidedup", "hannousse-age+rank"]):
    for mi, (m, label) in enumerate(MODELS):
        s = per_seed(jt, data=d, alpha=0.05, model=m) if "veto" in m else per_seed(np_, data=d, protocol="all", alpha=0.05, model=m)
        cert = cell(s.certified) if "veto" in m else "--"
        rows.append(f"{NAME[d] if mi == 0 else ''} & {label} & {cell(s.clean)} & {cell(s.fpr)} & {cell(s.acc_attack)} & "
                    f"{cell(s.tpr_attack)} & {cert} \\\\")
    if di < 2:
        rows.append("\\midrule")
rows += ["\\bottomrule", "\\end{tabular}"]
write("main.tex", rows)

# ---------------------------------------------------------------- low caps, joint calibration
rows = ["\\begin{tabular}{llllccc}", "\\toprule", "Data & Cap & Model & Clean & FPR & Acc.\\ under attack & Certified recall \\\\".replace("llllccc", ""),
        "\\midrule"]
rows[0] = "\\begin{tabular}{lllcccc}"
for di, d in enumerate(NAME):
    for ai, a in enumerate([0.01, 0.02, 0.05]):
        for mi, (m, label) in enumerate([("all", "All features"), ("all + veto (joint)", "All features + veto")]):
            s = per_seed(jt, data=d, alpha=a, model=m)
            cert = cell(s.certified) if "veto" in m else "--"
            rows.append(f"{NAME[d] if ai == 0 and mi == 0 else ''} & {f'{int(a * 100)}\\%' if mi == 0 else ''} & {label} & "
                        f"{cell(s.clean)} & {cell(s.fpr)} & {cell(s.acc_attack)} & {cert} \\\\")
        v = per_seed(cfr, data=d, alpha=a, model="veto only")
        if not len(v):  # the index variant: the veto alone is the beta=0 end of the budget sweep
            v = per_seed(pd.read_csv(H / "results_r3_beta.csv"), data=d, alpha=a, beta=0.0).rename(columns={"certified": "tpr_attack"})
        rows.append(f" &  & Veto alone & {cell(v.clean)} & {cell(v.fpr)} & {cell(v.acc_attack)} & {cell(v.tpr_attack)} \\\\")
    if di < 3:
        rows.append("\\midrule")
rows += ["\\bottomrule", "\\end{tabular}"]
write("lowcap.tex", rows)
for d_, w_ in (("ucidedup", "Dedup"), ("hannousse-age+rank", "Hann")):
    s_, c_ = per_seed(np_, data=d_, protocol="all", alpha=0.05, model="all"), per_seed(jt, data=d_, alpha=0.05, model=CASC)
    macro(f"splitCost{w_}", f"{ci(s_.clean.values - c_.clean.values)[0]:.1f}")
    if w_ == "Hann":
        macro("singleHannClean", f"{ci(s_.clean.values)[0]:.1f}")
        macro("cascHannClean", f"{ci(c_.clean.values)[0]:.1f}")
        sp_ = per_seed(np_, data=d_, protocol="all", alpha=0.05, model="all + veto")  # split rule, sensitivity
        macro("splitRuleCostHann", f"{ci(s_.clean.values - sp_.clean.values)[0]:.1f}")
for d_, w_ in (("uci", "Uci"), ("hannousse-age+rank", "Hann")):
    v_ = per_seed(cfr, data=d_, alpha=0.05, model="veto only")
    j_ = per_seed(jt, data=d_, alpha=0.05, model="all + veto (joint)")
    macro(f"vetoClean{w_}", f"{ci(v_.clean)[0]:.1f}")
    macro(f"vetoAtt{w_}", f"{ci(v_.acc_attack)[0]:.1f}")
    macro(f"jointCascClean{w_}", f"{ci(j_.clean)[0]:.1f}")
    macro(f"jointCascAtt{w_}", f"{ci(j_.acc_attack)[0]:.1f}")

# ---------------------------------------------------------------- H4: retraining vs the cascade
mim_ = pd.read_csv(H.parent / (H.name + "m") / "results_cfr.csv")
rows = ["\\begin{tabular}{llcccc}", "\\toprule",
        "Data & Cap & Retrained & Mimicry forest & Cascade & Cascade $-$ retrained (pp) \\\\", "\\midrule"]
for di, d in enumerate(["uci", "ucidedup", "hannousse-age+rank"]):
    for ai, a in enumerate([0.01, 0.02, 0.05]):
        r = per_seed(cfr, data=d, alpha=a, model="retrained")
        c = per_seed(jt, data=d, alpha=a, model=CASC)
        diff = r.tpr_attack.values - c.tpr_attack.values
        m, h = ci(diff)
        p = p_one_sided(diff, 2.0, "less")
        ptxt = "$<0.001$" if p < 0.001 else f"{p:.3f}"
        rows.append(f"{NAME[d] if ai == 0 else ''} & {int(a * 100)}\\% & {cell(r.tpr_attack)} & {cell(per_seed(mim_, data=d, alpha=a, model='retrained', base='all').tpr_attack)} & {cell(c.tpr_attack)} & "
                    f"${0.0 - m:.1f}\\pm{h:.1f}$ \\\\")
        if (d, a) == ("hannousse-age+rank", 0.05):
            macro("hFourDiff", f"{abs(m):.1f}"); macro("hFourP", ptxt); H4P = p
    if di < 2:
        rows.append("\\midrule")
rows += ["\\bottomrule", "\\end{tabular}"]
write("h4.tex", rows)

# ---------------------------------------------------------------- explanation audit
rows = ["\\begin{tabular}{llcccccc}", "\\toprule",
        "Data & Model & Costly share & Explained (legit bg) & Explained (train bg) & Actual & Comp.\\ top / random & Suff.\\ top / random \\\\",
        "\\midrule"]
LAB = {"all": "All features", "gwo": "GWO-RF", "retrained": "Retrained", "veto": "Veto"}


def faith(L, k):
    t, r = L[k + '_top'], L[k + '_random']
    return '--' if t.isna().all() else f"{ci(t)[0]:.0f} / {ci(r)[0]:.0f}"

for di, d in enumerate(["uci", "ucidedup", "hannousse-age+rank"]):
    for mi, m in enumerate(["gwo", "all", "retrained", "veto"]):
        L = per_seed(xai, data=d, model=m, background="legit")
        T = per_seed(xai, data=d, model=m, background="train")
        rows.append(f"{NAME[d] if mi == 0 else ''} & {LAB[m]} & {cell(L.hard_share)} & {cell(L.explained)} & {cell(T.explained)} & "
                    f"{cell(L.actual)} & {faith(L, 'comprehensiveness')} & {faith(L, 'sufficiency')} \\\\")
    if di < 2:
        rows.append("\\midrule")
rows += ["\\bottomrule", "\\end{tabular}"]
write("xai.tex", rows)

# ---------------------------------------------------------------- ceiling (with the range over the binning on Hannousse)
rows = ["\\begin{tabular}{llccccc}", "\\toprule",
        "Data & Cap & $R^\\star$ (all values) & $R^\\star$ (7 bins) & Lookup & Veto alone & Cascade certified \\\\", "\\midrule"]
for di, d in enumerate(NAME):
    for ai, a in enumerate([0.01, 0.02, 0.05]):
        o = per_seed(ceil, data=d, alpha=a)
        v = per_seed(cfr, data=d, alpha=a, model="veto only")
        c = per_seed(jt, data=d, alpha=a, model="all + veto (joint)")
        rows.append(f"{NAME[d] if ai == 0 else ''} & {int(a * 100)}\\% & {cell(o.oracle)} & "
                    f"{cell(o.oracle7) if d.startswith('hannousse') else '--'} & {cell(o.np_recall)} & "
                    f"{cell(v.tpr_attack) if len(v) else cell(per_seed(pd.read_csv(H / 'results_r3_beta.csv'), data=d, alpha=a, beta=0.0).certified)} & {cell(c.certified)} \\\\")
    if di < 3:
        rows.append("\\midrule")
rows += ["\\bottomrule", "\\end{tabular}"]
write("ceiling.tex", rows)

# ---------------------------------------------------------------- Round 3: budget share and hosting platforms
r3 = pd.read_csv(H / "results_r3_beta.csv")
rows = ["\\begin{tabular}{llcccccc}", "\\toprule",
        " & & \\multicolumn{3}{c}{Clean accuracy} & \\multicolumn{3}{c}{Certified recall} \\\\",
        "Data & Cap & $\\beta=0$ & $\\beta=\\frac12$ & $\\beta=1$ & $\\beta=0$ & $\\beta=\\frac12$ & $\\beta=1$ \\\\", "\\midrule"]
for di, d in enumerate(NAME):
    for ai, a in enumerate([0.01, 0.02, 0.05]):
        s_ = [per_seed(r3, data=d, alpha=a, beta=b) for b in (0.0, 0.5, 1.0)]
        mark = "$^\\ast$" if s_[1].switched_off.any() else ""
        rows.append(f"{NAME[d] if ai == 0 else ''} & {int(a * 100)}\\%{mark} & " + " & ".join(cell(x.clean) for x in s_)
                    + " & " + " & ".join(cell(x.certified) for x in s_) + " \\\\")
    if di < 3:
        rows.append("\\midrule")
rows += ["\\bottomrule", "\\end{tabular}"]
write("beta.tex", rows)
hp = json.load(open(H / "results_r3_macros.json"))
for k_, v_ in hp.items():
    macro(k_, v_)

# ---------------------------------------------------------------- planned tests, as registered and leak-free; then descriptive rows
HN = "hannousse-age+rank"
LABELS = [("C1", "Cascade minus single model, attacked recall, 5\\%", 5.0), ("C2", "Cascade minus mimicry forest, attacked recall, 5\\%", 2.0),
          ("C3", "Cascade minus retrained forest, attacked recall, 5\\%", 2.0), ("C4", "Cascade minus single model, accuracy under attack, 2\\%", 0.0)]


def family(folder):
    j_, c_ = pd.read_csv(folder / "results_joint.csv"), pd.read_csv(folder / "results_cfr.csv")
    m_ = pd.read_csv(folder.parent / (folder.name + "m") / "results_cfr.csv")
    g = lambda df, a_, model, **kw: per_seed(df, data=HN, alpha=a_, model=model, **kw)
    cas, c2 = g(j_, 0.05, CASC), g(j_, 0.02, CASC)
    q = [cas.tpr_attack.values - g(j_, 0.05, "all").tpr_attack.values,
         cas.tpr_attack.values - g(m_, 0.05, "retrained", base="all").tpr_attack.values,
         cas.tpr_attack.values - g(c_, 0.05, "retrained", base="all").tpr_attack.values,
         c2.acc_attack.values - g(j_, 0.02, "all").acc_attack.values]
    p = [p_one_sided(x, m, "greater") for x, (_, _, m) in zip(q, LABELS)]
    adj, run_max = [None] * 4, 0.0
    for i, h in enumerate(np.argsort(p)):
        run_max = max(run_max, min(1.0, p[h] * (4 - i)))
        adj[h] = run_max
    return q, p, adj


f = lambda p: "$<0.001$" if p < 0.001 else f"{p:.3f}"
reg, free = family(S), family(H)
gwo = pd.read_csv(S / "results_r6_gwo.csv")
g1 = per_seed(gwo, data="uci", rule="default 0.5")
q1 = g1.clean.values - g1.acc_attack.values
macro("allTestsPass", "yes" if max(reg[2] + free[2]) < 0.05 else "no")
for line in (S / "results_r6.txt").read_text().splitlines():  # domain bootstrap, day-level age
    m_ = re.match(r"(C\d): mean [\d.-]+, pooled 95% \[([\d.-]+), ([\d.-]+)\], seeds with lower bound above \d+: (\d+/\d+)", line)
    if m_:
        w_ = {"C1": "One", "C2": "Two", "C3": "Three", "C4": "Four"}[m_.group(1)]
        macro(f"boot{w_}", f"{(float(m_.group(3)) - float(m_.group(2))) / 2:.1f}"); macro(f"bootSeeds{w_}", m_.group(4))
assert max(reg[2]) < 0.05, "a registered test failed: the text must say so"
macro("hOneLoss", f"{ci(q1)[0]:.1f}")
macro("pmnote", "$\\pm$ is a 95\\% Nadeau--Bengio half-width.")

# ---------------------------------------------------------------- numbers quoted in the text
def mv(df, col, **sel):
    return ci(per_seed(df, **sel)[col])[0]
d1 = per_seed(np_, data="uci", protocol="all", alpha=0.05, model="paper default 0.5")
macro("uciDefaultClean", f"{mv(np_, 'clean', data='uci', protocol='all', alpha=0.05, model='paper default 0.5'):.1f}")
macro("fixedLoss", f"{mv(np_, 'clean', data='uci', protocol='all', alpha=0.05, model='paper default 0.5') - mv(np_, 'acc_attack', data='uci', protocol='all', alpha=0.05, model='paper default 0.5'):.1f}")
macro("uciDefaultAtt", f"{mv(np_, 'acc_attack', data='uci', protocol='all', alpha=0.05, model='paper default 0.5'):.1f}")
macro("uciDefaultDrop", f"{ci(d1.clean.values - d1.acc_attack.values)[0]:.1f}")
for key, d in (("Hann", "hannousse-age+rank"), ("Uci", "uci"), ("Dedup", "ucidedup")):
    macro(f"single{key}Att", f"{mv(np_, 'acc_attack', data=d, protocol='all', alpha=0.05, model='all'):.1f}")
    macro(f"casc{key}Att", f"{mv(jt, 'acc_attack', data=d, alpha=0.05, model=CASC):.1f}")
    macro(f"casc{key}Cert", f"{mv(jt, 'certified', data=d, alpha=0.05, model=CASC):.1f}")
    macro(f"gain{key}", f"{mv(jt, 'acc_attack', data=d, alpha=0.05, model=CASC) - mv(np_, 'acc_attack', data=d, protocol='all', alpha=0.05, model='all'):.1f}")
macro("hTwoDiff", f"{ci(free[0][0])[0]:.1f}")
for a in (1, 2, 5):
    for key, d in (("Hann", "hannousse-age+rank"), ("HannIdx", "hannousse-age+rank+index"), ("Uci", "uci")):
        s_all = mv(jt, "acc_attack", data=d, alpha=a / 100, model="all")
        s_cas = mv(jt, "acc_attack", data=d, alpha=a / 100, model="all + veto (joint)")
        macro(f"joint{key}Gain{['', 'One', 'Two', '', '', 'Five'][a]}", f"{s_cas - s_all:.1f}")
        macro(f"joint{key}Clean{['', 'One', 'Two', '', '', 'Five'][a]}", f"{mv(jt, 'clean', data=d, alpha=a / 100, model='all + veto (joint)') - mv(jt, 'clean', data=d, alpha=a / 100, model='all'):.1f}")
# per-component split at the low caps, and paired intervals of the joint-calibration gain
for a, w in ((1, "One"), (2, "Two")):
    c_ = per_seed(np_, data="hannousse-age+rank", protocol="all", alpha=a / 100, model="all + veto")
    s_ = per_seed(np_, data="hannousse-age+rank", protocol="all", alpha=a / 100, model="all")
    macro(f"perHann{w}Clean", f"{ci(c_.clean.values - s_.clean.values)[0]:.1f}")
    macro(f"perHann{w}Gain", f"{ci(c_.acc_attack.values - s_.acc_attack.values)[0]:.1f}")
    jc = per_seed(jt, data="hannousse-age+rank", alpha=a / 100, model="all + veto (joint)")
    js = per_seed(jt, data="hannousse-age+rank", alpha=a / 100, model="all")
    m_, h_ = ci(jc.acc_attack.values - js.acc_attack.values)
    macro(f"jointHann{w}Half", f"{h_:.1f}")
os.environ["HSPLIT"] = "v2"  # the paper's grouping (registrable domain under the PSL)
import hsplit as _hs
from final_hannousse import DATA as _DATA
_dom = _hs.domain_of(pd.read_csv(_DATA).url).values
_cal = [np.load(H / f"runs/hannousse-age+rank_{s_}.npz") for s_ in range(20)]
_cal = [z_["va"][z_["y"][z_["va"]] == 0] for z_ in _cal]
macro("calPages", f"{np.mean([len(c_) for c_ in _cal]):.0f}"); macro("calDomains", f"{np.mean([len(set(_dom[c_])) for c_ in _cal]):.0f}")
jit_ = pd.read_csv(H / "results_jitter.csv")
for d_, w_ in (("uci", "Uci"), (HN, "Hann")):
    macro(f"noJit{w_}", f"{100 * jit_[jit_.data == d_].no_jitter.mean():.1f}")
# long-tail subset of Hannousse (legitimate pages from singleton domains only), per-component split
for a, w in ((2, "Two"), (5, "Five")):
    c_ = per_seed(np_, data="hannousse-age+rank", protocol="longtail", alpha=a / 100, model="all + veto")
    s_ = per_seed(np_, data="hannousse-age+rank", protocol="longtail", alpha=a / 100, model="all")
    macro(f"ltGain{w}", f"{ci(c_.acc_attack.values - s_.acc_attack.values)[0]:.1f}")
    macro(f"ltClean{w}", f"{ci(c_.clean.values - s_.clean.values)[0]:.1f}")
    macro(f"ltCert{w}", f"{ci(c_.certified.values)[0]:.1f}")
pc = cfr[(cfr.model == "retrained, page copies only") & (cfr.alpha == 0.05)].groupby("data").tpr_attack.mean() * 100
print("page copies only, attacked recall at 5%:", pc.round(2).to_dict())
macro("vetoAloneHannFive", f"{mv(cfr, 'tpr_attack', data='hannousse-age+rank', alpha=0.05, model='veto only'):.1f}")
macro("vetoAloneUciFive", f"{mv(cfr, 'tpr_attack', data='uci', alpha=0.05, model='veto only'):.1f}")
macro("ceilHannFive", f"{mv(ceil, 'oracle', data='hannousse-age+rank', alpha=0.05):.1f}")
macro("ceilUciFive", f"{mv(ceil, 'oracle', data='uci', alpha=0.05):.1f}")
macro("ceilHannFiveCoarse", f"{mv(ceil, 'oracle7', data='hannousse-age+rank', alpha=0.05):.1f}")
macro("lookHannFive", f"{mv(ceil, 'np_recall', data='hannousse-age+rank', alpha=0.05):.1f}")
macro("ceilHannOne", f"{mv(ceil, 'oracle', data='hannousse-age+rank', alpha=0.01):.1f}")
macro("certHannFive", f"{mv(jt, 'certified', data='hannousse-age+rank', alpha=0.05, model='all + veto (joint)'):.1f}")
macro("certHannOne", f"{mv(jt, 'certified', data='hannousse-age+rank', alpha=0.01, model='all + veto (joint)'):.1f}")
macro("certUciFive", f"{mv(jt, 'certified', data='uci', alpha=0.05, model='all + veto (joint)'):.1f}")
# explanation audit: Hannousse GWO-RF, both backgrounds
for bg in ("legit", "train"):
    s = per_seed(xai, data="hannousse-age+rank", model="gwo", background=bg)
    macro(f"xaiExplained{bg.capitalize()}", f"{ci(s.explained)[0]:.1f}")
    macro(f"xaiGap{bg.capitalize()}", f"{ci(s.gap)[0]:.1f}")
for m_, key in (("gwo", "Gwo"), ("all", "All"), ("retrained", "Retrained")):
    sl = per_seed(xai, data="hannousse-age+rank", model=m_, background="legit")
    macro(f"xaiSpear{key}", f"{sl.spearman.mean():.2f}")
    macro(f"xaiJac{key}", f"{ci(sl.jaccard)[0]:.0f}")
    macro(f"xaiHard{key}", f"{ci(sl.hard_share)[0]:.0f}")
macro("xaiActual", f"{ci(per_seed(xai, data='hannousse-age+rank', model='gwo', background='train').actual)[0]:.1f}")
macro("xaiBase", f"{ci(per_seed(xai, data='hannousse-age+rank', model='gwo', background='train').base_value)[0]:.1f}")
macro("xaiThreshold", f"{ci(per_seed(xai, data='hannousse-age+rank', model='gwo', background='train').threshold)[0]:.1f}")

# ================================================================ round 2: E1, E6, E7, E9, violations, ceiling range, GWO split
e1 = pd.read_csv("results_e1.csv")
e6 = pd.read_csv("results_e6.csv")
e7 = pd.read_csv("results_e7.csv")
e9 = pd.read_csv("results_e9.csv")
DS3 = ["uci", "ucidedup", "hannousse-age+rank"]


def mean_over(df, col, **sel):
    return ci(per_seed(df, **sel)[col])


# ---- E1: random edits against the adaptive attack
rows = ["\\begin{tabular}{llccccc}", "\\toprule",
        "Data & Model & 1 edit & 3 edits & 5 edits & 1 edit, forced & Adaptive \\\\", "\\midrule"]
for di, d in enumerate(DS3):
    for mi, m in enumerate(["published GWO-RF", "all features, NP 5%"]):
        c = lambda var, k: cell(per_seed(e1, data=d, model=m, variant=var, k=k).drop_random)
        ad = cell(per_seed(e1, data=d, model=m, variant="any", k=1).drop_adaptive)
        rows.append(f"{NAME[d] if mi == 0 else ''} & {m.replace('NP 5%', 'NP 5\\%').replace('published GWO-RF', 'GWO-RF, threshold 0.5')} & {c('any', 1)} & {c('any', 3)} & {c('any', 5)} & "
                    f"{c('forced', 1)} & {ad} \\\\")
    if di < 2:
        rows.append("\\midrule")
rows += ["\\bottomrule", "\\end{tabular}"]
write("e1.tex", rows)
for tag, d in (("Uci", "uci"), ("Dedup", "ucidedup"), ("Hann", "hannousse-age+rank")):
    for k, w in ((1, "One"), (3, "Three"), (5, "Five")):
        m_, h_ = mean_over(e1, "drop_random", data=d, model="published GWO-RF", variant="any", k=k)
        macro(f"eOnePub{tag}{w}", f"{m_:.1f}")
        if (tag, k) == ("Uci", 1):
            macro("eOnePubUciOneHi", f"{m_ + h_:.1f}")
macro("eOneForcedUci", f"{mean_over(e1, 'drop_random', data='uci', model='published GWO-RF', variant='forced', k=1)[0]:.1f}")
macro("eOneAdaptUci", f"{mean_over(e1, 'drop_adaptive', data='uci', model='published GWO-RF', variant='any', k=1)[0]:.1f}")
macro("eOneAdaptDedup", f"{mean_over(e1, 'drop_adaptive', data='ucidedup', model='published GWO-RF', variant='any', k=1)[0]:.1f}")

# ---- E7: edit-budget curves
firsts = {}
for d in DS3:
    z = []
    for s_, g in e7[e7.data == d].groupby("seed"):
        zero = g[g.single == 0].k
        z.append(zero.min() if len(zero) else np.inf)
    firsts[d] = np.array(z, float)
macro("eSevenUciMaxK", f"{int(firsts['uci'].max())}")
macro("eSevenDedupMaxK", f"{int(firsts['ucidedup'].max())}")
macro("eSevenUciMedK", f"{int(np.median(firsts['uci']))}")
macro("eSevenHannNotZero", f"{int(np.isinf(firsts['hannousse-age+rank']).sum())}")
macro("eSevenHannMedK", f"{int(np.median(firsts['hannousse-age+rank'][np.isfinite(firsts['hannousse-age+rank'])]))}")
macro("eSevenHannTen", f"{e7[(e7.data == 'hannousse-age+rank') & (e7.k == 10)].single.mean() * 100:.1f}")
macro("eSevenHannFive", f"{e7[(e7.data == 'hannousse-age+rank') & (e7.k == 5)].cascade.mean() * 100:.1f}")

# ---- E9: website-only attacker
rows = ["\\begin{tabular}{lllcccc}", "\\toprule",
        "Data & Cap & Model & Single, main & Single, website-only & Cascade, main & Cascade, website-only \\\\", "\\midrule"]
for di, d in enumerate(R_NAMES := ["uci", "ucidedup", "hannousse-age+rank", "hannousse-age+rank+index"]):
    for ci_, cap in enumerate(["5%", "2%"]):
        for bi, base in enumerate(["gwo", "all"]):
            q = lambda reg, col: cell(per_seed(e9, data=d, base=base, cap=cap, regime=reg)[col])
            rows.append(f"{NAME[d] if (ci_, bi) == (0, 0) else ''} & {cap.replace('%', chr(92) + '%') if bi == 0 else ''} & "
                        f"{'GWO-RF' if base == 'gwo' else 'All features'} & {q('main', 'single')} & {q('website-only', 'single')} & "
                        f"{q('main', 'cascade')} & {q('website-only', 'cascade')} \\\\")
    if di < 3:
        rows.append("\\midrule")
rows += ["\\bottomrule", "\\end{tabular}"]
write("e9.tex", rows)
w9 = e9[e9.regime == "website-only"].groupby(["data", "base", "cap"]).single.apply(lambda x: ci(x))
worst = max(w9.items(), key=lambda kv: kv[1][0])
macro("eNineWorst", f"{worst[1][0]:.1f}")
macro("eNineWorstHalf", f"{worst[1][1]:.1f}")
macro("eNineWorstHi", f"{worst[1][0] + worst[1][1]:.1f}")

# ---- E6: faked hard signals
e6["gap_sub"] = e6.tamper_upper_sub - e6.tamper_lower_sub
macro("eSixGapMax", f"{e6.gap_sub.max() * 100:.1f}")
rows = ["\\begin{tabular}{llcccccc}", "\\toprule",
        " & & \\multicolumn{3}{c}{5\\% cap, split rule} & \\multicolumn{3}{c}{2\\% cap, single threshold} \\\\",
        "\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}",
        "Data & $|F|$ & No fake & Tamper & Retrain & No fake & Tamper & Retrain \\\\", "\\midrule"]
for di, d in enumerate(R_NAMES):
    sizes = sorted(e6[e6.data == d]["size"].unique())
    for si, sz in enumerate(sizes):
        parts = []
        for cap in ("5%", "2%"):
            g = e6[(e6.data == d) & (e6.cap == cap) & (e6["size"] == sz)]
            per = g.groupby("seed")[["f0_certified", "tamper_lower", "drop_upper"]].mean()
            parts += [cell(per.f0_certified), cell(per.tamper_lower), cell(per.drop_upper)]
        rows.append(f"{NAME[d] if si == 0 else ''} & {sz} & " + " & ".join(parts) + " \\\\")
    if di < 3:
        rows.append("\\midrule")
rows += ["\\bottomrule", "\\end{tabular}"]
write("e6.tex", rows)
single = lambda d, cap, col: per_seed(e6[(e6.data == d) & (e6.cap == cap) & (e6["size"] == 1)].groupby("seed")[col].mean().reset_index(), ) if False else \
    e6[(e6.data == d) & (e6.cap == cap) & (e6["size"] == 1)].groupby("seed")[col].mean()
for tag, d in (("Hann", "hannousse-age+rank"), ("HannIdx", "hannousse-age+rank+index"), ("Uci", "uci")):
    for cap, w in (("5%", "Five"), ("2%", "Two")):
        macro(f"eSix{tag}Zero{w}", f"{ci(single(d, cap, 'f0_certified'))[0]:.1f}")
        macro(f"eSix{tag}Tamper{w}", f"{ci(single(d, cap, 'tamper_lower'))[0]:.1f}")
        macro(f"eSix{tag}Drop{w}", f"{ci(single(d, cap, 'drop_upper'))[0]:.1f}")
sing = e6[e6["size"] == 1].groupby(["data", "cap", "F"])[["tamper_lower", "f0_certified"]].mean()
macro("eSixMaxShare", f"{(sing.tamper_lower / sing.f0_certified).max():.2f}")
macro("eSixSingletons", f"{len(sing)}")
macro("eSixSignals", f"{len(sing) // 2}")
macro("eSixRows", f"{len(e6)}")
macro("eSixRetrainGap", f"{(e6.drop_upper - e6.drop_certified).abs().max() * 100:.1f}")
e6["tamper_est"] = e6.tamper_lower + e6.gap_sub.clip(lower=0)
cells6 = e6.groupby(["data", "cap", "F"])[["tamper_est", "drop_upper"]].mean()
cells6["below"] = cells6.tamper_est < cells6.drop_upper - 1e-9
for tag, d in (("Uci", "uci"), ("Dedup", "ucidedup"), ("Hann", "hannousse-age+rank"), ("HannIdx", "hannousse-age+rank+index")):
    for cap, w in (("5%", "Five"), ("2%", "Two")):
        sel = cells6.xs((d, cap), level=("data", "cap"))
        macro(f"eSixBelow{tag}{w}", f"{int(sel.below.sum())}")
        macro(f"eSixCells{tag}", f"{len(sel)}")

# ---- violations next to the re-split null (parsed from results_joint.txt)
vio = []
cur_d = cur_a = None
for line in Path("results_joint.txt").read_text().splitlines()[2:]:
    toks = line.split()
    if not toks:
        continue
    first = next(i for i, t_ in enumerate(toks) if "±" in t_)
    pre, rest = toks[:first], toks[first:]
    if pre and pre[0] in R_NAMES:  # a model name such as "all + veto" must not be read as a dataset
        cur_d, pre = pre[0], pre[1:]
    if pre and re.match(r"^0\.\d+$", pre[0]):
        cur_a, pre = float(pre[0]), pre[1:]
    nums = [t_ for t_ in rest if "±" not in t_]
    vio.append(dict(data=cur_d, alpha=cur_a, model=" ".join(pre), k=int(float(nums[1])),
                    null=float(nums[2]) if nums[2] != "NaN" else float(nums[4]),
                    p=float(nums[3]) if nums[3] != "NaN" else float(nums[5])))
vio = pd.DataFrame(vio)
rows = ["\\begin{tabular}{llccc}", "\\toprule", "Data & Model & 1\\% cap & 2\\% cap & 5\\% cap \\\\", "\\midrule"]
for di, d in enumerate(R_NAMES):
    for mi, (m, lab) in enumerate([("all", "All features"), ("all + veto (joint)", "All features + veto"), ("gwo", "GWO-RF")]):
        cells_ = []
        for a in (0.01, 0.02, 0.05):
            r_ = vio[(vio.data == d) & (vio.alpha == a) & (vio.model == m)].iloc[0]
            cells_.append(f"{r_.k} / {r_.null * 100:.0f}\\%")
        rows.append(f"{NAME[d] if mi == 0 else ''} & {lab} & " + " & ".join(cells_) + " \\\\")
    if di < 3:
        rows.append("\\midrule")
rows += ["\\bottomrule", "\\end{tabular}"]
write("violations.tex", rows)
for tag, d, m, a, w in (("HannGwoTwo", "hannousse-age+rank", "gwo", 0.02, "Two"),):
    r_ = vio[(vio.data == d) & (vio.alpha == a) & (vio.model == m)].iloc[0]
    macro("violHannGwoTwoK", f"{r_.k}"); macro("violHannGwoTwoNull", f"{r_.null * 100:.0f}")
macro("violMax", f"{vio.k.max()}")
macro("violCells", f"{len(vio)}")
macro("violSig", f"{int((vio.p < 0.05).sum())}")
worstv = vio.sort_values("p").iloc[0]
macro("violWorstK", f"{worstv.k}"); macro("violWorstNull", f"{worstv.null * 100:.1f}"); macro("violWorstExp", f"{worstv.null * 20:.1f}")
macro("violExpChance", f"{len(vio) * 0.05:.0f}")


# ---- GWO kept the hard signals (Hannousse age+rank, 5%, per-component split)
cols_h = list(pd.read_csv(CODE.parent / "data_external/hannousse/dataset_B_05_2020.csv", nrows=1).drop(columns=["url", "status", "web_traffic"]).columns)
ia, ir = cols_h.index("domain_age"), cols_h.index("page_rank")
kept = {s_: bool(np.load(H / f"runs/hannousse-age+rank_{s_}.npz")["gwo_mask"][[ia, ir]].all()) for s_ in range(20)}
macro("gwoKeptSeeds", f"{sum(kept.values())}")
for name_, sel in (("Kept", True), ("Not", False)):
    sd = [s_ for s_, f_ in kept.items() if f_ == sel]
    g_ = np_[(np_.data == "hannousse-age+rank") & (np_.protocol == "all") & (np_.alpha == 0.05) & (np_.seed.isin(sd))]
    sg, cg = g_[g_.model == "gwo"], jt[(jt.data == "hannousse-age+rank") & (jt.alpha == 0.05) & (jt.seed.isin(sd)) & (jt.model == CASC_GWO)]
    macro(f"gwo{name_}Single", f"{sg.tpr_attack.mean() * 100:.1f}")
    macro(f"gwo{name_}Gain", f"{(cg.acc_attack.values - sg.acc_attack.values).mean() * 100:.1f}")

# ---------------------------------------------------------------- supplementary tables (day-level age, from SECONDARY)
NM = {"uci": "UCI", "ucidedup": "UCI dedup", "hannousse-age+rank": "Hannousse (age, rank)",
      "hannousse-age+rank+index": "Hannousse (age, rank, index)"}


def table(name, spec, head, body):
    write(name, [f"\\begin{{tabular}}{{{spec}}}", "\\toprule", head + " \\\\", "\\midrule", *body, "\\bottomrule", "\\end{tabular}"])


pct = lambda x: f"{100 * x:.1f}"
# false positives by stratum (Hannousse age+rank, 5%)
st = pd.read_csv(S / "results_r6_strata.csv").query("data == 'hannousse-age+rank' and alpha == 0.05")
keys = [("rank", "0"), ("rank", "1-3"), ("rank", ">=4"), ("age", "<1y"), ("age", "1-5y"), ("age", ">=5y"), ("age", "unknown"),
        ("tld", "com/net/org"), ("tld", "country"), ("tld", "other")]
lab = {">=4": "$\\ge 4$", "<1y": "under 1 year", "1-5y": "1--5 years", ">=5y": "5 years or more",
       "com/net/org": ".com/.net/.org", "country": "country-code", "other": "other"}
body = []
for k, v in keys:
    r = {m: st[(st.model == m) & (st.stratum == k) & (st.value == v)].iloc[0] for m in ("cascade", "veto alone")}
    body.append(f"{ {'rank': 'Page rank', 'age': 'Domain age', 'tld': 'TLD'}[k]} {lab.get(v, v)} & {int(r['cascade'].n)} & "
                + " & ".join(f"{r[m].fpr:.1f} [{r[m].lo:.1f}, {r[m].hi:.1f}]" for m in ("cascade", "veto alone")) + " \\\\")
table("strata.tex", "lrcc", "Legitimate test pages & Pages & Cascade FPR (\\%) & Veto alone FPR (\\%)", body)
g_ = lambda m, k, v: st[(st.model == m) & (st.stratum == k) & (st.value == v)].fpr.iloc[0]
macro("strataRankZero", f"{g_('cascade', 'rank', '0'):.1f}"); macro("strataRankHigh", f"{g_('cascade', 'rank', '>=4'):.1f}")
macro("strataYoung", f"{g_('cascade', 'age', '<1y'):.1f}"); macro("strataRankZeroVeto", f"{g_('veto alone', 'rank', '0'):.1f}")
# missing lookups
mi = pd.read_csv(S / "results_r6_missing.csv")
mg = mi.groupby(["data", "alpha", "policy", "p"])[["certified", "fpr"]].mean()
body = []
for d_ in ("uci", "hannousse-age+rank", "hannousse-age+rank+index"):
    for pol in ("fail-open", "impute unknown"):
        if (d_, 0.05, pol) in mg.index.droplevel("p"):
            body.append(f"{NM[d_]} & {pol} & " + " & ".join(f"{pct(mg.loc[(d_, 0.05, pol, q)].certified)} / {pct(mg.loc[(d_, 0.05, pol, q)].fpr)}"
                                                          for q in (0.1, 0.2, 0.3)) + " \\\\")
table("missing.tex", "llccc", "Data & Policy & 10\\% missing & 20\\% & 30\\%", body)
for q, w in ((0.1, "Ten"), (0.3, "Thirty")):
    macro(f"missOpen{w}", pct(mg.loc[("hannousse-age+rank", 0.05, "fail-open", q)].certified))
    macro(f"missImputeFpr{w}", pct(mg.loc[("hannousse-age+rank", 0.05, "impute unknown", q)].fpr))
# leave-one-out vetoes
lo = pd.read_csv(S / "results_loo.csv").query("alpha == 0.05")
body = []
for d_ in NM:
    g = lo[lo.data == d_].groupby("model")[["certified", "one_faked", "clean"]].mean()
    body.append(f"{NM[d_]} & {pct(g.loc['single veto'].one_faked)} & {pct(g.loc['leave-one-out'].one_faked)} & "
                f"{pct(g.loc['known signal dropped'].one_faked)} & {pct(g.loc['single veto'].certified)} / {pct(g.loc['leave-one-out'].certified)} & "
                f"{pct(g.loc['single veto'].clean)} / {pct(g.loc['leave-one-out'].clean)} \\\\")
    if d_ == "hannousse-age+rank+index":
        macro("looIdx", pct(g.loc["leave-one-out"].one_faked)); macro("looIdxKnown", pct(g.loc["known signal dropped"].one_faked))
table("loo.tex", "lccccc", "Data & One veto & Leave-one-out & Signal known & Nothing faked (one / LOO) & Clean (one / LOO)", body)
# learners: random forest, XGBoost, monotone XGBoost
xg = pd.read_csv(S / "results_xgb.csv")
xm = xg.groupby(["data", "alpha", "kind", "model"])[["clean", "attacked", "certified"]].mean()
body = []
for d_ in NM:
    for a_ in (0.01, 0.05):
        for model in ("random forest", "xgboost", "monotone xgboost"):
            one, cas_ = xm.loc[(d_, a_, "single", model)], xm.loc[(d_, a_, "cascade", model)]
            body.append(f"{NM[d_]} & {int(a_ * 100)}\\% & {model} & {pct(one.clean)} & {pct(one.attacked)} & {pct(cas_.clean)} & {pct(cas_.attacked)} \\\\")
table("learners.tex", "lllcccc", "Data & Cap & Base model & Single: clean & attacked & Cascade: clean & attacked", body)
# host-only baseline
ho = pd.read_csv(S / "results_r6_hostonly.csv").groupby(["data", "alpha"])[["clean", "fpr", "attacked"]].mean()
body = [f"{NM[d_]} & {int(a_ * 100)}\\% & {pct(r.clean)} & {pct(r.fpr)} & {pct(r.attacked)} \\\\" for (d_, a_), r in ho.iterrows()]
table("hostonly.tex", "llccc", "Data & Cap & Clean accuracy & FPR & Attacked recall", body)
# cost of raising the signals
co = pd.read_csv(S / "results_cost.csv").query("alpha == 0.05").groupby(["years", "rank"]).certified.mean()
body = [f"{y_:g} & " + " & ".join(pct(co.loc[(y_, r_)]) for r_ in (0, 1, 2, 3)) + " \\\\" for y_ in (0, 0.5, 1, 2, 5, 10)]
table("cost.tex", "ccccc", "Years of domain age added & rank $+0$ & $+1$ & $+2$ & $+3$", body)
macro("costNone", pct(co.loc[(0, 0)])); macro("costHalfYear", pct(co.loc[(0.5, 0)])); macro("costFiveYears", pct(co.loc[(5, 0)]))
macro("costRankOne", pct(co.loc[(0, 1)]))
# ordinary sites (veto alone, whole budget and its split share), day and year age
r7 = pd.read_csv(H / "results_r7.csv")
sel = lambda model, r_, grp: r7[(r7.model == model) & (r7.rounding == r_) & (r7.alpha == 0.05) & (r7.group == grp)
                                & (r7.age == ("run" if model == "cascade" else "years"))]
ROUND = ("isotonic", "neighbour draw")
body = []
for grp in ("blogspot", "other sites", "other, rank 0", "other, rank 1-3", "other, rank >=4", "other, age unknown"):
    ns = [int(round(sel("cascade", r_, grp).n.mean())) for r_ in ROUND]  # neighbour draws change group sizes per seed: mean n
    n = ns[0] if ns[0] == ns[1] else f"{ns[0]} / {ns[1]}"
    vals = [sel(m_, r_, grp).flagged.mean() for m_ in ("cascade", "veto alone") for r_ in ROUND]
    body.append(f"{grp.replace('>=', '$\\ge$ ')} & {n} & " + " & ".join(pct(v) for v in vals) + " \\\\")
body.append("\\midrule\ndataset legitimate test pages & -- & " + " & ".join(
    pct(sel(m_, r_, "other sites").hannousse_legit.mean()) for m_ in ("cascade", "veto alone") for r_ in ROUND) + " \\\\")
table("ordinary.tex", "lrcccc", " & & \\multicolumn{2}{c}{Cascade (veto side)} & \\multicolumn{2}{c}{Veto alone} \\\\\nSites & $n$ & "
      "isotonic & neighbour & isotonic & neighbour", body)
both_ = [sel("cascade", r_, "other sites").flagged.mean() for r_ in ROUND]
macro("ordLo", pct(min(both_))); macro("ordHi", pct(max(both_)))
macro("ordDataset", pct(sel("cascade", "isotonic", "other sites").hannousse_legit.mean()))
macro("ordRankZero", pct(sel("cascade", "isotonic", "other, rank 0").flagged.mean()))
av = [sel("veto alone", r_, "other sites").flagged.mean() for r_ in ROUND]
macro("ordReReg", "25")  # shortcut: counted from the cached lookups (not shipped), r7_ordinary.py
macro("ordUnknown", str(int(sel("cascade", "isotonic", "other, age unknown").n.iloc[0])))
macro("ordVetoLo", pct(min(av))); macro("ordVetoHi", pct(max(av)))
macro("ordVetoDataset", pct(sel("veto alone", "isotonic", "other sites").hannousse_legit.mean()))
macro("ordVetoRankZero", pct(sel("veto alone", "isotonic", "other, rank 0").flagged.mean()))
# all pages vs long-tail subset, split rule, all three caps (Table tab:longtail)
_f = lambda v: "%.1f $\\pm$%.1f" % ci(v)
body = []
for prot, lab in (("all", "all"), ("longtail", "long-tail")):
    for a in (0.01, 0.02, 0.05):
        c_ = per_seed(np_, data="hannousse-age+rank", protocol=prot, alpha=a, model="all + veto")
        s_ = per_seed(np_, data="hannousse-age+rank", protocol=prot, alpha=a, model="all")
        assert (c_.seed.values == s_.seed.values).all()
        body.append(f"{lab if a == 0.01 else ''} & {int(a * 100)}\\% & {_f(s_.clean)} & {_f(c_.clean)} & "
                    f"{_f(c_.clean.values - s_.clean.values)} & {_f(c_.fpr)} & {_f(c_.acc_attack.values - s_.acc_attack.values)} & {_f(c_.certified)} \\\\")
    if prot == "all":
        body.append("\\midrule")
table("longtail.tex", "llcccccc", "Pages & Cap & Clean, single & Clean, cascade & Clean change (pp) & FPR, cascade & "
      "Gain under attack (pp) & Certified recall", body)

# minimum calibration size beside what the data gave
nc = pd.read_csv(H / "results_joint.csv").groupby("data").n_cal.min()
body = [f"{int(a_ * 100)}\\% & {int(np.ceil(np.log(0.05) / np.log(1 - a_)))} & {int(np.ceil(np.log(0.025) / np.log(1 - a_ / 2)))} \\\\"
        for a_ in (0.01, 0.02, 0.05)]
table("mincal.tex", "ccc", "Cap & Joint rule & Split rule", body)
for d_, w_ in (("uci", "Uci"), ("ucidedup", "Dedup"), ("hannousse-age+rank", "Hann")):
    macro(f"nCal{w_}", f"{int(nc[d_])}")

# ---------------------------------------------------------------- numbers that used to be typed by hand
cas5 = lambda d_, m_: per_seed(jt, data=d_, alpha=0.05, model=m_)
macro("cascRowGap", f"{max(abs(ci(cas5(d_, CASC).tpr_attack)[0] - ci(cas5(d_, CASC_GWO).tpr_attack)[0]) for d_ in ('uci', 'ucidedup', HN)):.1f}")
fprs = [ci(cas5(d_, m_).fpr)[0] for d_ in ("uci", "ucidedup", HN) for m_ in (CASC, CASC_GWO)]
macro("cascFprLo", f"{min(fprs):.1f}"); macro("cascFprHi", f"{max(fprs):.1f}")
cm = per_seed(cfr, data=HN, alpha=0.05, model="retrained, clean matched")
macro("matchTpr", f"{ci(cm.tpr_attack)[0]:.1f}"); macro("matchFpr", f"{ci(cm.fpr)[0]:.1f}")
xg_ = per_seed(xai, data=HN, model="gwo", background="legit")
macro("xaiCompTop", f"{ci(xg_.comprehensiveness_top)[0]:.0f}"); macro("xaiCompRandom", f"{ci(xg_.comprehensiveness_random)[0]:.0f}")
xv_ = per_seed(xai, data=HN, model="veto", background="legit")
macro("xaiVetoExplained", f"{ci(xv_.explained)[0]:.1f}"); macro("xaiVetoActual", f"{ci(xv_.actual)[0]:.1f}")
g1_ = per_seed(gwo, data="uci", rule="default 0.5")
macro("hOneAttacked", f"{ci(g1_.attacked)[0]:.1f}"); assert ci(g1_.attacked)[0] < 1, "the text says under 1%"
sp_ = per_seed(np_, data=HN, protocol="all", alpha=0.05, model="all + veto")
macro("splitCertHann", f"{ci(sp_.certified)[0]:.1f}")
for d_ in ("uci", "ucidedup", HN):
    for m_ in (CASC, CASC_GWO):
        r_ = per_seed(jt, data=d_, alpha=0.05, model=m_)
        assert np.allclose(r_.tpr_attack, r_.certified), ("attacked differs from certified", d_, m_)
va_ = ci(per_seed(cfr, data=HN, alpha=0.05, model="veto only").tpr_attack)[0]
if H.name == "v3":  # the day-level data fail this because of the date leak
    assert float(NUMS["hostFlag"]) < va_, "hosted pages are flagged more often than average: rewrite the hosting paragraph"
if (H / "runs").exists() and H.name == "v3":
    assert va_ <= ci(per_seed(ceil, data=HN, alpha=0.05).oracle)[0], "veto alone exceeds the ceiling: explain in the text"
macro("hOneClean", f"{ci(per_seed(gwo, data='uci', rule='default 0.5').clean)[0]:.1f}")
# the text states a gain at the 1% cap: fail loudly if the headline data no longer support it
one_ = per_seed(jt, data=HN, alpha=0.01, model=CASC).acc_attack.values - per_seed(jt, data=HN, alpha=0.01, model="all").acc_attack.values
if H.name == "v3":
    assert ci(one_)[0] - ci(one_)[1] <= 0, "the 1% gain is now established: the text says it is not"
macro("gainOneHalf", f"{ci(one_)[1]:.1f}")
# web-archive host age (R5-B, wayback only) and ordinary sites (R7)
r5 = (CODE / "results_r5_age.txt").read_text().split("== as of 2019-11-01")[0]
m_ = re.search(r"PSL subdomain +wayback +< 90d +phish +([\d.]+) +legit +([\d.]+)", r5)
macro("hostArchPhish", m_.group(1)); macro("hostArchLegit", m_.group(2))
r7t = (S / "results_r7.txt").read_text()
macro("ordArchBlog", re.search(r"blogspot: <30d [\d.]+, <90d ([\d.]+)", r7t).group(1))

# ---------------------------------------------------------------- statistics of the main comparisons (against zero, Holm)
mimh = pd.read_csv(H.parent / (H.name + "m") / "results_cfr.csv")
jv = lambda a_, m_, col: per_seed(jt, data=HN, alpha=a_, model=m_)[col].values
cmp_ = [("Attacked recall, single model, 5\\%", jv(0.05, CASC, "tpr_attack") - jv(0.05, "all", "tpr_attack")),
        ("Attacked recall, mimicry forest, 5\\%", jv(0.05, CASC, "tpr_attack") - per_seed(mimh, data=HN, alpha=0.05, model="retrained", base="all").tpr_attack.values),
        ("Attacked recall, retrained forest, 5\\%", jv(0.05, CASC, "tpr_attack") - per_seed(cfr, data=HN, alpha=0.05, model="retrained", base="all").tpr_attack.values)]
cmp_ += [(f"Accuracy under attack, single model, {a_}\\%", jv(a_ / 100, CASC, "acc_attack") - jv(a_ / 100, "all", "acc_attack")) for a_ in (5, 2, 1)]
pv = [p_one_sided(q, 0.0, "greater") for _, q in cmp_]
adj_, run_max = [None] * len(pv), 0.0
for i, h in enumerate(np.argsort(pv)):
    run_max = max(run_max, min(1.0, pv[h] * (len(pv) - i)))
    adj_[h] = run_max
assert max(adj_[:-1]) < 0.05, "a main comparison is not significant: change the text"  # last = gain at the 1% cap
assert H.name != "v3" or adj_[-1] >= 0.05, "the 1% comparison is now significant: change the text"
macro("gainOneP", f"{adj_[-1]:.3f}")
body = []
for (label, q), p_ in zip(cmp_, adj_):
    m, hw = ci(q)
    body.append(f"{label} & ${m:.1f}\\pm{hw:.1f}$ & {'$<0.001$' if p_ < 0.001 else f'{p_:.3f}'} \\\\")
write("stats.tex", ["\\begin{tabular}{lcc}", "\\toprule", "Cascade minus comparator & Difference (pp) & Holm $p$ \\\\", "\\midrule", *body,
                    "\\bottomrule", "\\end{tabular}"])

jd = pd.read_csv(S / "results_joint.csv")  # day-level age, for the coding comparison
macro("certHannDay", f"{ci(per_seed(jd, data=HN, alpha=0.05, model=CASC).certified)[0]:.1f}")
hoo = pd.read_csv(S / "results_r6_hostonly.csv")
macro("hostOnlyIdx", f"{ci(per_seed(hoo, data='hannousse-age+rank+index', alpha=0.05).attacked)[0]:.1f}")

(OUT / "numbers.tex").write_text("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in NUMS.items()) + "\n")
print(len(NUMS), "numbers;", sorted(p.name for p in OUT.iterdir()))
