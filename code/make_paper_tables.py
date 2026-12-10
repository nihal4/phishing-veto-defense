"""
Builds every table and every number quoted in the paper's Results section straight from the result CSVs.
Writes ../paper/tables/*.tex and ../paper/tables/numbers.tex (one \\newcommand per quoted number).
Run after run_np.py, joint_np.py, cfr.py, xai.py and ceiling_recall.py have written their CSVs.

    python3 make_paper_tables.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

OUT = Path(__file__).resolve().parent.parent / "paper" / "tables"
OUT.mkdir(exist_ok=True)
RATIO = 0.15 / 0.70  # n_test / n_train
np_ = pd.read_csv("results_np.csv")
jt = pd.read_csv("results_joint.csv")
cfr = pd.read_csv("results_cfr.csv")
xai = pd.read_csv("results_xai.csv")
ceil = pd.read_csv("results_ceiling.csv")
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
MODELS = [("paper default 0.5", "GWO-RF as published"), ("gwo", "GWO-RF, NP threshold"), ("all", "All features, NP threshold"),
          ("gwo + veto", "GWO-RF + veto"), ("all + veto", "All features + veto")]
rows = ["\\begin{tabular}{llccccc}", "\\toprule",
        "Data & Model & Clean & FPR & Acc.\\ under attack & Attacked recall & Certified recall \\\\", "\\midrule"]
for di, d in enumerate(["uci", "ucidedup", "hannousse-age+rank"]):
    for mi, (m, label) in enumerate(MODELS):
        s = per_seed(np_, data=d, protocol="all", alpha=0.05, model=m)
        cert = cell(s.certified) if "veto" in m else "--"
        rows.append(f"{NAME[d] if mi == 0 else ''} & {label} & {cell(s.clean)} & {cell(s.fpr)} & {cell(s.acc_attack)} & "
                    f"{cell(s.tpr_attack)} & {cert} \\\\")
    if di < 2:
        rows.append("\\midrule")
rows += ["\\bottomrule", "\\end{tabular}"]
write("main.tex", rows)

# ---------------------------------------------------------------- low caps, joint calibration
rows = ["\\begin{tabular}{llllccc}", "\\toprule", "Data & Cap & Model & Clean & Acc.\\ under attack & Certified recall \\\\".replace("llllccc", ""),
        "\\midrule"]
rows[0] = "\\begin{tabular}{lllccc}"
for di, d in enumerate(NAME):
    for ai, a in enumerate([0.01, 0.02, 0.05]):
        for mi, (m, label) in enumerate([("all", "All features"), ("all + veto (joint)", "All features + veto")]):
            s = per_seed(jt, data=d, alpha=a, model=m)
            cert = cell(s.certified) if "veto" in m else "--"
            rows.append(f"{NAME[d] if ai == 0 and mi == 0 else ''} & {f'{int(a * 100)}\\%' if mi == 0 else ''} & {label} & "
                        f"{cell(s.clean)} & {cell(s.acc_attack)} & {cert} \\\\")
    if di < 3:
        rows.append("\\midrule")
rows += ["\\bottomrule", "\\end{tabular}"]
write("lowcap.tex", rows)

# ---------------------------------------------------------------- H4: retraining vs the cascade
rows = ["\\begin{tabular}{llcccc}", "\\toprule",
        "Data & Cap & Retrained & Cascade & Difference (pp) & $p$ \\\\", "\\midrule"]
for di, d in enumerate(["uci", "ucidedup", "hannousse-age+rank"]):
    for ai, a in enumerate([0.01, 0.02, 0.05]):
        r = per_seed(cfr, data=d, alpha=a, model="retrained")
        c = per_seed(np_, data=d, protocol="all", alpha=a, model="all + veto")
        diff = r.tpr_attack.values - c.tpr_attack.values
        m, h = ci(diff)
        p = p_one_sided(diff, 2.0, "less")
        ptxt = "$<0.001$" if p < 0.001 else f"{p:.3f}"
        rows.append(f"{NAME[d] if ai == 0 else ''} & {int(a * 100)}\\% & {cell(r.tpr_attack)} & {cell(c.tpr_attack)} & "
                    f"${m:.1f}\\pm{h:.1f}$ & {ptxt} \\\\")
        if (d, a) == ("hannousse-age+rank", 0.05):
            macro("hFourDiff", f"{abs(m):.1f}"); macro("hFourP", ptxt); H4P = p
    if di < 2:
        rows.append("\\midrule")
rows += ["\\bottomrule", "\\end{tabular}"]
write("h4.tex", rows)

# ---------------------------------------------------------------- explanation audit
rows = ["\\begin{tabular}{llcccccc}", "\\toprule",
        "Data & Model & Hard share & Explained (legit bg) & Explained (train bg) & Actual & Comp.\\ top / random & Suff.\\ top / random \\\\",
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
bins_ = {b: pd.read_csv(f) for b, f in ((5, "results_ceiling_b5.csv"), (10, "results_ceiling_b10.csv"))}
rows = ["\\begin{tabular}{llccccc}", "\\toprule",
        "Data & Cap & Ceiling $R^\\star$ & Range, 5--10 bins & Lookup (held out) & Veto alone & Cascade certified \\\\", "\\midrule"]
for di, d in enumerate(NAME):
    for ai, a in enumerate([0.01, 0.02, 0.05]):
        o = per_seed(ceil, data=d, alpha=a)
        v = per_seed(cfr, data=d, alpha=a, model="veto only")
        c = per_seed(jt, data=d, alpha=a, model="all + veto (joint)")
        if d.startswith("hannousse"):
            vals = [ci(per_seed(bins_[b], data=d, alpha=a).oracle)[0] for b in (5, 10)] + [ci(o.oracle)[0]]
            rng_txt = f"{min(vals):.0f}--{max(vals):.0f}"
        else:
            rng_txt = "--"  # discrete features: no binning
        rows.append(f"{NAME[d] if ai == 0 else ''} & {int(a * 100)}\\% & {cell(o.oracle)} & {rng_txt} & {cell(o.recall)} & "
                    f"{cell(v.tpr_attack) if len(v) else '--'} & {cell(c.certified)} \\\\")
    if di < 3:
        rows.append("\\midrule")
rows += ["\\bottomrule", "\\end{tabular}"]
write("ceiling.tex", rows)

# ---------------------------------------------------------------- hypotheses and Holm
d1 = per_seed(np_, data="uci", protocol="all", alpha=0.05, model="paper default 0.5")
q1 = d1.clean.values - d1.acc_attack.values
cas = per_seed(np_, data="hannousse-age+rank", protocol="all", alpha=0.05, model="all + veto")
sin = per_seed(np_, data="hannousse-age+rank", protocol="all", alpha=0.05, model="gwo")
q2 = cas.tpr_attack.values - sin.tpr_attack.values
x3 = per_seed(xai, data="hannousse-age+rank", model="gwo", background="train")
q3 = x3.explained.values - x3.actual.values
r4 = per_seed(cfr, data="hannousse-age+rank", alpha=0.05, model="retrained").tpr_attack.values
q4 = r4 - cas.tpr_attack.values
P = {"H1": p_one_sided(q1, 10.0, "greater"), "H2": p_one_sided(q2, 5.0, "greater"),
     "H3": p_one_sided(q3, 10.0, "greater"), "H4": p_one_sided(q4, 2.0, "less")}
order = sorted(P, key=P.get)
adj, run_max = {}, 0.0
for i, h in enumerate(order):
    run_max = max(run_max, min(1.0, P[h] * (len(P) - i)))
    adj[h] = run_max
rows = ["\\begin{tabular}{llccc}", "\\toprule", "Hypothesis & Quantity (per seed) & Estimate (pp) & $p$ & Holm $p$ \\\\", "\\midrule"]
SPEC = {"H1": ("UCI, accuracy lost to the attack (published model)", q1), "H2": ("Hannousse, cascade minus GWO-RF attacked recall", q2),
        "H3": ("Hannousse, explained minus actual survival (train bg)$^\\dagger$", q3), "H4": ("Hannousse, retrained minus cascade attacked recall", q4)}
for h in ["H1", "H2", "H3", "H4"]:
    m, hw = ci(SPEC[h][1])
    f = lambda p: "$<0.001$" if p < 0.001 else f"{p:.3f}"
    rows.append(f"{h} & {SPEC[h][0]} & ${m:.1f}\\pm{hw:.1f}$ & {f(P[h])} & {f(adj[h])} \\\\")
rows += ["\\bottomrule", "\\end{tabular}"]
write("hypotheses.tex", rows)

# ---------------------------------------------------------------- numbers quoted in the text
def mv(df, col, **sel):
    return ci(per_seed(df, **sel)[col])[0]
macro("uciDefaultClean", f"{mv(np_, 'clean', data='uci', protocol='all', alpha=0.05, model='paper default 0.5'):.1f}")
macro("uciDefaultAtt", f"{mv(np_, 'acc_attack', data='uci', protocol='all', alpha=0.05, model='paper default 0.5'):.1f}")
macro("uciDefaultDrop", f"{ci(q1)[0]:.1f}")
for key, d in (("Hann", "hannousse-age+rank"), ("Uci", "uci"), ("Dedup", "ucidedup")):
    macro(f"single{key}Att", f"{mv(np_, 'acc_attack', data=d, protocol='all', alpha=0.05, model='gwo'):.1f}")
    macro(f"casc{key}Att", f"{mv(np_, 'acc_attack', data=d, protocol='all', alpha=0.05, model='all + veto'):.1f}")
    macro(f"casc{key}Cert", f"{mv(np_, 'certified', data=d, protocol='all', alpha=0.05, model='all + veto'):.1f}")
    macro(f"gain{key}", f"{mv(np_, 'acc_attack', data=d, protocol='all', alpha=0.05, model='all + veto') - mv(np_, 'acc_attack', data=d, protocol='all', alpha=0.05, model='gwo'):.1f}")
macro("hTwoDiff", f"{ci(q2)[0]:.1f}")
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
macro("ceilHannOne", f"{mv(ceil, 'oracle', data='hannousse-age+rank', alpha=0.01):.1f}")
macro("certHannFive", f"{mv(jt, 'certified', data='hannousse-age+rank', alpha=0.05, model='all + veto (joint)'):.1f}")
macro("certHannOne", f"{mv(jt, 'certified', data='hannousse-age+rank', alpha=0.01, model='all + veto (joint)'):.1f}")
macro("certUciFive", f"{mv(jt, 'certified', data='uci', alpha=0.05, model='all + veto (joint)'):.1f}")
for k in P:
    w = {"H1": "One", "H2": "Two", "H3": "Three", "H4": "Four"}[k]  # macro names cannot hold digits
    macro(f"pHyp{w}", "$<0.001$" if P[k] < 0.001 else f"{P[k]:.3f}")
    macro(f"pHolmHyp{w}", "$<0.001$" if adj[k] < 0.001 else f"{adj[k]:.3f}")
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
        rows.append(f"{NAME[d] if mi == 0 else ''} & {m.replace('NP 5%', 'NP 5\\%')} & {c('any', 1)} & {c('any', 3)} & {c('any', 5)} & "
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
        " & & \\multicolumn{3}{c}{5\\% cap} & \\multicolumn{3}{c}{2\\% cap, joint} \\\\",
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
import re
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

# ---- ceiling: range over the binning
rng_ = {}
for b, f in ((5, "results_ceiling_b5.csv"), (7, "results_ceiling.csv"), (10, "results_ceiling_b10.csv")):
    for d, a in ((d_, a_) for d_ in ("hannousse-age+rank", "hannousse-age+rank+index") for a_ in (0.01, 0.02, 0.05)):
        rng_[(b, d, a)] = ci(per_seed(pd.read_csv(f), data=d, alpha=a).oracle)[0]
for tag, d in (("Hann", "hannousse-age+rank"), ("HannIdx", "hannousse-age+rank+index")):
    for a, w in ((0.01, "One"), (0.02, "Two"), (0.05, "Five")):
        v_ = [rng_[(b, d, a)] for b in (5, 7, 10)]
        macro(f"ceil{tag}{w}Lo", f"{min(v_):.1f}"); macro(f"ceil{tag}{w}Hi", f"{max(v_):.1f}")

# ---- GWO kept the hard signals (Hannousse age+rank, 5%, per-component split)
cols_h = list(pd.read_csv("../data_external/hannousse/dataset_B_05_2020.csv", nrows=1).drop(columns=["url", "status", "web_traffic"]).columns)
ia, ir = cols_h.index("domain_age"), cols_h.index("page_rank")
kept = {s_: bool(np.load(f"runs/hannousse-age+rank_{s_}.npz")["gwo_mask"][[ia, ir]].all()) for s_ in range(20)}
macro("gwoKeptSeeds", f"{sum(kept.values())}")
for name_, sel in (("Kept", True), ("Not", False)):
    sd = [s_ for s_, f_ in kept.items() if f_ == sel]
    g_ = np_[(np_.data == "hannousse-age+rank") & (np_.protocol == "all") & (np_.alpha == 0.05) & (np_.seed.isin(sd))]
    sg, cg = g_[g_.model == "gwo"], g_[g_.model == "gwo + veto"]
    macro(f"gwo{name_}Single", f"{sg.tpr_attack.mean() * 100:.1f}")
    macro(f"gwo{name_}Gain", f"{(cg.acc_attack.values - sg.acc_attack.values).mean() * 100:.1f}")

(OUT / "numbers.tex").write_text("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in NUMS.items()) + "\n")
print(pd.Series(P).round(5).to_dict(), {k: round(v, 5) for k, v in adj.items()})
print(len(NUMS), "numbers;", sorted(p.name for p in OUT.iterdir()))
