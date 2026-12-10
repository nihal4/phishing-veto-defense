"""Robust ceiling + asymmetric veto cascade, 5 splits. Usage: python3 feasibility.py [dedup]. See ../PLAN.md."""
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier as RF
from imblearn.over_sampling import SMOTE
from data import load_raw, split_data, feature_value_sets

import sys
X, y = load_raw()
if "dedup" in sys.argv:
    k = ~X.assign(_y=y).duplicated().values; X, y = X[k], y[k]; print("deduped rows", len(y))
names = list(X.columns); vs = feature_value_sets(X)
IMM = ["web_traffic","page_rank","google_index","dnsrecord","age_of_domain",
       "domain_registration_length","statistical_report","links_pointing_to_page"]
GWO7 = ["url_length","having_sub_domain","sslfinal_state","url_of_anchor","links_in_tags","web_traffic","links_pointing_to_page"]
for f in IMM:
    t = pd.crosstab(X[f], y); print(f, {int(v): (int(t.loc[v].sum()), round(float(t.loc[v,1]/t.loc[v].sum()),2)) for v in t.index}, "(n, share phishing)")
print("duplicate rows", int(X.duplicated().sum()))

def attack(clf, A, cols, budget):
    "batched greedy: lowest P(phishing) reached per row with <=budget edits to mutable cols"
    A0 = A; A = A.copy(); best = clf.predict_proba(A)[:,1]
    edits = [(j,v) for j,f in enumerate(cols) if f not in IMM for v in vs[f]]
    for _ in range(budget):
        C = np.repeat(A[None], len(edits), 0)
        for k,(j,v) in enumerate(edits): C[k,:,j] = v
        P = clf.predict_proba(C.reshape(-1, A.shape[1]))[:,1].reshape(len(edits), len(A))
        k = P.argmin(0); m = P.min(0); up = m < best
        for i in np.where(up)[0]:
            j,v = edits[k[i]]; A[i,j] = v
        best = np.minimum(best, m)
    fixed = [j for j,f in enumerate(cols) if f in IMM]
    assert (A[:,fixed]==A0[:,fixed]).all() and ((A!=A0).sum(1)<=budget).all(), "attack broke the threat model"
    return best

rows = []
for seed in range(5):
    Xtr,Xva,Xte,ytr,yva,yte = split_data(X.values, y, seed)
    Xb,yb = SMOTE(random_state=seed).fit_resample(Xtr, ytr)
    ii = [names.index(f) for f in IMM]
    imm = RF(300, min_samples_leaf=3, random_state=seed, n_jobs=-1).fit(Xtr[:,ii], ytr)
    qv, qt = imm.predict_proba(Xva[:,ii])[:,1], imm.predict_proba(Xte[:,ii])[:,1]
    for bname, cols in [("gwo7",GWO7), ("all30",names)]:
        c = [names.index(f) for f in cols]
        clf = RF(200, random_state=seed, n_jobs=-1).fit(Xb[:,c], yb)
        pv, pt = clf.predict_proba(Xva[:,c])[:,1], clf.predict_proba(Xte[:,c])[:,1]
        av = attack(clf, Xva[:,c][yva==1], cols, 4)
        at = attack(clf, Xte[:,c][yte==1], cols, 4)
        def ev(tb, tv, p, q, a, yy):
            clean = (p>=tb)|(q>tv); rob = clean.copy(); rob[yy==1] = (a>=tb)|(q[yy==1]>tv)
            return dict(clean=(clean==yy).mean(), fpr=clean[yy==0].mean(), rob=(rob==yy).mean(),
                        certified=(q[yy==1]>tv).mean(), evasion=1-rob[yy==1].mean())
        if bname=="gwo7": floor = ((pv>=.5)==yva).mean() - .01
        rows.append(dict(seed=seed, base=bname, veto="off", cap="default", **ev(.5, 2, pt, qt, at, yte)))
        for cap in [.02,.05,.08]:
            for veto in ["off","on"]:
                tvs = [2] if veto=="off" else [2, *np.unique(qv.round(3))]
                ok = [(r["rob"], r["clean"], tb, tv) for tb in np.linspace(.05,.99,95) for tv in tvs
                      for r in [ev(tb,tv,pv,qv,av,yva)] if r["fpr"]<=cap and r["clean"]>=floor]
                if not ok: print("infeasible", seed,bname,veto,cap); continue
                _,_,tb,tv = max(ok)  # thresholds picked on val only
                rows.append(dict(seed=seed, base=bname, veto=veto, cap=f"fpr<={cap}", **ev(tb,tv,pt,qt,at,yte)))
    print("seed",seed,"done", flush=True)
def bound(A, yy, cap):
    "best accuracy under attack of ANY function of the immutable columns, thresholds fit on these labels"
    g = pd.DataFrame(A, columns=names)[IMM].assign(y=yy).groupby(IMM).y.agg(["sum","count"])
    p, l = g["sum"].values.astype(float), (g["count"]-g["sum"]).values.astype(float)
    o = np.argsort(-p/(p+l)); fp = np.r_[0, l[o].cumsum()]; tp = np.r_[0, p[o].cumsum()]
    f = cap*l.sum(); return (l.sum()-f + np.interp(f, fp, tp)) / len(yy)  # fractional = randomised rule

for cap in [.02,.05]:
    te = [bound(s[2], s[5], cap) for seed in range(5) for s in [split_data(X.values, y, seed)]]
    print(f"upper bound at FPR={cap}: all rows {bound(X.values,y,cap)*100:.1f}, per test split {np.mean(te)*100:.1f} (max {max(te)*100:.1f})")

d = pd.DataFrame(rows)
print("seeds per row:", d.groupby(["base","veto","cap"]).size().min(), "-", 5)
d.to_csv(f"feasibility_{len(sys.argv)}.csv", index=False)
g = d.drop(columns="seed").groupby(["base","veto","cap"])
print((g.mean()*100).round(1).to_string()); print("std(pp)"); print((g.std()*100).round(1).to_string())
