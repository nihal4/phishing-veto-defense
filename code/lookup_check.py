import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier as RF
from sklearn.model_selection import StratifiedKFold
from data import load_raw, split_data
IMM = ["web_traffic","page_rank","google_index","dnsrecord","age_of_domain",
       "domain_registration_length","statistical_report","links_pointing_to_page"]
X, y = load_raw()
for dedup in [False, True]:
    Xd, yd = X, y
    if dedup:
        k = ~X.assign(_y=y).duplicated().values; Xd, yd = X[k], y[k]
    A = Xd[IMM].values
    rows = []
    for seed in range(5):
        Xtr,Xva,Xte,ytr,yva,yte = split_data(A, yd, seed)
        Xf, yf = np.vstack([Xtr,Xva]), np.r_[ytr,yva]
        def rf(a, b, c): return RF(300, min_samples_leaf=3, random_state=seed, n_jobs=-1).fit(a,b).predict_proba(c)[:,1]
        def table(m):
            def f(a, b, c):
                g = pd.DataFrame(a).assign(y=b).groupby(list(range(8))).y.agg(["sum","count"])
                s = (g["sum"] + m*b.mean()) / (g["count"] + m)
                return s.reindex(pd.MultiIndex.from_arrays(c.T), fill_value=b.mean()).values
            return f
        for name, model in [("rf",rf), ("table m=1",table(1)), ("table m=5",table(5)), ("table m=20",table(20))]:
            oof = np.zeros(len(yf))
            for i,j in StratifiedKFold(5, shuffle=True, random_state=seed).split(Xf,yf): oof[j] = model(Xf[i],yf[i],Xf[j])
            q = model(Xf, yf, Xte)
            for cap in [.02,.05]:
                t = np.quantile(oof[yf==0], 1-cap, method="higher")  # threshold from out-of-fold legit scores
                fpr, tpr = (q[yte==0]>t).mean(), (q[yte==1]>t).mean()
                rows.append(dict(model=name, cap=cap, fpr=fpr, tpr=tpr,
                                 acc_attack=((yte==0).mean()*(1-fpr) + (yte==1).mean()*tpr)))
    print("dedup" if dedup else "original")
    print((pd.DataFrame(rows).groupby(["cap","model"]).mean()*100).round(1).to_string())
