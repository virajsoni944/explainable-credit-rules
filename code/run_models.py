"""Cross-validated accuracy of the four model families on both data sets.

Home Credit: 5-fold stratified CV; inside each training fold 10% is held out for early stopping
and for setting the approval cut-off (the PD at the 85th, 75th and 90th percentile of the
held-out predictions). Each model is fitted with and without the three opaque external scores.
South German Credit: 10 x 5-fold repeated stratified CV; cut-off 1/6 from the 5:1 cost matrix.
Fold-1 Home Credit models are saved for the explanation experiments.

Usage: python run_models.py hc|sgc <data dir> <results dir>
"""
import json, os, sys, time, pickle
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold, train_test_split
sys.path.insert(0, os.path.dirname(__file__))
from m2lib import *

which, DATA, RES = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(RES, exist_ok=True)
SEED = 2026
MODELS = ["LR", "EBM", "XGBM", "XGB"]

if which == "hc":
    df = pd.read_parquet(f"{DATA}/hc.parquet")
    y = df.TARGET.values
    oof = pd.DataFrame({"SK_ID_CURR": df.SK_ID_CURR, "TARGET": y, "fold": -1})
    info = []
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    for k, (tr, te) in enumerate(skf.split(df, y)):
        oof.loc[te, "fold"] = k
        fit_i, val_i = train_test_split(tr, test_size=0.1, stratify=y[tr], random_state=SEED + k)
        for fs, drop in [("full", ()), ("noext", tuple(HC_OPAQUE))]:
            for name in MODELS:
                m = Model(name, HC, HC_CAT, True, drop=drop, seed=SEED).fit(
                    df.iloc[fit_i][HC_RAW], y[fit_i], df.iloc[val_i][HC_RAW], y[val_i])
                pv = m.predict_proba(df.iloc[val_i][HC_RAW])
                t0 = time.time(); oof.loc[te, f"{name}_{fs}"] = m.predict_proba(df.iloc[te][HC_RAW])
                info.append(dict(fold=k, model=name, features=fs, fit_seconds=m.fit_seconds,
                                 predict_seconds=time.time() - t0, n_test=len(te),
                                 best_iteration=getattr(m.m, "best_iteration", None),
                                 cut85=float(np.quantile(pv, 0.85)), cut75=float(np.quantile(pv, 0.75)),
                                 cut90=float(np.quantile(pv, 0.90))))
                print(k, name, fs, round(m.fit_seconds, 1), flush=True)
                if k == 0:
                    pickle.dump(m, open(f"{RES}/hc_fold0_{name}_{fs}.pkl", "wb"))
        oof.to_parquet(f"{RES}/hc_oof.parquet", index=False)
        json.dump(info, open(f"{RES}/hc_fold_info.json", "w"), indent=1)
    json.dump({"fold0_test_index": [int(i) for i in np.where(oof.fold.values == 0)[0]]},
              open(f"{RES}/hc_fold0.json", "w"))

else:
    df = pd.read_parquet(f"{DATA}/sgc.parquet")
    y = df.bad.values
    xp = dict(n_estimators=300, max_depth=3, learning_rate=0.05, min_child_weight=5,
              subsample=0.8, colsample_bytree=0.8)
    rows, info = [], []
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=SEED)
    for k, (tr, te) in enumerate(rskf.split(df, y)):
        rep = k // 5
        for name in MODELS:
            m = Model(name, SGC, SGC_CAT, False, seed=SEED + rep, xgb_params=xp).fit(df.iloc[tr][SGC_RAW], y[tr])
            p = m.predict_proba(df.iloc[te][SGC_RAW])
            rows.append(pd.DataFrame({"row": te, "repeat": rep, "fold": k % 5, "model": name, "p": p, "bad": y[te]}))
            info.append(dict(split=k, model=name, fit_seconds=m.fit_seconds))
            if k == 0:
                pickle.dump(m, open(f"{RES}/sgc_split0_{name}.pkl", "wb"))
        if k == 0:
            json.dump({"train": [int(i) for i in tr], "test": [int(i) for i in te]}, open(f"{RES}/sgc_split0.json", "w"))
    pd.concat(rows).to_parquet(f"{RES}/sgc_oof.parquet", index=False)
    json.dump(info, open(f"{RES}/sgc_fold_info.json", "w"), indent=1)
    print("done")
