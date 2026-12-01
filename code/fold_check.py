"""Sensitivity check: are the fold-1 explanation results representative?

Refits the four Home Credit models (all inputs) on the second cross-validation fold, exactly as in
run_models.py (same split, seed, early stopping and 85th-percentile cut-off), and recomputes the
tests that do not need sampling: T1 coverage, T2 opaque reasons, T3 actionability, T4 agreement
between models and T9 age rule. Writes hc_fold2_check.json with both folds side by side.
Usage: python fold_check.py <data dir> <results dir>
"""
import json, os, sys, warnings
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
from m2lib import *

DATA, RES = sys.argv[1], sys.argv[2]
SEED, K = 2026, 1
MODELS = ["LR", "EBM", "XGBM", "XGB"]
df = pd.read_parquet(f"{DATA}/hc.parquet"); y = df.TARGET.values
splits = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(df, y))
tr, te = splits[K]
fit_i, val_i = train_test_split(tr, test_size=0.1, stratify=y[tr], random_state=SEED + K)
T = df.iloc[te].reset_index(drop=True); X = T[HC_RAW]
old = np.where(T.age_years.values >= 62)[0]
changeable = {"action", "slow", "derived"}
res, REAS, REJ = {}, {}, {}
for name in MODELS:
    m = Model(name, HC, HC_CAT, True, seed=SEED).fit(df.iloc[fit_i][HC_RAW], y[fit_i], df.iloc[val_i][HC_RAW], y[val_i])
    c = float(np.quantile(m.predict_proba(df.iloc[val_i][HC_RAW]), 0.85))
    p = m.predict_proba(X); rej = p > c; idx = np.where(rej)[0]
    C = m.contrib(X.iloc[idx]); R = top_reasons(C, 4)
    V = C.values; pos = np.clip(V, 0, None)
    role = {f: HC.get(f, ("", "derived", 0))[1] for f in C.columns}
    v, e = age_rule(m, X.iloc[old].reset_index(drop=True), "age_years", np.arange(21.0, 62.0, 1.0))
    REAS[name] = dict(zip(idx, R)); REJ[name] = rej
    res[name] = dict(n_rejected=int(len(idx)),
                     coverage4_mean=float(np.mean(-np.sort(-pos, axis=1)[:, :4].sum(1) / pos.sum(1))),
                     opaque_any=float(np.mean([any(f in HC_OPAQUE for f in r) for r in R])),
                     opaque_top1=float(np.mean([len(r) > 0 and r[0] in HC_OPAQUE for r in R])),
                     any_changeable=float(np.mean([any(role[f] in changeable for f in r) for r in R])),
                     age_rule_violation=float(v))
    print(name, res[name], flush=True)
pairs = {}
for i, a in enumerate(MODELS):
    for b in MODELS[i + 1:]:
        both = np.where(REJ[a] & REJ[b])[0]
        pairs[f"{a}-{b}"] = float(np.mean([jaccard(REAS[a][j], REAS[b][j]) for j in both]))
allrej = int(np.logical_and.reduce([REJ[n] for n in MODELS]).sum())

base = json.load(open(f"{RES}/hc_explain.json"))
ref = {n: {k: base[f"{n}_full"][k] for k in res[n]} for n in MODELS}
ref_pairs = {k: v["reasons_jaccard"] for k, v in base["pairs"].items()} if "pairs" in base else {}
diff = {n: {k: res[n][k] - ref[n][k] for k in res[n] if k != "n_rejected"} for n in MODELS}
out = dict(fold=K + 1, n_test=len(te), fold2=res, fold1=ref, diff=diff, pairs_fold2=pairs, pairs_fold1=ref_pairs,
           rejected_by_all4_fold2=allrej, rejected_by_all4_fold1=base.get("rejected_by_all4"),
           max_abs_diff={k: float(max(abs(diff[n][k]) for n in MODELS)) for k in diff["LR"]})
json.dump(out, open(f"{RES}/hc_fold2_check.json", "w"), indent=1)
print(json.dumps(out["max_abs_diff"], indent=1), pairs, ref_pairs)
