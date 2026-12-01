"""T8 (DiCE) and the worked example for the recourse-monotone XGBoost (XGBR).

Uses the fold-1 XGBR model saved by variant_recourse.py. The 50 DiCE applicants are the same as in
explain_hc.py: the random draws of that script are replayed in the same order and with the same
population sizes, so the generator reaches the same state before the DiCE sample is drawn.
Results are added to hc_xgbr.json under "dice" and "example".
Usage: python dice_xgbr.py <data dir> <results dir>
"""
import json, os, sys, pickle, time, warnings
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
from m2lib import *
import dice_ml

DATA, RES = sys.argv[1], sys.argv[2]
SEED = 2026
MODELS = ["LR", "EBM", "XGBM", "XGB"]
rng = np.random.default_rng(SEED)

df = pd.read_parquet(f"{DATA}/hc.parquet"); y = df.TARGET.values
info = pd.DataFrame(json.load(open(f"{RES}/hc_fold_info.json")))
cut = {r.model: r.cut85 for r in info[(info.fold == 0) & (info.features == "full")].itertuples()}
skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
tr, te = next(iter(skf.split(df, y)))
fit_i, val_i = train_test_split(tr, test_size=0.1, stratify=y[tr], random_state=SEED)
T = df.iloc[te].reset_index(drop=True); Xte = T[HC_RAW]
P = pd.read_parquet(f"{RES}/hc_fold0_pred.parquet")
REJ = {n: P[f"{n}_full"].values > cut[n] for n in MODELS}
allrej = np.where(np.logical_and.reduce([REJ[n] for n in MODELS]))[0]

# replay explain_hc.py's draws: T6b background, T6b samples (XGB, XGBM), T7 samples (4 models), DiCE reference
rng.choice(fit_i, 200, replace=False)
for n in ["XGB", "XGBM"]:
    rng.choice(np.where(REJ[n])[0], 1000, replace=False)
for n in MODELS:
    rng.choice(np.where(REJ[n])[0], 2000, replace=False)
ref = df.iloc[rng.choice(fit_i, 20000, replace=False)][HC_RAW + ["TARGET"]].reset_index(drop=True)
dsel = rng.choice(allrej, 50, replace=False)

M = pickle.load(open(f"{RES}/hc_fold0_XGBR_full.pkl", "rb"))
info_x = json.load(open(f"{RES}/hc_xgbr.json"))
# cut-off: 85th percentile of the validation predictions, as in variant_recourse.py
cutR = float(np.quantile(M.predict_proba(df.iloc[val_i][HC_RAW]), 0.85))
pR = M.predict_proba(Xte)
out = dict(cutoff=cutR, dsel_rejected_by_XGBR=float(np.mean(pR[dsel] > cutR)))

SENT = -999999.0


class Shifted:
    def __init__(self, m, c): self.m, self.c = m, c
    def predict_proba(self, X):
        p = np.clip(self.m.predict_proba(X[HC_RAW].replace(SENT, np.nan)), 1e-9, 1 - 1e-9)
        z = np.log(p / (1 - p)) - np.log(self.c / (1 - self.c))
        q = 1 / (1 + np.exp(-z))
        return np.c_[1 - q, q]
    def predict(self, X): return (self.predict_proba(X)[:, 1] > 0.5).astype(int)


for c in HC_CAT:
    ref[c] = ref[c].astype(str)
cont = [c for c in HC_RAW if c not in HC_CAT]
ref[cont] = ref[cont].astype(float).fillna(SENT)
d = dice_ml.Data(dataframe=ref, continuous_features=cont, outcome_name="TARGET")
exp = dice_ml.Dice(d, dice_ml.Model(model=Shifted(M, cutR), backend="sklearn"), method="random")


def prep(j):
    q = Xte.iloc[[j]].copy()
    for c in HC_CAT:
        q[c] = q[c].astype(str)
    q[cont] = q[cont].astype(float).fillna(SENT)
    return q


def run(q):
    inc, cr, an = float(q.income.iloc[0]), float(q.credit_amount.iloc[0]), float(q.annuity.iloc[0])
    cf = exp.generate_counterfactuals(q, total_CFs=3, desired_class=0, random_seed=SEED,
                                      features_to_vary=["income", "credit_amount", "annuity"],
                                      permitted_range={"income": [inc, inc * 3], "credit_amount": [cr * 0.2, cr],
                                                       "annuity": [an * 0.5, an]},
                                      posthoc_sparsity_param=None, verbose=False)
    return cf.cf_examples_list[0].final_cfs_df


succ, nchg, rel_inc, rel_loan, rel_ann, secs, n_rej = [], [], [], [], [], [], 0
for j in dsel:
    if pR[j] <= cutR:      # XGBR already approves this applicant: no counterfactual needed
        continue
    n_rej += 1
    q = prep(j); inc, cr, an = float(q.income.iloc[0]), float(q.credit_amount.iloc[0]), float(q.annuity.iloc[0])
    t0 = time.time()
    try:
        E = run(q)
    except Exception:
        E = None
    secs.append(time.time() - t0)
    if E is None or len(E) == 0:
        succ.append(0); continue
    E = E[HC_RAW].astype({c: float for c in cont}).replace(SENT, np.nan)
    valid = M.predict_proba(E) <= cutR
    succ.append(int(valid.any()))
    for _, row in E[valid].iterrows():
        ch = [abs(row[f] - q[f].iloc[0]) / max(abs(q[f].iloc[0]), 1e-9) > 1e-6 for f in ["income", "credit_amount", "annuity"]]
        nchg.append(sum(ch))
        rel_inc.append(row.income / inc - 1); rel_loan.append(row.credit_amount / cr - 1); rel_ann.append(row.annuity / an - 1)
out["dice"] = dict(n=len(dsel), n_rejected_by_XGBR=n_rej, success=float(np.mean(succ)),
                   mean_features_changed=float(np.mean(nchg)) if nchg else None,
                   median_income_change=float(np.median(rel_inc)) if rel_inc else None,
                   median_loan_change=float(np.median(rel_loan)) if rel_loan else None,
                   median_annuity_change=float(np.median(rel_ann)) if rel_ann else None,
                   seconds_per_applicant=float(np.mean(secs)))
print("dice", out["dice"], flush=True)


def path_scan(model, cutoff, X0, kind):
    grid = {"income": np.round(np.arange(1.0, 3.0001, 0.02), 4), "loan": np.round(np.arange(1.0, 0.1999, -0.02), 4),
            "term": np.round(np.arange(1.0, 0.4999, -0.01), 4)}[kind]
    n, g = len(X0), len(grid)
    Z = X0.loc[X0.index.repeat(g)].reset_index(drop=True); mult = np.tile(grid, n)
    if kind == "income": Z["income"] *= mult
    elif kind == "loan": Z["credit_amount"] *= mult; Z["annuity"] *= mult
    else: Z["annuity"] *= mult
    p = model.predict_proba(Z).reshape(n, g); ok = p <= cutoff
    first = np.where(ok.any(1), ok.argmax(1), -1)
    return np.where(first >= 0, np.abs(grid[np.clip(first, 0, None)] - 1), np.nan)


# worked example: the same applicant as Table 8
ex = json.load(open(f"{RES}/hc_explain.json"))["example"]["test_row"]
C = M.contrib(Xte.iloc[[ex]]).iloc[0].sort_values(ascending=False).head(4)
lab = lambda f: HC.get(f, (f,))[0]
X1 = Xte.iloc[[ex]].reset_index(drop=True)
example = dict(pd=float(pR[ex]), cutoff=cutR, rejected=bool(pR[ex] > cutR),
               reasons=[[f, lab(f), float(v)] for f, v in C.items()],
               **{f"{k}_change": (None if np.isnan(c := path_scan(M, cutR, X1, k)[0]) else float(c))
                  for k in ("income", "loan", "term")})
try:
    q = prep(ex); E = run(q)
    E2 = E[["income", "credit_amount", "annuity"]].astype(float)
    E2["pd"] = M.predict_proba(E[HC_RAW].astype({c: float for c in cont}).replace(SENT, np.nan))
    example["dice_cfs"] = E2.to_dict("records")
except Exception as e:
    example["dice_cfs"] = str(e)
out["example"] = example
print("example", example, flush=True)
info_x["dice"] = out["dice"]; info_x["dice_meta"] = dict(cutoff=cutR, dsel_rejected_by_XGBR=out["dsel_rejected_by_XGBR"])
info_x["example"] = example
json.dump(info_x, open(f"{RES}/hc_xgbr.json", "w"), indent=1)
print("done")
