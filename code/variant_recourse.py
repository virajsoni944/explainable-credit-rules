"""Recourse-monotone XGBoost (XGBR): XGBM plus monotone constraints on the inputs that a
'borrow less' counterfactual changes (loan amount +1, annuity +1, loan relative to goods price +1).
With these, every input moved by a smaller loan at the same term pushes risk in the same direction,
so that recourse path is monotone by construction. Runs the same 5-fold CV as run_models.py and the
fold-0 explanation and recourse tests, so results are directly comparable.
Saves the fold-1 model for dice_xgbr.py.
Usage: python variant_recourse.py <data dir> <results dir>
"""
import json, os, sys, pickle, time, warnings
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import roc_auc_score, brier_score_loss
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
from m2lib import *

DATA, RES = sys.argv[1], sys.argv[2]


def ks(y, p):
    o = np.argsort(p); y = y[o]
    c1 = np.cumsum(y) / y.sum(); c0 = np.cumsum(1 - y) / (1 - y).sum()
    return float(np.max(np.abs(c1 - c0)))


SEED = 2026
HC2 = dict(HC)
for f in ("credit_amount", "annuity", "credit_to_goods"):
    HC2[f] = (HC[f][0], HC[f][1], +1)
df = pd.read_parquet(f"{DATA}/hc.parquet"); y = df.TARGET.values
skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
rows, out = [], {}
for k, (tr, te) in enumerate(skf.split(df, y)):
    fit_i, val_i = train_test_split(tr, test_size=0.1, stratify=y[tr], random_state=SEED + k)
    m = Model("XGBM", HC2, HC_CAT, True, seed=SEED).fit(df.iloc[fit_i][HC_RAW], y[fit_i], df.iloc[val_i][HC_RAW], y[val_i])
    cut = float(np.quantile(m.predict_proba(df.iloc[val_i][HC_RAW]), 0.85))
    p = m.predict_proba(df.iloc[te][HC_RAW]); yt = y[te]; appr = p <= cut
    rows.append(dict(fold=k, auc=roc_auc_score(yt, p), brier=brier_score_loss(yt, p), ks=ks(yt, p), bad_rate_85=yt[appr].mean(),
                     defaulted_exposure_per10k_85=df.credit_amount.values[te][appr & (yt == 1)].sum() / len(te) * 10000,
                     fit_seconds=m.fit_seconds))
    print("fold", k, rows[-1], flush=True)
    if k == 0:
        m0, cut0, te0 = m, cut, te
        pickle.dump(m, open(f"{RES}/hc_fold0_XGBR_full.pkl", "wb"))
F = pd.DataFrame(rows)
F.to_csv(f"{RES}/hc_xgbr_fold_metrics.csv", index=False)
base = pd.read_csv(f"{RES}/hc_fold_metrics.csv")
out["cv"] = {c: float(F[c].mean()) for c in F.columns if c != "fold"} | {f"{c}_sd": float(F[c].std()) for c in F.columns if c != "fold"}
for ref in ("XGB", "XGBM"):
    B = base[(base.model == ref) & (base.features == "full")].sort_values("fold")
    for c in ("auc", "defaulted_exposure_per10k_85"):
        d = F.sort_values("fold")[c].values - B[c].values
        out[f"diff_{c}_vs_{ref}"] = dict(mean=float(d.mean()), min=float(d.min()), max=float(d.max()),
                                          rel=float((d / B[c].values).mean()), n_pos=int((d > 0).sum()))

# fold-0 explanation and recourse tests, same samples and grids as explain_hc.py
T = df.iloc[te0].reset_index(drop=True); X = T[HC_RAW]
p = m0.predict_proba(X); rej = p > cut0; idx = np.where(rej)[0]
C = m0.contrib(X.iloc[idx]); R = top_reasons(C, 4)
pos = np.clip(C.values, 0, None)
role = {f: HC.get(f, ("", "derived", 0))[1] for f in C.columns}
out["reasons"] = dict(n_rejected=int(len(idx)),
                      opaque_any=float(np.mean([any(f in HC_OPAQUE for f in r) for r in R])),
                      coverage4_mean=float(np.mean(-np.sort(-pos, axis=1)[:, :4].sum(1) / pos.sum(1))),
                      any_changeable=float(np.mean([any(role[f] in ("action", "slow", "derived") for f in r) for r in R])))
old = np.where(T.age_years.values >= 62)[0]
v, e = age_rule(m0, X.iloc[old].reset_index(drop=True), "age_years", np.arange(21.0, 62.0, 1.0))
out["age_rule_violation"] = v
rng = np.random.default_rng(SEED)
# the same random stream position as explain_hc.py is not reproducible here; draw a fresh sample of 2,000
X0 = X.iloc[rng.choice(idx, 2000, replace=False)].reset_index(drop=True)


def scan(kind):
    grid = {"income": np.round(np.arange(1.0, 3.0001, 0.02), 4), "loan": np.round(np.arange(1.0, 0.1999, -0.02), 4),
            "term": np.round(np.arange(1.0, 0.4999, -0.01), 4)}[kind]
    n, g = len(X0), len(grid)
    Z = X0.loc[X0.index.repeat(g)].reset_index(drop=True); mult = np.tile(grid, n)
    if kind == "income": Z["income"] *= mult
    elif kind == "loan": Z["credit_amount"] *= mult; Z["annuity"] *= mult
    else: Z["annuity"] *= mult
    pp = m0.predict_proba(Z).reshape(n, g); ok = pp <= cut0
    first = np.where(ok.any(1), ok.argmax(1), -1)
    ch = np.where(first >= 0, np.abs(grid[np.clip(first, 0, None)] - 1), np.nan)
    relapse = np.array([f >= 0 and not ok[i, f:].all() for i, f in enumerate(first)])
    return dict(feasible_any=float(np.mean(~np.isnan(ch))),
                **{f"feasible_within_{c}": float(np.mean(ch <= c + 1e-9)) for c in (0.1, 0.25, 0.5, 0.8, 1.0, 2.0)},
                nonmonotone_share=float((np.diff(pp, axis=1) > 1e-4).any(1).mean()), relapse_share=float(relapse.mean()),
                relapse_given_feasible=float(relapse.sum() / max((~np.isnan(ch)).sum(), 1)))


out["recourse"] = {k: scan(k) for k in ("income", "loan", "term")}
json.dump(out, open(f"{RES}/hc_xgbr.json", "w"), indent=1)
print(json.dumps(out, indent=1))
