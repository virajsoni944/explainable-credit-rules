"""Explanation tests on Home Credit, fold 0 (61,503 held-out applications).

For each model the approval cut-off is the 85th percentile of its held-out validation
predictions (15% of applicants rejected). The tests map to the legal requirements in the paper:
  T1 principal reasons     top-4 adverse factors per rejected applicant (Reg B, RBI FPC, CCD2 Art 18(8))
  T2 meaningful reasons    share of rejections whose reasons cite opaque external scores
  T3 coverage              share of the applicant's total adverse contribution the 4 reasons capture
  T4 actionability         share of rejections with at least one reason the applicant can change
  T5 consistency           agreement of reasons across equally accurate models
  T6 stability             agreement of reasons when the same model is retrained with new seeds,
                           and when SHAP uses a different reference distribution
  T7 recourse              smallest income rise / loan cut / term extension that flips the decision,
                           and whether the model's response along that path is monotone
  T8 counterfactuals       DiCE success, sparsity and run time
  T9 age                   share of applicants aged 62+ for whom age raises predicted risk
Usage: python explain_hc.py <data dir> <results dir>
"""
import json, os, sys, time, pickle, warnings
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
from m2lib import *

DATA, RES = sys.argv[1], sys.argv[2]
SEED = 2026
MODELS = ["LR", "EBM", "XGBM", "XGB"]
rng = np.random.default_rng(SEED)
out = {}

df = pd.read_parquet(f"{DATA}/hc.parquet")
y = df.TARGET.values
info = pd.DataFrame(json.load(open(f"{RES}/hc_fold_info.json")))
cut = {(r.model, r.features): r.cut85 for r in info[info.fold == 0].itertuples()}
skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
tr, te = next(iter(skf.split(df, y)))
fit_i, val_i = train_test_split(tr, test_size=0.1, stratify=y[tr], random_state=SEED)
T = df.iloc[te].reset_index(drop=True)
Xte = T[HC_RAW]
M = {(n, fs): pickle.load(open(f"{RES}/hc_fold0_{n}_{fs}.pkl", "rb")) for n in MODELS for fs in ("full", "noext")}

# ---------------- T1-T4: reasons per model ----------------
P, REJ, C, REASONS, tim = {}, {}, {}, {}, {}
for key, m in M.items():
    P[key] = m.predict_proba(Xte)
    REJ[key] = P[key] > cut[key]
    t0 = time.time(); C[key] = m.contrib(Xte); tim[key] = (time.time() - t0) / len(Xte) * 1000
    idx = np.where(REJ[key])[0]
    R = top_reasons(C[key].iloc[idx], 4)
    REASONS[key] = dict(zip(idx, R))
    ok_ = (P[key] > 1e-12) & (P[key] < 1 - 1e-12)          # log-odds are not representable outside this range
    resid = np.log(P[key][ok_] / (1 - P[key][ok_])) - C[key].sum(1).values[ok_]
    additivity = float(np.max(np.abs(resid - np.median(resid))))   # constant intercept -> zero when exactly additive
    V = C[key].iloc[idx].values
    pos = np.clip(V, 0, None)
    top4 = -np.sort(-pos, axis=1)[:, :4].sum(1)
    role = {f: HC.get(f, ("", "derived", 0))[1] for f in C[key].columns}
    changeable = {"action", "slow", "derived"}
    freq = pd.Series([f for r in R for f in r]).value_counts() / len(R)
    out[f"{key[0]}_{key[1]}"] = dict(
        n_test=len(Xte), n_rejected=int(len(idx)), share_rejected=float(len(idx) / len(Xte)),
        default_rate_rejected=float(T.TARGET.values[idx].mean()),
        shap_ms_per_applicant=tim[key], additivity_resid_sd=additivity,
        opaque_any=float(np.mean([any(f in HC_OPAQUE for f in r) for r in R])),
        opaque_top1=float(np.mean([len(r) > 0 and r[0] in HC_OPAQUE for r in R])),
        opaque_all4=float(np.mean([len(r) > 0 and all(f in HC_OPAQUE for f in r[:3]) for r in R])),
        coverage4_mean=float(np.mean(top4 / pos.sum(1))), coverage4_median=float(np.median(top4 / pos.sum(1))),
        n_adverse_mean=float((V > 0).sum(1).mean()), n_adverse_median=float(np.median((V > 0).sum(1))),
        any_changeable=float(np.mean([any(role[f] in changeable for f in r) for r in R])),
        none_changeable=float(np.mean([not any(role[f] in changeable for f in r) for r in R])),
        reason_freq={k: float(v) for k, v in freq.items()},
        top1_freq={k: float(v) for k, v in (pd.Series([r[0] for r in R if r]).value_counts() / len(R)).items()},
    )
    # T9 age: Reg B 1002.6(b)(2)(ii) -- elderly applicants may not be assigned a negative value for age
    old = np.where(T.age_years.values >= 62)[0]
    if "age_years" in C[key].columns:
        out[f"{key[0]}_{key[1]}"]["n_age62plus"] = int(len(old))
        out[f"{key[0]}_{key[1]}"]["age62_negative_share"] = float((C[key]["age_years"].values[old] > 1e-9).mean())
        v, e = age_rule(m, Xte.iloc[old].reset_index(drop=True), "age_years", np.arange(21.0, 62.0, 1.0))
        out[f"{key[0]}_{key[1]}"]["age_rule_violation"] = v; out[f"{key[0]}_{key[1]}"]["age_rule_excess_pd"] = e
    print(key, out[f"{key[0]}_{key[1]}"]["n_rejected"], round(out[f"{key[0]}_{key[1]}"]["opaque_any"], 3), flush=True)

# ---------------- T5: consistency across models (full features) ----------------
pairs = {}
for i, a in enumerate(MODELS):
    for b in MODELS[i + 1:]:
        A, B = (a, "full"), (b, "full")
        both = np.where(REJ[A] & REJ[B])[0]
        J = [jaccard(REASONS[A][j], REASONS[B][j]) for j in both]
        t1 = [REASONS[A][j][:1] == REASONS[B][j][:1] for j in both]
        pairs[f"{a}-{b}"] = dict(decision_jaccard=float((REJ[A] & REJ[B]).sum() / (REJ[A] | REJ[B]).sum()),
                                 n_both=int(len(both)), reasons_jaccard=float(np.mean(J)),
                                 top1_same=float(np.mean(t1)),
                                 identical_set=float(np.mean([j == 1 for j in J])))
out["pairs"] = pairs
json.dump(out, open(f"{RES}/hc_explain.json", "w"), indent=1, default=float)
allrej = np.where(np.logical_and.reduce([REJ[(m, "full")] for m in MODELS]))[0]
anyrej = np.where(np.logical_or.reduce([REJ[(m, "full")] for m in MODELS]))[0]
out["rejected_by_all4"] = int(len(allrej)); out["rejected_by_any"] = int(len(anyrej))

# ---------------- T6a: retraining with new seeds ----------------
seedres = {}
for name in ["XGB", "XGBM", "EBM"]:
    rejs, reas = [], []
    for s in range(1, 6):
        m = Model(name, HC, HC_CAT, True, seed=SEED + 100 * s).fit(
            df.iloc[fit_i][HC_RAW], y[fit_i], df.iloc[val_i][HC_RAW], y[val_i])
        c = np.quantile(m.predict_proba(df.iloc[val_i][HC_RAW]), 0.85)
        r = m.predict_proba(Xte) > c
        idx = np.where(r)[0]
        rejs.append(r); reas.append(dict(zip(idx, top_reasons(m.contrib(Xte.iloc[idx]), 4))))
        print("seed", name, s, flush=True)
    R = np.array(rejs)
    any_ = R.any(0); all_ = R.all(0)
    common = np.where(all_)[0]
    J, T1 = [], []
    for j in common:
        for a in range(5):
            for b in range(a + 1, 5):
                J.append(jaccard(reas[a][j], reas[b][j])); T1.append(reas[a][j][:1] == reas[b][j][:1])
    seedres[name] = dict(decision_unstable_share=float((any_ & ~all_).sum() / any_.sum()),
                         n_rejected_by_any_seed=int(any_.sum()), n_rejected_by_all_seeds=int(all_.sum()),
                         reasons_jaccard=float(np.mean(J)), top1_same=float(np.mean(T1)),
                         identical_set=float(np.mean(np.array(J) == 1)))
out["seeds"] = seedres
json.dump(out, open(f"{RES}/hc_explain.json", "w"), indent=1, default=float)

# ---------------- T6b: SHAP reference distribution ----------------
bg = df.iloc[rng.choice(fit_i, 200, replace=False)][HC_RAW]
bgres = {}
for name in ["XGB", "XGBM"]:
    key = (name, "full")
    idx = rng.choice(np.where(REJ[key])[0], 1000, replace=False)
    t0 = time.time()
    Ci = M[key].contrib(Xte.iloc[idx], method="interventional", background=bg)
    t_int = (time.time() - t0) / len(idx) * 1000
    Ri = top_reasons(Ci, 4)
    J = [jaccard(REASONS[key][j], r) for j, r in zip(idx, Ri)]
    bgres[name] = dict(n=len(idx), reasons_jaccard=float(np.mean(J)),
                       top1_same=float(np.mean([REASONS[key][j][:1] == r[:1] for j, r in zip(idx, Ri)])),
                       identical_set=float(np.mean(np.array(J) == 1)), interventional_ms=t_int)
out["background"] = bgres
json.dump(out, open(f"{RES}/hc_explain.json", "w"), indent=1, default=float)

# ---------------- T7: recourse paths ----------------
def path_scan(model, cutoff, X0, kind):
    if kind == "income":
        grid = np.round(np.arange(1.0, 3.0001, 0.02), 4)
    elif kind == "loan":
        grid = np.round(np.arange(1.0, 0.1999, -0.02), 4)
    else:  # term: annuity down, loan unchanged
        grid = np.round(np.arange(1.0, 0.4999, -0.01), 4)
    n, g = len(X0), len(grid)
    Z = X0.loc[X0.index.repeat(g)].reset_index(drop=True)
    mult = np.tile(grid, n)
    if kind == "income":
        Z["income"] = Z["income"] * mult
    elif kind == "loan":
        Z["credit_amount"] = Z["credit_amount"] * mult; Z["annuity"] = Z["annuity"] * mult
    else:
        Z["annuity"] = Z["annuity"] * mult
    p = model.predict_proba(Z).reshape(n, g)
    ok = p <= cutoff
    first = np.where(ok.any(1), ok.argmax(1), -1)
    change = np.where(first >= 0, np.abs(grid[np.clip(first, 0, None)] - 1), np.nan)
    viol = (np.diff(p, axis=1) > 1e-4).any(1)              # risk rises while the change helps
    relapse = np.array([f >= 0 and not ok[i, f:].all() for i, f in enumerate(first)])
    return change, viol, relapse, grid, p


rec = {}
samples = {}
rec_arrays = {}
for name in MODELS:
    key = (name, "full")
    idx = rng.choice(np.where(REJ[key])[0], 2000, replace=False)
    samples[name] = idx
    X0 = Xte.iloc[idx].reset_index(drop=True)
    r = {}
    for kind, cap in [("income", [0.25, 0.5, 1.0, 2.0]), ("loan", [0.1, 0.25, 0.5, 0.8]), ("term", [0.1, 0.25, 0.5])]:
        ch, viol, rel, grid, _ = path_scan(M[key], cut[key], X0, kind)
        rec_arrays[f"{name}_{kind}"] = ch
        r[kind] = dict(feasible_any=float(np.mean(~np.isnan(ch))),
                       median_change_if_feasible=float(np.nanmedian(ch)) if np.any(~np.isnan(ch)) else None,
                       **{f"feasible_within_{c}": float(np.mean(ch <= c + 1e-9)) for c in cap},
                       nonmonotone_share=float(viol.mean()), relapse_share=float(rel.mean()))
    rec[name] = r
    print("recourse", name, flush=True)
out["recourse"] = rec
pd.DataFrame(rec_arrays).to_parquet(f"{RES}/hc_recourse_paths.parquet")
json.dump(out, open(f"{RES}/hc_explain.json", "w"), indent=1, default=float)

# ---------------- worked example ----------------
key = ("XGB", "full")
cand = [j for j in allrej]
X0 = Xte.iloc[cand].reset_index(drop=True)
chI, _, _, _, _ = path_scan(M[key], cut[key], X0, "income")
chL, _, _, _, _ = path_scan(M[key], cut[key], X0, "loan")
chT, _, _, _, _ = path_scan(M[key], cut[key], X0, "term")
pr = P[key][cand]
ok = (~np.isnan(chI)) & (chI <= 1.0) & (~np.isnan(chL)) & (~np.isnan(chT))
order = np.argsort(np.abs(pr - np.median(pr[ok])) + (~ok) * 10)
ex = cand[order[0]]
lab = lambda f: HC.get(f, (f,))[0]
example = dict(test_row=int(ex), SK_ID_CURR=int(T.SK_ID_CURR[ex]), actual_default=int(T.TARGET[ex]),
               income=float(T.income[ex]), credit_amount=float(T.credit_amount[ex]), annuity=float(T.annuity[ex]),
               goods_price=float(T.goods_price[ex]), age=float(T.age_years[ex]),
               payment_to_income=float(T.annuity[ex] / T.income[ex]),
               income_rise=float(chI[order[0]]), loan_cut=float(chL[order[0]]), annuity_cut=float(chT[order[0]]))
for name in MODELS:
    k = (name, "full")
    cc = C[k].iloc[ex]
    top = cc.sort_values(ascending=False).head(4)
    example[name] = dict(pd=float(P[k][ex]), cutoff=float(cut[k]), rejected=bool(REJ[k][ex]),
                         reasons=[[f, lab(f), float(v), (None if f not in Xte.columns else
                                   (float(Xte.iloc[ex][f]) if not isinstance(Xte.iloc[ex][f], str) else Xte.iloc[ex][f]))]
                                  for f, v in top.items()])
    X1 = Xte.iloc[[ex]].reset_index(drop=True)
    for kind in ("income", "loan", "term"):
        ch, _, _, _, _ = path_scan(M[k], cut[k], X1, kind)
        example[name][f"{kind}_change"] = None if np.isnan(ch[0]) else float(ch[0])
out["example"] = example
json.dump(out, open(f"{RES}/hc_explain.json", "w"), indent=1, default=float)

# ---------------- T8: DiCE counterfactuals ----------------
import dice_ml
SENT = -999999.0  # DiCE rejects missing values; the wrapper maps this back to NaN


class Shifted:
    """Rescales PD so that the model's cut-off maps to 0.5, as DiCE assumes."""
    def __init__(self, m, c): self.m, self.c = m, c
    def predict_proba(self, X):
        p = np.clip(self.m.predict_proba(X[HC_RAW].replace(SENT, np.nan)), 1e-9, 1 - 1e-9)
        z = np.log(p / (1 - p)) - np.log(self.c / (1 - self.c))
        q = 1 / (1 + np.exp(-z))
        return np.c_[1 - q, q]
    def predict(self, X): return (self.predict_proba(X)[:, 1] > 0.5).astype(int)


ref = df.iloc[rng.choice(fit_i, 20000, replace=False)][HC_RAW + ["TARGET"]].reset_index(drop=True)
for c in HC_CAT:
    ref[c] = ref[c].astype(str)
cont = [c for c in HC_RAW if c not in HC_CAT]
ref[cont] = ref[cont].astype(float).fillna(SENT)
d = dice_ml.Data(dataframe=ref, continuous_features=cont, outcome_name="TARGET")
dsel = rng.choice(allrej, 50, replace=False)
dice = {}
for name in MODELS:
    k = (name, "full")
    exp = dice_ml.Dice(d, dice_ml.Model(model=Shifted(M[k], cut[k]), backend="sklearn"), method="random")
    succ, nchg, rel_inc, rel_loan, rel_ann, secs = [], [], [], [], [], []
    for j in dsel:
        q = Xte.iloc[[j]].copy()
        for c in HC_CAT:
            q[c] = q[c].astype(str)
        q[cont] = q[cont].astype(float).fillna(SENT)
        inc, cr, an = float(q.income.iloc[0]), float(q.credit_amount.iloc[0]), float(q.annuity.iloc[0])
        pr_ = {"income": [inc, inc * 3], "credit_amount": [cr * 0.2, cr], "annuity": [an * 0.5, an]}
        t0 = time.time()
        try:
            cf = exp.generate_counterfactuals(q, total_CFs=3, desired_class=0, random_seed=SEED,
                                              features_to_vary=["income", "credit_amount", "annuity"],
                                              permitted_range=pr_, posthoc_sparsity_param=None, verbose=False)
            E = cf.cf_examples_list[0].final_cfs_df
        except Exception:
            E = None
        secs.append(time.time() - t0)
        if E is None or len(E) == 0:
            succ.append(0); continue
        E = E[HC_RAW].astype({c: float for c in cont}).replace(SENT, np.nan)
        valid = (M[k].predict_proba(E) <= cut[k])
        succ.append(int(valid.any()))
        for _, row in E[valid].iterrows():
            ch = [abs(row[f] - q[f].iloc[0]) / max(abs(q[f].iloc[0]), 1e-9) > 1e-6 for f in ["income", "credit_amount", "annuity"]]
            nchg.append(sum(ch))
            rel_inc.append(row.income / inc - 1); rel_loan.append(row.credit_amount / cr - 1); rel_ann.append(row.annuity / an - 1)
    dice[name] = dict(n=len(dsel), success=float(np.mean(succ)), mean_features_changed=float(np.mean(nchg)) if nchg else None,
                      median_income_change=float(np.median(rel_inc)) if rel_inc else None,
                      median_loan_change=float(np.median(rel_loan)) if rel_loan else None,
                      median_annuity_change=float(np.median(rel_ann)) if rel_ann else None,
                      seconds_per_applicant=float(np.mean(secs)))
    print("dice", name, dice[name], flush=True)
    out["dice"] = dice; json.dump(out, open(f"{RES}/hc_explain.json", "w"), indent=1, default=float)
    if name == "XGB":
        q = Xte.iloc[[ex]].copy()
        for c in HC_CAT:
            q[c] = q[c].astype(str)
        q[cont] = q[cont].astype(float).fillna(SENT)
        inc, cr, an = float(q.income.iloc[0]), float(q.credit_amount.iloc[0]), float(q.annuity.iloc[0])
        try:
            cf = exp.generate_counterfactuals(q, total_CFs=3, desired_class=0, random_seed=SEED,
                                              features_to_vary=["income", "credit_amount", "annuity"],
                                              permitted_range={"income": [inc, inc * 3], "credit_amount": [cr * 0.2, cr],
                                                               "annuity": [an * 0.5, an]}, posthoc_sparsity_param=None, verbose=False)
            E = cf.cf_examples_list[0].final_cfs_df[["income", "credit_amount", "annuity"]].astype(float)
            E["pd"] = M[k].predict_proba(cf.cf_examples_list[0].final_cfs_df[HC_RAW].astype({c: float for c in cont}).replace(SENT, np.nan))
            out["example"]["dice_cfs"] = E.to_dict("records")
        except Exception as e:
            out["example"]["dice_cfs"] = str(e)
out["dice"] = dice
json.dump(out, open(f"{RES}/hc_explain.json", "w"), indent=1, default=float)
pd.DataFrame({f"{k[0]}_{k[1]}": v for k, v in P.items()}).assign(TARGET=T.TARGET).to_parquet(f"{RES}/hc_fold0_pred.parquet")
print("done")
