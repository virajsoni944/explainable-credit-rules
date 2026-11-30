"""Explanation tests on South German Credit across the 10 x 5 repeated cross-validation.

Each applicant is a test case once per repeat (10 times), always under a model trained on a
different 80% of the data. That gives a natural retraining-stability test.
Cut-off: reject when P(bad) > 1/6 (cost of approving a bad loan is 5, of rejecting a good one 1).
Recourse: shorter duration (down to 6 months), smaller amount (down to 20%), or adding a guarantor.
Usage: python explain_sgc.py <data dir> <results dir>
"""
import json, os, sys, warnings, time
import numpy as np, pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
from m2lib import *

DATA, RES = sys.argv[1], sys.argv[2]
SEED, CUT = 2026, 1 / 6
MODELS = ["LR", "EBM", "XGBM", "XGB"]
df = pd.read_parquet(f"{DATA}/sgc.parquet")
y = df.bad.values
xp = dict(n_estimators=300, max_depth=3, learning_rate=0.05, min_child_weight=5, subsample=0.8, colsample_bytree=0.8)
rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=SEED)

rej = {m: np.zeros((10, len(df)), bool) for m in MODELS}
reasons = {m: [dict() for _ in range(10)] for m in MODELS}
rec = {m: {"duration": [], "amount": [], "guarantor": [], "dur_viol": [], "amt_viol": []} for m in MODELS}
contrib_rows = {m: [] for m in MODELS}
age_neg = {m: [] for m in MODELS}
age_viol = {m: [] for m in MODELS}
ex_models = {}
for k, (tr, te) in enumerate(rskf.split(df, y)):
    rep = k // 5
    for name in MODELS:
        m = Model(name, SGC, SGC_CAT, False, seed=SEED + rep, xgb_params=xp).fit(df.iloc[tr][SGC_RAW], y[tr])
        X = df.iloc[te][SGC_RAW]
        p = m.predict_proba(X)
        r = p > CUT
        rej[name][rep, te] = r
        C = m.contrib(X)
        contrib_rows[name].append(C.assign(_row=te, _rep=rep))
        old = X.age.values >= 62
        if old.any():
            age_neg[name].extend(list(C["age"].values[old] > 1e-9))
            Xo = X.iloc[np.where(old)[0]].reset_index(drop=True)
            g_ = np.arange(19, 62)
            Z_ = Xo.loc[Xo.index.repeat(len(g_))].reset_index(drop=True); Z_["age"] = np.tile(g_, len(Xo))
            best_ = m.predict_proba(Z_).reshape(len(Xo), len(g_)).min(1)
            age_viol[name].extend(list(m.predict_proba(Xo) > best_ + 1e-4))
        idx = np.where(r)[0]
        for j, rr in zip(te[idx], top_reasons(C.iloc[idx], 4)):
            reasons[name][rep][j] = rr
        # recourse paths for rejected applicants
        Xr = X.iloc[idx].reset_index(drop=True)
        if len(Xr):
            durs = np.arange(0, 61)            # months to shorten by
            Z = Xr.loc[Xr.index.repeat(len(durs))].reset_index(drop=True)
            Z["duration"] = np.maximum(Z["duration"].values - np.tile(durs, len(Xr)), 6)
            pd_ = m.predict_proba(Z).reshape(len(Xr), len(durs))
            ok = pd_ <= CUT
            first = np.where(ok.any(1), ok.argmax(1), -1)
            rec[name]["duration"] += [np.nan if f < 0 else float(durs[f] / Xr.duration[i]) for i, f in enumerate(first)]
            rec[name]["dur_viol"] += list((np.diff(pd_, axis=1) > 1e-4).any(1))
            g = np.round(np.arange(1.0, 0.1999, -0.02), 4)
            Z = Xr.loc[Xr.index.repeat(len(g))].reset_index(drop=True)
            Z["amount"] = Z["amount"].values * np.tile(g, len(Xr))
            pa = m.predict_proba(Z).reshape(len(Xr), len(g))
            ok = pa <= CUT
            first = np.where(ok.any(1), ok.argmax(1), -1)
            rec[name]["amount"] += [np.nan if f < 0 else float(1 - g[f]) for f in first]
            rec[name]["amt_viol"] += list((np.diff(pa, axis=1) > 1e-4).any(1))
            Z = Xr.copy(); Z["other_debtors"] = 3
            rec[name]["guarantor"] += list(m.predict_proba(Z) <= CUT)
        if k == 0:
            ex_models[name] = (m, te)
    print("split", k, flush=True)

out = {}
for name in MODELS:
    allR = [r for rep in range(10) for r in reasons[name][rep].values()]
    C = pd.concat(contrib_rows[name])
    Ci = C[[c for c in C.columns if not c.startswith("_")]]
    rj = np.concatenate([rej[name][rep][C._row.values[C._rep.values == rep]] for rep in range(10)])
    V = Ci.values[rj]; pos = np.clip(V, 0, None)
    cov = -np.sort(-pos, axis=1)[:, :4].sum(1) / pos.sum(1)
    role = {f: SGC[f][1] for f in Ci.columns}
    d = np.array(rec[name]["duration"]); a = np.array(rec[name]["amount"]); gtr = np.array(rec[name]["guarantor"])
    freq = pd.Series([f for r in allR for f in r]).value_counts() / len(allR)
    # retraining stability: same applicant rejected in two different repeats
    J, T1, n_pairs = [], [], 0
    for j in range(len(df)):
        reps = [rep for rep in range(10) if j in reasons[name][rep]]
        for a_ in range(len(reps)):
            for b_ in range(a_ + 1, len(reps)):
                J.append(jaccard(reasons[name][reps[a_]][j], reasons[name][reps[b_]][j]))
                T1.append(reasons[name][reps[a_]][j][:1] == reasons[name][reps[b_]][j][:1])
    R = rej[name]
    unstable = ((R.any(0)) & (~R.all(0))).sum() / max(R.any(0).sum(), 1)
    out[name] = dict(
        share_rejected=float(R.mean()), coverage4_mean=float(cov.mean()),
        n_adverse_mean=float((V > 0).sum(1).mean()),
        any_changeable=float(np.mean([any(role[f] in ("action", "slow") for f in r) for r in allR])),
        none_changeable=float(np.mean([not any(role[f] in ("action", "slow") for f in r) for r in allR])),
        reason_freq={k_: float(v) for k_, v in freq.head(12).items()},
        retrain_reasons_jaccard=float(np.mean(J)), retrain_top1_same=float(np.mean(T1)),
        retrain_identical_set=float(np.mean(np.array(J) == 1)),
        decision_unstable_share=float(unstable),
        recourse_duration_feasible=float(np.mean(~np.isnan(d))),
        recourse_duration_median_cut=float(np.nanmedian(d)) if np.any(~np.isnan(d)) else None,
        recourse_amount_feasible=float(np.mean(~np.isnan(a))),
        recourse_amount_within_50=float(np.mean(a <= 0.5 + 1e-9)),
        recourse_amount_median_cut=float(np.nanmedian(a)) if np.any(~np.isnan(a)) else None,
        recourse_guarantor=float(gtr.mean()),
        duration_nonmonotone=float(np.mean(rec[name]["dur_viol"])), amount_nonmonotone=float(np.mean(rec[name]["amt_viol"])),
        n_age62=int(len(age_neg[name])), age62_negative_share=float(np.mean(age_neg[name])) if age_neg[name] else None,
        age_rule_violation=float(np.mean(age_viol[name])) if age_viol[name] else None,
    )
# cross-model agreement on reasons, same repeat
pairs = {}
for i, a_ in enumerate(MODELS):
    for b_ in MODELS[i + 1:]:
        J, T1, dj = [], [], []
        for rep in range(10):
            both = set(reasons[a_][rep]) & set(reasons[b_][rep])
            J += [jaccard(reasons[a_][rep][j], reasons[b_][rep][j]) for j in both]
            T1 += [reasons[a_][rep][j][:1] == reasons[b_][rep][j][:1] for j in both]
            dj.append((rej[a_][rep] & rej[b_][rep]).sum() / (rej[a_][rep] | rej[b_][rep]).sum())
        pairs[f"{a_}-{b_}"] = dict(reasons_jaccard=float(np.mean(J)), top1_same=float(np.mean(T1)),
                                   decision_jaccard=float(np.mean(dj)))
out["pairs"] = pairs

# worked example: an applicant rejected by XGB in split 0, near the median PD of rejections,
# whom a shorter duration alone can bring under the cut-off
m, te = ex_models["XGB"]
X = df.iloc[te][SGC_RAW]
p = m.predict_proba(X)
idx = np.where(p > CUT)[0]
best = None
for j in idx[np.argsort(np.abs(p[idx] - np.median(p[idx])))]:
    x = X.iloc[[j]]
    for cut_m in range(1, int(x.duration.iloc[0]) - 5):
        z = x.copy(); z["duration"] = x.duration.iloc[0] - cut_m
        if m.predict_proba(z)[0] <= CUT:
            best = (j, cut_m); break
    if best:
        break
j, cut_m = best
x = X.iloc[[j]]
ex = dict(row=int(te[j]), actual_bad=int(y[te[j]]), duration=int(x.duration.iloc[0]), amount=float(x.amount.iloc[0]),
          age=int(x.age.iloc[0]), pd=float(p[j]), cutoff=CUT, duration_cut_months=int(cut_m))
z = x.copy(); z["duration"] = x.duration.iloc[0] - cut_m; ex["pd_after"] = float(m.predict_proba(z)[0])
for name in MODELS:
    mm, _ = ex_models[name]
    cc = mm.contrib(x).iloc[0].sort_values(ascending=False).head(4)
    ex[name] = dict(pd=float(mm.predict_proba(x)[0]), rejected=bool(mm.predict_proba(x)[0] > CUT),
                    reasons=[[f, SGC[f][0], float(v), (x[f].iloc[0].item() if hasattr(x[f].iloc[0], "item") else x[f].iloc[0])]
                             for f, v in cc.items()])
    z2 = x.copy(); z2["other_debtors"] = 3
    ex[name]["pd_with_guarantor"] = float(mm.predict_proba(z2)[0])
out["example"] = ex
json.dump(out, open(f"{RES}/sgc_explain.json", "w"), indent=1, default=float)
print(json.dumps({k: v for k, v in out.items() if k in MODELS}, indent=0, default=float)[:3000])
