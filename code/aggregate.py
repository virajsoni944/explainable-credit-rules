"""Accuracy, cost and fairness summaries from the cross-validated predictions.

Home Credit: per fold, each model rejects applicants whose PD exceeds its own cut-off
(85th percentile of its validation predictions; 75th and 90th as sensitivity). Reported per fold,
then mean and standard deviation over the five folds, plus paired differences.
South German Credit: per repeat (all 1,000 applicants predicted once), cut-off 1/6.
Usage: python aggregate.py <data dir> <results dir>
"""
import json, os, sys
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss

DATA, RES = sys.argv[1], sys.argv[2]
MODELS = ["LR", "EBM", "XGBM", "XGB"]
S = {}


def ks(y, p):
    o = np.argsort(p); y = y[o]
    c1 = np.cumsum(y) / y.sum(); c0 = np.cumsum(1 - y) / (1 - y).sum()
    return float(np.max(np.abs(c1 - c0)))


# ---------------- Home Credit ----------------
oof = pd.read_parquet(f"{RES}/hc_oof.parquet")
hc = pd.read_parquet(f"{DATA}/hc.parquet")[["SK_ID_CURR", "credit_amount", "gender", "age_years", "family_status"]]
oof = oof.merge(hc, on="SK_ID_CURR")
info = pd.DataFrame(json.load(open(f"{RES}/hc_fold_info.json")))
rows = []
for (k, name, fs), g in info.groupby(["fold", "model", "features"]):
    r = g.iloc[0]
    d = oof[oof.fold == k]
    y, p = d.TARGET.values, d[f"{name}_{fs}"].values
    row = dict(fold=k, model=name, features=fs, auc=roc_auc_score(y, p), brier=brier_score_loss(y, p),
               logloss=log_loss(y, np.clip(p, 1e-7, 1 - 1e-7)), ks=ks(y, p), fit_seconds=r.fit_seconds,
               best_iteration=r.best_iteration)
    for c in ("85", "75", "90"):
        appr = p <= r[f"cut{c}"]
        row[f"approve_rate_{c}"] = appr.mean()
        row[f"bad_rate_{c}"] = y[appr].mean()
        row[f"defaulted_exposure_per10k_{c}"] = d.credit_amount.values[appr & (y == 1)].sum() / len(d) * 10000
        row[f"defaults_per10k_{c}"] = (appr & (y == 1)).sum() / len(d) * 10000
        row[f"recall_bad_{c}"] = (~appr & (y == 1)).sum() / (y == 1).sum()
    appr = p <= r.cut85
    for grp, mask in [("F", d.gender.values == "F"), ("M", d.gender.values == "M"),
                      ("age_lt30", d.age_years.values < 30), ("age_30_49", (d.age_years.values >= 30) & (d.age_years.values < 50)),
                      ("age_50p", d.age_years.values >= 50)]:
        row[f"approve_{grp}"] = appr[mask].mean()
        row[f"bad_rate_appr_{grp}"] = y[appr & mask].mean()
        row[f"default_rate_{grp}"] = y[mask].mean()
    row["air_gender"] = min(row["approve_F"], row["approve_M"]) / max(row["approve_F"], row["approve_M"])
    row["air_age"] = row["approve_age_lt30"] / max(row["approve_age_30_49"], row["approve_age_50p"])
    rows.append(row)
F = pd.DataFrame(rows)
F.to_csv(f"{RES}/hc_fold_metrics.csv", index=False)
num = [c for c in F.columns if c not in ("fold", "model", "features")]
agg = F.groupby(["model", "features"])[num].agg(["mean", "std"])
hcsum = {}
for (name, fs), r in agg.iterrows():
    hcsum[f"{name}_{fs}"] = {c: float(r[(c, "mean")]) for c in num} | {f"{c}_sd": float(r[(c, "std")]) for c in num}
# paired differences across folds
def pdiff(a, b, metric):
    A = F[(F.model == a[0]) & (F.features == a[1])].sort_values("fold")[metric].values
    B = F[(F.model == b[0]) & (F.features == b[1])].sort_values("fold")[metric].values
    d = A - B
    return dict(mean=float(d.mean()), min=float(d.min()), max=float(d.max()), n_pos=int((d > 0).sum()), n=len(d),
                rel=float((d / B).mean()), rel_min=float((d / B).min()), rel_max=float((d / B).max()))
diffs = {}
for metric in ["auc", "brier", "bad_rate_85", "defaulted_exposure_per10k_85", "defaults_per10k_85"]:
    for a in MODELS[:-1]:
        diffs[f"{metric}:{a}_full-XGB_full"] = pdiff((a, "full"), ("XGB", "full"), metric)
    for a in MODELS:
        diffs[f"{metric}:{a}_noext-{a}_full"] = pdiff((a, "noext"), (a, "full"), metric)
    diffs[f"{metric}:LR_noext-XGB_full"] = pdiff(("LR", "noext"), ("XGB", "full"), metric)
    diffs[f"{metric}:XGBM_noext-XGB_full"] = pdiff(("XGBM", "noext"), ("XGB", "full"), metric)
S["hc"] = hcsum; S["hc_diffs"] = diffs
S["hc_n_per_fold"] = int(len(oof) / 5)
S["hc_mean_credit"] = float(oof.credit_amount.mean())
S["hc_median_credit"] = float(oof.credit_amount.median())
S["hc_gender_counts"] = oof.gender.value_counts().to_dict()
S["hc_default_by_gender"] = oof.groupby("gender").TARGET.mean().to_dict()

# ---------------- South German Credit ----------------
o = pd.read_parquet(f"{RES}/sgc_oof.parquet")
sg = pd.read_parquet(f"{DATA}/sgc.parquet").reset_index().rename(columns={"index": "row"})
o = o.merge(sg[["row", "age", "foreign_worker", "personal_status_sex"]], on="row")
rows = []
for (name, rep), g in o.groupby(["model", "repeat"]):
    y, p = g.bad.values, g.p.values
    rej = p > 1 / 6
    cost = (5 * ((~rej) & (y == 1)).sum() + 1 * (rej & (y == 0)).sum()) / len(y)
    row = dict(model=name, repeat=rep, auc=roc_auc_score(y, p), brier=brier_score_loss(y, p), ks=ks(y, p),
               cost=cost, reject_rate=rej.mean(), bad_rate_approved=y[~rej].mean())
    young = g.age.values < 25
    row["approve_young"] = (~rej)[young].mean(); row["approve_older"] = (~rej)[~young].mean()
    row["air_age"] = row["approve_young"] / row["approve_older"]
    fw = g.foreign_worker.values == 1
    row["approve_foreign"] = (~rej)[fw].mean(); row["approve_nonforeign"] = (~rej)[~fw].mean()
    rows.append(row)
G = pd.DataFrame(rows)
G.to_csv(f"{RES}/sgc_repeat_metrics.csv", index=False)
num = [c for c in G.columns if c not in ("model", "repeat")]
sg_sum = {}
for name, g in G.groupby("model"):
    sg_sum[name] = {c: float(g[c].mean()) for c in num} | {f"{c}_sd": float(g[c].std()) for c in num}
sgd = {}
for metric in ["auc", "cost", "brier"]:
    for a in MODELS[:-1]:
        A = G[G.model == a].sort_values("repeat")[metric].values
        B = G[G.model == "XGB"].sort_values("repeat")[metric].values
        d = A - B
        sgd[f"{metric}:{a}-XGB"] = dict(mean=float(d.mean()), min=float(d.min()), max=float(d.max()), n_pos=int((d > 0).sum()), n=len(d))
    A = G[G.model == "XGBM"].sort_values("repeat")[metric].values
    B = G[G.model == "LR"].sort_values("repeat")[metric].values
    d = A - B
    sgd[f"{metric}:XGBM-LR"] = dict(mean=float(d.mean()), min=float(d.min()), max=float(d.max()), n_pos=int((d > 0).sum()), n=len(d))
S["sgc"] = sg_sum; S["sgc_diffs"] = sgd
S["sgc_n_young"] = int((sg.age < 25).sum()); S["sgc_n_foreign"] = int((sg.foreign_worker == 1).sum()); S["sgc_n_age62"] = int((sg.age >= 62).sum())
json.dump(S, open(f"{RES}/summary.json", "w"), indent=1, default=float)
for k in MODELS:
    for fs in ("full", "noext"):
        v = hcsum.get(f"{k}_{fs}")
        if v:
            print(k, fs, round(v["auc"], 4), round(v["auc_sd"], 4), round(v["bad_rate_85"], 4),
                  round(v["defaulted_exposure_per10k_85"] / 1e6, 2), round(v["air_gender"], 3))
for k in MODELS:
    v = sg_sum[k]; print("SGC", k, round(v["auc"], 4), round(v["cost"], 4), round(v["air_age"], 3))
