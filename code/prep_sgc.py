"""Prepare the South German Credit data (Groemping 2019 correction of the Statlog German credit data).

Input : SouthGermanCredit.asc from UCI dataset 573 (South German Credit, UPDATE)
Output: data/sgc.parquet with English column names, target bad=1, and a feature dictionary.
"""
import json, sys, os
import pandas as pd

RAW = sys.argv[1] if len(sys.argv) > 1 else "raw/sgc/SouthGermanCredit.asc"
OUT = sys.argv[2] if len(sys.argv) > 2 else "data"
os.makedirs(OUT, exist_ok=True)

names = ["status", "duration", "credit_history", "purpose", "amount", "savings",
         "employment_duration", "installment_rate", "personal_status_sex", "other_debtors",
         "present_residence", "property", "age", "other_installment_plans", "housing",
         "number_credits", "job", "people_liable", "telephone", "foreign_worker", "credit_risk"]
df = pd.read_csv(RAW, sep=r"\s+")
df.columns = names
df["bad"] = (df.pop("credit_risk") == 0).astype(int)

# Feature roles. 'protected' = kept out of the model, used only for fairness checks.
# 'action' = an applicant can change it at application time (used for counterfactuals).
# 'slow' = can change only over time; 'fixed' = cannot change.
spec = {
    "status":              ("Checking account status", "slow", "ordinal"),
    "duration":            ("Loan duration (months)", "action", "num"),
    "credit_history":      ("Credit history", "fixed", "ordinal"),
    "purpose":             ("Loan purpose", "fixed", "nominal"),
    "amount":              ("Loan amount (DM)", "action", "num"),
    "savings":             ("Savings", "slow", "ordinal"),
    "employment_duration": ("Time in current job", "slow", "ordinal"),
    "installment_rate":    ("Instalment as share of disposable income", "fixed", "ordinal"),
    "personal_status_sex": ("Sex and marital status", "protected", "nominal"),
    "other_debtors":       ("Co-applicant or guarantor", "action", "ordinal"),
    "present_residence":   ("Years at current address", "fixed", "ordinal"),
    "property":            ("Most valuable property", "slow", "ordinal"),
    "age":                 ("Age (years)", "fixed", "num"),
    "other_installment_plans": ("Other instalment plans", "slow", "ordinal"),
    "housing":             ("Housing", "slow", "ordinal"),
    "number_credits":      ("Number of credits at this bank", "fixed", "ordinal"),
    "job":                 ("Job type", "slow", "ordinal"),
    "people_liable":       ("Number of dependants", "fixed", "ordinal"),
    "telephone":           ("Telephone registered", "slow", "ordinal"),
    "foreign_worker":      ("Foreign worker", "protected", "nominal"),
}
df.to_parquet(f"{OUT}/sgc.parquet", index=False)
json.dump({k: {"label": v[0], "role": v[1], "kind": v[2]} for k, v in spec.items()},
          open(f"{OUT}/sgc_features.json", "w"), indent=1)
print(df.shape, "bad rate", round(df.bad.mean(), 4))
# default rate by level for ordinal features (used to choose monotone constraints)
for c in [k for k, v in spec.items() if v[2] == "ordinal"]:
    print(c, df.groupby(c).bad.agg(["mean", "size"]).round(3).to_dict("index"))
