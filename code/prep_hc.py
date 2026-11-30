"""Build the Home Credit modelling table: one row per loan application in application_train.csv,
with application fields plus readable aggregates of the applicant's credit history from the
bureau, previous-application, instalment, POS-cash and credit-card tables.

Usage: python prep_hc.py <dir with Home Credit csv/zip files> <out dir>
Every aggregate uses only records dated before the application (the tables are already
relative to the application date), so no outcome information enters the features.
"""
import gc, json, os, sys, zipfile
import numpy as np
import pandas as pd

SRC = sys.argv[1] if len(sys.argv) > 1 else "raw"
OUT = sys.argv[2] if len(sys.argv) > 2 else "data"
os.makedirs(OUT, exist_ok=True)


def read(name, usecols, dtype=None):
    """Read a csv either directly or from '<stem>_homecredit_data.zip'."""
    p = os.path.join(SRC, name)
    if os.path.exists(p):
        return pd.read_csv(p, usecols=usecols, dtype=dtype)
    z = os.path.join(SRC, name.replace(".csv", "_homecredit_data.zip"))
    with zipfile.ZipFile(z) as f:
        with f.open(name) as h:
            return pd.read_csv(h, usecols=usecols, dtype=dtype)


facts = {}

# ---------------- application table ----------------
app = pd.read_csv(os.path.join(SRC, "application_train.csv"))
facts["n_app"] = len(app); facts["n_app_cols"] = app.shape[1]
facts["default_rate"] = float(app.TARGET.mean()); facts["n_default"] = int(app.TARGET.sum())
facts["days_employed_365243"] = int((app.DAYS_EMPLOYED == 365243).sum())

X = pd.DataFrame({"SK_ID_CURR": app.SK_ID_CURR, "TARGET": app.TARGET})
X["income"] = app.AMT_INCOME_TOTAL
X["credit_amount"] = app.AMT_CREDIT
X["annuity"] = app.AMT_ANNUITY
X["goods_price"] = app.AMT_GOODS_PRICE
X["cash_loan"] = (app.NAME_CONTRACT_TYPE == "Cash loans").astype(int)
X["age_years"] = -app.DAYS_BIRTH / 365.25
emp = app.DAYS_EMPLOYED.where(app.DAYS_EMPLOYED != 365243)
X["years_employed"] = -emp / 365.25
X["no_employment_record"] = app.DAYS_EMPLOYED.eq(365243).astype(int)
X["years_since_registration_change"] = -app.DAYS_REGISTRATION / 365.25
X["years_since_id_change"] = -app.DAYS_ID_PUBLISH / 365.25
X["years_since_phone_change"] = -app.DAYS_LAST_PHONE_CHANGE / 365.25
X["own_car"] = (app.FLAG_OWN_CAR == "Y").astype(int)
X["car_age"] = app.OWN_CAR_AGE
X["own_realty"] = (app.FLAG_OWN_REALTY == "Y").astype(int)
X["n_children"] = app.CNT_CHILDREN
X["region_rating"] = app.REGION_RATING_CLIENT_W_CITY
X["region_population"] = app.REGION_POPULATION_RELATIVE
X["works_outside_home_city"] = app.REG_CITY_NOT_WORK_CITY
X["bureau_enquiries_year"] = app.AMT_REQ_CREDIT_BUREAU_YEAR
X["bureau_enquiries_quarter"] = app.AMT_REQ_CREDIT_BUREAU_QRT
for k in (1, 2, 3):
    X[f"ext_score_{k}"] = app[f"EXT_SOURCE_{k}"]
for c, short in [("NAME_INCOME_TYPE", "income_type"), ("NAME_EDUCATION_TYPE", "education"),
                 ("NAME_HOUSING_TYPE", "housing"), ("OCCUPATION_TYPE", "occupation"),
                 ("ORGANIZATION_TYPE", "employer_type")]:
    X[short] = app[c].fillna("Missing").astype("category")
# protected attributes: kept for fairness checks only
X["gender"] = app.CODE_GENDER
X["family_status"] = app.NAME_FAMILY_STATUS
del app; gc.collect()

# ---------------- bureau (other lenders, via credit bureau) ----------------
b = read("bureau.csv", ["SK_ID_CURR", "SK_ID_BUREAU", "CREDIT_ACTIVE", "DAYS_CREDIT",
                        "AMT_CREDIT_SUM", "AMT_CREDIT_SUM_DEBT", "AMT_CREDIT_SUM_OVERDUE",
                        "AMT_CREDIT_MAX_OVERDUE", "CNT_CREDIT_PROLONG", "CREDIT_DAY_OVERDUE"])
facts["n_bureau"] = len(b)
b["active"] = (b.CREDIT_ACTIVE == "Active").astype(int)
b["debt_active"] = b.AMT_CREDIT_SUM_DEBT.where(b.active == 1).clip(lower=0)
b["sum_active"] = b.AMT_CREDIT_SUM.where(b.active == 1)
g = b.groupby("SK_ID_CURR")
B = pd.DataFrame({
    "bureau_n_credits": g.size(),
    "bureau_n_active": g.active.sum(),
    "bureau_debt_active": g.debt_active.sum(),
    "bureau_credit_active": g.sum_active.sum(),
    "bureau_overdue_now": g.AMT_CREDIT_SUM_OVERDUE.sum(),
    "bureau_max_overdue_ever": g.AMT_CREDIT_MAX_OVERDUE.max(),
    "bureau_days_overdue_now": g.CREDIT_DAY_OVERDUE.max(),
    "bureau_n_prolonged": g.CNT_CREDIT_PROLONG.sum(),
    "bureau_years_since_last_credit": -g.DAYS_CREDIT.max() / 365.25,
})
B["bureau_debt_to_limit"] = (B.bureau_debt_active / B.bureau_credit_active.replace(0, np.nan)).clip(upper=5)
B = B.drop(columns="bureau_credit_active")
bid = b[["SK_ID_BUREAU", "SK_ID_CURR"]]
del b, g; gc.collect()

bb = read("bureau_balance.csv", ["SK_ID_BUREAU", "STATUS"], dtype={"STATUS": "category"})
facts["n_bureau_balance"] = len(bb)
bb = bb[~bb.STATUS.isin(["C", "X"])]
bb["late"] = (bb.STATUS != "0").astype(np.int8)
bb["late60"] = bb.STATUS.isin(["2", "3", "4", "5"]).astype(np.int8)
bb = bb.drop(columns="STATUS").merge(bid, on="SK_ID_BUREAU", how="inner")
g = bb.groupby("SK_ID_CURR")
B2 = pd.DataFrame({"bureau_share_months_late": g.late.mean(), "bureau_months_60plus_late": g.late60.sum()})
del bb, g, bid; gc.collect()

# ---------------- previous applications at Home Credit ----------------
p = read("previous_application.csv", ["SK_ID_CURR", "NAME_CONTRACT_STATUS", "DAYS_DECISION"])
facts["n_prev"] = len(p)
p["refused"] = (p.NAME_CONTRACT_STATUS == "Refused").astype(int)
p["approved"] = (p.NAME_CONTRACT_STATUS == "Approved").astype(int)
g = p.groupby("SK_ID_CURR")
P = pd.DataFrame({"prev_n_applications": g.size(), "prev_n_refused": g.refused.sum(),
                  "prev_n_approved": g.approved.sum(),
                  "prev_years_since_last_decision": -g.DAYS_DECISION.max() / 365.25})
P["prev_share_refused"] = P.prev_n_refused / P.prev_n_applications
del p, g; gc.collect()

# ---------------- instalment payments on previous Home Credit loans ----------------
ins = read("installments_payments.csv", ["SK_ID_CURR", "DAYS_INSTALMENT", "DAYS_ENTRY_PAYMENT",
                                          "AMT_INSTALMENT", "AMT_PAYMENT"],
           dtype={"DAYS_INSTALMENT": "float32", "DAYS_ENTRY_PAYMENT": "float32",
                  "AMT_INSTALMENT": "float32", "AMT_PAYMENT": "float32"})
facts["n_instalments"] = len(ins)
dl = (ins.DAYS_ENTRY_PAYMENT - ins.DAYS_INSTALMENT)
ins["late"] = (dl > 0).astype(np.int8)
ins["days_late"] = dl.clip(lower=0)
ins["underpaid"] = (ins.AMT_PAYMENT < ins.AMT_INSTALMENT - 1).astype(np.int8)
ins["recent"] = ins.DAYS_INSTALMENT >= -365
ins["late_recent"] = ins.late.where(ins.recent)
g = ins.groupby("SK_ID_CURR")
I = pd.DataFrame({"inst_n_payments": g.size(), "inst_share_late": g.late.mean(),
                  "inst_mean_days_late": g.days_late.mean(), "inst_max_days_late": g.days_late.max(),
                  "inst_share_underpaid": g.underpaid.mean(), "inst_share_late_last_year": g.late_recent.mean()})
del ins, g, dl; gc.collect()

# ---------------- POS and cash loans, monthly snapshots ----------------
pos = read("POS_CASH_balance.csv", ["SK_ID_CURR", "SK_DPD_DEF"], dtype={"SK_DPD_DEF": "float32"})
facts["n_pos"] = len(pos)
pos["dpd"] = (pos.SK_DPD_DEF > 0).astype(np.int8)
g = pos.groupby("SK_ID_CURR")
PO = pd.DataFrame({"pos_max_days_past_due": g.SK_DPD_DEF.max(), "pos_share_months_past_due": g.dpd.mean()})
del pos, g; gc.collect()

# ---------------- credit cards at Home Credit ----------------
cc = read("credit_card_balance.csv", ["SK_ID_CURR", "AMT_BALANCE", "AMT_CREDIT_LIMIT_ACTUAL", "SK_DPD_DEF"],
          dtype={"AMT_BALANCE": "float32", "AMT_CREDIT_LIMIT_ACTUAL": "float32", "SK_DPD_DEF": "float32"})
facts["n_card"] = len(cc)
cc["util"] = (cc.AMT_BALANCE / cc.AMT_CREDIT_LIMIT_ACTUAL.replace(0, np.nan)).clip(0, 3)
g = cc.groupby("SK_ID_CURR")
C = pd.DataFrame({"card_mean_utilisation": g.util.mean(), "card_max_days_past_due": g.SK_DPD_DEF.max()})
del cc, g; gc.collect()

for T in (B, B2, P, I, PO, C):
    X = X.merge(T, left_on="SK_ID_CURR", right_index=True, how="left")
# applicants with no record in a table have zero counts, not missing counts
for c in ["bureau_n_credits", "bureau_n_active", "prev_n_applications", "prev_n_refused",
          "prev_n_approved", "inst_n_payments", "bureau_months_60plus_late"]:
    X[c] = X[c].fillna(0)
facts["share_no_bureau"] = float((X.bureau_n_credits == 0).mean())
facts["share_no_prev"] = float((X.prev_n_applications == 0).mean())
X.to_parquet(f"{OUT}/hc.parquet", index=False)
facts["n_features_built"] = X.shape[1] - 4  # minus id, target, gender, family_status
json.dump(facts, open(f"{OUT}/hc_facts.json", "w"), indent=1)
print(X.shape, facts)
