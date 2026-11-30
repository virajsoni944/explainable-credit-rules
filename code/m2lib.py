"""Shared code for Manuscript 2: feature specifications, preprocessing, models and explanation helpers.

Four model families are compared on the same inputs:
  LR    logistic regression scorecard (explainable by design)
  EBM   explainable boosting machine without interactions (additive, explainable by design)
  XGBM  XGBoost with monotone constraints on features whose direction is set by credit logic
  XGB   unconstrained XGBoost (black box explained after the fact with TreeSHAP)
Every model is wrapped so that it takes the raw applicant table and computes derived ratios
itself; counterfactual changes to income, loan amount or annuity therefore stay consistent.
"""
import time
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression

# --------------------------------------------------------------------------------------
# Feature specifications
# role: action = applicant can change at application time; slow = changes only over time;
#       fixed = cannot change; opaque = third-party score with no stated meaning;
#       protected = excluded from models, used only for fairness checks
# mono: +1 higher value -> higher risk, -1 higher value -> lower risk, 0 unconstrained
# --------------------------------------------------------------------------------------
HC = {
    "income": ("Income", "action", -1),
    "credit_amount": ("Loan amount", "action", 0),
    "annuity": ("Loan annuity", "action", 0),
    "goods_price": ("Price of goods financed", "fixed", 0),
    "payment_to_income": ("Payment-to-income ratio", "derived", +1),
    "credit_to_income": ("Loan-to-income ratio", "derived", +1),
    "repayment_term": ("Repayment term (loan amount / annuity)", "derived", 0),
    "credit_to_goods": ("Loan amount relative to goods price", "derived", 0),
    "cash_loan": ("Cash loan (vs revolving)", "fixed", 0),
    "age_years": ("Age", "fixed", -1),
    "years_employed": ("Years in current job", "slow", -1),
    "no_employment_record": ("No current employment record (e.g. pensioner)", "slow", 0),
    "years_since_registration_change": ("Years since registration changed", "fixed", 0),
    "years_since_id_change": ("Years since ID document changed", "fixed", 0),
    "years_since_phone_change": ("Years since phone number changed", "fixed", 0),
    "own_car": ("Owns a car", "slow", 0),
    "car_age": ("Age of car", "slow", 0),
    "own_realty": ("Owns home or flat", "slow", 0),
    "n_children": ("Number of children", "fixed", 0),
    "region_rating": ("Lender's rating of home region", "fixed", 0),
    "region_population": ("Population density of home region", "fixed", 0),
    "works_outside_home_city": ("Works outside home city", "slow", 0),
    "bureau_enquiries_year": ("Credit bureau enquiries, past year", "fixed", +1),
    "bureau_enquiries_quarter": ("Credit bureau enquiries, past quarter", "fixed", +1),
    "ext_score_1": ("External score 1", "opaque", -1),
    "ext_score_2": ("External score 2", "opaque", -1),
    "ext_score_3": ("External score 3", "opaque", -1),
    "income_type": ("Income type", "slow", 0),
    "education": ("Education", "fixed", 0),
    "housing": ("Housing situation", "slow", 0),
    "occupation": ("Occupation", "slow", 0),
    "employer_type": ("Employer type", "slow", 0),
    "bureau_n_credits": ("Number of credits with other lenders", "fixed", 0),
    "bureau_n_active": ("Number of active credits with other lenders", "fixed", 0),
    "bureau_debt_active": ("Outstanding debt with other lenders", "fixed", 0),
    "bureau_overdue_now": ("Amount overdue with other lenders now", "fixed", +1),
    "bureau_max_overdue_ever": ("Largest amount ever overdue with other lenders", "fixed", +1),
    "bureau_days_overdue_now": ("Days overdue with other lenders now", "fixed", +1),
    "bureau_n_prolonged": ("Number of prolonged credits", "fixed", 0),
    "bureau_years_since_last_credit": ("Years since last credit with other lenders", "fixed", 0),
    "bureau_debt_to_limit": ("Debt relative to credit with other lenders", "fixed", +1),
    "bureau_share_months_late": ("Share of months late with other lenders", "fixed", +1),
    "bureau_months_60plus_late": ("Months 60+ days late with other lenders", "fixed", +1),
    "prev_n_applications": ("Previous applications at this lender", "fixed", 0),
    "prev_n_refused": ("Previously refused applications", "fixed", +1),
    "prev_n_approved": ("Previously approved applications", "fixed", 0),
    "prev_years_since_last_decision": ("Years since last previous application", "fixed", 0),
    "prev_share_refused": ("Share of previous applications refused", "fixed", +1),
    "inst_n_payments": ("Number of past instalments at this lender", "fixed", 0),
    "inst_share_late": ("Share of past instalments paid late", "fixed", +1),
    "inst_mean_days_late": ("Average days late on past instalments", "fixed", +1),
    "inst_max_days_late": ("Most days late on a past instalment", "fixed", +1),
    "inst_share_underpaid": ("Share of past instalments underpaid", "fixed", +1),
    "inst_share_late_last_year": ("Share of instalments paid late, past year", "fixed", +1),
    "pos_max_days_past_due": ("Most days past due on past POS/cash loans", "fixed", +1),
    "pos_share_months_past_due": ("Share of months past due on past POS/cash loans", "fixed", +1),
    "card_mean_utilisation": ("Average credit card utilisation", "fixed", +1),
    "card_max_days_past_due": ("Most days past due on credit card", "fixed", +1),
}
HC_CAT = ["income_type", "education", "housing", "occupation", "employer_type"]
HC_PROTECTED = ["gender", "family_status"]
HC_OPAQUE = ["ext_score_1", "ext_score_2", "ext_score_3"]
HC_DERIVED = ["payment_to_income", "credit_to_income", "repayment_term", "credit_to_goods"]
HC_RAW = [k for k in HC if k not in HC_DERIVED]          # columns the wrapper receives

SGC = {  # South German Credit; codes follow Groemping (2019)
    "status": ("Checking account status", "slow", -1),
    "duration": ("Loan duration", "action", +1),
    "credit_history": ("Credit history", "fixed", -1),
    "purpose": ("Loan purpose", "fixed", 0),
    "amount": ("Loan amount", "action", 0),
    "savings": ("Savings", "slow", -1),
    "employment_duration": ("Time in current job", "slow", 0),
    "installment_rate": ("Instalment as share of disposable income", "fixed", 0),
    "other_debtors": ("Co-applicant or guarantor", "action", 0),
    "present_residence": ("Years at current address", "fixed", 0),
    "property": ("Most valuable property", "slow", 0),
    "age": ("Age", "fixed", -1),
    "other_installment_plans": ("Other instalment plans", "slow", 0),
    "housing": ("Housing", "slow", 0),
    "number_credits": ("Number of credits at this bank", "fixed", 0),
    "job": ("Job type", "slow", 0),
    "people_liable": ("Number of dependants", "fixed", 0),
    "telephone": ("Telephone registered", "slow", 0),
}
SGC_CAT = ["purpose"]
SGC_PROTECTED = ["personal_status_sex", "foreign_worker"]
SGC_RAW = list(SGC)


def add_derived(df):
    """Derived Home Credit ratios. Computed inside every model so counterfactuals stay coherent."""
    out = df.copy()
    inc = out["income"].astype(float)
    out["payment_to_income"] = out["annuity"] / inc
    out["credit_to_income"] = out["credit_amount"] / inc
    out["repayment_term"] = out["credit_amount"] / out["annuity"]
    out["credit_to_goods"] = out["credit_amount"] / out["goods_price"]
    return out


# --------------------------------------------------------------------------------------
# Preprocessing
# --------------------------------------------------------------------------------------
class Prep:
    """Turns the raw applicant table into model matrices.

    kind='tree': numeric as is (NaN kept), categoricals one-hot.
    kind='linear': numeric signed-log for skewed columns, clipped at train 1st/99th percentiles,
                   median-imputed with missing flags, standardised; categoricals one-hot, standardised.
    kind='ebm': numeric as is, categoricals as strings.
    Each output column remembers the applicant-level feature it belongs to (self.group).
    """

    def __init__(self, spec, cat, derived, kind, drop=()):
        self.spec, self.cat, self.derived, self.kind = spec, cat, derived, kind
        self.feats = [f for f in spec if f not in drop]
        self.num = [f for f in self.feats if f not in cat]
        self.catf = [f for f in self.feats if f in cat]

    def _base(self, df):
        return add_derived(df) if self.derived else df

    def fit(self, df):
        d = self._base(df)
        self.levels = {c: sorted(d[c].astype(str).unique()) for c in self.catf}
        if self.kind == "linear":
            n = d[self.num].astype(float)
            self.skew = [c for c in self.num if n[c].dropna().nunique() > 2 and abs(n[c].skew()) > 2]
            n = self._slog(n)
            self.lo, self.hi = n.quantile(0.01), n.quantile(0.99)
            n = n.clip(self.lo, self.hi, axis=1)
            self.med = n.median()
            self.miss = [c for c in self.num if n[c].isna().any()]
            Z = self._lin(d, fit=True)
            self.mu, self.sd = Z.mean(), Z.std().replace(0, 1)
        X = self.transform(df)
        self.columns = list(X.columns)
        return self

    def _slog(self, n):
        n = n.copy()
        for c in self.skew:
            n[c] = np.sign(n[c]) * np.log1p(np.abs(n[c]))
        return n

    def _onehot(self, d):
        parts = []
        for c in self.catf:
            v = d[c].astype(str)
            parts.append(pd.DataFrame({f"{c}={l}": (v == l).astype(np.float32) for l in self.levels[c]},
                                      index=d.index))
        return parts

    def _lin(self, d, fit=False):
        n = self._slog(d[self.num].astype(float)).clip(self.lo, self.hi, axis=1)
        flags = pd.DataFrame({f"{c}__missing": n[c].isna().astype(np.float32) for c in self.miss}, index=d.index)
        n = n.fillna(self.med)
        return pd.concat([n, flags] + self._onehot(d), axis=1)

    def transform(self, df):
        d = self._base(df)
        if self.kind == "tree":
            X = pd.concat([d[self.num].astype(np.float32)] + self._onehot(d), axis=1)
        elif self.kind == "ebm":
            X = d[self.feats].copy()
            for c in self.catf:
                X[c] = X[c].astype(str)
        else:
            Z = self._lin(d)
            X = ((Z - self.mu) / self.sd).astype(np.float32)
        return X

    def group(self, col):
        return col.split("=")[0].split("__missing")[0]


# --------------------------------------------------------------------------------------
# Models: all expose predict_proba(raw_df) and contrib(raw_df) -> DataFrame of per-feature
# log-odds contributions (one column per applicant-level feature) plus fit time.
# --------------------------------------------------------------------------------------
class Model:
    def __init__(self, name, spec, cat, derived, drop=(), seed=0, xgb_params=None):
        self.name, self.spec, self.cat, self.derived, self.drop, self.seed = name, spec, cat, derived, drop, seed
        self.xgb_params = xgb_params or {}

    def fit(self, df, y, df_val=None, y_val=None):
        t0 = time.time()
        if self.name in ("XGB", "XGBM"):
            self.prep = Prep(self.spec, self.cat, self.derived, "tree", self.drop).fit(df)
            X = self.prep.transform(df)
            mono = None
            if self.name == "XGBM":
                mono = tuple(int(self.spec.get(self.prep.group(c), (None, None, 0))[2]) for c in X.columns)
            p = dict(n_estimators=3000, learning_rate=0.05, max_depth=5, min_child_weight=20,
                     subsample=0.8, colsample_bytree=0.6, reg_lambda=1.0, tree_method="hist",
                     eval_metric="auc", early_stopping_rounds=100, n_jobs=2, random_state=self.seed,
                     monotone_constraints=mono)
            p.update(self.xgb_params)
            self.m = xgb.XGBClassifier(**p)
            if df_val is not None:
                self.m.fit(X, y, eval_set=[(self.prep.transform(df_val), y_val)], verbose=False)
            else:
                p.pop("early_stopping_rounds"); self.m = xgb.XGBClassifier(**p); self.m.fit(X, y)
        elif self.name == "LR":
            self.prep = Prep(self.spec, self.cat, self.derived, "linear", self.drop).fit(df)
            X = self.prep.transform(df)
            self.m = LogisticRegression(C=0.1, max_iter=3000)
            self.m.fit(X, y)
        elif self.name == "EBM":
            from interpret.glassbox import ExplainableBoostingClassifier
            self.prep = Prep(self.spec, self.cat, self.derived, "ebm", self.drop).fit(df)
            X = self.prep.transform(df)
            self.m = ExplainableBoostingClassifier(interactions=0, outer_bags=4, n_jobs=2,
                                                   random_state=self.seed)
            self.m.fit(X, y)
        self.fit_seconds = time.time() - t0
        return self

    def predict_proba(self, df):
        X = self.prep.transform(df)
        return self.m.predict_proba(X)[:, 1]

    def contrib(self, df, method="native", background=None):
        """Per-feature contributions to the log-odds of default (positive = raises risk)."""
        X = self.prep.transform(df)
        if self.name in ("XGB", "XGBM"):
            if method == "native":  # exact TreeSHAP, path-dependent
                it = getattr(self.m, "best_iteration", None)
                rng = (0, it + 1) if it is not None else (0, 0)
                c = self.m.get_booster().predict(xgb.DMatrix(X), pred_contribs=True,
                                                 iteration_range=rng)[:, :-1]
            else:  # interventional TreeSHAP against a background sample
                import shap
                ex = shap.TreeExplainer(self.m, data=self.prep.transform(background),
                                        feature_perturbation="interventional", model_output="raw")
                c = ex.shap_values(X, check_additivity=False)
            C = pd.DataFrame(c, columns=X.columns, index=df.index)
        elif self.name == "LR":
            C = X * self.m.coef_[0]            # exact SHAP for a linear model, standardised inputs
        else:
            sc = self.m.eval_terms(X)         # EBM term scores, centred on training data
            C = pd.DataFrame(sc, columns=list(self.m.term_names_), index=df.index)
        return C.T.groupby(lambda col: self.prep.group(col)).sum().T


def top_reasons(C, k=4):
    """Indices of the k features that raise risk most, per applicant (only positive contributions)."""
    vals = C.values
    order = np.argsort(-vals, axis=1)[:, :k]
    cols = np.array(C.columns)
    out = []
    for i in range(len(C)):
        out.append([cols[j] for j in order[i] if vals[i, j] > 0])
    return out


def jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if (a or b) else 1.0


def age_rule(model, X_old, age_col, young_ages):
    """Regulation B 1002.6(b)(2)(ii): an applicant aged 62+ must be treated at least as favourably as the most
    favoured non-elderly age. For each elderly applicant, compare the PD at the actual age with the lowest PD the
    same applicant would get at any age below 62 (all other inputs unchanged). Returns the share of elderly
    applicants whose PD is higher at their real age, and the mean excess PD among them."""
    if len(X_old) == 0:
        return None, None
    n, g = len(X_old), len(young_ages)
    Z = X_old.loc[X_old.index.repeat(g)].reset_index(drop=True)
    Z[age_col] = np.tile(young_ages, n)
    best_young = model.predict_proba(Z).reshape(n, g).min(1)
    actual = model.predict_proba(X_old)
    worse = actual > best_young + 1e-4
    return float(worse.mean()), float((actual - best_young)[worse].mean()) if worse.any() else 0.0
