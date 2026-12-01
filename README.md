# Explainable credit scoring under Indian, EU and US explanation rules

Code and results for the paper *Explainable credit scoring under Indian, EU and US rules: testing SHAP reasons and counterfactuals against RBI directions, the EU Consumer Credit Directive and the AI Act* (Viraj Soni, 2026).

The paper turns the duties to explain credit decisions in India (RBI Fair Practices Code, digital lending directions, FREE-AI report), the European Union (Consumer Credit Directive Art. 18, GDPR, AI Act) and the United States (ECOA / Regulation B) into nine measurable tests, and runs them on four model families and two data sets.

## Models

| Code | Model |
|---|---|
| LR | Logistic regression scorecard |
| EBM | Explainable boosting machine without interactions (InterpretML) |
| XGBM | XGBoost with monotone constraints |
| XGB | Unconstrained XGBoost, explained with TreeSHAP |
| XGBR | Recourse-monotone XGBoost: XGBM plus monotone constraints on loan amount, annuity and loan-to-goods ratio (Home Credit only) |

Every Home Credit model is fitted with and without the three opaque external scores (EXT_SOURCE_1–3).

## Tests

| Test | What it measures |
|---|---|
| Exact attribution | Contributions sum to the model output (Reg. B: reasons must describe factors actually scored) |
| T1 Coverage | Share of the adverse contribution captured by the four principal reasons |
| T2 Meaningful reasons | Share of rejections citing an opaque external score |
| T3 Actionability | Share of rejections with at least one reason the applicant can change |
| T4 Consistency | Reason overlap across equally accurate models |
| T5 Stability | Reason overlap and decision changes when the same model is retrained |
| T6 Reference choice | Path-dependent vs interventional TreeSHAP |
| T7 Recourse | Smallest income rise, loan cut or term extension that reverses the decision; non-monotone responses |
| T8 Counterfactuals | DiCE success rate, sparsity and run time |
| T9 Age rule | Applicants aged 62+ treated worse than at the most favourable younger age (Reg. B 1002.6(b)(2)(ii)) |

## Data

The data are not included in this repository.

- **Home Credit Default Risk** (Kaggle): https://www.kaggle.com/competitions/home-credit-default-risk. Accept the competition rules and download `application_train.csv`, `bureau.csv`, `bureau_balance.csv`, `previous_application.csv`, `installments_payments.csv`, `POS_CASH_balance.csv` and `credit_card_balance.csv`. The competition terms do not allow redistribution.
- **South German Credit (UPDATE)**, UCI dataset 573: https://doi.org/10.24432/C5QG88. Put `SouthGermanCredit.asc` in `raw/sgc/`. This is the corrected version of the Statlog German credit data (Grömping, 2019).

## Reproduce

Python 3.13. Install the pinned packages and run everything:

```bash
pip install -r requirements.txt
M2_RAW=/path/to/raw ./run_all.sh
```

On a two-core machine the Home Credit cross-validation takes about an hour and the explanation tests about 40 minutes.

## Layout

```
code/      prep_sgc.py, prep_hc.py      build the modelling tables
           m2lib.py                     feature specifications, models, explanations, age test
           run_models.py                cross-validated predictions (both data sets)
           explain_hc.py, explain_sgc.py  the nine tests
           check_additivity.py          checks that contributions sum to each model's output
           variant_recourse.py          recourse-monotone XGBoost (XGBR)
           dice_xgbr.py                 DiCE and the worked example for XGBR
           fold_check.py                explanation tests repeated on the second fold
           aggregate.py                 accuracy, cost and fairness summaries
           figures.py                   figures 1-4
results/   summary.json, hc_explain.json, sgc_explain.json, hc_xgbr.json, hc_fold2_check.json, additivity.json, fold metrics
figures/   figures 1-4 as PNG
```

Row-level Home Credit outputs (out-of-fold predictions, recourse paths, fitted models) are not included, because they are derived from data that may not be redistributed. `run_all.sh` regenerates them.

## AI assistance

The analysis code was written and debugged with the help of Claude Opus 5.5 (Anthropic). The author reviewed the code and the results.

## Licence

MIT. See `LICENSE`.
