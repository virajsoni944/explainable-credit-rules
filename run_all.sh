#!/usr/bin/env bash
# Reproduce every number, table and figure in the paper.
# Expects the raw data in $M2_RAW (default ./raw):
#   Home Credit Default Risk files from Kaggle (application_train.csv, bureau.csv, bureau_balance.csv,
#   previous_application.csv, installments_payments.csv, POS_CASH_balance.csv, credit_card_balance.csv)
#   South German Credit (UCI dataset 573): SouthGermanCredit.asc in $M2_RAW/sgc/
set -euo pipefail
RAW=${M2_RAW:-raw}
mkdir -p data results figures
python code/prep_sgc.py "$RAW/sgc/SouthGermanCredit.asc" data
python code/prep_hc.py "$RAW" data
python code/run_models.py sgc data results
python code/run_models.py hc data results          # about 1 hour on two CPU cores
python code/explain_sgc.py data results
python code/explain_hc.py data results             # about 40 minutes on two CPU cores
python code/check_additivity.py data results       # SHAP sums vs model output
python code/variant_recourse.py data results       # recourse-monotone XGBoost (XGBR)
python code/dice_xgbr.py data results             # DiCE and worked example for XGBR
python code/fold_check.py data results             # explanation tests on the second fold
python code/aggregate.py data results
python code/figures.py results figures
