"""Check that each model's contributions plus a constant reproduce its log-odds output (fold-0 test set)."""
import sys, os, json, pickle, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
from m2lib import *
DATA, RES = sys.argv[1], sys.argv[2]
df = pd.read_parquet(f"{DATA}/hc.parquet"); te = json.load(open(f"{RES}/hc_fold0.json"))["fold0_test_index"]
X = df.iloc[te].reset_index(drop=True)[HC_RAW]
out = {}
for n in ["LR", "EBM", "XGBM", "XGB"]:
    for fs in ["full", "noext"]:
        m = pickle.load(open(f"{RES}/hc_fold0_{n}_{fs}.pkl", "rb"))
        p = m.predict_proba(X); C = m.contrib(X)
        ok = (p > 1e-12) & (p < 1 - 1e-12)
        r = np.log(p[ok] / (1 - p[ok])) - C.sum(1).values[ok]
        out[f"{n}_{fs}"] = dict(max_abs_dev=float(np.max(np.abs(r - np.median(r)))), n=int(ok.sum()), n_excluded=int((~ok).sum()))
json.dump(out, open(f"{RES}/additivity.json", "w"), indent=1)
print(out)
