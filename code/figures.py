"""Figures for Manuscript 2.

fig1_design.png      study design: rules -> tests -> models and data
fig2_accuracy.png    Home Credit AUC and defaulted exposure, with and without opaque external scores
fig3_reasons.png     share of rejected applicants citing each input among their four reasons, by model
fig4_recourse.png    share of rejected applicants approved after a given income rise or loan cut
Usage: python figures.py <results dir> <figure dir>
"""
import json, os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
sys.path.insert(0, os.path.dirname(__file__))
from m2lib import HC

RES, FIG = sys.argv[1], sys.argv[2]
os.makedirs(FIG, exist_ok=True)
TEXT, TEXT2, GRID, EDGE = "#191919", "#666666", "#e4e4e4", "#4d4d4d"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False})
MODELS = ["LR", "EBM", "XGBM", "XGB"]
NAME = {"LR": "Logistic scorecard", "EBM": "Explainable boosting", "XGBM": "Monotone XGBoost", "XGB": "XGBoost"}
COL = {"LR": "#257de0", "EBM": "#00b894", "XGBM": "#f47230", "XGB": "#6a4ce2"}
LS = {"LR": "-", "EBM": (0, (4, 2)), "XGBM": (0, (1, 1.5)), "XGB": "-"}
MK = {"LR": None, "EBM": None, "XGBM": None, "XGB": "o"}
S = json.load(open(f"{RES}/summary.json"))
H = json.load(open(f"{RES}/hc_explain.json")) if os.path.exists(f"{RES}/hc_explain.json") else None

# ---------------------------------------------------------------- Figure 1: design
fig, ax = plt.subplots(figsize=(7.0, 4.3), dpi=300)
ax.set_xlim(0, 100); ax.set_ylim(0, 62); ax.axis("off")


def box(x, y, w, h, title, lines, fill):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", facecolor=fill, edgecolor=EDGE, lw=0.9))
    ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontsize=8.2, fontweight="bold", color=TEXT)
    ax.text(x + w / 2, y + h - 6.2, "\n".join(lines), ha="center", va="top", fontsize=7.0, color=TEXT, linespacing=1.35)


def arrow(x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color=EDGE, lw=1.1, shrinkA=0, shrinkB=0, mutation_scale=10))


A, B, C = "#f2f2f2", "#e6eef9", "#fdf0e6"
ax.text(15, 61, "1. Explanation duties", ha="center", fontsize=8.5, color=TEXT2)
ax.text(50, 61, "2. Measurable tests", ha="center", fontsize=8.5, color=TEXT2)
ax.text(85, 61, "3. Models and data", ha="center", fontsize=8.5, color=TEXT2)
box(1, 41, 28, 17, "India (RBI)", ["Fair Practices Code: main", "reasons for every rejection", "Digital lending rules (2025)", "FREE-AI report (advisory)"], A)
box(1, 21, 28, 17, "European Union", ["Consumer Credit Directive", "Art. 18(8), from 20 Nov 2026", "GDPR and CJEU rulings", "AI Act, high-risk from Dec 2027"], A)
box(1, 1, 28, 17, "United States", ["ECOA / Regulation B 1002.9:", "specific principal reasons", "Max. four reasons useful", "Age rule 1002.6(b)(2)"], A)
box(36, 1, 28, 57, "Nine tests", [], B)
tests = ["T1  Coverage of reasons", "T2  Opaque reasons", "T3  Actionable reasons", "T4  Cross-model agreement",
         "T5  Stability when retrained", "T6  SHAP reference choice", "T7  Recourse paths", "T8  DiCE counterfactuals",
         "T9  Age 62+ not penalised"]
for i, t in enumerate(tests):
    ax.text(38.2, 50.5 - i * 4.4, t, ha="left", va="top", fontsize=6.8, color=TEXT)
ax.text(50, 7.0, "plus accuracy, defaulted\nexposure and approval rates\nby gender and age", ha="center", va="center",
        fontsize=6.6, color=TEXT2, linespacing=1.35)
box(71, 31, 28, 27, "Four model families", ["Logistic scorecard", "Explainable boosting machine", "Monotone XGBoost",
                                            "XGBoost + TreeSHAP", "each with and without", "opaque external scores",
                                            "plus recourse-monotone", "XGBoost (Home Credit)"], C)
box(71, 1, 28, 27, "Two data sets", ["Home Credit: 307,511", "applications, 7 tables", "South German Credit:",
                                     "1,000 loans (corrected)", "Cross-validated, fixed", "approval rule"], C)
for y in (49.5, 29.5, 9.5):
    arrow(29.5, y, 35.5, y)
arrow(70.5, 44, 64.5, 44); arrow(70.5, 14, 64.5, 14)
fig.savefig(f"{FIG}/fig1_design.png", bbox_inches="tight", facecolor="white"); plt.close(fig)

# ---------------------------------------------------------------- Figure 2: accuracy and cost (dot plot)
fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), dpi=300)
y = np.arange(len(MODELS))[::-1]
for ax, metric, scale, lab in [(axes[0], "auc", 1, "AUC (five-fold mean ± 1 SD)"),
                               (axes[1], "defaulted_exposure_per10k_85", 1e6, "Defaulted exposure per 10,000 applications\n(millions of currency units, mean ± 1 SD)")]:
    for k, yy in zip(MODELS, y):
        for fs, off, face in [("full", 0.13, COL[k]), ("noext", -0.13, "white")]:
            d = S["hc"][f"{k}_{fs}"]
            ax.errorbar(d[metric] / scale, yy + off, xerr=d[f"{metric}_sd"] / scale, fmt="o", ms=5.5, mfc=face, mec=COL[k],
                        mew=1.4, ecolor=COL[k], elinewidth=1, capsize=2, zorder=3)
        a_, b_ = S["hc"][f"{k}_full"][metric] / scale, S["hc"][f"{k}_noext"][metric] / scale
        ax.plot([a_, b_], [yy + 0.13, yy - 0.13], color=COL[k], lw=0.7, alpha=0.5, zorder=2)
    ax.set_yticks(y); ax.set_yticklabels([NAME[k] for k in MODELS], fontsize=7.5)
    ax.set_xlabel(lab, fontsize=7.5); ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.set_ylim(-0.6, len(MODELS) - 0.4)
axes[1].set_yticklabels([])
axes[0].set_title("(a) Ranking accuracy (higher is better)", loc="left", fontsize=8.5)
axes[1].set_title("(b) Losses at 85% approval (lower is better)", loc="left", fontsize=8.5)
h = [plt.Line2D([], [], marker="o", ls="", mfc="#666666", mec="#666666", ms=5.5),
     plt.Line2D([], [], marker="o", ls="", mfc="white", mec="#666666", mew=1.4, ms=5.5)]
fig.legend(h, ["All inputs", "Without opaque external scores"], loc="upper center", ncol=2, frameon=False, fontsize=7.5,
           bbox_to_anchor=(0.5, 1.05))
fig.tight_layout(); fig.savefig(f"{FIG}/fig2_accuracy.png", bbox_inches="tight", facecolor="white"); plt.close(fig)

# ---------------------------------------------------------------- Figure 3: reasons heat map
if H is None:
    print("figures 1-2 written; run again after explain_hc.py"); sys.exit(0)
freq = {k: H[f"{k}_full"]["reason_freq"] for k in MODELS}
allf = pd.DataFrame(freq).fillna(0)
top = allf.max(axis=1).sort_values(ascending=False).head(14).index
D = allf.loc[top, MODELS]
D = D.loc[D.mean(axis=1).sort_values(ascending=False).index]
fig, ax = plt.subplots(figsize=(7.0, 4.6), dpi=300)
im = ax.imshow(D.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
ax.set_xticks(range(len(MODELS))); ax.set_xticklabels(["Logistic\nscorecard", "Explainable\nboosting", "Monotone\nXGBoost", "XGBoost"], fontsize=8)
labels = [HC.get(f, (f,))[0] + (" *" if f.startswith("ext_score") else "") for f in D.index]
ax.set_yticks(range(len(D))); ax.set_yticklabels(labels, fontsize=7.5)
for i in range(D.shape[0]):
    for j in range(D.shape[1]):
        v = D.values[i, j]
        ax.text(j, i, f"{v * 100:.0f}%", ha="center", va="center", fontsize=7, color="white" if v > 0.55 else TEXT)
ax.spines[:].set_visible(False); ax.tick_params(length=0)
cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02); cb.ax.tick_params(labelsize=7); cb.outline.set_visible(False)
cb.set_label("Share of rejected applicants", fontsize=7.5)
ax.set_title("Inputs most often cited among the four principal reasons (Home Credit, fold 1)", loc="left", fontsize=8.5)
fig.text(0.01, -0.01, "* Opaque external score: provider and meaning not disclosed.", fontsize=7, color=TEXT2)
fig.tight_layout(); fig.savefig(f"{FIG}/fig3_reasons.png", bbox_inches="tight", facecolor="white"); plt.close(fig)

# ---------------------------------------------------------------- Figure 4: recourse curves
Rp = pd.read_parquet(f"{RES}/hc_recourse_paths.parquet")
fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.0), dpi=300, sharey=True)
for ax, kind, xmax, xl in [(axes[0], "income", 2.0, "Income increase"), (axes[1], "loan", 0.8, "Reduction in loan amount (same term)")]:
    g = np.linspace(0, xmax, 201)
    for k in MODELS:
        ch = Rp[f"{k}_{kind}"].values
        y = [(ch <= v + 1e-9).mean() for v in g]
        ax.plot(g * 100, np.array(y) * 100, color=COL[k], ls=LS[k], lw=1.8, label=NAME[k],
                marker=MK[k], markevery=25, markersize=3.5, markeredgecolor="white", markeredgewidth=0.5)
    ax.set_xlabel(xl + " (%)", fontsize=8); ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.set_xlim(0, xmax * 100); ax.set_ylim(0, 100)
axes[0].set_ylabel("Rejected applicants approved (%)", fontsize=8)
axes[0].set_title("(a) Raise income", loc="left", fontsize=9); axes[1].set_title("(b) Borrow less", loc="left", fontsize=9)
axes[1].legend(loc="lower right", fontsize=7, frameon=True, framealpha=1)
fig.tight_layout(); fig.savefig(f"{FIG}/fig4_recourse.png", bbox_inches="tight", facecolor="white"); plt.close(fig)
print("figures written")
