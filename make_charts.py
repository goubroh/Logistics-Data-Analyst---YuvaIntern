import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#333333",
    "axes.labelcolor": "#1B2A4A",
    "text.color": "#1B2A4A",
    "xtick.color": "#333333",
    "ytick.color": "#333333",
    "axes.titleweight": "bold",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

NAVY = "#1B2A4A"
BLUE = "#6293AA"
GOLD = "#B45309"
LGRAY = "#D8D8D8"

with open("model_report.json") as f:
    R = json.load(f)

# --- Chart 9: classification model comparison (F1 + accuracy) ---
clf = R["classification"]["model_comparison"]
names = list(clf.keys())
acc = [clf[n]["test_accuracy"] for n in names]
f1 = [clf[n]["test_f1"] for n in names]

fig, ax = plt.subplots(figsize=(9, 5.2))
x = np.arange(len(names))
w = 0.35
ax.bar(x - w/2, acc, w, label="Test Accuracy", color=BLUE)
ax.bar(x + w/2, f1, w, label="Test F1-score", color=GOLD)
ax.set_xticks(x)
ax.set_xticklabels(names, rotation=12, ha="right")
ax.set_ylim(0, 1)
ax.set_ylabel("Score")
ax.set_title("Chart 9: On-Time Classification — Model Comparison")
ax.legend(frameon=False)
ax.grid(axis="y", color=LGRAY, linewidth=0.7)
ax.set_axisbelow(True)
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)
plt.tight_layout()
plt.savefig("chart9_classification_comparison.png", dpi=150)
plt.close()

# --- Chart 10: ROC curve for tuned Random Forest ---
# Recompute ROC using stored proba isn't saved; recompute quickly by rerunning minimal pipeline
import warnings
warnings.filterwarnings("ignore")
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

df = pd.read_csv("files2_zip/clean_orders.csv", parse_dates=["order_date", "promised_date", "delivered_date"])
df["order_dow"] = df["order_date"].dt.dayofweek
df["order_month"] = df["order_date"].dt.month
df["promised_window_days"] = (df["promised_date"] - df["order_date"]).dt.days
df["order_value"] = df["quantity"] * df["unit_price"]
feature_cols_num = ["quantity", "unit_price", "delivery_distance_km", "order_value",
                     "promised_window_days", "order_dow", "order_month"]
feature_cols_cat = ["warehouse", "customer_zone"]
X = df[feature_cols_num + feature_cols_cat]
y = df["on_time"].astype(int)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
prep = ColumnTransformer([("num", "passthrough", feature_cols_num), ("cat", OneHotEncoder(handle_unknown="ignore"), feature_cols_cat)])
best_params = R["classification"]["tuned_metrics"]["best_params"]
rf = RandomForestClassifier(
    n_estimators=best_params["model__n_estimators"],
    max_depth=best_params["model__max_depth"],
    min_samples_leaf=best_params["model__min_samples_leaf"],
    random_state=42, n_jobs=-1,
)
pipe = Pipeline([("prep", prep), ("model", rf)])
pipe.fit(Xtr, ytr)
proba = pipe.predict_proba(Xte)[:, 1]
fpr, tpr, _ = roc_curve(yte, proba)
roc_auc = auc(fpr, tpr)

fig, ax = plt.subplots(figsize=(6.5, 5.5))
ax.plot(fpr, tpr, color=NAVY, linewidth=2.2, label=f"Tuned Random Forest (AUC = {roc_auc:.3f})")
ax.plot([0, 1], [0, 1], color=LGRAY, linestyle="--", linewidth=1.4, label="Random guess (AUC = 0.5)")
ax.fill_between(fpr, tpr, color=BLUE, alpha=0.15)
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("Chart 10: ROC Curve — On-Time Delivery Classifier")
ax.legend(loc="lower right", frameon=False)
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)
plt.tight_layout()
plt.savefig("chart10_roc_curve.png", dpi=150)
plt.close()

# --- Chart 11: Feature importance (tuned RF classifier) ---
imp = R["classification"]["feature_importances_top8"]
labels = list(imp.keys())
vals = list(imp.values())
order = np.argsort(vals)
labels = [labels[i] for i in order]
vals = [vals[i] for i in order]

fig, ax = plt.subplots(figsize=(8.5, 5))
colors = [GOLD if l == "promised_window_days" else BLUE for l in labels]
ax.barh(labels, vals, color=colors)
ax.set_xlabel("Relative Importance")
ax.set_title("Chart 11: Feature Importance — On-Time Delivery Model")
ax.grid(axis="x", color=LGRAY, linewidth=0.7)
ax.set_axisbelow(True)
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)
plt.tight_layout()
plt.savefig("chart11_feature_importance.png", dpi=150)
plt.close()

# --- Chart 12: Optimization before/after cost ---
opt = R["optimization"]
labels2 = ["Current Assignment\n(as-is)", "Optimized Assignment\n(LP solution)"]
vals2 = [opt["current_total_delivery_cost"], opt["optimized_total_delivery_cost"]]
fig, ax = plt.subplots(figsize=(6.5, 5.5))
bars = ax.bar(labels2, vals2, color=[BLUE, GOLD], width=0.5)
for b, v in zip(bars, vals2):
    ax.text(b.get_x() + b.get_width()/2, v + 400, f"Rs. {v:,.0f}", ha="center", fontsize=10, color=NAVY, fontweight="bold")
ax.set_ylabel("Total Network Delivery Cost (Rs.)")
ax.set_title(f"Chart 12: Warehouse–Zone Reassignment Savings ({opt['savings_pct']}%)")
ax.set_ylim(0, max(vals2) * 1.15)
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)
ax.grid(axis="y", color=LGRAY, linewidth=0.7)
ax.set_axisbelow(True)
plt.tight_layout()
plt.savefig("chart12_optimization_savings.png", dpi=150)
plt.close()

# --- Chart 13: Regression exploratory R2 comparison (honest weak-signal chart) ---
reg = R["regression_exploratory"]["model_comparison"]
names_r = [n for n in reg if n != "Naive Mean Baseline"]
rmse_r = [reg[n]["test_RMSE"] for n in names_r]
naive_rmse = reg["Naive Mean Baseline"]["test_RMSE"]

fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(names_r, rmse_r, color=BLUE)
ax.axhline(naive_rmse, color=GOLD, linestyle="--", linewidth=2, label=f"Naive mean baseline RMSE = {naive_rmse:.2f} days")
ax.set_ylabel("Test RMSE (days)")
ax.set_title("Chart 13: Delivery-Lag Regression vs. Naive Baseline (exploratory)")
ax.legend(frameon=False)
for spine in ["top", "right"]:
    ax.spines[spine].set_visible(False)
ax.grid(axis="y", color=LGRAY, linewidth=0.7)
ax.set_axisbelow(True)
plt.xticks(rotation=10, ha="right")
plt.tight_layout()
plt.savefig("chart13_regression_vs_baseline.png", dpi=150)
plt.close()

print("Charts saved. ROC AUC recomputed:", round(roc_auc, 4))
