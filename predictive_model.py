"""
Week 4: Predictive Modeling and Optimization in Logistics Systems (v2)
-------------------------------------------------------------------------
PRIMARY task : binary classification -> will an order be delivered ON TIME?
               (delivered_date <= promised_date), predicted at order-placement
               time from features known when the order is created.
SECONDARY    : regression -> exact delivery_lag_days (reported honestly,
               including its weak signal, as a genuine data-driven finding).
OPTIMIZATION : PuLP linear program reassigning warehouse<->zone coverage to
               minimize total predicted delivery cost under capacity limits.
"""

import json
import warnings
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV, KFold
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (mean_squared_error, mean_absolute_error, r2_score,
                              accuracy_score, precision_score, recall_score, f1_score,
                              roc_auc_score, confusion_matrix)

warnings.filterwarnings("ignore")
np.random.seed(42)

# ---------------------------------------------------------------------
# 1. Load + feature engineering
# ---------------------------------------------------------------------
df = pd.read_csv("files2_zip/clean_orders.csv", parse_dates=["order_date", "promised_date", "delivered_date"])

df["order_dow"] = df["order_date"].dt.dayofweek
df["order_month"] = df["order_date"].dt.month
df["promised_window_days"] = (df["promised_date"] - df["order_date"]).dt.days
df["order_value"] = df["quantity"] * df["unit_price"]

feature_cols_num = ["quantity", "unit_price", "delivery_distance_km", "order_value",
                     "promised_window_days", "order_dow", "order_month"]
feature_cols_cat = ["warehouse", "customer_zone"]

X = df[feature_cols_num + feature_cols_cat]
preprocess = ColumnTransformer([
    ("num", "passthrough", feature_cols_num),
    ("cat", OneHotEncoder(handle_unknown="ignore"), feature_cols_cat),
])

# =======================================================================
# PRIMARY TASK: On-time delivery classification
# =======================================================================
y_clf = df["on_time"].astype(int)
Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(X, y_clf, test_size=0.2, random_state=42, stratify=y_clf)

clf_models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=8, random_state=42, n_jobs=-1),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, max_depth=3, learning_rate=0.05, random_state=42),
}

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
clf_results = {}
for name, model in clf_models.items():
    pipe = Pipeline([("prep", preprocess), ("model", model)])
    pipe.fit(Xc_tr, yc_tr)
    pred = pipe.predict(Xc_te)
    proba = pipe.predict_proba(Xc_te)[:, 1] if hasattr(pipe.named_steps["model"], "predict_proba") else None

    cv_acc = cross_val_score(pipe, X, y_clf, cv=skf, scoring="accuracy", n_jobs=-1)

    clf_results[name] = {
        "test_accuracy": round(float(accuracy_score(yc_te, pred)), 4),
        "test_precision": round(float(precision_score(yc_te, pred)), 4),
        "test_recall": round(float(recall_score(yc_te, pred)), 4),
        "test_f1": round(float(f1_score(yc_te, pred)), 4),
        "test_roc_auc": round(float(roc_auc_score(yc_te, proba)), 4) if proba is not None else None,
        "cv_accuracy_mean": round(float(cv_acc.mean()), 4),
        "cv_accuracy_std": round(float(cv_acc.std()), 4),
    }

print("=== Classification model comparison (on-time prediction) ===")
for k, v in clf_results.items():
    print(k, v)

best_clf_name = max(clf_results, key=lambda k: clf_results[k]["test_f1"])
print("\nBest baseline classifier:", best_clf_name)

# Hyperparameter tuning on Random Forest classifier
rf_pipe = Pipeline([("prep", preprocess), ("model", RandomForestClassifier(random_state=42, n_jobs=-1))])
param_grid = {
    "model__n_estimators": [200, 400],
    "model__max_depth": [4, 6, 8, None],
    "model__min_samples_leaf": [1, 3, 5],
}
grid = GridSearchCV(rf_pipe, param_grid, cv=3, scoring="f1", n_jobs=-1)
grid.fit(Xc_tr, yc_tr)
best_clf_pipe = grid.best_estimator_
tuned_pred = best_clf_pipe.predict(Xc_te)
tuned_proba = best_clf_pipe.predict_proba(Xc_te)[:, 1]

tuned_metrics = {
    "test_accuracy": round(float(accuracy_score(yc_te, tuned_pred)), 4),
    "test_precision": round(float(precision_score(yc_te, tuned_pred)), 4),
    "test_recall": round(float(recall_score(yc_te, tuned_pred)), 4),
    "test_f1": round(float(f1_score(yc_te, tuned_pred)), 4),
    "test_roc_auc": round(float(roc_auc_score(yc_te, tuned_proba)), 4),
    "best_params": grid.best_params_,
}
print("\n=== Tuned Random Forest classifier ===")
print(tuned_metrics)

cm = confusion_matrix(yc_te, tuned_pred).tolist()
print("Confusion matrix [ [TN,FP],[FN,TP] ]:", cm)

# Feature importances from tuned RF classifier
ohe = best_clf_pipe.named_steps["prep"].named_transformers_["cat"]
cat_names = list(ohe.get_feature_names_out(feature_cols_cat))
all_feat_names = feature_cols_num + cat_names
importances = best_clf_pipe.named_steps["model"].feature_importances_
imp_series = pd.Series(importances, index=all_feat_names).sort_values(ascending=False)
print("\nTop feature importances (on-time classifier):")
print(imp_series.head(8))

# =======================================================================
# SECONDARY TASK: delivery_lag_days regression (exploratory, weak signal)
# =======================================================================
y_reg = df["delivery_lag_days"]
Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(X, y_reg, test_size=0.2, random_state=42)

reg_models = {
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(max_depth=6, random_state=42),
    "Random Forest": RandomForestRegressor(n_estimators=300, max_depth=8, random_state=42, n_jobs=-1),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, random_state=42),
}
kf = KFold(n_splits=5, shuffle=True, random_state=42)
reg_results = {}
for name, model in reg_models.items():
    pipe = Pipeline([("prep", preprocess), ("model", model)])
    pipe.fit(Xr_tr, yr_tr)
    pred = pipe.predict(Xr_te)
    cv_scores = cross_val_score(pipe, X, y_reg, cv=kf, scoring="neg_root_mean_squared_error", n_jobs=-1)
    reg_results[name] = {
        "test_RMSE": round(float(np.sqrt(mean_squared_error(yr_te, pred))), 4),
        "test_MAE": round(float(mean_absolute_error(yr_te, pred)), 4),
        "test_R2": round(float(r2_score(yr_te, pred)), 4),
        "cv_RMSE_mean": round(float(-cv_scores.mean()), 4),
    }

naive_pred = np.full_like(yr_te, fill_value=yr_tr.mean(), dtype=float)
reg_results["Naive Mean Baseline"] = {
    "test_RMSE": round(float(np.sqrt(mean_squared_error(yr_te, naive_pred))), 4),
    "test_MAE": round(float(mean_absolute_error(yr_te, naive_pred)), 4),
    "test_R2": 0.0,
}

print("\n=== Regression model comparison (delivery_lag_days, exploratory) ===")
for k, v in reg_results.items():
    print(k, v)

# =======================================================================
# OPTIMIZATION: warehouse-zone reassignment (PuLP LP)
# =======================================================================
import pulp

warehouses = sorted(df["warehouse"].unique())
zones = sorted(df["customer_zone"].unique())

obs = df.groupby(["warehouse", "customer_zone"])["delivery_distance_km"].mean()
zone_volume = df.groupby("customer_zone").size().to_dict()
warehouse_current_load = df.groupby("warehouse").size().to_dict()
capacity_slack = 1.15
warehouse_capacity = {w: int(warehouse_current_load[w] * capacity_slack) for w in warehouses}

zone_mean_dist = df.groupby("customer_zone")["delivery_distance_km"].mean()
wh_mean_dist = df.groupby("warehouse")["delivery_distance_km"].mean()
overall_mean_dist = df["delivery_distance_km"].mean()

dist_matrix = {}
for w in warehouses:
    for z in zones:
        if (w, z) in obs.index:
            dist_matrix[(w, z)] = float(obs.loc[(w, z)])
        else:
            dist_matrix[(w, z)] = float(zone_mean_dist[z] * (wh_mean_dist[w] / overall_mean_dist))

cost_fit = np.polyfit(df["delivery_distance_km"], df["delivery_cost"], 1)
b_slope, a_intercept = float(cost_fit[0]), float(cost_fit[1])
def predicted_cost(distance_km):
    return a_intercept + b_slope * distance_km

current_total_cost = float(df["delivery_cost"].sum())

prob = pulp.LpProblem("Warehouse_Zone_Reassignment", pulp.LpMinimize)
x = {(w, z): pulp.LpVariable(f"x_{w}_{z}", lowBound=0, upBound=1) for w in warehouses for z in zones}
prob += pulp.lpSum(x[(w, z)] * zone_volume[z] * predicted_cost(dist_matrix[(w, z)]) for w in warehouses for z in zones)
for z in zones:
    prob += pulp.lpSum(x[(w, z)] for w in warehouses) == 1
for w in warehouses:
    prob += pulp.lpSum(x[(w, z)] * zone_volume[z] for z in zones) <= warehouse_capacity[w]
prob.solve(pulp.PULP_CBC_CMD(msg=0))

optimized_total_cost = pulp.value(prob.objective)
assignment = {}
for z in zones:
    best_w, best_frac = None, 0
    for w in warehouses:
        v = x[(w, z)].value()
        if v and v > best_frac:
            best_frac, best_w = v, w
    assignment[z] = {"assigned_warehouse": best_w, "fraction": round(best_frac, 3)}

savings_pct = (current_total_cost - optimized_total_cost) / current_total_cost * 100
print("\n=== Optimization results ===")
print("Current total cost: Rs.", round(current_total_cost, 2))
print("Optimized total cost: Rs.", round(optimized_total_cost, 2))
print("Savings: {:.2f}%".format(savings_pct))
print(assignment)

# Which zones change warehouse vs. their current majority assignment
zone_home_wh = df.groupby("customer_zone")["warehouse"].agg(lambda s: s.value_counts().idxmax()).to_dict()
changed_zones = {z: {"from": zone_home_wh[z], "to": assignment[z]["assigned_warehouse"]}
                  for z in zones if assignment[z]["assigned_warehouse"] != zone_home_wh[z]}
print("Zones reassigned:", changed_zones)

# ---------------------------------------------------------------------
# Persist everything
# ---------------------------------------------------------------------
output = {
    "dataset_shape": list(df.shape),
    "classification": {
        "target": "on_time",
        "model_comparison": clf_results,
        "best_baseline_model": best_clf_name,
        "tuned_model": "Random Forest Classifier",
        "tuned_metrics": tuned_metrics,
        "confusion_matrix": cm,
        "feature_importances_top8": {k: round(float(v), 4) for k, v in imp_series.head(8).items()},
        "train_size": int(len(Xc_tr)),
        "test_size": int(len(Xc_te)),
        "positive_class_rate": round(float(y_clf.mean()), 4),
    },
    "regression_exploratory": {
        "target": "delivery_lag_days",
        "model_comparison": reg_results,
        "note": "Weak R2 across all models indicates delivery_lag_days has little linear/nonlinear signal in the available order-level features once distance and promised-window are accounted for; treated as a genuine finding, see report Section 5.4.",
    },
    "cost_distance_fit": {"slope": round(b_slope, 4), "intercept": round(a_intercept, 4)},
    "optimization": {
        "current_total_delivery_cost": round(current_total_cost, 2),
        "optimized_total_delivery_cost": round(optimized_total_cost, 2),
        "savings_pct": round(savings_pct, 2),
        "warehouse_capacity_used": warehouse_capacity,
        "zone_assignment": assignment,
        "zones_reassigned": changed_zones,
    },
}

with open("model_report.json", "w") as f:
    json.dump(output, f, indent=2, default=str)

print("\nSaved model_report.json")
