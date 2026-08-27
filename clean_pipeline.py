import numpy as np
import pandas as pd
import json

raw = pd.read_csv(
    "/home/claude/report/raw_orders.csv",
    parse_dates=["order_date", "promised_date", "delivered_date"],
)

report = {}
report["raw_shape"] = list(raw.shape)
report["missing_before"] = raw.isna().sum().to_dict()
report["dtypes_before"] = raw.dtypes.astype(str).to_dict()

df = raw.copy()

# ---- 1. Standardize categorical text ----
df["warehouse"] = df["warehouse"].str.strip().str.title()
report["warehouse_values_before"] = sorted(raw["warehouse"].unique().tolist())
report["warehouse_values_after"] = sorted(df["warehouse"].unique().tolist())

# ---- 2. De-duplication ----
n_before_dedup = len(df)
dup_mask = df.duplicated(subset=["order_id"], keep="first")
n_duplicates = int(dup_mask.sum())
df = df[~dup_mask].reset_index(drop=True)
report["n_duplicates_removed"] = n_duplicates
report["shape_after_dedup"] = list(df.shape)

# ---- 3. Fix impossible dates ----
bad_dates_mask = df["delivered_date"] < df["order_date"]
n_bad_dates = int(bad_dates_mask.sum())
# treat as corrupted timestamps -> null out, to be imputed downstream
df.loc[bad_dates_mask, "delivered_date"] = pd.NaT
report["n_impossible_dates_fixed"] = n_bad_dates

# ---- 4. Fix invalid numeric entries ----
neg_qty_mask = df["quantity"] < 0
n_neg_qty = int(neg_qty_mask.sum())
df.loc[neg_qty_mask, "quantity"] = df.loc[neg_qty_mask, "quantity"].abs()
report["n_negative_quantity_fixed"] = n_neg_qty

zero_price_mask = df["unit_price"] == 0
n_zero_price = int(zero_price_mask.sum())
df.loc[zero_price_mask, "unit_price"] = np.nan  # treat as missing, impute below
report["n_zero_price_flagged"] = n_zero_price

# ---- 5. Missing value handling ----
missing_before_impute = df.isna().sum().to_dict()

# Numeric columns: median imputation grouped by warehouse (robust to skew)
for col in ["delivery_cost", "delivery_distance_km", "unit_price"]:
    df[col] = df.groupby("warehouse")[col].transform(lambda s: s.fillna(s.median()))

# Categorical: mode imputation
df["customer_zone"] = df["customer_zone"].fillna(df["customer_zone"].mode()[0])

# Dates: impute promised_date using the typical order-to-promise lag (median, in days)
lag_days = (df["promised_date"] - df["order_date"]).dt.days
median_lag = lag_days.median()
missing_promise_mask = df["promised_date"].isna()
df.loc[missing_promise_mask, "promised_date"] = (
    df.loc[missing_promise_mask, "order_date"] + pd.to_timedelta(median_lag, unit="D")
)

# Delivered date (nulled from bad-date fix step): impute with median delivery lag
delivery_lag_days = (df["delivered_date"] - df["order_date"]).dt.days
median_delivery_lag = delivery_lag_days.median()
missing_delivered_mask = df["delivered_date"].isna()
df.loc[missing_delivered_mask, "delivered_date"] = (
    df.loc[missing_delivered_mask, "order_date"] + pd.to_timedelta(median_delivery_lag, unit="D")
)

report["missing_after_impute"] = df.isna().sum().to_dict()

# ---- 6. Outlier detection (IQR method) on delivery_cost ----
q1, q3 = df["delivery_cost"].quantile([0.25, 0.75])
iqr = q3 - q1
lower_bound = q1 - 1.5 * iqr
upper_bound = q3 + 1.5 * iqr
outlier_mask = (df["delivery_cost"] < lower_bound) | (df["delivery_cost"] > upper_bound)
n_outliers = int(outlier_mask.sum())
report["iqr_bounds_delivery_cost"] = [round(float(lower_bound), 2), round(float(upper_bound), 2)]
report["n_outliers_detected"] = n_outliers

# Cap outliers (winsorize) rather than drop, to preserve sample size
df["delivery_cost_capped"] = df["delivery_cost"].clip(lower=lower_bound, upper=upper_bound)
report["delivery_cost_mean_before_cap"] = round(float(df["delivery_cost"].mean()), 2)
report["delivery_cost_mean_after_cap"] = round(float(df["delivery_cost_capped"].mean()), 2)
report["delivery_cost_std_before_cap"] = round(float(df["delivery_cost"].std()), 2)
report["delivery_cost_std_after_cap"] = round(float(df["delivery_cost_capped"].std()), 2)

df["delivery_cost"] = df["delivery_cost_capped"]
df = df.drop(columns=["delivery_cost_capped"])

# ---- 7. Feature derivation ----
df["delivery_lag_days"] = (df["delivered_date"] - df["order_date"]).dt.days
df["on_time"] = df["delivered_date"] <= df["promised_date"]
report["on_time_rate_pct"] = round(float(df["on_time"].mean() * 100), 2)

# ---- 8. Normalization ----
num_cols = ["quantity", "unit_price", "delivery_distance_km", "delivery_cost"]
df_norm = df.copy()

# Min-max scaling (for distance-based clustering downstream)
minmax_stats = {}
for col in num_cols:
    mn, mx = df[col].min(), df[col].max()
    df_norm[col + "_minmax"] = (df[col] - mn) / (mx - mn)
    minmax_stats[col] = {"min": round(float(mn), 2), "max": round(float(mx), 2)}
report["minmax_stats"] = minmax_stats

# Z-score standardization (for regression-based modeling downstream)
zscore_stats = {}
for col in num_cols:
    mu, sigma = df[col].mean(), df[col].std()
    df_norm[col + "_zscore"] = (df[col] - mu) / sigma
    zscore_stats[col] = {"mean": round(float(mu), 2), "std": round(float(sigma), 2)}
report["zscore_stats"] = zscore_stats

report["final_shape"] = list(df.shape)
report["final_columns"] = df.columns.tolist()

df.to_csv("/home/claude/report/clean_orders.csv", index=False)
df_norm.to_csv("/home/claude/report/clean_orders_normalized.csv", index=False)

with open("/home/claude/report/clean_report.json", "w") as f:
    json.dump(report, f, indent=2, default=str)

print(json.dumps(report, indent=2, default=str))
