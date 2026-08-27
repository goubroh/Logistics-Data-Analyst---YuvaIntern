"""
Simulates a raw order-level logistics extract for the three-warehouse
scenario defined in the Week 1 report, with realistic data quality
issues deliberately injected so the Week 2 cleaning pipeline has
something genuine to detect and fix.
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
N = 4000

warehouses_clean = ["North", "Central", "South"]
# inconsistent casing/whitespace variants injected later
zones = [f"Zone-{i}" for i in range(1, 9)]
skus = [f"SKU-{i:04d}" for i in range(1, 121)]

order_date = pd.to_datetime("2026-01-01") + pd.to_timedelta(
    rng.integers(0, 210, N), unit="D"
)
promise_lag = rng.integers(1, 5, N)
promised_date = order_date + pd.to_timedelta(promise_lag, unit="D")

# actual delivery lag has a right-skewed distribution (most on-time, some late)
delivery_lag = rng.gamma(shape=2.0, scale=1.1, size=N).round().astype(int) + 1
delivered_date = order_date + pd.to_timedelta(delivery_lag, unit="D")

warehouse = rng.choice(warehouses_clean, N, p=[0.38, 0.34, 0.28])
zone = rng.choice(zones, N)
sku = rng.choice(skus, N)
quantity = rng.poisson(lam=3.2, size=N) + 1
unit_price = np.round(rng.lognormal(mean=3.1, sigma=0.5, size=N), 2)

distance_km = np.round(rng.gamma(shape=2.5, scale=3.0, size=N), 2)
# base delivery cost driven by distance + weight/quantity + noise
delivery_cost = np.round(
    8.5 + distance_km * 1.35 + quantity * 0.9 + rng.normal(0, 3.5, N), 2
)
delivery_cost = np.clip(delivery_cost, 4, None)

df = pd.DataFrame(
    {
        "order_id": np.arange(100000, 100000 + N),
        "order_date": order_date,
        "promised_date": promised_date,
        "delivered_date": delivered_date,
        "warehouse": warehouse,
        "customer_zone": zone,
        "sku": sku,
        "quantity": quantity,
        "unit_price": unit_price,
        "delivery_distance_km": distance_km,
        "delivery_cost": delivery_cost,
    }
)

# ---- Inject data quality issues ----

# 1. Inconsistent categorical formatting in warehouse names
messy_idx = rng.choice(df.index, size=140, replace=False)
variants = {"North": [" north", "NORTH ", "North "], "Central": ["central", "CENTRAL"], "South": ["south ", "South"]}
for i in messy_idx:
    wh = df.at[i, "warehouse"]
    df.at[i, "warehouse"] = rng.choice(variants[wh])

# 2. Missing values across several columns (different mechanisms)
for col, frac in [("delivery_cost", 0.045), ("promised_date", 0.03),
                   ("delivery_distance_km", 0.02), ("unit_price", 0.015),
                   ("customer_zone", 0.01)]:
    miss_idx = rng.choice(df.index, size=int(len(df) * frac), replace=False)
    df.loc[miss_idx, col] = np.nan

# 3. Duplicate order records (simulating a double-extract / re-sync)
dupes = df.sample(60, random_state=1)
df = pd.concat([df, dupes], ignore_index=True)

# 4. Outliers / data-entry errors
outlier_idx = rng.choice(df.index, size=25, replace=False)
df.loc[outlier_idx, "delivery_cost"] = df.loc[outlier_idx, "delivery_cost"] * rng.uniform(8, 15, 25)

neg_idx = rng.choice(df.index, size=10, replace=False)
df.loc[neg_idx, "quantity"] = -df.loc[neg_idx, "quantity"]

zero_idx = rng.choice(df.index, size=8, replace=False)
df.loc[zero_idx, "unit_price"] = 0.0

# 5. Impossible dates (delivered before ordered) from a logging glitch
bad_date_idx = rng.choice(df.index, size=12, replace=False)
df.loc[bad_date_idx, "delivered_date"] = df.loc[bad_date_idx, "order_date"] - pd.to_timedelta(
    rng.integers(1, 3, 12), unit="D"
)

df = df.sample(frac=1, random_state=7).reset_index(drop=True)
df.to_csv("/home/claude/report/raw_orders.csv", index=False)
print("Raw dataset shape:", df.shape)
print(df.dtypes)
