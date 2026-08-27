import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import json

# ---------- Theme (matches report palette) ----------
NAVY = "#1B2A4A"
ACCENT = "#2E6F8E"
ACCENT2 = "#5FA3BF"
ACCENT3 = "#8FC1D6"
WARN = "#B45309"
GOOD = "#1E7A46"
GREY = "#666666"
PALETTE = [NAVY, ACCENT, "#C9862B", GOOD]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#888888",
    "axes.labelcolor": "#222222",
    "text.color": "#222222",
    "xtick.color": "#333333",
    "ytick.color": "#333333",
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.titlecolor": NAVY,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})

OUT = "/home/claude/report/charts"
import os
os.makedirs(OUT, exist_ok=True)

df = pd.read_csv(
    "/home/claude/report/clean_orders.csv",
    parse_dates=["order_date", "promised_date", "delivered_date"],
)

insights = {}

# ---------------------------------------------------------------
# EDA STATS
# ---------------------------------------------------------------
desc = df[["quantity", "unit_price", "delivery_distance_km", "delivery_cost", "delivery_lag_days"]].describe().round(2)
insights["descriptive_stats"] = desc.to_dict()

corr = df[["quantity", "unit_price", "delivery_distance_km", "delivery_cost", "delivery_lag_days"]].corr().round(3)
insights["correlation_matrix"] = corr.to_dict()

by_wh = df.groupby("warehouse").agg(
    orders=("order_id", "count"),
    avg_cost=("delivery_cost", "mean"),
    avg_distance=("delivery_distance_km", "mean"),
    on_time_rate=("on_time", "mean"),
).round(2)
insights["by_warehouse"] = by_wh.to_dict()

by_zone_cost = df.groupby("customer_zone")["delivery_cost"].mean().sort_values(ascending=False).round(2)
insights["by_zone_cost"] = by_zone_cost.to_dict()

top_skus = df.groupby("sku")["quantity"].sum().sort_values(ascending=False).head(10)
insights["top_skus"] = top_skus.to_dict()

df["order_week"] = df["order_date"].dt.to_period("W").dt.start_time
weekly_volume = df.groupby("order_week").size()
insights["weekly_volume_stats"] = {
    "mean": round(float(weekly_volume.mean()), 1),
    "std": round(float(weekly_volume.std()), 1),
    "min": int(weekly_volume.min()),
    "max": int(weekly_volume.max()),
}

corr_dist_cost = df["delivery_distance_km"].corr(df["delivery_cost"])
insights["corr_distance_cost"] = round(float(corr_dist_cost), 3)

print("EDA computed. Key numbers:")
print(desc)
print(corr)
print(by_wh)
print("distance-cost corr:", corr_dist_cost)

with open("/home/claude/report/eda_report.json", "w") as f:
    json.dump(insights, f, indent=2, default=str)

# ---------------------------------------------------------------
# CHART 1: Delivery cost distribution (histogram + KDE)
# ---------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=160)
sns.histplot(df["delivery_cost"], bins=40, color=ACCENT, alpha=0.75, edgecolor="white", ax=ax, kde=True, line_kws={"color": NAVY, "linewidth": 2})
mean_cost = df["delivery_cost"].mean()
median_cost = df["delivery_cost"].median()
ax.axvline(mean_cost, color=WARN, linestyle="--", linewidth=1.6, label=f"Mean = \u20b9{mean_cost:.2f}")
ax.axvline(median_cost, color=GOOD, linestyle="--", linewidth=1.6, label=f"Median = \u20b9{median_cost:.2f}")
ax.set_title("Distribution of Delivery Cost per Order")
ax.set_xlabel("Delivery Cost (\u20b9)")
ax.set_ylabel("Number of Orders")
ax.legend(frameon=False)
sns.despine()
plt.tight_layout()
plt.savefig(f"{OUT}/chart1_cost_distribution.png")
plt.close()

# ---------------------------------------------------------------
# CHART 2: Delivery cost by warehouse (boxplot)
# ---------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=160)
order = ["North", "Central", "South"]
sns.boxplot(data=df, x="warehouse", y="delivery_cost", order=order, palette=PALETTE[:3], ax=ax, width=0.5, fliersize=2.5)
ax.set_title("Delivery Cost by Warehouse")
ax.set_xlabel("Warehouse")
ax.set_ylabel("Delivery Cost (\u20b9)")
sns.despine()
plt.tight_layout()
plt.savefig(f"{OUT}/chart2_cost_by_warehouse.png")
plt.close()

# ---------------------------------------------------------------
# CHART 3: Correlation heatmap
# ---------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.8, 5.4), dpi=160)
cols = ["quantity", "unit_price", "delivery_distance_km", "delivery_cost", "delivery_lag_days"]
labels = ["Quantity", "Unit Price", "Distance (km)", "Delivery Cost", "Delivery Lag (days)"]
cmap = sns.diverging_palette(220, 20, as_cmap=True)
sns.heatmap(df[cols].corr(), annot=True, fmt=".2f", cmap=cmap, center=0, vmin=-1, vmax=1,
            xticklabels=labels, yticklabels=labels, square=True, linewidths=1, linecolor="white",
            cbar_kws={"shrink": 0.8}, ax=ax, annot_kws={"size": 10})
ax.set_title("Correlation Between Key Logistics Variables")
plt.xticks(rotation=35, ha="right")
plt.tight_layout()
plt.savefig(f"{OUT}/chart3_correlation_heatmap.png")
plt.close()

# ---------------------------------------------------------------
# CHART 4: Distance vs Cost scatter with regression line
# ---------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=160)
sample = df.sample(min(1200, len(df)), random_state=1)
sns.regplot(data=sample, x="delivery_distance_km", y="delivery_cost", ax=ax,
            scatter_kws={"alpha": 0.35, "s": 16, "color": ACCENT2, "edgecolor": "none"},
            line_kws={"color": WARN, "linewidth": 2.2})
ax.set_title(f"Delivery Distance vs. Delivery Cost (r = {corr_dist_cost:.2f})")
ax.set_xlabel("Delivery Distance (km)")
ax.set_ylabel("Delivery Cost (\u20b9)")
sns.despine()
plt.tight_layout()
plt.savefig(f"{OUT}/chart4_distance_vs_cost.png")
plt.close()

# ---------------------------------------------------------------
# CHART 5: Weekly order volume trend
# ---------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8.2, 4.2), dpi=160)
weekly_volume.index = pd.to_datetime(weekly_volume.index)
ax.plot(weekly_volume.index, weekly_volume.values, color=NAVY, linewidth=1.8, marker="o", markersize=3.5, markerfacecolor=ACCENT, markeredgecolor=ACCENT)
roll = weekly_volume.rolling(4, min_periods=1).mean()
ax.plot(weekly_volume.index, roll.values, color=WARN, linewidth=2, linestyle="--", label="4-week rolling average")
ax.set_title("Weekly Order Volume (Jan\u2013Jul 2026)")
ax.set_xlabel("Week")
ax.set_ylabel("Orders")
ax.legend(frameon=False)
fig.autofmt_xdate()
sns.despine()
plt.tight_layout()
plt.savefig(f"{OUT}/chart5_weekly_volume.png")
plt.close()

# ---------------------------------------------------------------
# CHART 6: On-time delivery rate by warehouse and zone (grouped bar)
# ---------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.5, 4.4), dpi=160)
otd_by_wh = (df.groupby("warehouse")["on_time"].mean() * 100).reindex(order)
bars = ax.bar(otd_by_wh.index, otd_by_wh.values, color=PALETTE[:3], width=0.5)
ax.axhline(otd_by_wh.mean(), color=GREY, linestyle=":", linewidth=1.4, label=f"Network avg = {otd_by_wh.mean():.1f}%")
for b in bars:
    ax.text(b.get_x() + b.get_width()/2, b.get_height() + 2.2, f"{b.get_height():.1f}%", ha="center", fontsize=10, color="#222222")
ax.set_title("On-Time Delivery Rate by Warehouse")
ax.set_xlabel("Warehouse")
ax.set_ylabel("On-Time Delivery Rate (%)")
ax.set_xlim(-0.6, 2.6)
ax.set_ylim(0, max(otd_by_wh.values) + 24)
ax.legend(frameon=False, loc="upper right")
sns.despine()
plt.tight_layout()
plt.savefig(f"{OUT}/chart6_ontime_by_warehouse.png")
plt.close()

# ---------------------------------------------------------------
# CHART 7: Average delivery cost by zone (horizontal bar, ranked)
# ---------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=160)
zone_sorted = by_zone_cost.sort_values()
colors = [WARN if v == zone_sorted.max() else (GOOD if v == zone_sorted.min() else ACCENT2) for v in zone_sorted.values]
ax.barh(zone_sorted.index, zone_sorted.values, color=colors)
ax.set_title("Average Delivery Cost by Customer Zone")
ax.set_xlabel("Average Delivery Cost (\u20b9)")
ax.set_ylabel("Zone")
for i, v in enumerate(zone_sorted.values):
    ax.text(v + 0.3, i, f"\u20b9{v:.2f}", va="center", fontsize=9.5, color="#222222")
sns.despine()
plt.tight_layout()
plt.savefig(f"{OUT}/chart7_cost_by_zone.png")
plt.close()

# ---------------------------------------------------------------
# CHART 8: Delivery lag distribution (on-time vs late split)
# ---------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=160)
on_time_lag = df.loc[df["on_time"], "delivery_lag_days"]
late_lag = df.loc[~df["on_time"], "delivery_lag_days"]
ax.hist([on_time_lag, late_lag], bins=range(0, int(df["delivery_lag_days"].max()) + 2), stacked=True,
        color=[GOOD, WARN], label=["On-time", "Late"], edgecolor="white", linewidth=0.4)
ax.set_title("Delivery Lag Distribution (On-Time vs. Late)")
ax.set_xlabel("Delivery Lag (days from order to delivery)")
ax.set_ylabel("Number of Orders")
ax.legend(frameon=False)
sns.despine()
plt.tight_layout()
plt.savefig(f"{OUT}/chart8_lag_distribution.png")
plt.close()

print("\nAll charts saved to", OUT)
for f in sorted(os.listdir(OUT)):
    print(" -", f)
