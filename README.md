# Logistics Data Analyst — YuvaIntern

End-to-end logistics analytics project completed over a 4-week internship: strategic planning → data cleaning → exploratory analysis → predictive modeling & optimization. Every deliverable is backed by a real, runnable Python pipeline against a shared synthetic dataset — no numbers in any report are illustrative placeholders.

## Project Narrative

A simulated e-commerce distributor runs three regional warehouses (**Central, North, South**) feeding last-mile delivery across eight customer zones. The project follows the analytics lifecycle for this network end to end:

| Week | Focus | Report | Key Output |
|---|---|---|---|
| 1 | Strategic planning & KPI definition | `Logistics_Strategic_Planning_Report.docx` | 3 core KPIs, 7-step analytics roadmap, 4 pseudocode/Python illustrations |
| 2 | Data cleaning & preprocessing | `Logistics_Data_Cleaning_Report.docx` | Raw 4,060-row dataset → clean, validated 4,000-row dataset |
| 3 | Exploratory analysis & visualization | `Logistics_EDA_Visualization_Report.docx` | 8 charts; found delivery cost is distance-driven (r = 0.78), not warehouse-driven |
| 4 | Predictive modeling & optimization | `Logistics_Predictive_Modeling_Report.docx` | On-time delivery classifier (73.6% acc, 0.80 AUC) + LP-based zone reassignment (1.67% cost saving) |

Each week's dataset and findings feed directly into the next — Week 4's models and optimization are trained on the exact dataset Week 2 cleaned and Week 3 analyzed.

## Repository Structure

```
.
├── Logistics_Strategic_Planning_Report.docx      # Week 1 report
│
├── Logistics_Data_Cleaning_Report.docx           # Week 2 report
├── generate_data.py                              # Simulates raw 4,060-row order dataset (seeded)
├── clean_pipeline.py                             # Cleaning/preprocessing pipeline
├── raw_orders.csv                                # Raw output (with injected data-quality issues)
├── clean_orders.csv                               # Cleaned 4,000-row dataset (unscaled)
├── clean_orders_normalized.csv                    # + min-max and z-score scaled features
├── clean_report.json                              # Before/after cleaning metrics
│
├── Logistics_EDA_Visualization_Report.docx        # Week 3 report
├── eda_visualize.py                               # EDA stats + chart generation
├── eda_report.json                                # Descriptive stats, correlations, group-bys
├── chart1_cost_distribution.png … chart8_lag_distribution.png
│
├── Logistics_Predictive_Modeling_Report.docx      # Week 4 report
├── predictive_model.py                            # Classification, regression, GridSearchCV, PuLP optimization
├── make_charts.py                                 # Chart 9–13 generation
├── model_report.json                              # Every metric used in the Week 4 report
├── chart9_classification_comparison.png
├── chart10_roc_curve.png
├── chart11_feature_importance.png
├── chart12_optimization_savings.png
├── chart13_regression_vs_baseline.png
│
└── README.md
```

## Reproducing the Pipeline

Requires Python 3.10+, `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`, `pulp`.

```bash
pip install pandas numpy scikit-learn matplotlib seaborn pulp

# Week 2 — build the dataset
python3 generate_data.py        # → raw_orders.csv
python3 clean_pipeline.py       # → clean_orders.csv, clean_orders_normalized.csv, clean_report.json

# Week 3 — exploratory analysis
python3 eda_visualize.py        # → eda_report.json, chart1–8 PNGs

# Week 4 — predictive modeling & optimization
python3 predictive_model.py     # → model_report.json
python3 make_charts.py          # → chart9–13 PNGs
```

Each script is deterministic (`random_state=42` / seeded generation throughout), so re-running reproduces every figure quoted in the reports exactly.

## Week 4 Highlights

**Primary task — on-time delivery classification.** Reframed "predict delivery performance" as a binary problem (will this order be late?) solvable from order-time features alone. A tuned Random Forest reaches **73.6% test accuracy / 0.80 ROC-AUC**; the promised delivery window (`promised_window_days`) accounts for ~75% of feature importance — the network's lateness problem is a promise-setting issue, not a distance or warehouse issue.

**Secondary task — delivery-lag regression (reported honestly).** None of four regressors (Linear, Decision Tree, Random Forest, Gradient Boosting) beat a naive mean-baseline on `delivery_lag_days` (R² ≈ 0). This negative result is reported as a genuine finding rather than masked: exact delay magnitude is not predictable from current fields, while the binary on-time outcome is.

**Optimization — warehouse–zone reassignment (PuLP linear program).** Minimizes total predicted delivery cost by reassigning each customer zone to its cost-optimal warehouse, subject to a 15% capacity headroom over current volume. Reduces total network delivery cost from **₹88,612.74 → ₹87,132.85 (1.67%)** with zero new capacity or infrastructure spend.

## Dataset Notes

The dataset is synthetic but designed to mirror the structure of the public **DataCo Smart Supply Chain** dataset (Kaggle): order-level records with warehouse, customer zone, SKU, quantity, pricing, distance, dates, and delivery outcomes, seeded so the raw → clean → analyzed → modeled chain is fully reproducible end to end.

## Author

**Gourab** — Data Science / Logistics Analytics Internship, August 2026
