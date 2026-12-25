"""Builds bank_churn_visualizations.ipynb importing functions from visualize_bank_churn.py."""
from pathlib import Path
import nbformat as nbf

BASE_DIR = Path(__file__).resolve().parent
NB_PATH = BASE_DIR / "bank_churn_visualizations.ipynb"

nb = nbf.v4.new_notebook()
nb.metadata = {
    "kernelspec": {
        "display_name": "tf",
        "language": "python",
        "name": "python3",
    },
    "language_info": {
        "name": "python",
        "version": "3.11.15",
    },
}

cells = []

def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))

def code(src):
    cells.append(nbf.v4.new_code_cell(src.strip()))

md("""
# Bank Customer Churn — Comprehensive Visualization Suite

This notebook explores `BankChurners.csv` (`10,127` customers) using:
- **Matplotlib**: custom dashboards, donut charts, dual-axis risk curves, GridSpec KPI cards
- **Seaborn**: KDE/bar small multiples, cross-tabulated heatmaps, scatter/2D contour plots, split violins, ECDF, correlation matrix
- **SciPy**: hierarchical correlation clustermap, Mann-Whitney U rank-biserial effect sizes, Chi-square Cramér's V
- **Scikit-learn**: PCA dimensionality reduction (scree plot + 2D projection) and 5-fold cross-validated Random Forest feature importance
- **Pandas plotting**: `parallel_coordinates` and `radviz` multivariate class separation
- **WordCloud**: dominant customer trait comparison clouds

> **Data hygiene note:** `CLIENTNUM` (unique ID) and both pre-fitted `Naive_Bayes_Classifier_*` columns (target leakage) are excluded from analysis.
""")

code("""
%matplotlib inline
import warnings
warnings.filterwarnings("ignore")

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display, Image

# Reuse styling and plotting helpers from visualize_bank_churn.py
import visualize_bank_churn as vbc

df = vbc.load_data()
print(f"Dataset shape (after dropping ID & Naive Bayes cols): {df.shape}")
print(f"Missing values: {df.isnull().sum().sum()} | Duplicate rows: {df.duplicated().sum()}")
print(f"Churn rate: {df['Churn'].mean()*100:.2f}% ({df['Churn'].sum():,} attrited / {len(df):,} total)")
df.head()
""")

md("## Quick Summary: Numeric Feature Means by Attrition Flag")
code("""
num_cols = [c for c in df.select_dtypes("number").columns if c != "Churn"]
summary = pd.DataFrame({
    "Overall Mean": df[num_cols].mean(),
    "Existing Mean": df.loc[df["Churn"] == 0, num_cols].mean(),
    "Attrited Mean": df.loc[df["Churn"] == 1, num_cols].mean(),
})
summary["Diff (Attrited - Existing)"] = summary["Attrited Mean"] - summary["Existing Mean"]
summary.round(2)
""")

sections = [
    ("## 1. Target & Demographic Overview *(Matplotlib)*",
     "Donut chart of attrition balance, ordered income stacked bars, gender × marital churn rates, and log-scale card tier volume vs churn rate.",
     "vbc.plot_01_demographics_matplotlib(df)",
     "01_target_and_demographics_matplotlib.png"),
    ("## 2. Numerical Feature Distributions *(Seaborn)*",
     "Small-multiples grid comparing Existing vs Attrited distributions across 12 core numeric features (dashed lines show medians).",
     "vbc.plot_02_numerical_distributions_seaborn(df)",
     "02_numerical_distributions_seaborn.png"),
    ("## 3. Actionable Behavioral Churn Risk Curves *(Matplotlib + Seaborn)*",
     "Highlights the sharp churn spikes at **6 customer-service contacts (100% churn)**, **1–2 products held (26–28%)**, and the **0 months inactive anomaly (51.7%, n=29)**.",
     "vbc.plot_03_churn_risk_drivers(df)",
     "03_churn_risk_drivers_matplotlib_seaborn.png"),
    ("## 4. Cross-Tabulated Categorical Churn Heatmaps *(Seaborn)*",
     "Two-way churn rate matrices with cell sample counts across Education × Income, Gender × Marital Status, and Card Category × Products Held.",
     "vbc.plot_04_categorical_churn_heatmaps(df)",
     "04_categorical_churn_heatmap_seaborn.png"),
    ("## 5. Transaction Activity Deep Dive *(Seaborn + Matplotlib Hexbin)*",
     "Reveals the iconic spending clusters, Q4/Q1 momentum drop-off in churning customers, and split-violin spend distributions by card tier.",
     "vbc.plot_05_transaction_behavior_seaborn(df)",
     "05_transaction_behavior_seaborn.png"),
    ("## 6. Correlation Heatmap *(Seaborn)*",
     "Clean lower-triangle Pearson correlation matrix excluding `CLIENTNUM` and both `Naive_Bayes_Classifier_*` columns.",
     "vbc.plot_06_correlation_heatmap_seaborn(df)",
     "06_correlation_heatmap_seaborn.png"),
    ("## 7a. Hierarchical Clustermap *(SciPy + Seaborn)*",
     "Groups correlated features automatically using SciPy average-linkage hierarchical clustering on `1 - |r|`.",
     "vbc.plot_07a_clustermap(df)",
     "07a_scipy_clustermap.png"),
    ("## 7b. Statistical Effect Sizes *(SciPy)*",
     "Non-parametric **Mann-Whitney U** rank-biserial correlation for numeric features and **Chi-square Cramér's V** for categorical features.",
     "vbc.plot_07b_scipy_effect_sizes(df)",
     "07b_scipy_effect_sizes.png"),
    ("## 8. PCA Projection & Random Forest Importance *(Scikit-learn)*",
     "PCA scree plot, 2D projection colored by churn, and top 15 feature importances from a 5-fold cross-validated balanced Random Forest.",
     "vbc.plot_08_sklearn_pca_and_importance(df)",
     "08_sklearn_pca_and_importance.png"),
    ("## 9. Multivariate Separation *(pandas.plotting)*",
     "Parallel coordinates (with overlaid group means) and RadViz radial projection on a balanced `n=500` sample.",
     "vbc.plot_09_pandas_multivariate(df)",
     "09_pandas_multivariate_plotting.png"),
    ("## 10. Segment Trait Profile Clouds *(wordcloud)*",
     "Compares dominant demographic and behavioral traits between Existing and Attrited customers.",
     "vbc.plot_10_wordcloud_profiles(df)",
     "10_customer_profile_wordcloud.png"),
    ("## 11. Credit Limit, Revolving Balance & Utilization *(Seaborn + Matplotlib)*",
     "Shows credit limit scaling by income, the dramatic **$0 revolving balance spike** among attrited customers, and the utilization ECDF.",
     "vbc.plot_11_credit_utilization_deep_dive(df)",
     "11_credit_utilization_deep_dive.png"),
    ("## 12. Executive One-Page Churn Dashboard *(Matplotlib GridSpec)*",
     "Combines KPI cards with the four strongest visual takeaways in a single presentation-ready figure.",
     "vbc.plot_12_executive_dashboard(df)",
     "12_summary_dashboard_matplotlib.png"),
]

for heading, desc, fn_call, img_name in sections:
    md(f"{heading}\n\n{desc}")
    code(f"""
{fn_call}
display(Image(filename=str(vbc.OUT_DIR / "{img_name}")))
""")

md("""
## Key Takeaways

1. **Transaction activity is the strongest churn signal:** Attrited customers average **$3,095 / 44.9 transactions** vs **$4,655 / 68.7 transactions** for retained customers, along with a sharper Q4→Q1 decline (`Total_Ct_Chng_Q4_Q1` 0.55 vs 0.74).
2. **Escalating bank contacts strongly predict exit:** Churn rises monotonically from **1.8%** (0 contacts) to **33.5%** (5 contacts) and **100%** (6 contacts, 54/54 customers).
3. **Product depth protects against churn:** Customers with **1–2 products** churn at **25.6–27.8%**, whereas those with **4–6 products** churn at **10.5–12.0%**.
4. **Dormant revolving balances signal risk:** Attrited customers hold far lower revolving balances ($673 vs $1,257 mean) and utilization ratios (0.16 vs 0.30).
5. **Demographics are secondary:** Female (17.4% vs 14.6%), Doctorate (21.1%), and Platinum cardholders (25.0%, n=20) show slightly elevated churn, but behavioral features dominate statistical effect sizes and ML importance.
""")

nb.cells = cells
nbf.write(nb, NB_PATH)
print(f"Wrote notebook: {NB_PATH}")
