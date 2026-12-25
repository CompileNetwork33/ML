"""
Comprehensive Visualization Suite for BankChurners.csv
Libraries used:
  - Matplotlib (custom dashboards, donut, dual-axis, GridSpec KPI cards, lollipops)
  - Seaborn (KDE/hist small multiples, heatmaps, scatter/contours, violin, ECDF, clustermap)
  - SciPy (Mann-Whitney U, rank-biserial effect size, Chi-square & Cramer's V, hierarchical clustering)
  - Scikit-learn (StandardScaler, PCA projection & scree plot, Random Forest churn importance)
  - Pandas plotting (parallel_coordinates, radviz)
  - WordCloud (behavioral & demographic segment profile clouds)

Note: CLIENTNUM and the two pre-computed Naive_Bayes_Classifier_* columns are dropped
to prevent identifier noise and target leakage.
"""

from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as mticker
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import seaborn as sns
from scipy import stats
from scipy.cluster import hierarchy
from scipy.spatial.distance import squareform
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from pandas.plotting import parallel_coordinates, radviz
from wordcloud import WordCloud

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Paths & Global Styling
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "BankChurners.csv"
OUT_DIR = BASE_DIR / "visualizations"
OUT_DIR.mkdir(exist_ok=True)

# Cohesive palette
COL_EXIST = "#1F7A8C"   # Teal-blue
COL_CHURN = "#E63946"   # Coral red
COL_NAVY = "#1D3557"    # Deep navy
COL_AMBER = "#F4A261"   # Warm amber
COL_SLATE = "#6C757D"   # Neutral slate
COL_BG = "#FAFAFC"      # Soft off-white
COL_GRID = "#E5E7EB"    # Subtle gridline
PALETTE_ATTR = {"Existing Customer": COL_EXIST, "Attrited Customer": COL_CHURN}
ATTR_ORDER = ["Existing Customer", "Attrited Customer"]

INCOME_ORDER = [
    "Less than $40K",
    "$40K - $60K",
    "$60K - $80K",
    "$80K - $120K",
    "$120K +",
    "Unknown",
]
EDU_ORDER = [
    "Uneducated",
    "High School",
    "College",
    "Graduate",
    "Post-Graduate",
    "Doctorate",
    "Unknown",
]
CARD_ORDER = ["Blue", "Silver", "Gold", "Platinum"]
MARITAL_ORDER = ["Single", "Married", "Divorced", "Unknown"]

mpl.rcParams.update({
    "figure.facecolor": COL_BG,
    "axes.facecolor": "#FFFFFF",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.8,
    "axes.grid": True,
    "grid.color": COL_GRID,
    "grid.linestyle": "-",
    "grid.linewidth": 0.6,
    "grid.alpha": 0.8,
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.titlepad": 10,
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "legend.frameon": True,
    "legend.facecolor": "#FFFFFF",
    "legend.edgecolor": "#E2E8F0",
    "savefig.dpi": 150,
    "savefig.facecolor": COL_BG,
    "text.parse_math": False,
})

sns.set_palette([COL_EXIST, COL_CHURN])


def style_axes(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=COL_GRID, linewidth=0.6, alpha=0.9)
    ax.set_axisbelow(True)


def save_fig(fig, filename):
    path = OUT_DIR / filename
    fig.savefig(path, bbox_inches="tight", dpi=150, facecolor=COL_BG)
    plt.close(fig)
    print(f"Saved: {path.name}")


# ---------------------------------------------------------------------------
# Load & Clean Data
# ---------------------------------------------------------------------------
def load_data():
    raw = pd.read_csv(DATA_PATH)
    drop_cols = ["CLIENTNUM"] + [c for c in raw.columns if "Naive_Bayes" in c]
    df = raw.drop(columns=drop_cols).copy()
    df["Churn"] = (df["Attrition_Flag"] == "Attrited Customer").astype(int)
    return df


# ---------------------------------------------------------------------------
# 1. Matplotlib: Target & Demographics Overview
# ---------------------------------------------------------------------------
def plot_01_demographics_matplotlib(df):
    fig = plt.figure(figsize=(15, 10))
    gs = gridspec.GridSpec(2, 2, hspace=0.38, wspace=0.28)

    # (a) Donut chart of Attrition_Flag
    ax1 = fig.add_subplot(gs[0, 0])
    counts = df["Attrition_Flag"].value_counts().reindex(ATTR_ORDER)
    wedges, _, autotexts = ax1.pie(
        counts.values,
        labels=None,
        colors=[COL_EXIST, COL_CHURN],
        startangle=90,
        counterclock=False,
        autopct="%1.1f%%",
        pctdistance=0.77,
        wedgeprops=dict(width=0.45, edgecolor="#FFFFFF", linewidth=2.5),
    )
    for at in autotexts:
        at.set_color("white")
        at.set_fontweight("bold")
        at.set_fontsize(11)
    ax1.text(0, 0.06, f"{len(df):,}", ha="center", va="center",
             fontsize=20, fontweight="bold", color=COL_NAVY)
    ax1.text(0, -0.14, "Total Customers", ha="center", va="center",
             fontsize=10, color=COL_SLATE)
    ax1.legend(
        wedges,
        [f"{k} ({v:,})" for k, v in counts.items()],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=1,
        fontsize=9.5,
    )
    ax1.set_title("Customer Attrition Breakdown")

    # (b) Horizontal stacked % bar chart: Income_Category
    ax2 = fig.add_subplot(gs[0, 1])
    inc_ct = pd.crosstab(df["Income_Category"], df["Attrition_Flag"], normalize="index") * 100
    inc_ct = inc_ct.reindex(INCOME_ORDER)[ATTR_ORDER]
    inc_n = df["Income_Category"].value_counts().reindex(INCOME_ORDER)
    y = np.arange(len(INCOME_ORDER))
    ax2.barh(y, inc_ct["Existing Customer"], color=COL_EXIST, height=0.62, label="Existing")
    ax2.barh(y, inc_ct["Attrited Customer"], left=inc_ct["Existing Customer"],
             color=COL_CHURN, height=0.62, label="Attrited")
    for i, cat in enumerate(INCOME_ORDER):
        ch = inc_ct.loc[cat, "Attrited Customer"]
        ax2.text(101.5, i, f"{ch:.1f}% churn  (n={inc_n[cat]:,})",
                 va="center", ha="left", fontsize=8.5, color=COL_NAVY)
    ax2.set_yticks(y)
    ax2.set_yticklabels(INCOME_ORDER)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 134)
    ax2.set_xlabel("Share of Customers (%)")
    ax2.set_title("Attrition Share by Income Category")
    style_axes(ax2, grid_axis="x")
    ax2.legend(loc="lower center", bbox_to_anchor=(0.45, -0.25), ncol=2, fontsize=9)

    # (c) Grouped bar chart: Gender x Marital_Status churn rate
    ax3 = fig.add_subplot(gs[1, 0])
    gm = (df.groupby(["Marital_Status", "Gender"])["Churn"]
            .mean().unstack() * 100).reindex(MARITAL_ORDER)
    x = np.arange(len(MARITAL_ORDER))
    w = 0.36
    b1 = ax3.bar(x - w / 2, gm["F"], w, color="#E07A5F", label="Female")
    b2 = ax3.bar(x + w / 2, gm["M"], w, color="#3D405B", label="Male")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width() / 2, h + 0.35,
                     f"{h:.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    overall = df["Churn"].mean() * 100
    ax3.axhline(overall, color=COL_CHURN, linestyle="--", linewidth=1.3, alpha=0.85, zorder=2)
    ax3.text(1.0, overall + 0.55, f"Avg {overall:.1f}%",
             color=COL_CHURN, fontsize=8.3, fontweight="bold", ha="center",
             bbox=dict(boxstyle="round,pad=0.18", fc="#FFFFFF", ec=COL_CHURN, lw=0.7, alpha=0.9))
    ax3.set_xticks(x)
    ax3.set_xticklabels(MARITAL_ORDER)
    ax3.set_ylim(0, 24)
    ax3.set_ylabel("Churn Rate (%)")
    ax3.set_title("Churn Rate by Marital Status & Gender")
    style_axes(ax3, grid_axis="y")
    ax3.legend(loc="upper right", fontsize=9)

    # (d) Card Category: Dual-axis count (log) vs churn rate
    ax4 = fig.add_subplot(gs[1, 1])
    card_stats = df.groupby("Card_Category").agg(
        count=("Churn", "count"),
        churn_pct=("Churn", lambda s: s.mean() * 100),
    ).reindex(CARD_ORDER)
    xc = np.arange(len(CARD_ORDER))
    bars = ax4.bar(xc, card_stats["count"], width=0.52, color="#94A3B8", alpha=0.75, label="Customer Count")
    ax4.set_yscale("log")
    ax4.set_ylim(8, 25000)
    ax4.set_yticks([10, 100, 1000, 10000])
    ax4.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))
    ax4.yaxis.set_minor_formatter(mticker.NullFormatter())
    ax4.set_ylabel("Customer Count (log scale)", color="#475569")
    for bar, cnt in zip(bars, card_stats["count"]):
        ax4.text(bar.get_x() + bar.get_width() / 2, cnt * 1.18,
                 f"n={cnt:,}", ha="center", va="bottom", fontsize=8.5, color="#334155")
    style_axes(ax4, grid_axis="y")

    ax4_r = ax4.twinx()
    ax4_r.plot(xc, card_stats["churn_pct"], color=COL_CHURN, marker="o",
               markersize=9, linewidth=2.5, label="Churn Rate (%)")
    for xi, pct in zip(xc, card_stats["churn_pct"]):
        ax4_r.text(xi, pct + 1.1, f"{pct:.1f}%", ha="center", va="bottom",
                   fontsize=9, fontweight="bold", color=COL_CHURN)
    ax4_r.set_ylim(0, 32)
    ax4_r.set_ylabel("Churn Rate (%)", color=COL_CHURN)
    ax4_r.spines["top"].set_visible(False)
    ax4_r.grid(False)
    ax4.set_xticks(xc)
    ax4.set_xticklabels(CARD_ORDER)
    ax4.set_title("Card Category: Customer Volume vs Churn Rate")

    h1, l1 = ax4.get_legend_handles_labels()
    h2, l2 = ax4_r.get_legend_handles_labels()
    ax4.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.5)

    fig.suptitle("Bank Customer Churn — Target & Demographic Overview  [Matplotlib]",
                 fontsize=15, fontweight="bold", color=COL_NAVY, y=0.98)
    save_fig(fig, "01_target_and_demographics_matplotlib.png")


# ---------------------------------------------------------------------------
# 2. Seaborn: Numerical Feature Distributions
# ---------------------------------------------------------------------------
def plot_02_numerical_distributions_seaborn(df):
    num_cols = [
        "Customer_Age", "Dependent_count", "Months_on_book",
        "Total_Relationship_Count", "Months_Inactive_12_mon", "Contacts_Count_12_mon",
        "Credit_Limit", "Total_Revolving_Bal", "Avg_Open_To_Buy",
        "Total_Trans_Amt", "Total_Trans_Ct", "Avg_Utilization_Ratio",
    ]
    fig, axes = plt.subplots(3, 4, figsize=(18, 12))
    axes = axes.ravel()

    for ax, col in zip(axes, num_cols):
        discrete = df[col].nunique() <= 8
        if discrete:
            pct_df = (
                df.groupby(["Attrition_Flag", col]).size()
                  .groupby(level=0, group_keys=False)
                  .apply(lambda s: s / s.sum() * 100)
                  .reset_index(name="percent")
            )
            sns.barplot(
                data=pct_df, x=col, y="percent", hue="Attrition_Flag",
                hue_order=ATTR_ORDER, palette=PALETTE_ATTR, ax=ax,
                edgecolor="white", linewidth=0.5, legend=False,
            )
            ax.set_ylabel("Within-Group %")
        else:
            sns.kdeplot(
                data=df, x=col, hue="Attrition_Flag", hue_order=ATTR_ORDER,
                palette=PALETTE_ATTR, fill=True, common_norm=False,
                alpha=0.35, linewidth=2, ax=ax, legend=False,
            )
            # Mark medians
            for label, color in PALETTE_ATTR.items():
                med = df.loc[df["Attrition_Flag"] == label, col].median()
                ax.axvline(med, color=color, linestyle="--", linewidth=1.2, alpha=0.9)
            ax.set_ylabel("Density")
        ax.set_title(col.replace("_", " "), fontsize=10.5, fontweight="bold", color=COL_NAVY)
        ax.set_xlabel("")
        style_axes(ax, grid_axis="y")

    handles = [
        Patch(facecolor=COL_EXIST, alpha=0.65, label="Existing Customer (dashed = median)"),
        Patch(facecolor=COL_CHURN, alpha=0.65, label="Attrited Customer (dashed = median)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.945),
               ncol=2, fontsize=10.5)
    fig.suptitle("Numeric Feature Distributions: Existing vs Attrited Customers  [Seaborn]",
                 fontsize=15.5, fontweight="bold", color=COL_NAVY, y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    save_fig(fig, "02_numerical_distributions_seaborn.png")


# ---------------------------------------------------------------------------
# 3. Matplotlib + Seaborn: Actionable Behavioral Churn Risk Curves
# ---------------------------------------------------------------------------
def plot_03_churn_risk_drivers(df):
    cols = [
        ("Contacts_Count_12_mon", "Customer Service Contacts (12 mo)",
         "6 contacts → 100% churn\n(54 / 54 customers)"),
        ("Total_Relationship_Count", "Total Products Held",
         "1–2 products:\n~26–28% churn"),
        ("Months_Inactive_12_mon", "Months Inactive (12 mo)",
         "0 mo anomaly:\n51.7% (n=29)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.6))

    for ax, (col, title, note) in zip(axes, cols):
        grp = df.groupby(col)["Churn"].agg(["count", "mean"]).reset_index()
        grp["pct"] = grp["mean"] * 100
        x = grp[col].values

        bars = ax.bar(x, grp["count"], color="#CBD5E1", edgecolor="white",
                      width=0.68, label="Customer Count", zorder=2)
        cmax = grp["count"].max()
        for bar, cnt in zip(bars, grp["count"]):
            if cnt > cmax * 0.14:
                ax.text(bar.get_x() + bar.get_width() / 2, cmax * 0.03,
                        f"{cnt:,}", ha="center", va="bottom", fontsize=7.6,
                        color="#1E293B", fontweight="bold", zorder=3)
            else:
                ax.text(bar.get_x() + bar.get_width() / 2, cnt + cmax * 0.025,
                        f"{cnt:,}", ha="center", va="bottom", fontsize=7.6,
                        color="#334155", fontweight="bold", zorder=3)
        ax.set_ylabel("Number of Customers", color="#475569")
        ax.set_ylim(0, cmax * 1.24)
        ax.set_xlabel(title)
        ax.set_xticks(x)
        style_axes(ax, grid_axis="y")

        ax_r = ax.twinx()
        ax_r.plot(x, grp["pct"], color=COL_CHURN, marker="o",
                  markersize=8, linewidth=2.6, label="Churn Rate (%)", zorder=5)
        ax_r.set_ylabel("Churn Rate (%)", color=COL_CHURN)
        ymax = 118 if col == "Contacts_Count_12_mon" else 68
        ax_r.set_ylim(0, ymax)
        ax_r.spines["top"].set_visible(False)
        ax_r.grid(False)

        for xi, pct in zip(x, grp["pct"]):
            offset = 3.6 if col == "Contacts_Count_12_mon" else 2.2
            ax_r.text(xi, pct + offset, f"{pct:.1f}%", ha="center", va="bottom",
                      fontsize=8.2, fontweight="bold", color=COL_CHURN,
                      bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.82),
                      zorder=6)

        # Callout annotations
        if col == "Contacts_Count_12_mon":
            ax_r.annotate(note, xy=(6, 100), xytext=(0.4, 92),
                          arrowprops=dict(arrowstyle="->", color=COL_NAVY, lw=1.2, connectionstyle="arc3,rad=-0.12"),
                          fontsize=8.6, fontweight="bold", color=COL_NAVY,
                          bbox=dict(boxstyle="round,pad=0.35", fc="#FEE2E2", ec=COL_CHURN), zorder=7)
        elif col == "Total_Relationship_Count":
            ax_r.annotate(note, xy=(2, 27.8), xytext=(3.8, 53),
                          arrowprops=dict(arrowstyle="->", color=COL_NAVY, lw=1.2),
                          fontsize=8.6, fontweight="bold", color=COL_NAVY,
                          bbox=dict(boxstyle="round,pad=0.35", fc="#FEF3C7", ec=COL_AMBER), zorder=7)
        else:
            ax_r.annotate(note, xy=(0, 51.7), xytext=(2.6, 56),
                          arrowprops=dict(arrowstyle="->", color=COL_NAVY, lw=1.2),
                          fontsize=8.6, fontweight="bold", color=COL_NAVY,
                          bbox=dict(boxstyle="round,pad=0.35", fc="#FEF3C7", ec=COL_AMBER), zorder=7)

        ax.set_title(title, fontsize=11.5, fontweight="bold", color=COL_NAVY)

    h1 = Patch(facecolor="#CBD5E1", label="Customer Count (left axis)")
    h2 = Line2D([0], [0], color=COL_CHURN, marker="o", linewidth=2.5, label="Churn Rate % (right axis)")
    fig.legend(handles=[h1, h2], loc="upper center", bbox_to_anchor=(0.5, 0.93), ncol=2, fontsize=10)
    fig.suptitle("Key Behavioral Churn Risk Curves  [Matplotlib + Seaborn]",
                 fontsize=15, fontweight="bold", color=COL_NAVY, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.88])
    save_fig(fig, "03_churn_risk_drivers_matplotlib_seaborn.png")


# ---------------------------------------------------------------------------
# 4. Seaborn: Multi-Dimensional Categorical Churn Heatmaps
# ---------------------------------------------------------------------------
def plot_04_categorical_churn_heatmaps(df):
    fig, axes = plt.subplots(1, 3, figsize=(19, 6.2),
                             gridspec_kw={"width_ratios": [1.35, 0.95, 1.15]})

    configs = [
        ("Education_Level", "Income_Category", EDU_ORDER, INCOME_ORDER,
         "Education × Income Churn Rate (%)"),
        ("Gender", "Marital_Status", ["F", "M"], MARITAL_ORDER,
         "Gender × Marital Status Churn Rate (%)"),
        ("Card_Category", "Total_Relationship_Count", CARD_ORDER, [1, 2, 3, 4, 5, 6],
         "Card Category × Products Held Churn (%)"),
    ]

    for ax, (row_col, col_col, r_order, c_order, title) in zip(axes, configs):
        piv = df.pivot_table(index=row_col, columns=col_col, values="Churn", aggfunc="mean") * 100
        cnt = df.pivot_table(index=row_col, columns=col_col, values="Churn", aggfunc="count").fillna(0)
        piv = piv.reindex(index=r_order, columns=c_order)
        cnt = cnt.reindex(index=r_order, columns=c_order).fillna(0)

        annot = np.empty_like(piv, dtype=object)
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                val = piv.iloc[i, j]
                n = int(cnt.iloc[i, j])
                annot[i, j] = f"{val:.1f}%\n(n={n})" if not np.isnan(val) else "—"

        sns.heatmap(
            piv, annot=annot, fmt="", cmap="YlOrRd", vmin=5, vmax=35,
            linewidths=1.0, linecolor="white",
            cbar_kws={"label": "Churn Rate (%)", "shrink": 0.82},
            annot_kws={"fontsize": 7.4},
            ax=ax,
        )
        ax.set_title(title, fontsize=11.5, fontweight="bold", color=COL_NAVY)
        ax.set_xlabel(col_col.replace("_", " "))
        ax.set_ylabel(row_col.replace("_", " "))
        ax.grid(False)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right", rotation_mode="anchor")
        ax.tick_params(axis="y", rotation=0)

    fig.suptitle("Cross-Tabulated Churn Rate Heatmaps (with Cell Counts)  [Seaborn]",
                 fontsize=15, fontweight="bold", color=COL_NAVY, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save_fig(fig, "04_categorical_churn_heatmap_seaborn.png")


# ---------------------------------------------------------------------------
# 5. Seaborn: Transaction Behavior Deep Dive
# ---------------------------------------------------------------------------
def plot_05_transaction_behavior_seaborn(df):
    fig, axes = plt.subplots(2, 2, figsize=(15, 11.5))

    # (a) Total_Trans_Ct vs Total_Trans_Amt scatter
    ax = axes[0, 0]
    sns.scatterplot(
        data=df.sample(frac=1, random_state=42),
        x="Total_Trans_Ct", y="Total_Trans_Amt",
        hue="Attrition_Flag", hue_order=ATTR_ORDER,
        palette=PALETTE_ATTR, alpha=0.38, s=22, edgecolor="none", ax=ax,
    )
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    ax.set_title("Transaction Count vs Amount (3 Distinct Spending Tiers)")
    ax.set_xlabel("Total Transactions (12 mo)")
    ax.set_ylabel("Total Transaction Amount (12 mo)")
    style_axes(ax, grid_axis="both")
    ax.legend(title="", loc="upper left", markerscale=1.8)

    # (b) 2D KDE contour: Total_Trans_Ct vs Total_Ct_Chng_Q4_Q1
    ax = axes[0, 1]
    for label, color, cmap in [
        ("Existing Customer", COL_EXIST, "GnBu"),
        ("Attrited Customer", COL_CHURN, "Reds"),
    ]:
        sub = df[df["Attrition_Flag"] == label]
        sns.kdeplot(
            x=sub["Total_Trans_Ct"], y=sub["Total_Ct_Chng_Q4_Q1"],
            levels=5, color=color, linewidths=1.8, alpha=0.85, ax=ax,
        )
    ax.set_ylim(0, 1.55)
    ax.set_title("2D Density Contours: Trans Count vs Q4/Q1 Count Change")
    ax.set_xlabel("Total Transactions (12 mo)")
    ax.set_ylabel("Q4 / Q1 Transaction Count Ratio")
    style_axes(ax, grid_axis="both")
    ax.legend(handles=[
        Line2D([0], [0], color=COL_EXIST, lw=2.2, label="Existing Customer"),
        Line2D([0], [0], color=COL_CHURN, lw=2.2, label="Attrited Customer"),
    ], loc="upper right")

    # (c) Hexbin density of Q4/Q1 Amt Change vs Q4/Q1 Ct Change (Attrited share!)
    ax = axes[1, 0]
    sub_mask = (df["Total_Amt_Chng_Q4_Q1"] <= 1.5) & (df["Total_Ct_Chng_Q4_Q1"] <= 1.5)
    sub_df = df[sub_mask]
    hb = ax.hexbin(
        sub_df["Total_Amt_Chng_Q4_Q1"], sub_df["Total_Ct_Chng_Q4_Q1"],
        C=sub_df["Churn"] * 100, reduce_C_function=np.mean,
        gridsize=24, cmap="RdYlBu_r", mincnt=8, vmin=0, vmax=60,
    )
    cb = fig.colorbar(hb, ax=ax, pad=0.02)
    cb.set_label("Mean Churn Rate (%)")
    ax.axvline(0.7, color=COL_NAVY, ls="--", lw=1, alpha=0.7)
    ax.axhline(0.7, color=COL_NAVY, ls="--", lw=1, alpha=0.7)
    ax.set_title("Churn Rate Hexbin: Q4/Q1 Amount vs Count Change (n ≥ 8/bin)")
    ax.set_xlabel("Total Amount Change (Q4 / Q1)")
    ax.set_ylabel("Total Count Change (Q4 / Q1)")
    style_axes(ax, grid_axis=None)

    # (d) Violin plot: Total_Trans_Amt by Card_Category & Attrition
    ax = axes[1, 1]
    sns.violinplot(
        data=df, x="Card_Category", y="Total_Trans_Amt",
        order=CARD_ORDER, hue="Attrition_Flag", hue_order=ATTR_ORDER,
        split=True, inner="quartile", palette=PALETTE_ATTR,
        linewidth=0.9, cut=0, ax=ax,
    )
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    ax.set_title("Transaction Amount Distribution by Card Tier (Split Violin)")
    ax.set_xlabel("Card Category")
    ax.set_ylabel("Total Transaction Amount (12 mo)")
    style_axes(ax, grid_axis="y")
    ax.legend(title="", loc="upper left")

    fig.suptitle("Transaction Activity Deep Dive  [Seaborn + Matplotlib Hexbin]",
                 fontsize=15, fontweight="bold", color=COL_NAVY, y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    save_fig(fig, "05_transaction_behavior_seaborn.png")


# ---------------------------------------------------------------------------
# 6. Seaborn: Clean Lower-Triangle Correlation Heatmap
# ---------------------------------------------------------------------------
def plot_06_correlation_heatmap_seaborn(df):
    num_cols = [c for c in df.select_dtypes("number").columns]
    corr = df[num_cols].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))

    fig, ax = plt.subplots(figsize=(13.5, 11))
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
        center=0, vmin=-1, vmax=1, square=True,
        linewidths=0.6, linecolor="white",
        cbar_kws={"shrink": 0.78, "label": "Pearson Correlation (r)"},
        annot_kws={"fontsize": 8.2},
        ax=ax,
    )
    ax.set_title("Feature Correlation Matrix (Excluding ID & Naive Bayes Columns)  [Seaborn]",
                 fontsize=14, fontweight="bold", color=COL_NAVY, pad=14)
    ax.grid(False)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=40, ha="right", rotation_mode="anchor")
    ax.tick_params(axis="y", rotation=0)
    save_fig(fig, "06_correlation_heatmap_seaborn.png")


# ---------------------------------------------------------------------------
# 7a. SciPy + Seaborn: Hierarchical Clustered Correlation Clustermap
# ---------------------------------------------------------------------------
def plot_07a_clustermap(df):
    num_cols = [c for c in df.select_dtypes("number").columns]
    corr = df[num_cols].corr().fillna(0)
    dist = np.clip(1 - np.abs(corr.values), 0, 1)
    np.fill_diagonal(dist, 0)
    linkage = hierarchy.linkage(squareform(dist), method="average")

    g = sns.clustermap(
        corr, row_linkage=linkage, col_linkage=linkage,
        cmap="RdBu_r", center=0, vmin=-1, vmax=1,
        annot=True, fmt=".2f", annot_kws={"size": 7.5},
        linewidths=0.4, figsize=(12.5, 11),
        cbar_pos=(0.02, 0.80, 0.03, 0.16),
    )
    g.ax_heatmap.grid(False)
    g.fig.suptitle("Hierarchical Clustermap of Feature Correlations  [SciPy + Seaborn]",
                   fontsize=14, fontweight="bold", color=COL_NAVY, y=1.01)
    g.savefig(OUT_DIR / "07a_scipy_clustermap.png", bbox_inches="tight", dpi=150, facecolor=COL_BG)
    plt.close(g.fig)
    print("Saved: 07a_scipy_clustermap.png")


# ---------------------------------------------------------------------------
# 7b. SciPy: Statistical Effect Sizes (Mann-Whitney & Chi-Square Cramer's V)
# ---------------------------------------------------------------------------
def plot_07b_scipy_effect_sizes(df):
    num_cols = [c for c in df.select_dtypes("number").columns if c != "Churn"]
    cat_cols = ["Gender", "Education_Level", "Marital_Status", "Income_Category", "Card_Category"]

    ex = df[df["Churn"] == 0]
    ch = df[df["Churn"] == 1]

    num_res = []
    for col in num_cols:
        u_stat, p_val = stats.mannwhitneyu(ch[col], ex[col], alternative="two-sided")
        # Rank-biserial correlation r = 2U / (n1*n2) - 1 (positive => higher in churn)
        r_rb = 2 * u_stat / (len(ch) * len(ex)) - 1
        num_res.append({"feature": col, "effect": r_rb, "abs_effect": abs(r_rb), "p": p_val})
    num_df = pd.DataFrame(num_res).sort_values("abs_effect", ascending=True)

    cat_res = []
    for col in cat_cols:
        ct = pd.crosstab(df[col], df["Churn"])
        chi2, p_val, _, _ = stats.chi2_contingency(ct)
        n = ct.sum().sum()
        cramers_v = np.sqrt(chi2 / (n * (min(ct.shape) - 1)))
        cat_res.append({"feature": col, "cramers_v": cramers_v, "p": p_val})
    cat_df = pd.DataFrame(cat_res).sort_values("cramers_v", ascending=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.5),
                                   gridspec_kw={"width_ratios": [1.4, 1]})

    colors = [COL_CHURN if v > 0 else COL_EXIST for v in num_df["effect"]]
    ax1.barh(num_df["feature"], num_df["effect"], color=colors, height=0.68)
    ax1.axvline(0, color=COL_NAVY, linewidth=1.1)
    for i, (_, row) in enumerate(num_df.iterrows()):
        sig = "***" if row["p"] < 1e-3 else ("**" if row["p"] < 0.01 else ("*" if row["p"] < 0.05 else "ns"))
        offset = 0.015 if row["effect"] >= 0 else -0.015
        ha = "left" if row["effect"] >= 0 else "right"
        ax1.text(row["effect"] + offset, i, f"{row['effect']:+.2f} ({sig})",
                 va="center", ha=ha, fontsize=8.3, color=COL_NAVY)
    ax1.set_xlim(-0.72, 0.50)
    ax1.set_xlabel("Rank-Biserial Correlation (Attrited vs Existing)")
    ax1.set_title("Numeric Predictors: Mann-Whitney U Effect Size")
    style_axes(ax1, grid_axis="x")
    ax1.legend(handles=[
        Patch(facecolor=COL_CHURN, label="Higher in Attrited"),
        Patch(facecolor=COL_EXIST, label="Higher in Existing"),
    ], loc="lower left", fontsize=8.8)

    ax2.barh(cat_df["feature"], cat_df["cramers_v"], color=COL_AMBER, edgecolor="white", height=0.58)
    for i, (_, row) in enumerate(cat_df.iterrows()):
        sig = "***" if row["p"] < 1e-3 else ("**" if row["p"] < 0.01 else ("*" if row["p"] < 0.05 else "ns"))
        ax2.text(row["cramers_v"] + 0.0015, i, f"V={row['cramers_v']:.3f} ({sig})",
                 va="center", ha="left", fontsize=8.8, color=COL_NAVY)
    ax2.set_xlim(0, 0.062)
    ax2.set_xlabel("Cramér's V Association Strength")
    ax2.set_title("Categorical Predictors: Chi-Square Effect Size")
    style_axes(ax2, grid_axis="x")

    fig.suptitle("Statistical Association with Customer Churn  [SciPy Hypothesis Tests]",
                 fontsize=15, fontweight="bold", color=COL_NAVY, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    save_fig(fig, "07b_scipy_effect_sizes.png")


# ---------------------------------------------------------------------------
# 8. Scikit-learn: PCA Projection, Scree Plot & Random Forest Importance
# ---------------------------------------------------------------------------
def plot_08_sklearn_pca_and_importance(df):
    num_cols = [c for c in df.select_dtypes("number").columns if c != "Churn"]
    X_num = df[num_cols].copy()
    y = df["Churn"].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_num)

    pca_full = PCA().fit(X_scaled)
    evr = pca_full.explained_variance_ratio_ * 100
    cum_evr = np.cumsum(evr)
    Z = PCA(n_components=2, random_state=42).fit_transform(X_scaled)

    # Encode categoricals too for Random Forest
    X_ml = pd.get_dummies(df.drop(columns=["Attrition_Flag", "Churn"]), drop_first=False)
    rf = RandomForestClassifier(
        n_estimators=200, max_depth=12, class_weight="balanced",
        random_state=42, n_jobs=-1,
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    auc_scores = cross_val_score(rf, X_ml, y, cv=cv, scoring="roc_auc")
    rf.fit(X_ml, y)
    imp = pd.Series(rf.feature_importances_, index=X_ml.columns).sort_values(ascending=True).tail(15)

    fig, axes = plt.subplots(1, 3, figsize=(18.5, 6.0),
                             gridspec_kw={"width_ratios": [0.95, 1.15, 1.25]})

    # (a) Scree Plot
    ax = axes[0]
    pcs = np.arange(1, len(evr) + 1)
    ax.bar(pcs, evr, color="#93C5FD", edgecolor="white", label="Individual %")
    ax.plot(pcs, cum_evr, color=COL_NAVY, marker="o", linewidth=2, markersize=5, label="Cumulative %")
    ax.axhline(80, color=COL_CHURN, linestyle="--", linewidth=1, alpha=0.8, label="80% threshold")
    n80 = int(np.searchsorted(cum_evr, 80) + 1)
    ax.annotate(f"{n80} PCs ≥ 80%", xy=(n80, cum_evr[n80 - 1]), xytext=(n80 - 1.2, 52),
                ha="center",
                arrowprops=dict(arrowstyle="->", color=COL_NAVY, lw=1.1),
                fontsize=8.3, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=COL_NAVY, lw=0.7))
    ax.set_xlabel("Principal Component")
    ax.set_ylabel("Explained Variance (%)")
    ax.set_xticks(pcs[::2])
    ax.set_ylim(0, 108)
    ax.set_title("PCA Explained Variance (Scree Plot)")
    style_axes(ax, grid_axis="y")
    ax.legend(loc="center right", fontsize=8.2)

    # (b) 2D PCA Projection
    ax = axes[1]
    ex_m = y == 0
    ch_m = y == 1
    ax.scatter(Z[ex_m, 0], Z[ex_m, 1], c=COL_EXIST, alpha=0.22, s=12, edgecolors="none",
               label="Existing Customer")
    ax.scatter(Z[ch_m, 0], Z[ch_m, 1], c=COL_CHURN, alpha=0.40, s=14, edgecolors="none",
               label="Attrited Customer")
    ax.set_xlabel(f"PC1 ({evr[0]:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({evr[1]:.1f}% variance)")
    ax.set_title("2D PCA Projection of Numeric Features")
    style_axes(ax, grid_axis="both")
    ax.legend(loc="upper right", markerscale=2.2, fontsize=9)

    # (c) Random Forest Feature Importances
    ax = axes[2]
    bar_cols = [COL_CHURN if i >= len(imp) - 5 else COL_EXIST for i in range(len(imp))]
    ax.barh(imp.index, imp.values * 100, color=bar_cols, height=0.72)
    for i, val in enumerate(imp.values * 100):
        ax.text(val + 0.25, i, f"{val:.1f}%", va="center", fontsize=8, color=COL_NAVY)
    ax.set_xlabel("Feature Importance (%)")
    ax.set_xlim(0, imp.values.max() * 122)
    ax.set_title(f"Top 15 Churn Drivers — RF (5-fold AUC = {auc_scores.mean():.3f})")
    style_axes(ax, grid_axis="x")

    fig.suptitle("Dimensionality Reduction & Predictive Importance  [Scikit-learn]",
                 fontsize=15, fontweight="bold", color=COL_NAVY, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    save_fig(fig, "08_sklearn_pca_and_importance.png")


# ---------------------------------------------------------------------------
# 9. Pandas Plotting: Parallel Coordinates & RadViz
# ---------------------------------------------------------------------------
def plot_09_pandas_multivariate(df):
    top_feats = [
        "Total_Trans_Amt", "Total_Trans_Ct", "Total_Ct_Chng_Q4_Q1",
        "Total_Revolving_Bal", "Total_Relationship_Count", "Contacts_Count_12_mon",
    ]
    short_names = ["Trans Amt", "Trans Ct", "Ct Chng", "Rev Bal", "Products", "Contacts"]

    # Balanced stratified sample for clean legibility
    rng = np.random.RandomState(42)
    s_ex = df[df["Attrition_Flag"] == "Existing Customer"].sample(250, random_state=rng)
    s_ch = df[df["Attrition_Flag"] == "Attrited Customer"].sample(250, random_state=rng)
    sample = pd.concat([s_ex, s_ch], ignore_index=True)

    # Min-max scale to [0, 1] for parallel coordinates
    scaled = sample[top_feats].copy()
    for c in top_feats:
        rng_val = scaled[c].max() - scaled[c].min()
        scaled[c] = (scaled[c] - scaled[c].min()) / (rng_val if rng_val else 1)
    scaled.columns = short_names
    scaled["Attrition_Flag"] = sample["Attrition_Flag"].values

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.4),
                                   gridspec_kw={"width_ratios": [1.3, 1.0]})

    parallel_coordinates(
        scaled, "Attrition_Flag",
        color=[COL_CHURN, COL_EXIST], alpha=0.13, linewidth=0.9, ax=ax1,
    )
    # Overlay group mean lines for clarity
    means = scaled.groupby("Attrition_Flag")[short_names].mean()
    ax1.plot(range(len(short_names)), means.loc["Existing Customer"], color=COL_EXIST,
             linewidth=3.2, marker="o", markersize=7, label="Existing (mean)")
    ax1.plot(range(len(short_names)), means.loc["Attrited Customer"], color=COL_CHURN,
             linewidth=3.2, marker="o", markersize=7, label="Attrited (mean)")
    ax1.set_title("Parallel Coordinates (Balanced n=500, Scaled 0–1)")
    ax1.set_ylabel("Normalized Feature Value")
    ax1.set_ylim(-0.04, 1.04)
    style_axes(ax1, grid_axis="x")
    ax1.legend(handles=[
        Line2D([0], [0], color=COL_EXIST, lw=3, marker="o", label="Existing Customer (mean + lines)"),
        Line2D([0], [0], color=COL_CHURN, lw=3, marker="o", label="Attrited Customer (mean + lines)"),
    ], loc="upper right", fontsize=8.5)

    radviz(
        scaled, "Attrition_Flag",
        color=[COL_CHURN, COL_EXIST], alpha=0.52, s=26, ax=ax2,
    )
    ax2.set_title("RadViz Radial Feature Projection (n=500)")
    ax2.set_xticks([])
    ax2.set_yticks([])
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.spines["left"].set_visible(False)
    ax2.spines["bottom"].set_visible(False)
    ax2.legend(handles=[
        Line2D([0], [0], marker="o", color="w", markerfacecolor=COL_EXIST, markersize=8, label="Existing"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=COL_CHURN, markersize=8, label="Attrited"),
    ], loc="upper right", fontsize=8.5)

    fig.suptitle("Multivariate Pattern Separation  [pandas.plotting]",
                 fontsize=15, fontweight="bold", color=COL_NAVY, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    save_fig(fig, "09_pandas_multivariate_plotting.png")


# ---------------------------------------------------------------------------
# 10. WordCloud: Customer Segment Profile Clouds
# ---------------------------------------------------------------------------
def plot_10_wordcloud_profiles(df):
    def build_tokens(sub):
        tokens = []
        tokens += sub["Card_Category"].astype(str).apply(lambda s: f"{s}_Card").tolist()
        tokens += sub["Education_Level"].astype(str).apply(lambda s: s.replace(" ", "_")).tolist()
        tokens += sub["Marital_Status"].astype(str).tolist()
        tokens += sub["Income_Category"].astype(str).apply(
            lambda s: s.replace(" ", "").replace("Lessthan", "<")
        ).tolist()
        tokens += sub["Gender"].map({"M": "Male", "F": "Female"}).tolist()
        tokens += np.where(sub["Total_Revolving_Bal"] == 0, "Zero_Revolving", "Active_Revolving").tolist()
        tokens += np.where(sub["Contacts_Count_12_mon"] >= 4, "High_Contacts(4+)", "Normal_Contacts").tolist()
        tokens += np.where(sub["Total_Trans_Ct"] < 45, "Low_Activity(<45tx)", "Active_Spender").tolist()
        tokens += np.where(sub["Total_Relationship_Count"] <= 2, "Few_Products(1-2)", "Multi_Product(3+)").tolist()
        tokens += np.where(sub["Avg_Utilization_Ratio"] < 0.05, "Low_Util(<5%)", "Moderate/High_Util").tolist()
        return pd.Series(tokens).value_counts(normalize=True).to_dict()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.2))
    def make_color_fn(hue_range, sat_range, light_range):
        rng_c = np.random.RandomState(42)
        def _cf(word, font_size, position, orientation, random_state=None, **kwargs):
            h = rng_c.randint(*hue_range) % 360
            s = rng_c.randint(*sat_range)
            l = rng_c.randint(*light_range)
            return f"hsl({h}, {s}%, {l}%)"
        return _cf

    for ax, label, cf, title in [
        (ax1, "Existing Customer", make_color_fn((185, 212), (55, 85), (22, 42)),
         "Existing Customer Dominant Traits"),
        (ax2, "Attrited Customer", make_color_fn((350, 365), (65, 92), (28, 48)),
         "Attrited Customer Dominant Traits"),
    ]:
        freq = build_tokens(df[df["Attrition_Flag"] == label])
        wc = WordCloud(
            width=900, height=500, background_color="white",
            color_func=cf, prefer_horizontal=0.92,
            min_font_size=10, max_font_size=72, random_state=42,
        ).generate_from_frequencies(freq)
        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")
        ax.set_title(title, fontsize=12.5, fontweight="bold", color=COL_NAVY, pad=10)

    fig.suptitle("Customer Segment Trait Frequency Comparison  [wordcloud]",
                 fontsize=15, fontweight="bold", color=COL_NAVY, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    save_fig(fig, "10_customer_profile_wordcloud.png")


# ---------------------------------------------------------------------------
# 11. Credit Limit, Revolving Balance & Utilization Deep Dive
# ---------------------------------------------------------------------------
def plot_11_credit_utilization_deep_dive(df):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.6))

    # (a) Credit Limit boxplot by Income Category
    ax = axes[0]
    sns.boxplot(
        data=df, x="Income_Category", y="Credit_Limit",
        order=INCOME_ORDER, color="#60A5FA", fliersize=2, linewidth=0.9, ax=ax,
    )
    ax.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    ax.tick_params(axis="x", rotation=28)
    ax.set_xlabel("Income Category")
    ax.set_ylabel("Credit Limit")
    ax.set_title("Credit Limit by Income Category")
    style_axes(ax, grid_axis="y")

    # (b) Revolving Balance histogram (huge zero spike in attrited customers!)
    ax = axes[1]
    sns.histplot(
        data=df, x="Total_Revolving_Bal", hue="Attrition_Flag",
        hue_order=ATTR_ORDER, palette=PALETTE_ATTR, stat="percent",
        common_norm=False, bins=26, alpha=0.5, edgecolor="white", ax=ax,
    )
    zero_ch = (df.loc[df["Churn"] == 1, "Total_Revolving_Bal"] == 0).mean() * 100
    zero_ex = (df.loc[df["Churn"] == 0, "Total_Revolving_Bal"] == 0).mean() * 100
    ax.annotate(f"$0 Balance:\nAttrited: {zero_ch:.1f}%\nExisting: {zero_ex:.1f}%",
                xy=(60, zero_ch * 0.9), xytext=(600, 42),
                arrowprops=dict(arrowstyle="->", color=COL_NAVY, lw=1.2),
                fontsize=8.8, fontweight="bold", color=COL_NAVY,
                bbox=dict(boxstyle="round,pad=0.35", fc="#FEE2E2", ec=COL_CHURN))
    ax.xaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    ax.set_xlabel("Total Revolving Balance")
    ax.set_ylabel("Within-Group Share (%)")
    ax.set_title("Revolving Balance (Zero-Balance Churn Spike)")
    style_axes(ax, grid_axis="y")

    # (c) ECDF of Avg_Utilization_Ratio
    ax = axes[2]
    sns.ecdfplot(
        data=df, x="Avg_Utilization_Ratio", hue="Attrition_Flag",
        hue_order=ATTR_ORDER, palette=PALETTE_ATTR, linewidth=2.6, ax=ax,
    )
    ax.axhline(0.5, color=COL_SLATE, linestyle=":", linewidth=1.1)
    ax.text(0.72, 0.52, "Median (50%)", fontsize=8.5, color=COL_SLATE)
    ax.set_xlabel("Average Card Utilization Ratio")
    ax.set_ylabel("Cumulative Proportion of Customers")
    ax.set_title("Utilization Ratio ECDF (Existing vs Attrited)")
    style_axes(ax, grid_axis="both")

    fig.suptitle("Credit Limit, Revolving Balance & Utilization Analysis  [Seaborn + Matplotlib]",
                 fontsize=15, fontweight="bold", color=COL_NAVY, y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    save_fig(fig, "11_credit_utilization_deep_dive.png")


# ---------------------------------------------------------------------------
# 12. Executive One-Page Summary Infographic Dashboard
# ---------------------------------------------------------------------------
def plot_12_executive_dashboard(df):
    fig = plt.figure(figsize=(17.5, 10.6))
    gs = gridspec.GridSpec(3, 4, height_ratios=[0.95, 2.0, 2.0],
                           hspace=0.46, wspace=0.58)

    churn_rate = df["Churn"].mean() * 100
    avg_amt_ex = df.loc[df["Churn"] == 0, "Total_Trans_Amt"].mean()
    avg_amt_ch = df.loc[df["Churn"] == 1, "Total_Trans_Amt"].mean()
    avg_ct_ex = df.loc[df["Churn"] == 0, "Total_Trans_Ct"].mean()
    avg_ct_ch = df.loc[df["Churn"] == 1, "Total_Trans_Ct"].mean()
    c6_rate = df.loc[df["Contacts_Count_12_mon"] == 6, "Churn"].mean() * 100

    kpis = [
        ("TOTAL CUSTOMERS", f"{len(df):,}", "20 core features (no nulls)", COL_NAVY),
        ("OVERALL CHURN RATE", f"{churn_rate:.2f}%", f"{df['Churn'].sum():,} attrited customers", COL_CHURN),
        ("SPEND GAP (EX vs CH)", f"${avg_amt_ex - avg_amt_ch:,.0f}",
         f"${avg_amt_ex:,.0f} vs ${avg_amt_ch:,.0f} ({avg_ct_ex:.0f} vs {avg_ct_ch:.0f} tx)", COL_EXIST),
        ("6 CONTACTS IN 12 MO", f"{c6_rate:.0f}%", "54 of 54 customers churned", "#B91C1C"),
    ]
    for i, (label, big, sub, accent) in enumerate(kpis):
        ax = fig.add_subplot(gs[0, i])
        ax.set_facecolor("#FFFFFF")
        for spine in ax.spines.values():
            spine.set_edgecolor("#E2E8F0")
            spine.set_linewidth(1.1)
        ax.add_patch(plt.Rectangle((0, 0.88), 1, 0.12, transform=ax.transAxes,
                                   color=accent, clip_on=False))
        ax.text(0.5, 0.64, label, ha="center", va="center", fontsize=8.8,
                fontweight="bold", color=COL_SLATE, transform=ax.transAxes)
        ax.text(0.5, 0.37, big, ha="center", va="center", fontsize=22,
                fontweight="bold", color=accent, transform=ax.transAxes)
        ax.text(0.5, 0.14, sub, ha="center", va="center", fontsize=8.5,
                color="#475569", transform=ax.transAxes)
        ax.set_xticks([])
        ax.set_yticks([])

    # Row 2 Left: Scatter of Trans Ct vs Trans Amt
    ax_sc = fig.add_subplot(gs[1, :2])
    sns.scatterplot(
        data=df.sample(frac=1, random_state=42),
        x="Total_Trans_Ct", y="Total_Trans_Amt",
        hue="Attrition_Flag", hue_order=ATTR_ORDER,
        palette=PALETTE_ATTR, alpha=0.32, s=16, edgecolor="none", ax=ax_sc,
    )
    ax_sc.yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
    ax_sc.set_title("1. Low Activity Strongly Signals Churn")
    ax_sc.set_xlabel("Total Transaction Count")
    ax_sc.set_ylabel("Total Transaction Amount")
    style_axes(ax_sc, grid_axis="both")
    ax_sc.legend(title="", loc="upper left", markerscale=1.8, fontsize=8.5)

    # Row 2 Right: Contacts churn bar
    ax_ct = fig.add_subplot(gs[1, 2:])
    cg = df.groupby("Contacts_Count_12_mon")["Churn"].mean() * 100
    bar_c = [COL_CHURN if v >= 30 else (COL_AMBER if v >= 15 else COL_EXIST) for v in cg.values]
    bars = ax_ct.bar(cg.index, cg.values, color=bar_c, edgecolor="white", width=0.65)
    for b, v in zip(bars, cg.values):
        ax_ct.text(b.get_x() + b.get_width() / 2, v + 2.2, f"{v:.1f}%",
                   ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=COL_NAVY)
    ax_ct.set_ylim(0, 114)
    ax_ct.set_xticks(cg.index)
    ax_ct.set_xlabel("Contacts with Bank (Last 12 Months)")
    ax_ct.set_ylabel("Churn Rate (%)")
    ax_ct.set_title("2. Escalating Support Contacts Drive Attrition")
    style_axes(ax_ct, grid_axis="y")

    # Row 3 Left: Products held vs churn
    ax_pr = fig.add_subplot(gs[2, :2])
    pg = df.groupby("Total_Relationship_Count")["Churn"].mean() * 100
    ax_pr.plot(pg.index, pg.values, color=COL_NAVY, marker="o", linewidth=2.8, markersize=9)
    ax_pr.fill_between(pg.index, pg.values, color=COL_EXIST, alpha=0.15)
    for xi, yi in zip(pg.index, pg.values):
        ax_pr.text(xi, yi + 1.3, f"{yi:.1f}%", ha="center", va="bottom",
                   fontsize=9, fontweight="bold", color=COL_NAVY)
    ax_pr.set_ylim(0, 34)
    ax_pr.set_xticks(pg.index)
    ax_pr.set_xlabel("Total Relationship Count (Products Held)")
    ax_pr.set_ylabel("Churn Rate (%)")
    ax_pr.set_title("3. Deeper Product Engagement Cuts Churn in Half")
    style_axes(ax_pr, grid_axis="y")

    # Row 3 Right: Top numeric correlations with Churn
    ax_cr = fig.add_subplot(gs[2, 2:])
    num_cols = [c for c in df.select_dtypes("number").columns if c != "Churn"]
    cc = df[num_cols].corrwith(df["Churn"]).sort_values()
    top_cc = pd.concat([cc.head(5), cc.tail(3)])
    short_map = {
        "Total_Trans_Ct": "Trans Count",
        "Total_Ct_Chng_Q4_Q1": "Ct Chng Q4/Q1",
        "Total_Revolving_Bal": "Revolving Bal",
        "Avg_Utilization_Ratio": "Utilization Ratio",
        "Total_Trans_Amt": "Trans Amount",
        "Dependent_count": "Dependents",
        "Months_Inactive_12_mon": "Months Inactive",
        "Contacts_Count_12_mon": "Contacts (12 mo)",
    }
    labels = [short_map.get(c, c) for c in top_cc.index]
    cc_colors = [COL_CHURN if v > 0 else COL_EXIST for v in top_cc.values]
    ax_cr.barh(labels, top_cc.values, color=cc_colors, height=0.65)
    ax_cr.axvline(0, color=COL_NAVY, linewidth=1)
    for i, v in enumerate(top_cc.values):
        off = 0.012 if v >= 0 else -0.012
        ha = "left" if v >= 0 else "right"
        ax_cr.text(v + off, i, f"{v:+.2f}", va="center", ha=ha, fontsize=8.5, fontweight="bold")
    ax_cr.set_xlim(-0.46, 0.30)
    ax_cr.set_xlabel("Pearson Correlation with Churn")
    ax_cr.set_title("4. Strongest Linear Correlations with Churn")
    style_axes(ax_cr, grid_axis="x")

    fig.suptitle("BankChurners.csv — Executive Customer Attrition Dashboard",
                 fontsize=17, fontweight="bold", color=COL_NAVY, y=0.97)
    fig.text(0.5, 0.01, "Source: BankChurners.csv (n=10,127) | CLIENTNUM & Naive_Bayes_* columns excluded | "
                        "Built with Matplotlib & Seaborn",
             ha="center", fontsize=8.8, color=COL_SLATE)
    save_fig(fig, "12_summary_dashboard_matplotlib.png")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    df = load_data()
    print(f"Loaded BankChurners.csv: {df.shape[0]:,} rows × {df.shape[1]} analysis columns")
    plot_01_demographics_matplotlib(df)
    plot_02_numerical_distributions_seaborn(df)
    plot_03_churn_risk_drivers(df)
    plot_04_categorical_churn_heatmaps(df)
    plot_05_transaction_behavior_seaborn(df)
    plot_06_correlation_heatmap_seaborn(df)
    plot_07a_clustermap(df)
    plot_07b_scipy_effect_sizes(df)
    plot_08_sklearn_pca_and_importance(df)
    plot_09_pandas_multivariate(df)
    plot_10_wordcloud_profiles(df)
    plot_11_credit_utilization_deep_dive(df)
    plot_12_executive_dashboard(df)
    print(f"\nAll visualizations saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
