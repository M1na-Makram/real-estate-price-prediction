"""Exploratory Data Analysis (EDA) script for Ames Housing dataset."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import ALL_FEATURES, CURRENCY, FIGURES_DIR, REPORTS_DIR, TARGET_COL
from src.data_prep import load_raw_dataset

sns.set_theme(style="whitegrid", context="notebook")


def run_eda() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_raw_dataset()
    n_rows, n_cols = df.shape
    dup_count = int(df.duplicated().sum())

    # Full-dataset missingness
    na_counts = df.isna().sum()
    na_df = (
        pd.DataFrame({
            "Column": na_counts.index,
            "Missing_Count": na_counts.values,
            "Missing_Pct": (na_counts.values / n_rows * 100).round(2),
        })
        .query("Missing_Count > 0")
        .sort_values("Missing_Count", ascending=False)
    )

    # Selected-feature missingness
    sel_na = df[ALL_FEATURES + [TARGET_COL]].isna().sum()
    sel_na_total = int(sel_na.sum())

    # Target summary
    price = df[TARGET_COL]
    price_stats = {
        "Count": int(price.count()),
        "Mean (USD)": f"${price.mean():,.0f}",
        "Median (USD)": f"${price.median():,.0f}",
        "Std Dev (USD)": f"${price.std():,.0f}",
        "Min (USD)": f"${price.min():,.0f}",
        "25th Pct (USD)": f"${price.quantile(0.25):,.0f}",
        "75th Pct (USD)": f"${price.quantile(0.75):,.0f}",
        "Max (USD)": f"${price.max():,.0f}",
        "Skewness": f"{price.skew():.2f}",
    }

    # Outliers: GrLivArea > 4000 & SalePrice < 300000
    outliers = df[(df["GrLivArea"] > 4000) & (df[TARGET_COL] < 300000)][
        ["Id", "Neighborhood", "BldgType", "GrLivArea", "OverallQual", "SalePrice"]
    ]

    # Neighborhood coverage
    nb_stats = (
        df.groupby("Neighborhood")[TARGET_COL]
        .agg(Count="count", Median_Price="median", Mean_Price="mean")
        .sort_values("Median_Price", ascending=False)
    )

    # Property type coverage
    bldg_stats = (
        df.groupby("BldgType")[TARGET_COL]
        .agg(Count="count", Median_Price="median", Mean_Price="mean")
        .sort_values("Count", ascending=False)
    )

    # Year sold coverage
    yr_stats = (
        df.groupby("YrSold")[TARGET_COL]
        .agg(Count="count", Median_Price="median", Mean_Price="mean")
        .sort_index()
    )

    # 1. Price distribution figure
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.histplot(price, bins=35, kde=True, ax=axes[0], color="#2563eb")
    axes[0].set_title("SalePrice Distribution (USD)")
    axes[0].set_xlabel("SalePrice (USD)")
    sns.histplot(np.log1p(price), bins=35, kde=True, ax=axes[1], color="#0d9488")
    axes[1].set_title("Log(1 + SalePrice) Distribution")
    axes[1].set_xlabel("log(1 + SalePrice)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_price_distribution.png", dpi=150)
    plt.close(fig)

    # 2. Living area vs price (showing outliers)
    fig, ax = plt.subplots(figsize=(8, 5))
    is_outlier = (df["GrLivArea"] > 4000) & (df[TARGET_COL] < 300000)
    ax.scatter(
        df.loc[~is_outlier, "GrLivArea"],
        df.loc[~is_outlier, TARGET_COL],
        alpha=0.55,
        s=24,
        color="#2563eb",
        label="Normal sales",
    )
    ax.scatter(
        df.loc[is_outlier, "GrLivArea"],
        df.loc[is_outlier, TARGET_COL],
        color="#dc2626",
        s=70,
        marker="X",
        label="Partial-sale outliers (>4,000 sq ft, <$300k)",
    )
    ax.set_title("Above-Grade Living Area (sq ft) vs. SalePrice (USD)")
    ax.set_xlabel("GrLivArea (sq ft)")
    ax.set_ylabel("SalePrice (USD)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_area_vs_price.png", dpi=150)
    plt.close(fig)

    # 3. Neighborhood coverage & median price
    fig, ax = plt.subplots(figsize=(10, 7))
    nb_sorted = nb_stats.sort_values("Median_Price", ascending=True)
    bars = ax.barh(nb_sorted.index, nb_sorted["Median_Price"], color="#1d4ed8", alpha=0.85)
    for bar, cnt in zip(bars, nb_sorted["Count"]):
        ax.text(
            bar.get_width() + 4000,
            bar.get_y() + bar.get_height() / 2,
            f"n={cnt}",
            va="center",
            fontsize=8,
        )
    ax.set_title("Median SalePrice (USD) and Sample Count by Neighborhood")
    ax.set_xlabel("Median SalePrice (USD)")
    ax.set_xlim(0, nb_sorted["Median_Price"].max() * 1.15)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_neighborhood_coverage.png", dpi=150)
    plt.close(fig)

    # 4. BldgType & YrSold breakdown
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.boxplot(data=df, x="BldgType", y=TARGET_COL, ax=axes[0], color="#60a5fa")
    axes[0].set_title("SalePrice by Property Type (BldgType)")
    axes[0].set_ylabel("SalePrice (USD)")
    sns.barplot(
        x=yr_stats.index.astype(str),
        y=yr_stats["Median_Price"],
        ax=axes[1],
        color="#14b8a6",
    )
    axes[1].set_title("Median SalePrice by Year Sold (2006-2010)")
    axes[1].set_ylabel("Median SalePrice (USD)")
    axes[1].set_xlabel("YrSold")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_bldgtype_and_year.png", dpi=150)
    plt.close(fig)

    # Build Markdown EDA report
    lines = [
        "# Exploratory Data Analysis (EDA) Report",
        "",
        "## 1. Dataset Overview",
        f"- **Dataset**: Ames Housing (`house_prices` on OpenML / Dean De Cock, 2011)",
        f"- **Shape**: {n_rows:,} rows × {n_cols} columns",
        f"- **Target**: `{TARGET_COL}` in **{CURRENCY}**",
        "- **Area Units**: Square feet (`sq ft`)",
        f"- **Exact Duplicate Rows**: {dup_count}",
        f"- **Missing Values in Selected 15 Model Features**: {sel_na_total} missing cells",
        "",
        "## 2. Target Price (`SalePrice`) Summary",
        "| Statistic | Value |",
        "| --- | --- |",
    ]
    for k, v in price_stats.items():
        lines.append(f"| {k} | {v} |")

    lines.extend([
        "",
        "![SalePrice Distribution](figures/eda_price_distribution.png)",
        "",
        "## 3. Missing Values in Full Raw Dataset (81 Columns)",
        f"{len(na_df)} columns in the raw 81-column dataset contain missing values (mostly indicating 'No Pool', 'No Alley', 'No Fence', 'No Garage', or 'No Basement' rather than true random missingness):",
        "",
        "| Column | Missing Count | Missing % |",
        "| --- | ---: | ---: |",
    ])
    for _, r in na_df.iterrows():
        lines.append(f"| `{r['Column']}` | {int(r['Missing_Count'])} | {r['Missing_Pct']:.2f}% |")

    lines.extend([
        "",
        "For the 15 structured features used in our prediction pipeline, missingness is 0 in the historical dataset, and `SimpleImputer` (median for numeric, most frequent for categorical) is still included in the pipeline to handle partial/missing inputs safely in production.",
        "",
        "## 4. Outliers & Data Quality",
        "Following the dataset author's guidance, extreme living-area anomalies (`GrLivArea > 4,000 sq ft` and `SalePrice < $300,000`) represent unusual partial sales:",
        "",
        "| Id | Neighborhood | BldgType | GrLivArea (sq ft) | OverallQual | SalePrice (USD) |",
        "| ---: | --- | --- | ---: | ---: | ---: |",
    ])
    for _, r in outliers.iterrows():
        lines.append(
            f"| {int(r['Id'])} | {r['Neighborhood']} | {r['BldgType']} | "
            f"{int(r['GrLivArea']):,} | {int(r['OverallQual'])} | ${int(r['SalePrice']):,} |"
        )
    lines.extend([
        "",
        "To avoid test-set cherry-picking, these anomalies are removed **only from the training split** during model fitting.",
        "",
        "![Living Area vs SalePrice](figures/eda_area_vs_price.png)",
        "",
        "## 5. Location (`Neighborhood`) Coverage",
        f"All {len(nb_stats)} Ames neighborhoods are covered, with sample sizes ranging from {int(nb_stats['Count'].min())} (`{nb_stats['Count'].idxmin()}`) to {int(nb_stats['Count'].max())} (`{nb_stats['Count'].idxmax()}`). Low-count neighborhoods (e.g., `Blueste` n=2, `NPkVill` n=9) exhibit higher variance, which motivates Bayesian smoothing for training-only neighborhood statistics.",
        "",
        "| Neighborhood | Count | Median Price (USD) | Mean Price (USD) |",
        "| --- | ---: | ---: | ---: |",
    ])
    for nb, r in nb_stats.iterrows():
        lines.append(f"| `{nb}` | {int(r['Count'])} | ${r['Median_Price']:,.0f} | ${r['Mean_Price']:,.0f} |")

    lines.extend([
        "",
        "![Neighborhood Coverage](figures/eda_neighborhood_coverage.png)",
        "",
        "## 6. Property Type (`BldgType`) & Market Time (`YrSold`) Coverage",
        "| BldgType | Count | Median Price (USD) | Mean Price (USD) |",
        "| --- | ---: | ---: | ---: |",
    ])
    for bt, r in bldg_stats.iterrows():
        lines.append(f"| `{bt}` | {int(r['Count'])} | ${r['Median_Price']:,.0f} | ${r['Mean_Price']:,.0f} |")

    lines.extend([
        "",
        "| YrSold | Count | Median Price (USD) | Mean Price (USD) |",
        "| ---: | ---: | ---: | ---: |",
    ])
    for yr, r in yr_stats.iterrows():
        lines.append(f"| {int(yr)} | {int(r['Count'])} | ${r['Median_Price']:,.0f} | ${r['Mean_Price']:,.0f} |")

    lines.extend([
        "",
        "![Property Type and Sale Year](figures/eda_bldgtype_and_year.png)",
        "",
    ])

    out_path = REPORTS_DIR / "eda_report.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"EDA report written to {out_path} with 4 figures in {FIGURES_DIR}")


if __name__ == "__main__":
    run_eda()
