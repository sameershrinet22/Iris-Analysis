"""
analysis.py
-----------
Descriptive statistics and EDA functions for the Iris dataset.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def load_data(filepath="data/iris.csv"):
    """Load the Iris dataset from CSV."""
    df = pd.read_csv(filepath)
    # rename columns to be cleaner
    df.columns = ["sepal_length", "sepal_width", "petal_length", "petal_width", "species"]
    return df


def basic_info(df):
    """Print basic dataset information."""
    print("=" * 50)
    print("DATASET OVERVIEW")
    print("=" * 50)
    print(f"Shape       : {df.shape[0]} rows × {df.shape[1]} columns")
    print(f"Species     : {df['species'].unique().tolist()}")
    print(f"Class counts:\n{df['species'].value_counts()}")
    print(f"\nMissing values: {df.isnull().sum().sum()}")
    print("\nFirst 5 rows:")
    print(df.head())


def descriptive_stats(df):
    """Compute and display descriptive statistics per feature."""
    features = ["sepal_length", "sepal_width", "petal_length", "petal_width"]

    stats = pd.DataFrame(index=features)
    stats["count"]  = df[features].count()
    stats["mean"]   = df[features].mean().round(2)
    stats["std"]    = df[features].std().round(2)
    stats["min"]    = df[features].min()
    stats["25%"]    = df[features].quantile(0.25)
    stats["median"] = df[features].median()
    stats["75%"]    = df[features].quantile(0.75)
    stats["max"]    = df[features].max()

    print("\nDESCRIPTIVE STATISTICS")
    print(stats.to_string())
    return stats


def stats_by_species(df):
    """Mean of each feature grouped by species."""
    print("\nMEAN VALUES BY SPECIES")
    grouped = df.groupby("species").mean().round(2)
    print(grouped)
    return grouped


def plot_histograms(df):
    """Plot histograms for all four features."""
    features = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
    colors   = {"Iris-setosa": "#1D9E75", "Iris-versicolor": "#378ADD", "Iris-virginica": "#EF9F27"}

    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    fig.suptitle("Feature Distributions by Species", fontsize=14, fontweight="bold")

    for ax, feat in zip(axes.flatten(), features):
        for species, grp in df.groupby("species"):
            ax.hist(grp[feat], bins=15, alpha=0.65,
                    label=species, color=colors[species], edgecolor="white")
        ax.set_title(feat.replace("_", " ").title())
        ax.set_xlabel("cm")
        ax.set_ylabel("Count")
        ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig("images/histogram.png", dpi=120, bbox_inches="tight")
    plt.show()
    print("Saved → images/histogram.png")


def plot_scatter(df):
    """Scatter plot: sepal length vs petal length, coloured by species."""
    colors = {"Iris-setosa": "#1D9E75", "Iris-versicolor": "#378ADD", "Iris-virginica": "#EF9F27"}

    plt.figure(figsize=(8, 5))
    for species, grp in df.groupby("species"):
        plt.scatter(grp["sepal_length"], grp["petal_length"],
                    label=species, alpha=0.75, color=colors[species], s=45)

    plt.title("Sepal Length vs Petal Length", fontsize=13)
    plt.xlabel("Sepal Length (cm)")
    plt.ylabel("Petal Length (cm)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("images/scatter_plot.png", dpi=120, bbox_inches="tight")
    plt.show()
    print("Saved → images/scatter_plot.png")


def plot_feature_averages(df):
    """Grouped bar chart of mean feature values per species."""
    grouped = df.groupby("species").mean()
    ax = grouped.T.plot(
        kind="bar",
        figsize=(9, 5),
        color=["#1D9E75", "#378ADD", "#EF9F27"],
        edgecolor="white",
        alpha=0.85,
    )
    ax.set_title("Mean Feature Values per Species", fontsize=13)
    ax.set_xlabel("Feature")
    ax.set_ylabel("Mean (cm)")
    ax.set_xticklabels(
        [c.replace("_", " ").title() for c in grouped.columns],
        rotation=30, ha="right"
    )
    ax.legend(title="Species")
    plt.tight_layout()
    plt.savefig("images/feature_averages.png", dpi=120, bbox_inches="tight")
    plt.show()
    print("Saved → images/feature_averages.png")


def correlation_matrix(df):
    """Print correlation matrix for the four numeric features."""
    features = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
    corr = df[features].corr().round(2)
    print("\nCORRELATION MATRIX")
    print(corr)
    return corr


if __name__ == "__main__":
    df = load_data()
    basic_info(df)
    descriptive_stats(df)
    stats_by_species(df)
    correlation_matrix(df)
    plot_histograms(df)
    plot_scatter(df)
    plot_feature_averages(df)
