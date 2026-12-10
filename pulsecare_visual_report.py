"""
PulseCare Health Systems - Visual Health Report (Lesson 7 Individual Assignment)
AIM 401 - Python Programming for Data Science

Pipeline
    1. Load and validate the 60,000-record patient monitoring dataset.
    2. Box plot of Systolic Blood Pressure by Predicted Disease, with the
       outliers beyond the whiskers identified (1.5 x IQR rule) and highlighted.
    3. Scatter plot of Systolic vs Diastolic pressure coloured by Blood Pressure Alert.
    4. Grouped bar plot of mean Heart Rate by Predicted Disease and Heart Rate Alert.

Usage:  python pulsecare_visual_report.py
        (keep Synthetic_patient-HealthCare-Monitoring_dataset.csv in the same folder)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # draw to files; the notebook shows charts inline
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# ---------------------------------------------------------------------------
# Configuration: column names exactly as they appear in the dataset
# ---------------------------------------------------------------------------
CSV_PATH = "Synthetic_patient-HealthCare-Monitoring_dataset.csv"
FIG_DIR = Path("figures")
COL_DISEASE = "Predicted Disease"
COL_SYS = "Systolic Blood Pressure (mmHg)"
COL_DIA = "Diastolic Blood Pressure (mmHg)"
COL_HR = "Heart Rate (bpm)"
COL_BP_ALERT = "Blood Pressure Alert"
COL_HR_ALERT = "Heart Rate Alert"
WHISKER_FACTOR = 1.5                       # standard Tukey whisker length (x IQR)

# Consistent, colour-blind-friendly colours for the two alert flags
ALERT_COLORS = {"NORMAL": "#0072B2", "ABNORMAL": "#D55E00"}


# ---------------------------------------------------------------------------
# Loading and validation
# ---------------------------------------------------------------------------
def load_data(path=CSV_PATH):
    """Read the CSV file and stop early if a required column is missing."""
    df = pd.read_csv(path)
    needed = [COL_DISEASE, COL_SYS, COL_DIA, COL_HR, COL_BP_ALERT, COL_HR_ALERT]
    absent = [c for c in needed if c not in df.columns]
    if absent:
        raise KeyError(f"Missing columns {absent}. Columns found: {list(df.columns)}")
    return df


def set_style():
    """One shared look for every chart."""
    sns.set_theme(style="whitegrid", context="notebook")


def save(fig, name):
    """Save a figure to the figures folder (created on first use)."""
    FIG_DIR.mkdir(exist_ok=True)
    fig.savefig(FIG_DIR / name, dpi=200, bbox_inches="tight")


# ---------------------------------------------------------------------------
# Outlier detection (Tukey rule: beyond Q1 - 1.5*IQR or Q3 + 1.5*IQR)
# ---------------------------------------------------------------------------
def find_outliers(df, value_col=COL_SYS, group_col=COL_DISEASE, k=WHISKER_FACTOR):
    """Return the rows lying outside the box-plot whiskers of their own group."""
    q1 = df.groupby(group_col)[value_col].transform(lambda s: s.quantile(0.25))
    q3 = df.groupby(group_col)[value_col].transform(lambda s: s.quantile(0.75))
    iqr = q3 - q1
    mask = (df[value_col] < q1 - k * iqr) | (df[value_col] > q3 + k * iqr)
    return df[mask]


def outlier_summary(df):
    """Per-disease table: records, whisker limits, and outlier counts."""
    rows = []
    for disease, grp in df.groupby(COL_DISEASE):
        q1, q3 = grp[COL_SYS].quantile([0.25, 0.75])
        iqr = q3 - q1
        low, high = q1 - WHISKER_FACTOR * iqr, q3 + WHISKER_FACTOR * iqr
        n_low = int((grp[COL_SYS] < low).sum())
        n_high = int((grp[COL_SYS] > high).sum())
        rows.append({"Disease": disease, "Records": len(grp),
                     "Median": grp[COL_SYS].median(), "Q1": q1, "Q3": q3,
                     "Lower whisker limit": low, "Upper whisker limit": high,
                     "Outliers": n_low + n_high,
                     "Outliers (%)": round(100 * (n_low + n_high) / len(grp), 2)})
    return pd.DataFrame(rows).set_index("Disease").round(1)


# ---------------------------------------------------------------------------
# Chart 1: box plot with highlighted outliers
# ---------------------------------------------------------------------------
def plot_box(df):
    """sns.boxplot of systolic pressure per disease; outliers drawn in red."""
    order = df.groupby(COL_DISEASE)[COL_SYS].median().sort_values().index
    outliers = find_outliers(df)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    sns.boxplot(data=df, x=COL_DISEASE, y=COL_SYS, order=order, hue=COL_DISEASE,
                palette="Blues", legend=False, whis=WHISKER_FACTOR,
                showfliers=False, ax=ax)                    # fliers redrawn below
    # Highlight every point beyond the whiskers in a contrasting colour
    ax.scatter(outliers[COL_DISEASE].map({d: i for i, d in enumerate(order)}),
               outliers[COL_SYS], color="#D55E00", edgecolor="black",
               linewidth=0.4, s=34, zorder=5, label=f"Outliers (n = {len(outliers):,})")
    ax.axhline(140, color="grey", linestyle="--", linewidth=1, label="140 mmHg reference")
    ax.set_title("Systolic Blood Pressure by Predicted Disease", fontsize=13, weight="bold")
    ax.set_xlabel("Predicted Disease")
    ax.set_ylabel(COL_SYS)
    ax.set_ylim(85, 215)                                   # headroom so the legend never covers data
    ax.legend(loc="upper left", ncol=2)
    save(fig, "fig_box_systolic_by_disease.png")
    return fig


# ---------------------------------------------------------------------------
# Chart 2: scatter plot encoded by Blood Pressure Alert
# ---------------------------------------------------------------------------
def plot_scatter(df):
    """Systolic vs diastolic pressure, hue = Blood Pressure Alert."""
    fig, ax = plt.subplots(figsize=(9, 5.5))
    sns.scatterplot(data=df, x=COL_SYS, y=COL_DIA, hue=COL_BP_ALERT,
                    hue_order=["NORMAL", "ABNORMAL"], palette=ALERT_COLORS,
                    alpha=0.35, s=14, edgecolor=None, ax=ax)
    ax.set_title("Systolic vs Diastolic Blood Pressure by Alert Status",
                 fontsize=13, weight="bold")
    ax.legend(title=COL_BP_ALERT, markerscale=2.5, loc="lower right", framealpha=0.95)
    save(fig, "fig_scatter_bp_alert.png")
    return fig


# ---------------------------------------------------------------------------
# Chart 3: grouped bar plot
# ---------------------------------------------------------------------------
def alert_means(df):
    """Mean heart rate and record count for each disease and heart-rate alert."""
    return (df.groupby([COL_DISEASE, COL_HR_ALERT])[COL_HR]
              .agg(Mean="mean", Patients="count").round(2))


def plot_bar(df):
    """sns.barplot of mean heart rate by disease, hue = Heart Rate Alert."""
    order = df.groupby(COL_DISEASE)[COL_HR].mean().sort_values().index
    fig, ax = plt.subplots(figsize=(9, 5.5))
    sns.barplot(data=df, x=COL_DISEASE, y=COL_HR, hue=COL_HR_ALERT, order=order,
                hue_order=["NORMAL", "ABNORMAL"], palette=ALERT_COLORS,
                errorbar=None, ax=ax)
    for container in ax.containers:                      # print the mean on each bar
        ax.bar_label(container, fmt="%.1f", padding=2, fontsize=9)
    ax.set_title("Average Heart Rate by Predicted Disease and Heart Rate Alert",
                 fontsize=13, weight="bold")
    ax.set_ylabel("Average " + COL_HR)
    ax.set_ylim(0, 140)
    ax.legend(title=COL_HR_ALERT, loc="upper left")
    save(fig, "fig_bar_hr_by_alert.png")
    return fig


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    set_style()
    df = load_data()
    print(f"Loaded {df.shape[0]:,} rows x {df.shape[1]} columns")

    print("\nSystolic outlier summary (1.5 x IQR whiskers):")
    print(outlier_summary(df).to_string())
    plot_box(df)

    plot_scatter(df)

    print("\nMean heart rate by disease and Heart Rate Alert:")
    print(alert_means(df).to_string())
    plot_bar(df)
    print(f"\nCharts saved in: {FIG_DIR.resolve()}")


if __name__ == "__main__":
    main()
