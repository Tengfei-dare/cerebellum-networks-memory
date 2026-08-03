#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Longitudinal analysis of recognition memory task performance.

Workflow:
  1. Load subject data and extract those with follow-up (>=2 sessions).
  2. For each subject, compute baseline (T1, first session) and endpoint
     (T2, last session) values and their differences.
  3. Build a summary table with paired t-tests for all behavioural metrics.
  4. Split subjects by change direction (maintainers vs. decliners) and
     produce per-group summary tables.
  5. Generate trajectory plots (T1 -> T2 per subject, colour-coded by
     change magnitude) and scatter plots (change vs. baseline / age).
"""

from pathlib import Path
import pandas as pd
import numpy as np
from scipy import stats

import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.ticker import MultipleLocator, MaxNLocator, FormatStrFormatter
import seaborn as sns


# ==========================================
# Configuration — edit these paths as needed
# ==========================================
INPUT_FILE = "subject_data_with_criterion_followup.xlsx"
OUT_DIR = Path("./output_longitudinal")

# ==========================================
# Metric definitions
# ==========================================
METRIC_DIRECTION = {
    "en_ACC": 1, "en_RT": -1,
    "recall_ACC": 1, "recall_RT": -1,
    "recall_ACC_New": 1, "recall_RT_New": -1,
    "recall_ACC_R": 1, "recall_RT_R": -1,
    "recall_dprime": 1, "recall_criterion": -1,
}
METRIC_LIST = list(METRIC_DIRECTION.keys())

METRIC_DISPLAY_NAMES = {
    "en_ACC": "Encoding Accuracy",
    "en_RT": "Encoding Reaction Time",
    "recall_ACC": "Retrieval Accuracy",
    "recall_RT": "Retrieval Reaction Time",
    "recall_ACC_New": "New Item Accuracy",
    "recall_RT_New": "New Item Reaction Time",
    "recall_ACC_R": "Old Item Accuracy",
    "recall_RT_R": "Old Item Reaction Time",
    "recall_dprime": "Dprime",
    "recall_criterion": "Criterion",
}

# Pairs used in the paired t-test summary table (label, T1_col, T2_col)
METRICS_PAIRS = [
    ("Encoding Acc", "en_ACC_T1", "en_ACC_T2"),
    ("Encoding RT", "en_RT_T1", "en_RT_T2"),
    ("Retrieval Old item Acc", "recall_ACC_R_T1", "recall_ACC_R_T2"),
    ("Retrieval New item Acc", "recall_ACC_New_T1", "recall_ACC_New_T2"),
    ("Retrieval Old item RT", "recall_RT_R_T1", "recall_RT_R_T2"),
    ("Retrieval New item RT", "recall_RT_New_T1", "recall_RT_New_T2"),
    ("Retrieval Overall Acc", "recall_ACC_T1", "recall_ACC_T2"),
    ("Retrieval Overall RT", "recall_RT_T1", "recall_RT_T2"),
    ("Retrieval Dprime", "recall_dprime_T1", "recall_dprime_T2"),
    ("Retrieval Criterion", "recall_criterion_T1", "recall_criterion_T2"),
]

# ==========================================
# Plot style
# ==========================================
CMAP_CHANGE = mpl.colors.LinearSegmentedColormap.from_list(
    "change_rb",
    ["#4da1d5", "#999999", "#ff5a5a"],  # blue -> gray -> red
    N=256,
)

COLOR_HIGH_PERF = "#008837"
COLOR_MOD_PERF = "#2166ac"
COLOR_LOW_PERF = "#e66101"
COLOR_BACKGROUND = "#54278f"


# ==========================================
# 1. Follow-up extraction
# ==========================================

def extract_followup_subjects(df, subject_col="subj_id", session_col="session_id"):
    """Filter the DataFrame to subjects who have at least two valid sessions.

    Sessions with non-numeric IDs (containing '_') or IDs >= 10 are excluded.

    Parameters
    ----------
    df : pd.DataFrame
        Full dataset with all sessions.
    subject_col : str
        Column identifying subjects.
    session_col : str
        Column identifying sessions (expected to be numeric or numeric-like).

    Returns
    -------
    pd.DataFrame
        Subset of rows belonging to subjects with >= 2 valid sessions,
        sorted by subject and session, with an added 'followup_id' column.
    """
    df = df.copy()

    # Keep only valid session IDs: no underscores, numeric, and < 10
    session_str = df[session_col].astype(str)
    mask = ~session_str.str.contains("_") & (pd.to_numeric(df[session_col], errors="coerce") < 10)
    df = df[mask]

    # Keep subjects appearing at least twice
    subject_counts = df[subject_col].value_counts()
    valid_subjects = subject_counts[subject_counts >= 2].index
    df = df[df[subject_col].isin(valid_subjects)].copy()

    # Sort and assign sequential follow-up ID per subject
    df.sort_values(by=[subject_col, session_col], inplace=True)
    df["followup_id"] = df.groupby(subject_col).cumcount() + 1

    print(f"Subjects with follow-up data: {df[subject_col].nunique()}")
    return df


# ==========================================
# 2. Change computation (T1 -> T2)
# ==========================================

def compute_longitudinal_changes(df, subject_col="subj_id"):
    """Compute baseline-to-endpoint changes for each subject.

    For each subject, the first session is T1 (baseline) and the last
    session is T2 (endpoint).  Differences are T2 - T1 for every metric
    in METRIC_LIST.

    Parameters
    ----------
    df : pd.DataFrame
        Follow-up data (output of ``extract_followup_subjects``).
    subject_col : str
        Column identifying subjects.

    Returns
    -------
    pd.DataFrame
        One row per subject, with columns:
        - subj_id, sess_id_1, sess_id_2
        - Age_Baseline, Gender, EDUTotal, Age_change
        - {metric}_T1, {metric}_T2, {metric}_diff for each metric
    """
    # Determine sort column
    sort_col = "followup_id" if "followup_id" in df.columns else "session_id"

    if sort_col in df.columns:
        df = df.sort_values(by=[subject_col, sort_col])
    else:
        df = df.sort_values(by=[subject_col])

    grouped = df.groupby(subject_col)
    rows = []

    for subj, group in grouped:
        if len(group) < 2:
            continue

        t1 = group.iloc[0]
        t2 = group.iloc[-1]

        sess_1 = t1.get("session_id", t1.get("followup_id", 1))
        sess_2 = t2.get("session_id", t2.get("followup_id", 2))

        if sess_1 == sess_2:
            continue

        row = {
            "subj_id": subj,
            "sess_id_1": sess_1,
            "sess_id_2": sess_2,
            "Age_Baseline": t1.get("Age", np.nan),
            "Gender": t1.get("Gender", np.nan),
            "EDUTotal": t1.get("EDUTotal", np.nan),
            "Age_change": t2.get("Age", 0) - t1.get("Age", 0),
        }

        for m in METRIC_LIST:
            if m in t1 and m in t2:
                v1 = pd.to_numeric(t1[m], errors="coerce")
                v2 = pd.to_numeric(t2[m], errors="coerce")
                row[f"{m}_T1"] = v1
                row[f"{m}_T2"] = v2
                row[f"{m}_diff"] = v2 - v1
            else:
                row[f"{m}_T1"] = np.nan
                row[f"{m}_T2"] = np.nan
                row[f"{m}_diff"] = np.nan

        rows.append(row)

    df_change = pd.DataFrame(rows)
    print(f"Change computed for {len(df_change)} subjects.")

    # Report which sessions served as T2
    if "sess_id_2" in df_change.columns:
        counts = df_change["sess_id_2"].value_counts().sort_index()
        print("T2 (endpoint) session distribution:")
        print(counts.to_string())

    return df_change


# ==========================================
# 3. Summary table with paired t-tests
# ==========================================

def build_summary_table(df_change, group_label=""):
    """Build a descriptive-statistics and paired-t-test summary table.

    Parameters
    ----------
    df_change : pd.DataFrame
        Output of ``compute_longitudinal_changes``.
    group_label : str
        Optional label printed for logging.

    Returns
    -------
    pd.DataFrame
        Columns: Variable, T1, T2, t, p.
    """
    n = len(df_change)

    age_t2 = df_change["Age_Baseline"] + df_change["Age_change"]
    female_count = (df_change["Gender"] == 2).sum()
    female_pct = female_count / n * 100 if n > 0 else 0

    results = []

    # --- Demographics ---
    results.append({"Variable": "n", "T1": str(n), "T2": str(n), "t": "-", "p": "-"})

    t_age, p_age = stats.ttest_rel(df_change["Age_Baseline"], age_t2, nan_policy="omit")
    results.append({
        "Variable": "Age, years",
        "T1": f"{df_change['Age_Baseline'].mean():.1f} ({df_change['Age_Baseline'].std():.1f})",
        "T2": f"{age_t2.mean():.1f} ({age_t2.std():.1f})",
        "t": f"{t_age:.3f}",
        "p": "<0.001" if p_age < 0.001 else f"{p_age:.3f}",
    })

    results.append({
        "Variable": "Female, n (%)",
        "T1": f"{female_count} ({female_pct:.1f})",
        "T2": "-", "t": "-", "p": "-",
    })

    results.append({
        "Variable": "Education, years",
        "T1": f"{df_change['EDUTotal'].mean():.1f} ({df_change['EDUTotal'].std():.1f})",
        "T2": "-", "t": "-", "p": "-",
    })

    # --- Task metrics ---
    for label, col_t1, col_t2 in METRICS_PAIRS:
        if col_t1 not in df_change.columns or col_t2 not in df_change.columns:
            continue
        valid = df_change.dropna(subset=[col_t1, col_t2])
        if len(valid) < 2:
            continue

        m1, s1 = valid[col_t1].mean(), valid[col_t1].std()
        m2, s2 = valid[col_t2].mean(), valid[col_t2].std()
        t_stat, p_val = stats.ttest_rel(valid[col_t1], valid[col_t2])

        if "RT" in label:
            t1_str = f"{m1:.0f} ({s1:.0f})"
            t2_str = f"{m2:.0f} ({s2:.0f})"
        else:
            t1_str = f"{m1:.2f} ({s1:.2f})"
            t2_str = f"{m2:.2f} ({s2:.2f})"

        results.append({
            "Variable": label,
            "T1": t1_str, "T2": t2_str,
            "t": f"{t_stat:.3f}",
            "p": "<0.001" if p_val < 0.001 else f"{p_val:.3f}",
        })

    summary = pd.DataFrame(results)
    if group_label:
        print(f"[{group_label}] n={n}, table built.")
    return summary


# ==========================================
# 4. Change-direction grouping
# ==========================================

def split_by_change_direction(df_change):
    """Split subjects into maintainers and decliners based on retrieval accuracy change.

    Maintainers: recall_ACC_T2 - recall_ACC_T1 >= 0
    Decliners:  recall_ACC_T2 - recall_ACC_T1 < 0

    Parameters
    ----------
    df_change : pd.DataFrame
        Output of ``compute_longitudinal_changes``.

    Returns
    -------
    df_maintainers, df_decliners : tuple of pd.DataFrame
    """
    df = df_change.copy()
    df["_retrieval_acc_change"] = df["recall_ACC_T2"] - df["recall_ACC_T1"]

    maintainers = df[df["_retrieval_acc_change"] >= 0].copy()
    decliners = df[df["_retrieval_acc_change"] < 0].copy()

    print(f"Maintainers (recall ACC change >= 0): {len(maintainers)}")
    print(f"Decliners  (recall ACC change < 0):  {len(decliners)}")

    maintainers.drop(columns=["_retrieval_acc_change"], inplace=True, errors="ignore")
    decliners.drop(columns=["_retrieval_acc_change"], inplace=True, errors="ignore")

    return maintainers, decliners


# ==========================================
# 5. Plotting — trajectory
# ==========================================

def plot_trajectories(df_change, output_dir):
    """Generate trajectory plots: each subject as a line from T1 to T2,
    colour-coded by the magnitude of change.

    Parameters
    ----------
    df_change : pd.DataFrame
        Output of ``compute_longitudinal_changes``.
    output_dir : Path
        Directory to save the plots.
    """
    plot_metrics = {
        "Encoding Acc": ("en_ACC_T1", "en_ACC_T2"),
        "Encoding RT": ("en_RT_T1", "en_RT_T2"),
        "Retrieval Acc": ("recall_ACC_T1", "recall_ACC_T2"),
        "New Item Acc": ("recall_ACC_New_T1", "recall_ACC_New_T2"),
        "Old Item Acc": ("recall_ACC_R_T1", "recall_ACC_R_T2"),
        "Retrieval RT": ("recall_RT_T1", "recall_RT_T2"),
        "New Item RT": ("recall_RT_New_T1", "recall_RT_New_T2"),
        "Old Item RT": ("recall_RT_R_T1", "recall_RT_R_T2"),
        "Dprime": ("recall_dprime_T1", "recall_dprime_T2"),
        "Criterion": ("recall_criterion_T1", "recall_criterion_T2"),
    }

    for title_label, (col_t1, col_t2) in plot_metrics.items():
        if col_t1 not in df_change.columns or col_t2 not in df_change.columns:
            continue

        plot_df = df_change.dropna(subset=[col_t1, col_t2, "Age_Baseline", "Age_change"]).copy()
        if plot_df.empty:
            continue

        plot_df["Change"] = plot_df[col_t2] - plot_df[col_t1]
        is_rt = "RT" in title_label
        is_acc = "Acc" in title_label or "Criterion" in title_label
        is_dprime = "Dprime" in title_label

        # Colorbar normalisation
        if is_rt:
            norm = mpl.colors.TwoSlopeNorm(vmin=-500, vcenter=0, vmax=500)
        elif is_acc:
            norm = mpl.colors.TwoSlopeNorm(vmin=-0.3, vcenter=0, vmax=0.3)
        elif is_dprime:
            norm = mpl.colors.TwoSlopeNorm(vmin=-1.5, vcenter=0, vmax=1.5)
        else:
            vmin, vmax = plot_df["Change"].min(), plot_df["Change"].max()
            if np.isclose(vmin, vmax):
                norm = mpl.colors.Normalize(vmin=vmin - 1e-6, vmax=vmax + 1e-6)
            elif vmin < 0 < vmax:
                norm = mpl.colors.TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax)
            else:
                norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)

        fig, ax = plt.subplots(figsize=(2.8, 2))

        for _, row in plot_df.iterrows():
            x_vals = [row["Age_Baseline"], row["Age_Baseline"] + row["Age_change"]]
            y_vals = [row[col_t1], row[col_t2]]
            ax.plot(x_vals, y_vals, marker="o", color=CMAP_CHANGE(norm(row["Change"])),
                    alpha=0.7, linewidth=1.5, markersize=3)

        ax.set_xlabel("Age (Years)")
        ax.set_ylabel(title_label)
        ax.set_xticks(range(50, 81, 10))
        ax.xaxis.set_major_locator(MultipleLocator(10))

        if is_rt:
            ax.set_ylim(500, 2650)
            ax.set_yticks([500, 1500, 2500])
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.0f"))
        else:
            ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))

        sm = mpl.cm.ScalarMappable(norm=norm, cmap=CMAP_CHANGE)
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, fraction=0.05, pad=0.03)
        cbar.ax.tick_params(labelsize=10)
        if is_rt:
            cbar.set_ticks([-500, 0, 500])
            cbar.ax.yaxis.set_major_formatter(FormatStrFormatter("%.0f"))

        sns.despine(ax=ax)
        plt.tight_layout()

        safe_name = title_label.replace(" ", "_")
        fig_path = output_dir / f"Trajectory_Age_{safe_name}_continuous.png"
        fig_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(fig_path, dpi=300)
        plt.close()

    print("Trajectory plots saved.")


# ==========================================
# 6. Plotting — histogram of changes
# ==========================================

def plot_change_histograms(df_change, output_dir):
    """Plot a histogram of change scores for each metric.

    Parameters
    ----------
    df_change : pd.DataFrame
        Output of ``compute_longitudinal_changes``.
    output_dir : Path
        Directory to save the plots.
    """
    for metric in METRIC_LIST:
        col_diff = f"{metric}_diff"
        col_base = f"{metric}_T1"

        if col_diff not in df_change.columns:
            continue

        df_clean = df_change.dropna(subset=[col_diff, col_base, "Age_Baseline"])
        if df_clean.empty:
            continue

        fig, ax = plt.subplots(figsize=(5, 4))
        sns.histplot(df_clean[col_diff], kde=True, color=COLOR_BACKGROUND,
                     bins=8, shrink=0.8, ax=ax)
        ax.set_xlabel(METRIC_DISPLAY_NAMES.get(metric, metric))
        ax.set_ylabel("Number")
        sns.despine()
        plt.tight_layout()

        safe_name = metric.replace("/", "_")
        plt.savefig(output_dir / f"histplot_change_{safe_name}.png", dpi=300)
        plt.close()

        # Print summary
        diffs = df_clean[col_diff]
        direction = METRIC_DIRECTION.get(metric, 1)

        if direction == 1:
            good_mask = diffs > 0
            bad_mask = diffs < 0
            label_good = "Improved (Increased)"
            label_bad = "Declined (Decreased)"
        else:
            good_mask = diffs < 0
            bad_mask = diffs > 0
            label_good = "Improved (Decreased)"
            label_bad = "Declined (Increased)"

        n_good = good_mask.sum()
        n_bad = bad_mask.sum()
        mean_good = diffs[good_mask].abs().mean() if n_good else 0
        mean_bad = diffs[bad_mask].abs().mean() if n_bad else 0

        print(f"\n--- {metric} ---")
        print(f"  N={len(diffs)}, Mean change={diffs.mean():.2f}, "
              f"Range=[{diffs.min():.2f}, {diffs.max():.2f}]")
        print(f"  {label_good}: N={n_good}, Mean |change|={mean_good:.2f}")
        print(f"  {label_bad}: N={n_bad}, Mean |change|={mean_bad:.2f}")

    print("Change histograms saved.")


# ==========================================
# 7. Plotting — scatter + regression
# ==========================================

def plot_scatter_regression(df_change, output_dir):
    """Plot change vs. baseline performance and change vs. age with
    regression lines (significant = red solid, n.s. = grey dashed).

    Parameters
    ----------
    df_change : pd.DataFrame
        Output of ``compute_longitudinal_changes``.
    output_dir : Path
        Directory to save the plots.
    """
    for metric in METRIC_LIST:
        col_diff = f"{metric}_diff"
        col_base = f"{metric}_T1"

        if col_diff not in df_change.columns:
            continue

        df_clean = df_change.dropna(subset=[col_diff, col_base, "Age_Baseline"])
        if df_clean.empty:
            continue

        fig, axes = plt.subplots(1, 2, figsize=(7, 3))
        x_vars = [("Baseline Performance", col_base), ("Age", "Age_Baseline")]

        for i, (x_label, x_col) in enumerate(x_vars):
            ax = axes[i]
            x = df_clean[x_col]
            y = df_clean[col_diff]

            r, p = stats.pearsonr(x, y) if len(x) > 1 else (0, 1)
            sns.scatterplot(x=x, y=y, ax=ax, alpha=0.7, color="k")

            if p < 0.05:
                sns.regplot(x=x, y=y, ax=ax, scatter=False, color="#c44e52", ci=95)
                ax.text(0.95, 0.95, f"R = {r:.2f}\np = {p:.3f} *",
                        transform=ax.transAxes, fontsize=12, color="#c44e52",
                        verticalalignment="top", horizontalalignment="right",
                        fontweight="bold")
            else:
                sns.regplot(x=x, y=y, ax=ax, scatter=False, color="gray",
                            ci=None, line_kws={"linestyle": "--"})
                ax.text(0.95, 0.95, f"R = {r:.2f}\np = {p:.2f} (ns)",
                        transform=ax.transAxes, fontsize=10, color="gray",
                        verticalalignment="top", horizontalalignment="right")

            ax.set_xlabel(x_label if x_label == "Age" else f"{metric} (Baseline)")
            ax.set_ylabel(f"Change in {metric}")

        sns.despine()
        plt.tight_layout()

        safe_name = metric.replace("/", "_")
        fig_path = output_dir / f"scatter_reg_{safe_name}.png"
        plt.savefig(fig_path, dpi=300)
        plt.close()

    print("Scatter + regression plots saved.")


# ==========================================
# Main pipeline
# ==========================================

if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # --- Setup plot style ---
    sns.set_theme(style="white", palette="pastel", font="Arial", font_scale=2)
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 12,
        "axes.labelsize": 12,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
        "figure.dpi": 300,
        "axes.linewidth": 1.0,
        "lines.linewidth": 2.0,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.1,
    })

    # --- 1. Load data ---
    input_path = Path(INPUT_FILE)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    df = pd.read_excel(input_path)
    print(f"Data loaded: {df.shape}")

    # --- 2. Extract follow-up subjects ---
    df_follow = extract_followup_subjects(df)
    df_follow.to_excel(OUT_DIR / "followup_extracted.xlsx", index=False)

    # --- 3. Compute longitudinal changes ---
    df_change = compute_longitudinal_changes(df_follow)

    # Save raw change table
    cols_save = [
        "subj_id", "sess_id_1", "sess_id_2",
        "Gender", "EDUTotal", "Age_Baseline", "Age_change",
    ] + [f"{m}_diff" for m in METRIC_LIST] \
      + [f"{m}_T1" for m in METRIC_LIST] \
      + [f"{m}_T2" for m in METRIC_LIST]
    cols_save = [c for c in cols_save if c in df_change.columns]
    df_change[cols_save].to_excel(OUT_DIR / "change_scores.xlsx", index=False)
    print("Change scores saved.")

    # --- 4. Overall summary table ---
    summary_all = build_summary_table(df_change, group_label="Overall")
    summary_all.to_excel(OUT_DIR / "summary_paired_ttest.xlsx", index=False)
    print("Overall summary table saved.")

    # --- 5. Split by change direction ---
    df_maint, df_decl = split_by_change_direction(df_change)

    summary_maint = build_summary_table(df_maint, group_label="Maintainers")
    summary_maint.to_excel(OUT_DIR / "summary_maintainers.xlsx", index=False)

    summary_decl = build_summary_table(df_decl, group_label="Decliners")
    summary_decl.to_excel(OUT_DIR / "summary_decliners.xlsx", index=False)

    # --- 6. Plots ---
    plot_trajectories(df_change, OUT_DIR / "trajectories")
    plot_change_histograms(df_change, OUT_DIR / "histograms")
    plot_scatter_regression(df_change, OUT_DIR / "scatter_regression")

    print("\n" + "=" * 50)
    print("Longitudinal analysis complete.")
    print(f"Outputs saved to: {OUT_DIR.resolve()}")
    print("=" * 50)
