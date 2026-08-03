#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Post-hoc screening for DTW permutation results.

Process each existing result table in results_3_dFC_dtw_permutation_test one by one:

1. Based on the dtw_median_observed distribution over the 400 ROIs / connections
   within each result table, use a two-sided normal-approximation threshold
   p < 0.05, i.e. mean +/- 1.96 * std, to find parcels / connections that are
   significantly high or low in the distribution.

2. Among those parcels / connections, further keep the ones whose raw
   permutation test p value is significant: p_perm_upper < 0.05

3. Save:
   - DTW median distribution plot, annotated with the two-sided p<0.05 thresholds
   - Final result table with entries satisfying both distribution p<0.05 and
     permutation p<0.05, named as the original result table name + "_sig.csv"
"""

from pathlib import Path
import os
import re
import json
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
from scipy.stats import norm

# ============================================================
# working directory
# ============================================================
if Path.cwd().parent.name == "code_py":
    os.chdir(Path.cwd().parent)


# ============================================================
# parameters
# ============================================================
RESULT_DIR = Path("results_5_dFC_dtw_permutation_test")

OUT_DIR = RESULT_DIR / "posthoc_distribution_p005_and_perm_p005"
FIG_DIR = OUT_DIR / "figures"
SIG_DIR = OUT_DIR / "sig_tables"

FIG_DIR.mkdir(parents=True, exist_ok=True)
SIG_DIR.mkdir(parents=True, exist_ok=True)

DTW_COL_CANDIDATES = [
    "dtw_median_observed",
    "dtw_median",
]

PERM_P_COL_CANDIDATES = [
    "p_perm_upper",
    "p_perm",
    "perm_p",
]

P_DIST_ALPHA = 0.05
P_PERM_ALPHA = 0.05

# Two-sided p < 0.05 corresponds to z = 1.95996
Z_TWOSIDED = norm.ppf(1 - P_DIST_ALPHA / 2)


# ============================================================
# optional atlas labels
# ============================================================
brain_atlas_name = "schaefer_2018_400Parcels_17Networks"
atlas_label_fpath = (
    Path(f"../DATA_time_series_{brain_atlas_name}")
    / "ROIs_plot"
    / f"{brain_atlas_name}_atlas_labels.txt"
)

atlas_labels = None
if atlas_label_fpath.exists():
    atlas_labels = pd.read_csv(atlas_label_fpath, sep="\t", header=None)
    atlas_labels.columns = ["atlas_region_name"]
    print(f"Loaded atlas labels: {atlas_label_fpath}")
else:
    print(f"Atlas label file not found, skip labels: {atlas_label_fpath}")


# ============================================================
# functions
# ============================================================
def find_existing_col(df, candidates, file_path):
    for col in candidates:
        if col in df.columns:
            return col
    raise ValueError(
        f"Cannot find any of columns {candidates} in file:\n{file_path}\n"
        f"Existing columns:\n{list(df.columns)}"
    )


def safe_sheet_name(name):
    """
    Excel sheet name safe helper, currently not used but kept for compatibility.
    """
    name = re.sub(r"[\[\]\:\*\?\/\\]", "_", name)
    return name[:31]


def add_atlas_region_name(df):
    """
    Add Schaefer 400 parcel names based on connection_index.

    In the original computation code connection_index = np.arange(1, n_features + 1),
    so here connection_index - 1 is used as the row index into atlas_labels.
    """
    if atlas_labels is None:
        return df

    if "connection_index" not in df.columns:
        return df

    df = df.copy()

    def _get_name(idx):
        try:
            i = int(idx) - 1
            if 0 <= i < len(atlas_labels):
                return atlas_labels.iloc[i]["atlas_region_name"]
            return np.nan
        except Exception:
            return np.nan

    df["atlas_region_name"] = df["connection_index"].apply(_get_name)
    return df


def plot_distribution(
    df,
    dtw_col,
    mean_val,
    std_val,
    upper_thr,
    lower_thr,
    out_png,
    title="",
):
    """
    Plot the DTW median distribution and annotate the two-sided p<0.05 thresholds.
    """

    COLOR_HIST_BARS = "#3E3E3EFF"
    COLOR_KDE_LINE = "#000000FF"
    COLOR_UPPER = "#B2182B"
    COLOR_LOWER = "#2166AC"

    with plt.style.context("default"):
        mpl.rcParams.update(
            {
                "font.family": "sans-serif",
                "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                "font.size": 11,
                "axes.linewidth": 1.0,
                "xtick.major.width": 1.0,
                "ytick.major.width": 1.0,
            }
        )

        plt.figure(figsize=(4.2, 3.0))

        sns.histplot(
            data=df,
            x=dtw_col,
            bins=12,
            kde=True,
            color=COLOR_HIST_BARS,
            edgecolor="white",
            linewidth=0.5,
            line_kws={
                "color": COLOR_KDE_LINE,
                "linewidth": 1.5,
            },
        )

        plt.axvline(
            lower_thr,
            color=COLOR_LOWER,
            linestyle="--",
            linewidth=2,
            label=f"lower p<{P_DIST_ALPHA}, z=-{Z_TWOSIDED:.2f}",
        )

        plt.axvline(
            upper_thr,
            color=COLOR_UPPER,
            linestyle="--",
            linewidth=2,
            label=f"upper p<{P_DIST_ALPHA}, z=+{Z_TWOSIDED:.2f}",
        )

        plt.axvline(
            mean_val,
            color=COLOR_KDE_LINE,
            linestyle="-",
            linewidth=1,
            alpha=0.8,
            label="mean",
        )

        plt.xlabel("DTW median observed")
        plt.ylabel("Count")
        plt.title(title)

        sns.despine(top=True, right=True)
        plt.legend(frameon=False, fontsize=7, loc="best")
        plt.tight_layout()

        out_png.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(out_png, dpi=300, bbox_inches="tight")
        plt.close()


def process_one_csv(csv_path):
    print(f"\nProcessing: {csv_path}")

    df = pd.read_csv(csv_path)

    if df.empty:
        print("Empty file, skip.")
        return None

    dtw_col = find_existing_col(df, DTW_COL_CANDIDATES, csv_path)
    perm_p_col = find_existing_col(df, PERM_P_COL_CANDIDATES, csv_path)

    # Drop missing values for distribution stats, but keep the original df index for filtering
    valid_mask = df[dtw_col].notna()
    df_valid = df.loc[valid_mask].copy()

    if len(df_valid) < 2:
        print("Too few valid DTW values, skip.")
        return None

    # ------------------------------------------------------------
    # 1. Two-sided screening based on the DTW median distribution over 400 parcels / connections
    # ------------------------------------------------------------
    mean_val = df_valid[dtw_col].mean()
    std_val = df_valid[dtw_col].std(ddof=1)

    if std_val == 0 or np.isnan(std_val):
        print("DTW std is zero or NaN, skip.")
        return None

    upper_thr = mean_val + Z_TWOSIDED * std_val
    lower_thr = mean_val - Z_TWOSIDED * std_val

    df = df.copy()
    df["dtw_distribution_mean"] = mean_val
    df["dtw_distribution_sd"] = std_val
    df["dtw_distribution_z"] = (df[dtw_col] - mean_val) / std_val
    df["dtw_distribution_p_two_sided"] = 2 * (
        1 - norm.cdf(np.abs(df["dtw_distribution_z"]))
    )

    df["dtw_distribution_sig_p005"] = df["dtw_distribution_p_two_sided"] < P_DIST_ALPHA

    df["dtw_distribution_sig_direction"] = "none"
    df.loc[df[dtw_col] > upper_thr, "dtw_distribution_sig_direction"] = "high"
    df.loc[df[dtw_col] < lower_thr, "dtw_distribution_sig_direction"] = "low"

    # ------------------------------------------------------------
    # 2. Filter by raw permutation test p value, no FDR
    # ------------------------------------------------------------
    df["perm_raw_sig_p005"] = df[perm_p_col] < P_PERM_ALPHA

    # ------------------------------------------------------------
    # 3. Keep entries satisfying both conditions
    # ------------------------------------------------------------
    df_sig = df[(df["dtw_distribution_sig_p005"]) & (df["perm_raw_sig_p005"])].copy()

    df_sig = add_atlas_region_name(df_sig)

    # Keep all original columns while moving key columns to the front
    key_cols = [
        "window_size",
        "step_size",
        "cereb_ic",
        "stage",
        "contrast",
        "group_1",
        "group_2",
        "n_group_1",
        "n_group_2",
        "n_perm",
        "connection_index",
        "atlas_region_name",
        dtw_col,
        "dtw_distribution_mean",
        "dtw_distribution_sd",
        "dtw_distribution_z",
        "dtw_distribution_p_two_sided",
        "dtw_distribution_sig_direction",
        perm_p_col,
        "perm_raw_sig_p005",
        "dtw_distribution_sig_p005",
    ]

    key_cols = [c for c in key_cols if c in df_sig.columns]
    other_cols = [c for c in df_sig.columns if c not in key_cols]
    df_sig = df_sig[key_cols + other_cols]

    # Sort by DTW distribution p value and permutation p value
    if not df_sig.empty:
        df_sig = df_sig.sort_values(
            by=["dtw_distribution_p_two_sided", perm_p_col],
            ascending=True,
        ).reset_index(drop=True)

    # ------------------------------------------------------------
    # Save distribution plot
    # ------------------------------------------------------------
    fig_name = csv_path.stem + "_dtw_distribution_p005.png"
    fig_path = FIG_DIR / fig_name

    title = csv_path.stem.replace("dtw_permutation_", "")
    plot_distribution(
        df=df_valid,
        dtw_col=dtw_col,
        mean_val=mean_val,
        std_val=std_val,
        upper_thr=upper_thr,
        lower_thr=lower_thr,
        out_png=fig_path,
        title=title,
    )

    # ------------------------------------------------------------
    # Save significant result table
    # Original result table name with _sig appended
    # ------------------------------------------------------------
    sig_name = csv_path.stem + "_sig.csv"
    sig_path = SIG_DIR / sig_name
    df_sig.to_csv(sig_path, index=False, encoding="utf-8-sig")

    print(f"DTW column          : {dtw_col}")
    print(f"Permutation p column: {perm_p_col}")
    print(f"Mean +/- SD         : {mean_val:.6f} +/- {std_val:.6f}")
    print(f"Two-sided z cutoff  : +/-{Z_TWOSIDED:.4f}")
    print(f"Lower threshold     : {lower_thr:.6f}")
    print(f"Upper threshold     : {upper_thr:.6f}")
    print(f"Distribution sig n  : {int(df['dtw_distribution_sig_p005'].sum())}")
    print(f"Permutation sig n   : {int(df['perm_raw_sig_p005'].sum())}")
    print(f"Final both sig n     : {len(df_sig)}")
    print(f"Saved figure        : {fig_path}")
    print(f"Saved sig table     : {sig_path}")

    return {
        "file": str(csv_path),
        "dtw_col": dtw_col,
        "perm_p_col": perm_p_col,
        "n_total": len(df),
        "n_valid": len(df_valid),
        "mean": mean_val,
        "sd": std_val,
        "z_twosided": Z_TWOSIDED,
        "lower_threshold": lower_thr,
        "upper_threshold": upper_thr,
        "n_distribution_sig_p005": int(df["dtw_distribution_sig_p005"].sum()),
        "n_perm_raw_sig_p005": int(df["perm_raw_sig_p005"].sum()),
        "n_final_both_sig": len(df_sig),
        "fig_path": str(fig_path),
        "sig_table_path": str(sig_path),
    }


# ============================================================
# main
# ============================================================
if not RESULT_DIR.exists():
    raise FileNotFoundError(f"Result directory not found: {RESULT_DIR}")

csv_files = sorted(
    [f for f in RESULT_DIR.glob("*.csv") if not f.name.endswith("_sig.csv")]
)

print(f"Found {len(csv_files)} csv files in {RESULT_DIR}")

summary_list = []

for csv_path in csv_files:
    try:
        item = process_one_csv(csv_path)
        if item is not None:
            summary_list.append(item)
    except Exception as e:
        print(f"[ERROR] Failed to process {csv_path}")
        print(e)


# ============================================================
# save summary
# ============================================================
summary_df = pd.DataFrame(summary_list)
summary_csv = OUT_DIR / "posthoc_sig_summary.csv"
summary_df.to_csv(summary_csv, index=False, encoding="utf-8-sig")

config = {
    "result_dir": str(RESULT_DIR),
    "out_dir": str(OUT_DIR),
    "fig_dir": str(FIG_DIR),
    "sig_dir": str(SIG_DIR),
    "dtw_column_candidates": DTW_COL_CANDIDATES,
    "permutation_p_column_candidates": PERM_P_COL_CANDIDATES,
    "distribution_test": "two-sided normal approximation across 400 parcel/connection DTW medians",
    "distribution_alpha": P_DIST_ALPHA,
    "distribution_z_cutoff": float(Z_TWOSIDED),
    "distribution_threshold": "mean +/- z_cutoff * sd",
    "permutation_test_filter": f"raw permutation p < {P_PERM_ALPHA}, no FDR",
    "final_filter": (
        f"dtw_distribution_p_two_sided < {P_DIST_ALPHA} "
        f"and raw permutation p < {P_PERM_ALPHA}"
    ),
    "atlas_label_file": str(atlas_label_fpath),
    "atlas_label_loaded": atlas_labels is not None,
}

config_json = OUT_DIR / "posthoc_sig_config.json"
with open(config_json, "w", encoding="utf-8") as f:
    json.dump(config, f, ensure_ascii=False, indent=2)

print("\nAll done.")
print(f"Summary saved: {summary_csv}")
print(f"Config saved : {config_json}")
