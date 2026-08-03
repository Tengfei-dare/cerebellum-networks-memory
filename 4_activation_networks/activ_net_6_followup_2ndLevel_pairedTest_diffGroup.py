#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Script: Grouped Longitudinal Paired Activation Change Analysis
Purpose:
    1. Read subject behavioral/covariate Excel file.
    2. Split subjects by recall_ACC_diff:
        - maintain group: recall_ACC_diff >= 0
        - decrease group: recall_ACC_diff < 0
    3. For each group, read baseline and follow-up 1st-level activation CSVs.
    4. Compute activation change: Follow-up - Baseline.
    5. For each group and task condition, test whether activation change is
       significantly different from zero, adjusted for:
        Gender, Age_Baseline, EDUTotal
    6. Save Z/T/P/mean/SD/N tables.
    7. Plot heatmaps with * marking p < 0.05.
    8. Save each group's results into separate folders with group and N labels.
"""

import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as stats

import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

# ==============================================================================
# 1. Configuration
# ==============================================================================

# ---------------- Input behavioral file ----------------
folder_psy = Path("../psydata_batteries/")
fname_in = (
    "final_subj_EM_all_1212_complete_info_update20251016_merged_preproc_paired_py_"
    "Old50_dataNum913_with_criterion_followup_SubjNum78_change_maxdiff.xlsx"
)

# ---------------- DictLearn / activation settings ----------------
mask_region = "Cerebellum_statMap"
N_images_DL = 914
n_comp = 50
spars_alpha = 55
random_state = 42
n_epochs = 50
n_batches = 20

DL_folder = Path(
    f"../DATA_DictLearn_model_fitted_{mask_region}_"
    f"epoch{n_epochs}_batch{n_batches}_seed{random_state}/"
)

DictLearn_obj_name = f"DictLearn_comp{n_comp}_spars{spars_alpha}_numImg{N_images_DL}"

suffix = DL_folder.name.split("DictLearn_model_")[-1]

IMG_FOLDER_IN = Path(f"../DATA_activ_voxel_1stLevel_{DictLearn_obj_name}_{suffix}/")
IMG_FOLDER_OUT = Path(f"../DATA_activ_voxel_2ndLevel_{DictLearn_obj_name}_{suffix}/")

out_endfix = fname_in.split("_preproc_paired_py_")[-1].replace(".xlsx", "")

OUT_ROOT = IMG_FOLDER_OUT / f"con_2nd_{out_endfix}_recallACC_grouped_paired_change"
OUT_ROOT.mkdir(parents=True, exist_ok=True)

# ---------------- Analysis parameters ----------------
GROUP_VAR = "recall_ACC_diff"
ALPHA = 0.05
MIN_N_PER_CONTRAST = 10

COVAR_LIST = ["Gender", "Age_Baseline", "EDUTotal"]

ALL_IC_KEYS = [f"IC_{i + 1}" for i in range(n_comp)]

# Edit here to highlight only a few ICs; the all-IC heatmap is also saved.
TARGET_IC_KEYS = ["IC_26", "IC_37", "IC_15"]


# ==============================================================================
# 2. Task condition mapping
# ==============================================================================

condition_map = {
    "con_1_encoding-fix_encod": "Encoding",
    "con_2_recognition-fix_recog": "Retrieval",
    "con_1_Retrieval_Old-fix": "Old Item",
    "con_2_Retrieval_New-fix": "New Item",
    "con_3_Retrieval_Old-vs-New": "Old vs. New",
    # "con_3_HandMove_Left1-vs-Right4": "Hand presses",
}

condition_order = [
    "Encoding",
    "Retrieval",
    "Old Item",
    "New Item",
    "Old vs. New",
    # "Hand presses",
]

con_list = list(condition_map.keys())


def get_read_csv_suffix(contrast_name):
    if "encoding" in contrast_name or "recognition" in contrast_name:
        return "Encoding_Retrieval"
    elif "Retrieval_" in contrast_name:
        return "Old_New"
    elif "HandMove" in contrast_name:
        return "HandMove_Left1_Right4"
    else:
        return None


# ==============================================================================
# 3. Plot style
# ==============================================================================

COLOR_POS_ACTIV = "#ca0020"
COLOR_NEG_ACTIV = "#0571b0"
COLOR_WHITE = "#ffffff"

nature_divergent_cmap = LinearSegmentedColormap.from_list(
    "nature_div", [COLOR_NEG_ACTIV, COLOR_WHITE, COLOR_POS_ACTIV], N=256
)

plt.style.use("default")
mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 12,
        "axes.labelsize": 12,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "figure.dpi": 300,
        "savefig.bbox": "tight",
    }
)


# ==============================================================================
# 4. Optional IC rename map
# ==============================================================================

reorder_fpath = Path(
    f"./figures/combine_cereb_net_plots_reorder_"
    f"DictLearn_comp{n_comp}_spars{spars_alpha}_numImg{N_images_DL}_"
    f"fitted_Cerebellum_statMap_epoch{n_epochs}_batch{n_batches}_seed{random_state}.xlsx"
)

ic_rename_map = {}

if reorder_fpath.exists():
    map_df = pd.read_excel(reorder_fpath)
    if "raw" in map_df.columns and "new" in map_df.columns:
        for _, row in map_df.iterrows():
            if pd.isna(row["raw"]) or pd.isna(row["new"]):
                continue
            ic_rename_map[f"IC_{int(row['raw'])}"] = f"Net {int(row['new'])}"
    print(f"Loaded IC rename map: {reorder_fpath}")


# Network name override map (applied after the IC -> Net numbering map).
net_name_override = {
    "Net 2": "Monitoring",
    "Net 35": "Default-mode",
    "Net 46": "Evaluation",
}


# ==============================================================================
# 5. Utility functions
# ==============================================================================


def as_int_str(x):
    """Convert numeric subject/session ID to int string, e.g., 12.0 -> '12'."""
    return str(int(float(x)))


def center_scale_covariate(x):
    """Center and scale covariate. Return None if no variance."""
    x = np.asarray(x, dtype=float)
    if np.all(np.isnan(x)):
        return None
    sd = np.nanstd(x)
    if sd < 1e-12:
        return None
    return (x - np.nanmean(x)) / sd


def build_design_matrix(df_group):
    """
    Build design matrix:
        intercept + centered/scaled covariates

    Covariates with no variance within group are automatically dropped.
    If sample size is too small, falls back to intercept-only model.
    """
    n = len(df_group)

    design_cols = {"intercept": np.ones(n, dtype=float)}

    for cov in COVAR_LIST:
        if cov not in df_group.columns:
            continue

        cov_scaled = center_scale_covariate(df_group[cov].values)

        if cov_scaled is None:
            continue

        # Skip if still contains nan
        if np.isnan(cov_scaled).any():
            continue

        design_cols[cov] = cov_scaled

    X = pd.DataFrame(design_cols)

    # Ensure positive residual degree of freedom.
    # If too many covariates for small group, use intercept only.
    rank = np.linalg.matrix_rank(X.values)
    if n - rank <= 0:
        X = pd.DataFrame({"intercept": np.ones(n, dtype=float)})

    return X


def ols_intercept_test(Y, design_matrix):
    """
    Vectorized OLS test for intercept.

    Parameters
    ----------
    Y : ndarray, shape = n_subjects x n_features
        Activation change matrix.
    design_matrix : DataFrame
        Intercept + covariates.

    Returns
    -------
    DataFrame with columns:
        mean_change, sd_change, beta_intercept, t, z, p, df
    """
    Y = np.asarray(Y, dtype=float)
    X = np.asarray(design_matrix.values, dtype=float)

    n, k = Y.shape
    rank = np.linalg.matrix_rank(X)
    df_resid = n - rank

    if df_resid <= 0:
        raise ValueError(f"No residual degrees of freedom: N={n}, rank={rank}")

    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ Y

    fitted = X @ beta
    resid = Y - fitted

    sse = np.sum(resid**2, axis=0)
    mse = sse / df_resid

    se_intercept = np.sqrt(mse * XtX_inv[0, 0])

    t_vals = beta[0, :] / se_intercept

    p_vals = 2.0 * stats.t.sf(np.abs(t_vals), df=df_resid)

    # Convert two-sided p to signed Z
    p_clip = np.clip(p_vals, 1e-300, 1.0)
    z_vals = stats.norm.isf(p_clip / 2.0) * np.sign(t_vals)

    out = pd.DataFrame(
        {
            "mean_change": np.nanmean(Y, axis=0),
            "sd_change": np.nanstd(Y, axis=0, ddof=1),
            "beta_intercept": beta[0, :],
            "t": t_vals,
            "z": z_vals,
            "p": p_vals,
            "df": df_resid,
        },
        index=ALL_IC_KEYS,
    )

    return out


def fdr_bh(pvals):
    """
    Benjamini-Hochberg FDR correction.
    Accepts numpy array with nan.
    Returns q-values with same shape.
    """
    pvals = np.asarray(pvals, dtype=float)
    qvals = np.full_like(pvals, np.nan, dtype=float)

    mask = np.isfinite(pvals)
    p = pvals[mask]

    if len(p) == 0:
        return qvals

    order = np.argsort(p)
    ranked_p = p[order]
    n = len(ranked_p)

    ranked_q = ranked_p * n / np.arange(1, n + 1)
    ranked_q = np.minimum.accumulate(ranked_q[::-1])[::-1]
    ranked_q = np.clip(ranked_q, 0, 1)

    q = np.empty_like(ranked_q)
    q[order] = ranked_q

    qvals[mask] = q

    return qvals


# ==============================================================================
# 6. Load activation changes
# ==============================================================================


def load_contrast_diff_matrix(df_group, which_con, group_out_dir):
    """
    For one group and one contrast:
        read baseline and follow-up CSVs
        compute Follow-up - Baseline

    Returns
    -------
    Y : ndarray, shape n_valid_subjects x n_comp
    valid_df : DataFrame
        Subject rows with available activation data.
    missing_records : list of dict
    """
    read_csv_name = get_read_csv_suffix(which_con)
    if read_csv_name is None:
        return None, None, []

    which_con_name_clean = re.sub(r"con_\d_", "", which_con)

    diff_list = []
    valid_indices = []
    missing_records = []

    for idx, row in df_group.iterrows():
        try:
            subj_id = as_int_str(row["subj_id"])
            sess_1 = as_int_str(row["sess_id_1"])
            sess_2 = as_int_str(row["sess_id_2"])

            subj_folder = f"sub-{subj_id}"
            directory = IMG_FOLDER_IN / subj_folder

            pattern_s1 = f"{subj_folder}_*{sess_1}*_{read_csv_name}_z_map.csv"
            pattern_s2 = f"{subj_folder}_*{sess_2}*_{read_csv_name}_z_map.csv"

            fpaths_s1 = sorted(directory.glob(pattern_s1))
            fpaths_s2 = sorted(directory.glob(pattern_s2))

            if len(fpaths_s1) == 0 or len(fpaths_s2) == 0:
                missing_records.append(
                    {
                        "subj_id": subj_id,
                        "contrast": which_con,
                        "reason": "missing baseline or follow-up csv",
                        "pattern_s1": str(directory / pattern_s1),
                        "pattern_s2": str(directory / pattern_s2),
                    }
                )
                continue

            fpath_s1 = fpaths_s1[0]
            fpath_s2 = fpaths_s2[0]

            df_s1 = pd.read_csv(fpath_s1, index_col=0)
            df_s2 = pd.read_csv(fpath_s2, index_col=0)

            if which_con_name_clean not in df_s1.columns:
                missing_records.append(
                    {
                        "subj_id": subj_id,
                        "contrast": which_con,
                        "reason": f"column missing in baseline csv: {which_con_name_clean}",
                    }
                )
                continue

            if which_con_name_clean not in df_s2.columns:
                missing_records.append(
                    {
                        "subj_id": subj_id,
                        "contrast": which_con,
                        "reason": f"column missing in follow-up csv: {which_con_name_clean}",
                    }
                )
                continue

            vals_s1 = pd.to_numeric(df_s1[which_con_name_clean], errors="coerce").values
            vals_s2 = pd.to_numeric(df_s2[which_con_name_clean], errors="coerce").values

            if len(vals_s1) != n_comp or len(vals_s2) != n_comp:
                missing_records.append(
                    {
                        "subj_id": subj_id,
                        "contrast": which_con,
                        "reason": f"component number mismatch: "
                        f"baseline={len(vals_s1)}, follow-up={len(vals_s2)}",
                    }
                )
                continue

            diff_vals = vals_s2 - vals_s1

            if np.isnan(diff_vals).any():
                missing_records.append(
                    {
                        "subj_id": subj_id,
                        "contrast": which_con,
                        "reason": "nan in activation difference",
                    }
                )
                continue

            diff_list.append(diff_vals)
            valid_indices.append(idx)

        except Exception as e:
            missing_records.append(
                {
                    "subj_id": row.get("subj_id", "unknown"),
                    "contrast": which_con,
                    "reason": f"unexpected error: {repr(e)}",
                }
            )

    if len(diff_list) == 0:
        Y = None
        valid_df = None
    else:
        Y = np.vstack(diff_list)
        valid_df = df_group.loc[valid_indices].reset_index(drop=True)

    if len(missing_records) > 0:
        missing_df = pd.DataFrame(missing_records)
        missing_df.to_csv(
            group_out_dir / f"MissingLog_{which_con}.csv",
            index=False,
            encoding="utf-8-sig",
        )

    return Y, valid_df, missing_records


# ==============================================================================
# 7. Group-level analysis
# ==============================================================================


def analyze_one_group(df_group, group_name, group_rule_label):
    """
    Analyze one recall_ACC_diff group.
    """
    n_group = len(df_group)

    group_out_dir = OUT_ROOT / f"group-{group_name}_{group_rule_label}_N{n_group}"
    group_out_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 80)
    print(f"Group: {group_name}")
    print(f"Rule : {group_rule_label}")
    print(f"N    : {n_group}")
    print(f"Out  : {group_out_dir}")
    print("=" * 80)

    df_group.to_csv(
        group_out_dir / f"SubjectList_{group_name}_N{n_group}.csv",
        index=False,
        encoding="utf-8-sig",
    )

    results_z = []
    results_t = []
    results_p = []
    results_q = []
    results_mean = []
    results_sd = []
    results_n = []

    long_rows = []

    for which_con in con_list:
        print(f"\nProcessing contrast: {which_con} / {condition_map[which_con]}")

        Y, valid_df, _ = load_contrast_diff_matrix(
            df_group=df_group,
            which_con=which_con,
            group_out_dir=group_out_dir,
        )

        if Y is None:
            print("  No valid data. Skipped.")
            continue

        n_valid = Y.shape[0]
        print(f"  Valid subjects: {n_valid}")

        if n_valid < MIN_N_PER_CONTRAST:
            print(f"  N < {MIN_N_PER_CONTRAST}. Skipped.")
            continue

        design_matrix = build_design_matrix(valid_df)

        design_matrix.to_csv(
            group_out_dir / f"DesignMatrix_{which_con}_Nvalid{n_valid}.csv",
            index=False,
            encoding="utf-8-sig",
        )

        stat_df = ols_intercept_test(Y, design_matrix)

        stat_df["q_fdr_allIC_this_contrast"] = fdr_bh(stat_df["p"].values)
        stat_df["n_valid"] = n_valid
        stat_df["contrast"] = which_con
        stat_df["condition"] = condition_map[which_con]

        stat_df.to_csv(
            group_out_dir / f"Stats_{which_con}_{group_name}_Nvalid{n_valid}.csv",
            encoding="utf-8-sig",
        )

        s_z = stat_df["z"].copy()
        s_t = stat_df["t"].copy()
        s_p = stat_df["p"].copy()
        s_q = stat_df["q_fdr_allIC_this_contrast"].copy()
        s_mean = stat_df["mean_change"].copy()
        s_sd = stat_df["sd_change"].copy()
        s_n = pd.Series(n_valid, index=ALL_IC_KEYS)

        s_z.name = which_con
        s_t.name = which_con
        s_p.name = which_con
        s_q.name = which_con
        s_mean.name = which_con
        s_sd.name = which_con
        s_n.name = which_con

        results_z.append(s_z)
        results_t.append(s_t)
        results_p.append(s_p)
        results_q.append(s_q)
        results_mean.append(s_mean)
        results_sd.append(s_sd)
        results_n.append(s_n)

        sig_df = stat_df.loc[stat_df["p"] < ALPHA].copy()

        if len(sig_df) > 0:
            print(f"  Significant ICs, p < {ALPHA}: {len(sig_df)}")
            for ic, r in sig_df.iterrows():
                long_rows.append(
                    {
                        "group": group_name,
                        "group_rule": group_rule_label,
                        "group_N_total": n_group,
                        "contrast": which_con,
                        "condition": condition_map[which_con],
                        "IC": ic,
                        "IC_label": ic_rename_map.get(ic, ic),
                        "n_valid": n_valid,
                        "mean_change": r["mean_change"],
                        "sd_change": r["sd_change"],
                        "beta_intercept": r["beta_intercept"],
                        "t": r["t"],
                        "z": r["z"],
                        "p": r["p"],
                        "q_fdr_allIC_this_contrast": r["q_fdr_allIC_this_contrast"],
                        "df": r["df"],
                    }
                )
        else:
            print(f"  No significant ICs at p < {ALPHA}.")

    if len(results_z) == 0:
        print(f"\nNo valid contrasts for group {group_name}.")
        return None, None, group_out_dir

    df_z = pd.concat(results_z, axis=1)
    df_t = pd.concat(results_t, axis=1)
    df_p = pd.concat(results_p, axis=1)
    df_q = pd.concat(results_q, axis=1)
    df_mean = pd.concat(results_mean, axis=1)
    df_sd = pd.concat(results_sd, axis=1)
    df_n = pd.concat(results_n, axis=1)

    # Save wide tables
    prefix = f"{group_name}_N{n_group}"

    df_z.to_csv(
        group_out_dir / f"{prefix}_ActivationChange_Z.csv", encoding="utf-8-sig"
    )
    df_t.to_csv(
        group_out_dir / f"{prefix}_ActivationChange_T.csv", encoding="utf-8-sig"
    )
    df_p.to_csv(
        group_out_dir / f"{prefix}_ActivationChange_P.csv", encoding="utf-8-sig"
    )
    df_q.to_csv(
        group_out_dir / f"{prefix}_ActivationChange_Q_FDR_eachContrast.csv",
        encoding="utf-8-sig",
    )
    df_mean.to_csv(
        group_out_dir / f"{prefix}_ActivationChange_Mean.csv", encoding="utf-8-sig"
    )
    df_sd.to_csv(
        group_out_dir / f"{prefix}_ActivationChange_SD.csv", encoding="utf-8-sig"
    )
    df_n.to_csv(
        group_out_dir / f"{prefix}_ActivationChange_Nvalid.csv", encoding="utf-8-sig"
    )

    df_sig_binary = (df_p < ALPHA).astype(int)
    df_sig_binary.to_csv(
        group_out_dir / f"{prefix}_ActivationChange_Significant_p{ALPHA}.csv",
        encoding="utf-8-sig",
    )

    # Save significant long table
    if len(long_rows) > 0:
        df_sig_long = pd.DataFrame(long_rows)
    else:
        df_sig_long = pd.DataFrame(
            columns=[
                "group",
                "group_rule",
                "group_N_total",
                "contrast",
                "condition",
                "IC",
                "IC_label",
                "n_valid",
                "mean_change",
                "sd_change",
                "beta_intercept",
                "t",
                "z",
                "p",
                "q_fdr_allIC_this_contrast",
                "df",
            ]
        )

    df_sig_long.to_csv(
        group_out_dir / f"{prefix}_SignificantResults_LongTable_p{ALPHA}.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print(f"\nSaved group results to: {group_out_dir}")

    return df_z, df_p, group_out_dir


# ==============================================================================
# 8. Visualization
# ==============================================================================


def prepare_plot_tables(df_z, df_p, ic_list=None):
    """
    Rename task conditions, reorder columns, select ICs if needed.
    """
    df_z_plot = df_z.rename(columns=condition_map)
    df_p_plot = df_p.rename(columns=condition_map)

    valid_cols = [c for c in condition_order if c in df_z_plot.columns]
    df_z_plot = df_z_plot[valid_cols]
    df_p_plot = df_p_plot[valid_cols]

    if ic_list is not None:
        ic_list = [ic for ic in ic_list if ic in df_z_plot.index]
        df_z_plot = df_z_plot.loc[ic_list]
        df_p_plot = df_p_plot.loc[ic_list]

    if ic_rename_map:
        df_z_plot = df_z_plot.rename(index=ic_rename_map)
        df_p_plot = df_p_plot.rename(index=ic_rename_map)

    # Apply network name override.
    df_z_plot = df_z_plot.rename(index=net_name_override)
    df_p_plot = df_p_plot.rename(index=net_name_override)

    return df_z_plot, df_p_plot


def make_annotation(df_z_plot, df_p_plot):
    """
    Annotation text: Z-score with * if p < ALPHA.
    """
    annot = np.empty(df_z_plot.shape, dtype=object)

    for i in range(df_z_plot.shape[0]):
        for j in range(df_z_plot.shape[1]):
            z_val = df_z_plot.iloc[i, j]
            p_val = df_p_plot.iloc[i, j]

            if pd.isna(z_val):
                annot[i, j] = ""
            elif pd.notna(p_val) and p_val < ALPHA:
                annot[i, j] = f"{z_val:.2f}*"
            else:
                annot[i, j] = f"{z_val:.2f}"

    return annot


def plot_heatmap(
    df_z,
    df_p,
    group_name,
    group_rule_label,
    n_group,
    group_out_dir,
    ic_list=None,
    plot_name="AllICs",
):
    """
    Plot heatmap of Z-scores with * for p < ALPHA.
    """
    if df_z is None or df_p is None or df_z.empty:
        return

    df_z_plot, df_p_plot = prepare_plot_tables(df_z, df_p, ic_list=ic_list)

    if df_z_plot.empty:
        print(f"  Empty plot table for {plot_name}. Skipped.")
        return

    annot = make_annotation(df_z_plot, df_p_plot)

    # Build significance mask: non-significant cells get a white background.
    mask = np.zeros_like(df_z_plot.values, dtype=bool)
    for i in range(df_z_plot.shape[0]):
        for j in range(df_z_plot.shape[1]):
            p_val = df_p_plot.iloc[i, j]
            if not (pd.notna(p_val) and p_val < ALPHA):
                mask[i, j] = True

    n_rows, n_cols = df_z_plot.shape

    if plot_name == "TargetICs":
        fig_w = max(6, n_cols * 1.0)
        fig_h = max(3, n_rows * 0.7)
        square = True
    else:
        fig_w = max(7, n_cols * 1.0)
        fig_h = max(8, n_rows * 0.23)
        square = False

    plt.figure(figsize=(fig_w, fig_h))

    # Draw heatmap colors with the mask first (non-significant cells stay white).
    ax = sns.heatmap(
        df_z_plot,
        cmap=nature_divergent_cmap,
        center=0,
        vmin=-4,
        vmax=4,
        annot=False,
        fmt="",
        mask=mask,
        linewidths=0.5,
        linecolor="white",
        cbar_kws={
            "label": "Z-score",
            "fraction": 0.046,
            "pad": 0.04,
        },
        square=square,
    )

    # Overlay text on every cell (both significant and non-significant show values).
    for i in range(df_z_plot.shape[0]):
        for j in range(df_z_plot.shape[1]):
            text = annot[i, j]
            if text:
                ax.text(
                    j + 0.5,
                    i + 0.5,
                    text,
                    ha="center",
                    va="center",
                    fontsize=12,
                )

    ax.set_xticklabels(df_z_plot.columns, rotation=30, ha="right")
    ax.set_yticklabels(df_z_plot.index, rotation=0)

    ax.set_xlabel("Task conditions")

    # Set colorbar ticks.
    cbar = ax.collections[0].colorbar
    cbar.set_ticks([-3, 0, 3])
    cbar.set_ticklabels(["-3", "0", "3"])

    plt.tight_layout()

    save_png = group_out_dir / f"Heatmap_{plot_name}_{group_name}_N{n_group}.png"
    save_pdf = group_out_dir / f"Heatmap_{plot_name}_{group_name}_N{n_group}.pdf"

    plt.savefig(save_png, dpi=300)
    plt.savefig(save_pdf)
    plt.close()

    print(f"  Saved heatmap: {save_png}")


# ==============================================================================
# 9. Main
# ==============================================================================


def main():
    # --------------------------------------------------------------------------
    # Load subject information
    # --------------------------------------------------------------------------
    fpath = folder_psy / fname_in

    if not fpath.exists():
        raise FileNotFoundError(f"Cannot find input file: {fpath}")

    subj_info_pd = pd.read_excel(fpath)

    print(f"Input file: {fpath}")
    print(f"Original subjects: {len(subj_info_pd)}")

    # --------------------------------------------------------------------------
    # Basic cleaning
    # --------------------------------------------------------------------------
    needed_cols = [
        "subj_id",
        "sess_id_1",
        "sess_id_2",
        "Gender",
        "EDUTotal",
        "Age_Baseline",
        "recall_ACC_diff",
    ]

    missing_cols = [c for c in needed_cols if c not in subj_info_pd.columns]
    if len(missing_cols) > 0:
        raise ValueError(f"Missing required columns: {missing_cols}")

    # Gender coding: 1 -> 1, 2 -> -1
    subj_info_pd["Gender"] = pd.to_numeric(subj_info_pd["Gender"], errors="coerce")
    subj_info_pd["Gender"] = subj_info_pd["Gender"].replace({2: -1})

    # Numeric conversion
    for col in ["EDUTotal", "Age_Baseline", "recall_ACC_diff"]:
        subj_info_pd[col] = pd.to_numeric(subj_info_pd[col], errors="coerce")

    # Drop missing core variables
    drop_cols = ["subj_id", "sess_id_1", "sess_id_2", "recall_ACC_diff"] + COVAR_LIST
    nan_mask = subj_info_pd[drop_cols].isna().any(axis=1)

    if nan_mask.any():
        print(
            f"Dropping subjects with missing ID/session/group/covariate variables: {nan_mask.sum()}"
        )
        subj_info_pd = subj_info_pd.loc[~nan_mask].reset_index(drop=True)

    print(f"Subjects after cleaning: {len(subj_info_pd)}")

    # --------------------------------------------------------------------------
    # Split groups
    # --------------------------------------------------------------------------
    df_maintain = subj_info_pd.loc[subj_info_pd[GROUP_VAR] >= 0].reset_index(drop=True)
    df_decrease = subj_info_pd.loc[subj_info_pd[GROUP_VAR] < 0].reset_index(drop=True)

    print("\nGroup sizes based on recall_ACC_diff:")
    print(f"  maintain: recall_ACC_diff >= 0, N = {len(df_maintain)}")
    print(f"  decrease: recall_ACC_diff <  0, N = {len(df_decrease)}")

    group_summary = pd.DataFrame(
        {
            "group": ["maintain", "decrease"],
            "rule": ["recall_ACC_diff >= 0", "recall_ACC_diff < 0"],
            "N": [len(df_maintain), len(df_decrease)],
        }
    )
    group_summary.to_csv(
        OUT_ROOT / "GroupSummary_recallACC_diff.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------------------------
    # Analyze each group
    # --------------------------------------------------------------------------
    analyses = [
        {
            "df": df_maintain,
            "group_name": "maintain",
            "group_rule_label": "recallACCdiff_ge0",
            "title_rule": "recall_ACC_diff >= 0",
        },
        {
            "df": df_decrease,
            "group_name": "decrease",
            "group_rule_label": "recallACCdiff_lt0",
            "title_rule": "recall_ACC_diff < 0",
        },
    ]

    for item in analyses:
        df_group = item["df"]
        group_name = item["group_name"]
        group_rule_label = item["group_rule_label"]
        title_rule = item["title_rule"]

        if len(df_group) == 0:
            print(f"\nGroup {group_name} has N=0. Skipped.")
            continue

        df_z, df_p, group_out_dir = analyze_one_group(
            df_group=df_group,
            group_name=group_name,
            group_rule_label=group_rule_label,
        )

        if df_z is None or df_p is None:
            continue

        n_group = len(df_group)

        # All IC heatmap
        plot_heatmap(
            df_z=df_z,
            df_p=df_p,
            group_name=group_name,
            group_rule_label=title_rule,
            n_group=n_group,
            group_out_dir=group_out_dir,
            ic_list=None,
            plot_name="AllICs",
        )

        # Target IC heatmap
        plot_heatmap(
            df_z=df_z,
            df_p=df_p,
            group_name=group_name,
            group_rule_label=title_rule,
            n_group=n_group,
            group_out_dir=group_out_dir,
            ic_list=TARGET_IC_KEYS,
            plot_name="TargetICs",
        )

    print("\nDone.")
    print(f"All outputs saved under: {OUT_ROOT}")


if __name__ == "__main__":
    main()
