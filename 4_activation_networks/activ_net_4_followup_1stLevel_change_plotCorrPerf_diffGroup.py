#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Script: Grouped Longitudinal Brain-Behavior Coupling Analysis

Purpose:
    Split subjects by recall_ACC_diff:
        1. maintain group: recall_ACC_diff >= 0
        2. decrease group: recall_ACC_diff < 0

    For each group, separately analyze brain-behavior coupling:

        A. Change analysis:
            Activation Change, Follow-up - Baseline
            vs.
            Behavioral Change

        B. Baseline analysis:
            Baseline Activation
            vs.
            Baseline Behavior

        C. Follow-up analysis:
            Follow-up Activation
            vs.
            Follow-up Behavior

    For each group / mode / contrast / IC / behavior:
        Y_behavior ~ activation + covariates

    Covariates:
        change:
            Age_change, Age_Baseline, Gender, EDUTotal
        baseline:
            Age_Baseline, Gender, EDUTotal
        followup:
            Age_Followup, Age_Baseline, Gender, EDUTotal

    Outputs:
        1. Model summaries
        2. Regression / partial-regression plots
        3. Long-format result tables
        4. Significant result tables
        5. Group-specific folders with group and N labels
"""

from pathlib import Path
import re
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm

import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.ticker import MaxNLocator
import seaborn as sns

from viz import pcolors

# ==============================================================================
# 1. Configuration
# ==============================================================================

# ---------------- Input behavioral file ----------------
folder_psy = Path("../psydata_batteries/")

fname_in = (
    "final_subj_EM_all_1212_complete_info_update20251016_merged_preproc_paired_py_"
    "Old50_dataNum913_with_criterion_followup_SubjNum78_change_maxdiff.xlsx"
)

out_endfix = fname_in.split("_preproc_paired_py_")[-1].replace(".xlsx", "")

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

# Original 2nd-level change folder; existing Activation_Change_xxx.csv is preferred.
INPUT_FOLDER = IMG_FOLDER_OUT / f"con_2nd_{out_endfix}/"

# New grouped brain-behavior coupling output folder.
OUTPUT_ROOT = (
    IMG_FOLDER_OUT / f"con_2nd_{out_endfix}_recallACC_grouped_brain_behavior_coupling"
)
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

print(f"{pcolors.OkBlue}1st-level activation folder:{pcolors.EndC} {IMG_FOLDER_IN}")
print(f"{pcolors.OkBlue}Original 2nd-level folder:{pcolors.EndC} {INPUT_FOLDER}")
print(f"{pcolors.OkBlue}Grouped coupling output:{pcolors.EndC} {OUTPUT_ROOT}")


# ==============================================================================
# 2. Style
# ==============================================================================

COLOR_RETRIEVAL = "#2166ac"
COLOR_DISCRIM = "#ca0020"
COLOR_HAND = "#e66101"
COLOR_DEFAULT = "#555555"

IC_INFO_MAP = {
    "IC_26": {"color": COLOR_DISCRIM, "name": "Net 2"},
    "IC_37": {"color": COLOR_RETRIEVAL, "name": "Net 35"},
    "IC_15": {"color": COLOR_HAND, "name": "Net 46"},
}

target_net_indices = list(IC_INFO_MAP.keys())

plt.style.use("default")
# All font sizes are set here once and reused below.
FONTSIZE_LABEL = 16  # axis labels
FONTSIZE_TICK = 16  # ticks
FONTSIZE_GENERAL = 16  # general text
FONTSIZE_STATS = 12  # beta / R2 / p annotation in regression plots

mpl.rcParams.update(
    {
        "font.family": "Arial",
        "font.size": FONTSIZE_GENERAL,
        "axes.labelsize": FONTSIZE_LABEL,
        "axes.titlesize": FONTSIZE_GENERAL,
        "xtick.labelsize": FONTSIZE_TICK,
        "ytick.labelsize": FONTSIZE_TICK,
        "legend.fontsize": FONTSIZE_GENERAL,
        "figure.dpi": 300,
        "savefig.bbox": "tight",
    }
)

sns.set_style("ticks")


# ==============================================================================
# 3. Analysis settings
# ==============================================================================

GROUP_VAR = "recall_ACC_diff"
ALPHA = 0.05
MIN_N = 10

# True: plot covariate-adjusted partial regression (residual-residual plot).
# False: plot raw x-y regplot.
PLOT_PARTIAL = True

# True: plot every model; False: plot only models with p < ALPHA.
SAVE_ALL_PLOTS = True

condition_list = [
    # "con_2_recognition-fix_recog",
    "con_1_Retrieval_Old-fix",
    # "con_2_Retrieval_New-fix",
    "con_3_Retrieval_Old-vs-New",
]

condition_label_map = {
    # "con_2_recognition-fix_recog": "Retrieval",
    "con_1_Retrieval_Old-fix": "Old Item",
    # "con_2_Retrieval_New-fix": "New Item",
    "con_3_Retrieval_Old-vs-New": "Old vs. New",
}

# Behavioral variables
Y_VAR_LABELS_CHANGE = {
    "recall_ACC_R_diff": "Old Item Acc Change",
    "recall_criterion_diff": "Criterion Change",
    "recall_ACC_diff": "Retrieval Acc Change",
    "recall_RT_New_diff": "New Item RT Change",
}

Y_VAR_LABELS_BASELINE = {
    "recall_ACC_R_T1": "Old Item Acc Baseline",
    "recall_criterion_T1": "Criterion Baseline",
    "recall_ACC_T1": "Retrieval Acc Baseline",
    "recall_RT_New_T1": "New Item RT Baseline",
}

Y_VAR_LABELS_FOLLOWUP = {
    "recall_ACC_R_T2": "Old Item Acc Follow-up",
    "recall_criterion_T2": "Criterion Follow-up",
    "recall_ACC_T2": "Retrieval Acc Follow-up",
    "recall_RT_New_T2": "New Item RT Follow-up",
}

BEHAVIOR_LABELS_BY_MODE = {
    "change": Y_VAR_LABELS_CHANGE,
    "baseline": Y_VAR_LABELS_BASELINE,
    "followup": Y_VAR_LABELS_FOLLOWUP,
}

DESIRED_COVARIATES = {
    "change": [
        "Age_change",
        "Age_Baseline",
        "Gender",
        "EDUTotal",
    ],
    "baseline": [
        "Age_Baseline",
        "Gender",
        "EDUTotal",
    ],
    "followup": [
        "Age_Followup",
        "Age_Baseline",
        "Gender",
        "EDUTotal",
    ],
}

analysis_modes = ["change", "baseline", "followup"]


# ==============================================================================
# 4. Utility functions
# ==============================================================================


def sanitize_filename(x):
    x = str(x)
    x = x.replace(" ", "_")
    x = x.replace("/", "-")
    x = x.replace("\\", "-")
    x = re.sub(r"[^A-Za-z0-9_.\-]+", "", x)
    return x


def as_int(x):
    return int(float(x))


def get_read_csv_name(which_con):
    """
    Infer task-specific suffix in the 1st-level z_map filename.
    """
    if which_con in [
        "con_1_encoding-fix_encod",
        "con_2_recognition-fix_recog",
        "con_3_encoding-fix_encod-vs-recognition-fix_recog",
    ]:
        return "Encoding_Retrieval"

    if which_con in [
        "con_1_Retrieval_Old-fix",
        "con_2_Retrieval_New-fix",
        "con_3_Retrieval_Old-vs-New",
    ]:
        return "Old_New"

    if which_con in [
        "con_1_HandMove_Left1-fix",
        "con_2_HandMove_Right4-fix",
        "con_3_HandMove_Left1-vs-Right4",
    ]:
        return "HandMove_Left1_Right4"

    raise ValueError(f"Contrast {which_con} not recognized.")


def clean_contrast_column_name(cond_name):
    """
    Convert:
        con_2_recognition-fix_recog
    to:
        recognition-fix_recog
    """
    return re.sub(r"con_\d_", "", cond_name)


def standardize_subject_info(df):
    """
    Clean columns and construct Age_Followup.
    """
    df = df.copy()

    required_cols = [
        "subj_id",
        "sess_id_1",
        "sess_id_2",
        "Gender",
        "EDUTotal",
        "Age_Baseline",
        "Age_change",
        "recall_ACC_diff",
    ]

    missing = [c for c in required_cols if c not in df.columns]
    if len(missing) > 0:
        raise ValueError(f"Missing required columns in behavioral file: {missing}")

    df["subj_id"] = pd.to_numeric(df["subj_id"], errors="coerce")
    df["sess_id_1"] = pd.to_numeric(df["sess_id_1"], errors="coerce")
    df["sess_id_2"] = pd.to_numeric(df["sess_id_2"], errors="coerce")

    # Gender: 1 -> 1, 2 -> -1
    df["Gender"] = pd.to_numeric(df["Gender"], errors="coerce")
    df["Gender"] = df["Gender"].replace({2: -1})

    numeric_cols = [
        "EDUTotal",
        "Age_Baseline",
        "Age_change",
        "recall_ACC_diff",
        "recall_ACC_R_diff",
        "recall_criterion_diff",
        "recall_RT_New_diff",
        "recall_ACC_R_T1",
        "recall_criterion_T1",
        "recall_ACC_T1",
        "recall_RT_New_T1",
        "recall_ACC_R_T2",
        "recall_criterion_T2",
        "recall_ACC_T2",
        "recall_RT_New_T2",
    ]

    for c in numeric_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    if "Age_Followup" not in df.columns:
        df["Age_Followup"] = df["Age_Baseline"] + df["Age_change"]
    else:
        df["Age_Followup"] = pd.to_numeric(df["Age_Followup"], errors="coerce")

    # Drop only subjects with missing grouping / ID / session core info
    core_cols = ["subj_id", "sess_id_1", "sess_id_2", GROUP_VAR]
    mask_bad = df[core_cols].isna().any(axis=1)

    if mask_bad.any():
        print(
            f"{pcolors.WarnRed}Dropping subjects with missing core columns "
            f"{core_cols}: {mask_bad.sum()}{pcolors.EndC}"
        )
        df = df.loc[~mask_bad].reset_index(drop=True)

    df["subj_id"] = df["subj_id"].astype(int)
    df["sess_id_1"] = df["sess_id_1"].astype(int)
    df["sess_id_2"] = df["sess_id_2"].astype(int)

    return df


def merge_with_subject_info(df_activation, subj_info_pd):
    """
    Merge activation dataframe with full behavioral dataframe.
    Activation columns are preserved.
    """
    df_activation = df_activation.copy()
    df_activation["subj_id"] = pd.to_numeric(df_activation["subj_id"], errors="coerce")
    df_activation = df_activation.dropna(subset=["subj_id"])
    df_activation["subj_id"] = df_activation["subj_id"].astype(int)

    # If activation csv already contains behavioral columns, merge carefully.
    act_cols = set(df_activation.columns)
    psy_cols = set(subj_info_pd.columns)

    overlap = list((act_cols & psy_cols) - {"subj_id"})

    if len(overlap) == 0:
        df_final = pd.merge(
            subj_info_pd.copy(),
            df_activation,
            on="subj_id",
            how="left",
        )
    else:
        # Keep activation dataframe's existing columns, and add missing behavioral columns.
        missing_psy_cols = ["subj_id"] + [
            c for c in subj_info_pd.columns if c not in df_activation.columns
        ]

        df_final = pd.merge(
            df_activation,
            subj_info_pd[missing_psy_cols].copy(),
            on="subj_id",
            how="left",
        )

    if "Age_Followup" not in df_final.columns:
        df_final["Age_Followup"] = df_final["Age_Baseline"] + df_final["Age_change"]

    return df_final


def get_x_axis_label(contrast_name, mode):
    """X-axis label: condition name only, without baseline/followup/residualized."""
    return condition_label_map.get(contrast_name, "Task")


def get_behavior_label(col_name, mode):
    """Y-axis label: behavior name only, without Baseline/Change/Follow-up."""
    label = BEHAVIOR_LABELS_BY_MODE[mode].get(col_name, col_name)
    for suffix in [" Change", " Baseline", " Follow-up"]:
        if label.endswith(suffix):
            label = label[: -len(suffix)]
            break
    return label


def resolve_behavior_columns(df, mode):
    label_map = BEHAVIOR_LABELS_BY_MODE[mode]
    cols = []

    for c in label_map.keys():
        if c in df.columns:
            cols.append(c)
        else:
            print(
                f"  {pcolors.WarnRed}Missing behavior column for {mode}: "
                f"{c}{pcolors.EndC}"
            )

    return cols


def resolve_covariates_for_data(data_clean, mode):
    """
    Keep available covariates and drop zero-variance covariates within current model.
    """
    covs = []

    for c in DESIRED_COVARIATES[mode]:
        if c not in data_clean.columns:
            print(
                f"  {pcolors.WarnRed}Covariate missing and removed: {c}{pcolors.EndC}"
            )
            continue

        if data_clean[c].isna().any():
            continue

        if data_clean[c].nunique(dropna=True) <= 1:
            print(
                f"  {pcolors.WarnRed}Covariate has no variance and removed: "
                f"{c}{pcolors.EndC}"
            )
            continue

        covs.append(c)

    return covs


def residualize(y, cov_df):
    """
    Residualize y with respect to covariates.
    If no covariates, return y centered.
    """
    y = pd.Series(y).astype(float)

    if cov_df is None or cov_df.shape[1] == 0:
        return y - y.mean()

    X = sm.add_constant(cov_df.astype(float), has_constant="add")
    model = sm.OLS(y, X).fit()
    return model.resid


def fdr_bh(pvals):
    """
    Benjamini-Hochberg FDR correction.
    """
    pvals = np.asarray(pvals, dtype=float)
    qvals = np.full_like(pvals, np.nan, dtype=float)

    mask = np.isfinite(pvals)
    p = pvals[mask]

    if len(p) == 0:
        return qvals

    order = np.argsort(p)
    ranked = p[order]
    n = len(ranked)

    q_ranked = ranked * n / np.arange(1, n + 1)
    q_ranked = np.minimum.accumulate(q_ranked[::-1])[::-1]
    q_ranked = np.clip(q_ranked, 0, 1)

    q = np.empty_like(q_ranked)
    q[order] = q_ranked
    qvals[mask] = q

    return qvals


# ==============================================================================
# 5. Loading activation data
# ==============================================================================


def load_existing_change_dataframe(cond_name, subj_info_pd):
    """
    Try to read existing Activation_Change_{cond_name}.csv.
    """
    csv_path = INPUT_FOLDER / f"Activation_Change_{cond_name}.csv"

    if not csv_path.exists():
        return None

    print(
        f"\n{pcolors.OkBlue}Reading existing change CSV:{pcolors.EndC} " f"{csv_path}"
    )

    df = pd.read_csv(csv_path)
    df = merge_with_subject_info(df, subj_info_pd)

    return df, cond_name


def compute_change_dataframe_from_1stlevel(cond_name, subj_info_pd, save_folder):
    """
    Compute target IC activation change directly from 1st-level CSVs:
        follow-up - baseline
    """
    read_csv_name = get_read_csv_name(cond_name)
    contrast_col = clean_contrast_column_name(cond_name)

    rows = []
    missing_rows = []

    print(
        f"\n{pcolors.OkYellow}Computing activation change from 1st-level CSVs:"
        f"{pcolors.EndC} {cond_name}"
    )

    for _, row in subj_info_pd.iterrows():

        subj = as_int(row["subj_id"])
        ses1 = as_int(row["sess_id_1"])
        ses2 = as_int(row["sess_id_2"])

        subj_folder = f"sub-{subj}"
        directory = IMG_FOLDER_IN / subj_folder

        pattern_s1 = f"{subj_folder}_*{ses1}*_{read_csv_name}_z_map.csv"
        pattern_s2 = f"{subj_folder}_*{ses2}*_{read_csv_name}_z_map.csv"

        f1 = sorted(directory.glob(pattern_s1))
        f2 = sorted(directory.glob(pattern_s2))

        if len(f1) == 0 or len(f2) == 0:
            missing_rows.append(
                {
                    "subj_id": subj,
                    "cond_name": cond_name,
                    "reason": "missing baseline or follow-up csv",
                    "pattern_s1": str(directory / pattern_s1),
                    "pattern_s2": str(directory / pattern_s2),
                }
            )
            continue

        try:
            df_s1 = pd.read_csv(f1[0], index_col=0)
            df_s2 = pd.read_csv(f2[0], index_col=0)
        except Exception as e:
            missing_rows.append(
                {
                    "subj_id": subj,
                    "cond_name": cond_name,
                    "reason": f"failed reading csv: {repr(e)}",
                }
            )
            continue

        if contrast_col not in df_s1.columns or contrast_col not in df_s2.columns:
            missing_rows.append(
                {
                    "subj_id": subj,
                    "cond_name": cond_name,
                    "reason": f"missing contrast column: {contrast_col}",
                }
            )
            continue

        subj_data = {"subj_id": subj}

        for ic in target_net_indices:
            if ic in df_s1.index and ic in df_s2.index:
                subj_data[f"{ic}_change"] = pd.to_numeric(
                    df_s2.loc[ic, contrast_col], errors="coerce"
                ) - pd.to_numeric(df_s1.loc[ic, contrast_col], errors="coerce")
            else:
                subj_data[f"{ic}_change"] = np.nan

        rows.append(subj_data)

    df_activation = pd.DataFrame(rows)

    if len(df_activation) == 0:
        print(
            f"{pcolors.WarnRed}No valid activation change data for "
            f"{cond_name}{pcolors.EndC}"
        )
        return None

    df_final = merge_with_subject_info(df_activation, subj_info_pd)

    out_csv = save_folder / f"Computed_Activation_Change_{cond_name}.csv"
    df_final.to_csv(out_csv, index=False, encoding="utf-8-sig")

    if len(missing_rows) > 0:
        pd.DataFrame(missing_rows).to_csv(
            save_folder / f"MissingLog_Change_{cond_name}.csv",
            index=False,
            encoding="utf-8-sig",
        )

    print(
        f"{pcolors.OkGreen}Computed activation change saved:{pcolors.EndC} "
        f"{out_csv}"
    )

    return df_final, cond_name


def load_change_dataframe(cond_name, subj_info_pd, save_folder):
    """
    Prefer existing Activation_Change csv.
    If not found, compute activation change from 1st-level files.
    """
    loaded = load_existing_change_dataframe(cond_name, subj_info_pd)

    if loaded is not None:
        return loaded

    print(
        f"{pcolors.WarnRed}Existing Activation_Change file not found for "
        f"{cond_name}. Will compute from 1st-level files.{pcolors.EndC}"
    )

    return compute_change_dataframe_from_1stlevel(
        cond_name=cond_name,
        subj_info_pd=subj_info_pd,
        save_folder=save_folder,
    )


def load_session_activation_dataframe(cond_name, mode, subj_info_pd, save_folder):
    """
    Load baseline or follow-up activation from 1st-level z_map.csv.

    baseline:
        sess_id_1

    followup:
        sess_id_2
    """
    assert mode in ["baseline", "followup"]

    read_csv_name = get_read_csv_name(cond_name)
    contrast_col = clean_contrast_column_name(cond_name)

    if mode == "baseline":
        ses_col = "sess_id_1"
        out_suffix = "baseline"
    else:
        ses_col = "sess_id_2"
        out_suffix = "followup"

    rows = []
    missing_rows = []

    print(
        f"\n{pcolors.OkBlue}Reading {mode} activation from 1st-level CSVs:"
        f"{pcolors.EndC} {cond_name}"
    )

    for _, row in subj_info_pd.iterrows():

        subj = as_int(row["subj_id"])
        ses = as_int(row[ses_col])

        subj_folder = f"sub-{subj}"
        directory = IMG_FOLDER_IN / subj_folder

        pattern = f"{subj_folder}_*{ses}*_{read_csv_name}_z_map.csv"
        files = sorted(directory.glob(pattern))

        if len(files) == 0:
            missing_rows.append(
                {
                    "subj_id": subj,
                    "cond_name": cond_name,
                    "mode": mode,
                    "reason": "missing activation csv",
                    "pattern": str(directory / pattern),
                }
            )
            continue

        try:
            df_activation = pd.read_csv(files[0], index_col=0)
        except Exception as e:
            missing_rows.append(
                {
                    "subj_id": subj,
                    "cond_name": cond_name,
                    "mode": mode,
                    "reason": f"failed reading csv: {repr(e)}",
                }
            )
            continue

        if contrast_col not in df_activation.columns:
            missing_rows.append(
                {
                    "subj_id": subj,
                    "cond_name": cond_name,
                    "mode": mode,
                    "reason": f"missing contrast column: {contrast_col}",
                }
            )
            continue

        subj_data = {"subj_id": subj}

        for ic in target_net_indices:
            colname = f"{ic}_{out_suffix}"

            if ic in df_activation.index:
                subj_data[colname] = pd.to_numeric(
                    df_activation.loc[ic, contrast_col],
                    errors="coerce",
                )
            else:
                subj_data[colname] = np.nan

        rows.append(subj_data)

    if len(rows) == 0:
        print(
            f"{pcolors.WarnRed}No valid {mode} activation data for "
            f"{cond_name}{pcolors.EndC}"
        )
        return None

    df_activation_all = pd.DataFrame(rows)
    df_final = merge_with_subject_info(df_activation_all, subj_info_pd)

    out_csv = save_folder / f"Activation_{mode.capitalize()}_{cond_name}.csv"
    df_final.to_csv(out_csv, index=False, encoding="utf-8-sig")

    if len(missing_rows) > 0:
        pd.DataFrame(missing_rows).to_csv(
            save_folder / f"MissingLog_{mode}_{cond_name}.csv",
            index=False,
            encoding="utf-8-sig",
        )

    print(
        f"{pcolors.OkGreen}Loaded {mode} activation for "
        f"{len(rows)} subjects.{pcolors.EndC}"
    )
    print(f"  Saved merged dataframe: {out_csv}")

    return df_final, cond_name


# ==============================================================================
# 6. Model and plotting
# ==============================================================================


def run_glm_and_plot(
    df,
    group_name,
    group_rule_label,
    group_n_total,
    cond_name,
    mode,
    net_col,
    base_ic_name,
    behavior_col,
    output_folder,
):
    """
    Run one brain-behavior GLM and save model summary and plot.

    Model:
        behavior ~ activation + covariates
    """
    if behavior_col not in df.columns:
        return None

    if net_col not in df.columns:
        return None

    cols_needed_initial = [behavior_col, net_col] + DESIRED_COVARIATES[mode]
    cols_needed_initial = [c for c in cols_needed_initial if c in df.columns]

    data_clean = df[cols_needed_initial].copy()
    data_clean = data_clean.apply(pd.to_numeric, errors="coerce")
    data_clean = data_clean.dropna()

    if data_clean.shape[0] < MIN_N:
        print(
            f"    Skip: N={data_clean.shape[0]} < {MIN_N} | "
            f"{mode} | {net_col} vs {behavior_col}"
        )
        return None

    covariates = resolve_covariates_for_data(data_clean, mode)

    cols_needed = [behavior_col, net_col] + covariates
    data_clean = data_clean[cols_needed].dropna()

    n = data_clean.shape[0]

    if n < MIN_N:
        print(
            f"    Skip after covariate cleaning: N={n} < {MIN_N} | "
            f"{mode} | {net_col} vs {behavior_col}"
        )
        return None

    y = data_clean[behavior_col].astype(float)
    X = data_clean[[net_col] + covariates].astype(float)
    X = sm.add_constant(X, has_constant="add")

    # Check rank
    rank = np.linalg.matrix_rank(X.values)
    if n - rank <= 0:
        print(
            f"    Skip due to no residual df: N={n}, rank={rank} | "
            f"{mode} | {net_col} vs {behavior_col}"
        )
        return None

    try:
        model = sm.OLS(y, X).fit()
    except Exception as e:
        print(f"    Error fitting model: {mode} | {net_col} vs {behavior_col}: {e}")
        return None

    beta = model.params.get(net_col, np.nan)
    t_val = model.tvalues.get(net_col, np.nan)
    p_val = model.pvalues.get(net_col, np.nan)
    r_squared = model.rsquared
    adj_r_squared = model.rsquared_adj
    df_model = model.df_model
    df_resid = model.df_resid

    ic_info = IC_INFO_MAP.get(
        base_ic_name,
        {"color": COLOR_DEFAULT, "name": base_ic_name},
    )

    ic_label = ic_info["name"]
    current_color = ic_info["color"]

    task_label = condition_label_map.get(cond_name, cond_name)
    behavior_label = get_behavior_label(behavior_col, mode)
    x_label = get_x_axis_label(cond_name, mode)

    print(
        f"    {pcolors.OkGreen}{group_name} | {mode.upper()}{pcolors.EndC} | "
        f"{task_label} | {base_ic_name}({ic_label}) vs {behavior_col} | "
        f"N={n}, beta={beta:.4f}, t={t_val:.3f}, "
        f"p={p_val:.4f}, R2={r_squared:.3f}"
    )

    # --------------------------------------------------------------------------
    # Save model summary
    # --------------------------------------------------------------------------
    safe_cond = sanitize_filename(cond_name)
    safe_behavior = sanitize_filename(behavior_col)

    summary_name = (
        f"ModelSummary_{group_name}_N{group_n_total}_{mode}_"
        f"{safe_cond}_{base_ic_name}_vs_{safe_behavior}_"
        f"Nvalid{n}_p{p_val:.4f}.txt"
    )

    summary_path = output_folder / summary_name

    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(f"Group: {group_name}\n")
        f.write(f"Group rule: {group_rule_label}\n")
        f.write(f"Group total N: {group_n_total}\n")
        f.write(f"Valid N in model: {n}\n")
        f.write(f"Mode: {mode}\n")
        f.write(f"Contrast: {cond_name}\n")
        f.write(f"Task label: {task_label}\n")
        f.write(f"IC: {base_ic_name}\n")
        f.write(f"IC label: {ic_label}\n")
        f.write(f"Behavior: {behavior_col}\n")
        f.write(f"Behavior label: {behavior_label}\n")
        f.write(f"Activation column: {net_col}\n")
        f.write(f"Covariates: {covariates}\n\n")
        f.write(model.summary().as_text())

    # --------------------------------------------------------------------------
    # Plot
    # --------------------------------------------------------------------------
    should_plot = SAVE_ALL_PLOTS or (pd.notna(p_val) and p_val < ALPHA)

    if should_plot:

        fig, ax = plt.subplots(figsize=(3.6, 3.2))

        if PLOT_PARTIAL and len(covariates) > 0:
            cov_df = data_clean[covariates].astype(float)

            x_plot = residualize(data_clean[net_col].astype(float), cov_df)
            y_plot = residualize(data_clean[behavior_col].astype(float), cov_df)

            plot_df = pd.DataFrame(
                {
                    "activation_residual": x_plot,
                    "behavior_residual": y_plot,
                }
            )

            sns.regplot(
                data=plot_df,
                x="activation_residual",
                y="behavior_residual",
                color=current_color,
                ax=ax,
                scatter_kws={
                    "s": 42,
                    "alpha": 0.72,
                    "edgecolor": "white",
                },
                line_kws={
                    "linewidth": 2.4,
                    "alpha": 0.95,
                    "color": "black",
                },
                ci=95,
            )

            ax.set_xlabel(f"{x_label}")
            ax.set_ylabel(f"{behavior_label}")

        else:
            sns.regplot(
                data=data_clean,
                x=net_col,
                y=behavior_col,
                color=current_color,
                ax=ax,
                scatter_kws={
                    "s": 42,
                    "alpha": 0.72,
                    "edgecolor": "white",
                },
                line_kws={
                    "linewidth": 2.4,
                    "alpha": 0.95,
                    "color": "black",
                },
                ci=95,
            )

            ax.set_xlabel(x_label)
            ax.set_ylabel(behavior_label)

        # Axis ticks: few ticks, and the range must include 0.
        ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
        # Ensure 0 falls within the axis range.
        xmin, xmax = ax.get_xlim()
        ax.set_xlim(min(xmin, 0), max(xmax, 0))
        ymin, ymax = ax.get_ylim()
        ax.set_ylim(min(ymin, 0), max(ymax, 0))

        sns.despine(ax=ax, trim=False)

        # Place statistics in the lower-left corner.
        stats_text = (
            f"$\\beta$ = {beta:.3f}\n" f"$R^2$ = {r_squared:.3f}\n" f"$p$ = {p_val:.3f}"
        )

        ax.text(
            0.12,
            0.08,
            stats_text,
            transform=ax.transAxes,
            fontsize=FONTSIZE_STATS,
            verticalalignment="bottom",
            bbox=dict(
                boxstyle="round,pad=0.28",
                fc="white",
                ec="none",
                alpha=0.82,
            ),
        )

        plt.tight_layout()

        plot_name = (
            f"Plot_{group_name}_N{group_n_total}_{mode}_"
            f"{safe_cond}_{base_ic_name}_vs_{safe_behavior}_"
            f"Nvalid{n}_p{p_val:.4f}.png"
        )

        plot_path = output_folder / plot_name
        plt.savefig(plot_path, dpi=300)
        plt.close()

    result = {
        "group": group_name,
        "group_rule": group_rule_label,
        "group_N_total": group_n_total,
        "mode": mode,
        "contrast": cond_name,
        "condition_label": task_label,
        "IC": base_ic_name,
        "IC_label": ic_label,
        "activation_col": net_col,
        "behavior_col": behavior_col,
        "behavior_label": behavior_label,
        "N_valid": n,
        "beta": beta,
        "t": t_val,
        "p": p_val,
        "R2": r_squared,
        "adj_R2": adj_r_squared,
        "df_model": df_model,
        "df_resid": df_resid,
        "covariates": ";".join(covariates),
        "summary_file": str(summary_path),
    }

    if should_plot:
        result["plot_file"] = str(plot_path)
    else:
        result["plot_file"] = ""

    return result


# ==============================================================================
# 7. Group-level pipeline
# ==============================================================================


def analyze_group(subj_info_group, group_name, group_rule_label):
    """
    Run all modes and contrasts within one group.
    """
    group_n = len(subj_info_group)

    group_folder = OUTPUT_ROOT / f"group-{group_name}_{group_rule_label}_N{group_n}"
    group_folder.mkdir(parents=True, exist_ok=True)

    subj_info_group.to_csv(
        group_folder / f"SubjectList_{group_name}_N{group_n}.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\n" + "=" * 90)
    print(f"Group: {group_name}")
    print(f"Rule : {group_rule_label}")
    print(f"N    : {group_n}")
    print(f"Out  : {group_folder}")
    print("=" * 90)

    all_results = []

    for mode in analysis_modes:

        mode_folder = group_folder / mode
        mode_folder.mkdir(parents=True, exist_ok=True)

        print("\n" + "-" * 80)
        print(f"Mode: {pcolors.OkBlue}{mode.upper()}{pcolors.EndC}")
        print(f"Output folder: {mode_folder}")
        print("-" * 80)

        for cond_name in condition_list:

            cond_folder = mode_folder / sanitize_filename(cond_name)
            cond_folder.mkdir(parents=True, exist_ok=True)

            print(
                f"\n{pcolors.OkPurple}Condition:{pcolors.EndC} "
                f"{cond_name} | {condition_label_map.get(cond_name, cond_name)}"
            )

            if mode == "change":
                loaded = load_change_dataframe(
                    cond_name=cond_name,
                    subj_info_pd=subj_info_group,
                    save_folder=cond_folder,
                )
            else:
                loaded = load_session_activation_dataframe(
                    cond_name=cond_name,
                    mode=mode,
                    subj_info_pd=subj_info_group,
                    save_folder=cond_folder,
                )

            if loaded is None:
                continue

            df_mode, con_display_name = loaded

            # Keep only current group's subjects, ensuring no leakage from full file.
            df_mode = df_mode[
                df_mode["subj_id"].isin(subj_info_group["subj_id"])
            ].copy()

            behavior_cols = resolve_behavior_columns(df_mode, mode)

            if len(behavior_cols) == 0:
                print(
                    f"  {pcolors.WarnRed}No behavior columns found for "
                    f"{mode} / {cond_name}{pcolors.EndC}"
                )
                continue

            print(f"  Behavior columns: {behavior_cols}")

            for base_ic_name in target_net_indices:

                if mode == "change":
                    net_col = f"{base_ic_name}_change"
                elif mode == "baseline":
                    net_col = f"{base_ic_name}_baseline"
                elif mode == "followup":
                    net_col = f"{base_ic_name}_followup"
                else:
                    continue

                if net_col not in df_mode.columns:
                    print(
                        f"  {pcolors.WarnRed}Missing activation column: "
                        f"{net_col}{pcolors.EndC}"
                    )
                    continue

                for behavior_col in behavior_cols:

                    result = run_glm_and_plot(
                        df=df_mode,
                        group_name=group_name,
                        group_rule_label=group_rule_label,
                        group_n_total=group_n,
                        cond_name=cond_name,
                        mode=mode,
                        net_col=net_col,
                        base_ic_name=base_ic_name,
                        behavior_col=behavior_col,
                        output_folder=cond_folder,
                    )

                    if result is not None:
                        all_results.append(result)

    # --------------------------------------------------------------------------
    # Save group-level result tables
    # --------------------------------------------------------------------------
    if len(all_results) == 0:
        print(
            f"{pcolors.WarnRed}No valid results for group {group_name}.{pcolors.EndC}"
        )
        return None

    df_results = pd.DataFrame(all_results)

    # FDR correction within group across all tests
    df_results["q_fdr_group_all_tests"] = fdr_bh(df_results["p"].values)

    # FDR within each mode
    df_results["q_fdr_within_mode"] = np.nan
    for mode in analysis_modes:
        idx = df_results["mode"] == mode
        df_results.loc[idx, "q_fdr_within_mode"] = fdr_bh(
            df_results.loc[idx, "p"].values
        )

    # FDR within each condition
    df_results["q_fdr_within_condition"] = np.nan
    for cond_name in condition_list:
        idx = df_results["contrast"] == cond_name
        df_results.loc[idx, "q_fdr_within_condition"] = fdr_bh(
            df_results.loc[idx, "p"].values
        )

    all_csv = (
        group_folder / f"BrainBehaviorCoupling_AllResults_{group_name}_N{group_n}.csv"
    )
    sig_csv = (
        group_folder
        / f"BrainBehaviorCoupling_Significant_p{ALPHA}_{group_name}_N{group_n}.csv"
    )

    df_results.to_csv(all_csv, index=False, encoding="utf-8-sig")

    df_sig = df_results[df_results["p"] < ALPHA].copy()
    df_sig.to_csv(sig_csv, index=False, encoding="utf-8-sig")

    print(f"\n{pcolors.OkGreen}Saved all results:{pcolors.EndC} {all_csv}")
    print(
        f"{pcolors.OkGreen}Saved significant results p<{ALPHA}:"
        f"{pcolors.EndC} {sig_csv}"
    )

    # --------------------------------------------------------------------------
    # Make simple summary heatmaps
    # --------------------------------------------------------------------------
    plot_summary_heatmaps(
        df_results, group_name, group_rule_label, group_n, group_folder
    )

    return df_results


def plot_summary_heatmaps(
    df_results, group_name, group_rule_label, group_n, group_folder
):
    """
    Plot compact heatmaps of -log10(p) signed by beta for each mode.
    """
    heatmap_folder = group_folder / "summary_heatmaps"
    heatmap_folder.mkdir(parents=True, exist_ok=True)

    for mode in analysis_modes:

        df_m = df_results[df_results["mode"] == mode].copy()

        if df_m.empty:
            continue

        df_m["test_label"] = (
            df_m["condition_label"]
            + " | "
            + df_m["IC_label"]
            + " | "
            + df_m["behavior_label"]
        )

        df_m["signed_logp"] = -np.log10(df_m["p"].clip(lower=1e-300)) * np.sign(
            df_m["beta"]
        )

        # rows: IC + condition, columns: behavior
        df_m["row_label"] = df_m["condition_label"] + " | " + df_m["IC_label"]

        mat = df_m.pivot_table(
            index="row_label",
            columns="behavior_label",
            values="signed_logp",
            aggfunc="first",
        )

        pmat = df_m.pivot_table(
            index="row_label",
            columns="behavior_label",
            values="p",
            aggfunc="first",
        )

        if mat.empty:
            continue

        annot = mat.copy().astype(object)

        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat.iloc[i, j]
                pval = pmat.iloc[i, j]

                if pd.isna(val):
                    annot.iloc[i, j] = ""
                else:
                    star = "*" if pd.notna(pval) and pval < ALPHA else ""
                    annot.iloc[i, j] = f"{val:.2f}{star}"

        vmax = np.nanmax(np.abs(mat.values))
        if not np.isfinite(vmax) or vmax == 0:
            vmax = 1.0
        vmax = max(vmax, 1.3)

        fig_w = max(8, 1.7 * mat.shape[1])
        fig_h = max(4, 0.45 * mat.shape[0])

        plt.figure(figsize=(fig_w, fig_h))

        ax = sns.heatmap(
            mat,
            cmap="RdBu_r",
            center=0,
            vmin=-vmax,
            vmax=vmax,
            annot=annot.values,
            fmt="",
            linewidths=0.5,
            linecolor="white",
            cbar_kws={
                "label": "signed -log10(p)\n(sign = beta direction)",
                "fraction": 0.046,
                "pad": 0.04,
            },
        )

        ax.set_title(
            f"{group_name}, N={group_n} | {mode}\n" f"{group_rule_label}, * p < {ALPHA}"
        )

        ax.set_xlabel("Behavior")
        ax.set_ylabel("Condition | Network")

        ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right")
        ax.set_yticklabels(ax.get_yticklabels(), rotation=0)

        plt.tight_layout()

        png_path = heatmap_folder / f"SummaryHeatmap_{group_name}_N{group_n}_{mode}.png"
        pdf_path = heatmap_folder / f"SummaryHeatmap_{group_name}_N{group_n}_{mode}.pdf"

        plt.savefig(png_path, dpi=300)
        plt.savefig(pdf_path)
        plt.close()

        print(f"  Saved summary heatmap: {png_path}")


# ==============================================================================
# 8. Main
# ==============================================================================


def main():

    warnings.filterwarnings("ignore", category=RuntimeWarning)

    # --------------------------------------------------------------------------
    # Load subject file
    # --------------------------------------------------------------------------
    fpath = folder_psy / fname_in

    if not fpath.exists():
        raise FileNotFoundError(f"Input file not found: {fpath}")

    subj_info_pd = pd.read_excel(fpath)
    subj_info_pd = standardize_subject_info(subj_info_pd)

    print(f"\nInput file: {fpath}")
    print(f"Subjects after basic cleaning: {len(subj_info_pd)}")

    # Save cleaned subject table
    subj_info_pd.to_csv(
        OUTPUT_ROOT / "SubjectInfo_Cleaned_All.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------------------------
    # Split groups
    # --------------------------------------------------------------------------
    df_maintain = subj_info_pd[subj_info_pd[GROUP_VAR] >= 0].reset_index(drop=True)
    df_decrease = subj_info_pd[subj_info_pd[GROUP_VAR] < 0].reset_index(drop=True)

    group_summary = pd.DataFrame(
        {
            "group": ["maintain", "decrease"],
            "rule": ["recall_ACC_diff >= 0", "recall_ACC_diff < 0"],
            "N": [len(df_maintain), len(df_decrease)],
        }
    )

    group_summary.to_csv(
        OUTPUT_ROOT / "GroupSummary_recall_ACC_diff.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\nGroup summary:")
    print(group_summary)

    all_group_results = []

    # --------------------------------------------------------------------------
    # Analyze maintain group
    # --------------------------------------------------------------------------
    if len(df_maintain) > 0:
        res_maintain = analyze_group(
            subj_info_group=df_maintain,
            group_name="maintain",
            group_rule_label="recallACCdiff_ge0",
        )

        if res_maintain is not None:
            all_group_results.append(res_maintain)

    # --------------------------------------------------------------------------
    # Analyze decrease group
    # --------------------------------------------------------------------------
    if len(df_decrease) > 0:
        res_decrease = analyze_group(
            subj_info_group=df_decrease,
            group_name="decrease",
            group_rule_label="recallACCdiff_lt0",
        )

        if res_decrease is not None:
            all_group_results.append(res_decrease)

    # --------------------------------------------------------------------------
    # Save combined result table
    # --------------------------------------------------------------------------
    if len(all_group_results) > 0:
        df_all = pd.concat(all_group_results, axis=0, ignore_index=True)

        df_all["q_fdr_all_groups_all_tests"] = fdr_bh(df_all["p"].values)

        all_path = OUTPUT_ROOT / "BrainBehaviorCoupling_AllGroups_AllResults.csv"
        sig_path = (
            OUTPUT_ROOT / f"BrainBehaviorCoupling_AllGroups_Significant_p{ALPHA}.csv"
        )

        df_all.to_csv(all_path, index=False, encoding="utf-8-sig")
        df_all[df_all["p"] < ALPHA].to_csv(
            sig_path,
            index=False,
            encoding="utf-8-sig",
        )

        print(
            f"\n{pcolors.OkGreen}Saved combined all-group results:"
            f"{pcolors.EndC} {all_path}"
        )
        print(
            f"{pcolors.OkGreen}Saved combined significant results:"
            f"{pcolors.EndC} {sig_path}"
        )

    print("\nProcessing complete.")
    print(f"All outputs saved under: {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
