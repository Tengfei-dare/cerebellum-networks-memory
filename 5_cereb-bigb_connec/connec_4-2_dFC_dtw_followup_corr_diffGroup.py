#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# %%
"""
DTW longitudinal dynamic FC change vs behavioral change correlation / GLM analysis
Grouped version: maintain / decrease

Grouping variable:
    GROUP_VAR = "recall_ACC_diff"
    maintain: recall_ACC_diff >= 0
    decrease: recall_ACC_diff < 0

Analysis logic:
1. Read the longitudinal paired subject table.
2. Split into maintain / decrease by recall_ACC_diff.
3. Match baseline / follow-up indices in the dynamic FC npy files.
4. Analyze each group separately:
        Group = maintain / decrease
        IC = 26 / 37 / 15
        Stage = Encoding / Retrieval
        ROI = 400 cortical ROIs
        Behavior = recall behavioral change metrics
5. For each subject, compute the DTW distance between baseline and follow-up dynamic FC time series.
6. Fit within each group:
        behavior_change ~ DTW_distance + Age_change
7. Save:
        - all GLM results
        - significant results
        - scatter plots for significant associations
8. Save all results to a new grouped output folder to keep them separate from the original results.
"""

# %%
import matplotlib

matplotlib.use("Agg")

from pathlib import Path
import os
import re
import gc
from tqdm import tqdm
from dtaidistance import dtw
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib as mpl

# ==============================================================================
# 1. Environment & Style Configuration
# ==============================================================================

if Path.cwd().parent.name == "code_py":
    os.chdir(Path.cwd().parent)

COLOR_RETRIEVAL = "#2166ac"  # Blue, IC37
COLOR_DISCRIM = "#ca0020"  # Red, IC26
COLOR_EVIDENCE = "#e66101"  # Orange, IC15
COLOR_DEFAULT = "#555555"

IC_COLOR_MAP = {
    26: COLOR_DISCRIM,
    37: COLOR_RETRIEVAL,
    15: COLOR_EVIDENCE,
}

IC_NAME_MAP = {
    26: "Net 26",
    37: "Net 37",
    15: "Net 15",
}

plt.style.use("default")
mpl.rcParams.update(
    {
        "font.family": "Arial",
        "font.size": 10,
        "axes.labelsize": 12,
        "axes.titlesize": 12,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 10,
        "figure.dpi": 300,
        "axes.linewidth": 1.0,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.1,
        "figure.max_open_warning": 0,
    }
)


# ==============================================================================
# 2. Configuration & Input Data
# ==============================================================================

brain_atlas_name = "schaefer_2018_400Parcels_17Networks"

subjects_list_source = (
    "../psydata_batteries/"
    "final_subj_EM_all_1212_complete_info_update20251016_merged_preproc_paired_py_"
    "Old50_dataNum913_with_criterion_followup_SubjNum78_change_maxdiff.xlsx"
)

GROUP_VAR = "recall_ACC_diff"
GROUP_ORDER = ["maintain", "decrease"]

perf_columns = [
    "recall_ACC_diff",
    "recall_RT_diff",
    "recall_ACC_New_diff",
    "recall_RT_New_diff",
    "recall_ACC_R_diff",
    "recall_RT_R_diff",
    "recall_dprime_diff",
    "recall_criterion_diff",
]

PERF_LABELS = {
    "recall_ACC_diff": "Abs. change in\nOverall Accuracy",
    "recall_RT_diff": "Abs. change in\nOverall RT",
    "recall_ACC_New_diff": "Abs. change in\nNew Item Accuracy",
    "recall_RT_New_diff": "Abs. change in\nNew Item RT",
    "recall_ACC_R_diff": "Abs. change in\nOld Item Accuracy",
    "recall_RT_R_diff": "Abs. change in\nOld Item RT",
    "recall_dprime_diff": "Abs. change in\nd-prime",
    "recall_criterion_diff": "Abs. change in\nCriterion",
}

IMG_FOLDER_IN_cereb = Path(
    "../DATA_cereb_bigbrain_dyn_connec_"
    "DictLearn_comp50_spars55_fitted_"
    "Cerebellum_statMap_epoch50_batch20_seed42/"
)

IMG_FOLDER_IN_brain = Path(f"../DATA_time_series_{brain_atlas_name}/")

atlas_label_fpath = (
    IMG_FOLDER_IN_brain / "ROIs_plot" / f"{brain_atlas_name}_atlas_labels.txt"
)

window_size = 12
step_size = 1

IMG_FOLDER_IN_dyn_connec = (
    IMG_FOLDER_IN_cereb
    / f"{brain_atlas_name}_corr_LedoitWolf_win{window_size}_step{step_size}"
)

# New output folder to avoid overwriting the original results
OUTPUT_FOLDER = Path(f"results_5_dyn_connec_dtw_followup_corr_sig_by_{GROUP_VAR}")
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

n_subj_total = 887

file2read_excel_covar = (
    Path(IMG_FOLDER_IN_dyn_connec) / f"SubjNum{n_subj_total}_Covar.xlsx"
)

TARGET_ICS = [26, 37, 15]

time_points_slice_options = {
    "Encoding": slice(0, 133, 1),
    "Retrieval": slice(150, 283, 1),
}

MIN_N = 10
PLOT_P_THRESHOLD = 0.001
PLOT_POSITIVE_ONLY = False

print(f"Subject file: {subjects_list_source}")
print(f"Dynamic FC folder: {IMG_FOLDER_IN_dyn_connec}")
print(f"Output folder: {OUTPUT_FOLDER}")
print(f"Group variable: {GROUP_VAR}")


# ==============================================================================
# 3. Helper Functions
# ==============================================================================


def clean_id(x):
    if pd.isna(x):
        return ""
    x = str(x).strip()
    if x.endswith(".0"):
        x = x[:-2]
    return x


def assign_group(x):
    x = pd.to_numeric(x, errors="coerce")
    if pd.isna(x):
        return np.nan
    return "maintain" if x >= 0 else "decrease"


def clean_filename(x):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(x))


def p_to_star(p):
    if pd.isna(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def get_network_name_from_roi(roi_name):
    parts = str(roi_name).split("_")
    if len(parts) > 2:
        return parts[2]
    return "Unknown"


def short_roi_label(roi_name):
    """
    Make compact ROI label for scatter plot x-axis.
    """
    roi_name = str(roi_name)
    roi_name = roi_name.replace("17Networks_", "")
    parts = roi_name.split("_")
    if len(parts) >= 3:
        return "_".join(parts[1:3])
    return roi_name[:30]


def fdr_correct_results(df, p_col="P_DTW", group_cols=None):
    """
    Add FDR correction.

    By default, apply FDR to P_DTW over the whole table.
    If group_cols is given, apply FDR separately within each group_cols combination.
    """
    df = df.copy()
    df["P_DTW_FDR"] = np.nan
    df["sig_uncorrected"] = df[p_col].apply(p_to_star)
    df["sig_fdr"] = ""

    if df.empty:
        return df

    if group_cols is None:
        p = pd.to_numeric(df[p_col], errors="coerce").values
        mask = np.isfinite(p)

        if mask.sum() > 0:
            _, p_fdr, _, _ = multipletests(p[mask], alpha=0.05, method="fdr_bh")
            df.loc[mask, "P_DTW_FDR"] = p_fdr
            df.loc[mask, "sig_fdr"] = [p_to_star(x) for x in p_fdr]

    else:
        for _, idx in df.groupby(group_cols).groups.items():
            idx = list(idx)
            p = pd.to_numeric(df.loc[idx, p_col], errors="coerce").values
            mask = np.isfinite(p)

            if mask.sum() > 0:
                _, p_fdr, _, _ = multipletests(p[mask], alpha=0.05, method="fdr_bh")
                valid_idx = np.asarray(idx)[mask]
                df.loc[valid_idx, "P_DTW_FDR"] = p_fdr
                df.loc[valid_idx, "sig_fdr"] = [p_to_star(x) for x in p_fdr]

    return df


def get_paired_indices(info_df, map_df):
    """
    Match baseline and follow-up sessions to npy indices.

    Returns:
        indices_s1
        indices_s2
        valid_mask
    """
    idx_sess1 = []
    idx_sess2 = []
    valid_mask = []

    for _, row in info_df.iterrows():
        sid = row["subj_id"]
        s1 = row["sess_id_1"]
        s2 = row["sess_id_2"]

        match1 = map_df[(map_df["subj_id"] == sid) & (map_df["session_id"] == s1)]
        match2 = map_df[(map_df["subj_id"] == sid) & (map_df["session_id"] == s2)]

        if not match1.empty and not match2.empty:
            idx_sess1.append(int(match1.iloc[0]["npy_index"]))
            idx_sess2.append(int(match2.iloc[0]["npy_index"]))
            valid_mask.append(True)
        else:
            valid_mask.append(False)

    return np.array(idx_sess1), np.array(idx_sess2), np.array(valid_mask, dtype=bool)


def calc_dtw_distance(ts1, ts2):
    """
    Safe DTW distance for two 1D arrays.
    """
    ts1 = np.asarray(ts1, dtype=np.double)
    ts2 = np.asarray(ts2, dtype=np.double)

    if np.any(~np.isfinite(ts1)) or np.any(~np.isfinite(ts2)):
        return np.nan

    try:
        return dtw.distance_fast(ts1, ts2)
    except Exception:
        return dtw.distance(ts1, ts2)


def plot_sig_scatter(
    glm_data,
    x_col,
    y_col,
    row,
    current_color,
    out_path,
):
    """
    Plot significant association scatter.
    """
    fig, ax = plt.subplots(figsize=(2.6, 2.6))

    sns.regplot(
        data=glm_data,
        x=x_col,
        y=y_col,
        color=current_color,
        ax=ax,
        scatter_kws={
            "s": 40,
            "alpha": 0.65,
            "edgecolor": "white",
        },
        line_kws={
            "linewidth": 2.5,
            "alpha": 0.9,
            "color": "black",
        },
        ci=95,
    )

    roi_label = short_roi_label(row["ROI_Name"])

    ax.set_xlabel(f"DTW Distance\n({roi_label})")
    ax.set_ylabel(PERF_LABELS.get(row["Performance_Metric"], row["Performance_Metric"]))
    ax.set_title("")

    if row["P_DTW"] < 0.001:
        p_txt = "$p$ < 0.001"
    else:
        p_txt = f"$p$ = {row['P_DTW']:.3f}"

    stats_text = f"$R^2$ = {row['R2']:.3f}\n" f"{p_txt}"

    ax.text(
        0.42,
        0.90,
        stats_text,
        transform=ax.transAxes,
        va="top",
        fontsize=9,
        bbox=dict(
            boxstyle="round,pad=0.3",
            fc="white",
            ec="none",
            alpha=0.70,
        ),
    )

    sns.despine(ax=ax)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close(fig)


# ==============================================================================
# 4. Load Static Data
# ==============================================================================

print("\nLoading atlas labels and subject tables...")

if atlas_label_fpath.exists():
    atlas_label = pd.read_csv(atlas_label_fpath, sep="\t", header=None)
    atlas_label.columns = ["name"]

    if "background" in str(atlas_label.iloc[0]["name"]).lower():
        atlas_label = atlas_label.iloc[1:].reset_index(drop=True)
else:
    print("Warning: Atlas labels not found. Use generic ROI labels.")
    atlas_label = pd.DataFrame({"name": [f"Region_{i+1}" for i in range(400)]})

atlas_label["network"] = atlas_label["name"].apply(get_network_name_from_roi)

subj_info_pd = pd.read_excel(subjects_list_source)
subj_map_df = pd.read_excel(file2read_excel_covar)

subj_map_df["npy_index"] = range(len(subj_map_df))

required_cols = ["subj_id", "sess_id_1", "sess_id_2", GROUP_VAR, "Age_change"]
missing_cols = [c for c in required_cols if c not in subj_info_pd.columns]
if missing_cols:
    raise ValueError(f"Missing required columns in subject table: {missing_cols}")

missing_perf_cols = [c for c in perf_columns if c not in subj_info_pd.columns]
if missing_perf_cols:
    raise ValueError(f"Missing performance columns: {missing_perf_cols}")

subj_info_pd["subj_id"] = subj_info_pd["subj_id"].apply(clean_id)
subj_info_pd["sess_id_1"] = subj_info_pd["sess_id_1"].apply(clean_id)
subj_info_pd["sess_id_2"] = subj_info_pd["sess_id_2"].apply(clean_id)

subj_map_df["subj_id"] = subj_map_df["subj_id"].apply(clean_id)
subj_map_df["session_id"] = subj_map_df["session_id"].apply(clean_id)

subj_info_pd[GROUP_VAR] = pd.to_numeric(subj_info_pd[GROUP_VAR], errors="coerce")
subj_info_pd["Age_change"] = pd.to_numeric(subj_info_pd["Age_change"], errors="coerce")

for col in perf_columns:
    subj_info_pd[col] = pd.to_numeric(subj_info_pd[col], errors="coerce")

subj_info_pd["Group"] = subj_info_pd[GROUP_VAR].apply(assign_group)
subj_info_pd = subj_info_pd[subj_info_pd["Group"].isin(GROUP_ORDER)].reset_index(
    drop=True
)

group_summary = (
    subj_info_pd.groupby("Group")
    .size()
    .reindex(GROUP_ORDER)
    .reset_index(name="N_subjects_in_table")
)

group_summary.to_excel(OUTPUT_FOLDER / "GroupSummary_recall_ACC_diff.xlsx", index=False)
group_summary.to_csv(
    OUTPUT_FOLDER / "GroupSummary_recall_ACC_diff.csv",
    index=False,
    encoding="utf-8-sig",
)

print("\nGroup summary:")
print(group_summary)


# ==============================================================================
# 5. Match paired NPY indices
# ==============================================================================

print("\nMatching baseline/follow-up NPY indices...")

indices_s1, indices_s2, valid_mask = get_paired_indices(subj_info_pd, subj_map_df)
subj_info_valid = subj_info_pd[valid_mask].reset_index(drop=True)

print(f"Valid paired subjects overall: {len(subj_info_valid)}")

valid_summary = (
    subj_info_valid.groupby("Group")
    .size()
    .reindex(GROUP_ORDER)
    .reset_index(name="N_valid_paired_subjects")
)

valid_summary.to_excel(OUTPUT_FOLDER / "ValidPairedSubjectSummary.xlsx", index=False)
valid_summary.to_csv(
    OUTPUT_FOLDER / "ValidPairedSubjectSummary.csv",
    index=False,
    encoding="utf-8-sig",
)

# Save the list of valid subjects
subj_info_valid.to_excel(
    OUTPUT_FOLDER / "ValidPairedSubjects_withGroup.xlsx", index=False
)
subj_info_valid.to_csv(
    OUTPUT_FOLDER / "ValidPairedSubjects_withGroup.csv",
    index=False,
    encoding="utf-8-sig",
)


# ==============================================================================
# 6. Main Processing Loop
# ==============================================================================

all_results = []
all_sig_results = []

for group_name in GROUP_ORDER:
    print("\n" + "=" * 80)
    print(f"Processing group: {group_name}")
    print("=" * 80)

    group_folder = OUTPUT_FOLDER / f"group-{group_name}"
    group_folder.mkdir(parents=True, exist_ok=True)

    plot_folder = group_folder / "scatter_plots_sig"
    plot_folder.mkdir(parents=True, exist_ok=True)

    group_idx = np.where(subj_info_valid["Group"].values == group_name)[0]

    if len(group_idx) < MIN_N:
        print(
            f"[WARNING] Too few valid paired subjects in group={group_name}: N={len(group_idx)}"
        )
        continue

    subj_group = subj_info_valid.iloc[group_idx].reset_index(drop=True)
    idx_s1_group = indices_s1[group_idx]
    idx_s2_group = indices_s2[group_idx]

    subj_group.to_excel(group_folder / f"SubjectList_{group_name}.xlsx", index=False)
    subj_group.to_csv(
        group_folder / f"SubjectList_{group_name}.csv",
        index=False,
        encoding="utf-8-sig",
    )

    for i_cereb_input in TARGET_ICS:
        print(f"\nProcessing group={group_name}, IC={i_cereb_input}...")

        current_color = IC_COLOR_MAP.get(i_cereb_input, COLOR_DEFAULT)

        file2read_npy = (
            Path(IMG_FOLDER_IN_dyn_connec)
            / f"SubjNum{n_subj_total}_dyn_connec_cerebIC{i_cereb_input}_RemoveCovar_Standardized.npy"
        )

        if not file2read_npy.exists():
            print(f"[WARNING] NPY file not found: {file2read_npy}")
            continue

        full_dyn_data = np.load(file2read_npy, mmap_mode="r")

        data_s1 = full_dyn_data[idx_s1_group]
        data_s2 = full_dyn_data[idx_s2_group]

        for stage_name, stage_slice in time_points_slice_options.items():
            print(f"  Stage: {stage_name}")

            d1_sliced = np.asarray(data_s1[:, stage_slice, :], dtype=np.double)
            d2_sliced = np.asarray(data_s2[:, stage_slice, :], dtype=np.double)

            n_subjects = d1_sliced.shape[0]
            n_rois = d1_sliced.shape[2]

            stage_results = []
            stage_sig_results = []

            for i_roi in tqdm(
                range(n_rois),
                leave=False,
                desc=f"{group_name} IC{i_cereb_input} {stage_name}",
            ):
                roi_name = atlas_label.iloc[i_roi]["name"]
                roi_network = atlas_label.iloc[i_roi]["network"]

                # --------------------------------------------------------------
                # 1. Calculate subject-level DTW distance
                # --------------------------------------------------------------
                dtw_distances = []

                for sub_idx in range(n_subjects):
                    ts1 = d1_sliced[sub_idx, :, i_roi]
                    ts2 = d2_sliced[sub_idx, :, i_roi]
                    dist = calc_dtw_distance(ts1, ts2)
                    dtw_distances.append(dist)

                temp_df = subj_group.copy()
                temp_df["dtw_dist"] = dtw_distances

                # --------------------------------------------------------------
                # 2. GLM: performance change ~ DTW + Age_change
                # --------------------------------------------------------------
                for perf_col in perf_columns:
                    temp_df["Y_perf"] = pd.to_numeric(
                        temp_df[perf_col],
                        errors="coerce",
                    ).abs()

                    glm_data = temp_df.dropna(
                        subset=["Y_perf", "dtw_dist", "Age_change"]
                    ).copy()

                    if len(glm_data) < MIN_N:
                        continue

                    try:
                        model = smf.ols(
                            "Y_perf ~ dtw_dist + Age_change",
                            data=glm_data,
                        ).fit()

                        if "dtw_dist" not in model.pvalues.index:
                            continue

                        p_val_dtw = model.pvalues["dtw_dist"]
                        t_val_dtw = model.tvalues["dtw_dist"]
                        slope_dtw = model.params["dtw_dist"]
                        r_squared = model.rsquared
                        r_squared_adj = model.rsquared_adj

                        result_row = {
                            "Group": group_name,
                            "N": int(model.nobs),
                            "IC_ID": i_cereb_input,
                            "IC_Name": IC_NAME_MAP.get(
                                i_cereb_input,
                                f"IC {i_cereb_input}",
                            ),
                            "Stage": stage_name,
                            "ROI_Index_0based": i_roi,
                            "ROI_Index_1based": i_roi + 1,
                            "ROI_Name": roi_name,
                            "Network": roi_network,
                            "Performance_Metric": perf_col,
                            "Performance_Label": PERF_LABELS.get(perf_col, perf_col),
                            "R2": r_squared,
                            "R2_adj": r_squared_adj,
                            "T_DTW": t_val_dtw,
                            "P_DTW": p_val_dtw,
                            "Slope_DTW": slope_dtw,
                            "Mean_DTW": np.nanmean(glm_data["dtw_dist"]),
                            "SD_DTW": np.nanstd(glm_data["dtw_dist"]),
                        }

                        stage_results.append(result_row)
                        all_results.append(result_row)

                        is_sig = p_val_dtw < PLOT_P_THRESHOLD
                        is_positive = t_val_dtw > 0

                        if is_sig and ((not PLOT_POSITIVE_ONLY) or is_positive):
                            stage_sig_results.append(result_row)
                            all_sig_results.append(result_row)

                            # --------------------------------------------------
                            # 3. Visualization for significant results
                            # --------------------------------------------------
                            file_stub = clean_filename(
                                f"{group_name}_IC{i_cereb_input}_{stage_name}_"
                                f"ROI{i_roi + 1}_{perf_col}"
                            )

                            fig_path = plot_folder / f"Scatter_{file_stub}.png"

                            plot_sig_scatter(
                                glm_data=glm_data,
                                x_col="dtw_dist",
                                y_col="Y_perf",
                                row=result_row,
                                current_color=current_color,
                                out_path=fig_path,
                            )

                            # Save the model summary
                            summary_path = plot_folder / f"GLM_summary_{file_stub}.txt"
                            with open(summary_path, "w", encoding="utf-8") as f:
                                f.write(model.summary().as_text())

                            if len(stage_sig_results) % 10 == 0:
                                gc.collect()

                    except Exception as e:
                        print(
                            f"[ERROR] group={group_name}, IC={i_cereb_input}, "
                            f"stage={stage_name}, ROI={i_roi}, perf={perf_col}: {e}"
                        )
                        plt.close("all")
                        continue

            # ------------------------------------------------------------------
            # 4. Save stage-level results
            # ------------------------------------------------------------------
            stage_results_df = pd.DataFrame(stage_results)

            if not stage_results_df.empty:
                n_tests_stage = n_rois * len(perf_columns)

                stage_results_df["P_DTW_Bonf"] = np.minimum(
                    stage_results_df["P_DTW"] * n_tests_stage,
                    1.0,
                )

                stage_results_df = fdr_correct_results(
                    stage_results_df,
                    p_col="P_DTW",
                    group_cols=None,
                )

                out_excel_all = (
                    group_folder
                    / f"All_GLM_DTW_{group_name}_CerebIC{i_cereb_input}_{stage_name}.xlsx"
                )
                out_csv_all = (
                    group_folder
                    / f"All_GLM_DTW_{group_name}_CerebIC{i_cereb_input}_{stage_name}.csv"
                )

                stage_results_df.to_excel(out_excel_all, index=False)
                stage_results_df.to_csv(
                    out_csv_all,
                    index=False,
                    encoding="utf-8-sig",
                )

                print(f"  Saved all results: {out_excel_all}")

                sig_df = stage_results_df[
                    (stage_results_df["P_DTW"] < PLOT_P_THRESHOLD)
                    & (stage_results_df["T_DTW"] > 0 if PLOT_POSITIVE_ONLY else True)
                ].copy()

                out_excel_sig = (
                    group_folder
                    / f"Sig_GLM_DTW_{group_name}_CerebIC{i_cereb_input}_{stage_name}.xlsx"
                )
                out_csv_sig = (
                    group_folder
                    / f"Sig_GLM_DTW_{group_name}_CerebIC{i_cereb_input}_{stage_name}.csv"
                )

                sig_df.to_excel(out_excel_sig, index=False)
                sig_df.to_csv(
                    out_csv_sig,
                    index=False,
                    encoding="utf-8-sig",
                )

                print(
                    f"  Significant results: {len(sig_df)} " f"(p < {PLOT_P_THRESHOLD})"
                )
                print(f"  Saved significant results: {out_excel_sig}")

            else:
                print(
                    f"  No valid GLM results for group={group_name}, "
                    f"IC={i_cereb_input}, stage={stage_name}"
                )

        del full_dyn_data
        gc.collect()


# ==============================================================================
# 7. Save merged results across all groups
# ==============================================================================

print("\nSaving merged results...")

all_results_df = pd.DataFrame(all_results)
all_sig_results_df = pd.DataFrame(all_sig_results)

if not all_results_df.empty:
    # Run a global FDR again over all results for an overview
    all_results_df["P_DTW_Bonf_global"] = np.minimum(
        all_results_df["P_DTW"] * len(all_results_df),
        1.0,
    )

    all_results_df = fdr_correct_results(
        all_results_df,
        p_col="P_DTW",
        group_cols=None,
    )

    all_results_xlsx = OUTPUT_FOLDER / "All_GLM_DTW_Results_MaintainDecrease.xlsx"
    all_results_csv = OUTPUT_FOLDER / "All_GLM_DTW_Results_MaintainDecrease.csv"

    all_results_df.to_excel(all_results_xlsx, index=False)
    all_results_df.to_csv(
        all_results_csv,
        index=False,
        encoding="utf-8-sig",
    )

    print(f"Saved merged all results: {all_results_xlsx}")
else:
    print("[WARNING] No merged all results generated.")

if not all_sig_results_df.empty:
    # Re-filter from all_results_df to keep the global FDR / Bonferroni information
    if not all_results_df.empty:
        all_sig_results_df = all_results_df[
            (all_results_df["P_DTW"] < PLOT_P_THRESHOLD)
            & (all_results_df["T_DTW"] > 0 if PLOT_POSITIVE_ONLY else True)
        ].copy()

    all_sig_xlsx = OUTPUT_FOLDER / "Sig_GLM_DTW_Results_MaintainDecrease_p0001.xlsx"
    all_sig_csv = OUTPUT_FOLDER / "Sig_GLM_DTW_Results_MaintainDecrease_p0001.csv"

    all_sig_results_df.to_excel(all_sig_xlsx, index=False)
    all_sig_results_df.to_csv(
        all_sig_csv,
        index=False,
        encoding="utf-8-sig",
    )

    print(f"Saved merged significant results: {all_sig_xlsx}")
else:
    print("[INFO] No significant results found.")


# ==============================================================================
# 8. Summary tables
# ==============================================================================

print("\nGenerating summary tables...")

summary_rows = []

if not all_results_df.empty:
    for group_name in GROUP_ORDER:
        for ic in TARGET_ICS:
            for stage in time_points_slice_options.keys():
                d = all_results_df[
                    (all_results_df["Group"] == group_name)
                    & (all_results_df["IC_ID"] == ic)
                    & (all_results_df["Stage"] == stage)
                ]

                if d.empty:
                    continue

                summary_rows.append(
                    {
                        "Group": group_name,
                        "IC_ID": ic,
                        "IC_Name": IC_NAME_MAP.get(ic, f"IC {ic}"),
                        "Stage": stage,
                        "N_tests": len(d),
                        "N_unc_p_lt_0p001_t_positive": int(
                            ((d["P_DTW"] < 0.001) & (d["T_DTW"] > 0)).sum()
                        ),
                        "N_unc_p_lt_0p001_t_negative": int(
                            ((d["P_DTW"] < 0.001) & (d["T_DTW"] < 0)).sum()
                        ),
                        "N_fdr_p_lt_0p05": int(
                            (
                                pd.to_numeric(d["P_DTW_FDR"], errors="coerce") < 0.05
                            ).sum()
                        ),
                        "N_bonf_global_p_lt_0p05": int(
                            (
                                pd.to_numeric(
                                    d["P_DTW_Bonf_global"],
                                    errors="coerce",
                                )
                                < 0.05
                            ).sum()
                        ),
                    }
                )

summary_df = pd.DataFrame(summary_rows)

summary_xlsx = OUTPUT_FOLDER / "Summary_DTW_GLM_MaintainDecrease.xlsx"
summary_csv = OUTPUT_FOLDER / "Summary_DTW_GLM_MaintainDecrease.csv"

summary_df.to_excel(summary_xlsx, index=False)
summary_df.to_csv(
    summary_csv,
    index=False,
    encoding="utf-8-sig",
)

print(f"Saved summary: {summary_xlsx}")


# ==============================================================================
# 9. Save run report
# ==============================================================================

report = f"""
DTW dynamic FC vs behavioral change GLM analysis by maintain/decrease group

Input subject file:
{subjects_list_source}

Dynamic FC folder:
{IMG_FOLDER_IN_dyn_connec}

Output folder:
{OUTPUT_FOLDER}

Group variable:
{GROUP_VAR}

Group definition:
maintain: {GROUP_VAR} >= 0
decrease: {GROUP_VAR} < 0

Group summary:
{group_summary.to_string(index=False)}

Valid paired subject summary:
{valid_summary.to_string(index=False)}

Target ICs:
{TARGET_ICS}

Stages:
{list(time_points_slice_options.keys())}

Behavior metrics:
{perf_columns}

Model:
behavior_change ~ dtw_dist + Age_change

Minimum N:
{MIN_N}

Significant plot criterion:
p_DTW < {PLOT_P_THRESHOLD}
positive-only: {PLOT_POSITIVE_ONLY}

Correction:
Each group/IC/stage all-result file contains:
    P_DTW_Bonf = Bonferroni correction within that group x IC x stage
                 across n_rois x n_behavior_metrics tests
    P_DTW_FDR = FDR correction within that group x IC x stage
Merged all-result file contains:
    P_DTW_Bonf_global = Bonferroni correction across all tests in merged table
    P_DTW_FDR = global FDR correction across all tests in merged table

Main output files:
1. GroupSummary_recall_ACC_diff.xlsx
2. ValidPairedSubjectSummary.xlsx
3. group-maintain/
4. group-decrease/
5. All_GLM_DTW_Results_MaintainDecrease.xlsx
6. Sig_GLM_DTW_Results_MaintainDecrease_p0001.xlsx
7. Summary_DTW_GLM_MaintainDecrease.xlsx
"""

report_file = OUTPUT_FOLDER / "DTW_GLM_MaintainDecrease_Report.txt"
with open(report_file, "w", encoding="utf-8") as f:
    f.write(report)

print(f"Saved report: {report_file}")

gc.collect()

print("\n" + "=" * 80)
print("Processing complete.")
print(f"Results saved in:\n{OUTPUT_FOLDER}")
print("=" * 80)
