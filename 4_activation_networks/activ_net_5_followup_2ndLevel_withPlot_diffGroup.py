#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Script: Grouped Longitudinal 2nd-Level Activation & Visualization

Purpose:
    1. Split subjects into two groups based on recall_ACC_diff:
        - maintain: recall_ACC_diff >= 0
        - decrease: recall_ACC_diff < 0

    2. For each group separately:
        - Calculate 2nd-level activation Z-scores using Nilearn GLM.
        - Baseline: sess_id_1
        - Follow-up: sess_id_2
        - Recompute two-sided p-values directly from Z-scores.
        - Save Z, P_from_Z, Nilearn raw P, and significance tables.
        - Plot Nature-style heatmaps for target ICs.

Important fix:
    To avoid inconsistent display such as "0.00*",
    significance stars are based on:
        p_from_z < 0.05 AND abs(z) >= 1.96

    The p-values used for plotting and significance tables are recomputed from Z:
        p_from_z = 2 * norm.sf(abs(z))
"""

import re
import shutil
from pathlib import Path

import pandas as pd
import numpy as np
from scipy import stats

from nilearn.glm.second_level import SecondLevelModel
import nibabel as nib

import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

from viz import pcolors
from utils_data import check_cwd

# ==============================================================================
# 1. Configuration & Styling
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
        "font.sans-serif": ["Arial", "Helvetica"],
        "font.size": 12,
        "axes.labelsize": 12,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "figure.dpi": 300,
        "savefig.bbox": "tight",
    }
)

# Whether to delete the group output folder each run to force recomputation.
FORCE_CLEAN_GROUP_OUTPUT = False

# Significance threshold.
ALPHA = 0.05
Z_THRESHOLD_TWO_SIDED_005 = stats.norm.isf(ALPHA / 2.0)  # approximately 1.95996


# ==============================================================================
# 2. Paths & Parameters
# ==============================================================================

check_cwd()

folder_psy = Path("../psydata_batteries/")

fname_in = (
    "final_subj_EM_all_1212_complete_info_update20251016_merged_preproc_paired_py_"
    "Old50_dataNum913_with_criterion_followup_SubjNum78_change_maxdiff.xlsx"
)

out_endfix = fname_in.split("_preproc_paired_py_")[-1].replace(".xlsx", "")

subj_info_pd = pd.read_excel(folder_psy / fname_in)
print(f"Input file: {fname_in}")


# ------------------------------------------------------------------------------
# Covariate filtering
# ------------------------------------------------------------------------------

covar_list = ["Gender", "Age_Baseline", "EDUTotal"]

if "Gender" in subj_info_pd.columns:
    subj_info_pd["Gender"] = pd.to_numeric(subj_info_pd["Gender"], errors="coerce")
    subj_info_pd["Gender"] = subj_info_pd["Gender"].replace({2: -1})

for col in [
    "Age_Baseline",
    "EDUTotal",
    "recall_ACC_diff",
    "subj_id",
    "sess_id_1",
    "sess_id_2",
]:
    if col in subj_info_pd.columns:
        subj_info_pd[col] = pd.to_numeric(subj_info_pd[col], errors="coerce")

required_cols = covar_list + ["recall_ACC_diff", "subj_id", "sess_id_1", "sess_id_2"]

nan_indices = subj_info_pd[required_cols].isna().any(axis=1)

if nan_indices.any():
    subj_info_pd = subj_info_pd[~nan_indices].reset_index(drop=True)
    print(
        f"{pcolors.WarnRed}"
        f"Dropped subjects with missing covariates, IDs, sessions, or recall_ACC_diff."
        f"{pcolors.EndC}"
    )

subj_info_pd["subj_id"] = subj_info_pd["subj_id"].astype(int)
subj_info_pd["sess_id_1"] = subj_info_pd["sess_id_1"].astype(int)
subj_info_pd["sess_id_2"] = subj_info_pd["sess_id_2"].astype(int)

print(f"{pcolors.OkPurple}Subjects for analysis: {len(subj_info_pd)}{pcolors.EndC}")


# ------------------------------------------------------------------------------
# DictLearn paths
# ------------------------------------------------------------------------------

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

IMG_FOLDER_OUT_HEATMAP_ROOT = (
    IMG_FOLDER_OUT / f"con_2nd_{out_endfix}_heatmap_recallACC_grouped/"
)
IMG_FOLDER_OUT_HEATMAP_ROOT.mkdir(parents=True, exist_ok=True)

affine_ref = np.eye(4)


# ==============================================================================
# 3. Mappings & Settings
# ==============================================================================

TARGET_IC_KEYS = ["IC_26", "IC_37", "IC_15"]
ALL_IC_KEYS = [f"IC_{i + 1}" for i in range(n_comp)]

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


# ------------------------------------------------------------------------------
# IC rename mapping
# ------------------------------------------------------------------------------

reorder_fpath = Path(
    f"./figures/combine_cereb_net_plots_reorder_"
    f"DictLearn_comp{n_comp}_spars{spars_alpha}_numImg{N_images_DL}_"
    f"fitted_Cerebellum_statMap_epoch{n_epochs}_batch{n_batches}_seed{random_state}.xlsx"
)

ic_rename_map = {}

if reorder_fpath.exists():
    print(
        f"{pcolors.OkBlue}Loading IC mapping from: "
        f"{reorder_fpath.name}{pcolors.EndC}"
    )
    map_df = pd.read_excel(reorder_fpath)
    if "raw" in map_df.columns and "new" in map_df.columns:
        for _, row in map_df.iterrows():
            if pd.isna(row["new"]):
                continue
            old_name = f"IC_{int(row['raw'])}"
            new_name = f"Net {int(row['new'])}"
            ic_rename_map[old_name] = new_name
    else:
        print("Warning: Excel columns 'raw'/'new' missing.")
else:
    print(
        f"{pcolors.WarnRed}Mapping file not found. Using default IC names."
        f"{pcolors.EndC}"
    )


# ------------------------------------------------------------------------------
# Network name override map (applied after the IC -> Net numbering map).
# ------------------------------------------------------------------------------

net_name_override = {
    "Net 2": "Monitoring",
    "Net 35": "Default-mode",
    "Net 46": "Evaluation",
}

# ==============================================================================
# 4. Helper Functions
# ==============================================================================


def get_read_csv_suffix(contrast_name):
    if "encoding" in contrast_name or "recognition" in contrast_name:
        return "Encoding_Retrieval"
    elif "Retrieval_" in contrast_name:
        return "Old_New"
    elif "HandMove" in contrast_name:
        return "HandMove_Left1_Right4"
    else:
        return None


def p_from_z_two_sided(z_values):
    """
    Convert signed Z-scores to two-sided p-values.

    This is used as the official p-value for plotting and significance tables
    to guarantee consistency between Z and p.
    """
    z_values = np.asarray(z_values, dtype=float)
    p_values = np.full_like(z_values, np.nan, dtype=float)

    finite_mask = np.isfinite(z_values)
    p_values[finite_mask] = 2.0 * stats.norm.sf(np.abs(z_values[finite_mask]))

    return p_values


def safe_star_label(z_val, p_val):
    """
    Return annotation text.

    A star is only added when both conditions hold:
        p < 0.05
        abs(z) >= 1.96

    This prevents impossible labels such as 0.00*.
    """
    if pd.isna(z_val):
        return ""

    if (
        pd.notna(p_val)
        and p_val < ALPHA
        and np.isfinite(z_val)
        and abs(z_val) >= Z_THRESHOLD_TWO_SIDED_005
    ):
        return f"{z_val:.2f}*"

    return f"{z_val:.2f}"


def check_z_p_consistency(df_z, df_p, label, output_folder):
    """
    Check whether any p<0.05 but abs(z)<1.96 exists.
    This should not happen when p is computed from z.
    """
    records = []

    common_rows = [r for r in df_z.index if r in df_p.index]
    common_cols = [c for c in df_z.columns if c in df_p.columns]

    for r in common_rows:
        for c in common_cols:
            z_val = df_z.loc[r, c]
            p_val = df_p.loc[r, c]

            if pd.notna(z_val) and pd.notna(p_val):
                if p_val < ALPHA and abs(z_val) < Z_THRESHOLD_TWO_SIDED_005:
                    records.append(
                        {
                            "session": label,
                            "IC": r,
                            "contrast": c,
                            "z": z_val,
                            "p": p_val,
                            "issue": "p<0.05 but abs(z)<1.96",
                        }
                    )

    if len(records) > 0:
        warn_df = pd.DataFrame(records)
        warn_path = output_folder / f"WARNING_Z_P_Inconsistency_{label}.csv"
        warn_df.to_csv(warn_path, index=False, encoding="utf-8-sig")
        print(
            f"{pcolors.WarnRed}Warning: Z/P inconsistency detected. "
            f"Saved to {warn_path}{pcolors.EndC}"
        )
    else:
        print(f"    Z/P consistency check passed for {label}.")


# ==============================================================================
# 5. Calculation Logic
# ==============================================================================


def process_session(subj_info_group, session_col, output_suffix, output_folder):
    """
    Reads data, creates pseudo NIfTI images, runs GLM,
    returns DataFrames of Z-scores and p-values.

    Official p-values are recomputed from Z-scores:
        p_from_z = two-sided normal p-value

    Nilearn raw p-values are saved separately for quality checking.
    """
    print(
        f"\n{pcolors.OkYellow}Processing Session: "
        f"{output_suffix} ({session_col}){pcolors.EndC}"
    )

    results_z_df = []
    results_p_from_z_df = []
    results_p_nilearn_raw_df = []

    design_df_base = subj_info_group.copy()
    design_df_base["subject_label"] = design_df_base["subj_id"].astype(str)

    missing_records = []

    for which_con in con_list:
        read_csv_name = get_read_csv_suffix(which_con)
        if not read_csv_name:
            continue

        which_con_name_clean = re.sub(r"con_\d_", "", which_con)

        img_objects = []
        valid_indices = []

        for idx, row in design_df_base.iterrows():
            subj_id = int(row["subj_id"])
            sess_id = int(row[session_col])
            subj_folder = f"sub-{subj_id}"

            directory = IMG_FOLDER_IN / subj_folder
            pattern = f"{subj_folder}_*{sess_id}*_{read_csv_name}_z_map.csv"

            try:
                fpath = next(directory.glob(pattern))
                df_activ = pd.read_csv(fpath, index_col=0)

                if which_con_name_clean in df_activ.columns:
                    vals = pd.to_numeric(
                        df_activ[which_con_name_clean],
                        errors="coerce",
                    ).values

                    if len(vals) == n_comp and np.isfinite(vals).all():
                        img_data = vals.reshape((n_comp, 1, 1))
                        nii = nib.Nifti1Image(img_data, affine_ref)
                        img_objects.append(nii)
                        valid_indices.append(idx)
                    else:
                        missing_records.append(
                            {
                                "subj_id": subj_id,
                                "session": output_suffix,
                                "contrast": which_con,
                                "reason": "invalid length or non-finite values",
                            }
                        )
                else:
                    missing_records.append(
                        {
                            "subj_id": subj_id,
                            "session": output_suffix,
                            "contrast": which_con,
                            "reason": f"missing column {which_con_name_clean}",
                        }
                    )

            except StopIteration:
                missing_records.append(
                    {
                        "subj_id": subj_id,
                        "session": output_suffix,
                        "contrast": which_con,
                        "reason": "file not found",
                        "pattern": str(directory / pattern),
                    }
                )
            except Exception as e:
                missing_records.append(
                    {
                        "subj_id": subj_id,
                        "session": output_suffix,
                        "contrast": which_con,
                        "reason": repr(e),
                    }
                )

        n_samples = len(img_objects)

        if n_samples > 10:
            current_design_df = design_df_base.loc[valid_indices].reset_index(drop=True)
            design_matrix = pd.DataFrame(np.ones(n_samples), columns=["intercept"])

            try:
                model = SecondLevelModel(n_jobs=1)
                model.fit(
                    img_objects,
                    design_matrix=design_matrix,
                    confounds=current_design_df[covar_list + ["subject_label"]],
                )

                res_map = model.compute_contrast("intercept", output_type="all")

                z_vector = res_map["z_score"].get_fdata().flatten()
                p_vector_nilearn_raw = res_map["p_value"].get_fdata().flatten()

                # Critical fix:
                # Official p-values are recomputed from Z-scores.
                p_vector_from_z = p_from_z_two_sided(z_vector)

                s_z = pd.Series(z_vector, index=ALL_IC_KEYS, name=which_con)
                s_p_from_z = pd.Series(
                    p_vector_from_z,
                    index=ALL_IC_KEYS,
                    name=which_con,
                )
                s_p_nilearn_raw = pd.Series(
                    p_vector_nilearn_raw,
                    index=ALL_IC_KEYS,
                    name=which_con,
                )

                results_z_df.append(s_z)
                results_p_from_z_df.append(s_p_from_z)
                results_p_nilearn_raw_df.append(s_p_nilearn_raw)

                print(
                    f"    {which_con}: N={n_samples}, "
                    f"Z range=({np.nanmin(z_vector):.3f}, {np.nanmax(z_vector):.3f})"
                )

            except Exception as e:
                print(f"    Error fitting GLM for {which_con}: {e}")

        else:
            print(f"    Insufficient data for {which_con} ({n_samples})")

    if len(missing_records) > 0:
        missing_df = pd.DataFrame(missing_records)
        missing_path = output_folder / f"MissingLog_{output_suffix}.csv"
        missing_df.to_csv(missing_path, index=False, encoding="utf-8-sig")
        print(f"    Missing log saved: {missing_path}")

    if results_z_df:
        df_all_z = pd.concat(results_z_df, axis=1)
        df_all_p_from_z = pd.concat(results_p_from_z_df, axis=1)
        df_all_p_nilearn_raw = pd.concat(results_p_nilearn_raw_df, axis=1)

        # Save Z table
        save_path_z = output_folder / f"Activation_Z_Values_Raw_{output_suffix}.csv"
        df_all_z.to_csv(save_path_z)
        print(f"    Saved Raw Z Table: {save_path_z}")

        # Save official P table, computed from Z
        save_path_p = output_folder / f"Activation_P_Values_Raw_{output_suffix}.csv"
        df_all_p_from_z.to_csv(save_path_p)
        print(f"    Saved P Table computed from Z: {save_path_p}")

        # Save Nilearn original P table for inspection only
        save_path_p_nilearn = (
            output_folder / f"Activation_P_Values_NilearnRaw_{output_suffix}.csv"
        )
        df_all_p_nilearn_raw.to_csv(save_path_p_nilearn)
        print(f"    Saved Nilearn raw P Table for QC: {save_path_p_nilearn}")

        # Save significance table based on consistent Z and P_from_Z
        save_path_sig = (
            output_folder / f"Activation_Significant_05_Raw_{output_suffix}.csv"
        )
        df_all_sig = (
            (df_all_p_from_z < ALPHA) & (df_all_z.abs() >= Z_THRESHOLD_TWO_SIDED_005)
        ).astype(int)

        df_all_sig.to_csv(save_path_sig)
        print(f"    Saved Significance Table: {save_path_sig}")

        # Consistency check
        check_z_p_consistency(
            df_z=df_all_z,
            df_p=df_all_p_from_z,
            label=output_suffix,
            output_folder=output_folder,
        )

        return df_all_z, df_all_p_from_z

    else:
        return None, None


# ==============================================================================
# 6. Visualization
# ==============================================================================


def plot_formatted_heatmap(
    df_data,
    title_str,
    filename_suffix,
    output_folder,
    df_p=None,
):
    """
    Formats the data and plots the heatmap.

    Star rule:
        p < 0.05 AND abs(z) >= 1.96

    This prevents labels such as 0.00*.
    """
    if df_data is None or df_data.empty:
        return

    df_plot = df_data.rename(columns=condition_map)

    if df_p is not None and not df_p.empty:
        df_p_plot = df_p.rename(columns=condition_map)
    else:
        df_p_plot = None

    valid_cols = [c for c in condition_order if c in df_plot.columns]
    df_plot = df_plot[valid_cols]

    if df_p_plot is not None:
        df_p_plot = df_p_plot[valid_cols]

    current_targets = [ic for ic in TARGET_IC_KEYS if ic in df_plot.index]

    if not current_targets:
        print("    No target ICs found in data.")
        return

    df_plot = df_plot.loc[current_targets]

    if df_p_plot is not None:
        df_p_plot = df_p_plot.loc[current_targets]

    if ic_rename_map:
        df_plot = df_plot.rename(index=ic_rename_map)
        if df_p_plot is not None:
            df_p_plot = df_p_plot.rename(index=ic_rename_map)

    # Apply network name override.
    df_plot = df_plot.rename(index=net_name_override)
    if df_p_plot is not None:
        df_p_plot = df_p_plot.rename(index=net_name_override)

    # Build significance mask and text annotation.
    if df_p_plot is not None:
        annot_labels = np.empty_like(df_plot.values, dtype=object)
        mask = np.zeros_like(df_plot.values, dtype=bool)

        for i in range(df_plot.shape[0]):
            for j in range(df_plot.shape[1]):
                z_val = df_plot.values[i, j]
                p_val = df_p_plot.values[i, j]
                annot_labels[i, j] = safe_star_label(z_val, p_val)

                # Non-significant -> mask True (shown with white background).
                if not (
                    pd.notna(p_val)
                    and p_val < ALPHA
                    and np.isfinite(z_val)
                    and abs(z_val) >= Z_THRESHOLD_TWO_SIDED_005
                ):
                    mask[i, j] = True
    else:
        annot_labels = None
        mask = None

    plt.figure(figsize=(6, 3))

    # Draw heatmap colors with the mask first (non-significant cells stay white).
    ax = sns.heatmap(
        df_plot,
        cmap=nature_divergent_cmap,
        center=0,
        vmin=-4,
        vmax=4,
        annot=False if df_p_plot is not None else True,
        fmt="" if df_p_plot is not None else ".2f",
        mask=mask,
        linewidths=1,
        linecolor="white",
        cbar_kws={"label": "Z-score", "fraction": 0.046, "pad": 0.04},
        square=True,
    )

    # Overlay text on every cell (both significant and non-significant show values).
    if annot_labels is not None:
        for i in range(df_plot.shape[0]):
            for j in range(df_plot.shape[1]):
                text = annot_labels[i, j]
                if text:
                    ax.text(
                        j + 0.5,
                        i + 0.5,
                        text,
                        ha="center",
                        va="center",
                        fontsize=12,
                    )

    ax.set_xticklabels(df_plot.columns, rotation=30, ha="right")
    ax.set_yticklabels(df_plot.index, rotation=0)
    ax.set_xlabel("Task conditions")
    ax.set_ylabel("")

    # Set colorbar ticks.
    cbar = ax.collections[0].colorbar
    cbar.set_ticks([-3, 0, 3])
    cbar.set_ticklabels(["-3", "0", "3"])

    plt.tight_layout()

    save_path = output_folder / f"Heatmap_{filename_suffix}.png"
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"  -> Heatmap saved: {save_path}")


# ==============================================================================
# 7. Group-wise Main Execution
# ==============================================================================


def run_one_group(subj_info_group, group_name, group_rule_label):
    """
    Run baseline/follow-up 2nd-level GLM and heatmap plotting
    for one behavioral-change group.
    """
    n_group = len(subj_info_group)

    output_folder = (
        IMG_FOLDER_OUT_HEATMAP_ROOT
        / f"group-{group_name}_{group_rule_label}_N{n_group}"
    )

    # Critical fix:
    # Remove old outputs to avoid mixing old Z/P CSVs with newly calculated results.
    if FORCE_CLEAN_GROUP_OUTPUT and output_folder.exists():
        print(
            f"{pcolors.WarnRed}Removing old output folder for clean recomputation: "
            f"{output_folder}{pcolors.EndC}"
        )
        shutil.rmtree(output_folder)

    output_folder.mkdir(parents=True, exist_ok=True)

    subj_info_group.to_csv(
        output_folder / f"SubjectList_{group_name}_N{n_group}.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\n" + "=" * 90)
    print(f"Group: {group_name}")
    print(f"Rule : {group_rule_label}")
    print(f"N    : {n_group}")
    print(f"Out  : {output_folder}")
    print("=" * 90)

    # --------------------------------------------------------------------------
    # Recompute Baseline and Follow-up
    # --------------------------------------------------------------------------
    df_base, df_base_p = process_session(
        subj_info_group=subj_info_group,
        session_col="sess_id_1",
        output_suffix="baseline",
        output_folder=output_folder,
    )

    df_follow, df_follow_p = process_session(
        subj_info_group=subj_info_group,
        session_col="sess_id_2",
        output_suffix="followup",
        output_folder=output_folder,
    )

    # --------------------------------------------------------------------------
    # Visualization only from current in-memory results
    # No fallback reading old CSVs.
    # --------------------------------------------------------------------------
    print(
        f"\n{pcolors.OkBlue}Generating Visualizations for {group_name}..."
        f"{pcolors.EndC}"
    )

    if df_base is not None:
        plot_formatted_heatmap(
            df_base,
            f"Baseline | {group_name} N={n_group}",
            "baseline",
            output_folder=output_folder,
            df_p=df_base_p,
        )
    else:
        print(f"{pcolors.WarnRed}No baseline result for {group_name}.{pcolors.EndC}")

    if df_follow is not None:
        plot_formatted_heatmap(
            df_follow,
            f"Follow-up | {group_name} N={n_group}",
            "followup",
            output_folder=output_folder,
            df_p=df_follow_p,
        )
    else:
        print(f"{pcolors.WarnRed}No follow-up result for {group_name}.{pcolors.EndC}")


if __name__ == "__main__":

    # --------------------------------------------------------------------------
    # Split groups
    # --------------------------------------------------------------------------
    df_maintain = subj_info_pd[subj_info_pd["recall_ACC_diff"] >= 0].reset_index(
        drop=True
    )
    df_decrease = subj_info_pd[subj_info_pd["recall_ACC_diff"] < 0].reset_index(
        drop=True
    )

    group_summary = pd.DataFrame(
        {
            "group": ["maintain", "decrease"],
            "rule": ["recall_ACC_diff >= 0", "recall_ACC_diff < 0"],
            "N": [len(df_maintain), len(df_decrease)],
        }
    )

    group_summary.to_csv(
        IMG_FOLDER_OUT_HEATMAP_ROOT / "GroupSummary_recall_ACC_diff.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\nGroup summary:")
    print(group_summary)

    # --------------------------------------------------------------------------
    # Run group-wise recomputation
    # --------------------------------------------------------------------------
    if len(df_maintain) > 0:
        run_one_group(
            subj_info_group=df_maintain,
            group_name="maintain",
            group_rule_label="recallACCdiff_ge0",
        )
    else:
        print(f"{pcolors.WarnRed}Maintain group is empty. Skipped.{pcolors.EndC}")

    if len(df_decrease) > 0:
        run_one_group(
            subj_info_group=df_decrease,
            group_name="decrease",
            group_rule_label="recallACCdiff_lt0",
        )
    else:
        print(f"{pcolors.WarnRed}Decrease group is empty. Skipped.{pcolors.EndC}")

    print("\nDone.")
    print(f"All outputs saved under: {IMG_FOLDER_OUT_HEATMAP_ROOT}")
