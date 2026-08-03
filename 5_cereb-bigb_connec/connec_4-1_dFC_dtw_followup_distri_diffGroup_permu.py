#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Longitudinal paired DTW permutation analysis + distribution screening.

Integrated workflow:
1. Read longitudinal paired subject information.
2. Split by GROUP_VAR:
   - maintain: recall_ACC_diff >= 0
   - decrease: recall_ACC_diff < 0
3. For each group / cereb IC / window / stage:
   - Compute baseline vs follow-up paired DTW.
   - Run a permutation test for each ROI / connection.
   - Permutation scheme:
       Fix baseline, shuffle within-subject follow-up pairing.
       Observed statistic = DTW median of baseline_i vs follow_i.
       Permuted statistic = DTW median of baseline_i vs randomly permuted follow_j.
       p_perm_upper = P(perm_stat >= obs_stat).
4. Two-sided screening of the dtw_median_observed distribution over 400 ROIs / connections:
   - dtw_distribution_p_two_sided < 0.05
   - equivalent to mean +/- 1.96 * sd
5. Final screening:
   - dtw_distribution_p_two_sided < 0.05
   - p_perm_upper < 0.05
6. Save:
   - Raw permutation result CSV.
   - DTW distribution figure PNG.
   - Jointly significant *_sig.csv, in a format directly reusable by the imaging ROI extraction code.

Output directory:
    results_5_dyn_connec_dtw_longitudinal_distribution_data_by_{GROUP_VAR}_permutation/

Where:
    raw_tables/      Raw permutation results.
    sig_tables/      Final significant results, used directly by the nii extraction code.
    figures/         DTW median distribution figures.
    paired_info/     Paired subject mapping information per group.
    dtw_matrices/    Optional subject x connection DTW matrices.
"""

from pathlib import Path
import os
import json
import re

import numpy as np
import pandas as pd
from tqdm import tqdm
from dtaidistance import dtw
from scipy.stats import norm

import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns

# =============================================================================
# 0. Working directory
# =============================================================================
if Path.cwd().parent.name == "code_py":
    os.chdir(Path.cwd().parent)


# =============================================================================
# 1. Parameters
# =============================================================================

GROUP_VAR = "recall_ACC_diff"
GROUP_ORDER = ["maintain", "decrease"]

subjects_list_source = (
    "../psydata_batteries/"
    "final_subj_EM_all_1212_complete_info_update20251016_merged_preproc_paired_py_"
    "Old50_dataNum913_with_criterion_followup_SubjNum78_change_maxdiff.xlsx"
)

IMG_FOLDER_IN_cereb = Path(
    "../DATA_cereb_bigbrain_dyn_connec_"
    "DictLearn_comp50_spars55_fitted_"
    "Cerebellum_statMap_epoch50_batch20_seed42/"
)

brain_atlas_name = "schaefer_2018_400Parcels_17Networks"

step_size = 1
window_size_list = [12]

n_subj = 887
CEREB_IC_LIST = [26, 37, 15]

MERGE_ON = ["subj_id", "session_id"]

N_PERM = 5000
RANDOM_SEED = 42
rng = np.random.default_rng(RANDOM_SEED)

P_DIST_ALPHA = 0.05
P_PERM_ALPHA = 0.05
Z_TWOSIDED = norm.ppf(1 - P_DIST_ALPHA / 2)

SAVE_DTW_MATRIX = True

RESULT_DIR = Path(
    f"results_5_dyn_connec_dtw_longitudinal_distribution_data_by_{GROUP_VAR}_permutation"
)
RAW_DIR = RESULT_DIR / "raw_tables"
SIG_DIR = RESULT_DIR / "sig_tables"
FIG_DIR = RESULT_DIR / "figures"
PAIR_DIR = RESULT_DIR / "paired_info"
DTW_MAT_DIR = RESULT_DIR / "dtw_matrices"

for d in [RESULT_DIR, RAW_DIR, SIG_DIR, FIG_DIR, PAIR_DIR, DTW_MAT_DIR]:
    d.mkdir(parents=True, exist_ok=True)


# =============================================================================
# 2. Basic functions
# =============================================================================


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


def safe_filename(text, max_len=180):
    text = str(text)
    text = re.sub(r"[^\w\-.]+", "_", text)
    text = re.sub(r"_+", "_", text)
    text = text.strip("_")
    return text[:max_len]


def make_stage_slices(window_size):
    return {
        "Encoding": slice(0, 144 - window_size + 1, 1),
        "Retrieval": slice(144 + 6, 283, 1),
    }


def iqr(x):
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan
    return np.percentile(x, 75) - np.percentile(x, 25)


def read_atlas_label(brain_atlas_name):
    atlas_label_fpath = (
        Path(f"../DATA_time_series_{brain_atlas_name}/")
        / "ROIs_plot"
        / f"{brain_atlas_name}_atlas_labels.txt"
    )

    if not atlas_label_fpath.exists():
        print(f"Atlas label file not found: {atlas_label_fpath}")
        return None

    atlas_label = pd.read_csv(atlas_label_fpath, sep="\t", header=None)
    atlas_label.columns = ["atlas_region_name"]

    if "background" in str(atlas_label.iloc[0]["atlas_region_name"]).lower():
        atlas_label = atlas_label.iloc[1:].reset_index(drop=True)

    print(f"Atlas labels loaded from: {atlas_label_fpath}")
    print(f"Atlas label number: {len(atlas_label)}")

    return atlas_label


def add_atlas_region_name(df, atlas_label):
    if df.empty or atlas_label is None:
        return df

    df = df.copy()

    def _get_name(idx):
        try:
            idx0 = int(idx) - 1
            if 0 <= idx0 < len(atlas_label):
                return atlas_label.iloc[idx0]["atlas_region_name"]
            return np.nan
        except Exception:
            return np.nan

    if "connection_index" in df.columns:
        df["atlas_region_name"] = df["connection_index"].apply(_get_name)

    return df


# =============================================================================
# 3. Data mapping functions
# =============================================================================


def read_covar_with_dyn_index(file2read_excel):
    """
    Read Covar.xlsx and immediately insert index_dyn_conn.
    index_dyn_conn is the true row index along the first dimension of dyn_data.npy.
    """
    subj_map_df = pd.read_excel(file2read_excel)
    n_rows_raw_covar = len(subj_map_df)

    required_cols = ["subj_id", "session_id"]
    missing_cols = [c for c in required_cols if c not in subj_map_df.columns]
    if missing_cols:
        raise ValueError(f"Missing columns in Covar.xlsx: {missing_cols}")

    subj_map_df.insert(0, "index_dyn_conn", range(n_rows_raw_covar))

    subj_map_df["subj_id"] = subj_map_df["subj_id"].apply(clean_id)
    subj_map_df["session_id"] = subj_map_df["session_id"].apply(clean_id)

    dup_mask = subj_map_df.duplicated(subset=MERGE_ON, keep=False)
    if dup_mask.any():
        print("\nDuplicated subj_id/session_id rows in Covar.xlsx:")
        print(
            subj_map_df.loc[
                dup_mask,
                ["index_dyn_conn", "subj_id", "session_id"],
            ].sort_values(["subj_id", "session_id"])
        )

    subj_map_df = subj_map_df.drop_duplicates(
        subset=MERGE_ON,
        keep="first",
    ).reset_index(drop=True)

    print(f"\nDynamic covariate table loaded: {file2read_excel}")
    print(f"Raw Covar rows: {n_rows_raw_covar}")
    print(f"Rows after duplicate removal: {len(subj_map_df)}")
    print("index_dyn_conn is kept as original npy row index.")

    return subj_map_df, n_rows_raw_covar


def get_paired_dyn_data_for_group(
    dyn_data,
    subj_map_df,
    subj_info_pd,
    group_name,
):
    """
    Extract baseline / follow-up paired dynamic connectivity data for a group.
    """
    group_df = subj_info_pd[subj_info_pd["Group"] == group_name].copy()
    group_df = group_df.reset_index(drop=True)
    group_df.insert(0, "pair_order", range(len(group_df)))

    base_key_df = group_df[
        ["pair_order", "subj_id", "sess_id_1", "sess_id_2", GROUP_VAR, "Group"]
    ].copy()
    base_key_df["session_id"] = base_key_df["sess_id_1"]

    follow_key_df = group_df[
        ["pair_order", "subj_id", "sess_id_1", "sess_id_2", GROUP_VAR, "Group"]
    ].copy()
    follow_key_df["session_id"] = follow_key_df["sess_id_2"]

    base_merged = pd.merge(
        base_key_df,
        subj_map_df[["index_dyn_conn", "subj_id", "session_id"]],
        on=["subj_id", "session_id"],
        how="inner",
    ).rename(columns={"index_dyn_conn": "idx_sess1_dyn"})

    follow_merged = pd.merge(
        follow_key_df,
        subj_map_df[["index_dyn_conn", "subj_id", "session_id"]],
        on=["subj_id", "session_id"],
        how="inner",
    ).rename(columns={"index_dyn_conn": "idx_sess2_dyn"})

    pair_df = pd.merge(
        base_merged[
            [
                "pair_order",
                "subj_id",
                "sess_id_1",
                "sess_id_2",
                GROUP_VAR,
                "Group",
                "idx_sess1_dyn",
            ]
        ],
        follow_merged[
            [
                "pair_order",
                "idx_sess2_dyn",
            ]
        ],
        on="pair_order",
        how="inner",
    ).sort_values("pair_order")

    pair_df = pair_df.reset_index(drop=True)

    idx_s1 = pair_df["idx_sess1_dyn"].to_numpy(dtype=int)
    idx_s2 = pair_df["idx_sess2_dyn"].to_numpy(dtype=int)

    same_index_mask = idx_s1 == idx_s2
    if np.any(same_index_mask):
        print("\nWARNING: baseline and follow-up mapped to same dyn_data index")
        print(
            pair_df.loc[
                same_index_mask,
                [
                    "subj_id",
                    "sess_id_1",
                    "sess_id_2",
                    "idx_sess1_dyn",
                    "idx_sess2_dyn",
                ],
            ]
        )

    if len(pair_df) > 0:
        base_data = dyn_data[idx_s1]
        follow_data = dyn_data[idx_s2]
    else:
        base_data = np.empty((0,) + dyn_data.shape[1:])
        follow_data = np.empty((0,) + dyn_data.shape[1:])

    print(
        f"{group_name}: paired subjects = {len(pair_df)}, "
        f"baseline shape = {base_data.shape}, "
        f"follow-up shape = {follow_data.shape}"
    )

    if len(pair_df) > 0:
        print(
            pair_df[
                [
                    "subj_id",
                    "sess_id_1",
                    "sess_id_2",
                    "idx_sess1_dyn",
                    "idx_sess2_dyn",
                ]
            ].head()
        )

    return base_data, follow_data, pair_df


# =============================================================================
# 4. Longitudinal paired DTW permutation
# =============================================================================


def compute_paired_dtw_matrix_from_cross_D(D):
    """
    D: n_subject x n_subject
       rows = baseline subjects
       cols = follow-up subjects

    observed paired DTW = diagonal.
    """
    return np.diag(D)


def longitudinal_dtw_permutation_test(
    base_data,
    follow_data,
    stage_slice,
    n_perm=5000,
):
    """
    Run a connection-level permutation test on baseline vs follow-up paired data for one group.

    data shape:
        base_data   : n_subjects x n_timepoints x n_features
        follow_data : n_subjects x n_timepoints x n_features

    null:
        Baseline-follow-up pairing is randomized,
        i.e. the follow-up subject order is shuffled each time.

    statistic:
        median of paired baseline-follow-up DTW distances.

    p:
        upper-tail permutation p value:
        P(random-pair median DTW >= observed paired median DTW)
    """
    if base_data.shape[0] == 0:
        return pd.DataFrame(), np.empty((0, 0))

    base_sel = base_data[:, stage_slice, :]
    follow_sel = follow_data[:, stage_slice, :]

    n_subjects, _, n_features = base_sel.shape

    perm_orders = np.array(
        [rng.permutation(n_subjects) for _ in range(n_perm)],
        dtype=int,
    )

    dtw_mat_observed = np.full((n_subjects, n_features), np.nan, dtype=float)

    obs_stat = np.full(n_features, np.nan, dtype=float)
    perm_mean = np.full(n_features, np.nan, dtype=float)
    perm_sd = np.full(n_features, np.nan, dtype=float)
    p_perm = np.full(n_features, np.nan, dtype=float)

    dtw_mean = np.full(n_features, np.nan, dtype=float)
    dtw_std = np.full(n_features, np.nan, dtype=float)
    dtw_iqr = np.full(n_features, np.nan, dtype=float)
    dtw_min = np.full(n_features, np.nan, dtype=float)
    dtw_max = np.full(n_features, np.nan, dtype=float)
    n_valid = np.zeros(n_features, dtype=int)

    subj_idx = np.arange(n_subjects)

    for k in tqdm(range(n_features), desc="Longitudinal DTW permutation by ROI"):
        base_ts = np.asarray(base_sel[:, :, k], dtype=float)
        follow_ts = np.asarray(follow_sel[:, :, k], dtype=float)

        # n_subject x n_subject cross DTW matrix
        D = np.full((n_subjects, n_subjects), np.nan, dtype=float)

        for i in range(n_subjects):
            s1 = base_ts[i]
            if np.any(~np.isfinite(s1)):
                continue

            for j in range(n_subjects):
                s2 = follow_ts[j]
                if np.any(~np.isfinite(s2)):
                    continue

                D[i, j] = dtw.distance_fast(
                    s1,
                    s2,
                    use_pruning=True,
                )

        paired_vals = compute_paired_dtw_matrix_from_cross_D(D)
        dtw_mat_observed[:, k] = paired_vals

        paired_vals_valid = paired_vals[np.isfinite(paired_vals)]
        n_valid[k] = len(paired_vals_valid)

        if len(paired_vals_valid) == 0:
            continue

        obs = np.nanmedian(paired_vals)
        obs_stat[k] = obs

        dtw_mean[k] = np.nanmean(paired_vals)
        dtw_std[k] = (
            np.nanstd(paired_vals, ddof=1) if len(paired_vals_valid) > 1 else np.nan
        )
        dtw_iqr[k] = iqr(paired_vals)
        dtw_min[k] = np.nanmin(paired_vals)
        dtw_max[k] = np.nanmax(paired_vals)

        perm_stats = np.full(n_perm, np.nan, dtype=float)

        for b in range(n_perm):
            perm = perm_orders[b]
            vals = D[subj_idx, perm]
            perm_stats[b] = np.nanmedian(vals)

        perm_stats_valid = perm_stats[np.isfinite(perm_stats)]

        if len(perm_stats_valid) == 0:
            continue

        perm_mean[k] = np.mean(perm_stats_valid)
        perm_sd[k] = (
            np.std(perm_stats_valid, ddof=1) if len(perm_stats_valid) > 1 else np.nan
        )

        p_perm[k] = (np.sum(perm_stats_valid >= obs) + 1) / (len(perm_stats_valid) + 1)

    z_perm = (obs_stat - perm_mean) / perm_sd
    z_perm[perm_sd == 0] = np.nan

    res_df = pd.DataFrame(
        {
            "connection_index": np.arange(1, n_features + 1),
            "dtw_median_observed": obs_stat,
            "dtw_mean": dtw_mean,
            "dtw_std": dtw_std,
            "dtw_iqr": dtw_iqr,
            "dtw_min": dtw_min,
            "dtw_max": dtw_max,
            "n_subjects": n_valid,
            "perm_mean": perm_mean,
            "perm_sd": perm_sd,
            "z_perm": z_perm,
            "p_perm_upper": p_perm,
            "significant_p_0.05": p_perm < 0.05,
        }
    )

    return res_df, dtw_mat_observed


# =============================================================================
# 5. Distribution screening + plotting
# =============================================================================


def add_distribution_screening(df, dtw_col="dtw_median_observed"):
    """
    Two-sided p<0.05 screening of the dtw_median_observed distribution over 400 ROIs.
    """
    df = df.copy()

    valid = df[dtw_col].replace([np.inf, -np.inf], np.nan).dropna()

    if len(valid) < 2:
        df["dtw_distribution_mean"] = np.nan
        df["dtw_distribution_sd"] = np.nan
        df["dtw_distribution_z"] = np.nan
        df["dtw_distribution_p_two_sided"] = np.nan
        df["dtw_distribution_sig_p005"] = False
        df["dtw_distribution_sig_direction"] = "none"
        df["dtw_distribution_lower_threshold"] = np.nan
        df["dtw_distribution_upper_threshold"] = np.nan
        return df

    mean_val = valid.mean()
    sd_val = valid.std(ddof=1)

    if not np.isfinite(sd_val) or sd_val == 0:
        z = np.full(len(df), np.nan)
        p_two = np.full(len(df), np.nan)
        lower_thr = np.nan
        upper_thr = np.nan
    else:
        z = (df[dtw_col] - mean_val) / sd_val
        p_two = 2 * (1 - norm.cdf(np.abs(z)))
        lower_thr = mean_val - Z_TWOSIDED * sd_val
        upper_thr = mean_val + Z_TWOSIDED * sd_val

    df["dtw_distribution_mean"] = mean_val
    df["dtw_distribution_sd"] = sd_val
    df["dtw_distribution_z"] = z
    df["dtw_distribution_p_two_sided"] = p_two
    df["dtw_distribution_sig_p005"] = df["dtw_distribution_p_two_sided"] < P_DIST_ALPHA

    df["dtw_distribution_sig_direction"] = "none"
    df.loc[df[dtw_col] > upper_thr, "dtw_distribution_sig_direction"] = "high"
    df.loc[df[dtw_col] < lower_thr, "dtw_distribution_sig_direction"] = "low"

    df["dtw_distribution_lower_threshold"] = lower_thr
    df["dtw_distribution_upper_threshold"] = upper_thr

    return df


def plot_distribution(df, out_png, dtw_col="dtw_median_observed", title=""):
    valid = df[dtw_col].replace([np.inf, -np.inf], np.nan).dropna()

    if len(valid) < 2:
        print(f"Too few valid values for plot: {out_png}")
        return

    mean_val = valid.mean()
    sd_val = valid.std(ddof=1)

    if not np.isfinite(sd_val) or sd_val == 0:
        print(f"Invalid sd for plot: {out_png}")
        return

    lower_thr = mean_val - Z_TWOSIDED * sd_val
    upper_thr = mean_val + Z_TWOSIDED * sd_val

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


def make_final_sig_table(df, atlas_label):
    """
    Final result:
        dtw_distribution_p_two_sided < 0.05
        p_perm_upper < 0.05

    Ensures the columns required by the imaging extraction code are present:
        connection_index
        dtw_distribution_sig_direction
    """
    df = df.copy()

    df["perm_raw_sig_p005"] = df["p_perm_upper"] < P_PERM_ALPHA

    sig_df = df[(df["dtw_distribution_sig_p005"]) & (df["perm_raw_sig_p005"])].copy()

    sig_df = add_atlas_region_name(sig_df, atlas_label)

    key_cols = [
        "window_size",
        "step_size",
        "cereb_ic",
        "stage",
        "group",
        "contrast",
        "n_subjects_group",
        "n_perm",
        "connection_index",
        "atlas_region_name",
        "dtw_median_observed",
        "dtw_mean",
        "dtw_std",
        "dtw_iqr",
        "dtw_min",
        "dtw_max",
        "dtw_distribution_mean",
        "dtw_distribution_sd",
        "dtw_distribution_z",
        "dtw_distribution_p_two_sided",
        "dtw_distribution_sig_direction",
        "dtw_distribution_lower_threshold",
        "dtw_distribution_upper_threshold",
        "p_perm_upper",
        "perm_raw_sig_p005",
        "dtw_distribution_sig_p005",
        "perm_mean",
        "perm_sd",
        "z_perm",
    ]

    key_cols = [c for c in key_cols if c in sig_df.columns]
    other_cols = [c for c in sig_df.columns if c not in key_cols]

    sig_df = sig_df[key_cols + other_cols]

    if not sig_df.empty:
        sig_df = sig_df.sort_values(
            by=["dtw_distribution_p_two_sided", "p_perm_upper"],
            ascending=True,
        ).reset_index(drop=True)

    return sig_df


# =============================================================================
# 6. Read subject table and atlas labels
# =============================================================================

subj_info_pd = pd.read_excel(subjects_list_source)

print(f"Subject table loaded: {subjects_list_source}")
print(f"Subject table shape: {subj_info_pd.shape}")

required_subj_cols = ["subj_id", "sess_id_1", "sess_id_2", GROUP_VAR]
missing_cols = [c for c in required_subj_cols if c not in subj_info_pd.columns]
if missing_cols:
    raise ValueError(f"Missing columns in subject table: {missing_cols}")

subj_info_pd["subj_id"] = subj_info_pd["subj_id"].apply(clean_id)
subj_info_pd["sess_id_1"] = subj_info_pd["sess_id_1"].apply(clean_id)
subj_info_pd["sess_id_2"] = subj_info_pd["sess_id_2"].apply(clean_id)

subj_info_pd[GROUP_VAR] = pd.to_numeric(subj_info_pd[GROUP_VAR], errors="coerce")
subj_info_pd["Group"] = subj_info_pd[GROUP_VAR].apply(assign_group)

subj_info_pd = subj_info_pd[subj_info_pd["Group"].isin(GROUP_ORDER)].reset_index(
    drop=True
)

print("\nGroup counts in subject table:")
print(subj_info_pd["Group"].value_counts(dropna=False))

atlas_label = read_atlas_label(brain_atlas_name)


# =============================================================================
# 7. Main loop
# =============================================================================

all_summary = []

for window_size in window_size_list:
    print("\n" + "#" * 90)
    print(f"Window size: {window_size}")
    print("#" * 90)

    IMG_FOLDER_IN_dyn_connec = (
        IMG_FOLDER_IN_cereb
        / f"{brain_atlas_name}_corr_LedoitWolf_win{window_size}_step{step_size}"
    )

    file2read_excel_covar = IMG_FOLDER_IN_dyn_connec / f"SubjNum{n_subj}_Covar.xlsx"

    if not file2read_excel_covar.exists():
        print(
            f"Covar file not found, skip window {window_size}: {file2read_excel_covar}"
        )
        continue

    subj_map_df, n_rows_raw_covar = read_covar_with_dyn_index(file2read_excel_covar)

    STAGE_SLICES = make_stage_slices(window_size)

    for cereb_ic in CEREB_IC_LIST:
        print("\n" + "=" * 90)
        print(f"Processing cerebellar IC: {cereb_ic}")
        print("=" * 90)

        file2read_npy = (
            IMG_FOLDER_IN_dyn_connec
            / f"SubjNum{n_subj}_dyn_connec_cerebIC{cereb_ic}_RemoveCovar_Standardized.npy"
        )

        if not file2read_npy.exists():
            print(f"NPY file not found, skip: {file2read_npy}")
            continue

        dyn_data = np.load(file2read_npy)

        print(f"Loaded dynamic connectivity: {file2read_npy}")
        print(f"Shape: {dyn_data.shape}")

        if dyn_data.shape[0] != n_rows_raw_covar:
            raise ValueError(
                f"dyn_data rows ({dyn_data.shape[0]}) != raw Covar rows "
                f"({n_rows_raw_covar}). npy/Covar row mapping is unreliable."
            )

        for group_name in GROUP_ORDER:
            print("\n" + "-" * 80)
            print(f"IC {cereb_ic} | Group: {group_name}")
            print("-" * 80)

            base_data, follow_data, pair_df = get_paired_dyn_data_for_group(
                dyn_data=dyn_data,
                subj_map_df=subj_map_df,
                subj_info_pd=subj_info_pd,
                group_name=group_name,
            )

            if len(pair_df) == 0:
                print(f"No valid paired subjects for group {group_name}. Skip.")
                continue

            pair_info_fpath = (
                PAIR_DIR / f"paired_info_win{window_size}_step{step_size}_"
                f"cerebIC{cereb_ic}_{group_name}.csv"
            )
            pair_df.to_csv(pair_info_fpath, index=False, encoding="utf-8-sig")
            print(f"Saved paired subject info: {pair_info_fpath}")

            for stage_name, stage_slice in STAGE_SLICES.items():
                print("\n" + "~" * 80)
                print(
                    f"Computing permutation DTW | "
                    f"win {window_size} | IC {cereb_ic} | "
                    f"{group_name} | {stage_name}"
                )
                print(f"Stage slice: {stage_slice}")
                print("~" * 80)

                out_stem = (
                    f"dtw_permutation_longitudinal_win{window_size}_step{step_size}_"
                    f"cerebIC{cereb_ic}_{stage_name}_{group_name}"
                )

                raw_csv = RAW_DIR / f"{out_stem}.csv"
                sig_csv = SIG_DIR / f"{out_stem}_sig.csv"
                fig_png = FIG_DIR / f"{out_stem}_dtw_distribution_p005.png"

                if raw_csv.exists() and sig_csv.exists() and fig_png.exists():
                    print("Existing outputs found, skip:")
                    print(f"  {raw_csv}")
                    print(f"  {sig_csv}")
                    print(f"  {fig_png}")
                    continue

                res_df, dtw_mat_observed = longitudinal_dtw_permutation_test(
                    base_data=base_data,
                    follow_data=follow_data,
                    stage_slice=stage_slice,
                    n_perm=N_PERM,
                )

                if res_df.empty:
                    print(
                        f"Empty result: win {window_size}, IC {cereb_ic}, "
                        f"group {group_name}, stage {stage_name}"
                    )
                    continue

                # ---------------------------------------------------------
                # Add metadata
                # ---------------------------------------------------------
                res_df.insert(0, "window_size", window_size)
                res_df.insert(1, "step_size", step_size)
                res_df.insert(2, "cereb_ic", cereb_ic)
                res_df.insert(3, "stage", stage_name)
                res_df.insert(4, "group", group_name)
                res_df.insert(5, "contrast", f"{group_name}_baseline_vs_followup")
                res_df.insert(6, "group_var", GROUP_VAR)
                res_df.insert(7, "n_subjects_group", len(pair_df))
                res_df.insert(8, "n_perm", N_PERM)
                res_df.insert(9, "brain_atlas", brain_atlas_name)
                res_df.insert(
                    10, "test_type", "upper-tail paired longitudinal permutation"
                )
                res_df.insert(
                    11,
                    "permutation_null",
                    "shuffle follow-up subject order within group",
                )
                res_df.insert(
                    12,
                    "statistic",
                    "median of paired baseline-follow-up DTW distances",
                )

                # ---------------------------------------------------------
                # Distribution screening
                # ---------------------------------------------------------
                res_df = add_distribution_screening(
                    res_df,
                    dtw_col="dtw_median_observed",
                )

                # ---------------------------------------------------------
                # Save raw result
                # ---------------------------------------------------------
                res_df.to_csv(raw_csv, index=False, encoding="utf-8-sig")
                print(f"Saved raw permutation result: {raw_csv}")

                # ---------------------------------------------------------
                # Save DTW matrix
                # ---------------------------------------------------------
                if SAVE_DTW_MATRIX:
                    dtw_mat_fpath = (
                        DTW_MAT_DIR / f"{out_stem}_subject_by_connection_dtw.npy"
                    )
                    np.save(dtw_mat_fpath, dtw_mat_observed)
                    print(f"Saved observed DTW matrix: {dtw_mat_fpath}")

                # ---------------------------------------------------------
                # Save distribution figure
                # ---------------------------------------------------------
                plot_distribution(
                    df=res_df,
                    out_png=fig_png,
                    dtw_col="dtw_median_observed",
                    title=out_stem.replace("dtw_permutation_longitudinal_", ""),
                )
                print(f"Saved distribution figure: {fig_png}")

                # ---------------------------------------------------------
                # Save final sig table
                # ---------------------------------------------------------
                sig_df = make_final_sig_table(
                    df=res_df,
                    atlas_label=atlas_label,
                )

                sig_df.to_csv(sig_csv, index=False, encoding="utf-8-sig")
                print(f"Saved final sig table: {sig_csv}")
                print(f"Final sig n: {len(sig_df)}")
                print(
                    "High-direction sig n:",
                    (
                        int(
                            (
                                sig_df.get(
                                    "dtw_distribution_sig_direction",
                                    pd.Series(dtype=str),
                                )
                                .astype(str)
                                .str.lower()
                                == "high"
                            ).sum()
                        )
                        if not sig_df.empty
                        else 0
                    ),
                )

                all_summary.append(
                    {
                        "window_size": window_size,
                        "step_size": step_size,
                        "cereb_ic": cereb_ic,
                        "stage": stage_name,
                        "group": group_name,
                        "n_subjects_group": len(pair_df),
                        "n_perm": N_PERM,
                        "n_distribution_sig_p005": int(
                            res_df["dtw_distribution_sig_p005"].sum()
                        ),
                        "n_perm_raw_sig_p005": int(
                            (res_df["p_perm_upper"] < P_PERM_ALPHA).sum()
                        ),
                        "n_final_both_sig": len(sig_df),
                        "n_final_high_sig": (
                            int(
                                (
                                    sig_df["dtw_distribution_sig_direction"]
                                    .astype(str)
                                    .str.lower()
                                    == "high"
                                ).sum()
                            )
                            if not sig_df.empty
                            else 0
                        ),
                        "raw_csv": str(raw_csv),
                        "sig_csv": str(sig_csv),
                        "fig_png": str(fig_png),
                    }
                )


# =============================================================================
# 8. Save config and summary
# =============================================================================

summary_df = pd.DataFrame(all_summary)
summary_csv = RESULT_DIR / "longitudinal_dtw_permutation_summary.csv"
summary_df.to_csv(summary_csv, index=False, encoding="utf-8-sig")

config = {
    "group_var": GROUP_VAR,
    "group_order": GROUP_ORDER,
    "group_definition": {
        "maintain": f"{GROUP_VAR} >= 0",
        "decrease": f"{GROUP_VAR} < 0",
    },
    "subjects_list_source": subjects_list_source,
    "brain_atlas_name": brain_atlas_name,
    "window_size_list": window_size_list,
    "step_size": step_size,
    "n_subj": n_subj,
    "cereb_ic_list": CEREB_IC_LIST,
    "n_perm": N_PERM,
    "random_seed": RANDOM_SEED,
    "permutation_test_type": "upper-tail paired longitudinal permutation test",
    "permutation_null": "shuffle follow-up subject order within each group",
    "permutation_statistic": "median of paired baseline-follow-up DTW distances",
    "permutation_p": "p_perm_upper = (count perm_stat >= obs_stat + 1) / (n_perm + 1)",
    "distribution_test": "two-sided normal approximation across 400 ROI DTW medians",
    "distribution_alpha": P_DIST_ALPHA,
    "distribution_z_cutoff": float(Z_TWOSIDED),
    "distribution_threshold": "mean +/- z_cutoff * sd",
    "final_filter": (
        f"dtw_distribution_p_two_sided < {P_DIST_ALPHA} "
        f"and p_perm_upper < {P_PERM_ALPHA}"
    ),
    "multiple_comparison": "none",
    "result_dir": str(RESULT_DIR),
    "raw_dir": str(RAW_DIR),
    "sig_dir": str(SIG_DIR),
    "fig_dir": str(FIG_DIR),
    "paired_info_dir": str(PAIR_DIR),
    "dtw_matrix_dir": str(DTW_MAT_DIR),
}

config_json = RESULT_DIR / "analysis_config.json"
with open(config_json, "w", encoding="utf-8") as f:
    json.dump(config, f, ensure_ascii=False, indent=2)

print("\n" + "=" * 90)
print("Longitudinal paired DTW permutation analysis finished.")
print(f"Result directory : {RESULT_DIR}")
print(f"Raw tables       : {RAW_DIR}")
print(f"Sig tables       : {SIG_DIR}")
print(f"Figures          : {FIG_DIR}")
print(f"Summary          : {summary_csv}")
print(f"Config           : {config_json}")
print("=" * 90)
