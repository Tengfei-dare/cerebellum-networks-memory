#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# %%
"""
Longitudinal dynamic FC cluster prediction and time-series plotting: maintain / decrease group version

Grouping:
    GROUP_VAR = "recall_ACC_diff"
    maintain: recall_ACC_diff >= 0
    decrease: recall_ACC_diff < 0

Input:
    sub-{subj_id}/sub-{subj_id}_ses-{session_id}_ICs_dyn_conn_WholeTask_win12_step1.npy

Pipeline:
1. Read the longitudinal baseline / follow-up subject table
2. Split into maintain / decrease based on recall_ACC_diff
3. Load each raw baseline / follow-up dynamic FC file
4. Extract IC26, IC37, IC15 to form 3 x 400 features
5. Predict clusters using the scaler + KMeans saved during training
6. Mark extreme-value samples as -1 and exclude them from proportion stats
7. Output per group:
        - labels
        - summary
        - subject-level proportion
        - time-resolved proportion
        - paired baseline vs follow-up t-test
8. Plot the continuous State 1/2 time series for baseline / follow-up separately for maintain / decrease
"""

# %%
import matplotlib

matplotlib.use("Agg")

from pathlib import Path
import os
import json
import pickle
import gc

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.colors as mcolors
from matplotlib.ticker import PercentFormatter, MaxNLocator
from matplotlib.lines import Line2D
import seaborn as sns
from tqdm import tqdm
from scipy import stats
from statsmodels.stats.multitest import multipletests

# --------------------------------------------------
# 0. Working directory
# --------------------------------------------------
if Path.cwd().parent.name == "code_py":
    os.chdir(Path.cwd().parent)

# --------------------------------------------------
# 1. Basic plotting style
# --------------------------------------------------
VIS_PARAM = {
    "font_size": 18,
    "axes_labelsize": 18,
    "axes_titlesize": 18,
    "xtick_labelsize": 18,
    "ytick_labelsize": 18,
    "legend_fontsize": 18,
    "sig_star_fontsize": 18,
    "state_label_fontsize": 18,
    "figure_dpi": 150,
    "savefig_dpi": 300,
    "axes_linewidth": 1.2,
    "lines_linewidth": 2.0,
    "bracket_linewidth": 1.1,
    "bar_width": 0.25,
    "group_gap": 0.3,
    "state_gap": 0.45,
}

plt.style.use("default")
mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": VIS_PARAM["font_size"],
        "axes.labelsize": VIS_PARAM["axes_labelsize"],
        "axes.titlesize": VIS_PARAM["axes_titlesize"],
        "axes.titleweight": "normal",
        "xtick.labelsize": VIS_PARAM["xtick_labelsize"],
        "ytick.labelsize": VIS_PARAM["ytick_labelsize"],
        "legend.fontsize": VIS_PARAM["legend_fontsize"],
        "figure.dpi": VIS_PARAM["figure_dpi"],
        "savefig.dpi": VIS_PARAM["savefig_dpi"],
        "axes.linewidth": VIS_PARAM["axes_linewidth"],
        "lines.linewidth": VIS_PARAM["lines_linewidth"],
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.1,
    }
)
sns.set_style("ticks")

# --------------------------------------------------
# 2. Parameters
# --------------------------------------------------
brain_atlas_name = "schaefer_2018_400Parcels_17Networks"

IMG_FOLDER_IN_cereb = Path(
    "../DATA_cereb_bigbrain_dyn_connec_DictLearn_comp50_spars55_fitted_Cerebellum_statMap_epoch50_batch20_seed42/"
)

window_size = 12
step_size = 1
SELECTED_K = 2

IMG_FOLDER_IN_dyn_connec = (
    IMG_FOLDER_IN_cereb
    / f"{brain_atlas_name}_corr_LedoitWolf_win{window_size}_step{step_size}"
)

MODEL_FOLDER = (
    IMG_FOLDER_IN_cereb
    / f"{brain_atlas_name}_corr_LedoitWolf_win{window_size}_step{step_size}_cluster_analysis"
)

OUTPUT_FOLDER = Path(f"./results_5_cluster_analysis_longitudinal_pairedDiff")
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

subjects_list_source = (
    "../psydata_batteries/"
    "final_subj_EM_all_1212_complete_info_update20251016_merged_preproc_paired_py_"
    "Old50_dataNum913_with_criterion_followup_SubjNum78_change_maxdiff.xlsx"
)

# Grouping variable
GROUP_VAR = "recall_ACC_diff"
GROUP_ORDER = ["maintain", "decrease"]

# Cerebellar IC order must match the training stage
CEREB_TARGETS_1BASED = np.array([26, 37, 15])
CEREB_TARGETS_0BASED = CEREB_TARGETS_1BASED - 1

N_BRAIN_ROIS = 400
TARGET_CLUSTERS = [1, 2]

# Stage definition, time_index is 0-based
STAGE_SLICES = {
    "Encoding": slice(0, 133),
    "Retrieval": slice(150, 283),
}

# Task blocks, used only for background shading and Task/Fixation stats
TASK_BLOCKS = {
    "Encoding": [(1 + i * 24, 1 + i * 24 + 12) for i in range(6)],
    "Retrieval": [(150 + i * 24, 150 + i * 24 + 12) for i in range(6)],
}

SESSION_LABEL = {"baseline": "Baseline", "followup": "Follow-up"}
SESSION_SHORT = {"baseline": "B", "followup": "F"}

STATE_BASE_COLORS = {
    1: "#4da1d5",
    2: "#ff5a5a",
}
SESSION_COLOR_FACTOR = {
    "baseline": 1.5,
    "followup": 0.65,
}

COLOR_TASK_SHADE = "#e8e8e8"


def adjust_color(hex_color, factor):
    """Adjust color lightness: factor<1 darkens, factor>1 lightens"""
    rgb = np.array(mcolors.to_rgb(hex_color))
    if factor < 1:
        rgb = rgb * factor
    else:
        rgb = 1 - (1 - rgb) / factor
    return mcolors.to_hex(np.clip(rgb, 0, 1))


def state_session_color(state, session_name):
    """State 1 blue tones, State 2 red tones; baseline light, followup dark"""
    base = STATE_BASE_COLORS.get(state, "#888888")
    factor = SESSION_COLOR_FACTOR.get(session_name, 1.0)
    return adjust_color(base, factor)


print(f"Dynamic FC folder: {IMG_FOLDER_IN_dyn_connec}")
print(f"Model folder: {MODEL_FOLDER}")
print(f"Output folder: {OUTPUT_FOLDER}")
print(f"Group variable: {GROUP_VAR}")


# --------------------------------------------------
# 3. Utility functions
# --------------------------------------------------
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


def get_dyn_file(subj_id, session_id):
    return (
        IMG_FOLDER_IN_dyn_connec
        / f"sub-{subj_id}"
        / f"sub-{subj_id}_ses-{session_id}_ICs_dyn_conn_WholeTask_win{window_size}_step{step_size}.npy"
    )


def assign_stage(time_index_0based):
    for stage, s in STAGE_SLICES.items():
        if s.start <= time_index_0based < s.stop:
            return stage
    return "Instruction/Other"


def is_task_block(time_point, stage):
    if stage not in TASK_BLOCKS:
        return False
    return any(start <= time_point < end for start, end in TASK_BLOCKS[stage])


def assign_block_type(row):
    if row["stage"] not in ["Encoding", "Retrieval"]:
        return "Instruction/Other"
    return "Task" if is_task_block(row["time_point"], row["stage"]) else "Fixation"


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


def fdr_correct(df, p_col="p_value", out_col="p_fdr", sig_col="sig_fdr"):
    df = df.copy()
    df[out_col] = np.nan
    df[sig_col] = ""

    if df.empty or p_col not in df.columns:
        return df

    p = pd.to_numeric(df[p_col], errors="coerce").values
    mask = np.isfinite(p)

    if mask.sum() > 0:
        _, p_fdr, _, _ = multipletests(p[mask], alpha=0.05, method="fdr_bh")
        df.loc[mask, out_col] = p_fdr
        df.loc[mask, sig_col] = [p_to_star(x) for x in p_fdr]

    return df


def safe_ttest_rel(follow, base):
    follow = np.asarray(follow, dtype=float)
    base = np.asarray(base, dtype=float)
    mask = np.isfinite(follow) & np.isfinite(base)
    follow = follow[mask]
    base = base[mask]

    if len(follow) < 2:
        return np.nan, np.nan, len(follow), np.nan, np.nan, np.nan

    diff = follow - base

    if np.nanstd(diff) <= 1e-12:
        return (
            np.nan,
            np.nan,
            len(follow),
            np.nanmean(base),
            np.nanmean(follow),
            np.nanmean(diff),
        )

    t_val, p_val = stats.ttest_rel(follow, base, nan_policy="omit")

    return (
        t_val,
        p_val,
        len(follow),
        np.nanmean(base),
        np.nanmean(follow),
        np.nanmean(diff),
    )


# --------------------------------------------------
# 4. Load model
# --------------------------------------------------
print("\nLoading scaler and KMeans...")

scaler_file = MODEL_FOLDER / "scaler_global.pkl"
kmeans_file = MODEL_FOLDER / f"kmeans_classifier_k{SELECTED_K}.pkl"
metadata_file = MODEL_FOLDER / f"metadata_k{SELECTED_K}.json"

with open(scaler_file, "rb") as f:
    scaler = pickle.load(f)

with open(kmeans_file, "rb") as f:
    kmeans = pickle.load(f)

model_metadata = {}
if metadata_file.exists():
    with open(metadata_file, "r") as f:
        model_metadata = json.load(f)

outlier_threshold = None
try:
    outlier_threshold = model_metadata.get("outlier_removal", {}).get("threshold", None)
    if outlier_threshold is not None:
        outlier_threshold = float(outlier_threshold)
except Exception:
    outlier_threshold = None

manual_outlier_threshold = None
if outlier_threshold is None and manual_outlier_threshold is not None:
    outlier_threshold = float(manual_outlier_threshold)

print(f"Selected k: {SELECTED_K}")
print(f"Outlier threshold: {outlier_threshold}")


# --------------------------------------------------
# 5. Load longitudinal data and build samples
# --------------------------------------------------
print("\nLoading longitudinal dynamic FC data...")

subj_df = pd.read_excel(subjects_list_source)

required_cols = ["subj_id", "sess_id_1", "sess_id_2", GROUP_VAR]
missing_cols = [c for c in required_cols if c not in subj_df.columns]
if missing_cols:
    raise ValueError(f"Missing columns in subject table: {missing_cols}")

for col in ["subj_id", "sess_id_1", "sess_id_2"]:
    subj_df[col] = subj_df[col].apply(clean_id)

subj_df[GROUP_VAR] = pd.to_numeric(subj_df[GROUP_VAR], errors="coerce")
subj_df["group"] = subj_df[GROUP_VAR].apply(assign_group)
subj_df = subj_df[subj_df["group"].isin(GROUP_ORDER)].reset_index(drop=True)

group_summary = (
    subj_df.groupby("group")
    .size()
    .reindex(GROUP_ORDER)
    .reset_index(name="N_subjects_in_table")
)
group_summary.to_csv(
    OUTPUT_FOLDER / "group_summary_recall_ACC_diff.csv",
    index=False,
    encoding="utf-8-sig",
)
group_summary.to_excel(
    OUTPUT_FOLDER / "group_summary_recall_ACC_diff.xlsx",
    index=False,
)

print("\nGroup summary:")
print(group_summary)

X_list = []
meta_rows = []
missing_rows = []

for _, row in tqdm(subj_df.iterrows(), total=len(subj_df), desc="Subjects"):
    subj_id = row["subj_id"]
    sess1 = row["sess_id_1"]
    sess2 = row["sess_id_2"]
    group_name = row["group"]
    group_value = row[GROUP_VAR]

    files = {
        "baseline": (sess1, get_dyn_file(subj_id, sess1)),
        "followup": (sess2, get_dyn_file(subj_id, sess2)),
    }

    if not files["baseline"][1].exists() or not files["followup"][1].exists():
        missing_rows.append(
            {
                "subj_id": subj_id,
                "group": group_name,
                GROUP_VAR: group_value,
                "sess_id_1": sess1,
                "sess_id_2": sess2,
                "baseline_exists": files["baseline"][1].exists(),
                "followup_exists": files["followup"][1].exists(),
                "baseline_file": str(files["baseline"][1]),
                "followup_file": str(files["followup"][1]),
            }
        )
        continue

    for session_name, (session_id, fpath) in files.items():
        dyn = np.load(fpath)

        if dyn.ndim != 3 or dyn.shape[2] != N_BRAIN_ROIS:
            raise ValueError(f"Unexpected shape for {fpath}: {dyn.shape}")

        X_sub = dyn[:, CEREB_TARGETS_0BASED, :].reshape(dyn.shape[0], -1)

        for t in range(X_sub.shape[0]):
            X_list.append(X_sub[t])
            meta_rows.append(
                {
                    "subj_id": subj_id,
                    "group": group_name,
                    GROUP_VAR: group_value,
                    "session_name": session_name,
                    "session_label": SESSION_LABEL[session_name],
                    "session_id": session_id,
                    "time_index_0based": t,
                    "time_point": t + 1,
                    "source_file": str(fpath),
                }
            )

if missing_rows:
    pd.DataFrame(missing_rows).to_csv(
        OUTPUT_FOLDER / "missing_dynamic_fc_files.csv",
        index=False,
        encoding="utf-8-sig",
    )

if len(X_list) == 0:
    raise RuntimeError("No valid dynamic FC samples loaded.")

X = np.vstack(X_list)
meta_df = pd.DataFrame(meta_rows)

print(f"Loaded samples: {X.shape}")


# --------------------------------------------------
# 6. Outlier removal and cluster prediction
# --------------------------------------------------
print("\nOutlier detection and cluster prediction...")

max_abs = np.max(np.abs(X), axis=1)
meta_df["max_abs_value"] = max_abs

if outlier_threshold is None:
    outlier_mask = np.zeros(len(X), dtype=bool)
else:
    outlier_mask = max_abs > outlier_threshold

meta_df["is_outlier"] = outlier_mask

labels = np.full(len(X), -1, dtype=int)

valid_mask = ~outlier_mask
X_valid_scaled = scaler.transform(X[valid_mask])
labels[valid_mask] = kmeans.predict(X_valid_scaled) + 1

meta_df["cluster_label"] = labels
meta_df["stage"] = meta_df["time_index_0based"].apply(assign_stage)
meta_df["block_type"] = meta_df.apply(assign_block_type, axis=1)

print(
    f"Outliers: {outlier_mask.sum()} / {len(outlier_mask)} "
    f"({outlier_mask.mean() * 100:.2f}%)"
)

labels_csv = (
    OUTPUT_FOLDER / f"longitudinal_cluster_labels_all_bygroup_k{SELECTED_K}.csv"
)
meta_df.to_csv(labels_csv, index=False, encoding="utf-8-sig")


# --------------------------------------------------
# 7. Summary proportions: Group x Session x Stage x BlockType x Cluster
# --------------------------------------------------
print("\nComputing group-level summary tables...")

summary_rows = []

for group_name in GROUP_ORDER:
    for session_name in ["baseline", "followup"]:
        for stage in ["Encoding", "Retrieval"]:
            df_stage = meta_df[
                (meta_df["group"] == group_name)
                & (meta_df["session_name"] == session_name)
                & (meta_df["stage"] == stage)
            ]

            for block_type in ["All", "Task", "Fixation"]:
                if block_type == "All":
                    df_use = df_stage.copy()
                else:
                    df_use = df_stage[df_stage["block_type"] == block_type].copy()

                df_valid = df_use[df_use["cluster_label"] > 0]
                n_valid = len(df_valid)
                n_outlier = len(df_use) - n_valid

                for cluster in TARGET_CLUSTERS:
                    n_cluster = int((df_valid["cluster_label"] == cluster).sum())
                    pct = n_cluster / n_valid * 100 if n_valid > 0 else np.nan

                    summary_rows.append(
                        {
                            "group": group_name,
                            "session_name": session_name,
                            "session_label": SESSION_LABEL[session_name],
                            "stage": stage,
                            "block_type": block_type,
                            "cluster": cluster,
                            "n_cluster": n_cluster,
                            "n_valid_samples": n_valid,
                            "n_outlier_samples": n_outlier,
                            "proportion_percent": pct,
                        }
                    )

summary_df = pd.DataFrame(summary_rows)


# --------------------------------------------------
# 8. Subject-level summary
# --------------------------------------------------
print("Computing subject-level summary tables...")

subject_rows = []

for subj_id in sorted(meta_df["subj_id"].unique()):
    subj_group = meta_df.loc[meta_df["subj_id"] == subj_id, "group"].iloc[0]
    subj_group_value = meta_df.loc[meta_df["subj_id"] == subj_id, GROUP_VAR].iloc[0]

    for session_name in ["baseline", "followup"]:
        for stage in ["Encoding", "Retrieval"]:
            df_sub = meta_df[
                (meta_df["subj_id"] == subj_id)
                & (meta_df["session_name"] == session_name)
                & (meta_df["stage"] == stage)
            ]

            for block_type in ["All", "Task", "Fixation"]:
                df_use = (
                    df_sub
                    if block_type == "All"
                    else df_sub[df_sub["block_type"] == block_type]
                )
                df_valid = df_use[df_use["cluster_label"] > 0]
                n_valid = len(df_valid)
                n_outlier = len(df_use) - n_valid

                for cluster in TARGET_CLUSTERS:
                    n_cluster = int((df_valid["cluster_label"] == cluster).sum())
                    pct = n_cluster / n_valid * 100 if n_valid > 0 else np.nan

                    subject_rows.append(
                        {
                            "subj_id": subj_id,
                            "group": subj_group,
                            GROUP_VAR: subj_group_value,
                            "session_name": session_name,
                            "session_label": SESSION_LABEL[session_name],
                            "stage": stage,
                            "block_type": block_type,
                            "cluster": cluster,
                            "n_cluster": n_cluster,
                            "n_valid_samples": n_valid,
                            "n_outlier_samples": n_outlier,
                            "proportion_percent": pct,
                        }
                    )

subject_df = pd.DataFrame(subject_rows)


# --------------------------------------------------
# 9. Within-group baseline vs follow-up paired t-test
# --------------------------------------------------
print("Computing paired baseline vs follow-up tests...")

paired_rows = []

for group_name in GROUP_ORDER:
    for stage in ["Encoding", "Retrieval"]:
        for block_type in ["All", "Task", "Fixation"]:
            for cluster in TARGET_CLUSTERS:
                d = subject_df[
                    (subject_df["group"] == group_name)
                    & (subject_df["stage"] == stage)
                    & (subject_df["block_type"] == block_type)
                    & (subject_df["cluster"] == cluster)
                ].copy()

                wide = d.pivot_table(
                    index="subj_id",
                    columns="session_name",
                    values="proportion_percent",
                    aggfunc="mean",
                )

                if "baseline" not in wide.columns or "followup" not in wide.columns:
                    continue

                wide = wide.dropna(subset=["baseline", "followup"])

                t_val, p_val, n_pair, mean_base, mean_follow, mean_delta = (
                    safe_ttest_rel(
                        wide["followup"].values,
                        wide["baseline"].values,
                    )
                )

                paired_rows.append(
                    {
                        "group": group_name,
                        "stage": stage,
                        "block_type": block_type,
                        "cluster": cluster,
                        "N_paired": n_pair,
                        "Baseline_mean_percent": mean_base,
                        "Followup_mean_percent": mean_follow,
                        "Delta_mean_percent_Followup_minus_Baseline": mean_delta,
                        "t_Followup_minus_Baseline": t_val,
                        "p_value": p_val,
                        "sig_uncorrected": p_to_star(p_val),
                    }
                )

paired_df = pd.DataFrame(paired_rows)
paired_df = fdr_correct(
    paired_df,
    p_col="p_value",
    out_col="p_fdr",
    sig_col="sig_fdr",
)


# --------------------------------------------------
# 10. State 1/2 proportion at each time point: Group x Session x TimePoint
#     Note: Instruction/Other is not skipped; the whole task is computed continuously
# --------------------------------------------------
print("Computing time-resolved state proportions by group...")

time_rows = []

for group_name in GROUP_ORDER:
    for session_name in ["baseline", "followup"]:
        df_sess = meta_df[
            (meta_df["group"] == group_name) & (meta_df["session_name"] == session_name)
        ]

        for tp in sorted(df_sess["time_point"].unique()):
            df_tp = df_sess[df_sess["time_point"] == tp]
            df_valid = df_tp[df_tp["cluster_label"] > 0]

            n_valid = len(df_valid)
            n_outlier = len(df_tp) - n_valid

            stage = assign_stage(tp - 1)
            block_type = (
                "Task"
                if stage in ["Encoding", "Retrieval"] and is_task_block(tp, stage)
                else (
                    "Fixation"
                    if stage in ["Encoding", "Retrieval"]
                    else "Instruction/Other"
                )
            )

            for cluster in TARGET_CLUSTERS:
                n_cluster = int((df_valid["cluster_label"] == cluster).sum())
                pct = n_cluster / n_valid * 100 if n_valid > 0 else np.nan

                time_rows.append(
                    {
                        "group": group_name,
                        "session_name": session_name,
                        "session_label": SESSION_LABEL[session_name],
                        "time_point": tp,
                        "stage": stage,
                        "block_type": block_type,
                        "cluster": cluster,
                        "n_cluster": n_cluster,
                        "n_valid_samples": n_valid,
                        "n_outlier_samples": n_outlier,
                        "proportion_percent": pct,
                    }
                )

time_df = pd.DataFrame(time_rows)


# --------------------------------------------------
# 11. Save Excel and CSV
# --------------------------------------------------
print("\nSaving tables...")

summary_csv = OUTPUT_FOLDER / f"summary_state1_state2_bygroup_k{SELECTED_K}.csv"
subject_csv = OUTPUT_FOLDER / f"subject_level_state1_state2_bygroup_k{SELECTED_K}.csv"
paired_csv = OUTPUT_FOLDER / f"paired_ttest_state1_state2_bygroup_k{SELECTED_K}.csv"
time_csv = OUTPUT_FOLDER / f"time_resolved_state1_state2_bygroup_k{SELECTED_K}.csv"

summary_df.to_csv(summary_csv, index=False, encoding="utf-8-sig")
subject_df.to_csv(subject_csv, index=False, encoding="utf-8-sig")
paired_df.to_csv(paired_csv, index=False, encoding="utf-8-sig")
time_df.to_csv(time_csv, index=False, encoding="utf-8-sig")

excel_file = OUTPUT_FOLDER / f"longitudinal_cluster_results_bygroup_k{SELECTED_K}.xlsx"

with pd.ExcelWriter(excel_file, engine="openpyxl") as writer:
    group_summary.to_excel(writer, sheet_name="group_summary", index=False)
    summary_df.to_excel(writer, sheet_name="summary_by_group", index=False)
    subject_df.to_excel(writer, sheet_name="subject_level", index=False)
    paired_df.to_excel(writer, sheet_name="paired_ttest", index=False)
    time_df.to_excel(writer, sheet_name="time_resolved", index=False)
    pd.DataFrame(missing_rows).to_excel(writer, sheet_name="missing_files", index=False)
    meta_df.to_excel(writer, sheet_name="labels_all", index=False)

print(f"Saved Excel: {excel_file}")


# --------------------------------------------------
# 12. Plot time series by group: Encoding / Retrieval split left-right
# --------------------------------------------------
print("\nPlotting split time series by group: Encoding / Retrieval...")

fig_files = []

GROUP_LABEL_TS = {"maintain": "Maintain", "decrease": "Decrease"}
PHASE_CONFIG_TS = [
    {"name": "Encoding", "xlim": (1, 144), "xlabel": "Time (TR)"},
    {"name": "Retrieval", "xlim": (150, 294), "xlabel": "Time (TR)"},
]

fig, axes = plt.subplots(
    2,
    2,
    figsize=(14, 8),
    sharex="col",
    sharey="row",
    gridspec_kw={"hspace": 0.14, "wspace": 0.12},
)

for row_idx, group_name in enumerate(GROUP_ORDER):
    df_group_time = time_df[time_df["group"] == group_name].copy()

    if df_group_time.empty:
        print(f"[WARNING] No time-resolved data for group={group_name}")
        continue

    # Shift the data line 6 TR to the right relative to axes and task shading
    df_group_time["Time_for_plot"] = df_group_time["time_point"] + 6

    for col_idx, phase_cfg in enumerate(PHASE_CONFIG_TS):
        ax = axes[row_idx, col_idx]
        phase_name = phase_cfg["name"]
        xlim = phase_cfg["xlim"]

        # Task block shading keeps original coordinates and does not follow the data line shift
        for start, end in TASK_BLOCKS[phase_name]:
            ax.axvspan(
                start,
                end,
                color=COLOR_TASK_SHADE,
                alpha=0.38,
                linewidth=0,
                zorder=0,
            )

        df_phase = df_group_time[
            (df_group_time["stage"] == phase_name)
            & (df_group_time["Time_for_plot"] >= xlim[0])
            & (df_group_time["Time_for_plot"] <= xlim[1])
        ]

        for cluster in TARGET_CLUSTERS:
            for session_name in ["baseline", "followup"]:
                df_line = df_phase[
                    (df_phase["cluster"] == cluster)
                    & (df_phase["session_name"] == session_name)
                ].sort_values("Time_for_plot")

                if df_line.empty:
                    continue

                color = state_session_color(cluster, session_name)

                # Smoothing, window=6
                raw_vals = df_line["proportion_percent"].values
                smooth_vals = (
                    pd.Series(raw_vals)
                    .rolling(window=6, center=True, min_periods=1)
                    .mean()
                    .values
                )

                ax.plot(
                    df_line["Time_for_plot"],
                    smooth_vals,
                    color=color,
                    linestyle="-",
                    linewidth=2.0,
                    alpha=0.85,
                    zorder=10,
                )

        # Column title (top row only)
        if row_idx == 0:
            ax.set_title(phase_name, pad=8, fontweight="normal")

        # Row label (left column only)
        if col_idx == 0:
            ax.set_ylabel(f"{GROUP_LABEL_TS[group_name]}\n\nProportion (%)")
        else:
            ax.tick_params(labelleft=False)

        # x-axis label on bottom row only
        if row_idx == len(GROUP_ORDER) - 1:
            ax.set_xlabel(phase_cfg["xlabel"])
        else:
            ax.tick_params(labelbottom=False)

        ax.set_xlim(*xlim)
        ax.set_ylim(22, 78)
        ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.grid(True, axis="y", alpha=0.25, linestyle="-", linewidth=0.5)
        sns.despine(ax=ax)

# Legend: State x Session, consistent with the original plot
legend_handles = [
    Line2D([0], [0], linestyle="", marker="", label="State 1"),
    Line2D(
        [0], [0], color=state_session_color(1, "baseline"), linewidth=2.5, label="  B"
    ),
    Line2D(
        [0], [0], color=state_session_color(1, "followup"), linewidth=2.5, label="  F"
    ),
    Line2D([0], [0], linestyle="", marker="", label=""),
    Line2D([0], [0], linestyle="", marker="", label="State 2"),
    Line2D(
        [0], [0], color=state_session_color(2, "baseline"), linewidth=2.5, label="  B"
    ),
    Line2D(
        [0], [0], color=state_session_color(2, "followup"), linewidth=2.5, label="  F"
    ),
]
axes[0, 1].legend(
    handles=legend_handles,
    loc="upper left",
    bbox_to_anchor=(1.02, 1),
    frameon=False,
)

fig.tight_layout()

fig_file = (
    OUTPUT_FOLDER
    / f"time_series_state1_state2_split_Encoding_Retrieval_k{SELECTED_K}.png"
)
fig.savefig(fig_file, dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)

fig_files.append(fig_file)
print(f"Saved figure: {fig_file}")


# --------------------------------------------------
# 13. Barplot: split by maintain/decrease group, laid out by Encoding/Retrieval, State on x-axis
# --------------------------------------------------
print("\nPlotting barplot: maintain/decrease x Encoding/Retrieval...")

bar_fig_files = []

GROUP_LABEL = {"maintain": "Maintain", "decrease": "Decrease"}
PHASE_ORDER = ["Encoding", "Retrieval"]

# Compute data summary for each subplot
bar_summary_rows = []
for group_name in GROUP_ORDER:
    for stage in PHASE_ORDER:
        for cluster in TARGET_CLUSTERS:
            for session_name in ["baseline", "followup"]:
                d_sub = subject_df[
                    (subject_df["stage"] == stage)
                    & (subject_df["cluster"] == cluster)
                    & (subject_df["group"] == group_name)
                    & (subject_df["session_name"] == session_name)
                    & (subject_df["block_type"] == "Task")
                ]
                mean_val = (
                    d_sub["proportion_percent"].mean() if not d_sub.empty else np.nan
                )
                sem_val = d_sub["proportion_percent"].sem() if not d_sub.empty else 0.0
                bar_summary_rows.append(
                    {
                        "group": group_name,
                        "stage": stage,
                        "cluster": cluster,
                        "session_name": session_name,
                        "mean": mean_val,
                        "sem": sem_val,
                    }
                )
bar_summary = pd.DataFrame(bar_summary_rows)
bar_summary.to_csv(
    OUTPUT_FOLDER / f"barplot_data_summary_k{SELECTED_K}.csv",
    index=False,
    encoding="utf-8-sig",
)

# 2 rows (maintain/decrease) x 2 cols (Encoding/Retrieval)
fig, axes = plt.subplots(
    2,
    2,
    figsize=(8, 7),
    sharex="col",
    sharey="row",
    gridspec_kw={"hspace": 0.14, "wspace": 0.12},
)

GROUP_GAP = VIS_PARAM["group_gap"]
STATE_GAP = VIS_PARAM["state_gap"]

for row_idx, group_name in enumerate(GROUP_ORDER):
    # Compute the y-axis range for the current row
    row_data = bar_summary[bar_summary["group"] == group_name]
    row_max = np.nanmax(row_data["mean"] + row_data["sem"])
    y_top = min(100, max(row_max * 1.2, row_max + 10))

    for col_idx, stage in enumerate(PHASE_ORDER):
        ax = axes[row_idx, col_idx]

        xs, means, sems, colors_list, x_labels_list = [], [], [], [], []
        x_map = {}
        state_centers = []

        current_x = 0.0

        for cluster in TARGET_CLUSTERS:
            state_start = current_x

            for session_name in ["baseline", "followup"]:
                xpos = current_x
                x_map[(cluster, session_name)] = xpos

                row_data = bar_summary[
                    (bar_summary["group"] == group_name)
                    & (bar_summary["stage"] == stage)
                    & (bar_summary["cluster"] == cluster)
                    & (bar_summary["session_name"] == session_name)
                ]

                xs.append(xpos)
                means.append(row_data["mean"].iloc[0] if len(row_data) else np.nan)
                sems.append(row_data["sem"].iloc[0] if len(row_data) else np.nan)
                colors_list.append(state_session_color(cluster, session_name))
                x_labels_list.append(SESSION_SHORT[session_name])

                current_x += GROUP_GAP

            state_centers.append((state_start + current_x - GROUP_GAP) / 2)
            current_x += STATE_GAP

        means = np.asarray(means, dtype=float)
        sems = np.asarray(sems, dtype=float)

        ax.bar(
            xs,
            means,
            yerr=sems,
            color=colors_list,
            edgecolor="black",
            linewidth=1.1,
            width=VIS_PARAM["bar_width"],
            capsize=3,
            zorder=10,
        )

        # Significance annotation: paired t-test B vs F
        y_min_val = 20
        ax.set_ylim(y_min_val, y_top)
        y_range = y_top - y_min_val

        level_counter = {}
        for cluster in TARGET_CLUSTERS:
            row_p = paired_df[
                (paired_df["group"] == group_name)
                & (paired_df["stage"] == stage)
                & (paired_df["block_type"] == "Task")
                & (paired_df["cluster"] == cluster)
            ]
            if row_p.empty:
                continue
            p_val = row_p["p_value"].iloc[0]
            if pd.isna(p_val) or p_val >= 0.05:
                continue

            x1 = x_map[(cluster, "baseline")]
            x2 = x_map[(cluster, "followup")]
            i1 = xs.index(x1)
            i2 = xs.index(x2)

            level = level_counter.get(cluster, 0)
            level_counter[cluster] = level + 1

            y = max(means[i1] + sems[i1], means[i2] + sems[i2]) + y_range * (
                0.06 + level * 0.08
            )
            h = y_range * 0.025

            star = p_to_star(p_val)
            if star:
                ax.plot(
                    [x1, x1, x2, x2],
                    [y, y + h, y + h, y],
                    color="black",
                    linewidth=VIS_PARAM["bracket_linewidth"],
                    clip_on=False,
                )
                ax.text(
                    (x1 + x2) / 2,
                    y + h,
                    star,
                    ha="center",
                    va="bottom",
                    fontsize=VIS_PARAM["sig_star_fontsize"],
                    clip_on=False,
                )

        # Column title (top row only)
        if row_idx == 0:
            ax.set_title(stage, pad=8, fontweight="normal")

        # Row label (left column only)
        if col_idx == 0:
            ax.set_ylabel(f"{GROUP_LABEL[group_name]}\n\nProportion (%)")
        else:
            ax.tick_params(labelleft=False)

        # x-axis tick labels shown on bottom row only
        ax.set_xticks(xs)
        if row_idx == 1:
            ax.set_xticklabels(x_labels_list)
        else:
            ax.tick_params(labelbottom=False)

        # State annotation (bottom row only)
        if row_idx == 1:
            for pos, cluster in zip(state_centers, TARGET_CLUSTERS):
                ax.text(
                    pos,
                    -0.16,
                    f"State {cluster}",
                    transform=ax.get_xaxis_transform(),
                    ha="center",
                    va="top",
                    fontsize=VIS_PARAM["state_label_fontsize"],
                    clip_on=False,
                )

        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        ax.grid(axis="y", alpha=0.25, linewidth=0.5)
        sns.despine(ax=ax)

plt.tight_layout()

bar_fig_file = (
    OUTPUT_FOLDER
    / f"barplot_state1_state2_maintain_decrease_Encoding_Retrieval_k{SELECTED_K}.png"
)
fig.savefig(bar_fig_file, dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)

bar_fig_files.append(bar_fig_file)
print(f"Saved bar plot: {bar_fig_file}")


# --------------------------------------------------
# 14. Brief report
# --------------------------------------------------
report = f"""
Longitudinal dynamic FC cluster prediction by maintain/decrease group

Input folder:
{IMG_FOLDER_IN_dyn_connec}

Model folder:
{MODEL_FOLDER}

Output folder:
{OUTPUT_FOLDER}

Selected k:
{SELECTED_K}

Group variable:
{GROUP_VAR}

Group definition:
maintain: {GROUP_VAR} >= 0
decrease: {GROUP_VAR} < 0

Group summary:
{group_summary.to_string(index=False)}

Cerebellar targets:
{CEREB_TARGETS_1BASED.tolist()}

Feature:
3 x 400 = 1200

Outlier threshold:
{outlier_threshold}

Outliers:
{int(outlier_mask.sum())} / {len(outlier_mask)} ({outlier_mask.mean() * 100:.2f}%)

Main files:
1. {labels_csv.name}
2. {summary_csv.name}
3. {subject_csv.name}
4. {paired_csv.name}
5. {time_csv.name}
6. {excel_file.name}

Time-series figures:
{chr(10).join([str(x.name) for x in fig_files])}

Bar-plot figures:
{chr(10).join([str(x.name) for x in bar_fig_files])}

Statistics:
paired_ttest sheet / CSV contains within-group paired tests:
    Follow-up proportion - Baseline proportion

Correction:
p_fdr is FDR-corrected across all group x stage x block_type x cluster tests.

Note:
The time-series figure is computed across all available time points continuously.
Instruction/Other time points are not removed, so the curve does not jump from Encoding to Retrieval.
"""

report_file = OUTPUT_FOLDER / f"longitudinal_cluster_report_bygroup_k{SELECTED_K}.txt"
with open(report_file, "w", encoding="utf-8") as f:
    f.write(report)

print(f"Saved report: {report_file}")

gc.collect()

print("\n" + "=" * 80)
print("Done.")
print(f"Output folder: {OUTPUT_FOLDER}")
print("=" * 80)
