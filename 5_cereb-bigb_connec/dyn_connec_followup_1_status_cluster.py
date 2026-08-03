# %%
"""
Longitudinal dynamic FC cluster prediction and time-series plotting

Input:
sub-{subj_id}/sub-{subj_id}_ses-{session_id}_ICs_dyn_conn_WholeTask_win12_step1.npy

Pipeline:
1. Read the longitudinal baseline / follow-up subject table
2. Load each raw dynamic FC file
3. Extract IC26, IC37, IC15 to form 3x400 features
4. Predict clusters using the scaler + KMeans saved during training
5. Mark extreme-value samples as -1 and exclude them from proportion stats
6. Output labels, summary, and time-resolved proportion
7. Plot the continuous State 1/2 time series for baseline / follow-up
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
from matplotlib.ticker import PercentFormatter, MaxNLocator
from tqdm import tqdm

# --------------------------------------------------
# 0. Working directory
# --------------------------------------------------
if Path.cwd().parent.name == "code_py":
    os.chdir(Path.cwd().parent)

# --------------------------------------------------
# 1. Basic plotting style
# --------------------------------------------------
plt.style.use("default")
mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 10,
        "axes.labelsize": 12,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "axes.linewidth": 1.0,
        "lines.linewidth": 2.0,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.1,
        "figure.max_open_warning": 0,
    }
)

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

OUTPUT_FOLDER = (
    IMG_FOLDER_IN_cereb
    / f"{brain_atlas_name}_corr_LedoitWolf_win{window_size}_step{step_size}_cluster_analysis_longitudinal_k{SELECTED_K}"
)
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

subjects_list_source = (
    "../psydata_batteries/"
    "final_subj_EM_all_1212_complete_info_update20251016_merged_preproc_paired_py_"
    "Old50_dataNum913_with_criterion_followup_SubjNum78_change_maxdiff.xlsx"
)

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

# baseline light color, follow-up dark color
STATE_COLOR = {
    1: {"baseline": "#9ecae1", "followup": "#2166ac"},
    2: {"baseline": "#f4a6a6", "followup": "#ca0020"},
}

COLOR_TASK_SHADE = "#d9d9d9"

print(f"Dynamic FC folder: {IMG_FOLDER_IN_dyn_connec}")
print(f"Model folder: {MODEL_FOLDER}")
print(f"Output folder: {OUTPUT_FOLDER}")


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

# If metadata has no threshold, it can be set manually here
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
for col in ["subj_id", "sess_id_1", "sess_id_2"]:
    if col not in subj_df.columns:
        raise ValueError(f"Missing column: {col}")
    subj_df[col] = subj_df[col].apply(clean_id)

X_list = []
meta_rows = []
missing_rows = []

for _, row in tqdm(subj_df.iterrows(), total=len(subj_df), desc="Subjects"):
    subj_id = row["subj_id"]
    sess1 = row["sess_id_1"]
    sess2 = row["sess_id_2"]

    files = {
        "baseline": (sess1, get_dyn_file(subj_id, sess1)),
        "followup": (sess2, get_dyn_file(subj_id, sess2)),
    }

    if not files["baseline"][1].exists() or not files["followup"][1].exists():
        missing_rows.append(
            {
                "subj_id": subj_id,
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
        dyn = np.load(fpath)  # shape: n_windows x 50 x 400

        if dyn.ndim != 3 or dyn.shape[2] != N_BRAIN_ROIS:
            raise ValueError(f"Unexpected shape for {fpath}: {dyn.shape}")

        X_sub = dyn[:, CEREB_TARGETS_0BASED, :].reshape(dyn.shape[0], -1)

        for t in range(X_sub.shape[0]):
            X_list.append(X_sub[t])
            meta_rows.append(
                {
                    "subj_id": subj_id,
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
        OUTPUT_FOLDER / "missing_dynamic_fc_files.csv", index=False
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

# Save the full labels
labels_csv = OUTPUT_FOLDER / f"longitudinal_cluster_labels_all_k{SELECTED_K}.csv"
meta_df.to_csv(labels_csv, index=False)

# --------------------------------------------------
# 7. Summary proportions: All/Task/Fixation, Encoding/Retrieval
# --------------------------------------------------
print("\nComputing summary tables...")

summary_rows = []

for session_name in ["baseline", "followup"]:
    for stage in ["Encoding", "Retrieval"]:
        df_stage = meta_df[
            (meta_df["session_name"] == session_name) & (meta_df["stage"] == stage)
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

# Subject-level summary
subject_rows = []
for subj_id in sorted(meta_df["subj_id"].unique()):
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
# 8. State 1/2 proportion at each time point
#    Note: Instruction/Other is not skipped; the whole task is computed continuously
# --------------------------------------------------
time_rows = []

for session_name in ["baseline", "followup"]:
    df_sess = meta_df[meta_df["session_name"] == session_name]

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
# 9. Save Excel and CSV
# --------------------------------------------------
print("\nSaving tables...")

summary_csv = OUTPUT_FOLDER / f"summary_state1_state2_k{SELECTED_K}.csv"
subject_csv = OUTPUT_FOLDER / f"subject_level_state1_state2_k{SELECTED_K}.csv"
time_csv = OUTPUT_FOLDER / f"time_resolved_state1_state2_k{SELECTED_K}.csv"

summary_df.to_csv(summary_csv, index=False)
subject_df.to_csv(subject_csv, index=False)
time_df.to_csv(time_csv, index=False)

excel_file = OUTPUT_FOLDER / f"longitudinal_cluster_results_k{SELECTED_K}.xlsx"
with pd.ExcelWriter(excel_file, engine="openpyxl") as writer:
    summary_df.to_excel(writer, sheet_name="summary", index=False)
    subject_df.to_excel(writer, sheet_name="subject_level", index=False)
    time_df.to_excel(writer, sheet_name="time_resolved", index=False)
    pd.DataFrame(missing_rows).to_excel(writer, sheet_name="missing_files", index=False)
    meta_df.to_excel(writer, sheet_name="labels_all", index=False)

print(f"Saved Excel: {excel_file}")

# --------------------------------------------------
# 10. Plot continuous time series
# --------------------------------------------------
print("\nPlotting continuous time series...")

fig, ax = plt.subplots(figsize=(14, 4))

# Task block shading
for stage in ["Encoding", "Retrieval"]:
    for start, end in TASK_BLOCKS[stage]:
        ax.axvspan(
            start,
            end,
            color=COLOR_TASK_SHADE,
            alpha=0.45,
            linewidth=0,
            zorder=0,
        )

# Stage markers
ax.text(72, 82, "Encoding", ha="center", va="top", fontsize=12, fontweight="bold")
ax.text(222, 82, "Retrieval", ha="center", va="top", fontsize=12, fontweight="bold")

for cluster in TARGET_CLUSTERS:
    for session_name in ["baseline", "followup"]:
        df_line = time_df[
            (time_df["cluster"] == cluster) & (time_df["session_name"] == session_name)
        ].sort_values("time_point")

        color = STATE_COLOR[cluster][session_name]
        linestyle = "-"
        linewidth = 2.0
        alpha = 0.8

        ax.plot(
            df_line["time_point"],
            df_line["proportion_percent"],
            color=color,
            linestyle=linestyle,
            linewidth=linewidth,
            marker="o",
            markersize=2.5,
            markeredgecolor="white",
            markeredgewidth=0.4,
            alpha=alpha,
            label=f"State {cluster} - {SESSION_LABEL[session_name]}",
            zorder=10,
        )

max_tp = int(time_df["time_point"].max())

ax.set_xlabel("Time Point")
ax.set_ylabel("Proportion (%)")

ax.set_xlim(1, max(max_tp, 294))
ax.set_ylim(22, 78)
ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
ax.yaxis.set_major_locator(MaxNLocator(nbins=5))

ax.grid(True, alpha=0.3, linestyle="-", linewidth=0.5)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax.legend(
    loc="upper left",
    bbox_to_anchor=(1.02, 1),
    frameon=False,
    fontsize=10,
)

plt.tight_layout()

fig_file = OUTPUT_FOLDER / f"time_series_state1_state2_whole_task_k{SELECTED_K}.png"
plt.savefig(fig_file, dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)

print(f"Saved figure: {fig_file}")

# --------------------------------------------------
# 11. Brief report
# --------------------------------------------------
report = f"""
Longitudinal dynamic FC cluster prediction

Input folder:
{IMG_FOLDER_IN_dyn_connec}

Model folder:
{MODEL_FOLDER}

Output folder:
{OUTPUT_FOLDER}

Selected k:
{SELECTED_K}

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
4. {time_csv.name}
5. {excel_file.name}
6. {fig_file.name}

Note:
The time-series figure is computed across all available time points continuously.
Instruction/Other time points are not removed, so the curve does not jump from Encoding to Retrieval.
"""

report_file = OUTPUT_FOLDER / f"longitudinal_cluster_report_k{SELECTED_K}.txt"
with open(report_file, "w", encoding="utf-8") as f:
    f.write(report)

print(f"Saved report: {report_file}")

gc.collect()

print("\n" + "=" * 80)
print("Done.")
print(f"Output folder: {OUTPUT_FOLDER}")
print("=" * 80)
