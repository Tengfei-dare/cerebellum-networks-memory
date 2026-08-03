# %%
#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
K-means state group visualization and statistics (group-difference version).

Core functions:
1. State 1 = blue, State 2 = red.
2. Within the same State, High / Moderate / Low use dark / medium / light shades.
3. Time series is split into Encoding / Retrieval columns, dropping the
   non-task section in between.
4. Subject-level state proportion statistics:
   All / Task / Fixation / Task-Encoding / Task-Retrieval.
5. Barplot is explicitly split: left panel Encoding task, right panel Retrieval task.
6. Group comparison uses the Welch t-test.
7. Group-difference time series adds a purple overall trend line (smoothed).
"""

from pathlib import Path
import os
import json

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.colors as mcolors
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import seaborn as sns

# =============================================================================
# 0. Basic setup and visualization parameters
# =============================================================================

if Path.cwd().parent.name == "code_py":
    os.chdir(Path.cwd().parent)

# --- User-adjustable visualization parameters ---
VIS_PARAM = {
    # Font family and font sizes
    "font_size": 16,
    "axes_labelsize": 16,
    "axes_titlesize": 16,
    "xtick_labelsize": 16,
    "ytick_labelsize": 16,
    "legend_fontsize": 14,
    "sig_star_fontsize": 16,
    "state_label_fontsize": 16,
    "phase_label_fontsize": 16,
    # Figure saving and line widths
    "figure_dpi": 150,
    "savefig_dpi": 300,
    "axes_linewidth": 1.2,
    "lines_linewidth": 2.0,
    "bracket_linewidth": 1.1,
    # Bar plot layout parameters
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


# =============================================================================
# 1. Parameters
# =============================================================================

IMG_FOLDER_IN_cereb = Path(
    "../DATA_cereb_bigbrain_dyn_connec_DictLearn_comp50_spars55_fitted_Cerebellum_statMap_epoch50_batch20_seed42/"
)

brain_atlas_name = "schaefer_2018_400Parcels_17Networks"
window_size = 12
step_size = 1

# Selected number of clusters (k). Hardcoded to avoid interactive input.
SELECTED_K = 2

result_folder = (
    IMG_FOLDER_IN_cereb
    / f"{brain_atlas_name}_corr_LedoitWolf_win{window_size}_step{step_size}_cluster_analysis"
)

out_folder = Path("./results_5_cluster_analysis_crosssec_grouped")
out_folder.mkdir(exist_ok=True, parents=True)

subjects_list_source_list = [
    "../psydata_batteries/final_subj_EM_all_1212_complete_info_update20251016_merged_preproc_paired_py_Old50_dataNum821_with_criterion_split_recall_ACC_high_Num299.xlsx",
    "../psydata_batteries/final_subj_EM_all_1212_complete_info_update20251016_merged_preproc_paired_py_Old50_dataNum821_with_criterion_split_recall_ACC_moderate_Num271.xlsx",
    "../psydata_batteries/final_subj_EM_all_1212_complete_info_update20251016_merged_preproc_paired_py_Old50_dataNum821_with_criterion_split_recall_ACC_low_Num251.xlsx",
]

subjects_list_exclude = "./afterPrep_check_log_merge.xlsx"

GROUP_ORDER = ["High", "Moderate", "Low"]
GROUP_SHORT = {"High": "H", "Moderate": "M", "Low": "L"}
GROUP_PAIRS = [("High", "Moderate"), ("High", "Low"), ("Moderate", "Low")]

SUBJECT_COL_CANDIDATES = [
    "subj_id",
    "subject_id",
    "subject",
    "sub_id",
    "participant_id",
    "participant",
    "sub",
]

SESSION_COL_CANDIDATES = [
    "session_id",
    "session",
    "ses",
    "ses_id",
]

# dFC time alignment
offset = -6

# Time ranges
ENC_RANGE = (1, 144)
RET_RANGE = (150, 294)

# Task block
TASK_BLOCK_LEN = 12
N_BLOCKS = 6

# Statistical conditions
CONDITION_ORDER = [
    "All",
    "Task",
    "Fixation",
    "Task-Encoding",
    "Task-Retrieval",
    "Fixation-Encoding",
    "Fixation-Retrieval",
]

TASK_PHASE_ORDER = ["Task-Encoding", "Task-Retrieval"]
FIXATION_PHASE_ORDER = ["Fixation-Encoding", "Fixation-Retrieval"]
BARPLOT_ROWS = [
    ("Task", TASK_PHASE_ORDER),
    ("Fixation", FIXATION_PHASE_ORDER),
]
TASK_PHASE_TITLE = {
    "Task-Encoding": "Encoding",
    "Task-Retrieval": "Retrieval",
}

COLOR_TASK_SHADE = "#e8e8e8"  # Lighter task block shading

# Light color series (consistent with the main visualize script)
STATE_BASE_COLORS = {
    1: "#4da1d5",
    2: "#ff5a5a",
}

FALLBACK_STATE_COLORS = [
    "#4da1d5",
    "#ff5a5a",
    "#fd995f",
    "#90c4e0",
    "#f5a0a0",
    "#fdc89d",
    "#b8d8b0",
    "#e0b8d0",
]

STATE_YLIMS = {
    1: (45, 75),
    2: (25, 55),
}


# =============================================================================
# 2. Utility functions
# =============================================================================


def state_base_color(state):
    return STATE_BASE_COLORS.get(
        state,
        FALLBACK_STATE_COLORS[(state - 1) % len(FALLBACK_STATE_COLORS)],
    )


def adjust_color(hex_color, factor):
    rgb = np.array(mcolors.to_rgb(hex_color))

    if factor < 1:
        rgb = rgb * factor
    else:
        rgb = 1 - (1 - rgb) / factor

    return mcolors.to_hex(np.clip(rgb, 0, 1))


def state_group_color(state, group):
    """
    High = dark, Moderate = medium, Low = light.
    """
    factors = {
        "High": 0.55,
        "Moderate": 0.85,
        "Low": 1.75,
    }
    return adjust_color(state_base_color(state), factors[group])


def get_stars(p):
    if pd.isna(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def welch_ttest(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]

    if len(x) < 2 or len(y) < 2:
        return np.nan, np.nan, len(x), len(y)

    if np.nanstd(x) <= 1e-12 and np.nanstd(y) <= 1e-12:
        return np.nan, np.nan, len(x), len(y)

    t_val, p_val = stats.ttest_ind(x, y, equal_var=False, nan_policy="omit")
    return t_val, p_val, len(x), len(y)


def fdr_bh(pvals):
    pvals = np.asarray(pvals, dtype=float)
    qvals = np.full_like(pvals, np.nan, dtype=float)

    valid = np.isfinite(pvals)

    if valid.sum() == 0:
        return qvals

    pv = pvals[valid]
    order = np.argsort(pv)
    ranked = pv[order]
    m = len(ranked)

    q = ranked * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0, 1)

    q_back = np.empty_like(q)
    q_back[order] = q

    qvals[valid] = q_back
    return qvals


def find_col(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None


def norm_id(x, prefix=None):
    if pd.isna(x):
        return np.nan

    s = str(x).strip()

    if prefix and s.startswith(prefix):
        s = s.replace(prefix, "")

    try:
        f = float(s)
        if f.is_integer():
            s = str(int(f))
    except Exception:
        pass

    return s


def norm_subj(x):
    return norm_id(x, "sub-")


def norm_sess(x):
    return norm_id(x, "ses-")


def get_task_blocks():
    """
    Return task blocks in the plotting coordinate system.
    Encoding:
        1-13, 25-37, ...
    Retrieval:
        150-162, 174-186, ...
    """
    blocks = {"Encoding": [], "Retrieval": []}

    for i in range(N_BLOCKS):
        enc_start = 1 + i * 24
        ret_start = 150 + i * 24

        blocks["Encoding"].append((enc_start, enc_start + TASK_BLOCK_LEN))
        blocks["Retrieval"].append((ret_start, ret_start + TASK_BLOCK_LEN))

    return blocks


def get_phase_from_x(x):
    if ENC_RANGE[0] <= x <= ENC_RANGE[1]:
        return "Encoding"
    if RET_RANGE[0] <= x <= RET_RANGE[1]:
        return "Retrieval"
    return "Other"


def is_task_x(x, task_blocks):
    for phase in ["Encoding", "Retrieval"]:
        for start, end in task_blocks[phase]:
            if start <= x < end:
                return True
    return False


def get_epoch_from_x(x, task_blocks):
    return "Task" if is_task_x(x, task_blocks) else "Fixation"


def get_condition_from_row(row):
    if row["Epoch"] == "Task" and row["Phase"] == "Encoding":
        return "Task-Encoding"

    if row["Epoch"] == "Task" and row["Phase"] == "Retrieval":
        return "Task-Retrieval"

    return row["Epoch"]


def shade_task_blocks(ax, task_blocks):
    for phase in ["Encoding", "Retrieval"]:
        for start, end in task_blocks[phase]:
            ax.axvspan(
                start,
                end,
                color=COLOR_TASK_SHADE,
                alpha=0.38,
                linewidth=0,
                zorder=0,
            )


def add_encoding_retrieval_labels(ax, y=1.03):
    """
    Explicitly label Encoding / Retrieval at the top of the time series.
    """

    ax.text(
        np.mean(ENC_RANGE),
        y,
        "Encoding",
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="bottom",
        fontsize=VIS_PARAM["phase_label_fontsize"],
        clip_on=False,
    )

    ax.text(
        np.mean(RET_RANGE),
        y,
        "Retrieval",
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="bottom",
        fontsize=VIS_PARAM["phase_label_fontsize"],
        clip_on=False,
    )


def add_sig_bracket(ax, x1, x2, y, h, text):
    if not text:
        return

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
        text,
        ha="center",
        va="bottom",
        fontsize=VIS_PARAM["sig_star_fontsize"],
        clip_on=False,
    )


# =============================================================================
# 3. Group information
# =============================================================================


def load_group_table(subject_paths, group_names, exclude_path=None):
    if exclude_path and os.path.exists(exclude_path):
        excl = pd.read_excel(exclude_path)

        c_subj = find_col(excl, SUBJECT_COL_CANDIDATES)
        c_sess = find_col(excl, SESSION_COL_CANDIDATES)

        if c_subj:
            excl["_subj_norm"] = excl[c_subj].apply(norm_subj)
        if c_sess:
            excl["_session_norm"] = excl[c_sess].apply(norm_sess)
    else:
        excl = pd.DataFrame()

    rows = []

    for path, group in zip(subject_paths, group_names):
        if not os.path.exists(path):
            print(f"Warning: group file not found: {path}")
            continue

        df = pd.read_excel(path)

        c_subj = find_col(df, SUBJECT_COL_CANDIDATES)
        c_sess = find_col(df, SESSION_COL_CANDIDATES)

        if c_subj is None:
            raise ValueError(f"Cannot find subject column in {path}")

        df["_subj_norm"] = df[c_subj].apply(norm_subj)
        df["_session_norm"] = df[c_sess].apply(norm_sess) if c_sess else np.nan

        for _, r in df.iterrows():
            subj = r["_subj_norm"]
            sess = r["_session_norm"]

            if pd.isna(subj):
                continue

            excluded = False

            if not excl.empty and "_subj_norm" in excl.columns:
                temp = excl[excl["_subj_norm"] == subj]

                if len(temp) > 0:
                    if "_session_norm" in excl.columns and not pd.isna(sess):
                        excluded = sess in temp["_session_norm"].astype(str).values
                    else:
                        excluded = True

            if not excluded:
                rows.append(
                    {
                        "subj_norm": subj,
                        "session_norm": sess,
                        "Group": group,
                    }
                )

    group_table = pd.DataFrame(rows).drop_duplicates()

    print("\nGroup subjects:")
    print(group_table["Group"].value_counts())

    return group_table


def attach_group(results_df, group_table):
    df = results_df.copy()

    c_subj = find_col(df, SUBJECT_COL_CANDIDATES)
    c_sess = find_col(df, SESSION_COL_CANDIDATES)

    if c_subj is None:
        raise ValueError(
            f"Cannot find subject column in cluster label file: {list(df.columns)}"
        )

    df["_subj_norm"] = df[c_subj].apply(norm_subj)
    df["_session_norm"] = df[c_sess].apply(norm_sess) if c_sess else np.nan

    use_session = (
        c_sess is not None
        and "session_norm" in group_table.columns
        and group_table["session_norm"].notna().any()
    )

    if use_session:
        df = df.merge(
            group_table,
            left_on=["_subj_norm", "_session_norm"],
            right_on=["subj_norm", "session_norm"],
            how="left",
        )
    else:
        gt = group_table[["subj_norm", "Group"]].drop_duplicates("subj_norm")
        df = df.merge(
            gt,
            left_on="_subj_norm",
            right_on="subj_norm",
            how="left",
        )

    print("\nAttach group:")
    print(f"  Total samples: {len(df)}")
    print(f"  Missing group: {df['Group'].isna().sum()}")
    print(df["Group"].value_counts(dropna=False))

    return df[df["Group"].isin(GROUP_ORDER)].copy()


# =============================================================================
# 4. Load clustering results
# =============================================================================

print(f"Result folder: {result_folder}")

available_k_values = sorted(
    int(f.stem.split("_k")[-1]) for f in result_folder.glob("metadata_k*.json")
)

print(f"Available k values: {available_k_values}")

selected_k = SELECTED_K
print(f"Selected k: {selected_k}")

metadata_file = result_folder / f"metadata_k{selected_k}.json"
labels_file = result_folder / f"cluster_labels_k{selected_k}.csv"
centers_file = result_folder / f"cluster_centers_original_k{selected_k}.npy"

with open(metadata_file, "r") as f:
    metadata = json.load(f)

results_df = pd.read_csv(labels_file)
cluster_centers = np.load(centers_file)

best_k = metadata["k"]
n_cereb_targets = metadata["n_cereb_targets"]
n_brain_rois = metadata["n_brain_rois"]
cereb_targets = metadata["cereb_targets"]
silhouette_score = metadata["silhouette_score"]
inertia = metadata["inertia"]

for col in ["cluster_label", "time_point"]:
    if col not in results_df.columns:
        raise ValueError(f"Cluster label file is missing column: {col}")

print(f"\nk={best_k}")
print(f"cluster centers shape: {cluster_centers.shape}")
print(f"label rows: {len(results_df)}")


# =============================================================================
# 5. Group matching + Encoding/Retrieval + Task/Fixation labeling
# =============================================================================

group_table = load_group_table(
    subject_paths=subjects_list_source_list,
    group_names=GROUP_ORDER,
    exclude_path=subjects_list_exclude,
)

results_group_df = attach_group(results_df, group_table)

task_blocks = get_task_blocks()

results_group_df["Time_for_plot"] = results_group_df["time_point"] - offset
results_group_df["Phase"] = results_group_df["Time_for_plot"].apply(get_phase_from_x)
results_group_df["Epoch"] = results_group_df["Time_for_plot"].apply(
    lambda x: get_epoch_from_x(x, task_blocks)
)
results_group_df["Condition"] = results_group_df.apply(get_condition_from_row, axis=1)

results_group_df.to_csv(
    out_folder / f"cluster_labels_k{selected_k}_with_group_phase_epoch.csv",
    index=False,
    encoding="utf-8-sig",
)

print("\nCondition counts:")
print(results_group_df["Condition"].value_counts())


# =============================================================================
# 6. State proportion time series table
# =============================================================================


def make_time_prop_table(df, group_col=None):
    rows = []

    if group_col is None:
        group_items = [("All", df)]
    else:
        group_items = [(g, df[df[group_col] == g]) for g in GROUP_ORDER]

    for group, dfg in group_items:
        if dfg.empty:
            continue

        count = dfg.pivot_table(
            index="cluster_label",
            columns="time_point",
            aggfunc="size",
            fill_value=0,
        )

        pct = count.div(count.sum(axis=0), axis=1) * 100

        for state in range(1, best_k + 1):
            vals = (
                pct.loc[state].values
                if state in pct.index
                else np.zeros(len(pct.columns))
            )

            rows.append(
                pd.DataFrame(
                    {
                        "Group": group,
                        "State": state,
                        "time_point": pct.columns,
                        "Time_for_plot": pct.columns - offset,
                        "Proportion": vals,
                    }
                )
            )

    return pd.concat(rows, ignore_index=True)


df_time_group = make_time_prop_table(results_group_df, group_col="Group")

df_time_group.to_csv(
    out_folder / f"group_state_proportion_over_time_k{selected_k}.csv",
    index=False,
    encoding="utf-8-sig",
)


# =============================================================================
# 7. Group-overlaid time series: Encoding / Retrieval columns, one row per State
# =============================================================================

PURPLE_TREND = "#9b59b6"  # Overall trend line color (purple)

# Two columns: left Encoding (TR 1-144), right Retrieval (TR 150-294)
PHASE_CONFIG = [
    {"name": "Encoding", "xlim": (1, 144), "data_lim": (1, 139), "xlabel": "Time (TR)"},
    {
        "name": "Retrieval",
        "xlim": (150, 294),
        "data_lim": (156, 294),
        "xlabel": "Time (TR)",
    },
]

fig, axes = plt.subplots(
    best_k,
    2,
    figsize=(12, 3 * best_k),
    sharex="col",
    sharey="row",
    gridspec_kw={"hspace": 0.14, "wspace": 0.12},
)
axes = np.atleast_2d(axes)

legend_handles = []  # List of custom legend handles

for idx, state in enumerate(range(1, best_k + 1)):
    for col, phase_cfg in enumerate(PHASE_CONFIG):
        ax = axes[idx, col]
        phase_name = phase_cfg["name"]
        xlim = phase_cfg["xlim"]
        data_lim = phase_cfg["data_lim"]

        # Draw task block shading only for the current phase
        for start, end in task_blocks[phase_name]:
            ax.axvspan(
                start,
                end,
                color=COLOR_TASK_SHADE,
                alpha=0.38,
                linewidth=0,
                zorder=0,
            )

        # Select data within the current phase time range (data_lim controls the
        # data start; Retrieval starts at 156 to skip the instruction period)
        d_phase = df_time_group[
            (df_time_group["State"] == state)
            & (df_time_group["Time_for_plot"] >= data_lim[0])
            & (df_time_group["Time_for_plot"] <= data_lim[1])
        ]

        # Draw the proportion curve for each group
        for group in GROUP_ORDER:
            d = d_phase[d_phase["Group"] == group]

            if d.empty:
                continue

            ax.plot(
                d["Time_for_plot"],
                d["Proportion"],
                color=state_group_color(state, group),
                linewidth=2.0,
                zorder=10,
            )

            # Collect legend handles (three groups per state; only collect from the
            # left column to avoid duplicates + blank rows between states)
            if col == 0:
                legend_handles.append(
                    Line2D(
                        [0],
                        [0],
                        color=state_group_color(state, group),
                        linewidth=2.5,
                        label=GROUP_SHORT[group],
                    )
                )

        # Add a blank row separator between states
        if col == 0 and state < best_k:
            legend_handles.append(Patch(color="none", label=""))

        # Compute the overall trend line: directly count the proportion after
        # merging all groups from the raw data (not the average of the three group
        # proportions, but the state proportion recomputed after merging subjects)
        raw_phase = results_group_df[
            (results_group_df["Time_for_plot"] >= data_lim[0])
            & (results_group_df["Time_for_plot"] <= data_lim[1])
        ]
        count_total = raw_phase.groupby("Time_for_plot").size()
        count_state = (
            raw_phase[raw_phase["cluster_label"] == state]
            .groupby("Time_for_plot")
            .size()
        )
        overall_prop = (
            (count_state / count_total * 100).reindex(count_total.index).fillna(0)
        )
        time_pts = overall_prop.index.values
        raw_vals = overall_prop.values

        if len(raw_vals) >= 3:
            smooth_win = min(6, len(raw_vals) // 3)
            smooth_vals = (
                pd.Series(raw_vals)
                .rolling(window=smooth_win, center=True, min_periods=1)
                .mean()
                .values
            )
        else:
            smooth_vals = raw_vals

        ax.plot(
            time_pts,
            smooth_vals,
            color=PURPLE_TREND,
            linewidth=2.8,
            linestyle="-",
            alpha=0.85,
            zorder=15,
        )

        # Column title (top row only)
        if idx == 0:
            ax.set_title(phase_name, pad=8, fontweight="normal")

        # Row label (left column only)
        if col == 0:
            ax.set_ylabel(f"State {state}\nProportion (%)")

        # Bottom row x-axis label
        if idx == best_k - 1:
            ax.set_xlabel(phase_cfg["xlabel"])

        ax.set_xlim(*xlim)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        ax.grid(True, axis="y", alpha=0.25, linewidth=0.5)

        if state in STATE_YLIMS:
            ax.set_ylim(*STATE_YLIMS[state])

        sns.despine(ax=ax)

# Add the All overall trend line legend handle (after all states, with a blank separator)
legend_handles.append(Patch(color="none", label=""))
legend_handles.append(
    Line2D(
        [0],
        [0],
        color=PURPLE_TREND,
        linewidth=2.8,
        linestyle="-",
        alpha=0.85,
        label="All",
    )
)

axes[0, 1].legend(
    handles=legend_handles,
    loc="upper left",
    bbox_to_anchor=(1.02, 1),
    frameon=False,
)

fig.tight_layout()

group_ts_out = (
    out_folder
    / f"viz_group_state_proportion_Encoding_Retrieval_split_k{selected_k}.png"
)
fig.savefig(group_ts_out, dpi=300, bbox_inches="tight", facecolor="white")
print(f"Time series saved: {group_ts_out}")


# =============================================================================
# 8. Subject-level proportion: All / Task / Fixation / Task-Encoding / Task-Retrieval
# =============================================================================


def compute_subject_state_prop(df):
    rows = []

    for (subj, group), dfs in df.groupby(["_subj_norm", "Group"]):
        for cond in CONDITION_ORDER:
            if cond == "All":
                d = dfs
            elif cond == "Task":
                d = dfs[dfs["Epoch"] == "Task"]
            elif cond == "Fixation":
                d = dfs[dfs["Epoch"] == "Fixation"]
            elif cond == "Task-Encoding":
                d = dfs[dfs["Condition"] == "Task-Encoding"]
            elif cond == "Task-Retrieval":
                d = dfs[dfs["Condition"] == "Task-Retrieval"]
            elif cond == "Fixation-Encoding":
                d = dfs[(dfs["Epoch"] == "Fixation") & (dfs["Phase"] == "Encoding")]
            elif cond == "Fixation-Retrieval":
                d = dfs[(dfs["Epoch"] == "Fixation") & (dfs["Phase"] == "Retrieval")]
            else:
                continue

            n_total = len(d)

            for state in range(1, best_k + 1):
                n_state = np.sum(d["cluster_label"] == state) if n_total > 0 else 0
                prop = n_state / n_total * 100 if n_total > 0 else np.nan

                rows.append(
                    {
                        "subj_id": subj,
                        "Group": group,
                        "Condition": cond,
                        "State": state,
                        "N_total_windows": n_total,
                        "N_state_windows": n_state,
                        "Proportion": prop,
                    }
                )

    return pd.DataFrame(rows)


df_subject_prop = compute_subject_state_prop(results_group_df)

subject_csv = (
    out_folder
    / f"subject_state_proportion_All_Task_Encoding_Retrieval_k{selected_k}.csv"
)
subject_xlsx = (
    out_folder
    / f"subject_state_proportion_All_Task_Encoding_Retrieval_k{selected_k}.xlsx"
)

df_subject_prop.to_csv(subject_csv, index=False, encoding="utf-8-sig")
df_subject_prop.to_excel(subject_xlsx, index=False)

print(f"\nSubject-level proportion saved:")
print(subject_csv)
print(subject_xlsx)


# =============================================================================
# 9. Group comparison: includes Task-Encoding / Task-Retrieval
# =============================================================================

stat_rows = []

for state in range(1, best_k + 1):
    for cond in CONDITION_ORDER:
        d = df_subject_prop[
            (df_subject_prop["State"] == state) & (df_subject_prop["Condition"] == cond)
        ]

        for g1, g2 in GROUP_PAIRS:
            x = d[d["Group"] == g1]["Proportion"].astype(float).values
            y = d[d["Group"] == g2]["Proportion"].astype(float).values

            t_val, p_val, n1, n2 = welch_ttest(x, y)

            stat_rows.append(
                {
                    "State": state,
                    "Condition": cond,
                    "Group_1": g1,
                    "Group_2": g2,
                    "N_1": n1,
                    "N_2": n2,
                    "Mean_1": np.nanmean(x) if len(x) else np.nan,
                    "Mean_2": np.nanmean(y) if len(y) else np.nan,
                    "Std_1": np.nanstd(x, ddof=1) if len(x) > 1 else np.nan,
                    "Std_2": np.nanstd(y, ddof=1) if len(y) > 1 else np.nan,
                    "T_Welch": t_val,
                    "P_Welch": p_val,
                }
            )

df_stats = pd.DataFrame(stat_rows)
df_stats["Q_FDR_BH"] = fdr_bh(df_stats["P_Welch"].values)
df_stats["Sig_P"] = df_stats["P_Welch"].apply(get_stars)
df_stats["Sig_FDR"] = df_stats["Q_FDR_BH"].apply(get_stars)

stats_csv = (
    out_folder
    / f"group_comparison_state_proportion_WelchT_Encoding_Retrieval_k{selected_k}.csv"
)
stats_xlsx = (
    out_folder
    / f"group_comparison_state_proportion_WelchT_Encoding_Retrieval_k{selected_k}.xlsx"
)

df_stats.to_csv(stats_csv, index=False, encoding="utf-8-sig")
df_stats.to_excel(stats_xlsx, index=False)

print("\nTask-Encoding / Task-Retrieval significant results P < 0.05:")
print(
    df_stats[
        df_stats["Condition"].isin(TASK_PHASE_ORDER) & (df_stats["P_Welch"] < 0.05)
    ]
)


# =============================================================================
# 10. Task / Fixation x Encoding / Retrieval 2x2 barplot
# =============================================================================


def plot_2x2_barplot(df_prop, df_stat, out_path):
    """
    2x2 layout:
        Column 1 Encoding    Column 2 Retrieval
    Row 1 Task
    Row 2 Fixation
    """
    # Data for all four conditions
    all_conds = TASK_PHASE_ORDER + FIXATION_PHASE_ORDER
    df = df_prop[df_prop["Condition"].isin(all_conds)].copy()

    summary = df.groupby(["Condition", "State", "Group"], as_index=False).agg(
        Mean=("Proportion", "mean"),
        SEM=(
            "Proportion",
            lambda x: stats.sem(x.dropna()) if x.dropna().size >= 2 else 0,
        ),
        N=("Proportion", lambda x: x.dropna().size),
    )

    # 2 rows (Task/Fixation) x 2 columns (Encoding/Retrieval)
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(9, 3 * 2),
        sharex="col",
        sharey="row",
        gridspec_kw={"hspace": 0.14, "wspace": 0.12},
    )

    GROUP_GAP = VIS_PARAM["group_gap"]
    STATE_GAP = VIS_PARAM["state_gap"]

    for row_idx, (row_label, conds) in enumerate(BARPLOT_ROWS):
        # Compute the y-axis range for the current row
        row_summary = summary[summary["Condition"].isin(conds)]
        row_max = np.nanmax(row_summary["Mean"] + row_summary["SEM"])
        y_top = min(100, max(row_max * 1.2, row_max + 8))

        for col_idx, cond in enumerate(conds):
            ax = axes[row_idx, col_idx]
            phase_name = "Encoding" if col_idx == 0 else "Retrieval"

            xs, means, sems, colors, labels = [], [], [], [], []
            x_map = {}
            state_centers = []

            current_x = 0.0

            for state in range(1, best_k + 1):
                state_start = current_x

                for group in GROUP_ORDER:
                    xpos = current_x
                    x_map[(state, group)] = xpos

                    row_data = summary[
                        (summary["Condition"] == cond)
                        & (summary["State"] == state)
                        & (summary["Group"] == group)
                    ]

                    xs.append(xpos)
                    means.append(row_data["Mean"].iloc[0] if len(row_data) else np.nan)
                    sems.append(row_data["SEM"].iloc[0] if len(row_data) else np.nan)
                    colors.append(state_group_color(state, group))
                    labels.append(GROUP_SHORT[group])

                    current_x += GROUP_GAP

                state_centers.append((state_start + current_x - GROUP_GAP) / 2)
                current_x += STATE_GAP

            means = np.asarray(means, dtype=float)
            sems = np.asarray(sems, dtype=float)

            ax.bar(
                xs,
                means,
                yerr=sems,
                color=colors,
                edgecolor="black",
                linewidth=1.1,
                width=VIS_PARAM["bar_width"],
                capsize=3,
                zorder=10,
            )

            # Significance annotation
            y_min = 30
            ax.set_ylim(y_min, y_top)
            y_range = y_top - y_min

            level_counter = {}
            stat_sub = df_stat[
                (df_stat["Condition"] == cond) & (df_stat["P_Welch"] < 0.05)
            ]

            for _, r in stat_sub.iterrows():
                state = int(r["State"])
                g1 = r["Group_1"]
                g2 = r["Group_2"]

                if (state, g1) not in x_map or (state, g2) not in x_map:
                    continue

                x1 = x_map[(state, g1)]
                x2 = x_map[(state, g2)]

                i1 = xs.index(x1)
                i2 = xs.index(x2)

                level = level_counter.get(state, 0)
                level_counter[state] = level + 1

                y = max(means[i1] + sems[i1], means[i2] + sems[i2]) + y_range * (
                    0.06 + level * 0.08
                )
                h = y_range * 0.025

                add_sig_bracket(ax, x1, x2, y, h, get_stars(r["P_Welch"]))

            # Column title (first row only)
            if row_idx == 0:
                ax.set_title(phase_name, pad=8, fontweight="normal")

            # Row label (first column only)
            if col_idx == 0:
                ax.set_ylabel(f"{row_label}\nProportion (%)")
            else:
                ax.tick_params(labelleft=False)

            # x-axis tick labels shown only on the bottom row
            ax.set_xticks(xs)
            if row_idx == 1:
                ax.set_xticklabels(labels)
            else:
                ax.tick_params(labelbottom=False)

            # State labels (bottom row only, aligned via sharex)
            if row_idx == 1:
                for pos, state in zip(state_centers, range(1, best_k + 1)):
                    ax.text(
                        pos,
                        -0.16,
                        f"State {state}",
                        transform=ax.get_xaxis_transform(),
                        ha="center",
                        va="top",
                        fontsize=VIS_PARAM["state_label_fontsize"],
                        clip_on=False,
                    )

            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
            ax.grid(axis="y", alpha=0.25, linewidth=0.5)
            sns.despine(ax=ax)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")

    print(f"2x2 barplot saved: {out_path}")


barplot_out = (
    out_folder / f"barplot_Task_Fixation_Encoding_Retrieval_2x2_k{selected_k}.png"
)
plot_2x2_barplot(df_subject_prop, df_stats, barplot_out)


# =============================================================================
# 11. Report
# =============================================================================

sig_phase = df_stats[
    df_stats["Condition"].isin(TASK_PHASE_ORDER) & (df_stats["P_Welch"] < 0.05)
].copy()

summary_report = f"""
# K-Means State Group Analysis Report

## Basic Information

- k: {selected_k}
- Silhouette Score: {silhouette_score:.4f}
- Inertia: {inertia:.2f}
- Original samples: {len(results_df)}
- Samples with group assignment: {len(results_group_df)}

## Phase Definition

- Encoding range: TR {ENC_RANGE[0]}-{ENC_RANGE[1]}
- Retrieval range: TR {RET_RANGE[0]}-{RET_RANGE[1]}
- Task-Encoding: task blocks within Encoding
- Task-Retrieval: task blocks within Retrieval

## Groups

"""

for g in GROUP_ORDER:
    n_subj = df_subject_prop[df_subject_prop["Group"] == g]["subj_id"].nunique()
    n_win = len(results_group_df[results_group_df["Group"] == g])
    summary_report += f"- {g}: {n_subj} subjects, {n_win} windows\n"

summary_report += """

## Significant group differences in Task-Encoding / Task-Retrieval, P < 0.05

"""

if sig_phase.empty:
    summary_report += "No significant group differences at uncorrected P < 0.05.\n"
else:
    for _, r in sig_phase.iterrows():
        summary_report += (
            f"- {r['Condition']}, State {int(r['State'])}, "
            f"{r['Group_1']} vs {r['Group_2']}: "
            f"{r['Mean_1']:.2f}% vs {r['Mean_2']:.2f}%, "
            f"t={r['T_Welch']:.3f}, "
            f"p={r['P_Welch']:.4g}, "
            f"q={r['Q_FDR_BH']:.4g}\n"
        )

summary_report += f"""

## Output Files

1. Group-overlaid time series (Encoding / Retrieval split):
   - viz_group_state_proportion_Encoding_Retrieval_split_k{selected_k}.png

2. Subject-level state proportion:
   - subject_state_proportion_All_Task_Encoding_Retrieval_k{selected_k}.csv
   - subject_state_proportion_All_Task_Encoding_Retrieval_k{selected_k}.xlsx

3. Group comparison statistics:
   - group_comparison_state_proportion_WelchT_Encoding_Retrieval_k{selected_k}.csv
   - group_comparison_state_proportion_WelchT_Encoding_Retrieval_k{selected_k}.xlsx

4. Task / Fixation x Encoding / Retrieval 2x2 barplot:
   - barplot_Task_Fixation_Encoding_Retrieval_2x2_k{selected_k}.png
"""

report_file = (
    out_folder / f"group_state_proportion_Encoding_Retrieval_report_k{selected_k}.txt"
)

with open(report_file, "w", encoding="utf-8") as f:
    f.write(summary_report)

print(summary_report)

print("\n" + "=" * 80)
print(
    "Done: three-group difference state proportion time series (with purple overall "
    "trend line) + Encoding/Retrieval split barplot"
)
print(f"Output directory: {out_folder}")
print("=" * 80)
