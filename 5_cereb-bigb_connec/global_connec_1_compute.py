#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
from pathlib import Path
from tqdm import tqdm
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
from nilearn.connectome import ConnectivityMeasure
import statsmodels.api as sm
from statsmodels.formula.api import ols
from statsmodels.stats.multitest import multipletests

# ==============================================================================
# 1. Configuration and path setup
# ==============================================================================
sns.set_style("white")
mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 12,
        "axes.titlesize": 14,
        "axes.titleweight": "bold",
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.linewidth": 1.0,
        "lines.linewidth": 2.0,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.1,
    }
)

# Input paths
subjects_list_source_list = [
    "../psydata_batteries/final_subj_EM_all_1212_complete_info_update20251016_merged_preproc_paired_py_Old50_dataNum821_with_criterion_split_recall_ACC_high_Num299.xlsx",
    "../psydata_batteries/final_subj_EM_all_1212_complete_info_update20251016_merged_preproc_paired_py_Old50_dataNum821_with_criterion_split_recall_ACC_moderate_Num271.xlsx",
    "../psydata_batteries/final_subj_EM_all_1212_complete_info_update20251016_merged_preproc_paired_py_Old50_dataNum821_with_criterion_split_recall_ACC_low_Num251.xlsx",
]
GROUP_NAMES = ["High", "Moderate", "Low"]

# Target ICs and mapping (automatically sorted by index in ascending order)
targer_ic_name_mapping = {26: "Monitoring", 37: "Default-mode", 15: "Evaluation"}
# y-axis plotting order: Default-mode, Monitoring, Evaluation
IC_LABELS = ["Default-mode", "Monitoring", "Evaluation"]
_name_to_ic = {v: k for k, v in targer_ic_name_mapping.items()}
TARGET_ICS = [_name_to_ic[name] for name in IC_LABELS]

brain_atlas_name = "schaefer_2018_400Parcels_17Networks"
dictlearn_name = "DictLearn_comp50_spars55_fitted_Cerebellum_statMap_epoch50_batch20_seed42"
IMG_FOLDER_IN_cereb = Path(f"../DATA_time_series_{dictlearn_name}/")
IMG_FOLDER_IN_brain = Path(f"../DATA_time_series_{brain_atlas_name}/")

OUTPUT_BASE = Path(
    f"../DATA_cereb_bigbrain_global_connec_{dictlearn_name}/{brain_atlas_name}_StaticFC"
)
OUTPUT_BASE.mkdir(parents=True, exist_ok=True)

PHASES = {"Encoding": slice(0, 144), "Retrieval": slice(150, 294)}

# ==============================================================================
# 2. Brain atlas processing: parse 17-network boundaries for plotting
# ==============================================================================
atlas_label_fpath = (
    IMG_FOLDER_IN_brain / "ROIs_plot" / f"{brain_atlas_name}_atlas_labels.txt"
)
atlas_label = pd.read_csv(atlas_label_fpath, sep="\t", header=None, names=["name"])
if "background" in atlas_label.iloc[0]["name"].lower():
    atlas_label = atlas_label.iloc[1:].reset_index(drop=True)


def extract_net_name(x):
    parts = x.split("_")
    return parts[2] if len(parts) > 2 else "Unknown"


atlas_label["network"] = atlas_label["name"].apply(extract_net_name)

# Compute boundaries
net_bounds, net_ticks, net_labels = [], [], []
current_net = atlas_label["network"].iloc[0]
start_idx = 0
for i in range(1, len(atlas_label)):
    if atlas_label["network"].iloc[i] != current_net:
        net_bounds.append(i)
        net_ticks.append(start_idx + (i - start_idx) / 2.0)
        net_labels.append(current_net)
        current_net = atlas_label["network"].iloc[i]
        start_idx = i
net_bounds.append(len(atlas_label))
net_ticks.append(start_idx + (len(atlas_label) - start_idx) / 2.0)
net_labels.append(current_net)


# ==============================================================================
# 3. FC computation and data loading
# ==============================================================================
def calc_static_fc(cereb_ts, brain_ts):
    X = np.hstack([cereb_ts, brain_ts])
    return ConnectivityMeasure(kind="correlation").fit_transform([X])[0][
        : cereb_ts.shape[1], cereb_ts.shape[1] :
    ]


print("\n--- Phase 1: Calculating FC ---")
all_data = []
for g_idx, list_path in enumerate(subjects_list_source_list):
    g_name = GROUP_NAMES[g_idx]
    if not os.path.exists(list_path):
        continue
    df_subj = pd.read_excel(list_path)

    for row in tqdm(df_subj.itertuples(), total=len(df_subj), desc=f"Group {g_name}"):
        c_path = list(
            IMG_FOLDER_IN_cereb.glob(
                f"sub-{row.subj_id}/sub-{row.subj_id}_ses-{row.session_id}.csv"
            )
        )
        b_path = list(
            IMG_FOLDER_IN_brain.glob(
                f"sub-{row.subj_id}/sub-{row.subj_id}_ses-{row.session_id}_*_time_series_{brain_atlas_name}.csv"
            )
        )
        if not c_path or not b_path:
            continue
        try:
            # The order here is already kept consistent via the TARGET_ICS sorting
            ts_c = pd.read_csv(c_path[0]).to_numpy()[:, [ic - 1 for ic in TARGET_ICS]]
            ts_b = pd.read_csv(b_path[0]).to_numpy()
        except Exception:
            continue

        for phase, p_slice in PHASES.items():
            ts_c_p, ts_b_p = ts_c[p_slice, :], ts_b[p_slice, :]
            if ts_c_p.shape[0] != ts_b_p.shape[0] or ts_c_p.shape[0] < 10:
                continue
            fc_mat = calc_static_fc(ts_c_p, ts_b_p)
            if fc_mat is not None:
                all_data.append(
                    {
                        "subj_id": row.subj_id,
                        "Group": g_name,
                        "Phase": phase,
                        "Age": getattr(
                            row, "Age", getattr(row, "Age_Baseline", np.nan)
                        ),
                        "Gender": row.Gender,
                        "Edu": getattr(
                            row, "EDUTotal", getattr(row, "Education", np.nan)
                        ),
                        "FC": fc_mat,
                    }
                )

# ==============================================================================
# 4. Common plotting parameters and functions
# ==============================================================================
HEATMAP_FIGSIZE = (16, 2)
HEATMAP_SUBPLOTS_ADJUST = dict(bottom=0.35, top=0.95)
HEATMAP_VMAX = 0.3
HEATMAP_CBAR_POS = [0.465, -0.1, 0.08, 0.03]
HEATMAP_CBAR_KWS = {"orientation": "horizontal", "ticks": [-0.2, 0, 0.2]}
HEATMAP_CMAP = "RdBu_r"
HEATMAP_DPI = 300


def plot_heatmap(fc_mat, save_path):
    """Plot a compact heatmap with the colorbar placed at the bottom."""
    fig, ax = plt.subplots(figsize=HEATMAP_FIGSIZE)
    fig.subplots_adjust(**HEATMAP_SUBPLOTS_ADJUST)
    cbar_ax = fig.add_axes(HEATMAP_CBAR_POS)

    sns.heatmap(
        fc_mat,
        cmap=HEATMAP_CMAP,
        center=0,
        vmin=-HEATMAP_VMAX,
        vmax=HEATMAP_VMAX,
        ax=ax,
        cbar_ax=cbar_ax,
        cbar_kws=HEATMAP_CBAR_KWS,
    )

    ax.set_aspect("auto")

    for bound in net_bounds[:-1]:
        ax.axvline(x=bound, color="black", linewidth=1.0)

    ax.set_xticks(net_ticks)
    ax.set_xticklabels(net_labels, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(TARGET_ICS)) + 0.5)
    ax.set_yticklabels(IC_LABELS, rotation=0)

    plt.savefig(save_path, dpi=HEATMAP_DPI, bbox_inches="tight")
    plt.close()


print("\n--- Phase 2: Plotting Compact Heatmaps ---")

for phase in PHASES.keys():
    for g_name in GROUP_NAMES:
        mats = [
            d["FC"] for d in all_data if d["Group"] == g_name and d["Phase"] == phase
        ]
        if not mats:
            continue
        mean_fc = np.median(mats, axis=0)
        plot_heatmap(
            mean_fc,
            OUTPUT_BASE / f"Heatmap_400ROIs_{phase}_{g_name}.png",
        )

# ==============================================================================
# 4.5 Overall mean heatmap (all groups combined)
# ==============================================================================
print("\n--- Phase 2.5: Plotting Overall Mean Heatmap ---")

for phase in PHASES.keys():
    # Combine data from all groups
    all_mats = [d["FC"] for d in all_data if d["Phase"] == phase]
    if not all_mats:
        continue
    overall_mean_fc = np.median(all_mats, axis=0)

    # save overall mean heatmap matrix to excel, with row names as IC_LABELS and column names as atlas_label['name']
    df_overall = pd.DataFrame(
        overall_mean_fc, index=IC_LABELS, columns=atlas_label["name"].values
    )
    df_overall.to_excel(
        OUTPUT_BASE / f"Overall_Mean_FC_400ROIs_{phase}.xlsx", index=True, header=True
    )

    # compute average for each 17 networks and save to excel
    network_means = {}
    network_std = {}
    for net in net_labels:
        net_cols = atlas_label[atlas_label["network"] == net].index
        network_means[net] = overall_mean_fc[:, net_cols].mean(axis=1)
        network_std[net] = overall_mean_fc[:, net_cols].std(axis=1)
    df_network = pd.DataFrame(network_means, index=IC_LABELS)
    df_network_std = pd.DataFrame(network_std, index=IC_LABELS)
    # merge as mean +/- std format
    df_network_combined = df_network.astype(str) + " +/- " + df_network_std.astype(str)
    df_network_combined.to_excel(
        OUTPUT_BASE / f"Overall_Mean_FC_by_17Network_{phase}.xlsx",
        index=True,
        header=True,
    )

    plot_heatmap(
        overall_mean_fc,
        OUTPUT_BASE / f"Heatmap_400ROIs_{phase}_Overall.png",
    )

# ==============================================================================
# 5. ANCOVA statistical analysis (with added mapping column)
# ==============================================================================
print("\n--- Phase 3: ANCOVA Analysis ---")
results = []
df_stat = pd.DataFrame(all_data).dropna(subset=["Age", "Gender", "Edu"])

for phase in PHASES.keys():
    df_phase = df_stat[df_stat["Phase"] == phase]
    if df_phase.empty:
        continue

    for i_target, ic_val in enumerate(TARGET_ICS):
        ic_name = targer_ic_name_mapping[ic_val]
        for roi_idx in tqdm(range(400), desc=f"{phase} - {ic_name}", leave=False):
            current_df = df_phase.copy()
            current_df["FC_Value"] = df_phase["FC"].apply(
                lambda x: x[i_target, roi_idx]
            )
            try:
                model = ols(
                    "FC_Value ~ C(Group) + Age + C(Gender) + Edu", data=current_df
                ).fit()
                aov = sm.stats.anova_lm(model, typ=2)
                f_val, p_unc = aov.loc["C(Group)", "F"], aov.loc["C(Group)", "PR(>F)"]
                results.append(
                    {
                        "Phase": phase,
                        "Cereb_IC_Num": ic_val,
                        "Cereb_IC_Name": ic_name,  # Newly added column
                        "ROI_Name": atlas_label.iloc[roi_idx]["name"],
                        "Network": atlas_label.iloc[roi_idx]["network"],
                        "FC_High_Mean": current_df[current_df["Group"] == "High"][
                            "FC_Value"
                        ].median(),
                        "FC_High_STD": current_df[current_df["Group"] == "High"][
                            "FC_Value"
                        ].std(),
                        "FC_Moderate_Mean": current_df[
                            current_df["Group"] == "Moderate"
                        ]["FC_Value"].median(),
                        "FC_Moderate_STD": current_df[
                            current_df["Group"] == "Moderate"
                        ]["FC_Value"].std(),
                        "FC_Low_Mean": current_df[current_df["Group"] == "Low"][
                            "FC_Value"
                        ].median(),
                        "FC_Low_STD": current_df[current_df["Group"] == "Low"][
                            "FC_Value"
                        ].std(),
                        "F_Group": f_val,
                        "p_uncorr": p_unc,
                    }
                )
            except Exception:
                continue

df_res = pd.DataFrame(results)

# Benjamini-Hochberg FDR correction across the 400 ROIs within each Phase x IC family
df_res["p_fdr_bh"] = np.nan
for _, grp_idx in df_res.groupby(["Phase", "Cereb_IC_Num"]).groups.items():
    p_vals = df_res.loc[grp_idx, "p_uncorr"]
    _, p_corr, _, _ = multipletests(p_vals, method="fdr_bh")
    df_res.loc[grp_idx, "p_fdr_bh"] = p_corr

out_excel = OUTPUT_BASE / "StaticFC_ANCOVA_Results_Selected_Mapped.xlsx"
df_res.to_excel(out_excel, index=False)
print(f"\n[SUCCESS] Analysis complete. Results saved to: {out_excel}")
