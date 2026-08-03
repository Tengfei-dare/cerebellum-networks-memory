#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Longitudinal Static FC Paired Difference Analysis by Maintain / Decrease Groups

Group by recall_ACC_diff:
    maintain: recall_ACC_diff >= 0
    decrease: recall_ACC_diff < 0

Core outputs:
    1. Compute Baseline and Follow-up static FC separately for the maintain / decrease groups.
    2. Run a paired t-test for each group and each phase:
            Follow-up FC_z - Baseline FC_z
       where FC is Fisher-z transformed before entering the statistics.
    3. Output a total of 2 groups x 2 phases = 4 "pre/post difference" t-value heatmaps.
    4. Save the paired t-test results for each group x phase, including:
            - t value matrix
            - p uncorrected matrix
            - p FDR matrix
            - mean baseline FC
            - mean follow-up FC
            - mean delta zFC
            - long-format edge-wise table
    5. Save subject-level FC availability.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from scipy.stats import ttest_rel
from statsmodels.stats.multitest import multipletests
from nilearn.connectome import ConnectivityMeasure

# ==============================================================================
# 1. Configuration
# ==============================================================================

sns.set_style("white")
plt.rcParams["font.family"] = "Arial"

subjects_list_source = (
    "../psydata_batteries/"
    "final_subj_EM_all_1212_complete_info_update20251016_merged_preproc_paired_py_"
    "Old50_dataNum913_with_criterion_followup_SubjNum78_change_maxdiff.xlsx"
)

GROUP_VAR = "recall_ACC_diff"
GROUP_ORDER = ["maintain", "decrease"]

SESSION_CONFIG = {
    "Baseline": "sess_id_1",
    "Followup": "sess_id_2",
}

PHASES = {
    "Encoding": slice(0, 144),
    "Retrieval": slice(150, 294),
}

target_ic_name_mapping = {
    26: "Net 2",
    37: "Net 35",
    15: "Net 46",
}

TARGET_ICS = [
    ic for ic, name in sorted(target_ic_name_mapping.items(), key=lambda item: item[1])
]
IC_LABELS = [target_ic_name_mapping[ic] for ic in TARGET_ICS]

brain_atlas_name = "schaefer_2018_400Parcels_17Networks"
dictlearn_name = (
    "DictLearn_comp50_spars55_fitted_"
    "Cerebellum_statMap_epoch50_batch20_seed42"
)

IMG_FOLDER_IN_CEREB = Path(f"../DATA_time_series_{dictlearn_name}/")
IMG_FOLDER_IN_BRAIN = Path(f"../DATA_time_series_{brain_atlas_name}/")

OUTPUT_BASE = Path(f"./results_5_StaticFC_Longitudinal_PairedDiff")
OUTPUT_BASE.mkdir(parents=True, exist_ok=True)

VMAX_FC = 0.3
P_SIG = 0.01
FDR_ALPHA = 0.05

print(f"Subject table: {subjects_list_source}")
print(f"Group variable: {GROUP_VAR}")
print(f"Cerebellar time-series folder: {IMG_FOLDER_IN_CEREB}")
print(f"Cortical time-series folder: {IMG_FOLDER_IN_BRAIN}")
print(f"Output folder: {OUTPUT_BASE}")


# ==============================================================================
# 2. Load atlas labels and network boundaries
# ==============================================================================

atlas_label_fpath = (
    IMG_FOLDER_IN_BRAIN / "ROIs_plot" / f"{brain_atlas_name}_atlas_labels.txt"
)

atlas_label = pd.read_csv(
    atlas_label_fpath,
    sep="\t",
    header=None,
    names=["name"],
)

if "background" in atlas_label.iloc[0]["name"].lower():
    atlas_label = atlas_label.iloc[1:].reset_index(drop=True)


def extract_net_name(label_name):
    """Extract Schaefer network name from ROI label."""
    parts = label_name.split("_")
    return parts[2] if len(parts) > 2 else "Unknown"


atlas_label["network"] = atlas_label["name"].apply(extract_net_name)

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
# 3. Helper functions
# ==============================================================================


def assign_group(x):
    """Assign maintain / decrease group by recall_ACC_diff."""
    if pd.isna(x):
        return np.nan
    return "maintain" if x >= 0 else "decrease"


def calc_static_fc(cereb_ts, brain_ts):
    """Compute cerebellum-to-cortex static correlation FC."""
    x = np.hstack([cereb_ts, brain_ts])
    fc = ConnectivityMeasure(kind="correlation").fit_transform([x])[0]
    return fc[: cereb_ts.shape[1], cereb_ts.shape[1] :]


def fisher_z(x):
    """Fisher-z transform."""
    return np.arctanh(np.clip(x, -0.999999, 0.999999))


def fisher_r(z):
    """Inverse Fisher-z transform."""
    return np.tanh(z)


def fisher_z_mean_fc(fc_mats):
    """Compute mean FC using Fisher-z averaging."""
    mats = np.asarray(fc_mats, dtype=float)
    return fisher_r(np.nanmean(fisher_z(mats), axis=0))


def get_cereb_ts_path(subj_id, sess_id):
    """Find cerebellar time-series CSV."""
    pattern = f"sub-{subj_id}/sub-{subj_id}_ses-{sess_id}.csv"
    paths = list(IMG_FOLDER_IN_CEREB.glob(pattern))
    return paths[0] if paths else None


def get_brain_ts_path(subj_id, sess_id):
    """Find cortical Schaefer time-series CSV."""
    pattern = (
        f"sub-{subj_id}/"
        f"sub-{subj_id}_ses-{sess_id}_*_time_series_{brain_atlas_name}.csv"
    )
    paths = list(IMG_FOLDER_IN_BRAIN.glob(pattern))
    return paths[0] if paths else None


def p_to_star(p):
    """Convert p-value to significance marker."""
    if pd.isna(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def make_group_output_folder(group_name):
    out = OUTPUT_BASE / f"group-{group_name}"
    out.mkdir(parents=True, exist_ok=True)
    return out


def save_matrix_excel(mat_dict, out_path):
    """Save multiple IC x ROI matrices to one Excel file."""
    with pd.ExcelWriter(out_path) as writer:
        for sheet_name, mat in mat_dict.items():
            df = pd.DataFrame(
                mat,
                index=IC_LABELS,
                columns=atlas_label["name"].values,
            )
            df.to_excel(writer, sheet_name=sheet_name)


def save_network_summary(mean_fc, group_name, session_name, phase, output_folder):
    """Save mean and SD summarized within each Schaefer 17-network."""
    network_means = {}
    network_stds = {}

    for net in net_labels:
        net_cols = atlas_label[atlas_label["network"] == net].index
        network_means[net] = mean_fc[:, net_cols].mean(axis=1)
        network_stds[net] = mean_fc[:, net_cols].std(axis=1)

    df_mean = pd.DataFrame(network_means, index=IC_LABELS)
    df_std = pd.DataFrame(network_stds, index=IC_LABELS)

    df_combined = df_mean.round(4).astype(str) + " +/- " + df_std.round(4).astype(str)

    out_path = (
        output_folder / f"Mean_FC_by_17Network_{group_name}_{session_name}_{phase}.xlsx"
    )
    df_combined.to_excel(out_path, index=True)
    print(f"Saved network summary: {out_path}")


def save_paired_ttest_results(
    group_name,
    phase,
    paired_subjs,
    mean_base_fc,
    mean_follow_fc,
    mean_delta_z,
    t_mat,
    p_mat,
    p_fdr_mat,
    output_folder,
):
    """Save paired t-test results in matrix and long formats."""
    n_pairs = len(paired_subjs)

    matrix_path = (
        output_folder
        / f"PairedT_Followup_minus_Baseline_{group_name}_{phase}_Matrix.xlsx"
    )

    save_matrix_excel(
        {
            "mean_baseline_FC_r": mean_base_fc,
            "mean_followup_FC_r": mean_follow_fc,
            "mean_delta_FC_z": mean_delta_z,
            "t_value": t_mat,
            "p_uncorrected": p_mat,
            "p_fdr": p_fdr_mat,
        },
        matrix_path,
    )

    rows = []

    for i_ic, ic_label in enumerate(IC_LABELS):
        ic_num = TARGET_ICS[i_ic]

        for roi_idx in range(len(atlas_label)):
            p_unc = p_mat[i_ic, roi_idx]
            p_fdr = p_fdr_mat[i_ic, roi_idx]

            rows.append(
                {
                    "Group": group_name,
                    "Phase": phase,
                    "N_pairs": n_pairs,
                    "Cereb_IC_Num": ic_num,
                    "Cereb_IC_Name": ic_label,
                    "ROI_Index": roi_idx + 1,
                    "ROI_Name": atlas_label.iloc[roi_idx]["name"],
                    "Network": atlas_label.iloc[roi_idx]["network"],
                    "Mean_Baseline_FC_r": mean_base_fc[i_ic, roi_idx],
                    "Mean_Followup_FC_r": mean_follow_fc[i_ic, roi_idx],
                    "Mean_Delta_FC_z_Followup_minus_Baseline": mean_delta_z[
                        i_ic, roi_idx
                    ],
                    "t_Followup_minus_Baseline": t_mat[i_ic, roi_idx],
                    "p_uncorrected": p_unc,
                    "p_fdr": p_fdr,
                    "sig_uncorrected": p_to_star(p_unc),
                    "sig_fdr": p_to_star(p_fdr),
                }
            )

    long_path = (
        output_folder
        / f"PairedT_Followup_minus_Baseline_{group_name}_{phase}_Long.xlsx"
    )
    pd.DataFrame(rows).to_excel(long_path, index=False)

    print(f"Saved paired t-test matrix: {matrix_path}")
    print(f"Saved paired t-test long table: {long_path}")


def plot_t_heatmap(
    t_mat,
    sig_mask,
    group_name,
    phase,
    n_pairs,
    output_folder,
    sig_desc="p < 0.01",
    filename_suffix="unc_p0p01",
):
    """
    Plot t-value heatmap for significant edges only.

    Positive t means Follow-up > Baseline.
    """
    t_sig = np.where(sig_mask, t_mat, np.nan)

    finite_vals = np.abs(t_sig[np.isfinite(t_sig)])
    vmax_t = max(2.0, np.nanpercentile(finite_vals, 98)) if finite_vals.size else 2.0

    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad(color="white")

    fig, ax = plt.subplots(figsize=(16, 2.4))

    sns.heatmap(
        t_sig,
        cmap=cmap,
        center=0,
        vmin=-vmax_t,
        vmax=vmax_t,
        mask=~sig_mask,
        ax=ax,
        cbar_kws={
            "label": "t value",
            "shrink": 0.8,
            "pad": 0.02,
        },
    )

    ax.set_facecolor("white")
    ax.set_aspect("auto")

    for bound in net_bounds[:-1]:
        ax.axvline(x=bound, color="black", linewidth=1.0)

    ax.set_xticks(net_ticks)
    ax.set_xticklabels(net_labels, rotation=45, ha="right", fontsize=10)

    ax.set_yticks(np.arange(len(TARGET_ICS)) + 0.5)
    ax.set_yticklabels(IC_LABELS, rotation=0, fontsize=11)

    ax.set_xlabel("")
    ax.set_ylabel("")

    ax.set_title(
        (
            f"{group_name}: Follow-up minus Baseline Static FC, {phase}\n"
            f"Paired t-test, N={n_pairs}, displayed {sig_desc}"
        ),
        pad=20,
        fontweight="bold",
        fontsize=14,
    )

    out_path = (
        output_folder
        / f"Heatmap_Tvalue_SignificantOnly_{group_name}_Followup_minus_Baseline_"
        f"{phase}_{filename_suffix}.png"
    )
    plt.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()

    print(f"Saved significant-only t-value heatmap: {out_path}")


def run_paired_ttest_for_group_phase(all_data, group_name, phase):
    """Run edge-wise paired t-tests between Follow-up and Baseline for one group x phase."""
    output_folder = make_group_output_folder(group_name)

    baseline_dict = {
        d["subj_id"]: d["FC"]
        for d in all_data
        if d["Group"] == group_name
        and d["Session"] == "Baseline"
        and d["Phase"] == phase
    }
    followup_dict = {
        d["subj_id"]: d["FC"]
        for d in all_data
        if d["Group"] == group_name
        and d["Session"] == "Followup"
        and d["Phase"] == phase
    }

    paired_subjs = sorted(set(baseline_dict.keys()) & set(followup_dict.keys()))

    if len(paired_subjs) < 3:
        print(
            f"[WARNING] Too few paired subjects for group={group_name}, "
            f"phase={phase}: N={len(paired_subjs)}"
        )
        return None

    baseline_stack = np.stack([baseline_dict[s] for s in paired_subjs], axis=0)
    followup_stack = np.stack([followup_dict[s] for s in paired_subjs], axis=0)

    baseline_z = fisher_z(baseline_stack)
    followup_z = fisher_z(followup_stack)
    delta_z = followup_z - baseline_z

    mean_base_fc = fisher_r(np.nanmean(baseline_z, axis=0))
    mean_follow_fc = fisher_r(np.nanmean(followup_z, axis=0))
    mean_delta_z = np.nanmean(delta_z, axis=0)

    # Positive t means Follow-up > Baseline.
    t_mat, p_mat = ttest_rel(
        followup_z,
        baseline_z,
        axis=0,
        nan_policy="omit",
    )

    p_flat = p_mat.ravel()
    valid = np.isfinite(p_flat)

    p_fdr_flat = np.full_like(p_flat, np.nan, dtype=float)

    if valid.sum() > 0:
        _, p_fdr_flat[valid], _, _ = multipletests(
            p_flat[valid],
            alpha=FDR_ALPHA,
            method="fdr_bh",
        )

    p_fdr_mat = p_fdr_flat.reshape(p_mat.shape)

    save_paired_ttest_results(
        group_name=group_name,
        phase=phase,
        paired_subjs=paired_subjs,
        mean_base_fc=mean_base_fc,
        mean_follow_fc=mean_follow_fc,
        mean_delta_z=mean_delta_z,
        t_mat=t_mat,
        p_mat=p_mat,
        p_fdr_mat=p_fdr_mat,
        output_folder=output_folder,
    )

    plot_t_heatmap(
        t_mat=t_mat,
        sig_mask=np.isfinite(p_mat) & (p_mat < 0.01),
        group_name=group_name,
        phase=phase,
        n_pairs=len(paired_subjs),
        output_folder=output_folder,
        sig_desc="uncorrected p < 0.01",
        filename_suffix="unc_p0p01",
    )

    plot_t_heatmap(
        t_mat=t_mat,
        sig_mask=np.isfinite(p_mat) & (p_mat < 0.001),
        group_name=group_name,
        phase=phase,
        n_pairs=len(paired_subjs),
        output_folder=output_folder,
        sig_desc="uncorrected p < 0.001",
        filename_suffix="unc_p0p001",
    )

    plot_t_heatmap(
        t_mat=t_mat,
        sig_mask=np.isfinite(p_fdr_mat) & (p_fdr_mat < 0.05),
        group_name=group_name,
        phase=phase,
        n_pairs=len(paired_subjs),
        output_folder=output_folder,
        sig_desc="FDR p < 0.05",
        filename_suffix="fdr_p0p05",
    )

    # Also save network summary for mean baseline / follow-up / delta-z
    save_network_summary(
        mean_fc=mean_base_fc,
        group_name=group_name,
        session_name="Baseline",
        phase=phase,
        output_folder=output_folder,
    )
    save_network_summary(
        mean_fc=mean_follow_fc,
        group_name=group_name,
        session_name="Followup",
        phase=phase,
        output_folder=output_folder,
    )

    delta_z_path = (
        output_folder
        / f"Mean_Delta_FC_z_by_17Network_{group_name}_Followup_minus_Baseline_{phase}.xlsx"
    )

    network_delta_means = {}
    network_delta_stds = {}

    for net in net_labels:
        net_cols = atlas_label[atlas_label["network"] == net].index
        network_delta_means[net] = mean_delta_z[:, net_cols].mean(axis=1)
        network_delta_stds[net] = mean_delta_z[:, net_cols].std(axis=1)

    df_delta_mean = pd.DataFrame(network_delta_means, index=IC_LABELS)
    df_delta_std = pd.DataFrame(network_delta_stds, index=IC_LABELS)
    df_delta_combined = (
        df_delta_mean.round(4).astype(str) + " +/- " + df_delta_std.round(4).astype(str)
    )
    df_delta_combined.to_excel(delta_z_path, index=True)
    print(f"Saved delta-z network summary: {delta_z_path}")

    return {
        "Group": group_name,
        "Phase": phase,
        "N_pairs": len(paired_subjs),
        "N_edges_unc_p_lt_0p01": int(np.sum(np.isfinite(p_mat) & (p_mat < 0.01))),
        "N_edges_unc_p_lt_0p001": int(np.sum(np.isfinite(p_mat) & (p_mat < 0.001))),
        "N_edges_fdr_p_lt_0p05": int(
            np.sum(np.isfinite(p_fdr_mat) & (p_fdr_mat < 0.05))
        ),
    }


# ==============================================================================
# 4. Load subject table and assign groups
# ==============================================================================

print("\n--- Phase 1: Loading subject table and assigning groups ---")

df_subj = pd.read_excel(subjects_list_source)

required_cols = ["subj_id", "sess_id_1", "sess_id_2", GROUP_VAR]
missing_cols = [c for c in required_cols if c not in df_subj.columns]

if missing_cols:
    raise ValueError(f"Missing required columns in subject table: {missing_cols}")

df_subj["subj_id"] = pd.to_numeric(df_subj["subj_id"], errors="coerce")
df_subj["sess_id_1"] = pd.to_numeric(df_subj["sess_id_1"], errors="coerce")
df_subj["sess_id_2"] = pd.to_numeric(df_subj["sess_id_2"], errors="coerce")
df_subj[GROUP_VAR] = pd.to_numeric(df_subj[GROUP_VAR], errors="coerce")

df_subj = df_subj.dropna(subset=["subj_id", "sess_id_1", "sess_id_2", GROUP_VAR]).copy()

df_subj["subj_id"] = df_subj["subj_id"].astype(int)
df_subj["sess_id_1"] = df_subj["sess_id_1"].astype(int)
df_subj["sess_id_2"] = df_subj["sess_id_2"].astype(int)
df_subj["Group"] = df_subj[GROUP_VAR].apply(assign_group)

df_subj = df_subj[df_subj["Group"].isin(GROUP_ORDER)].reset_index(drop=True)

group_summary = (
    df_subj.groupby("Group")
    .size()
    .reindex(GROUP_ORDER)
    .reset_index(name="N_subjects_in_table")
)
group_summary_path = OUTPUT_BASE / "GroupSummary_recall_ACC_diff.xlsx"
group_summary.to_excel(group_summary_path, index=False)

print("\nGroup summary:")
print(group_summary)
print(f"Saved group summary: {group_summary_path}")


# ==============================================================================
# 5. Compute FC for baseline and follow-up by group
# ==============================================================================

print("\n--- Phase 2: Calculating subject-level static FC ---")

all_data = []

for session_name, sess_col in SESSION_CONFIG.items():

    if sess_col not in df_subj.columns:
        print(f"[WARNING] Missing session column: {sess_col}")
        continue

    print(f"\nProcessing session: {session_name} ({sess_col})")

    for row in tqdm(
        df_subj.itertuples(index=False),
        total=len(df_subj),
        desc=session_name,
    ):
        subj_id = int(getattr(row, "subj_id"))
        group_name = getattr(row, "Group")

        try:
            sess_id = int(getattr(row, sess_col))
        except Exception:
            continue

        cereb_path = get_cereb_ts_path(subj_id, sess_id)
        brain_path = get_brain_ts_path(subj_id, sess_id)

        if cereb_path is None or brain_path is None:
            print(
                f"[WARNING] Missing time series: "
                f"group={group_name}, sub-{subj_id}, ses-{sess_id}, {session_name}"
            )
            continue

        try:
            ts_cereb_all = pd.read_csv(cereb_path).to_numpy()
            ts_brain = pd.read_csv(brain_path).to_numpy()

            # Convert IC numbers to zero-based column indices.
            ts_cereb = ts_cereb_all[:, [ic - 1 for ic in TARGET_ICS]]

        except Exception as e:
            print(
                f"[WARNING] Failed reading time series: "
                f"group={group_name}, sub-{subj_id}, ses-{sess_id}, error={e}"
            )
            continue

        for phase, p_slice in PHASES.items():
            ts_cereb_p = ts_cereb[p_slice, :]
            ts_brain_p = ts_brain[p_slice, :]

            if ts_cereb_p.shape[0] != ts_brain_p.shape[0]:
                print(
                    f"[WARNING] Time length mismatch: "
                    f"group={group_name}, sub-{subj_id}, ses-{sess_id}, {phase}"
                )
                continue

            if ts_cereb_p.shape[0] < 10:
                continue

            try:
                fc_mat = calc_static_fc(ts_cereb_p, ts_brain_p)
            except Exception as e:
                print(
                    f"[WARNING] FC failed: "
                    f"group={group_name}, sub-{subj_id}, ses-{sess_id}, "
                    f"{phase}, error={e}"
                )
                continue

            all_data.append(
                {
                    "subj_id": subj_id,
                    "session_id": sess_id,
                    "Group": group_name,
                    "Session": session_name,
                    "Phase": phase,
                    "FC": fc_mat,
                }
            )

print(f"\nTotal valid FC entries: {len(all_data)}")


# ==============================================================================
# 6. Save subject-level availability
# ==============================================================================

summary_rows = [
    {
        "subj_id": d["subj_id"],
        "session_id": d["session_id"],
        "Group": d["Group"],
        "Session": d["Session"],
        "Phase": d["Phase"],
    }
    for d in all_data
]

df_summary = pd.DataFrame(summary_rows)

summary_path = OUTPUT_BASE / "Subject_Level_FC_Availability_ByGroup.xlsx"
df_summary.to_excel(summary_path, index=False)

print(f"Saved subject-level availability: {summary_path}")


# ==============================================================================
# 7. Paired t-tests: Follow-up vs Baseline by Group x Phase
# ==============================================================================

print(
    "\n--- Phase 3: Paired t-tests between Follow-up and Baseline by group and phase ---"
)

result_summary = []

for group_name in GROUP_ORDER:
    for phase in PHASES.keys():
        print("\n" + "=" * 80)
        print(f"Running paired t-test: group={group_name}, phase={phase}")
        print("=" * 80)

        res = run_paired_ttest_for_group_phase(
            all_data=all_data,
            group_name=group_name,
            phase=phase,
        )

        if res is not None:
            result_summary.append(res)

result_summary_pd = pd.DataFrame(result_summary)
result_summary_path = OUTPUT_BASE / "PairedT_ResultSummary_ByGroup_ByPhase.xlsx"
result_summary_pd.to_excel(result_summary_path, index=False)

print(f"\nSaved paired t-test summary: {result_summary_path}")


# ==============================================================================
# 8. Merge all long-format paired results
# ==============================================================================

print("\n--- Phase 4: Merging all long-format paired-test results ---")

all_long_tables = []

for group_name in GROUP_ORDER:
    group_folder = make_group_output_folder(group_name)

    for phase in PHASES.keys():
        long_path = (
            group_folder
            / f"PairedT_Followup_minus_Baseline_{group_name}_{phase}_Long.xlsx"
        )

        if long_path.exists():
            all_long_tables.append(pd.read_excel(long_path))

if all_long_tables:
    all_long_pd = pd.concat(all_long_tables, axis=0, ignore_index=True)
    all_long_path = (
        OUTPUT_BASE / "PairedT_Followup_minus_Baseline_AllGroups_AllPhases_Long.xlsx"
    )
    all_long_pd.to_excel(all_long_path, index=False)
    print(f"Saved merged long-format paired-test table: {all_long_path}")
else:
    print("[WARNING] No long-format paired-test tables found to merge.")


print(
    "\n[SUCCESS] Maintain / decrease longitudinal static FC paired-difference analysis complete."
)
print(f"Results saved in:\n{OUTPUT_BASE}")
