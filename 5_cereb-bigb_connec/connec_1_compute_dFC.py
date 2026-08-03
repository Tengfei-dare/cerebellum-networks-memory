# %%
"""
Compute dynamic functional connectivity (dFC) between cerebellar ICs and brain
atlas ROIs using sliding-window correlation (Ledoit-Wolf shrinkage).

For each subject/session:
1. Load cerebellar IC time series and brain atlas ROI time series.
2. Slice the WholeTask period.
3. Slide a window over time and compute the cereb-to-brain correlation submatrix.
4. Save the per-window connectivity stack as a .npy file.
"""

from pathlib import Path
import os

from tqdm import tqdm
import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns
from nilearn.connectome import ConnectivityMeasure

# --------------------------------------------------
# Working directory: if running from code_py/xxxx/here, move up to code_py/here
if Path.cwd().parent.name == "code_py":
    os.chdir(Path.cwd().parent)

# --------------------------------------------------
# Plot style
sns.set_style("whitegrid")
sns.set_palette("deep")
plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["axes.labelsize"] = 12
plt.rcParams["axes.titlesize"] = 14

# --------------------------------------------------
# 1. Configuration and input data
# --------------------------------------------------
IMG_FOLDER_IN_cereb = Path(
    "../DATA_time_series_DictLearn_comp50_spars55_fitted_Cerebellum_statMap_epoch50_batch20_seed42/"
)

brain_atlas_name = "schaefer_2018_400Parcels_17Networks"
smoothed_suffix = ""  # smoothing suffix such as "_fwhm4"; empty means no smoothing

IMG_FOLDER_IN_brain = Path(f"../DATA_time_series_{brain_atlas_name}/")
atlas_label_fpath = (
    IMG_FOLDER_IN_brain / "ROIs_plot" / f"{brain_atlas_name}_atlas_labels.txt"
)
atlas_label = pd.read_csv(atlas_label_fpath, sep="\t", header=None)
atlas_label.columns = ["name"]
print(f"Atlas labels loaded from {atlas_label_fpath}")
print(atlas_label.head(20))
# Remove Background label if present
if atlas_label.iloc[0]["name"].lower() == "background":
    atlas_label = atlas_label.iloc[1:].reset_index(drop=True)

subjects_list_source = (
    "../psydata_batteries/"
    "final_subj_EM_all_1212_complete_info_update20251016_merged_preproc_paired_py_Old50_dataNum914.xlsx"
)
subj_info_pd = pd.read_excel(subjects_list_source)

# Sliding-window parameters
window_size = 12  # window width (number of TRs)
step_size = 1  # window step (number of TRs)

IMG_FOLDER_OUT_cereb = Path(
    f"../DATA_cereb_bigbrain_dyn_connec_{IMG_FOLDER_IN_cereb.name.split('time_series_')[-1]}/"
)
connec_key_method = "corr_LedoitWolf"
IMG_FOLDER_OUT_dyn_connec = (
    IMG_FOLDER_OUT_cereb
    / f"{brain_atlas_name}_{connec_key_method}_win{window_size}_step{step_size}"
)
IMG_FOLDER_OUT_dyn_connec.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. Connectivity algorithm
# --------------------------------------------------
def integrated_corr_nilearn(cereb_ts, brain_ts, if_full=False):
    """
    Compute a correlation matrix using nilearn's ConnectivityMeasure
    (Ledoit-Wolf shrinkage, correlation kind). Returns the correlation
    matrix only (no significance testing).

    - if if_full is True, return the full correlation matrix including both
      cerebellar and brain regions, shape (n_c + n_b, n_c + n_b), where n_c is
      the number of cerebellar features and n_b is the number of brain features.
    - if if_full is False, return only the cereb-to-brain correlation submatrix,
      shape (n_c, n_b).

    Default is False.
    """
    cereb_ts = np.asarray(cereb_ts, dtype=float)
    brain_ts = np.asarray(brain_ts, dtype=float)
    if cereb_ts.ndim != 2 or brain_ts.ndim != 2:
        raise ValueError("Both inputs must be 2D arrays (time x features).")
    if cereb_ts.shape[0] != brain_ts.shape[0]:
        raise ValueError("Both inputs must have the same number of time points (rows).")
    n_time = cereb_ts.shape[0]
    n_c = cereb_ts.shape[1]
    n_b = brain_ts.shape[1]
    if n_time < 4:
        return np.full((n_c, n_b), np.nan)
    X = np.hstack([cereb_ts, brain_ts])  # shape (n_time, n_c + n_b)
    conn_measure = ConnectivityMeasure(kind="correlation")
    corr_full = conn_measure.fit_transform([X])[0]
    if if_full:
        return corr_full
    else:
        return corr_full[:n_c, -n_b:]


# --------------------------------------------------
# 3. Group connectivity visualization helper
# --------------------------------------------------
def visualize_group_connectivity(
    matrix,
    connec_method_key,
    folder_out,
    fname_out,
    x_tick_labels=None,
    y_tick_labels=None,
    x_axis_name="Features",
    y_axis_name="Features",
    x_tick_labelname="IC",
    y_tick_labelname="IC",
    if_show=False,
):
    """
    Visualize a group connectivity matrix and save it as an image file.

    Args:
        matrix: 2D connectivity matrix.
        connec_method_key: label used in the plot title.
        folder_out: output folder.
        fname_out: output file name.
        x_tick_labels / y_tick_labels: None, a list of labels, or a callable
            producing a label per index.
        x_axis_name / y_axis_name: axis titles.
    Returns:
        None
    """

    maxabsval = max(abs(np.nanmin(matrix)), abs(np.nanmax(matrix)))

    if y_tick_labels is None:
        y_tick_labels = [f"{y_tick_labelname}_{i + 1}" for i in range(matrix.shape[0])]
    if x_tick_labels is None:
        x_tick_labels = [f"{x_tick_labelname}_{i + 1}" for i in range(matrix.shape[1])]

    ax = sns.heatmap(matrix, vmax=maxabsval, vmin=-maxabsval, cmap="coolwarm", center=0)

    # X-axis tick labels
    n_cols = matrix.shape[1]
    if x_tick_labels is None:
        # Default: show labels at regular intervals
        every_n = max(1, n_cols // 10)  # roughly one label per 10 columns
        ax.set_xticks(range(0, n_cols, every_n))
        ax.set_xticklabels(range(0, n_cols, every_n), rotation=0)
    elif callable(x_tick_labels):
        # Generate labels via callable
        labels = [x_tick_labels(i) for i in range(n_cols)]
        every_n = max(1, n_cols // 10)
        ax.set_xticks(range(0, n_cols, every_n))
        ax.set_xticklabels(
            [labels[i] for i in range(0, n_cols, every_n)], rotation=45, ha="right"
        )
    else:
        # Manual label list
        every_n = max(1, n_cols // min(10, len(x_tick_labels)))
        ax.set_xticks(range(0, n_cols, every_n))
        ax.set_xticklabels(x_tick_labels[::every_n], rotation=45, ha="right")

    # Y-axis tick labels
    n_rows = matrix.shape[0]
    if y_tick_labels is None:
        # Default: show labels at regular intervals
        every_n = max(1, n_rows // 10)  # roughly one label per 10 rows
        ax.set_yticks(range(0, n_rows, every_n))
        ax.set_yticklabels(range(0, n_rows, every_n), rotation=0)
    elif callable(y_tick_labels):
        # Generate labels via callable
        labels = [y_tick_labels(i) for i in range(n_rows)]
        every_n = max(1, n_rows // 10)
        ax.set_yticks(range(0, n_rows, every_n))
        ax.set_yticklabels([labels[i] for i in range(0, n_rows, every_n)], rotation=0)
    else:
        # Manual label list
        every_n = max(1, n_rows // min(10, len(y_tick_labels)))
        ax.set_yticks(range(0, n_rows, every_n))
        ax.set_yticklabels(y_tick_labels[::every_n], rotation=0)

    plt.xlabel(x_axis_name)
    plt.ylabel(y_axis_name)
    ax.set_title(f"Functional Connectivity Matrix: {connec_method_key}", fontsize=16)
    plt.tight_layout()

    plt.savefig(folder_out / fname_out)
    plt.close()


# --------------------------------------------------
# 4. Compute the per-subject dynamic connectivity
# --------------------------------------------------
user_choice_condition = "WholeTask"

# Time-point slice for the WholeTask period
wholetask_slice = slice(7 - 1, 7 - 1 + 294, 1)
name_connec_matrix = "ICs"

# Only save the cereb-to-brain submatrix (n_c, n_b)
if_full = False
if if_full:
    fname_suffix = "_FullDim"
else:
    fname_suffix = ""

# Iterate over subjects/sessions
for i_row, row in tqdm(enumerate(subj_info_pd.itertuples())):
    subj_id = row.subj_id
    session_id = row.session_id
    subj_folder = "sub-" + str(subj_id)

    # Output folder for this subject
    ic_connec_folder_out_subj = IMG_FOLDER_OUT_dyn_connec / subj_folder
    ic_connec_folder_out_subj.mkdir(parents=True, exist_ok=True)

    # Skip if the output file already exists
    result_fname_out = Path(
        ic_connec_folder_out_subj
        / f"sub-{subj_id}_ses-{session_id}_{name_connec_matrix}_dyn_conn{fname_suffix}_{user_choice_condition}_win{window_size}_step{step_size}.npy"
    )
    if result_fname_out.exists():
        continue

    # ------------------------------------------------
    # Load cerebellar time series
    cereb_ts_pattern = f"{subj_folder}/{subj_folder}_ses-{session_id}.csv"
    cereb_ts_files = list(IMG_FOLDER_IN_cereb.glob(cereb_ts_pattern))
    if not cereb_ts_files:
        print(f"No time series for {subj_folder}, skip.")
        continue
    cereb_ts = pd.read_csv(cereb_ts_files[0]).to_numpy()
    cereb_ts = cereb_ts[wholetask_slice, :]  # WholeTask period

    # ------------------------------------------------
    # Load brain atlas time series
    bigb_ts_pattern = f"{subj_folder}/{subj_folder}_ses-{session_id}_task-EM_run-001_space-MNI152NLin6Asym_res-02_desc-preproc_bold_ConfsCleaned_Detrended{smoothed_suffix}_time_series_{brain_atlas_name}.csv"
    bigb_ts_fnames = list(IMG_FOLDER_IN_brain.glob(bigb_ts_pattern))
    if not bigb_ts_fnames:
        print(
            f"No brain atlas time series found for {subj_folder}, session {session_id}. Skipping..."
            f"\n{bigb_ts_pattern}"
        )
        continue
    bigb_ts = pd.read_csv(bigb_ts_fnames[0]).to_numpy()
    bigb_ts = bigb_ts[wholetask_slice, :]  # WholeTask period

    # ------------------------------------------------
    # Check that lengths match
    if cereb_ts.shape[0] != bigb_ts.shape[0]:
        print(f"Time series length mismatch for {subj_folder}. Skipping...")
        continue

    # ------------------------------------------------
    # Prepare dynamic connectivity settings
    n_time = cereb_ts.shape[0]
    n_cluster_cereb = cereb_ts.shape[1]
    n_cluster_bigb = bigb_ts.shape[1]

    n_windows = (n_time - window_size) // step_size + 1
    if if_full:
        dyn_conn = np.zeros(
            (
                n_windows,
                n_cluster_cereb + n_cluster_bigb,
                n_cluster_cereb + n_cluster_bigb,
            )
        )
    else:
        dyn_conn = np.zeros((n_windows, n_cluster_cereb, n_cluster_bigb))

    # ------------------------------------------------
    # Compute the connectivity matrix per sliding window
    for i in range(n_windows):
        start = i * step_size
        end = start + window_size
        if end > n_time:
            break
        cereb_ts_temp = cereb_ts[start:end, :]
        bigb_ts_temp = bigb_ts[start:end, :]
        conn_matrix = integrated_corr_nilearn(
            cereb_ts_temp, bigb_ts_temp, if_full=if_full
        )
        dyn_conn[i] = conn_matrix

    # Save result
    np.save(result_fname_out, dyn_conn)

print("Done.")

