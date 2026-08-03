# %%
"""
Remove covariate effects from dynamic functional connectivity (dFC).

For each target cerebellar IC:
1. Load the per-subject dFC stacks and extract the IC-to-brain connections.
2. Merge subject covariates (Gender, Age, EDUTotal) and drop subjects with NaNs.
3. Regress out the covariates per TR / connection via OLS, keeping the residuals.
4. Standardize the residuals per subject (StandardScaler).
5. Save raw, covariate-removed, and standardized arrays plus covariate info.
"""

from pathlib import Path
import os

from tqdm import tqdm
import pandas as pd
import numpy as np
import statsmodels.api as sm
from sklearn.preprocessing import StandardScaler

import matplotlib.pyplot as plt
import seaborn as sns

# --------------------------------------------------
# Working directory: if running from code_py/xxxx/here, move up to code_py/here
if Path.cwd().parent.name == "code_py":
    os.chdir(Path.cwd().parent)

# Plot style
sns.set_style("whitegrid")
sns.set_palette("deep")
plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["axes.labelsize"] = 12
plt.rcParams["axes.titlesize"] = 14

# --------------------------------------------------
# 1. Configuration and input data
# --------------------------------------------------
subjects_list_source = (
    "../psydata_batteries/"
    "final_subj_EM_all_1212_complete_info_update20251016_merged_preproc_paired_py_Old50_dataNum914.xlsx"
)
subj_info_pd = pd.read_excel(subjects_list_source)

IMG_FOLDER_IN_cereb = Path(
    "../DATA_cereb_bigbrain_dyn_connec_DictLearn_comp50_spars55_fitted_Cerebellum_statMap_epoch50_batch20_seed42/"
)

brain_atlas_name = "schaefer_2018_400Parcels_17Networks"

IMG_FOLDER_IN_brain = Path(f"../DATA_time_series_{brain_atlas_name}/")
atlas_label_fpath = (
    IMG_FOLDER_IN_brain / "ROIs_plot" / f"{brain_atlas_name}_atlas_labels.txt"
)
atlas_label = pd.read_csv(atlas_label_fpath, sep="\t", header=None)
atlas_label.columns = ["name"]
print(f"Atlas labels loaded from {atlas_label_fpath}")
print(atlas_label.head(20))

window_size = 12  # window width (number of TRs)
step_size = 1  # window step (number of TRs)

IMG_FOLDER_IN_dyn_connec = (
    IMG_FOLDER_IN_cereb
    / f"{brain_atlas_name}_corr_LedoitWolf_win{window_size}_step{step_size}"
)

name_connec_matrix = "ICs"
user_choice_condition = "WholeTask"

# Only the cereb-to-brain submatrix (n_c, n_b) was saved upstream
if_full = False
_full_str = "_FullDim" if if_full else ""

n_c = 50  # number of cerebellar ICs
n_b = 400  # number of brain ROIs

# Target cerebellar ICs (1-based)
cereb_ic_targets = [26, 37, 15]

covar_list = ["Gender", "Age", "EDUTotal"]
merge_on = ["subj_id", "session_id"]


# --------------------------------------------------
# 2. Covariate regression helper
# --------------------------------------------------
def remove_covariate_effect(
    all_dyn_conn_cereb_bigb,
    subj_merge_on_df,
    covar_list,
    i_cereb_input,
    brain_atlas_name,
    output_dir,
):
    """
    Regress out covariates from dynamic connectivity, keeping residuals as the
    cleaned data.

    Args:
        all_dyn_conn_cereb_bigb: array of shape (n_subj, n_times, n_connec).
        subj_merge_on_df: DataFrame of shape (n_subj, n_features).
        covar_list: list of covariate column names.
        i_cereb_input: cerebellar IC label (1-based).
        brain_atlas_name: brain atlas name.
        output_dir: output folder.

    Returns:
        residuals_array: residual array with the same shape as the input.
    """
    Path(output_dir).mkdir(exist_ok=True)

    n_subj, n_times, n_connec = all_dyn_conn_cereb_bigb.shape

    residuals_array = np.zeros_like(all_dyn_conn_cereb_bigb)

    # Extract covariate data
    X_covariates = subj_merge_on_df[covar_list].copy()

    # Ensure covariates are numeric (encode categorical columns)
    for col in X_covariates.columns:
        if X_covariates[col].dtype == "object":
            X_covariates[col] = pd.factorize(X_covariates[col])[0]

    # Add intercept
    X_covariates = sm.add_constant(X_covariates)

    # Iterate over each time point and connection
    for t in range(n_times):
        for c in range(n_connec):
            # Dependent variable: connectivity value at this time point / connection
            Y = all_dyn_conn_cereb_bigb[:, t, c]

            # Fit covariate effects with OLS
            model = sm.OLS(Y, X_covariates)
            results = model.fit()

            # Residuals (observed - predicted)
            residuals = Y - results.predict(X_covariates)
            residuals_array[:, t, c] = residuals

    # Save residual array
    output_file_npy = (
        Path(output_dir)
        / f"SubjNum{n_subj}_dyn_connec_cerebIC{i_cereb_input}_RemoveCovar.npy"
    )
    np.save(output_file_npy, residuals_array)

    # Save covariate info
    output_file_xlsx = Path(output_dir) / f"SubjNum{n_subj}_Covar.xlsx"
    subj_merge_on_df.to_excel(output_file_xlsx, index=False)

    print(f"Residual data saved to: {output_file_npy}")
    print(f"Covariate info saved to: {output_file_xlsx}")

    return residuals_array


# --------------------------------------------------
# 3. Main loop over cerebellar ICs
# --------------------------------------------------
for i_cereb_input in cereb_ic_targets:
    print(f"\nSelected cereb IC index: {i_cereb_input}")
    i_cereb = int(i_cereb_input) - 1

    # ------------------------------------------------
    # Load per-subject dFC and extract the IC-to-brain connections
    all_dyn_conn_cereb_bigb = []
    all_subj_ids = []
    all_subj_sessions = []

    for i_row, row in tqdm(subj_info_pd.iterrows(), total=len(subj_info_pd)):
        subj_id = row.subj_id
        session_id = row.session_id
        subj_folder = f"sub-{subj_id}"

        dyn_conn_file = (
            IMG_FOLDER_IN_dyn_connec
            / subj_folder
            / f"sub-{subj_id}_ses-{session_id}_{name_connec_matrix}_dyn_conn{_full_str}_{user_choice_condition}_win{window_size}_step{step_size}.npy"
        )
        if not dyn_conn_file.exists():
            print(f"No dynamic connectivity for {subj_folder}, ses-{session_id}, skip.")
            print(dyn_conn_file)
            continue
        dyn_conn = np.load(dyn_conn_file)

        # If the full matrix was saved, extract the cereb-to-brain submatrix
        if if_full:
            for i in range(dyn_conn.shape[0]):
                np.fill_diagonal(dyn_conn[i], 0)
            dyn_conn = dyn_conn[:, :n_c, -n_b:]

        # Extract the target IC connections, shape (n_windows, n_b)
        dyn_conn = dyn_conn[:, i_cereb, :]
        all_dyn_conn_cereb_bigb.append(dyn_conn)
        all_subj_ids.append(subj_id)
        all_subj_sessions.append(session_id)

    # Stack to shape (n_subjects, n_windows, n_connections)
    all_dyn_conn_cereb_bigb = np.array(all_dyn_conn_cereb_bigb)
    all_subj_ids = np.array(all_subj_ids)
    all_subj_sessions = np.array(all_subj_sessions)
    print(f"Shape of all dynamic connectivity: {all_dyn_conn_cereb_bigb.shape}")
    print(f"Shape of all subject IDs: {all_subj_ids.shape}")
    print(f"Shape of all session IDs: {all_subj_sessions.shape}")

    # Save raw array
    n_subj_raw = all_dyn_conn_cereb_bigb.shape[0]
    output_file_npy = (
        Path(IMG_FOLDER_IN_dyn_connec)
        / f"SubjNum{n_subj_raw}_dyn_connec_cerebIC{i_cereb_input}_raw.npy"
    )
    np.save(output_file_npy, all_dyn_conn_cereb_bigb)

    # Save subject info
    subj_merge_on_df = pd.DataFrame(
        {
            "subj_id": all_subj_ids,
            "session_id": all_subj_sessions,
        }
    )
    n_subj_raw = subj_merge_on_df.shape[0]
    output_file_excel = (
        Path(IMG_FOLDER_IN_dyn_connec)
        / f"SubjNum{n_subj_raw}_dyn_connec_cerebIC{i_cereb_input}_raw_info.xlsx"
    )
    subj_merge_on_df.to_excel(output_file_excel, index=False)

    # ------------------------------------------------
    # Merge covariates and drop subjects with NaNs
    # Drop duplicated merge_on entries, keep first
    if subj_info_pd.duplicated(subset=merge_on).any():
        print("Warning: subj_info_pd has duplicated entries for merge_on columns.")
        print(subj_info_pd[subj_info_pd.duplicated(subset=merge_on, keep=False)])
        subj_info_pd = subj_info_pd.drop_duplicates(subset=merge_on, keep="first")
        print(f"After dropping duplicates, subj_info_pd shape: {subj_info_pd.shape}")

    subj_merge_on_df = pd.merge(
        subj_merge_on_df,
        subj_info_pd[covar_list + merge_on],
        on=merge_on,
        how="left",
    )
    print(f"Covariates data shape: {subj_merge_on_df.shape}")

    # Remove subjects with NaN covariates
    nan_indices = subj_merge_on_df[covar_list].isna().any(axis=1)
    if nan_indices.any():
        print(f"Found NaN values, removing {nan_indices.sum()} subjects.")
        all_dyn_conn_cereb_bigb = all_dyn_conn_cereb_bigb[~nan_indices.values, :, :]
        subj_merge_on_df = subj_merge_on_df[~nan_indices.values].reset_index(drop=True)
        print(f"New shape of connectivity matrices: {all_dyn_conn_cereb_bigb.shape}")
        print(f"New shape of covariates dataframe: {subj_merge_on_df.shape}")

    # Encode Gender as numeric: 1 -> 1, 2 -> -1
    subj_merge_on_df["Gender"] = subj_merge_on_df["Gender"].map({1: 1, 2: -1})

    # ------------------------------------------------
    # Regress out covariates per TR / connection
    residuals_array = remove_covariate_effect(
        all_dyn_conn_cereb_bigb,
        subj_merge_on_df,
        covar_list,
        i_cereb_input,
        brain_atlas_name,
        output_dir=IMG_FOLDER_IN_dyn_connec,
    )

    # ------------------------------------------------
    # Standardize residuals per subject
    n_subj, n_times, n_connec = residuals_array.shape
    dyn_conn_cereb_bigb_scaled_tmp = []
    for subj_idx in range(n_subj):
        data_to_scale = residuals_array[subj_idx]  # shape (n_windows, n_connections)
        scaler = StandardScaler()
        data_scaled = scaler.fit_transform(data_to_scale)
        dyn_conn_cereb_bigb_scaled_tmp.append(data_scaled)
    dyn_conn_cereb_bigb_scaled = np.array(dyn_conn_cereb_bigb_scaled_tmp)

    # Save standardized data
    output_file_npy_scaled = (
        Path(IMG_FOLDER_IN_dyn_connec)
        / f"SubjNum{n_subj}_dyn_connec_cerebIC{i_cereb_input}_RemoveCovar_Standardized.npy"
    )
    np.save(output_file_npy_scaled, dyn_conn_cereb_bigb_scaled)

print("\nDone.")

