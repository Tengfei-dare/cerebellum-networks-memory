#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Remove confounds from BOLD images using Nilearn's clean_img,
apply detrending and z-score standardization, and save cleaned outputs.
"""

# %%

from pathlib import Path
from tqdm import tqdm

import numpy as np
import pandas as pd
from nilearn import image

from utils_data import check_cwd
from viz import pcolors

check_cwd()

# --------------------------------------------------
# User input
IMG_FOLDER_IN = Path("../DATA_prepro_DeepPrep/BOLD/")
clean_img_folder_out = Path("../DATA_prepro_BOLD_clean/")
log_file = "./afterPrep_1_confClean_run_log.txt"

# ------------------------------------------
# Load subject IDs and session IDs
SUBJ_IDS_FPATH = "../DATA_prepro_DeepPrep/DeepPrep_BOLD_files_info.xlsx"
subj_info_pd = pd.read_excel(SUBJ_IDS_FPATH)
print(
    f"{pcolors.OkPurple}Total subjects before exclusion{pcolors.EndC}: {len(subj_info_pd)}"
)

# ------------------------------------------
# Exclude subjects
subjects_list_exclude = "./afterPrep_check_log_merge.xlsx"
subj_exclude = pd.read_excel(subjects_list_exclude)

# Remove excluded subjects, matching on subj_id and session_id both
subj_info_pd = subj_info_pd.merge(
    subj_exclude[["subj_id", "session_id"]],
    on=["subj_id", "session_id"],
    how="outer",
    indicator=True,
)
subj_info_pd = subj_info_pd[subj_info_pd["_merge"] == "left_only"]
subj_info_pd = subj_info_pd.drop(columns=["_merge"])
print(
    f"{pcolors.OkPurple}Subjects after exclusion{pcolors.EndC}: {len(subj_info_pd)}"
)


# ----------------------------------------------------------------
# Confound regressors for nuisance regression:
#   24 head-motion parameters (6 basic + 6 derivatives + 12 quadratic)
#   + white matter (basic + derivative + quadratic)
#   + CSF (basic + derivative + quadratic)
#   + global signal (basic + derivative + quadratic)
CONFOUND_COLS = [
    # Head motion: 6 basic parameters
    "trans_x", "trans_y", "trans_z",
    "rot_x", "rot_y", "rot_z",
    # Head motion: 6 derivatives
    "trans_x_derivative1", "trans_y_derivative1", "trans_z_derivative1",
    "rot_x_derivative1", "rot_y_derivative1", "rot_z_derivative1",
    # Head motion: 12 quadratic terms
    "trans_x_power2", "trans_y_power2", "trans_z_power2",
    "rot_x_power2", "rot_y_power2", "rot_z_power2",
    "trans_x_derivative1_power2", "trans_y_derivative1_power2", "trans_z_derivative1_power2",
    "rot_x_derivative1_power2", "rot_y_derivative1_power2", "rot_z_derivative1_power2",
    # White matter: basic + derivative + quadratic
    "white_matter", "white_matter_derivative1",
    "white_matter_power2", "white_matter_derivative1_power2",
    # CSF: basic + derivative + quadratic
    "csf", "csf_derivative1",
    "csf_power2", "csf_derivative1_power2",
    # Global signal: basic + derivative + quadratic
    "global_signal", "global_signal_derivative1",
    "global_signal_power2", "global_signal_derivative1_power2",
]

# ----------------------------------------------------------------
# Load standard brain mask of MNI152NLin6Asym
mask_MNI152NLin6Asym_fpath = Path(
    "./atlas/tpl-MNI152NLin6Asym_res-02_desc-brain_mask.nii.gz"
)
mask_MNI152NLin6Asym = image.load_img(mask_MNI152NLin6Asym_fpath)


# %% ----------------------------------------------------------------
# Iterate over rows and get subject IDs and session IDs
for i_row, row in tqdm(enumerate(subj_info_pd.itertuples())):
    subj_id = row.subj_id
    session_id = row.session_id
    subj_folder = "sub-" + str(subj_id)
    print(
        f"[{i_row+1}/{subj_info_pd.shape[0]}] "
        f"Subject: {subj_id}, Session: {session_id}"
    )
    subj_folder_out = clean_img_folder_out / subj_folder
    subj_folder_out.mkdir(parents=True, exist_ok=True)

    # ----------------------------------------------------------------
    # Find image and confound files
    img_fname_pattern = f"{subj_folder}/ses-{session_id}/func/{subj_folder}_ses-{session_id}_task-EM_run-001_space-MNI152NLin6Asym_res-02_desc-preproc_bold.nii.gz"
    conf_fname_pattern = f"{subj_folder}/ses-{session_id}/func/{subj_folder}_ses-{session_id}_task-EM_run-001_desc-confounds_timeseries.tsv"

    img_fnames = list(IMG_FOLDER_IN.glob(img_fname_pattern))
    conf_fnames = list(IMG_FOLDER_IN.glob(conf_fname_pattern))

    if not img_fnames or not conf_fnames:
        print(f"No image or confound files found for subject {subj_id}.")
        with open(log_file, "a") as log:
            log.write(
                f"subject {subj_id}, session {session_id}, No image or confound files found.\n"
            )
        continue

    # ----------------------------------------------------------------
    cleaned_img_fname = (
        subj_folder_out
        / f"{Path(img_fnames[0].stem).stem}_ConfsCleaned_Detrended.nii.gz"
    )
    # check if cleaned image already exists
    if cleaned_img_fname.exists():
        continue

    # ----------------------------------------------------------------
    # Read image and select confound regressors
    try:
        bold_img = image.load_img(img_fnames[0])
        confounds_raw = pd.read_csv(conf_fnames[0], sep="\t", engine="python")

        # Select only the regressors matching the nuisance model
        confounds = confounds_raw[CONFOUND_COLS].copy()
        confounds = confounds.replace([np.inf, -np.inf], np.nan)

        # Alert if any selected regressor contains missing values
        if confounds.isna().any().any():
            na_cols = confounds.columns[confounds.isna().any()].tolist()
            print(
                f"{pcolors.WarnRed}=== WARNING: NaN found in confound columns: "
                f"{na_cols} for subject {subj_id}, session {session_id} ==={pcolors.EndC}"
            )
    except Exception as e:
        print(f"=== Error reading files, skip ===")
        with open(log_file, "a") as log:
            log.write(
                f"subject {subj_id}, session {session_id}, Error reading files: {e}\n"
            )
        continue

    # ----------------------------------------------------------------
    # check if image and confounds have the same number of time points
    if bold_img.shape[3] != confounds.shape[0]:
        print(
            f"=== Image and confounds have different number of time points, skip ===\n"
            f"BOLD {bold_img.shape[3]} vs CONF{confounds.shape[0]}"
        )
        with open(log_file, "a") as log:
            log.write(
                f"subject {subj_id}, session {session_id}, BOLD {bold_img.shape[3]} vs CONF{confounds.shape[0]}\n"
            )
        continue

    # ----------------------------------------------------------------
    # Remove confounds from the image
    bold_img_cleaned = image.clean_img(
        imgs=bold_img,
        confounds=confounds,
        detrend=True,
        standardize="zscore_sample",
        mask_img=mask_MNI152NLin6Asym,
    )

    # ----------------------------------------------------------------
    # Save the cleaned image
    bold_img_cleaned.to_filename(cleaned_img_fname)
