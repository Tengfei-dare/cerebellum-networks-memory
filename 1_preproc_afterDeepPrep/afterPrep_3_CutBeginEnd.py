#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Read cleaned data after preprocessing.
Cut the beginning of the time series to remove non-steady state.
Cut the end of the time series to remove the trailing instruction period.
"""

# %%
from pathlib import Path
from tqdm import tqdm

import pandas as pd
from nilearn import image
from utils_data import check_cwd
from viz import pcolors

check_cwd()

# --------------------------------------------------
# User settings
IMG_FOLDER_IN = Path("../DATA_prepro_BOLD_clean/")

cut_begin_TRs = 6  # how many TRs to cut at begin of time series
cut_end_TRs = 3  # how many TRs to cut at end of time series

# --------------------------------------------------
# Load subject IDs
SUBJ_IDS_FPATH = "../DATA_prepro_DeepPrep/DeepPrep_BOLD_files_info.xlsx"
subj_info_pd = pd.read_excel(SUBJ_IDS_FPATH)
print(f"{pcolors.OkBlue}Total subjects {pcolors.EndC}: {len(subj_info_pd)}")

# ---------------------------------------------------
# exclude subjects list
subjects_list_exclude = f"./afterPrep_check_log_merge.xlsx"
subj_exclude = pd.read_excel(subjects_list_exclude)

# remove excluded subjects from subjects_df_all, need subj_id and session_id both match
subj_info_pd = subj_info_pd.merge(
    subj_exclude[["subj_id", "session_id"]],
    on=["subj_id", "session_id"],
    how="outer",
    indicator=True,
)
subj_info_pd = subj_info_pd[subj_info_pd["_merge"] == "left_only"]
subj_info_pd = subj_info_pd.drop(columns=["_merge"])
print(f"{pcolors.OkBlue}Subjects after exclusion{pcolors.EndC}: {len(subj_info_pd)}")

# %%
# --------------------------------------------------
# Iterate over rows and get subject IDs and session IDs
for i_row, row in tqdm(enumerate(subj_info_pd.itertuples())):
    subj_id = row.subj_id
    session_id = row.session_id
    subj_folder = "sub-" + str(subj_id)
    print(
        f"[{i_row+1}/{subj_info_pd.shape[0]}] "
        f"Subject: {subj_id}, Session: {session_id}"
    )

    # Find image
    img_fname_pattern = f"{subj_folder}/{subj_folder}_ses-{session_id}_task-EM_run-001_space-MNI152NLin6Asym_res-02_desc-preproc_bold_ConfsCleaned_Detrended.nii.gz"
    img_fnames = list(IMG_FOLDER_IN.glob(img_fname_pattern))

    # read image
    if len(img_fnames) != 1:
        print(
            f"{pcolors.WarnRed}Image file number: {len(img_fnames)} for {subj_id}, {session_id}{pcolors.EndC}"
        )
        continue
    img_fname = img_fnames[0]

    # Check if output file already exists
    out_img_fname = img_fname.parent / img_fname.name.replace(
        "_desc-preproc_bold_ConfsCleaned_Detrended.nii.gz",
        f"_desc-preproc_bold_ConfsCleaned_Detrended_CutBegin{cut_begin_TRs}End{cut_end_TRs}.nii.gz",
    )
    if out_img_fname.exists():
        try:
            out_img = image.load_img(out_img_fname)
            print(
                f"Output file already exists: {out_img_fname}, shape {out_img.shape}, skipping..."
            )
            continue
        except Exception as e:
            print(
                f"{pcolors.WarnRed}Error loading output file, recomputing: "
                f"{out_img_fname}, {e}{pcolors.EndC}"
            )

    # Load image
    img = image.load_img(img_fname)

    # Cut begin and end TRs
    img_cut = image.index_img(img, slice(cut_begin_TRs, img.shape[-1] - cut_end_TRs))

    # Save cut image
    img_cut.to_filename(out_img_fname)

print("All done!")
print(f"New shape: {img_cut.shape}")
