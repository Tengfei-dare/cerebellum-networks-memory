#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Count the number of voxels with values above threshold
within a user-selected cerebellum mask.
Return a table of subject ID / session ID and voxel counts,
merged with subject info from an Excel file.
"""

import os
from pathlib import Path
from tqdm import tqdm
import pandas as pd
import numpy as np
from nilearn import image

from utils_data import check_cwd
from viz import pcolors

check_cwd()

# --------------------------------------------------
# Load cerebellum mask for voxel counting
mask_source = "./atlas/tpl-MNI152NLin6AsymC_desc-cereb_mask_resampled.nii.gz"
mask_endfix = Path(mask_source).stem.replace(".nii", "")
mask_img = image.load_img(mask_source)

mask_data = mask_img.get_fdata()
n_voxels_in_mask = np.sum(mask_data != 0)
print(f"{pcolors.OkGreen}Number of voxels in mask{pcolors.EndC}: {n_voxels_in_mask}")

# --------------------------------------------------
# Load subject list
subjects_list_source = "../DATA_prepro_DeepPrep/DeepPrep_BOLD_files_info.xlsx"
out_endfix = Path(subjects_list_source).stem
subjects_df_all = pd.read_excel(subjects_list_source)
print(
    f"{pcolors.OkPurple}Total subjects from source{pcolors.EndC}: {len(subjects_df_all)}"
)


# %% ----------------------------------------------------------
# subject list source

# Set input and output folders
imgs_folder_in = Path("../DATA_prepro_DeepPrep/BOLD/")
imgs_folder_out = Path(
    f"../DATA_prepro_DeepPrep_check/results_voxelCount_byMask_{mask_endfix}/"
)
imgs_folder_out.mkdir(parents=True, exist_ok=True)
print(f"{pcolors.OkPurple}Input folder{pcolors.EndC}: {imgs_folder_in}")
print(f"{pcolors.OkPurple}Output folder{pcolors.EndC}: {imgs_folder_out}")

# --------------------------------------------------
img_paths = []
img_subj_ids = []
img_session_ids = []
# read imgs for all subjects
for _, subj_row in tqdm(subjects_df_all.iterrows()):
    subj_id = subj_row["subj_id"]
    subj_foldername = f"sub-{subj_row['subj_id']}"
    subj_session_id = subj_row["session_id"]
    directory = Path(imgs_folder_in + f"{subj_foldername}/")
    img_con = list(
        directory.glob(
            f"**/{subj_foldername}_ses-{subj_session_id}_task-EM_run-001_space-MNI152NLin6Asym_res-02_boldref.nii.gz"
        )
    )
    if len(img_con) != 1:
        print(
            f"{pcolors.WarnRed}Warning: sub-{subj_id}, session {subj_session_id}{pcolors.EndC}"
            f" has {len(img_con)} matching images, skipping..."
        )
        continue
    img_paths.append(img_con[0])
    img_subj_ids.append(subj_id)  # keep track of subject IDs
    img_session_ids.append(subj_session_id)  # keep track of session IDs

# check number of imgs
n_samples_img_paths = len(img_paths)
print(f"{pcolors.OkGreen}Total Images number{pcolors.EndC}: {n_samples_img_paths}")

# check first 3 images
print(f"{pcolors.OkGreen}First 3 images{pcolors.EndC}: ")
print(*img_paths[:3], sep="\n")

# -------------------------------------------
# read imgs
print(f"{pcolors.OkGreen}Reading images...{pcolors.EndC}")
bold_ref_preproc_imgs = []
for img, subj_id, session_id in tqdm(zip(img_paths, img_subj_ids, img_session_ids)):
    try:
        img_tmp = image.load_img(img)
        # remove last dimension if 4D
        if len(img_tmp.shape) == 4:
            img_tmp = image.index_img(img_tmp, 0)
        bold_ref_preproc_imgs.append(img_tmp)
    except Exception as e:
        print(f"{pcolors.WarnRed}Error loading image {img}{pcolors.EndC}: {e}")
        # delete the image file that causes error
        os.remove(img)
        # remove the corresponding path from img_paths
        img_paths.remove(img)
        # remove the corresponding subject ID from img_subj_ids
        img_subj_ids.remove(subj_id)
        # remove the corresponding session ID from img_session_ids
        img_session_ids.remove(session_id)
        # decrease the count of samples
        n_samples_img_paths -= 1
        continue

# check number of imgs after loading
assert (
    len(bold_ref_preproc_imgs) == n_samples_img_paths
), "Number of loaded images does not match number of image paths"
n_samples = n_samples_img_paths

# -------------------------------------------
# apply mask and count voxels
print(f"{pcolors.OkGreen}Applying mask and counting voxels...{pcolors.EndC}")
voxel_counts = []
warns_90 = []
warns_80 = []
for img, img_path, subj_id, session_id in tqdm(
    zip(bold_ref_preproc_imgs, img_paths, img_subj_ids, img_session_ids)
):
    # apply mask
    masked_img = image.math_img("img1 * img2", img1=img, img2=mask_img)
    data = masked_img.get_fdata()

    # count voxels
    voxel_count = np.sum(data > 0.1)
    voxel_counts.append(voxel_count)

    # if voxel_count < mask voxel number * 0.9 set warn=1
    warn_90 = 1 if voxel_count < n_voxels_in_mask * 0.9 else 0
    warn_80 = 1 if voxel_count < n_voxels_in_mask * 0.8 else 0
    warns_90.append(warn_90)
    warns_80.append(warn_80)

# -------------------------------------------
# create dataframe and save results
results_df = pd.DataFrame(
    {
        "subj_id": img_subj_ids,
        "session_id": img_session_ids,
        "voxel_count": voxel_counts,
        "warn_90": warns_90,
        "warn_80": warns_80,
    }
)
# merge with subjects_df_all to get full subject info
results_df = results_df.merge(subjects_df_all, on=["subj_id", "session_id"], how="left")

# save results to Excel
results_df.to_excel(
    f"{imgs_folder_out}/voxelCount_{out_endfix}.xlsx",
    index=False,
)
