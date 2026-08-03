#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# %%

"""
extract time series from fMRI data based on selected brain atlas
"""

from pathlib import Path
from tqdm import tqdm

import pandas as pd
import numpy as np
from nilearn import image, datasets, maskers, plotting

from utils_data import check_cwd
from viz import pcolors

check_cwd()

# ---------------------------------------------------
# user inputs
IMG_FOLDER_IN = Path("../DATA_prepro_BOLD_clean/")

# subjects list to include
subjects_list_source = "../psydata_batteries/final_subj_EM_all_1212_complete_info_update20251016_merged_preproc_paired_py_Old50_dataNum1126.xlsx"
subj_info_pd = pd.read_excel(subjects_list_source)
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

# ---------------------------------------------------
atlas_name = "schaefer_2018_400Parcels_17Networks"
schaefer_atlas = datasets.fetch_atlas_schaefer_2018(n_rois=400, yeo_networks=7)
atlas_img = image.load_img(schaefer_atlas.maps)
atlas_label = schaefer_atlas.labels

# outputs settings
time_series_folder_out = Path(f"../DATA_time_series_{atlas_name}/")
roi_plots_folder_out = time_series_folder_out / "ROIs_plot"
roi_plots_folder_out.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------
print(f"Using atlas: {atlas_name}")
print(f"Atlas image shape: {atlas_img.shape}")
print(f"Atlas contains {len(atlas_label)} regions.")

# ---------------------------------------------------
# Save the atlas labels
atlas_labels_out_path = roi_plots_folder_out / f"{atlas_name}_atlas_labels.txt"
if not atlas_labels_out_path.exists():
    with open(atlas_labels_out_path, "w") as f:
        for label in atlas_label:
            f.write(f"{label}\n")

# remove "background" from atlas_label if exists
if "Background" in atlas_label:
    atlas_label.remove("Background")

print(f"Atlas labels' names path: {atlas_labels_out_path}")

# ---------------------------------------------------
# Plotting the atlas Labels and ROIs
# ---------------------------------------------------

roi_plots_out_path = roi_plots_folder_out / f"{atlas_name}_atlas_labels.png"
if not roi_plots_out_path.exists():
    print(f"Plotting atlas ROIs to {roi_plots_out_path}...")
    plotting.plot_roi(
        atlas_img,
        title=f"{atlas_name} Atlas",
        display_mode="ortho",
        cut_coords=(0, 0, 0),
        draw_cross=False,
        colorbar=True,
        output_file=roi_plots_out_path,
    )

# ---------------------------------------------------
# Plot glass map for each label in the atlas
# ---------------------------------------------------

if not (
    roi_plots_folder_out
    / f"{atlas_name}_label_{len(atlas_label)}_{atlas_label[-1]}.png"
).exists():
    print(
        f"Plotting glass brain for each label in the atlas to {roi_plots_folder_out}..."
    )
    for i, label in enumerate(atlas_label):
        # Create a mask for the current label
        label_mask = image.math_img(
            f"img == {i + 1}", img=atlas_img
        )  # labels are 1-indexed in NIfTI files

        # Plot the glass brain for the current label
        plotting.plot_glass_brain(
            label_mask,
            title=f"{atlas_name} - {label}",
            display_mode="ortho",
            colorbar=True,
            output_file=roi_plots_folder_out
            / f"{atlas_name}_label_{i + 1}_{label}.png",
        )

# ---------------------------------------------------
# Load subject IDs and get full functional filenames
# ---------------------------------------------------

func_filenames = []
subj_folders = []
session_ids = []
print("Collecting functional image filenames...")
# itterate over rows and get subject IDs and Session IDs
for i_row, row in tqdm(enumerate(subj_info_pd.itertuples())):
    subj_id = row.subj_id
    session_id = row.session_id
    subj_folder = "sub-" + str(subj_id)

    # Find image
    img_fname_pattern = f"{subj_folder}/{subj_folder}_ses-{session_id}_task-EM_run-001_space-MNI152NLin6Asym_res-02_desc-preproc_bold_ConfsCleaned_Detrended.nii.gz"
    img_fnames = list(IMG_FOLDER_IN.glob(img_fname_pattern))

    if not img_fnames:
        continue
    func_filenames.append(img_fnames[0])
    subj_folders.append(subj_folder)
    session_ids.append(session_id)

# check number of images
print(f"Number of functional images: {len(func_filenames)}")


# %% ---------------------------------------------------
def extract_time_series(func_fpath, atlas_img):
    """Extract time series from fMRI data based on a given brain atlas.
    Process one subject's fMRI data.
    Args:
        func_fpath: 4D fMRI fpath
        atlas_img: Brain atlas image in NIfTI format (optional, default is AAL atlas)
    Returns:
        time_series: Model target data [samples, brain regions]
    """
    # Load fMRI data
    fmri_img = image.load_img(func_fpath)

    # extract time series using NiftiLabelsMasker
    masker = maskers.NiftiLabelsMasker(
        labels_img=atlas_img,
        standardize="zscore_sample",
        detrend=False,  # Already detrended
        memory="nilearn_cache",
        verbose=0,
    )
    time_series = masker.fit_transform(fmri_img)

    return time_series


# ---------------------------------------------------
# %% loop over subjects and save extracted time series to subject folders

print("Extracting time series for each subject...")

for i_subj, (func_fpath, subj_folder, session_id) in tqdm(
    enumerate(zip(func_filenames, subj_folders, session_ids))
):
    time_series_out_folder = time_series_folder_out / subj_folder
    time_series_out_folder.mkdir(parents=True, exist_ok=True)

    # Save time series to file
    time_series_out_path = (
        time_series_out_folder
        / f"{Path(func_fpath.stem).stem}_time_series_{atlas_name}.csv"
    )

    # Check if time series file already exists
    if time_series_out_path.exists():
        # print(
        #     f"Time series file already exists for {subj_folder}. Skipping extraction."
        # )
        continue

    # Extract time series
    time_series = extract_time_series(func_fpath, atlas_img=atlas_img)

    pd.DataFrame(time_series).to_csv(time_series_out_path, index=False)

# ---------------------------------------------------
# Print completion message
print(f"Time series extraction completed. Results saved to {time_series_folder_out}.")
