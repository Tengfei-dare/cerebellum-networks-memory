#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Train Dictionary Learning model on fMRI data.
Save the fitted model and component maps.
"""

# %%

from pathlib import Path
from tqdm import tqdm
import pandas as pd
import numpy as np
import dill

from nilearn import image, plotting
from nilearn.decomposition import DictLearning

import matplotlib.pyplot as plt

from utils_data import check_cwd

check_cwd()


# ====================================================================
# Configuration
# ====================================================================

IMG_FOLDER_IN = Path("../DATA_prepro_BOLD_clean/")
subjects_list_source = (
    "../psydata_batteries/"
    "final_subj_EM_all_1212_complete_info_update20251016_merged_preproc_paired_py_Old50_dataNum914.xlsx"
)
subj_info_pd = pd.read_excel(subjects_list_source)
smooth = ""  # "" for unsmoothed, "_fwhm4" for smoothed data
mask_region = "Cerebellum_statMap"

# --------------------------------------------------------------------
# Load and prepare mask
# --------------------------------------------------------------------
atlas_MNI152NLin6Asym_fpath = Path(
    "./atlas/tpl-MNI152NLin6Asym_res-02_desc-brain_mask.nii.gz"
)
atlas_MNI152NLin6Asym = image.load_img(atlas_MNI152NLin6Asym_fpath)

mask_MNI152NLin6Asym_fpath = Path(
    "./atlas/mask/mask_EM_Cerebellum_DATA_activ_voxel_2ndLevel_con_1_encoding-fix_encod_1sampleT_z_map_thresholded_fdr_05_DATA_activ_voxel_2ndLevel_con_2_recognition-fix_recog_1sampleT_z_map_thresholded_fdr_05.nii.gz"
)
mask_MNI152NLin6Asym = image.load_img(mask_MNI152NLin6Asym_fpath)
print(f"Mask shape: {mask_MNI152NLin6Asym.shape}")

if mask_MNI152NLin6Asym.shape != atlas_MNI152NLin6Asym.shape:
    print("Reshaping mask to MNI space...")
    mask_MNI152NLin6Asym = image.resample_to_img(
        mask_MNI152NLin6Asym,
        atlas_MNI152NLin6Asym,
        interpolation="nearest",
        force_resample=True,
        copy_header=True,
    )


# ====================================================================
# Dictionary Learning parameters
# ====================================================================

cutINFO = "_CutBegin6End3"

n_components_list = [
    10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70,
]
dictLearn_alpha_list = [
    10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70,
]
n_epochs = 50
batch_size = 20
random_seed = 42
n_jobs = 12

# --------------------------------------------------------------------
# Output directories
# --------------------------------------------------------------------
model_folder_out = Path(
    f"../DATA_DictLearn_model_fitted_{mask_region}_epoch{n_epochs}_batch{batch_size}_seed{random_seed}{smooth}/"
)
roi_plots_folder_out = model_folder_out / "plot_roi"
roi_extractor_folder_out = model_folder_out / "extractor"
roi_plots_folder_out.mkdir(parents=True, exist_ok=True)
roi_extractor_folder_out.mkdir(parents=True, exist_ok=True)

# ====================================================================
# Gather subject functional image paths
# ====================================================================

func_filenames = []
subj_folders = []

for i_row, row in tqdm(enumerate(subj_info_pd.itertuples())):
    subj_id = row.subj_id
    session_id = row.session_id
    subj_folder = f"sub-{subj_id}"

    img_fname_pattern = (
        f"{subj_folder}/{subj_folder}_ses-{session_id}_task-EM_run-001"
        f"_space-MNI152NLin6Asym_res-02_desc-preproc_bold_ConfsCleaned_Detrended"
        f"{smooth}{cutINFO}.nii.gz"
    )
    img_fnames = list(IMG_FOLDER_IN.glob(img_fname_pattern))

    if len(img_fnames) == 0:
        print(f"Image file not found for subject {subj_id}, session {session_id}")
        continue
    func_filenames.append(img_fnames[0])
    subj_folders.append(subj_folder)

N_images_DL = len(func_filenames)
print(f"Number of functional images: {N_images_DL}")


# ====================================================================
# Train Dictionary Learning models across parameter grid
# ====================================================================

for n_components in n_components_list:
    for dictLearn_alpha in dictLearn_alpha_list:

        print(f"\n--- Parameters ---")
        print(f"Number of images: {N_images_DL}")
        print(f"Number of components: {n_components}")
        print(f"Sparsity alpha: {dictLearn_alpha}")
        print(f"Random seed: {random_seed}")

        dictlearn_name = (
            f"DictLearn_comp{n_components}_spars{dictLearn_alpha}_numImg{N_images_DL}"
        )

        dict_learn_fitted_filename = roi_extractor_folder_out / f"{dictlearn_name}.pkl"
        if dict_learn_fitted_filename.exists():
            continue

        print("Running Dictionary Learning...")

        dict_learn = DictLearning(
            n_components=n_components,
            memory="nilearn_cache_DictLearn",
            memory_level=2,
            batch_size=batch_size,
            n_epochs=n_epochs,
            random_state=random_seed,
            alpha=dictLearn_alpha,
            standardize="zscore_sample",
            detrend=False,  # data is already detrended
            mask=mask_MNI152NLin6Asym,
            smoothing_fwhm=4,  # default 4mm smoothing applied
            n_jobs=n_jobs,
        )
        dict_learn.fit(func_filenames)
        print("Dictionary Learning completed.")

        # Save fitted model
        with open(dict_learn_fitted_filename, "wb") as f:
            dill.dump(dict_learn, f)

        # Save components as NIfTI
        components_img = dict_learn.components_img_
        components_img_filename = roi_extractor_folder_out / f"{dictlearn_name}.nii.gz"
        components_img.to_filename(components_img_filename)
        print(f"Components shape: {components_img.shape}")

        # Plot and save component atlas overview
        plotting.plot_prob_atlas(
            components_img,
            view_type="filled_contrours",
            title=f"Dictionary Learning maps, numImg{N_images_DL}, {mask_region}",
            colorbar=True,
        )
        plt.savefig(roi_plots_folder_out / f"{dictlearn_name}.png", dpi=300)
        plt.close()
