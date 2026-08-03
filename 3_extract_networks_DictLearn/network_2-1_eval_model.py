#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Evaluate Dictionary Learning model on fMRI data to choose best parameters.
Scores each (n_components, alpha) combination against subject data.
"""

# %%

import os
from pathlib import Path
from tqdm import tqdm

import pandas as pd
import numpy as np
import dill

from nilearn.decomposition import DictLearning

from viz import pcolors

# --------------------------------------------------
# Ensure working directory is project root
if Path.cwd().parent.name == "code_py":
    os.chdir(Path.cwd().parent)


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
cutINFO = "_CutBegin6End3"

# --------------------------------------------------------------------
# Gather subject functional image paths
# --------------------------------------------------------------------

func_filenames = []
subj_folders = []
session_ids = []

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

    if not img_fnames:
        continue
    func_filenames.append(img_fnames[0])
    subj_folders.append(subj_folder)
    session_ids.append(session_id)

print(f"Found {len(func_filenames)} functional image files.")


# ====================================================================
# Model evaluation parameters
# ====================================================================

mask_region = "Cerebellum_statMap"

n_imgs = 914
n_epochs = 50
batch_size = 20
random_seed = 42

n_components_list = [
    10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70,
]
dictLearn_alpha_list = [
    10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70,
]
per_component = False
res_comp_str = "_overall"  # use "_perComp" when per_component=True

# --------------------------------------------------------------------
# Output setup
# --------------------------------------------------------------------
DL_folder = Path(
    f"../DATA_DictLearn_model_fitted_{mask_region}_epoch{n_epochs}_batch{batch_size}_seed{random_seed}{smooth}/"
)
DL_folder_eval = DL_folder / "evaluation"
DL_folder_eval.mkdir(parents=True, exist_ok=True)
results_txt_path = DL_folder_eval / f"model_evaluation_results_numImg{n_imgs}.txt"


# ====================================================================
# Evaluate each model on data splits
# ====================================================================

n_parts = 30  # split data into parts to save memory

for n_comp in n_components_list:
    for alpha_spars in dictLearn_alpha_list:
        print("--------------------------------------------------")
        print(
            f"{pcolors.OkBlue}Evaluating model with n_comp={n_comp}, alpha_spars={alpha_spars}...{pcolors.EndC}"
        )
        dictlearn_name = f"DictLearn_comp{n_comp}_spars{alpha_spars}_numImg{n_imgs}"

        # Load fitted model
        DL_path = DL_folder / f"extractor/{dictlearn_name}.pkl"
        try:
            with open(DL_path, "rb") as f:
                dict_learn = dill.load(f)
        except FileNotFoundError:
            print(
                f"{pcolors.WarnRed}Model file not found: {DL_path}, skipping...{pcolors.EndC}"
            )
            continue

        print(f"Loaded Dictionary Learning model from: {DL_path}")

        # Split data into parts and evaluate each
        for i in range(n_parts):
            start_idx = i * (len(func_filenames) // n_parts)
            if i == n_parts - 1:
                end_idx = len(func_filenames)
            else:
                end_idx = (i + 1) * (len(func_filenames) // n_parts)
            func_filenames_part = func_filenames[start_idx:end_idx]

            print(
                f"{pcolors.OkGreen}Processing part {i+1}/{n_parts}{pcolors.EndC}: "
                f"images {start_idx} to {end_idx-1}..."
            )

            # Checkpoint: skip if already evaluated
            results_excel_path = (
                DL_folder_eval
                / f"eval{res_comp_str}_{dictlearn_name}_fpart{i+1}-{n_parts}.xlsx"
            )
            if results_excel_path.exists():
                continue

            # Score model
            overall_score = dict_learn.score(
                func_filenames_part, per_component=per_component
            )
            if not per_component:
                overall_score = [overall_score]

            print(
                f"n_comp={n_comp}, alpha_spars={alpha_spars}, epoch={n_epochs}, "
                f"per-component variance explained: {overall_score}"
            )
            print(f"Total variance explained: {np.sum(overall_score):.4f}")

            # Append results to txt
            try:
                with open(results_txt_path, "a") as f:
                    f.write(
                        f"file_part\t{i+1}/{n_parts}\t"
                        f"n_comp\t{n_comp}\talpha_spars\t{alpha_spars}\t"
                        f"epoch\t{n_epochs}\tscore\t{np.sum(overall_score)}\t"
                    )
                    for i_comp, score in enumerate(overall_score):
                        f.write(f"comp{i_comp+1}_score\t{score}\t")
                    f.write("\n")
                print(f"Appended evaluation results to: {results_txt_path}")
            except Exception:
                pass

            # Save per-part results as Excel
            try:
                result_df = pd.DataFrame(
                    {
                        "file_part": [f"{i+1}/{n_parts}"],
                        "n_comp": [n_comp],
                        "alpha_spars": [alpha_spars],
                        "epoch": [n_epochs],
                        "score": [np.sum(overall_score)],
                        **{
                            f"comp{i_comp+1}_score": [score]
                            for i_comp, score in enumerate(overall_score)
                        },
                    }
                )
                result_df.to_excel(results_excel_path, index=False)
                print(f"Saved evaluation results to: {results_excel_path}")
            except Exception:
                pass
