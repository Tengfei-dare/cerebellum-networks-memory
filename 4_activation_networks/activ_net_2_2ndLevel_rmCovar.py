import os
from pathlib import Path
import re
from tqdm import tqdm

import pandas as pd
import numpy as np

from nilearn import image
from nilearn.glm import threshold_stats_img
from nilearn.glm.second_level import SecondLevelModel

import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib as mpl
from viz import pcolors

# --------------------------------------------------
# check cwd, if code_py/xxxx/here, cd to code_py/here
if Path.cwd().parent.name == "code_py":
    os.chdir(Path.cwd().parent)


# --------------------------------------------------
# uniform style
plt.style.use("default")
mpl.rcParams.update(
    {
        "font.family": "Times New Roman",
        "font.size": 10,
        "axes.labelsize": 12,
        "axes.titlesize": 14,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
        "figure.titlesize": 14,
        "figure.dpi": 300,
    }
)


# User input
subjects_list_source = "../psydata_batteries/final_subj_EM_all_1212_complete_info_update20251016_merged_preproc_paired_py_Old50_dataNum914.xlsx"
out_endfix = subjects_list_source.split("_preproc_paired_py_")[-1].replace(".xlsx", "")

# ------------------------------------------------------
mask_region = "Cerebellum_statMap"
N_images_DL = 914
n_comp = 50
spars_alpha = 55
random_state = 42
n_epochs = 50
n_batches = 20

DL_folder = Path(
    f"../DATA_DictLearn_model_fitted_{mask_region}_epoch{n_epochs}_batch{n_batches}_seed{random_state}/"
)
DictLearn_obj_name = f"DictLearn_comp{n_comp}_spars{spars_alpha}_numImg{N_images_DL}"

IMG_FOLDER_IN = Path(
    f"../DATA_activ_voxel_1stLevel_{DictLearn_obj_name}_{DL_folder.name.split('DictLearn_model_')[-1]}/"
)
IMG_FOLDER_OUT = Path(
    f"../DATA_activ_voxel_2ndLevel_{DictLearn_obj_name}_{DL_folder.name.split('DictLearn_model_')[-1]}/"
)

# ------------------------------------------------------
# Output Folder with _rmCovar suffix
IMG_FOLDER_OUT_subj_list = IMG_FOLDER_OUT / f"con_2nd_{out_endfix}_rmCovar/"
IMG_FOLDER_OUT_subj_list.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------
# Load Subject Info & Preprocess Covariates
subj_info_pd = pd.read_excel(subjects_list_source)

# Transform Gender: 1->1, 2->-1
if "Gender" in subj_info_pd.columns:
    subj_info_pd["Gender"] = subj_info_pd["Gender"].map({1: 1, 2: -1})

# Define Covariates
covar_list = ["Gender", "Age", "EDUTotal"]

# Remove rows with NaN in covariates
nan_indices = subj_info_pd[covar_list].isna().any(axis=1)
if nan_indices.any():
    print(
        f"{pcolors.WarnRed}Dropping {sum(nan_indices)} subjects due to missing covariates.{pcolors.EndC}"
    )
    subj_info_pd = subj_info_pd[~nan_indices].reset_index(drop=True)

# Exclude list
subjects_list_exclude = f"./afterPrep_check_log_merge.xlsx"
subj_exclude = pd.read_excel(subjects_list_exclude)

# ------------------------------------------------------
# Prepare Loop Lists
subjects_list_loop = subj_info_pd["subj_id"].tolist()
subjects_list_loop = [subjects_list_loop]  # wrap in a list for consistency
cue_type = [""]
follow_list = ["baseline"]  # Adjust if you have "followup" too

print(f"{pcolors.OkPurple}Subjects number{pcolors.EndC}: {len(subjects_list_loop[0])}")
print(f"{pcolors.OkPurple}Subjects excluded{pcolors.EndC}: {len(subj_exclude)}")

# ------------------------------------------------------
mask_MNI152NLin6Asym_fpath = Path(
    "./atlas/tpl-MNI152NLin6AsymC_desc-cereb_mask_resampled.nii.gz"
)
mask_MNI152NLin6Asym = image.load_img(mask_MNI152NLin6Asym_fpath)


# Contrasts to analyze (hardcoded selection).
con_list = [
    "con_1_encoding-fix_encod",
    "con_2_recognition-fix_recog",
    # "con_3_encoding-fix_encod-vs-recognition-fix_recog",
    #
    "con_1_Retrieval_Old-fix",
    "con_2_Retrieval_New-fix",
    "con_3_Retrieval_Old-vs-New",
    #
    # "con_1_HandMove_Left1-fix",
    # "con_2_HandMove_Right4-fix",
    "con_3_HandMove_Left1-vs-Right4",
    #
]
print(f"{pcolors.OkBlue}Which contrast{pcolors.EndC}: {con_list}")
con_list_process = list(con_list)


for i_output, (subjects_list, subjects_list_type) in enumerate(
    zip(subjects_list_loop, cue_type)
):
    print("========================================================")
    print(
        f"{pcolors.OkYellow}Subjet loop{pcolors.EndC}: {i_output+1}/{len(subjects_list_loop)}"
    )

    # %% loop through all contrasts
    for which_con in con_list_process:
        print("----------------------------------------------------------")
        print(f"{pcolors.OkBlue}Computing contrast{pcolors.EndC}: {which_con}")

        if which_con in [
            "con_1_encoding-fix_encod",
            "con_2_recognition-fix_recog",
            "con_3_encoding-fix_encod-vs-recognition-fix_recog",
        ]:
            read_csv_name = "Encoding_Retrieval"
        elif which_con in [
            "con_1_Retrieval_Old-fix",
            "con_2_Retrieval_New-fix",
            "con_3_Retrieval_Old-vs-New",
        ]:
            read_csv_name = "Old_New"
        elif which_con in [
            "con_1_HandMove_Left1-fix",
            "con_2_HandMove_Right4-fix",
            "con_3_HandMove_Left1-vs-Right4",
        ]:
            read_csv_name = "HandMove_Left1_Right4"
        else:
            exit()

        for which_follow in follow_list:
            print("----------------------------------------------------------")
            print(f"{pcolors.OkBlue}Which follow{pcolors.EndC}: {which_follow}")

            # Prepare DataFrame for this specific run
            # We need to link loaded images back to the subject info to get covariates
            current_run_df = subj_info_pd.copy()
            current_run_df["img_path"] = None  # Placeholder

            img_list = []
            valid_indices = []

            ###############################################
            # 1. Read Images
            # Iterate through the pre-loaded subject info DataFrame to ensure alignment
            for idx, row in tqdm(current_run_df.iterrows(), total=len(current_run_df)):
                subj = row["subj_id"]

                # Exclusion check
                if subj in subj_exclude.subj_id.values:
                    continue

                if isinstance(subj, int):
                    subj_foldername = f"sub-{subj}"
                else:
                    subj_foldername = f"{subj}"

                directory = IMG_FOLDER_IN / f"{subj_foldername}/"
                img_con_path = list(
                    directory.glob(f"{subj_foldername}_*_{read_csv_name}_z_map.csv")
                )

                if not img_con_path:
                    continue

                # Store path
                current_run_df.at[idx, "img_path"] = str(img_con_path[0])
                valid_indices.append(idx)

                # Load Image Data (CSV -> Nifti)
                try:
                    img_con_df = pd.read_csv(img_con_path[0], index_col=0)
                    num_ICs = img_con_df.shape[0]
                    which_con_name = re.sub(r"con_\d_", "", which_con)
                    img_val = img_con_df[which_con_name]

                    img_nii = image.new_img_like(
                        mask_MNI152NLin6Asym,
                        img_val.to_numpy().reshape(1, 1, num_ICs),
                    )
                    img_list.append(img_nii)
                except Exception as e:
                    print(f"Error loading {subj}: {e}")
                    # If error, remove this index from valid list
                    valid_indices.pop()
                    current_run_df.at[idx, "img_path"] = None

            # Filter DataFrame to keep only valid subjects
            df_for_model = current_run_df.loc[valid_indices].reset_index(drop=True)

            n_samples = len(img_list)
            print(f"{pcolors.OkGreen}Total Images number{pcolors.EndC}: {n_samples}")

            if n_samples == 0:
                print("No images found. Skipping...")
                continue

            # -------------------------------------------
            # 2. Fit Model with Confounds
            print(f"{pcolors.OkGreen}Fitting model with covariates...{pcolors.EndC}")

            # Prepare design matrix (Intercept)
            design_matrix = pd.DataFrame(np.ones(n_samples), columns=["intercept"])

            # Prepare Confounds (Covariates + Subject Label)
            # SecondLevelModel usually handles intercept automatically if not provided,
            # but providing it explicitly allows us to contrast 'intercept'.
            # We pass covariates via 'confounds' argument.

            # Ensure subject_label is string for nilearn
            df_for_model["subject_label"] = df_for_model["subj_id"].astype(str)

            second_level_model = SecondLevelModel(n_jobs=-1).fit(
                img_list,
                design_matrix=design_matrix,
                confounds=df_for_model[covar_list + ["subject_label"]],
            )

            # Compute Contrast (Test Intercept against 0, controlling for confounds)
            results_maps = second_level_model.compute_contrast(
                "intercept", output_type="all"
            )

            # -------------------------------------------
            # 3. Save Results
            print(f"{pcolors.OkGreen}Saving results...{pcolors.EndC}")

            # Save paths list
            filename_txt = (
                IMG_FOLDER_OUT_subj_list
                / f"results_2nd_{which_con}_{which_follow}_img_paths.txt"
            )
            with open(filename_txt, "w") as f:
                f.write("\n".join(df_for_model["img_path"].tolist()))

            # Save Z-map (Unthresholded)
            beta_val = results_maps["z_score"].get_fdata().squeeze()
            beta_val = pd.Series(
                beta_val,
                name=which_con,
                index=[f"IC_{i+1}" for i in range(len(beta_val))],
            )
            beta_val.to_csv(
                IMG_FOLDER_OUT_subj_list
                / f"results_2nd_{which_con}_{which_follow}_z_map.csv"
            )

            # -------------------------------------------
            # 4. Threshold and Save (Bonferroni)
            thresholded_map_bonferroni, threshold2 = threshold_stats_img(
                results_maps["z_score"], alpha=0.05, height_control="bonferroni"
            )
            print(f"The bonferroni=.05 threshold is {threshold2:.3g}")

            beta_val_thresholded = thresholded_map_bonferroni.get_fdata().squeeze()
            beta_val_thresholded = pd.Series(
                beta_val_thresholded,
                name=f"{which_con}_bonferroni05",
                index=[f"IC_{i+1}" for i in range(len(beta_val_thresholded))],
            )
            beta_val_thresholded.to_csv(
                IMG_FOLDER_OUT_subj_list
                / f"results_2nd_{which_con}_{which_follow}_z_map_bonferroni05.csv"
            )

# ------------------------------------------------------
# Final Concatenation (Optional, run if multiple contrasts processed)
print("----------------------------------------------------------")
print("Concatenating all results...")

results_2nd_ICs = []
results_2nd_ICs_bonferroni05 = []

for which_con in con_list_process:
    # Assuming baseline follow-up for concatenation example
    fname_z = IMG_FOLDER_OUT_subj_list / f"results_2nd_{which_con}_baseline_z_map.csv"
    fname_bonf = (
        IMG_FOLDER_OUT_subj_list
        / f"results_2nd_{which_con}_baseline_z_map_bonferroni05.csv"
    )

    if fname_z.exists():
        results_2nd_ICs.append(pd.read_csv(fname_z, index_col=0))
    if fname_bonf.exists():
        results_2nd_ICs_bonferroni05.append(pd.read_csv(fname_bonf, index_col=0))

if results_2nd_ICs:
    results_2nd_ICs_df = pd.concat(results_2nd_ICs, axis=1)
    results_2nd_ICs_df.to_csv(
        IMG_FOLDER_OUT_subj_list / "results_2nd_all_con.csv", index=True
    )

if results_2nd_ICs_bonferroni05:
    results_2nd_ICs_bonferroni05_df = pd.concat(results_2nd_ICs_bonferroni05, axis=1)
    results_2nd_ICs_bonferroni05_df.to_csv(
        IMG_FOLDER_OUT_subj_list / "results_2nd_all_con_bonferroni05.csv", index=True
    )

print(
    f"{pcolors.OkGreen}All Done! Output saved to: {IMG_FOLDER_OUT_subj_list}{pcolors.EndC}"
)
