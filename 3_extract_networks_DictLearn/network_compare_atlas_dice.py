# %%
from pathlib import Path
import os
import numpy as np
import pandas as pd
from nilearn import image
from scipy.stats import pearsonr
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm
import gc

from viz import pcolors

# --------------------------------------------------
# Ensure working directory is project root
if Path.cwd().parent.name == "code_py":
    os.chdir(Path.cwd().parent)

# ====================================================================
# Configuration
# ====================================================================

output_dir = Path("./results_3_compare_atlas")
output_dir.mkdir(exist_ok=True)

# Source 4D atlas files to compare against
source_files = [
    "./atlas/Cerebellum_atlas_func/atl-Buckner17_space-MNI_dseg_4d.nii.gz",
    "./atlas/cerebellum_atlas_func/atl-MDTB10_space-MNI_dseg_4d.nii.gz",
    "./atlas/cerebellum_atlas_func/atl-NettekovenAsym32_space-MNI152NLin6AsymC_dseg_4d.nii.gz",
]
Source_PATH_list = [Path(fname) for fname in source_files if "atl" in Path(fname).name]
print(f"Selected {len(Source_PATH_list)} source atlas files to process.")


# ====================================================================
# Spatial similarity metrics
# ====================================================================

def calculate_spatial_similarities(map1_3d, map2_3d):
    """
    Calculate spatial similarity between two 3D arrays using:
    1. Pearson Correlation
    2. Cosine Similarity
    3. Dice Score
    """
    flat1 = map1_3d.flatten()
    flat2 = map2_3d.flatten()

    if np.std(flat1) == 0 or np.std(flat2) == 0:
        pearson_corr = 0.0
    else:
        pearson_corr, _ = pearsonr(flat1, flat2)

    cos_sim = cosine_similarity(flat1.reshape(1, -1), flat2.reshape(1, -1))[0, 0]

    mask1 = np.abs(flat1) > 0
    mask2 = np.abs(flat2) > 0
    intersection = np.logical_and(mask1, mask2).sum()
    size1 = mask1.sum()
    size2 = mask2.sum()

    if size1 + size2 == 0:
        dice_score = np.nan
    else:
        dice_score = 2 * intersection / (size1 + size2)

    return pearson_corr, cos_sim, dice_score


# ====================================================================
# Compare target DictLearn components against atlas sources
# ====================================================================

target_index_list = [26, 37, 15]  # 1-based component indices

for target_index in target_index_list:
    Target_PATH = (
        Path(
            "../DATA_DictLearn_model_fitted_Cerebellum_statMap_epoch50_batch20_seed42/"
        )
        / "extractor"
        / "DictLearn_comp50_spars55"
        / f"DictLearn_comp50_spars55_comp{target_index}.nii"
    )
    print(f"\n{pcolors.OkBlue}Target File:{pcolors.EndC} {Target_PATH.name}")

    target_img = image.load_img(Target_PATH)

    if len(target_img.shape) == 4 and target_img.shape[3] == 1:
        target_img = image.index_img(target_img, 0)
    print(f"{pcolors.OkBlue}Target shape:{pcolors.EndC} {target_img.shape}")

    target_data = target_img.get_fdata()
    target_name = Target_PATH.name.replace(".nii.gz", "").replace(".nii", "")

    target_all_results = []
    target_summary_results = []

    # Iterate over each source atlas
    for source_idx, source_path in enumerate(Source_PATH_list):
        source_base_name = source_path.name.replace(".nii.gz", "").replace(".nii", "")
        print(
            f"\n{pcolors.OkBlue}Processing Source {source_idx + 1}/{len(Source_PATH_list)}:{pcolors.EndC} "
            f"{source_base_name}"
        )

        # Load source image
        source_img = image.load_img(source_path)

        # Resample to target space if dimensions differ
        if target_img.shape[:3] != source_img.shape[:3]:
            source_img_resamp = image.resample_to_img(
                source_img, target_img, interpolation="continuous", force_resample=True
            )
        else:
            source_img_resamp = source_img

        source_data = source_img_resamp.get_fdata()
        num_components = source_data.shape[3]

        best_idx = -1
        best_pearson = -float("inf")
        best_metrics = ()

        for i in tqdm(range(num_components), desc="Comparing components"):
            comp_data = source_data[..., i]
            corr, cos_sim, dice = calculate_spatial_similarities(target_data, comp_data)

            comp_name = f"{source_base_name}_comp_{i+1}"

            target_all_results.append(
                {
                    "target_comp": target_name,
                    "source_file": source_base_name,
                    "compared_comp": comp_name,
                    "score_pearson_corr": corr,
                    "score_cosine_sim": cos_sim,
                    "score_dice": dice,
                }
            )

            if corr > best_pearson:
                best_pearson = corr
                best_idx = i
                best_metrics = (corr, cos_sim, dice)

        # Record best match for this source
        best_comp_name = f"{source_base_name}_comp_{best_idx+1}"
        target_summary_results.append(
            {
                "target_comp": target_name,
                "source_file": source_base_name,
                "most_similar_comp": best_comp_name,
                "score_pearson_corr": best_metrics[0],
                "score_cosine_sim": best_metrics[1],
                "score_dice": best_metrics[2],
            }
        )

        # Free memory before next source file
        source_img.uncache()
        if source_img_resamp is not source_img:
            source_img_resamp.uncache()

        del source_img, source_img_resamp, source_data, comp_data
        gc.collect()

    # ====================================================================
    # Save results to Excel
    # ====================================================================

    summary_df = pd.DataFrame(target_summary_results)
    all_df = pd.DataFrame(target_all_results)
    all_df = all_df.sort_values(by="score_pearson_corr", ascending=False)

    print(
        f"\n{pcolors.OkGreen}=== Best Matches Found for Target {target_index} ==={pcolors.EndC}"
    )
    print(summary_df.to_string(index=False))

    excel_path = output_dir / f"Similarity_Target_{target_name}.xlsx"

    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="Best_Match_Summary", index=False)
        all_df.to_excel(writer, sheet_name="All_Comparisons", index=False)

    print(
        f"\n{pcolors.OkGreen}Results saved to: {excel_path}{pcolors.EndC}"
    )

del target_img, target_data
gc.collect()
# %%
