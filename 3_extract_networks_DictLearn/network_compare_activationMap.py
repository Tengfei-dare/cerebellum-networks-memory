#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Compare DictLearn components with significance activation maps.
Calculate the percentage of each DictLearn component that overlaps with the activation map.
"""

from pathlib import Path
import os
import numpy as np
import pandas as pd
from nilearn import image

# --------------------------------------------------
# Ensure working directory is project root
if Path.cwd().parent.name == "code_py":
    os.chdir(Path.cwd().parent)

# ====================================================================
# Configuration
# ====================================================================

# Path to the DictLearn components 4D NIfTI file
DictLearn_PATH = Path(
    "../DATA_DictLearn_model_fitted_Cerebellum_statMap_epoch50_batch20_seed42/"
    "extractor/DictLearn_comp50_spars55.nii.gz"
)

# 手部运动反应对比 z-map（左手1 vs 右手4），用于计算各网络与运动反应区的空间重叠度
Stat_PATH = Path(
    "con_3_HandMove_Left1-vs-Right4_1sampleT_z_map_thresholded_fdr_05.nii.gz"
)

# ====================================================================
# Load and preprocess data
# ====================================================================

DictLearn_img = image.load_img(DictLearn_PATH)
print(f"DictLearn_img shape: {DictLearn_img.shape}")

Stat_img = image.load_img(Stat_PATH)
print(f"Stat_img shape: {Stat_img.shape}")

# Resample stat map to DictLearn space if necessary
if DictLearn_img.shape[:3] != Stat_img.shape[:3] or not np.allclose(
    DictLearn_img.affine, Stat_img.affine
):
    print("Resampling Stat_img to DictLearn space...")
    Stat_img_resamp = image.resample_to_img(
        Stat_img, DictLearn_img, interpolation="nearest", force_resample=True
    )
    print(f"Stat_img_resamp shape: {Stat_img_resamp.shape}")
else:
    Stat_img_resamp = Stat_img

# ====================================================================
# Calculate overlap percentage for each component
# ====================================================================

dict_data = DictLearn_img.get_fdata()  # shape: (X, Y, Z, n_comp)
stat_data = Stat_img_resamp.get_fdata()

if stat_data.ndim == 4:
    stat_data = stat_data.squeeze()

# Binarize: any non-zero voxel is considered active
activation_mask = np.abs(stat_data) > 0
total_activated_voxels = activation_mask.sum()
print(f"Total voxels in activation map: {total_activated_voxels}")

n_comps = dict_data.shape[3]
results = []

print(f"Calculating overlap for {n_comps} components...")

for idx in range(n_comps):
    comp_map = dict_data[..., idx]

    # Binarize component map
    comp_mask = np.abs(comp_map) > 0
    comp_size = comp_mask.sum()

    # Intersection: voxel active in both component and activation map
    intersection = np.logical_and(comp_mask, activation_mask)
    intersection_size = intersection.sum()

    # Percentage of component voxels inside the activation map
    if comp_size > 0:
        percent_in = (intersection_size / comp_size) * 100.0
    else:
        percent_in = 0.0

    results.append(
        {
            "idx": idx,
            "name": f"Net_{idx + 1}",
            "percent_in": percent_in,
            "voxel_count_net": comp_size,
            "voxel_overlap": intersection_size,
        }
    )

# ====================================================================
# Save results
# ====================================================================

df = pd.DataFrame(results)

name1 = DictLearn_PATH.name.replace(".nii.gz", "").replace(".nii", "")
name2 = Stat_PATH.name.replace(".nii.gz", "").replace(".nii", "")

output_filename = Path(f"./{name1}_{name2}_overlap.xlsx")

try:
    df.to_excel(output_filename, index=False)
    print(f"\nResults saved to: {output_filename}")
    print("\nPreview:")
    print(df.head())

except ImportError:
    csv_filename = output_filename.with_suffix(".csv")
    df.to_csv(csv_filename, index=False)
    print(f"\nExcel writer not available. Results saved to CSV: {csv_filename}")
