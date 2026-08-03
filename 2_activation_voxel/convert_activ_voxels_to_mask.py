#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
create mask for selected activation maps from 2nd level analysis
"""

from pathlib import Path
from tqdm import tqdm
from nilearn import image

from utils_data import check_cwd
from viz import pcolors

check_cwd()

# -------------------------------------------
# Output folder
OUT_DIR = Path("./atlas/mask")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# -------------------------------------------
# Select activation stat image files
print(f"{pcolors.OkPurple}Select activation image files...{pcolors.EndC}")
stat_img_path_list = [
    "../DATA_activ_voxel_2ndLevel/con_1_encoding-fix_encod_1sampleT_z_map.nii.gz",
    "../DATA_activ_voxel_2ndLevel/con_2_recognition-fix_recog_1sampleT_z_map.nii.gz",
]  # Replace with actual paths
if len(stat_img_path_list) < 1:
    raise ValueError("please select at least one stat image file!")

print(
    f"{pcolors.OkBlue}Selected {len(stat_img_path_list)} stat image files:{pcolors.EndC}"
)
for stat_img_path in stat_img_path_list:
    print(f"{pcolors.OkBlue}{stat_img_path}{pcolors.EndC}")

# Record stat names
stat_names = []
mask_imgs = []

# -------------------------------------------
# select mask region
mask_region = "Cerebellum"
print(f"{pcolors.OkPurple}Selected mask region: {mask_region}{pcolors.EndC}")

# -------------------------------------------
# load standard mask of MNI152NLin6Asym
atlas_MNI152NLin6Asym_fpath = Path(
    "./atlas/tpl-MNI152NLin6Asym_res-02_desc-brain_mask.nii.gz"
)
atlas_MNI152NLin6Asym = image.load_img(atlas_MNI152NLin6Asym_fpath)

if mask_region == "Cerebellum":
    mask_MNI152NLin6Asym_fpath = Path(
        "./atlas/tpl-MNI152NLin6AsymC_desc-cereb_mask.nii"
    )
    mask_MNI152NLin6Asym = image.load_img(mask_MNI152NLin6Asym_fpath)
    print(f"{pcolors.OkBlue}Mask shape: {mask_MNI152NLin6Asym.shape}{pcolors.EndC}")
    if not mask_MNI152NLin6Asym.shape == atlas_MNI152NLin6Asym.shape:
        print(f"{pcolors.OkBlue}Reshaping mask to MNI shape{pcolors.EndC}")
        mask_MNI152NLin6Asym = image.resample_to_img(
            mask_MNI152NLin6Asym,
            atlas_MNI152NLin6Asym,
            interpolation="nearest",
            force_resample=True,
            copy_header=True,
        )
        # save to file for furthur check
        mask_MNI152NLin6Asym.to_filename(
            "./atlas/tpl-MNI152NLin6AsymC_desc-cereb_mask_resampled.nii.gz"
        )
else:
    print(f"{pcolors.WarnRed}invalid mask region selected!{pcolors.EndC}")
    exit()


# -------------------------------------------
# Process each stat image, resample all to mask space, and generate binary masks
for stat_img_path in tqdm(stat_img_path_list):
    stat_img_path = Path(stat_img_path)
    # read stat image
    stat_img = image.load_img(stat_img_path)
    # save stat image name
    stat_name = stat_img_path.parents[1].name + "_" + stat_img_path.stem.split(".")[0]
    stat_names.append(stat_name)
    # resample to mask space
    stat_img_resampled = image.resample_to_img(
        stat_img,
        mask_MNI152NLin6Asym,
        interpolation="continuous",
        force_resample=True,
        copy_header=True,
    )
    # Generate binary mask (voxels with significant non-zero values)
    mask_img = image.math_img("img != 0", img=stat_img_resampled)
    mask_imgs.append(mask_img)

# Combine multiple masks using union (sum(mask_imgs) > 0)
if len(mask_imgs) == 1:
    union_mask_img = mask_imgs[0]
else:
    union_mask_img = image.math_img(
        " + ".join([f"img{i}" for i in range(len(mask_imgs))]) + "> 0",
        **{f"img{i}": m for i, m in enumerate(mask_imgs)},
    )

# -------------------------------------------
# Convert mask itself to binary mask (ensure values are 0/1)
mask_img_bin = image.math_img("img != 0", img=mask_MNI152NLin6Asym)

# Final mask = intersection of union of stat masks & mask itself
final_mask_img = image.math_img("img1 & img2", img1=union_mask_img, img2=mask_img_bin)

# -------------------------------------------
# Save final mask
statname_str = "_".join(stat_names)
out_fname = f"mask_EM_{mask_region}_{statname_str}.nii.gz"
out_path = OUT_DIR / out_fname
final_mask_img.to_filename(out_path)
if final_mask_img.get_fdata().sum() == 0:
    print(
        f"{pcolors.WarnRed}Final mask is empty, no valid mask generated!{pcolors.EndC}"
    )
else:
    print(
        f"{pcolors.OkGreen}Saved binary union and mask intersection mask to: {out_path}{pcolors.EndC}"
    )
