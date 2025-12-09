import os
import h5py
import numpy as np
import pandas as pd
from tqdm import tqdm

# ===================== CONFIG =====================

# Your index.csv from the PNG pipeline
INDEX_CSV = r"/Users/sowmyaalamuri/Desktop/Capstone project /brats_slices_224/index.csv"

# Base folder where the .h5 files live
# If `h5_file` column already has full absolute paths, this can be left as "".
# Otherwise, we will join BASE_H5_DIR + basename(h5_file).
BASE_H5_DIR = r"/Users/sowmyaalamuri/Downloads/archive (1)/BraTS2020_training_data/content/data"

# Where to save the enriched CSV
OUT_CSV = r"/Users/sowmyaalamuri/Desktop/Capstone project /brats_slices_224/index_with_tumor_meta.csv"


# ===================== HELPERS =====================

def parse_volume_and_slice(h5_path_str):
    """
    Example: ".../volume_54_slice_149.h5" -> ("volume_54", 149)
    """
    base = os.path.basename(h5_path_str)     # "volume_54_slice_149.h5"
    name, _ = os.path.splitext(base)         # "volume_54_slice_149"
    # split on "_slice_"
    if "_slice_" in name:
        vol_part, slice_part = name.split("_slice_")
        try:
            slice_idx = int(slice_part)
        except ValueError:
            slice_idx = -1
        volume_id = vol_part                 # e.g., "volume_54"
    else:
        volume_id = name
        slice_idx = -1
    return volume_id, slice_idx


def get_h5_path(h5_entry):
    """
    h5_entry: value from df['h5_file']
    - If it's an existing absolute path, use it.
    - Otherwise, join with BASE_H5_DIR + basename.
    """
    path_str = str(h5_entry)
    if os.path.isabs(path_str) and os.path.exists(path_str):
        return path_str
    else:
        return os.path.join(BASE_H5_DIR, os.path.basename(path_str))


def compute_slice_position_bins(df):
    """
    For each volume, we compute max slice index and then
    derive a normalized slice position in [0,1].
    Then bin into: inferior / mid / superior.
    """
    # Volume + slice index must exist
    vol_ids = []
    slice_idxs = []

    for h5_path_str in df["h5_file"].tolist():
        vol_id, slice_idx = parse_volume_and_slice(h5_path_str)
        vol_ids.append(vol_id)
        slice_idxs.append(slice_idx)

    df["volume_id"] = vol_ids
    df["slice_idx"] = slice_idxs

    # Compute max slice index per volume
    max_slice_per_vol = df.groupby("volume_id")["slice_idx"].max().to_dict()

    # Now compute normalized position + bin
    slice_pos_norm = []
    slice_pos_bin = []

    for vol, sidx in zip(df["volume_id"], df["slice_idx"]):
        max_idx = max_slice_per_vol.get(vol, 1)
        if max_idx <= 0:
            norm = 0.0
        else:
            norm = sidx / float(max_idx)

        slice_pos_norm.append(norm)

        if norm < 0.33:
            slice_pos_bin.append("inferior")
        elif norm < 0.66:
            slice_pos_bin.append("mid")
        else:
            slice_pos_bin.append("superior")

    df["slice_position_norm"] = slice_pos_norm
    df["slice_position_bin"] = slice_pos_bin

    return df


def analyze_mask(mask_array):
    """
    Input: mask_array with shape (H, W, C)
    Assumed channel mapping:
        channel 0: whole tumor (WT)
        channel 1: tumor core / necrotic region (TC)
        channel 2: edema / surrounding region (ED)
    Returns:
        tumor_present (0/1)
        tumor_area (int pixel count)
        tumor_size_bin ("none"/"small"/"medium"/"large")
        laterality ("none"/"left"/"right"/"midline_or_bilateral")
        necrosis_present (0/1)
        edema_present (0/1)
    """
    H, W, C = mask_array.shape

    # Adjust these indices if your channels differ
    wt = mask_array[..., 0] > 0  # whole tumor
    core = mask_array[..., 1] > 0  # tumor core / necrosis
    edema = mask_array[..., 2] > 0  # edema

    tumor_area = int(wt.sum())
    tumor_present = int(tumor_area > 0)
    necrosis_present = int(core.sum() > 0)
    edema_present = int(edema.sum() > 0)

    # Tumor size bin based on percentage of area
    total_area = H * W
    if tumor_area == 0:
        tumor_size_bin = "none"
    else:
        frac = tumor_area / total_area
        # You can tune these thresholds
        if frac < 0.01:
            tumor_size_bin = "small"
        elif frac < 0.05:
            tumor_size_bin = "medium"
        else:
            tumor_size_bin = "large"

    # Laterality (left/right/midline_or_bilateral)
    if tumor_present:
        coords = np.argwhere(wt)
        if coords.size == 0:
            laterality = "none"
        else:
            cx = coords[:, 1].mean()  # x-coordinate is column index
            midline = W / 2.0
            margin = W * 0.05  # 5% margin around midline

            left_side = (coords[:, 1] < midline - margin).any()
            right_side = (coords[:, 1] > midline + margin).any()

            if left_side and right_side:
                laterality = "midline_or_bilateral"
            elif left_side:
                laterality = "left"
            elif right_side:
                laterality = "right"
            else:
                laterality = "midline_or_bilateral"
    else:
        laterality = "none"

    return (tumor_present, tumor_area, tumor_size_bin,
            laterality, necrosis_present, edema_present)


# ===================== MAIN PIPELINE =====================

def main():
    df = pd.read_csv(INDEX_CSV)
    print("Loaded index.csv with rows:", len(df))

    # Add volume_id & slice_position_bin
    df = compute_slice_position_bins(df)
    print("Computed volume_id and slice_position_bin.")

    tumor_present_list = []
    tumor_area_list = []
    tumor_size_bin_list = []
    laterality_list = []
    necrosis_present_list = []
    edema_present_list = []
    failed_count = 0

    for h5_entry in tqdm(df["h5_file"], desc="Processing H5 masks"):
        h5_path = get_h5_path(h5_entry)

        if not os.path.exists(h5_path):
            # If file is missing, mark as no tumor / unknown
            tumor_present_list.append(0)
            tumor_area_list.append(0)
            tumor_size_bin_list.append("none")
            laterality_list.append("none")
            necrosis_present_list.append(0)
            edema_present_list.append(0)
            failed_count += 1
            continue

        try:
            with h5py.File(h5_path, "r") as f:
                mask = np.array(f["mask"])  # shape (H, W, C)
        except Exception as e:
            print(f"\nError reading {h5_path}: {e}")
            tumor_present_list.append(0)
            tumor_area_list.append(0)
            tumor_size_bin_list.append("none")
            laterality_list.append("none")
            necrosis_present_list.append(0)
            edema_present_list.append(0)
            failed_count += 1
            continue

        (tumor_present, tumor_area, tumor_size_bin,
         laterality, necrosis_present, edema_present) = analyze_mask(mask)

        tumor_present_list.append(tumor_present)
        tumor_area_list.append(tumor_area)
        tumor_size_bin_list.append(tumor_size_bin)
        laterality_list.append(laterality)
        necrosis_present_list.append(necrosis_present)
        edema_present_list.append(edema_present)

    # Attach new columns
    df["tumor_present"] = tumor_present_list
    df["tumor_area"] = tumor_area_list
    df["tumor_size_bin"] = tumor_size_bin_list
    df["laterality"] = laterality_list
    df["necrosis_present"] = necrosis_present_list
    df["edema_present"] = edema_present_list

    # Save enriched CSV
    df.to_csv(OUT_CSV, index=False)
    print("\nSaved enriched CSV to:", OUT_CSV)
    print("Failed / missing H5 count:", failed_count)


if __name__ == "__main__":
    main()
