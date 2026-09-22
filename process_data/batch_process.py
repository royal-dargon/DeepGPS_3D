#!/usr/bin/env python
"""
Batch processing script for DeepGPS-3D data.

Given a range, this script reads the protein names within the specified range
from the all_name.txt file, processes each protein folder directly (segmentation,
matching, cropping), and saves the results to the specified directory.

Usage examples:
    # Process proteins at indices 0-99 using the default GPU 0
    python batch_process.py --start_idx 0 --end_idx 99

    # Use GPU 1
    python batch_process.py --start_idx 0 --end_idx 99 --gpu_id 1

    # Submit a job with sbatch
    sbatch -J process_0_99 -o logs/process_0_99.log -e logs/process_0_99.err \\
        --wrap="python batch_process.py --start_idx 0 --end_idx 99 --gpu_id 0"
"""

import os
import sys

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# The model path must be set before importing cellpose
from cellpose_config import *

import glob
import argparse
import numpy as np
import tifffile
from cellpose import core
from typing import Optional, Tuple, List, Dict, Any

# Import utility functions - if these modules are missing, their code must be integrated directly into this file
from utils.segmentation import segment_nuclei, segment_protein
from utils.matching import get_cell_centroids, match_nuclei_to_protein
from utils.data_processing import crop_fixed_box
from utils.visualization import visualize_cropped_cell

# Fixed crop size (depth, height, width)
TARGET_SIZE = (64, 144, 144)


def parse_args():
    """Parse command-line arguments"""
    parser = argparse.ArgumentParser(description="Batch process DeepGPS-3D data")
    parser.add_argument(
        "--start_idx",
        type=int,
        required=True,
        help="Start index (inclusive)"
    )
    parser.add_argument(
        "--end_idx",
        type=int,
        required=True,
        help="End index (inclusive)"
    )
    parser.add_argument(
        "--names_file",
        type=str,
        default=os.path.join(_REPO_ROOT, "all_name.txt"),
        help="Path to the file containing protein names"
    )
    parser.add_argument(
        "--raw_data_path",
        type=str,
        default=os.path.join(_REPO_ROOT, "data", "raw_data"),
        help="Raw data directory"
    )
    parser.add_argument(
        "--crop_out_dir",
        type=str,
        default=os.path.join(_REPO_ROOT, "data", "process_data"),
        help="Output directory for cropped data"
    )
    parser.add_argument(
        "--diameter_nuc",
        type=int,
        default=100,
        help="Cellpose diameter parameter for nucleus segmentation"
    )
    parser.add_argument(
        "--diameter_pro",
        type=int,
        default=100,
        help="Cellpose diameter parameter for protein segmentation"
    )
    parser.add_argument(
        "--gpu_id",
        type=int,
        default=0,
        help="GPU ID to use (default: 0)"
    )
    return parser.parse_args()


def read_protein_names(names_file):
    """Read the list of protein names from a file"""
    with open(names_file, 'r') as f:
        # Read all lines and remove empty lines and whitespace
        return [line.strip() for line in f if line.strip()]


def find_protein_folder(protein_name, raw_data_path):
    """
    Find a folder starting with protein_name.
    For example: if protein_name is 'RAB10', the match may be 'RAB10_ENSG00000084733'.
    """
    # Find matching folders
    pattern = os.path.join(raw_data_path, f"{protein_name}_*")
    matching_folders = glob.glob(pattern)

    if not matching_folders:
        return None

    # Return the first matching folder
    return os.path.basename(matching_folders[0])


def process_image(img: np.ndarray, protein_name: str, img_idx: int, args, gpu: bool,
                  nuc_out_dir: str, pro_out_dir: str, mask_out_dir: str, preview_path: Optional[str] = None) -> Tuple[int, bool]:
    """Process a single 4D image stack and save the cropped paired data.

    Args:
        img: numpy array of shape (Z, 2, H, W)
        protein_name: current protein identifier
        img_idx: index of the tif file within the protein folder
        args: parsed command-line arguments
        gpu: whether to use the GPU for Cellpose processing
        nuc_out_dir: output directory for nucleus crops
        pro_out_dir: output directory for protein crops
        preview_path: path to save the preview image of the first pair

    Returns:
        The number of saved nucleus-protein pairs and a flag indicating whether a preview image was created
    """
    # Volume filtering thresholds (approximate range as requested)
    MIN_VOLUME = int(1e4)
    MAX_VOLUME = int(1e6)

    # Split channels (expected channel dimension = 1)
    nuc_img = img[:, 0, :, :]  # nucleus channel
    pro_img = img[:, 1, :, :]  # protein channel

    # Run segmentation
    nuc_masks, *_ = segment_nuclei(nuc_img, diameter=args.diameter_nuc, gpu=gpu)  # nucleus segmentation
    # pro_masks, *_ = segment_protein(pro_img, diameter=args.diameter_pro, gpu=gpu)  # protein segmentation

    # Extract valid IDs
    nuc_ids = np.unique(nuc_masks)
    nuc_ids = nuc_ids[nuc_ids > 0]  # filter out the background (ID=0)
    # pro_ids = np.unique(pro_masks)
    # pro_ids = pro_ids[pro_ids > 0]  # filter out the background (ID=0)

    # if len(nuc_ids) == 0 or len(pro_ids) == 0:
    #     return 0, False  # could not find nuclei or protein
    if len(nuc_ids) == 0:
        return 0, False

    # Compute centroids and get the mapping
    nuc_centroids = get_cell_centroids(nuc_masks, nuc_ids)  # get nucleus centroids
    # pro_centroids = get_cell_centroids(pro_masks, pro_ids)  # get protein centroids
    # nuc_to_pro_map = match_nuclei_to_protein(nuc_centroids, pro_centroids)  # match nuclei to protein

    saved_pairs = 0
    preview_created = False
    for nuc_id in nuc_ids:
        volume = int(np.count_nonzero(nuc_masks == nuc_id))
        if volume < MIN_VOLUME or volume > MAX_VOLUME:
            continue

        center = nuc_centroids[nuc_id]  # center on the nucleus centroid

        # Crop a fixed-size cube around the nucleus centroid
        fixed_nuc = crop_fixed_box(nuc_img, center, TARGET_SIZE)  # crop nucleus
        fixed_pro = crop_fixed_box(pro_img, center, TARGET_SIZE)  # crop protein

        # ===== 3) Crop and save nuc_mask (converting to a 0/1 binary mask is more common) =====
        nuc_bin_mask = (nuc_masks == nuc_id).astype(np.uint8)  # 0/1
        fixed_mask = crop_fixed_box(nuc_bin_mask, center, TARGET_SIZE)

        # Save as npy files
        nuc_path = os.path.join(nuc_out_dir, f"{protein_name}_{img_idx}_{nuc_id}_nuc.npy")
        pro_path = os.path.join(pro_out_dir, f"{protein_name}_{img_idx}_{nuc_id}_pro.npy")
        msk_path = os.path.join(mask_out_dir, f"{protein_name}_{img_idx}_{nuc_id}_mask.npy")
        np.save(nuc_path, fixed_nuc.astype(np.float32))
        np.save(pro_path, fixed_pro.astype(np.float32))
        np.save(msk_path, fixed_mask.astype(np.uint8))
        saved_pairs += 1

        # If requested, save a preview image for the first pair
        if preview_path is not None and not preview_created:
            visualize_cropped_cell(fixed_nuc, fixed_pro, nuc_id, preview_path)
            preview_created = True

    return saved_pairs, preview_created


def process_protein_folder(protein_name: str, folder_path: str, args, gpu: bool) -> int:
    """Process all tif files in a single protein folder.

    Args:
        protein_name: protein name (without the ENSG part)
        folder_path: full path to the protein folder
        args: command-line arguments
        gpu: whether to use the GPU

    Returns:
        The number of successfully processed nucleus-protein pairs
    """
    # Prepare output directories
    nuc_out_dir = os.path.join(args.crop_out_dir, protein_name, "nuc")
    pro_out_dir = os.path.join(args.crop_out_dir, protein_name, "pro")
    mask_out_dir = os.path.join(args.crop_out_dir, protein_name, "mask")
    os.makedirs(nuc_out_dir, exist_ok=True)
    os.makedirs(pro_out_dir, exist_ok=True)
    os.makedirs(mask_out_dir, exist_ok=True)

    # Get all tif files
    tif_files = sorted(glob.glob(os.path.join(folder_path, "*.tif")))
    if not tif_files:
        print(f"  Warning: no tif files found in {folder_path}")
        return 0

    print(f"  Processing {len(tif_files)} tif files")

    # Create a preview path (created only for the first processed cell pair)
    preview_path = os.path.join(args.crop_out_dir, f"{protein_name}_preview.png")
    preview_done = False

    total_saved = 0

    # Process each tif file
    for idx, tif_path in enumerate(tif_files):
        try:
            img = tifffile.imread(tif_path)  # read the tif image
        except Exception as e:
            print(f"    Failed to read {tif_path}: {e}")
            continue

        # Expected shape is (Z, 2, H, W)
        if img.ndim != 4 or img.shape[1] != 2:
            print(f"    Skipping {tif_path}: unexpected shape {img.shape}")
            continue

        pairs, created = process_image(
            img,
            protein_name,
            idx,
            args,
            gpu,
            nuc_out_dir,
            pro_out_dir,
            mask_out_dir,
            preview_path if not preview_done else None,
        )

        if created:
            print(f"    Preview saved to {preview_path}")
            preview_done = True

        print(f"    File {idx}: saved {pairs} pairs")
        total_saved += pairs

    return total_saved


def main():
    """Main function"""
    args = parse_args()

    # Set the GPU (must be done before importing torch/cellpose)
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu_id)
    print(f">>> Using GPU {args.gpu_id}")

    # Determine Cellpose GPU availability
    gpu = core.use_gpu()
    print(f">>> GPU activated? {gpu}")

    # Read the protein names
    all_protein_names = read_protein_names(args.names_file)

    # Ensure the indices are within a valid range
    if args.start_idx < 0 or args.end_idx >= len(all_protein_names) or args.start_idx > args.end_idx:
        print(f"Error: invalid index range. Valid range is 0-{len(all_protein_names)-1}, "
              f"provided range is {args.start_idx}-{args.end_idx}")
        sys.exit(1)

    # Select the protein names within the specified range
    selected_proteins = all_protein_names[args.start_idx:args.end_idx+1]
    print(f"Will process {len(selected_proteins)} proteins, index range {args.start_idx}-{args.end_idx}")

    # Create the output root directory
    os.makedirs(args.crop_out_dir, exist_ok=True)

    # Process each protein
    processed_count = 0
    successful_count = 0

    for protein_name in selected_proteins:
        processed_count += 1
        # Find the actual folder name (the full folder name with the ENSG number)
        actual_folder = find_protein_folder(protein_name, args.raw_data_path)

        if not actual_folder:
            print(f"Warning: could not find a folder for protein '{protein_name}', skipping")
            continue

        print(f"Processing {protein_name} (folder: {actual_folder})")

        # Get the full folder path
        folder_path = os.path.join(args.raw_data_path, actual_folder)

        try:
            # Process the folder directly, without creating temporary folders or symlinks
            saved_pairs = process_protein_folder(protein_name, folder_path, args, gpu)

            if saved_pairs > 0:
                successful_count += 1
                print(f"Successfully processed {protein_name}, saved {saved_pairs} nucleus-protein pairs")
            else:
                print(f"Warning: processing {protein_name} did not produce any paired data")

        except Exception as e:
            print(f"Error: an exception occurred while processing {protein_name}: {e}")
            # Uncomment the lines below for more detailed error information
            # import traceback
            # print(traceback.format_exc())

    print(f"Batch processing complete. Successfully processed {successful_count}/{processed_count} proteins.")


if __name__ == "__main__":
    main()
