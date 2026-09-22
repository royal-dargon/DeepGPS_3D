#!/usr/bin/env python3
"""
DeepGPS-3D preprocessing script for a single protein.
Adapted from split_pairs.py to allow specifying a single protein folder and a custom output name.

Usage example:
    python process_single_protein.py \
        --protein_path /path/to/raw_data/PROTEIN_FOLDER \
        --output_name PROTEIN_NAME \
        --output_base_dir /path/to/output
"""

import os
import glob
import argparse
from typing import Optional, Tuple
import numpy as np
import tifffile
from cellpose import core
import matplotlib.pyplot as plt
from skimage.exposure import rescale_intensity
from matplotlib.colors import ListedColormap
from matplotlib import cm
import random

# Import utility functions
from process_data.utils.segmentation import segment_nuclei, segment_protein
from process_data.utils.matching import get_cell_centroids, match_nuclei_to_protein
from process_data.utils.data_processing import crop_fixed_box
from process_data.utils.visualization import visualize_cropped_cell

# Fixed crop size (depth, height, width)
TARGET_SIZE = (64, 144, 144)


def parse_args():
    """Parse command-line arguments"""
    parser = argparse.ArgumentParser(
        description="Process a single protein: segment nuclei and protein, crop matching regions, and save as npy files")
    parser.add_argument(
        "--protein_path",
        type=str,
        required=True,
        help="Path to the protein folder containing *.tif stacks")
    parser.add_argument(
        "--output_name",
        type=str,
        required=True,
        help="Output folder name (usually the protein name)")
    parser.add_argument(
        "--output_base_dir",
        type=str,
        required=True,
        help="Base output directory")
    parser.add_argument(
        "--projections_dir",
        type=str,
        default=".",
        help="Directory to save projection images, defaults to the current directory")
    parser.add_argument(
        "--diameter_nuc",
        type=int,
        default=100,
        help="Cellpose diameter parameter for nucleus segmentation")
    parser.add_argument(
        "--diameter_pro",
        type=int,
        default=100,
        help="Cellpose diameter parameter for protein segmentation")
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Whether to generate preview images")
    parser.add_argument(
        "--projection_method",
        type=str,
        default="max",
        choices=["max", "mean"],
        help="Projection method: max=maximum intensity projection, mean=mean intensity projection")
    parser.add_argument(
        "--raw_projections_only",
        action="store_true",
        help="Whether to only generate raw data projections without segmentation and cropping")
    parser.add_argument(
        "--visualize_masks",
        action="store_true",
        help="Whether to visualize the segmentation masks",
        default=True)
    return parser.parse_args()


def create_projections(volume, method="max"):
    """Create projection images along three dimensions.

    Args:
        volume: 3D numpy array
        method: 'max' maximum intensity projection or 'mean' mean intensity projection

    Returns:
        Three projection images: XY, YZ, XZ
    """
    # Ensure the correct projection method is used
    if method == "max":
        proj_func = np.max
    else:  # mean
        proj_func = np.mean

    # Create projections along three dimensions
    xy_proj = proj_func(volume, axis=0)  # projection along Z (XY plane)
    yz_proj = proj_func(volume, axis=2)  # projection along X (YZ plane)
    xz_proj = proj_func(volume, axis=1)  # projection along Y (XZ plane)

    # Normalize the projections for visualization
    xy_proj = rescale_intensity(xy_proj, out_range='uint8').astype(np.uint8)
    yz_proj = rescale_intensity(yz_proj, out_range='uint8').astype(np.uint8)
    xz_proj = rescale_intensity(xz_proj, out_range='uint8').astype(np.uint8)

    return xy_proj, yz_proj, xz_proj


def create_mask_projections(mask_volume, method="max"):
    """Create projection images of a mask along three dimensions.

    Args:
        mask_volume: 3D mask array, each object having a unique ID
        method: 'max' maximum intensity projection or 'mean' mean intensity projection

    Returns:
        Three projection images: XY, YZ, XZ
    """
    # Ensure the correct projection method is used
    if method == "max":
        proj_func = np.max
    else:  # mean
        proj_func = np.mean

    # Create projections along three dimensions
    xy_proj = proj_func(mask_volume, axis=0)  # projection along Z (XY plane)
    yz_proj = proj_func(mask_volume, axis=2)  # projection along X (YZ plane)
    xz_proj = proj_func(mask_volume, axis=1)  # projection along Y (XZ plane)

    # Masks do not need normalization; keep the original label values
    return xy_proj, yz_proj, xz_proj


def save_projections(volume, output_path_prefix, method="max"):
    """Save projection images along three dimensions in a single combined figure.

    Args:
        volume: 3D numpy array
        output_path_prefix: output file path prefix
        method: projection method
    """
    xy_proj, yz_proj, xz_proj = create_projections(volume, method)

    # Create a combined figure containing the three projections
    plt.figure(figsize=(15, 5))

    # XY projection
    plt.subplot(1, 3, 1)
    plt.imshow(xy_proj, cmap='gray')
    plt.title('XY Projection (Z-axis view)', fontsize=12)
    plt.axis('off')

    # YZ projection
    plt.subplot(1, 3, 2)
    plt.imshow(yz_proj, cmap='gray')
    plt.title('YZ Projection (X-axis view)', fontsize=12)
    plt.axis('off')

    # XZ projection
    plt.subplot(1, 3, 3)
    plt.imshow(xz_proj, cmap='gray')
    plt.title('XZ Projection (Y-axis view)', fontsize=12)
    plt.axis('off')

    plt.tight_layout()
    plt.savefig(f"{output_path_prefix}_projections.png", dpi=150, bbox_inches='tight')
    plt.close()


def save_mask_projections(mask_volume, output_path_prefix, method="max"):
    """Save projection images of a mask along three dimensions.

    Args:
        mask_volume: 3D mask array
        output_path_prefix: output file path prefix
        method: projection method
    """
    xy_proj, yz_proj, xz_proj = create_mask_projections(mask_volume, method)

    # Get the unique object IDs
    ids = np.unique(mask_volume)
    ids = ids[ids > 0]  # exclude the background (0)

    # Create a random colormap
    num_ids = len(ids) + 1  # add 1 for the background
    random.seed(42)  # fix the random seed to ensure consistent colors
    colors = [(random.random(), random.random(), random.random()) for _ in range(num_ids)]
    colors[0] = (0, 0, 0)  # background is black
    cmap = ListedColormap(colors)

    # Create a combined figure containing the three projections
    plt.figure(figsize=(15, 5))

    # XY mask projection
    plt.subplot(1, 3, 1)
    plt.imshow(xy_proj, cmap=cmap, interpolation='nearest')
    plt.title('XY Mask Projection (Z-axis view)', fontsize=12)
    plt.axis('off')

    # YZ mask projection
    plt.subplot(1, 3, 2)
    plt.imshow(yz_proj, cmap=cmap, interpolation='nearest')
    plt.title('YZ Mask Projection (X-axis view)', fontsize=12)
    plt.axis('off')

    # XZ mask projection
    plt.subplot(1, 3, 3)
    plt.imshow(xz_proj, cmap=cmap, interpolation='nearest')
    plt.title('XZ Mask Projection (Y-axis view)', fontsize=12)
    plt.axis('off')

    plt.tight_layout()
    plt.savefig(f"{output_path_prefix}_mask_projections.png", dpi=150, bbox_inches='tight')
    plt.close()


def save_raw_projections(img, protein_name, img_idx, projections_dir, method="max"):
    """Save projections of the raw data.

    Args:
        img: numpy array of shape (Z, 2, H, W)
        protein_name: protein name
        img_idx: image index
        projections_dir: directory to save projections
        method: projection method
    """
    # Split the channels
    nuc_img = img[:, 0, :, :]  # nucleus channel
    pro_img = img[:, 1, :, :]  # protein channel

    # Generate projections for the raw data
    nuc_prefix = os.path.join(projections_dir, f"{protein_name}_{img_idx}_nuc")
    pro_prefix = os.path.join(projections_dir, f"{protein_name}_{img_idx}_pro")

    save_projections(nuc_img, nuc_prefix, method)
    save_projections(pro_img, pro_prefix, method)

    print(f"  Saved projections: {os.path.basename(nuc_prefix)}_projections.png and {os.path.basename(pro_prefix)}_projections.png")


def process_image(img: np.ndarray, protein_name: str, img_idx: int, args, gpu: bool,
                  nuc_out_dir: Optional[str], pro_out_dir: Optional[str],
                  preview_path: Optional[str] = None) -> Tuple[int, bool]:
    """Process a single 4D image stack and save the cropped paired data.

    Args:
        img: numpy array of shape (Z, 2, H, W)
        protein_name: current protein identifier
        img_idx: index of the tif file within the protein folder
        args: parsed command-line arguments
        gpu: whether to use the GPU for Cellpose processing
        nuc_out_dir: output directory for nucleus crops, may be None
        pro_out_dir: output directory for protein crops, may be None
        preview_path: path to save the preview image of the first pair

    Returns:
        The number of saved nucleus-protein pairs and a flag indicating whether a preview image was created
    """
    # First, save projections of the raw data
    save_raw_projections(img, protein_name, img_idx, args.projections_dir, args.projection_method)

    # If only raw projections are needed, exit
    if args.raw_projections_only:
        return 0, False

    # Split channels (expected channel dimension = 1)
    nuc_img = img[:, 0, :, :]  # nucleus channel
    pro_img = img[:, 1, :, :]  # protein channel

    # Run segmentation
    nuc_masks, *_ = segment_nuclei(nuc_img, diameter=args.diameter_nuc, gpu=gpu)  # nucleus segmentation
    pro_masks, *_ = segment_protein(pro_img, diameter=args.diameter_pro, gpu=gpu)  # protein segmentation

    # Visualize projections of the segmentation masks
    if args.visualize_masks:
        nuc_mask_prefix = os.path.join(args.projections_dir, f"{protein_name}_{img_idx}_nuc_mask")
        pro_mask_prefix = os.path.join(args.projections_dir, f"{protein_name}_{img_idx}_pro_mask")
        save_mask_projections(nuc_masks, nuc_mask_prefix, args.projection_method)
        save_mask_projections(pro_masks, pro_mask_prefix, args.projection_method)
        print(f"  Saved mask projections: {os.path.basename(nuc_mask_prefix)}_mask_projections.png and {os.path.basename(pro_mask_prefix)}_mask_projections.png")

    # Extract valid IDs
    nuc_ids = np.unique(nuc_masks)
    nuc_ids = nuc_ids[nuc_ids > 0]  # filter out the background (ID=0)
    pro_ids = np.unique(pro_masks)
    pro_ids = pro_ids[pro_ids > 0]  # filter out the background (ID=0)

    if len(nuc_ids) == 0 or len(pro_ids) == 0:
        return 0, False  # could not find nuclei or protein

    # Compute centroids and get the mapping
    nuc_centroids = get_cell_centroids(nuc_masks, nuc_ids)  # get nucleus centroids
    pro_centroids = get_cell_centroids(pro_masks, pro_ids)  # get protein centroids
    nuc_to_pro_map = match_nuclei_to_protein(nuc_centroids, pro_centroids)  # match nuclei to protein

    saved_pairs = 0
    preview_created = False
    for nuc_id, pro_id in nuc_to_pro_map.items():
        center = nuc_centroids[nuc_id]  # center on the nucleus centroid

        # Crop a fixed-size cube around the nucleus centroid
        fixed_nuc = crop_fixed_box(nuc_img, center, TARGET_SIZE)  # crop nucleus
        fixed_pro = crop_fixed_box(pro_img, center, TARGET_SIZE)  # crop protein

        # Define the filename prefix
        file_prefix = f"{protein_name}_{img_idx}_{nuc_id}"

        # Save as npy files (if the directories are not None)
        if nuc_out_dir is not None and pro_out_dir is not None:
            nuc_path = os.path.join(nuc_out_dir, f"{file_prefix}_nuc.npy")
            pro_path = os.path.join(pro_out_dir, f"{file_prefix}_pro.npy")
            np.save(nuc_path, fixed_nuc.astype(np.float32))
            np.save(pro_path, fixed_pro.astype(np.float32))

        saved_pairs += 1

        # If requested, save a preview image for the first pair
        if preview_path is not None and not preview_created:
            visualize_cropped_cell(fixed_nuc, fixed_pro, nuc_id, preview_path)
            preview_created = True

    return saved_pairs, preview_created


def main():
    """Main function"""
    args = parse_args()

    # Determine Cellpose GPU availability
    gpu = core.use_gpu()
    print(f">>> GPU activated? {gpu}")

    # Prepare output directories
    os.makedirs(args.projections_dir, exist_ok=True)  # ensure the projections directory exists

    if not args.raw_projections_only:
        output_base = os.path.join(args.output_base_dir, args.output_name)
        nuc_out_dir = os.path.join(output_base, "nuc")  # nucleus output directory
        pro_out_dir = os.path.join(output_base, "pro")  # protein output directory
        os.makedirs(nuc_out_dir, exist_ok=True)
        os.makedirs(pro_out_dir, exist_ok=True)
    else:
        nuc_out_dir = None
        pro_out_dir = None
        print("Generating raw data projections only, skipping segmentation and cropping steps")

    # Get the list of tif files
    tif_files = sorted(glob.glob(os.path.join(args.protein_path, "*.tif")))
    if not tif_files:
        print(f"Error: no .tif files found in {args.protein_path}")
        return

    print(f"Processing {args.output_name}: found {len(tif_files)} files")

    # Prepare the preview path
    preview_path = None
    if args.preview and not args.raw_projections_only:
        preview_dir = os.path.join(args.output_base_dir, "previews")
        os.makedirs(preview_dir, exist_ok=True)
        preview_path = os.path.join(preview_dir, f"{args.output_name}_preview.png")

    total_saved = 0
    for idx, tif_path in enumerate(tif_files):
        try:
            print(f"  Reading {tif_path}")
            img = tifffile.imread(tif_path)  # read the tif image
        except Exception as e:
            print(f"  Failed to read {tif_path}: {e}")
            continue

        # Expected shape is (Z, 2, H, W)
        if img.ndim != 4 or img.shape[1] != 2:
            print(f"  Skipping {tif_path}: unexpected shape {img.shape}")
            continue

        pairs, created = process_image(
            img,
            args.output_name,
            idx,
            args,
            gpu,
            nuc_out_dir,
            pro_out_dir,
            preview_path if idx == 0 else None,  # only create a preview for the first file
        )
        if created:
            print(f"  Preview saved to {preview_path}")

        if not args.raw_projections_only:
            print(f"  File {idx}: saved {pairs} pairs")
            total_saved += pairs

    if not args.raw_projections_only:
        print(f"Done. Total nucleus-protein pairs saved: {total_saved}")
    print(f"Projection images saved to: {os.path.abspath(args.projections_dir)}")


if __name__ == "__main__":
    main()

# python process_single_protein.py \
#   --protein_path /path/to/raw_data/DCP1A_ENSG00000272886 \
#   --output_name DCP1A \
#   --output_base_dir /path/to/output \
#   --raw_projections_only
