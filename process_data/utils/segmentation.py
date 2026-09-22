"""
Cell segmentation functions.
"""

import os
import numpy as np
from skimage import morphology
import tifffile
from cellpose import denoise
from multiprocessing import Pool, cpu_count

def segment_nuclei(nuc_img, diameter=100, gpu=True):
    """
    Segment nuclei with Cellpose (with denoising).

    Args:
        nuc_img: nucleus image
        diameter: diameter parameter
        gpu: whether to use the GPU

    Returns:
        nuc_masks, flows, styles, diams
    """
    # Build the full path to the restoration model
    project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_dir = os.path.join(project_dir, "cellpose_models")
    denoise_model_path = os.path.join(model_dir, "denoise_nuclei")

    # Create and run the Cellpose model (with denoising)
    nuc_model = denoise.CellposeDenoiseModel(
        gpu=gpu,
        model_type='nuclei',
        restore_type='denoise_nuclei',
        pretrained_model=denoise_model_path
    )

    print('Running cellpose 3D segmentation (denoise) => generating nucleus masks')
    nuc_masks, flows, styles, diams = nuc_model.eval(nuc_img, diameter=diameter, channels=[0,0], do_3D=True)

    return nuc_masks, flows, styles, diams

def segment_protein(pro_img, diameter=120, gpu=True):
    """
    Segment protein with Cellpose (with deblurring).

    Args:
        pro_img: protein image
        diameter: diameter parameter
        gpu: whether to use the GPU

    Returns:
        pro_masks, flows, styles, diams
    """
    # Build the full path to the restoration model
    project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_dir = os.path.join(project_dir, "cellpose_models")
    deblur_model_path = os.path.join(model_dir, "deblur_cyto3")

    # Create and run the Cellpose model (with deblurring)
    pro_model = denoise.CellposeDenoiseModel(
        gpu=gpu,
        model_type='cyto3',
        restore_type='deblur_cyto3',
        pretrained_model=deblur_model_path
    )

    print('Running cellpose 3D segmentation (deblur) => generating protein masks')
    pro_masks, flows, styles, diams = pro_model.eval(pro_img, diameter=diameter, channels=[0,0], do_3D=True)

    return pro_masks, flows, styles, diams

def get_boundary_3d(mask):
    """
    Compute the spherical boundary of a 3D mask.

    Args:
        mask: 3D mask

    Returns:
        Boundary mask
    """
    # Ensure the mask is binary
    mask = (mask > 0).astype(np.uint8)

    # 3D morphological dilation (using a spherical structuring element)
    dilated = morphology.dilation(mask, morphology.ball(1))

    # Boundary = dilated result - original mask
    boundary = dilated - mask
    return boundary

def process_single_cell(args):
    """
    Process a single cell.

    Args:
        args: (cid, nuc_masks, pro_masks, nuc_to_pro_map, nuc_img, pro_img,
               nuc_centroids, selem, target_size, nuc_out_dir, pro_out_dir,
               nuc_template, pro_template)

    Returns:
        Processing result message
    """
    # try:
    (cid, nuc_masks, pro_masks, nuc_to_pro_map, nuc_img, pro_img,
        nuc_centroids, selem, target_size, nuc_out_dir, pro_out_dir,
        nuc_template, pro_template, img_idx) = args

    from utils.data_processing import crop_fixed_box, extract_with_expanded_mask

    # Extract the corresponding nucleus mask
    cell_mask_nuc = (nuc_masks == cid).astype(np.uint8)
    # Extract the nucleus from the raw image using the expanded mask
    extracted_nuc = extract_with_expanded_mask(nuc_img, cell_mask_nuc, selem)

    # The protein mask corresponds to the nucleus mask (after matching)
    if cid not in nuc_to_pro_map:
        return f"Cell {cid} has no matching protein region"

    cell_mask_pro = (pro_masks == nuc_to_pro_map[cid]).astype(np.uint8)
    extracted_pro = extract_with_expanded_mask(pro_img, cell_mask_pro, selem)

    # Nucleus centroid in the full image
    center = nuc_centroids[cid]

    # Crop the extracted image to a fixed size (centered on the relative center)
    # print(extracted_nuc.shape, extracted_pro.shape, "I see 2")
    fixed_nuc = crop_fixed_box(extracted_nuc, center, target_size)
    fixed_pro = crop_fixed_box(extracted_pro, center, target_size)

    # Save the results
    nuc_save_path = os.path.join(nuc_out_dir, nuc_template.format(img_idx, cid))
    pro_save_path = os.path.join(pro_out_dir, pro_template.format(img_idx, cid))
    os.makedirs(nuc_out_dir, exist_ok=True)
    os.makedirs(pro_out_dir, exist_ok=True)
    tifffile.imwrite(nuc_save_path, fixed_nuc.astype(np.float32))
    tifffile.imwrite(pro_save_path, fixed_pro.astype(np.float32))

    return f"Successfully processed cell {cid}"
    # except Exception as e:
    #     return f"Error while processing cell {cid}: {e}"

def process_cells_parallel(selected_ids, nuc_masks, pro_masks, nuc_to_pro_map, nuc_img, pro_img,
                          nuc_centroids, selem, target_size, nuc_out_dir, pro_out_dir,
                          nuc_template, pro_template, img_idx):
    """
    Process multiple cells in parallel.

    Args:
        selected_ids: list of selected cell IDs
        nuc_masks: nucleus masks
        pro_masks: protein masks
        nuc_to_pro_map: nucleus-to-protein mapping
        nuc_img: nucleus image
        pro_img: protein image
        nuc_centroids: dict of nucleus centroids
        selem: morphological structuring element
        target_size: target size
        nuc_out_dir: nucleus output directory
        pro_out_dir: protein output directory
        nuc_template: nucleus filename template
        pro_template: protein filename template
        img_idx: image index

    Returns:
        List of processing results
    """
    # Get the number of CPU cores
    num_workers = min(len(selected_ids), cpu_count())
    print(f"Using {num_workers} worker processes for parallel processing")

    # Prepare the arguments
    args_list = [(cid, nuc_masks, pro_masks, nuc_to_pro_map, nuc_img, pro_img,
                 nuc_centroids, selem, target_size, nuc_out_dir, pro_out_dir,
                 nuc_template, pro_template, img_idx) for cid in selected_ids]

    # Process in parallel
    with Pool(processes=num_workers) as pool:
        results = pool.map(process_single_cell, args_list)

    return results


# Variant that relies on nucleus segmentation
def process_single_cell_with_nuc(args):
    """
    Process a single cell.

    Args:
        args: (cid, nuc_masks, pro_masks, nuc_to_pro_map, nuc_img, pro_img,
               nuc_centroids, selem, target_size, nuc_out_dir, pro_out_dir,
               nuc_template, pro_template)

    Returns:
        Processing result message
    """
    # try:
    (cid, nuc_masks, pro_masks, nuc_to_pro_map, nuc_img, pro_img,
        nuc_centroids, selem, target_size, nuc_out_dir, pro_out_dir,
        nuc_template, pro_template, img_idx) = args

    from utils.data_processing import crop_fixed_box, extract_with_expanded_mask

    # Extract the corresponding nucleus mask
    cell_mask_nuc = (nuc_masks == cid).astype(np.uint8)
    # Extract the nucleus from the raw image using the expanded mask
    extracted_nuc = extract_with_expanded_mask(nuc_img, cell_mask_nuc, selem)

    # The protein mask corresponds to the nucleus mask (after matching)
    if cid not in nuc_to_pro_map:
        return f"Cell {cid} has no matching protein region"

    # cell_mask_pro = (pro_masks == nuc_to_pro_map[cid]).astype(np.uint8)
    # extracted_pro = extract_with_expanded_mask(pro_img, cell_mask_pro, selem)
    # Use the nucleus mask to extract the corresponding region from the protein image (spatial alignment)
    extracted_pro = extract_with_expanded_mask(pro_img, cell_mask_nuc, selem)  # key change

    # Nucleus centroid in the full image
    center = nuc_centroids[cid]

    # Crop the extracted image to a fixed size (centered on the relative center)
    # print(extracted_nuc.shape, extracted_pro.shape, "I see 2")
    fixed_nuc = crop_fixed_box(extracted_nuc, center, target_size)
    fixed_pro = crop_fixed_box(extracted_pro, center, target_size)

    # Save the results
    nuc_save_path = os.path.join(nuc_out_dir, nuc_template.format(img_idx, cid))
    pro_save_path = os.path.join(pro_out_dir, pro_template.format(img_idx, cid))
    os.makedirs(nuc_out_dir, exist_ok=True)
    os.makedirs(pro_out_dir, exist_ok=True)
    tifffile.imwrite(nuc_save_path, fixed_nuc.astype(np.float32))
    tifffile.imwrite(pro_save_path, fixed_pro.astype(np.float32))

    return f"Successfully processed cell {cid}"
    # except Exception as e:
    #     return f"Error while processing cell {cid}: {e}"


def process_cells_parallel_with_nuc(selected_ids, nuc_masks, pro_masks, nuc_to_pro_map, nuc_img, pro_img,
                          nuc_centroids, selem, target_size, nuc_out_dir, pro_out_dir,
                          nuc_template, pro_template, img_idx):
    """
    Process multiple cells in parallel.

    Args:
        selected_ids: list of selected cell IDs
        nuc_masks: nucleus masks
        pro_masks: protein masks
        nuc_to_pro_map: nucleus-to-protein mapping
        nuc_img: nucleus image
        pro_img: protein image
        nuc_centroids: dict of nucleus centroids
        selem: morphological structuring element
        target_size: target size
        nuc_out_dir: nucleus output directory
        pro_out_dir: protein output directory
        nuc_template: nucleus filename template
        pro_template: protein filename template
        img_idx: image index

    Returns:
        List of processing results
    """
    # Get the number of CPU cores
    num_workers = min(len(selected_ids), cpu_count())
    print(f"Using {num_workers} worker processes for parallel processing")

    # Prepare the arguments
    args_list = [(cid, nuc_masks, pro_masks, nuc_to_pro_map, nuc_img, pro_img,
                 nuc_centroids, selem, target_size, nuc_out_dir, pro_out_dir,
                 nuc_template, pro_template, img_idx) for cid in selected_ids]

    # Process in parallel
    with Pool(processes=num_workers) as pool:
        results = pool.map(process_single_cell_with_nuc, args_list)

    return results
