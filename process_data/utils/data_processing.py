"""
Data processing functions.
"""

import os
import numpy as np
import tifffile
import cv2
from skimage import morphology
from scipy.ndimage import binary_dilation, zoom
import glob
from multiprocessing import Pool, cpu_count

def load_images(file_paths):
    """
    Load image files.

    Args:
        file_paths: list of image file paths

    Returns:
        List of loaded images
    """
    images = []
    for path in file_paths:
        img = tifffile.imread(path)
        images.append(img)
    return images

def save_channels(images, nuclei_dir, protein_dir, filename_template, filename_template_pro):
    """
    Split and save the nucleus and protein channels.

    Args:
        images: list of images
        nuclei_dir: directory to save the nucleus channel
        protein_dir: directory to save the protein channel
        filename_template: filename template
    """
    for i, img in enumerate(images, start=1):
        nuc_filename = os.path.join(nuclei_dir, filename_template.format(i))
        pro_filename = os.path.join(protein_dir, filename_template_pro.format(i))

        # Save the nucleus channel image (nucleus is channel 0)
        tifffile.imwrite(nuc_filename, img[:, 0, :, :])

        # Save the protein channel image (protein is channel 1)
        tifffile.imwrite(pro_filename, img[:, 1, :, :])

    print("All image channels have been saved!")

def crop_fixed_box(image, center, target_size=(64, 144, 144)):
    """
    Crop a sub-volume of the target size from the image around a given center point.

    Dimension handling strategy:
    - H(y) and W(x) dimensions: no zero padding allowed; must be adjusted within the original image bounds
    - D(z) dimension: zero padding to the target size is allowed

    Args:
        image: original 3D image (depth, height, width)
        center: crop center point (z, y, x)
        target_size: target size (target_depth, target_height, target_width)

    Returns:
        Cropped image with a fixed size of target_size
    """
    target_d, target_h, target_w = target_size
    center_z, center_y, center_x = [int(round(c)) for c in center]

    # ===== H(y) and W(x) dimensions: no zero padding; adjust within the original image bounds =====
    start_y = center_y - target_h // 2
    if start_y < 0:
        start_y = 0
    if start_y + target_h > image.shape[1]:
        start_y = image.shape[1] - target_h

    start_x = center_x - target_w // 2
    if start_x < 0:
        start_x = 0
    if start_x + target_w > image.shape[2]:
        start_x = image.shape[2] - target_w

    end_y = start_y + target_h
    end_x = start_x + target_w

    # ===== D(z) dimension: zero padding allowed =====
    start_z = center_z - target_d // 2
    end_z = start_z + target_d

    # Extract the H and W region (ensuring it stays within the original image bounds)
    extracted_hw = image[:, start_y:end_y, start_x:end_x]

    # Compute the actual extraction range along the D dimension
    extract_start_z = max(0, start_z)
    extract_end_z = min(image.shape[0], end_z)

    # Extract the actual data along the D dimension
    extracted_d = extracted_hw[extract_start_z:extract_end_z, :, :]

    # If the D dimension is smaller than the target size, pad with zeros
    if extracted_d.shape[0] < target_d:
        pad_d = target_d - extracted_d.shape[0]

        # Compute the amount to pad before and after
        if start_z < 0:
            # Center point near the front boundary, pad at the front
            pad_before = pad_d
            pad_after = 0
        elif end_z > image.shape[0]:
            # Center point near the back boundary, pad at the back
            pad_before = 0
            pad_after = pad_d
        else:
            # Normal case, pad evenly
            pad_before = pad_d // 2
            pad_after = pad_d - pad_before

        # Pad with zeros
        extracted = np.pad(
            extracted_d,
            ((pad_before, pad_after), (0, 0), (0, 0)),
            mode="constant",
            constant_values=0
        )
    else:
        extracted = extracted_d

    return extracted

def crop_adaptive_box(image, mask, center, padding=10, max_size=(64, 256, 256)):
    """
    Adaptively crop an image based on the mask and center point, avoiding black borders.

    Args:
        image: original 3D image (depth, height, width)
        mask: cell mask (binary, marks the region to crop)
        center: crop center point (z, y, x)
        padding: number of border padding pixels
        max_size: maximum allowed size (max_depth, max_height, max_width)

    Returns:
        Adaptively cropped image
    """
    # Get the bounds of the non-zero (cell) region of the mask
    if mask.sum() > 0:  # ensure the mask is not empty
        z_indices, y_indices, x_indices = np.where(mask > 0)
        min_z, max_z = z_indices.min(), z_indices.max()
        min_y, max_y = y_indices.min(), y_indices.max()
        min_x, max_x = x_indices.min(), x_indices.max()
    else:
        # If the mask is empty, fall back to fixed-size cropping
        center_z, center_y, center_x = [int(round(c)) for c in center]
        min_z, max_z = center_z - 16, center_z + 16  # default depth range of 32 pixels
        min_y, max_y = center_y - 48, center_y + 48  # default height range of 96 pixels
        min_x, max_x = center_x - 48, center_x + 48  # default width range of 96 pixels

    # Add border padding
    min_z = max(0, min_z - padding)
    max_z = min(image.shape[0] - 1, max_z + padding)
    min_y = max(0, min_y - padding)
    max_y = min(image.shape[1] - 1, max_y + padding)
    min_x = max(0, min_x - padding)
    max_x = min(image.shape[2] - 1, max_x + padding)

    # Compute the crop region size
    crop_depth = max_z - min_z + 1
    crop_height = max_y - min_y + 1
    crop_width = max_x - min_x + 1

    # Ensure it does not exceed the maximum allowed size
    if crop_depth > max_size[0]:
        # Center-adjust the depth
        center_z = (min_z + max_z) // 2
        min_z = center_z - max_size[0] // 2
        max_z = min_z + max_size[0] - 1

    if crop_height > max_size[1]:
        # Center-adjust the height
        center_y = (min_y + max_y) // 2
        min_y = center_y - max_size[1] // 2
        max_y = min_y + max_size[1] - 1

    if crop_width > max_size[2]:
        # Center-adjust the width
        center_x = (min_x + max_x) // 2
        min_x = center_x - max_size[2] // 2
        max_x = min_x + max_size[2] - 1

    # Perform the crop
    cropped = image[min_z:max_z+1, min_y:max_y+1, min_x:max_x+1]

    return cropped, (min_z, max_z, min_y, max_y, min_x, max_x)

def extract_with_expanded_mask(image, mask, selem):
    """
    Extract a cell from the original image using an expanded mask.

    Args:
        image: original image
        mask: cell mask
        selem: morphological structuring element

    Returns:
        Extracted cell image
    """
    # Expand the mask
    expanded_mask = expand_mask(mask, selem)

    # Extract the image using the expanded mask
    extracted = image * expanded_mask

    return extracted

def expand_mask(mask, selem):
    """
    Dilate the given binary mask.

    Args:
        mask: binary mask
        selem: morphological structuring element

    Returns:
        Expanded mask
    """
    mask_bin = (mask > 0).astype(np.uint8)
    expanded = binary_dilation(mask_bin, structure=selem)
    return expanded.astype(np.uint8)

def normalize_image_opencv(img, norm_range=(0, 1)):
    """
    Normalize an image to a given range using OpenCV.

    Args:
        img: input image
        norm_range: normalization range (min, max)

    Returns:
        Normalized image
    """
    img = img.astype(np.float32)
    normalized = cv2.normalize(img, None, alpha=norm_range[0], beta=norm_range[1],
                              norm_type=cv2.NORM_MINMAX)
    return normalized

def prepare_dataset(nuc_dir, pro_dir, norm_range=(0, 1), target_shape=(64, 144, 144)):
    """
    Prepare and normalize the dataset, unifying image sizes.

    Args:
        nuc_dir: nucleus channel image directory
        pro_dir: protein channel image directory
        norm_range: normalization range
        target_shape: target size; all images will be resized to this size

    Returns:
        image_ids, cropped_nuclei, cropped_protein
    """
    # Use glob to get the list of all files
    nuc_files = sorted(glob.glob(os.path.join(nuc_dir, "*.tiff")))
    pro_files = sorted(glob.glob(os.path.join(pro_dir, "*.tiff")))

    # Store Image_IDs and image data
    image_ids = []
    cropped_nuclei = []
    cropped_protein = []

    # Process nucleus and protein images
    for nuc_path, pro_path in zip(nuc_files, pro_files):
        # Extract the image ID
        base = os.path.basename(nuc_path)
        parts = base.split('_')
        image_id = '_'.join(parts[:3])  # extract Image_ID (ANKRD17_img#_cid#)

        # Load the images
        nuc_img = tifffile.imread(nuc_path).astype(np.float32)
        pro_img = tifffile.imread(pro_path).astype(np.float32)

        # Resize the images to a unified size
        try:
            # If the image is already the target size, skip resizing
            if nuc_img.shape != target_shape:
                # Compute the zoom factors
                zoom_factors = [t/s for t, s in zip(target_shape, nuc_img.shape)]
                # Resize the nucleus image
                nuc_img = zoom(nuc_img, zoom_factors, order=1)  # order=1 is linear interpolation

            if pro_img.shape != target_shape:
                # Compute the zoom factors
                zoom_factors = [t/s for t, s in zip(target_shape, pro_img.shape)]
                # Resize the protein image
                pro_img = zoom(pro_img, zoom_factors, order=1)

            # Normalize
            nuc_img = normalize_image_opencv(nuc_img, norm_range)
            pro_img = normalize_image_opencv(pro_img, norm_range)

            # Store the results
            image_ids.append(image_id)
            cropped_nuclei.append(nuc_img)
            cropped_protein.append(pro_img)
        except Exception as e:
            print(f"Error while processing image {image_id}: {e}")
            continue

    # Convert to NumPy arrays
    image_ids = np.array(image_ids)
    cropped_nuclei = np.array(cropped_nuclei)  # stores nucleus images
    cropped_protein = np.array(cropped_protein)  # stores protein images

    print(f"Resized data shape: {cropped_nuclei.shape}")

    return image_ids, cropped_nuclei, cropped_protein
