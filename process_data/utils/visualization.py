"""
Visualization functions.
"""

import numpy as np
import matplotlib.pyplot as plt
from cellpose import plot, utils

def visualize_max_projection(img, title="Max Projection", file_name="test.png"):
    """
    Visualize the maximum projection of a 3D image.

    Args:
        img: 3D image
        title: title
    """
    plt.figure(figsize=(10, 10))
    plt.subplot(131)
    plt.title(f'{title} - XY')
    plt.imshow(img.max(axis=0), cmap='gray')
    plt.subplot(132)
    plt.title(f'{title} - XZ')
    plt.imshow(img.max(axis=1), cmap='gray')
    plt.subplot(133)
    plt.title(f'{title} - YZ')
    plt.imshow(img.max(axis=2), cmap='gray')
    plt.savefig(file_name)

def visualize_mid_slices(img, title="Mid Slices", file_name="test.png"):
    """
    Visualize the middle slices of a 3D image.

    Args:
        img: 3D image
        title: title
    """
    plt.figure(figsize=(10, 10))
    plt.subplot(131)
    plt.title(f'{title} - XY')
    plt.imshow(img[img.shape[0]//2], cmap='gray')
    plt.subplot(132)
    plt.title(f'{title} - XZ')
    plt.imshow(img[:, img.shape[1]//2], cmap='gray')
    plt.subplot(133)
    plt.title(f'{title} - YZ')
    plt.imshow(img[:, :, img.shape[2]//2], cmap='gray')
    plt.savefig(file_name)

def visualize_segmentation(img, masks, planes=range(0, 101, 10), file_name="test.png"):
    """
    Visualize the segmentation result.

    Args:
        img: original image
        masks: segmentation mask
        planes: list of planes to display
    """
    plt.figure(figsize=(10, 8))
    for i, iplane in enumerate(planes):
        if i >= 12:  # limit to at most 12 subplots
            break

        img0 = plot.image_to_rgb(img[iplane].copy(), channels=[0, 0])

        plt.subplot(3, 4, i+1)
        outlines = utils.masks_to_outlines(masks[iplane])

        outX, outY = np.nonzero(outlines)

        imgout = img0.copy()
        imgout[outX, outY] = np.array([255, 75, 75])
        plt.imshow(imgout)
        plt.axis('off')
        plt.title(f'iplane = {iplane}')

    plt.tight_layout()
    plt.savefig(file_name)

def visualize_cell_boundaries(nuc_boundary, pro_boundary, nuc_id, file_name="test.png"):
    """
    Visualize cell boundaries.

    Args:
        nuc_boundary: nucleus boundary
        pro_boundary: protein boundary
        nuc_id: cell ID
    """
    plt.figure(figsize=(8, 4))
    plt.subplot(121)
    plt.imshow(nuc_boundary.max(axis=0), cmap='gray')
    plt.title(f"Cell No. {nuc_id} Nuclear Boundary (max projection)")
    plt.subplot(122)
    plt.imshow(pro_boundary.max(axis=0), cmap='gray')
    plt.title(f"Cell No. {nuc_id} Protein Boundary (max projection)")
    plt.savefig(file_name)

def visualize_cropped_cell(fixed_nuc, fixed_pro, cid, file_name):
    """
    Visualize the cropped cell.

    Args:
        fixed_nuc: cropped nucleus image
        fixed_pro: cropped protein image
        cid: cell ID
    """
    plt.figure(figsize=(8, 4))
    plt.subplot(121)
    plt.imshow(fixed_nuc.max(axis=0), cmap='gray')
    plt.title(f"Nucleus Cropped (ID {cid})")
    plt.subplot(122)
    plt.imshow(fixed_pro.max(axis=0), cmap='gray')
    plt.title(f"Protein Cropped (ID {cid})")
    # plt.show()
    plt.savefig(file_name)

def visualize_crop_in_context(original_nuc, original_pro, fixed_nuc, fixed_pro,
                             center, target_size, cid, file_name):
    """
    Visualize the crop region in the context of the original image, showing the nucleus center and surrounding tissue.

    Args:
        original_nuc: original nucleus image
        original_pro: original protein image
        fixed_nuc: cropped nucleus image
        fixed_pro: cropped protein image
        center: center coordinates (z, y, x)
        target_size: target size (depth, height, width)
        cid: cell ID
        file_name: output file name
    """
    # Create a large figure comparing the original and the crop
    fig = plt.figure(figsize=(16, 12))

    # Determine the crop bounds
    z, y, x = [int(round(c)) for c in center]
    d, h, w = target_size
    z_min, z_max = max(0, z - d//2), min(original_nuc.shape[0], z + d//2)
    y_min, y_max = max(0, y - h//2), min(original_nuc.shape[1], y + h//2)
    x_min, x_max = max(0, x - w//2), min(original_nuc.shape[2], x + w//2)

    # Maximum projection of the original image (XY direction)
    plt.subplot(2, 3, 1)
    plt.imshow(original_nuc.max(axis=0), cmap='gray')
    plt.plot([x_min, x_max, x_max, x_min, x_min],
             [y_min, y_min, y_max, y_max, y_min], 'r-')  # mark the crop region
    plt.plot(x, y, 'ro')  # mark the center point
    plt.title(f"Original Nucleus (ID {cid})")

    plt.subplot(2, 3, 2)
    plt.imshow(original_pro.max(axis=0), cmap='gray')
    plt.plot([x_min, x_max, x_max, x_min, x_min],
             [y_min, y_min, y_max, y_max, y_min], 'r-')
    plt.plot(x, y, 'ro')
    plt.title(f"Original Protein (ID {cid})")

    # Overlay view of the original nucleus and protein images
    plt.subplot(2, 3, 3)
    overlay = np.zeros((original_nuc.shape[1], original_nuc.shape[2], 3))
    nuc_proj = original_nuc.max(axis=0)
    pro_proj = original_pro.max(axis=0)

    if nuc_proj.max() > 0:  # normalize to avoid division by zero
        nuc_proj = nuc_proj / nuc_proj.max()
    if pro_proj.max() > 0:
        pro_proj = pro_proj / pro_proj.max()

    overlay[..., 0] = pro_proj  # red channel shows protein
    overlay[..., 1] = nuc_proj  # green channel shows nucleus

    plt.imshow(overlay)
    plt.plot([x_min, x_max, x_max, x_min, x_min],
             [y_min, y_min, y_max, y_max, y_min], 'y-')
    plt.plot(x, y, 'yo')
    plt.title(f"Overlay (Nuclear=green, Protein=red)")

    # Cropped image (maximum projection)
    plt.subplot(2, 3, 4)
    plt.imshow(fixed_nuc.max(axis=0), cmap='gray')
    plt.title(f"Cropped Nucleus (ID {cid})")

    plt.subplot(2, 3, 5)
    plt.imshow(fixed_pro.max(axis=0), cmap='gray')
    plt.title(f"Cropped Protein (ID {cid})")

    # Overlay view of the cropped images
    plt.subplot(2, 3, 6)
    crop_overlay = np.zeros((fixed_nuc.shape[1], fixed_nuc.shape[2], 3))
    crop_nuc_proj = fixed_nuc.max(axis=0)
    crop_pro_proj = fixed_pro.max(axis=0)

    if crop_nuc_proj.max() > 0:
        crop_nuc_proj = crop_nuc_proj / crop_nuc_proj.max()
    if crop_pro_proj.max() > 0:
        crop_pro_proj = crop_pro_proj / crop_pro_proj.max()

    crop_overlay[..., 0] = crop_pro_proj
    crop_overlay[..., 1] = crop_nuc_proj

    plt.imshow(crop_overlay)
    plt.title(f"Cropped Overlay")

    plt.tight_layout()
    plt.savefig(file_name)
    # plt.close()

def visualize_adaptive_crop(fixed_nuc, fixed_pro, cid, file_name, threshold=0.02):
    """
    Adaptively visualize the cropped cell, automatically removing black borders.

    Args:
        fixed_nuc: cropped nucleus image
        fixed_pro: cropped protein image
        cid: cell ID
        file_name: output file name
        threshold: brightness threshold used to determine non-black regions
    """
    # Get the maximum projections
    nuc_proj = fixed_nuc.max(axis=0)
    pro_proj = fixed_pro.max(axis=0)

    # Combine the two channels to determine non-black regions
    combined = np.maximum(nuc_proj, pro_proj)

    # Find the region containing valid information
    y_indices, x_indices = np.where(combined > threshold * combined.max())

    if len(y_indices) > 0 and len(x_indices) > 0:
        # Determine the bounds, adding a small margin
        margin = 5
        min_y, max_y = max(0, y_indices.min() - margin), min(combined.shape[0] - 1, y_indices.max() + margin)
        min_x, max_x = max(0, x_indices.min() - margin), min(combined.shape[1] - 1, x_indices.max() + margin)

        # Crop the maximum projections
        nuc_proj_cropped = nuc_proj[min_y:max_y+1, min_x:max_x+1]
        pro_proj_cropped = pro_proj[min_y:max_y+1, min_x:max_x+1]
    else:
        # If there is no sufficiently bright region, use the original image
        nuc_proj_cropped = nuc_proj
        pro_proj_cropped = pro_proj

    # Create the figure
    plt.figure(figsize=(10, 5))

    # Nucleus
    plt.subplot(1, 3, 1)
    plt.imshow(nuc_proj_cropped, cmap='gray')
    plt.title(f"Nucleus (ID {cid})")
    plt.axis('on')  # show axes

    # Protein
    plt.subplot(1, 3, 2)
    plt.imshow(pro_proj_cropped, cmap='gray')
    plt.title(f"Protein (ID {cid})")
    plt.axis('on')

    # Overlay view
    plt.subplot(1, 3, 3)
    overlay = np.zeros((nuc_proj_cropped.shape[0], nuc_proj_cropped.shape[1], 3))

    # Normalize for visualization
    if nuc_proj_cropped.max() > 0:
        n_proj = nuc_proj_cropped / nuc_proj_cropped.max()
    else:
        n_proj = nuc_proj_cropped

    if pro_proj_cropped.max() > 0:
        p_proj = pro_proj_cropped / pro_proj_cropped.max()
    else:
        p_proj = pro_proj_cropped

    # Nucleus in green, protein in red
    overlay[..., 0] = p_proj  # red channel
    overlay[..., 1] = n_proj  # green channel

    plt.imshow(overlay)
    plt.title(f"Overlay (ID {cid})")
    plt.axis('on')

    plt.tight_layout()
    plt.savefig(file_name, dpi=300, bbox_inches='tight')
    # plt.close()

def visualize_adaptive_3d(image_3d, cid, file_name, threshold=0.02, slices_to_show=5):
    """
    Adaptively visualize multiple slices of a 3D image, automatically removing black borders.

    Args:
        image_3d: 3D image data
        cid: cell ID
        file_name: output file name
        threshold: brightness threshold
        slices_to_show: number of slices to display
    """
    # Get the maximum projection to determine the bounds
    max_proj = image_3d.max(axis=0)

    # Find the region containing valid information
    y_indices, x_indices = np.where(max_proj > threshold * max_proj.max())

    if len(y_indices) > 0 and len(x_indices) > 0:
        # Determine the bounds, adding a small margin
        margin = 5
        min_y, max_y = max(0, y_indices.min() - margin), min(max_proj.shape[0] - 1, y_indices.max() + margin)
        min_x, max_x = max(0, x_indices.min() - margin), min(max_proj.shape[1] - 1, x_indices.max() + margin)

        # Determine the z range, finding the slices that contain information
        z_sums = np.array([np.sum(image_3d[i, min_y:max_y+1, min_x:max_x+1] > threshold * image_3d.max())
                           for i in range(image_3d.shape[0])])
        z_indices = np.where(z_sums > 0)[0]

        if len(z_indices) > 0:
            min_z, max_z = z_indices.min(), z_indices.max()
        else:
            min_z, max_z = 0, image_3d.shape[0] - 1
    else:
        # If there is no sufficiently bright region, use the original image size
        min_y, max_y = 0, max_proj.shape[0] - 1
        min_x, max_x = 0, max_proj.shape[1] - 1
        min_z, max_z = 0, image_3d.shape[0] - 1

    # Select the slices to display
    z_range = max_z - min_z + 1
    if z_range <= slices_to_show:
        z_slices = list(range(min_z, max_z + 1))
    else:
        # Select slices evenly
        z_slices = np.linspace(min_z, max_z, slices_to_show, dtype=int).tolist()

    # Create the figure
    fig_cols = min(3, len(z_slices))
    fig_rows = (len(z_slices) + fig_cols - 1) // fig_cols

    plt.figure(figsize=(fig_cols * 4, fig_rows * 4))

    for i, z in enumerate(z_slices):
        plt.subplot(fig_rows, fig_cols, i + 1)
        # Crop and display the slice
        slice_img = image_3d[z, min_y:max_y+1, min_x:max_x+1]
        plt.imshow(slice_img, cmap='gray')
        plt.title(f"Z={z}")
        plt.axis('on')

    plt.tight_layout()
    plt.savefig(file_name, dpi=300, bbox_inches='tight')
    # plt.close()
