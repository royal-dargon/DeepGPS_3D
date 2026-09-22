"""
Functions for matching nuclei to protein regions.
"""

import numpy as np
from scipy.spatial import KDTree

def compute_centroid(mask, cid):
    """
    Compute the centroid of the 3D mask for a given cell_id.

    Args:
        mask: 3D mask
        cid: cell ID

    Returns:
        Centroid coordinates (z, y, x)
    """
    indices = np.argwhere(mask == cid)
    if indices.size == 0:
        return None
    centroid = np.mean(indices, axis=0)
    return centroid

def get_cell_centroids(masks, cell_ids):
    """
    Compute the centroids of multiple cells.

    Args:
        masks: segmentation mask
        cell_ids: list of cell IDs

    Returns:
        Dict of centroids {cell_id: centroid}
    """
    centroids = {}
    for cid in cell_ids:
        centroid = compute_centroid(masks, cid)
        if centroid is not None:
            centroids[cid] = centroid
    return centroids

def match_nuclei_to_protein(nuc_centroids, pro_centroids):
    """
    Match nuclei to protein regions.

    Args:
        nuc_centroids: dict of nucleus centroids
        pro_centroids: dict of protein centroids

    Returns:
        Match mapping {nuc_id: pro_id}
    """
    # Build a KDTree of the protein centroids
    pro_coords = np.array(list(pro_centroids.values()))
    pro_ids = list(pro_centroids.keys())
    tree = KDTree(pro_coords)

    # Build the nucleus-to-protein match mapping
    nuc_to_pro_map = {}
    for nuc_id, nuc_coord in nuc_centroids.items():
        dist, idx = tree.query(nuc_coord)
        matched_pro_id = pro_ids[idx]
        nuc_to_pro_map[nuc_id] = matched_pro_id

    return nuc_to_pro_map
