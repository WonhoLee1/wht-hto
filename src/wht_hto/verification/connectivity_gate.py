"""3D Connected Component Labeling gate to detect disconnects and remove floating islands before Kratos FEM."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import label


@dataclass
class ConnectivityReport:
    n_components: int
    n_floating_voxels_removed: int
    hubs_connected: bool
    cleaned_rho: np.ndarray
    n_components_26: int = 1
    hubs_connected_26: bool = True


def check_and_clean_connectivity(
    rho_3d: np.ndarray,
    solid_threshold: float = 0.5,
    hub_a_mask: np.ndarray | None = None,
    hub_b_mask: np.ndarray | None = None,
) -> ConnectivityReport:
    """
    Run 6-connected and 26-connected 3D component labeling on solid voxels.
    Removes truly isolated floating islands (26-disconnected, sharing no H8 nodes) from the main
    structure while preserving valid diagonal corner/edge-connected H8 struts, and reports both
    6-connected and 26-connected hub_A <-> hub_B connectivity metrics.
    """
    rho = np.asarray(rho_3d, dtype=np.float64).copy()
    rho = np.nan_to_num(rho, nan=0.0, posinf=1.0, neginf=0.0)
    ha_mask = None if hub_a_mask is None else np.asarray(hub_a_mask, dtype=bool)
    hb_mask = None if hub_b_mask is None else np.asarray(hub_b_mask, dtype=bool)
    if ha_mask is not None and ha_mask.shape != rho.shape:
        raise ValueError(f"hub_a_mask shape {ha_mask.shape} != rho_3d shape {rho.shape}")
    if hb_mask is not None and hb_mask.shape != rho.shape:
        raise ValueError(f"hub_b_mask shape {hb_mask.shape} != rho_3d shape {rho.shape}")
    solid = rho >= solid_threshold
    labeled, n_comp = label(solid)  # 6-connectivity default (face-adjacent)
    if n_comp == 0:
        return ConnectivityReport(0, 0, False, rho, n_components_26=0, hubs_connected_26=False)

    labeled26, n_comp26 = label(solid, structure=np.ones((3, 3, 3), dtype=int))

    # Keep 26-connected component(s) containing hub_a (or largest component if no hub mask given)
    if ha_mask is not None and np.any(labeled26[ha_mask] > 0):
        main_labels26 = set(np.unique(labeled26[ha_mask])) - {0}
    else:
        counts26 = np.bincount(labeled26.ravel())[1:]
        main_labels26 = {int(np.argmax(counts26)) + 1}

    keep_mask = np.isin(labeled26, list(main_labels26))
    floating = solid & (~keep_mask)
    n_removed = int(np.sum(floating))
    rho[floating] = 1e-3

    if ha_mask is not None and hb_mask is not None:
        labels_a = set(np.unique(labeled[ha_mask])) - {0}
        labels_b = set(np.unique(labeled[hb_mask])) - {0}
        hubs_connected = len(labels_a.intersection(labels_b)) > 0
        labels26_a = set(np.unique(labeled26[ha_mask])) - {0}
        labels26_b = set(np.unique(labeled26[hb_mask])) - {0}
        hubs_connected_26 = len(labels26_a.intersection(labels26_b)) > 0
    elif ha_mask is not None:
        hubs_connected = (n_comp == 1) and bool(np.any(labeled[ha_mask] > 0))
        hubs_connected_26 = (n_comp26 == 1) and bool(np.any(labeled26[ha_mask] > 0))
    else:
        hubs_connected = n_comp == 1
        hubs_connected_26 = n_comp26 == 1

    return ConnectivityReport(
        n_components=int(n_comp),
        n_floating_voxels_removed=n_removed,
        hubs_connected=hubs_connected,
        cleaned_rho=rho,
        n_components_26=int(n_comp26),
        hubs_connected_26=hubs_connected_26,
    )
