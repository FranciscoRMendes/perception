"""
KITTI dataset loading utilities.

Expected directory layout (KITTI Object Detection format):
    <data_dir>/
        calib/      000000.txt  000001.txt  ...
        image_2/    000000.png  000001.png  ...
        velodyne/   000000.bin  000001.bin  ...

Download instructions:
    1. Register at https://www.cvlibs.net/datasets/kitti/eval_object.php
    2. Download:
        - Left color images of object data set  (image_2)
        - Velodyne point clouds                 (velodyne)
        - Camera calibration matrices           (calib)
    3. Extract all three into the same <data_dir>.

Alternatively, run:
    python download_kitti.py --help
"""

import numpy as np
from pathlib import Path


def load_calib(calib_path: str | Path) -> dict:
    """Parse a KITTI object-detection calibration file.

    Returns a dict with keys:
        K   — (3, 3) intrinsic matrix (from P2, left color camera)
        R   — (3, 3) combined rotation:    R0_rect @ Tr_velo_to_cam[:, :3]
        t   — (3,)   combined translation: R0_rect @ Tr_velo_to_cam[:, 3]
        P2  — (3, 4) full projection matrix (includes stereo baseline correction)
        R0_rect        — (3, 3)
        Tr_velo_to_cam — (3, 4)
    """
    raw: dict[str, np.ndarray] = {}
    with open(calib_path) as f:
        for line in f:
            if ":" not in line:
                continue
            key, val = line.split(":", 1)
            raw[key.strip()] = np.array([float(x) for x in val.split()])

    P2 = raw["P2"].reshape(3, 4)
    R0_rect = raw["R0_rect"].reshape(3, 3)
    Tr = raw["Tr_velo_to_cam"].reshape(3, 4)

    R = R0_rect @ Tr[:, :3]
    t = R0_rect @ Tr[:, 3]
    K = P2[:, :3]   # focal lengths + principal point (ignores tiny baseline column)

    return {
        "K": K,
        "R": R,
        "t": t,
        "P2": P2,
        "R0_rect": R0_rect,
        "Tr_velo_to_cam": Tr,
    }


def project_kitti(
    points: np.ndarray,
    Tr_velo_to_cam: np.ndarray,
    R0_rect: np.ndarray,
    P2: np.ndarray,
    image_shape: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    """Full KITTI projection: velodyne → rectified camera → image pixels.

    Uses the complete matrix chain  y = P2 * R0_rect * Tr * x  so that the
    stereo baseline correction in P2 is handled correctly.

    Args:
        points:         (N, 3) velodyne points.
        Tr_velo_to_cam: (3, 4) velodyne→camera extrinsic.
        R0_rect:        (3, 3) rectification rotation.
        P2:             (3, 4) projection matrix for left color camera.
        image_shape:    (H, W).

    Returns:
        uvs:  (M, 2) pixel coordinates of valid projections.
        mask: (N,)   boolean mask of valid points.
    """
    N = len(points)
    pts_h = np.hstack([points, np.ones((N, 1))])   # (N, 4) homogeneous

    # Velodyne → unrectified camera frame
    p_cam = (Tr_velo_to_cam @ pts_h.T).T           # (N, 3)

    # Rectify
    p_rect = (R0_rect @ p_cam.T).T                 # (N, 3)

    # Keep only points in front of camera
    in_front = p_rect[:, 2] > 0
    p_rect_valid = p_rect[in_front]

    # Project with P2 (handles baseline offset)
    p_rect_h = np.hstack([p_rect_valid, np.ones((len(p_rect_valid), 1))])
    proj = (P2 @ p_rect_h.T).T                     # (M, 3)
    uvs = proj[:, :2] / proj[:, 2:3]               # (M, 2)

    # Filter to image bounds
    H, W = image_shape
    in_bounds = (
        (uvs[:, 0] >= 0) & (uvs[:, 0] < W) &
        (uvs[:, 1] >= 0) & (uvs[:, 1] < H)
    )
    uvs = uvs[in_bounds]

    mask = np.zeros(N, dtype=bool)
    front_idx = np.where(in_front)[0]
    mask[front_idx[in_bounds]] = True

    return uvs, mask


def load_velodyne(bin_path: str | Path) -> np.ndarray:
    """Load a KITTI velodyne binary file.

    Returns:
        (N, 4) array — columns are [x, y, z, intensity].
    """
    return np.fromfile(bin_path, dtype=np.float32).reshape(-1, 4)


def load_image(img_path: str | Path) -> np.ndarray:
    """Load an image as a (H, W, 3) uint8 numpy array."""
    from PIL import Image
    return np.array(Image.open(img_path).convert("RGB"))
