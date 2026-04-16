"""
Core LiDAR → camera projection math.

Pipeline:
    3D LiDAR point
         ↓  [R, t]  extrinsics  (lidar → camera frame)
    3D camera point
         ↓  ÷z       perspective division  (normalize to z=1 plane)
    normalized plane
         ↓  K        intrinsics  (normalize → pixel coords)
    2D pixel (u, v)
"""

import numpy as np


def project_point(
    p_lidar: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    K: np.ndarray,
) -> np.ndarray:
    """Project a single 3D LiDAR point to a 2D pixel coordinate.

    Args:
        p_lidar: (3,)   Point in LiDAR frame [x, y, z].
        R:       (3, 3) Rotation matrix (camera ← lidar).
        t:       (3,)   Translation vector (camera ← lidar).
        K:       (3, 3) Camera intrinsic matrix.

    Returns:
        (2,) Pixel coordinate [u, v].
    """
    # Step 1 — transform to camera frame
    p_cam = R @ p_lidar + t

    assert p_cam[2] > 0, f"Point is behind the camera (z={p_cam[2]:.3f})"

    # Step 2 — perspective division: project onto z=1 plane
    p_norm = p_cam / p_cam[2]          # (x/z, y/z, 1)

    # Step 3 — apply intrinsics
    proj = K @ p_norm                   # (fx·x/z + cx,  fy·y/z + cy,  1)
    return proj[:2]


def project_points(
    points: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    K: np.ndarray,
    image_shape: tuple[int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized projection of N LiDAR points.

    Args:
        points:      (N, 3) LiDAR points [x, y, z].
        R:           (3, 3) Rotation matrix (camera ← lidar).
        t:           (3,)   Translation vector (camera ← lidar).
        K:           (3, 3) Camera intrinsic matrix.
        image_shape: Optional (H, W) — filters out-of-bounds projections.

    Returns:
        uvs:  (M, 2) Valid pixel coordinates [u, v].
        mask: (N,)   Boolean mask — True for points that projected into the image.
    """
    N = len(points)

    # Step 1 — transform all points to camera frame: (N, 3)
    p_cam = (R @ points.T).T + t

    # Step 2 — keep only points in front of the camera (z > 0)
    in_front = p_cam[:, 2] > 0

    # Step 3 — perspective division
    p_norm = p_cam[in_front] / p_cam[in_front, 2:3]   # (M, 3)

    # Step 4 — apply intrinsics
    proj = (K @ p_norm.T).T                            # (M, 3)
    uvs = proj[:, :2]                                  # (M, 2)

    # Step 5 — optionally filter to image bounds
    valid = np.ones(len(uvs), dtype=bool)
    if image_shape is not None:
        H, W = image_shape
        valid = (
            (uvs[:, 0] >= 0) & (uvs[:, 0] < W) &
            (uvs[:, 1] >= 0) & (uvs[:, 1] < H)
        )
        uvs = uvs[valid]

    # Build mask back into original (N,) space
    mask = np.zeros(N, dtype=bool)
    front_idx = np.where(in_front)[0]
    mask[front_idx[valid]] = True

    return uvs, mask
