"""
Real-world LiDAR → Camera Projection — using projection.py on KITTI Raw Data.

Same dataset as visualize2.py but the projection is handled entirely by
project_points() from projection.py instead of the KITTI-specific project_kitti().

The KITTI matrix chain is:
    y = P2 · R0_rect · Tr_velo_to_cam · x

project_points() expects (R, t, K), so the matrices are decomposed as:
    R = R0_rect  @  Tr_velo_to_cam[:, :3]   combined rotation
    t = R0_rect  @  Tr_velo_to_cam[:, 3]    combined translation
    K = P2[:, :3]                            intrinsics  (drops the ~0 baseline column)

Usage:
    python visualize3.py               # auto-download, show frame 0
    python visualize3.py --frame 10    # specific frame
    python visualize3.py --data /path/to/cache
"""

import argparse
from pathlib import Path

import numpy as np

from projection import project_points
from kitti_utils import load_velodyne, load_image
from visualize import visualize
from visualize2 import ensure_data, load_raw_calib, DEFAULT_CACHE


# ── Calibration decomposition ──────────────────────────────────────────────────

def decompose_calib(calib: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Break KITTI calibration matrices down into (R, t, K) for project_points().

    project_points() implements:   p_cam = R @ p_lidar + t
                                   uv    = K @ (p_cam / p_cam[2])

    which matches the KITTI chain:  P2 · R0_rect · Tr · x
    when we set:
        R = R0_rect @ Tr[:, :3]
        t = R0_rect @ Tr[:, 3]
        K = P2[:, :3]
    """
    Tr  = calib["Tr_velo_to_cam"]   # (3, 4)
    R0  = calib["R0_rect"]           # (3, 3)
    P2  = calib["P2"]                # (3, 4)

    R = R0 @ Tr[:, :3]   # (3, 3)
    t = R0 @ Tr[:, 3]    # (3,)
    K = P2[:, :3]        # (3, 3)  — P2's 4th column is a tiny stereo baseline offset

    return R, t, K


# ── Frame visualizer ───────────────────────────────────────────────────────────

def run_frame(date_dir: Path, seq_dir: Path, frame: int) -> None:
    from visualize2 import SEQ

    idx        = f"{frame:010d}"
    image_path = seq_dir / "image_02" / "data" / f"{idx}.png"
    velo_path  = seq_dir / "velodyne_points" / "data" / f"{idx}.bin"

    for p in (image_path, velo_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing: {p}")

    print(f"Frame {frame:04d} — loading …")
    calib  = load_raw_calib(date_dir)
    image  = load_image(image_path)
    points = load_velodyne(velo_path)[:, :3]

    R, t, K = decompose_calib(calib)
    print(f"  R =\n{R}")
    print(f"  t = {t}")
    print(f"  K =\n{K}")

    uvs, mask = project_points(points, R, t, K, image_shape=image.shape[:2])
    depths    = np.linalg.norm(points[mask], axis=1)

    print(f"  LiDAR points   : {len(points):,}")
    print(f"  In-image hits  : {len(uvs):,}")

    visualize(
        image=image,
        uvs=uvs,
        depths=depths,
        points=points,
        image_shape=image.shape[:2],
        title=f"projection.py  ·  {SEQ}  ·  frame {frame:04d}",
    )


# ── Entry point ────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="KITTI raw data visualized via projection.py's project_points().",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--data", metavar="DIR", default=str(DEFAULT_CACHE),
        help=f"Local cache directory (default: {DEFAULT_CACHE}).",
    )
    parser.add_argument(
        "--frame", metavar="N", type=int, default=0,
        help="Frame index to visualize (default: 0).",
    )
    args = parser.parse_args()

    date_dir, seq_dir = ensure_data(Path(args.data))
    run_frame(date_dir, seq_dir, args.frame)


if __name__ == "__main__":
    main()
