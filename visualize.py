"""
LiDAR → Camera Projection Visualizer.

Usage:
    # Synthetic demo — works immediately, no data download required
    python visualize.py

    # Real KITTI data
    python visualize.py --kitti /path/to/kitti --frame 0

    # Show multiple frames (KITTI)
    python visualize.py --kitti /path/to/kitti --frame 0 --frame 1 --frame 5

KITTI data directory layout expected:
    /path/to/kitti/
        calib/      000000.txt ...
        image_2/    000000.png ...
        velodyne/   000000.bin ...

See download_kitti.py for download instructions.
"""

import argparse
from pathlib import Path

import matplotlib.cm as cm
import matplotlib.pyplot as plt
import numpy as np

from projection import project_points
from kitti_utils import load_calib, load_image, load_velodyne, project_kitti


# ---------------------------------------------------------------------------
# Synthetic scene
# ---------------------------------------------------------------------------

def _make_box(
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    n: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample n points on the surface of an axis-aligned box."""
    cx, cy, cz = center
    lx, ly, lz = size
    pts = rng.uniform([-lx / 2, -ly / 2, -lz / 2], [lx / 2, ly / 2, lz / 2], (n, 3))
    face = rng.integers(0, 6, n)
    half = [lx / 2, ly / 2, lz / 2]
    for i, f in enumerate(face):
        axis, side = f // 2, f % 2
        pts[i, axis] = (2 * side - 1) * half[axis]
    return pts + np.array([cx, cy, cz])


def make_synthetic_scene() -> np.ndarray:
    """Build a simple LiDAR scene (road + vehicles + pedestrian).

    Coordinate convention (LiDAR frame):
        x = forward   y = left   z = up
    """
    rng = np.random.default_rng(42)
    parts = []

    # Road surface: flat grid from 4 m to 35 m ahead
    xs = np.linspace(4, 35, 120)
    ys = np.linspace(-7, 7, 60)
    xx, yy = np.meshgrid(xs, ys)
    zz = rng.normal(0, 0.02, xx.shape)   # slight surface roughness
    parts.append(np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=1))

    # Vehicle 1: ~10 m ahead, slightly right of center
    parts.append(_make_box(center=(10,  1.8, 0.9), size=(4.5, 2.0, 1.5), n=600, rng=rng))

    # Vehicle 2: ~20 m ahead, slightly left
    parts.append(_make_box(center=(20, -2.2, 0.9), size=(4.5, 2.0, 1.5), n=600, rng=rng))

    # Parked vehicle: ~30 m ahead, far right
    parts.append(_make_box(center=(30,  4.0, 0.9), size=(4.5, 2.0, 1.5), n=400, rng=rng))

    # Pedestrian: ~15 m ahead
    parts.append(_make_box(center=(15,  3.5, 0.9), size=(0.6, 0.6, 1.8), n=200, rng=rng))

    # Roadside barrier: left side
    barrier_x = np.linspace(5, 35, 200)
    barrier_z = rng.uniform(0, 0.8, 200)
    parts.append(np.stack([barrier_x, np.full(200, -6.5), barrier_z], axis=1))

    return np.vstack(parts)


def get_synthetic_calib() -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int]]:
    """Return a synthetic calibration mimicking a front-facing camera.

    LiDAR frame:  x=forward, y=left,  z=up
    Camera frame: x=right,   y=down,  z=into-scene

    So the axes map as:
        lidar_x (forward) → cam_z  (+z)
        lidar_y (left)    → cam_x  (-x)
        lidar_z (up)      → cam_y  (-y)
    """
    R = np.array([
        [ 0, -1,  0],
        [ 0,  0, -1],
        [ 1,  0,  0],
    ], dtype=float)

    # Camera is 27 cm below lidar, 6 cm forward, 8 cm to the right
    t = np.array([0.08, 0.27, -0.06])

    # Intrinsics similar to KITTI camera 2 (1242×375 image)
    K = np.array([
        [721.5,   0,   609.6],
        [  0,   721.5, 172.9],
        [  0,     0,     1.0],
    ], dtype=float)

    image_shape = (375, 1242)   # (H, W)
    return R, t, K, image_shape


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def visualize(
    image: np.ndarray | None,
    uvs: np.ndarray,
    depths: np.ndarray,
    image_shape: tuple[int, int],
    title: str = "LiDAR → Camera Projection",
    max_depth: float = 50.0,
) -> None:
    """Overlay projected LiDAR points on an image (or a blank canvas).

    Points are colored by depth: close = yellow, far = purple (plasma colormap).
    """
    H, W = image_shape
    fig, ax = plt.subplots(figsize=(14, 5), dpi=120)

    if image is not None:
        ax.imshow(image)
    else:
        ax.set_xlim(0, W)
        ax.set_ylim(H, 0)
        ax.set_facecolor("#0d1117")
        fig.patch.set_facecolor("#0d1117")

    # Color by depth, clamped at max_depth
    d_norm = np.clip(depths, 0, max_depth) / max_depth
    colors = cm.plasma(1.0 - d_norm)   # close=bright, far=dark

    ax.scatter(uvs[:, 0], uvs[:, 1], c=colors, s=2, linewidths=0, zorder=2)

    # Colorbar
    sm = plt.cm.ScalarMappable(cmap="plasma_r", norm=plt.Normalize(0, max_depth))
    sm.set_array([])
    cb = plt.colorbar(sm, ax=ax, fraction=0.018, pad=0.01)
    cb.set_label("Depth (m)", color="white" if image is None else "black")
    if image is None:
        cb.ax.yaxis.set_tick_params(color="white")
        plt.setp(cb.ax.yaxis.get_ticklabels(), color="white")

    ax.set_title(title, color="white" if image is None else "black", pad=8)
    ax.axis("off")
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------

def run_synthetic() -> None:
    print("Running synthetic demo...")
    points = make_synthetic_scene()
    R, t, K, image_shape = get_synthetic_calib()

    uvs, mask = project_points(points, R, t, K, image_shape=image_shape)
    depths = np.linalg.norm(points[mask], axis=1)

    print(f"  Total LiDAR points : {len(points):,}")
    print(f"  Projected in image : {len(uvs):,}")

    visualize(
        image=None,
        uvs=uvs,
        depths=depths,
        image_shape=image_shape,
        title="Synthetic Scene — LiDAR → Camera Projection",
    )


def run_kitti(data_dir: Path, frame: int) -> None:
    idx = f"{frame:06d}"
    print(f"Loading KITTI frame {idx}...")

    calib_path = data_dir / "calib" / f"{idx}.txt"
    velodyne_path = data_dir / "velodyne" / f"{idx}.bin"
    image_path = data_dir / "image_2" / f"{idx}.png"

    for p in (calib_path, velodyne_path, image_path):
        if not p.exists():
            raise FileNotFoundError(
                f"Missing: {p}\n"
                "Run `python download_kitti.py --help` for download instructions."
            )

    calib = load_calib(calib_path)
    points = load_velodyne(velodyne_path)[:, :3]   # drop intensity column
    image = load_image(image_path)

    uvs, mask = project_kitti(
        points=points,
        Tr_velo_to_cam=calib["Tr_velo_to_cam"],
        R0_rect=calib["R0_rect"],
        P2=calib["P2"],
        image_shape=image.shape[:2],
    )
    depths = np.linalg.norm(points[mask], axis=1)

    print(f"  Total LiDAR points : {len(points):,}")
    print(f"  Projected in image : {len(uvs):,}")

    visualize(
        image=image,
        uvs=uvs,
        depths=depths,
        image_shape=image.shape[:2],
        title=f"KITTI Frame {frame} — LiDAR → Camera Projection",
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Visualize LiDAR → camera projection.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--kitti", metavar="DIR",
        help="Path to KITTI data directory (calib/, image_2/, velodyne/).",
    )
    parser.add_argument(
        "--frame", metavar="N", type=int, default=0,
        help="Frame index to visualize (default: 0). Repeatable for multiple frames.",
    )
    args = parser.parse_args()

    if args.kitti:
        run_kitti(Path(args.kitti), args.frame)
    else:
        run_synthetic()


if __name__ == "__main__":
    main()
