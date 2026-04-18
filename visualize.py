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
# Synthetic camera image renderer
# ---------------------------------------------------------------------------

def make_synthetic_image(
    image_shape: tuple[int, int],
    R: np.ndarray,
    t: np.ndarray,
    K: np.ndarray,
) -> np.ndarray:
    """Render a simple synthetic RGB camera image consistent with the LiDAR scene.

    Draws sky + road gradients, lane markings, and the same objects that appear
    in the LiDAR point cloud, projected via the calibration matrices.
    Returns an (H, W, 3) uint8 numpy array.
    """
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.patches import Polygon as MplPolygon

    H, W = image_shape

    def proj(xyz):
        """Project a LiDAR-frame 3-D point to (u, v) pixel coords, or None."""
        cam = R @ np.asarray(xyz, float) + t
        if cam[2] <= 0.05:
            return None
        p = K @ cam
        return p[:2] / p[2]

    # Vanishing point → horizon row
    vp = proj([1000.0, 0.0, 0.0])
    horizon_y = int(np.clip(vp[1], 0, H - 1)) if vp is not None else H // 2

    # Off-screen figure — exact pixel size
    fig = Figure(figsize=(W / 100, H / 100), dpi=100)
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.set_aspect("auto")
    ax.axis("off")

    # ── Sky gradient (cornflower → pale near horizon) ─────────────────────
    rows = np.linspace(0, 1, horizon_y + 1)
    sky = np.ones((horizon_y + 1, W, 3), dtype=np.float32)
    sky[..., 0] = (0.40 + 0.42 * rows)[:, None]
    sky[..., 1] = (0.63 + 0.22 * rows)[:, None]
    sky[..., 2] = (0.87 + 0.10 * rows)[:, None]
    ax.imshow(np.clip(sky, 0, 1),
              extent=[0, W, horizon_y, 0], aspect="auto", zorder=0)

    # ── Road gradient (lighter near horizon, darker close-up) ────────────
    road_h = H - horizon_y
    g_vals = 0.55 - 0.22 * np.linspace(0, 1, road_h)
    road = np.ones((road_h, W, 3), dtype=np.float32)
    road[..., 0] = g_vals[:, None]
    road[..., 1] = g_vals[:, None]
    road[..., 2] = g_vals[:, None]
    ax.imshow(np.clip(road, 0, 1),
              extent=[0, W, H, horizon_y], aspect="auto", zorder=0)

    # ── Road markings ─────────────────────────────────────────────────────
    xs = [4, 5, 6, 7, 8, 9, 10, 12, 14, 16, 18, 20, 23, 26, 30, 35]

    for edge_y in (-6.5, 6.5):          # solid road edges
        pts = [(p[0], p[1]) for x in xs if (p := proj([x, edge_y, 0.0])) is not None]
        if len(pts) >= 2:
            ax.plot(*zip(*pts), color="white", lw=0.9, alpha=0.7, zorder=1)

    for i in range(0, len(xs) - 1, 2):  # dashed centre line
        p1, p2 = proj([xs[i], 0.0, 0.0]), proj([xs[i + 1], 0.0, 0.0])
        if p1 is not None and p2 is not None:
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color="white", lw=1.0, zorder=1)

    pts = [(p[0], p[1]) for x in xs if (p := proj([x, -3.5, 0.0])) is not None]
    if len(pts) >= 2:                    # left lane divider
        ax.plot(*zip(*pts), color="white", lw=0.6, alpha=0.5,
                linestyle="--", zorder=1)

    # ── Object renderers (far → near, painter's algorithm) ───────────────
    def rear_quad(center, size):
        """Project the rear face of a box (x = cx - lx/2) as a (4,2) quad.

        Returns corners in order: bottom-left, bottom-right, top-right, top-left
        (image coordinates: left = large LiDAR-y, right = small LiDAR-y).
        Returns None if any corner is behind the camera.
        """
        cx, cy, cz = center
        lx, ly, lz = size
        x_back = cx - lx / 2
        corners_3d = [
            [x_back, cy + ly / 2, cz - lz / 2],   # bl (image-left, bottom)
            [x_back, cy - ly / 2, cz - lz / 2],   # br (image-right, bottom)
            [x_back, cy - ly / 2, cz + lz / 2],   # tr (image-right, top)
            [x_back, cy + ly / 2, cz + lz / 2],   # tl (image-left, top)
        ]
        pts = [proj(c) for c in corners_3d]
        if any(p is None for p in pts):
            return None
        return np.array(pts)   # (4, 2)

    def wp(u, v, quad):
        """Bilinear warp: map (u,v) ∈ [0,1]² onto the rear-face quad."""
        bl, br, tr, tl = quad
        return (1 - u) * (1 - v) * bl + u * (1 - v) * br + u * v * tr + (1 - u) * v * tl

    def poly(pts_uv, quad, fc, ec="black", lw=0.5, alpha=1.0, zorder=3):
        """Draw a polygon defined by (u,v) coords warped onto quad."""
        verts = np.array([wp(u, v, quad) for u, v in pts_uv])
        ax.add_patch(MplPolygon(verts, closed=True,
                                facecolor=fc, edgecolor=ec,
                                linewidth=lw, alpha=alpha, zorder=zorder))

    def draw_car(center, size, body_color):
        q = rear_quad(center, size)
        if q is None:
            return
        bc = body_color
        dark = tuple(max(0.0, c - 0.25) for c in bc)

        # ── Body (lower ~45 %) ──────────────────────────────────────────
        poly([(0, 0), (1, 0), (1, 0.45), (0, 0.45)], q, bc, zorder=2)

        # ── Cabin / roof (upper ~55 %, inset 12 % each side) ───────────
        poly([(0.12, 0.45), (0.88, 0.45), (0.88, 1.00), (0.12, 1.00)], q, bc, zorder=2)

        # ── Rear window (dark tint, inside cabin) ──────────────────────
        poly([(0.17, 0.52), (0.83, 0.52), (0.80, 0.94), (0.20, 0.94)], q,
             fc=(0.15, 0.20, 0.28), ec=(0.1, 0.1, 0.1), lw=0.4, zorder=3)

        # ── Tail lights (red, both sides) ──────────────────────────────
        for u0 in (0.02, 0.80):
            poly([(u0, 0.18), (u0 + 0.18, 0.18),
                  (u0 + 0.18, 0.43), (u0, 0.43)], q,
                 fc=(0.88, 0.08, 0.08), ec=(0.5, 0, 0), lw=0.4, zorder=3)
            # inner highlight strip
            poly([(u0 + 0.03, 0.21), (u0 + 0.08, 0.21),
                  (u0 + 0.08, 0.40), (u0 + 0.03, 0.40)], q,
                 fc=(1.0, 0.50, 0.10), ec="none", lw=0, zorder=4)

        # ── Bumper (gray strip) ─────────────────────────────────────────
        poly([(0, 0), (1, 0), (1, 0.17), (0, 0.17)], q,
             fc=(0.65, 0.65, 0.65), ec=(0.3, 0.3, 0.3), lw=0.4, zorder=3)

        # ── License plate ───────────────────────────────────────────────
        poly([(0.37, 0.03), (0.63, 0.03), (0.63, 0.15), (0.37, 0.15)], q,
             fc=(0.95, 0.95, 0.95), ec=(0.2, 0.2, 0.2), lw=0.4, zorder=4)

        # ── Rear reflectors (amber) ─────────────────────────────────────
        for u0 in (0.20, 0.72):
            poly([(u0, 0.03), (u0 + 0.08, 0.03),
                  (u0 + 0.08, 0.10), (u0, 0.10)], q,
                 fc=(0.95, 0.70, 0.05), ec="none", lw=0, zorder=4)

        # ── Trunk crease line ───────────────────────────────────────────
        p1 = wp(0.0, 0.45, q)
        p2 = wp(1.0, 0.45, q)
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]],
                color=dark, lw=0.6, zorder=3)

    def draw_pedestrian(center, size):
        q = rear_quad(center, size)
        if q is None:
            return
        skin = (0.88, 0.70, 0.55)
        jacket = (0.25, 0.35, 0.55)
        trousers = (0.20, 0.20, 0.30)

        # ── Head (oval via many-sided polygon) ──────────────────────────
        thetas = np.linspace(0, 2 * np.pi, 20)
        head_uvs = [(0.5 + 0.22 * np.cos(a), 0.88 + 0.10 * np.sin(a))
                    for a in thetas]
        poly(head_uvs, q, fc=skin, ec=(0.4, 0.25, 0.15), lw=0.5, zorder=3)

        # ── Torso / jacket ──────────────────────────────────────────────
        poly([(0.25, 0.50), (0.75, 0.50), (0.72, 0.76), (0.28, 0.76)], q,
             fc=jacket, ec=(0.1, 0.1, 0.2), lw=0.5, zorder=3)

        # ── Left arm ────────────────────────────────────────────────────
        poly([(0.10, 0.52), (0.28, 0.52), (0.26, 0.72), (0.08, 0.70)], q,
             fc=jacket, ec=(0.1, 0.1, 0.2), lw=0.4, zorder=2)

        # ── Right arm ───────────────────────────────────────────────────
        poly([(0.72, 0.52), (0.90, 0.52), (0.92, 0.70), (0.74, 0.72)], q,
             fc=jacket, ec=(0.1, 0.1, 0.2), lw=0.4, zorder=2)

        # ── Left leg ────────────────────────────────────────────────────
        poly([(0.28, 0.02), (0.50, 0.02), (0.50, 0.50), (0.28, 0.50)], q,
             fc=trousers, ec=(0.1, 0.1, 0.15), lw=0.4, zorder=3)

        # ── Right leg ───────────────────────────────────────────────────
        poly([(0.50, 0.02), (0.72, 0.02), (0.72, 0.50), (0.50, 0.50)], q,
             fc=trousers, ec=(0.1, 0.1, 0.15), lw=0.4, zorder=3)

    # Far → near
    draw_car((30,  4.0, 0.9), (4.5, 2.0, 1.5), (0.30, 0.50, 0.75))   # parked – blue
    draw_car((20, -2.2, 0.9), (4.5, 2.0, 1.5), (0.72, 0.28, 0.28))   # vehicle 2 – red
    draw_pedestrian((15,  3.5, 0.9), (0.6, 0.6, 1.8))
    draw_car((10,  1.8, 0.9), (4.5, 2.0, 1.5), (0.28, 0.62, 0.38))   # vehicle 1 – green

    # Barrier dots along the left shoulder
    for bx in np.linspace(5, 35, 40):
        uv = proj([bx, -6.5, 0.4])
        if uv is not None and 0 <= uv[0] <= W and 0 <= uv[1] <= H:
            ax.plot(uv[0], uv[1], "o", color=(0.85, 0.75, 0.20),
                    markersize=2.5, zorder=2)

    canvas.draw()
    return np.asarray(canvas.buffer_rgba())[..., :3].copy()


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def visualize(
    image: np.ndarray | None,
    uvs: np.ndarray,
    depths: np.ndarray,
    points: np.ndarray,
    image_shape: tuple[int, int],
    title: str = "LiDAR → Camera Projection",
    max_depth: float = 50.0,
) -> None:
    """Show all raw inputs and the projected result in a single figure.

    Layout (3 panels):
      Top-left  : Raw camera image (or blank canvas if None)
      Top-right : Bird's-eye view of the raw LiDAR point cloud (x=forward, y=left)
      Bottom    : Projected LiDAR overlay on the camera image, colored by depth
    """
    dark = image is None
    bg = "#0d1117"
    fg = "white" if dark else "black"
    H, W = image_shape

    fig = plt.figure(figsize=(16, 9), dpi=110)
    fig.patch.set_facecolor(bg if dark else "white")

    # --- Grid: two rows, two columns; bottom panel spans both columns ---
    gs = fig.add_gridspec(2, 2, hspace=0.35, wspace=0.25,
                          left=0.05, right=0.95, top=0.93, bottom=0.05)
    ax_img  = fig.add_subplot(gs[0, 0])   # raw camera image
    ax_bev  = fig.add_subplot(gs[0, 1])   # bird's-eye view
    ax_proj = fig.add_subplot(gs[1, :])   # projected overlay (full width)

    # ── Panel 1: Raw camera image ─────────────────────────────────────────
    if image is not None:
        ax_img.imshow(image)
    else:
        ax_img.set_facecolor(bg)
        ax_img.set_xlim(0, W)
        ax_img.set_ylim(H, 0)
        ax_img.text(W / 2, H / 2, "No camera image\n(synthetic scene)",
                    ha="center", va="center", color="gray", fontsize=9)
    ax_img.set_title("Raw Camera Image", color=fg, fontsize=10, pad=6)
    ax_img.axis("off")

    # ── Panel 2: Bird's-eye view (top-down: x forward, y left) ───────────
    bev_depths = np.linalg.norm(points, axis=1)
    d_norm_bev = np.clip(bev_depths, 0, max_depth) / max_depth
    bev_colors = cm.plasma(1.0 - d_norm_bev)

    ax_bev.set_facecolor(bg)
    ax_bev.scatter(points[:, 1], points[:, 0],   # y=left on x-axis, x=forward on y-axis
                   c=bev_colors, s=0.5, linewidths=0)
    ax_bev.set_xlabel("Lateral  y  (m)", color=fg, fontsize=8)
    ax_bev.set_ylabel("Forward  x  (m)", color=fg, fontsize=8)
    ax_bev.tick_params(colors=fg, labelsize=7)
    for spine in ax_bev.spines.values():
        spine.set_edgecolor(fg)
    ax_bev.set_title("Raw LiDAR — Bird's-Eye View", color=fg, fontsize=10, pad=6)
    ax_bev.set_aspect("equal", adjustable="datalim")

    sm_bev = plt.cm.ScalarMappable(cmap="plasma_r", norm=plt.Normalize(0, max_depth))
    sm_bev.set_array([])
    cb_bev = plt.colorbar(sm_bev, ax=ax_bev, fraction=0.04, pad=0.02)
    cb_bev.set_label("Depth (m)", color=fg, fontsize=8)
    cb_bev.ax.yaxis.set_tick_params(color=fg, labelsize=7)
    plt.setp(cb_bev.ax.yaxis.get_ticklabels(), color=fg)

    # ── Panel 3: Projected LiDAR overlay ─────────────────────────────────
    if image is not None:
        ax_proj.imshow(image)
    else:
        ax_proj.set_facecolor(bg)
        ax_proj.set_xlim(0, W)
        ax_proj.set_ylim(H, 0)

    d_norm = np.clip(depths, 0, max_depth) / max_depth
    colors = cm.plasma(1.0 - d_norm)
    ax_proj.scatter(uvs[:, 0], uvs[:, 1], c=colors, s=2, linewidths=0, zorder=2)

    sm = plt.cm.ScalarMappable(cmap="plasma_r", norm=plt.Normalize(0, max_depth))
    sm.set_array([])
    cb = plt.colorbar(sm, ax=ax_proj, fraction=0.012, pad=0.01)
    cb.set_label("Depth (m)", color=fg, fontsize=8)
    if dark:
        cb.ax.yaxis.set_tick_params(color="white", labelsize=7)
        plt.setp(cb.ax.yaxis.get_ticklabels(), color="white")

    ax_proj.set_title(title, color=fg, fontsize=10, pad=6)
    ax_proj.axis("off")

    plt.suptitle("LiDAR → Camera Projection — All Inputs", color=fg, fontsize=12, y=0.98)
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
    print("  Rendering synthetic camera image...")
    image = make_synthetic_image(image_shape, R, t, K)

    visualize(
        image=image,
        uvs=uvs,
        depths=depths,
        points=points,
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
        points=points,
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
