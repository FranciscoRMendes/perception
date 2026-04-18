"""
Radar Detection Visualizer.

Shows four ways to look at the same synthetic radar detections:
  1. Polar plot         — native radar space (r, θ), colour = velocity
  2. BEV Cartesian      — top-down x/y after spherical → Cartesian conversion
  3. 3D scatter         — x/y/z with elevation angle (φ) visible
  4. Velocity histogram — distribution of radial velocities

Usage:
    python visualize_radar.py
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D   # noqa: F401  (registers 3d projection)


# ── Synthetic radar detections ─────────────────────────────────────────────────

def make_detections(n: int = 40, seed: int = 0) -> np.ndarray:
    """Return (N, 4) array of synthetic detections [r, theta, phi, v].

    Simulates three clusters of objects:
        - Cluster A: vehicles ahead       (~30m, small azimuth, approaching)
        - Cluster B: pedestrian to right  (~10m, wide azimuth, slow)
        - Cluster C: static clutter       (~50m, mixed azimuth, ~0 velocity)
    """
    rng = np.random.default_rng(seed)

    def cluster(n, r_mu, r_sig, theta_mu, theta_sig, phi_mu, phi_sig, v_mu, v_sig):
        r     = rng.normal(r_mu,     r_sig,     n).clip(1)
        theta = rng.normal(theta_mu, theta_sig, n)
        phi   = rng.normal(phi_mu,   phi_sig,   n)
        v     = rng.normal(v_mu,     v_sig,     n)
        return np.column_stack([r, theta, phi, v])

    A = cluster(n // 2, r_mu=30, r_sig=3,  theta_mu=0.0,  theta_sig=0.15,
                        phi_mu=0.0, phi_sig=0.05, v_mu=-8,  v_sig=1)
    B = cluster(n // 4, r_mu=10, r_sig=1,  theta_mu=0.6,  theta_sig=0.1,
                        phi_mu=0.0, phi_sig=0.03, v_mu=-1,  v_sig=0.5)
    C = cluster(n // 4, r_mu=50, r_sig=5,  theta_mu=-0.3, theta_sig=0.3,
                        phi_mu=0.0, phi_sig=0.02, v_mu=0,   v_sig=0.3)
    return np.vstack([A, B, C])


# ── Spherical → Cartesian ──────────────────────────────────────────────────────

def to_cartesian(detections: np.ndarray) -> np.ndarray:
    """Convert (N, 4) [r, theta, phi, v] → (N, 3) [x, y, z]."""
    r, theta, phi = detections[:, 0], detections[:, 1], detections[:, 2]
    x = r * np.cos(phi) * np.cos(theta)
    y = r * np.cos(phi) * np.sin(theta)
    z = r * np.sin(phi)
    return np.column_stack([x, y, z])


# ── Plotting ───────────────────────────────────────────────────────────────────

def plot(detections: np.ndarray) -> None:
    points = to_cartesian(detections)
    r, theta, v = detections[:, 0], detections[:, 1], detections[:, 3]

    # velocity → colour (blue = approaching, red = receding)
    vmin, vmax = v.min(), v.max()
    cmap = "coolwarm"

    fig = plt.figure(figsize=(14, 10))
    fig.suptitle("Radar Detection Visualizer", fontsize=14, fontweight="bold")

    # ── 1. Polar plot ──────────────────────────────────────────────────────────
    ax1 = fig.add_subplot(2, 2, 1, projection="polar")
    sc1 = ax1.scatter(theta, r, c=v, cmap=cmap, vmin=vmin, vmax=vmax,
                      s=60, alpha=0.85)
    ax1.set_title("1. Polar (native radar space)\nr = range, θ = azimuth",
                  pad=12, fontsize=10)
    ax1.set_theta_zero_location("N")   # 0° points up (ahead of car)
    ax1.set_theta_direction(-1)        # clockwise, like a compass
    plt.colorbar(sc1, ax=ax1, label="radial velocity (m/s)", shrink=0.7)

    # ── 2. BEV Cartesian ──────────────────────────────────────────────────────
    ax2 = fig.add_subplot(2, 2, 2)
    sc2 = ax2.scatter(points[:, 1], points[:, 0],   # y=lateral, x=forward
                      c=v, cmap=cmap, vmin=vmin, vmax=vmax, s=60, alpha=0.85)
    ax2.axhline(0, color="gray", linewidth=0.5, linestyle="--")
    ax2.axvline(0, color="gray", linewidth=0.5, linestyle="--")
    ax2.scatter(0, 0, marker="^", color="black", s=120, label="ego vehicle", zorder=5)
    ax2.set_xlabel("lateral y (m)")
    ax2.set_ylabel("forward x (m)")
    ax2.set_title("2. Bird's Eye View (Cartesian)\nafter spherical → x/y conversion",
                  fontsize=10)
    ax2.legend(fontsize=8)
    ax2.set_aspect("equal")
    plt.colorbar(sc2, ax=ax2, label="radial velocity (m/s)", shrink=0.7)

    # ── 3. 3D scatter ─────────────────────────────────────────────────────────
    ax3 = fig.add_subplot(2, 2, 3, projection="3d")
    sc3 = ax3.scatter(points[:, 0], points[:, 1], points[:, 2],
                      c=v, cmap=cmap, vmin=vmin, vmax=vmax, s=60, alpha=0.85)
    ax3.set_xlabel("x forward (m)")
    ax3.set_ylabel("y lateral (m)")
    ax3.set_zlabel("z up (m)")
    ax3.set_title("3. 3D Scatter\nelevation angle φ visible on z-axis", fontsize=10)
    plt.colorbar(sc3, ax=ax3, label="radial velocity (m/s)", shrink=0.7)

    # ── 4. Velocity histogram ─────────────────────────────────────────────────
    ax4 = fig.add_subplot(2, 2, 4)
    ax4.hist(v, bins=20, color="steelblue", edgecolor="white")
    ax4.axvline(0, color="red", linestyle="--", label="stationary")
    ax4.set_xlabel("radial velocity (m/s)")
    ax4.set_ylabel("count")
    ax4.set_title("4. Velocity Distribution\nnegative = approaching, positive = receding",
                  fontsize=10)
    ax4.legend(fontsize=8)

    plt.tight_layout()
    plt.show()


# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    detections = make_detections(n=80)
    print(f"Detections shape : {detections.shape}  (N, 4) → [r, theta, phi, v]")
    print(f"Range            : {detections[:, 0].min():.1f} – {detections[:, 0].max():.1f} m")
    print(f"Azimuth          : {np.degrees(detections[:, 1].min()):.1f}° – "
          f"{np.degrees(detections[:, 1].max()):.1f}°")
    print(f"Velocity         : {detections[:, 3].min():.1f} – {detections[:, 3].max():.1f} m/s")
    plot(detections)
