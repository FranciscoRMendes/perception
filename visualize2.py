"""
Real-world LiDAR → Camera Projection — KITTI Raw Data.

Downloads a small KITTI raw-data sequence on first run and caches it locally.
Uses real camera images and Velodyne scans; no synthetic data.

Usage:
    python visualize2.py               # auto-download, show frame 0
    python visualize2.py --frame 10    # specific frame
    python visualize2.py --data /path/to/cache  # custom cache directory

Dataset : KITTI Raw Data, sequence 2011_09_26_drive_0002_sync
          Geiger et al., IJRR 2013 — https://www.cvlibs.net/datasets/kitti/
License : Creative Commons Attribution-NonCommercial-ShareAlike 3.0

KITTI raw-data directory layout after extraction:
    <cache>/
        2011_09_26/
            calib_cam_to_cam.txt
            calib_velo_to_cam.txt
            2011_09_26_drive_0002_sync/
                image_02/data/0000000000.png  ...
                velodyne_points/data/0000000000.bin  ...
"""

import argparse
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

from kitti_utils import load_velodyne, load_image, project_kitti
from visualize import visualize


# ── Dataset constants ──────────────────────────────────────────────────────────

DATE  = "2011_09_26"
DRIVE = "0002"
SEQ   = f"{DATE}_drive_{DRIVE}_sync"

_S3        = "https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data"
CALIB_URL  = f"{_S3}/{DATE}_calib.zip"
DATA_URL   = f"{_S3}/{DATE}_drive_{DRIVE}/{SEQ}.zip"

DEFAULT_CACHE = Path("data") / "kitti_raw"


# ── Calibration loader (raw-data format) ──────────────────────────────────────

def load_raw_calib(date_dir: Path) -> dict:
    """Parse KITTI raw-data calibration files.

    Reads:
        calib_velo_to_cam.txt  → Tr_velo_to_cam  (3, 4)
        calib_cam_to_cam.txt   → R0_rect (3, 3), P2 (3, 4)

    Returns a dict with keys Tr_velo_to_cam, R0_rect, P2 — identical to the
    dict returned by kitti_utils.load_calib so that project_kitti() can be
    reused without modification.
    """
    def _parse(path: Path) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        with open(path) as fh:
            for line in fh:
                if ":" not in line:
                    continue
                key, val = line.split(":", 1)
                try:
                    out[key.strip()] = np.fromstring(val, sep=" ")
                except ValueError:
                    pass   # skip non-numeric header lines
        return out

    vc = _parse(date_dir / "calib_velo_to_cam.txt")
    Tr_velo_to_cam = np.hstack([vc["R"].reshape(3, 3), vc["T"].reshape(3, 1)])

    cc = _parse(date_dir / "calib_cam_to_cam.txt")
    R0_rect = cc["R_rect_00"].reshape(3, 3)
    P2      = cc["P_rect_02"].reshape(3, 4)

    return {"Tr_velo_to_cam": Tr_velo_to_cam, "R0_rect": R0_rect, "P2": P2}


# ── Download helpers ───────────────────────────────────────────────────────────

def _download_and_extract(url: str, dest_dir: Path, label: str) -> None:
    """Stream-download a zip from url and extract it into dest_dir."""
    print(f"Downloading {label}")
    print(f"  {url}")

    req = urllib.request.Request(url, headers={"User-Agent": "kitti-visualizer/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        total = int(resp.headers.get("Content-Length", 0))
        buf = bytearray()
        while chunk := resp.read(1 << 16):   # 64 KB chunks
            buf.extend(chunk)
            mb = len(buf) / 1e6
            suffix = f" / {total/1e6:.0f} MB  ({100*len(buf)/total:.0f}%)" if total else " MB"
            print(f"  {mb:.1f}{suffix}", end="\r")
    print()

    dest_dir.mkdir(parents=True, exist_ok=True)
    print(f"  Extracting → {dest_dir}")
    with zipfile.ZipFile(io.BytesIO(bytes(buf))) as zf:
        zf.extractall(dest_dir)
    print("  Done.\n")


def ensure_data(cache_dir: Path) -> tuple[Path, Path]:
    """Download and cache the sequence if needed.

    Returns:
        date_dir : path containing calib_*.txt files
        seq_dir  : path containing image_02/ and velodyne_points/
    """
    date_dir = cache_dir / DATE
    seq_dir  = date_dir / SEQ

    if not (date_dir / "calib_cam_to_cam.txt").exists():
        _download_and_extract(CALIB_URL, cache_dir,
                              f"KITTI calibration  ({DATE},  ~100 KB)")

    if not seq_dir.exists():
        print(f"Sequence data is ~150–250 MB (one-time download, cached in {cache_dir}).")
        _download_and_extract(DATA_URL, cache_dir,
                              f"KITTI sequence  {SEQ}")

    return date_dir, seq_dir


# ── Frame visualizer ───────────────────────────────────────────────────────────

def run_frame(date_dir: Path, seq_dir: Path, frame: int) -> None:
    """Load one frame and display the three-panel visualization."""
    idx        = f"{frame:010d}"
    image_path = seq_dir / "image_02" / "data" / f"{idx}.png"
    velo_path  = seq_dir / "velodyne_points" / "data" / f"{idx}.bin"

    for p in (image_path, velo_path):
        if not p.exists():
            raise FileNotFoundError(
                f"Missing: {p}\n"
                f"Check that frame {frame} exists in {seq_dir}."
            )

    print(f"Frame {frame:04d} — loading …")
    calib  = load_raw_calib(date_dir)
    image  = load_image(image_path)
    points = load_velodyne(velo_path)[:, :3]   # drop intensity column

    uvs, mask = project_kitti(
        points=points,
        Tr_velo_to_cam=calib["Tr_velo_to_cam"],
        R0_rect=calib["R0_rect"],
        P2=calib["P2"],
        image_shape=image.shape[:2],
    )
    depths = np.linalg.norm(points[mask], axis=1)

    print(f"  LiDAR points   : {len(points):,}")
    print(f"  In-image hits  : {len(uvs):,}")

    visualize(
        image=image,
        uvs=uvs,
        depths=depths,
        points=points,
        image_shape=image.shape[:2],
        title=f"KITTI Raw  ·  {SEQ}  ·  frame {frame:04d}",
    )


# ── Entry point ────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Visualize real-world KITTI raw data (auto-downloaded).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--data", metavar="DIR", default=str(DEFAULT_CACHE),
        help=f"Local cache directory for downloaded data (default: {DEFAULT_CACHE}).",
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
