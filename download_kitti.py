"""
KITTI Object Detection dataset downloader / setup helper.

The KITTI sensor data requires a free registration at:
    https://www.cvlibs.net/datasets/kitti/eval_object.php

After registering, download these three zip files into the same directory:
    data_object_image_2.zip   (left color images,    ~12 GB for training)
    data_object_velodyne.zip  (velodyne point clouds, ~29 GB for training)
    data_object_calib.zip     (calibration files,    ~  2 MB)

Then run this script to unpack them into the expected layout:
    python download_kitti.py --unpack /path/to/downloaded/zips --out /path/to/kitti

The resulting directory will look like:
    /path/to/kitti/
        calib/      000000.txt  000001.txt  ...
        image_2/    000000.png  000001.png  ...
        velodyne/   000000.bin  000001.bin  ...

Then visualize:
    python visualize.py --kitti /path/to/kitti --frame 0

---
Alternatively, the KITTI Raw Data mini-set (no registration needed for some mirrors)
can be used by converting its structure. See README for details.
"""

import argparse
import zipfile
from pathlib import Path


DOWNLOAD_URL = "https://www.cvlibs.net/datasets/kitti/eval_object.php"

EXPECTED_ZIPS = {
    "data_object_calib.zip":   "calib",
    "data_object_image_2.zip": "image_2",
    "data_object_velodyne.zip": "velodyne",
}


def print_instructions() -> None:
    print(
        "\n"
        "KITTI Object Detection Dataset — Download Instructions\n"
        "======================================================\n\n"
        "1. Register (free) at:\n"
        f"       {DOWNLOAD_URL}\n\n"
        "2. Download these three files:\n"
        "       data_object_calib.zip        (~2 MB)\n"
        "       data_object_image_2.zip      (~12 GB, training split)\n"
        "       data_object_velodyne.zip     (~29 GB, training split)\n\n"
        "3. Run:\n"
        "       python download_kitti.py --unpack /path/to/zips --out /path/to/kitti\n\n"
        "4. Visualize:\n"
        "       python visualize.py --kitti /path/to/kitti --frame 0\n"
    )


def unpack(zip_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for zip_name, subdir in EXPECTED_ZIPS.items():
        zip_path = zip_dir / zip_name
        if not zip_path.exists():
            print(f"[skip] {zip_name} not found in {zip_dir}")
            continue

        print(f"Unpacking {zip_name}...")
        with zipfile.ZipFile(zip_path) as zf:
            for member in zf.namelist():
                # KITTI zips put files under training/image_2/, training/velodyne/, etc.
                # We strip the leading path components to get a flat layout.
                parts = Path(member).parts
                if len(parts) < 3:
                    continue   # skip top-level dirs
                # parts: ('training', 'image_2', '000000.png')  →  keep last two
                rel = Path(*parts[-2:])
                dest = out_dir / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                if not member.endswith("/"):
                    dest.write_bytes(zf.read(member))

    print(f"\nDone. Data written to: {out_dir}")
    print("Run:  python visualize.py --kitti", out_dir, "--frame 0")


def check(data_dir: Path) -> None:
    """Verify that the expected files exist."""
    issues = []
    for subdir in ("calib", "image_2", "velodyne"):
        d = data_dir / subdir
        if not d.is_dir():
            issues.append(f"Missing directory: {d}")
        else:
            files = sorted(d.iterdir())
            if not files:
                issues.append(f"Empty directory: {d}")
            else:
                print(f"  {subdir}/  — {len(files)} files  (first: {files[0].name})")
    if issues:
        for issue in issues:
            print(f"[!] {issue}")
    else:
        print("\nAll OK. Try:  python visualize.py --kitti", data_dir)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="KITTI dataset setup helper.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--unpack", metavar="ZIP_DIR",
                        help="Directory containing the downloaded .zip files.")
    parser.add_argument("--out", metavar="OUT_DIR",
                        help="Output directory for unpacked data.")
    parser.add_argument("--check", metavar="DATA_DIR",
                        help="Verify an existing KITTI data directory.")
    args = parser.parse_args()

    if args.unpack:
        if not args.out:
            parser.error("--unpack requires --out")
        unpack(Path(args.unpack), Path(args.out))
    elif args.check:
        check(Path(args.check))
    else:
        print_instructions()


if __name__ == "__main__":
    main()
