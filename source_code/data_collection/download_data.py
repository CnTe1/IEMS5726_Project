"""Download Food.com raw data from Kaggle.

The dataset is publicly available at:
    https://www.kaggle.com/datasets/shuyangli94/food-com-recipes-and-user-interactions

Requirements:
    pip install kaggle
    Place your kaggle.json API token in %USERPROFILE%\\.kaggle\\ (Windows)
    or ~/.kaggle/ (Linux/macOS).

Run from the project root:
    python source_code/data_collection/download_data.py
"""

from __future__ import annotations

import shutil
import sys
import zipfile
from pathlib import Path

DATASET = "shuyangli94/food-com-recipes-and-user-interactions"
REQUIRED_FILES = ["RAW_recipes.csv", "RAW_interactions.csv"]

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"


def check_already_downloaded() -> bool:
    missing = [f for f in REQUIRED_FILES if not (RAW_DIR / f).exists()]
    if not missing:
        print(f"All raw files already present in {RAW_DIR}")
        return True
    print(f"Missing files: {missing}")
    return False


def download_with_kaggle_api() -> None:
    try:
        import kaggle  # noqa: F401
    except ImportError:
        print("kaggle package not found. Install with: pip install kaggle")
        print("Then configure your API token at https://github.com/Kaggle/kaggle-api")
        sys.exit(1)

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = PROJECT_ROOT / ".kaggle_download_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    print(f"Downloading dataset: {DATASET}")
    import subprocess
    result = subprocess.run(
        ["kaggle", "datasets", "download", "-d", DATASET, "-p", str(tmp_dir), "--unzip"],
        check=False,
    )
    if result.returncode != 0:
        print("Kaggle download failed. See error above.")
        shutil.rmtree(tmp_dir, ignore_errors=True)
        sys.exit(1)

    for filename in REQUIRED_FILES:
        src = tmp_dir / filename
        dst = RAW_DIR / filename
        if src.exists():
            shutil.move(str(src), str(dst))
            print(f"  Moved {filename} -> {dst}")
        else:
            print(f"  Warning: {filename} not found in downloaded archive.")

    shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> None:
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Target directory: {RAW_DIR}")

    if check_already_downloaded():
        return

    print("\nAttempting download via Kaggle API...")
    download_with_kaggle_api()

    missing = [f for f in REQUIRED_FILES if not (RAW_DIR / f).exists()]
    if missing:
        print(f"\nStill missing: {missing}")
        print("Please download manually from:")
        print("  https://www.kaggle.com/datasets/shuyangli94/food-com-recipes-and-user-interactions")
        print(f"and place the files in {RAW_DIR}")
        sys.exit(1)
    else:
        print(f"\nAll raw files are ready in {RAW_DIR}")


if __name__ == "__main__":
    main()
