"""Download the dataset from Kaggle into data/raw/.

    python scripts/download_data.py                 # the file named in src/config.py
    python scripts/download_data.py --all           # every file in the dataset
    python scripts/download_data.py --file <name>   # one specific file

Prerequisite — a Kaggle API token:
    1. kaggle.com -> Settings -> API -> "Create New Token"  (downloads kaggle.json)
    2. move it to  %USERPROFILE%\\.kaggle\\kaggle.json   (Windows)
                   ~/.kaggle/kaggle.json                 (macOS / Linux)

Raw files are gitignored on purpose: they exceed GitHub's 100 MB per-file limit.
Each teammate runs this once, locally.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import DATA_RAW, KAGGLE_DATASET, RAW_FILENAME  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--all", action="store_true", help="download every file in the dataset")
    ap.add_argument("--file", help="download one named file")
    args = ap.parse_args()

    if not KAGGLE_DATASET:
        print("src/config.py: KAGGLE_DATASET is empty.")
        print("Fill it from docs/00_PROJECT_CHARTER.md section 4 before running this.")
        return 1

    if args.all:
        target = None
        needs_download = True
    else:
        target = args.file or RAW_FILENAME
        if not target:
            print("No file specified and src/config.py: RAW_FILENAME is empty.")
            print("Use --file <name>, or --all.")
            return 1
        needs_download = not (DATA_RAW / target).exists()
        if not needs_download:
            print(f"[skip] {target} already present")

    if needs_download:
        try:
            from kaggle.api.kaggle_api_extended import KaggleApi
            api = KaggleApi()
            api.authenticate()
        except ImportError:
            print("The `kaggle` package is missing. Run: pip install -r requirements.txt")
            return 1
        # kaggle 2.2.5 ends a failed authenticate() with sys.exit(1), which
        # raises SystemExit - not an Exception - so catching Exception alone
        # made the fallback instructions below unreachable.
        except (Exception, SystemExit) as exc:  # noqa: BLE001 — show the real cause
            print(f"Kaggle authentication failed: {exc}\n")
            print("Place kaggle.json as described in this file's docstring, or download")
            print(f"manually from https://www.kaggle.com/datasets/{KAGGLE_DATASET}")
            print(f"and drop the files into {DATA_RAW}")
            return 1

        DATA_RAW.mkdir(parents=True, exist_ok=True)
        if args.all:
            print(f"[get ] whole dataset {KAGGLE_DATASET}")
            api.dataset_download_files(KAGGLE_DATASET, path=str(DATA_RAW), unzip=True)
        else:
            print(f"[get ] {target} — this can take several minutes")
            # Without unzip=True the API leaves `<name>.zip` on disk, which
            # src/data/loading.py cannot find.
            api.dataset_download_file(
                KAGGLE_DATASET, target, path=str(DATA_RAW), force=False, quiet=False
            )
            archive = DATA_RAW / f"{target}.zip"
            if archive.exists():
                import zipfile

                print(f"[unzip] {archive.name}")
                with zipfile.ZipFile(archive) as zf:
                    zf.extractall(DATA_RAW)
                archive.unlink()

    print(f"\nFiles in {DATA_RAW.relative_to(Path.cwd()) if DATA_RAW.is_relative_to(Path.cwd()) else DATA_RAW}:")
    for p in sorted(DATA_RAW.glob("*")):
        if p.name != ".gitkeep":
            print(f"  {p.name:<45} {p.stat().st_size / 1e6:>8.1f} MB")

    print(
        "\nBefore trusting this download, verify it is the snapshot you expect:\n"
        "  - row and column counts match the dataset page\n"
        "  - the time range covers what your cohort filter assumes\n"
        "A different snapshot of the same dataset silently changes your results."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
