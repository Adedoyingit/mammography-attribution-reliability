"""Lesion crops and masks from INbreast (external evaluation).

Needs the INbreast release (folders AllDICOMs and AllXML and the file INbreast.xls), which is available from
its authors on request and is not redistributed here.

Example
-------
    python scripts/extract_inbreast.py --root /path/to/INbreast --out data/inbreast
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # run without installing the package

import argparse  # noqa: E402

from mammo_attribution.inbreast import extract  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True, help="INbreast release folder")
    ap.add_argument("--out", type=Path, default=Path("data/inbreast"))
    args = ap.parse_args()
    rois = extract(args.root, args.out)
    rois.to_csv(args.out / "inbreast_rois.csv", index=False)
    print(rois.groupby(["category", "label"]).agg(rois=("roi_path", "size"), patients=("patient_id", "nunique")))


if __name__ == "__main__":
    main()
