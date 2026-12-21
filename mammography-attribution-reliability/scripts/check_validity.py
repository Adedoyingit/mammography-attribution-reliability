"""Validity gate (GPU): lesion-mask alignment, cascading randomisation and input invariance.

1. Grad-CAM for all four backbones -> randomisation.csv, input_invariance.csv (which backbones are valid).
2. Every attribution method for the valid backbones -> validity_by_method.csv.

Uses the seed-42 specialists, 10 test ROIs per specialist for randomisation (5 benign, 5 malignant) and
50 test ROIs per specialist for input invariance (threshold 0.5, fixed in advance).

Example
-------
    python scripts/check_validity.py --data data/cbis --models runs/specialists/models --out results/validity
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))  # run without installing the package

import argparse  # noqa: E402

import cv2  # noqa: E402
import pandas as pd  # noqa: E402

from mammo_attribution.attribution import METHODS  # noqa: E402
from mammo_attribution.config import BACKBONES, FINDING_TYPES, specialist_tag  # noqa: E402
from mammo_attribution.data import eval_transform, load_splits  # noqa: E402
from mammo_attribution.masks import aligned_mask, alignment_table  # noqa: E402
from mammo_attribution.models import load_specialist  # noqa: E402
from mammo_attribution.reproducibility import DEVICE, free_memory  # noqa: E402
from mammo_attribution.validity import INVALID_ABOVE, validity_by_method  # noqa: E402

TFM = eval_transform(224, clip=4.0)


def tensor(path):
    img = cv2.cvtColor(cv2.imread(path, cv2.IMREAD_GRAYSCALE), cv2.COLOR_GRAY2RGB)
    return TFM(image=img)["image"].unsqueeze(0)


def samples(test, finding):
    sub = test[test.category == finding]
    rand_rois = pd.concat([sub[sub.label == lab].sample(5, random_state=42) for lab in ("Benign", "Malignant")])
    inv_rois = sub.sample(min(50, len(sub)), random_state=7)
    return ([(tensor(r.roi_path), r.label_idx) for r in rand_rois.itertuples()],
            [(tensor(r.roi_path), r.label_idx) for r in inv_rois.itertuples()])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--models", type=Path, required=True, help="folder with S_<finding>_<backbone>_seed<n>_best.pth")
    ap.add_argument("--out", type=Path, default=Path("results/validity"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    _, _, test = load_splits(args.data)

    masks = {r.roi_path: aligned_mask(r, args.data) for r in test.itertuples()}
    alignment_table(test, {k: v for k, v in masks.items() if v is not None}).to_csv(
        args.out / "mask_alignment.csv", index=False)

    gate = []
    for f in FINDING_TYPES:
        rand_images, inv_images = samples(test, f)
        for b in BACKBONES:
            model = load_specialist(args.models / f"{specialist_tag(f, b, 42)}_best.pth", b, DEVICE)
            g = validity_by_method(model, b, rand_images, inv_images, DEVICE, ["gradcam"])[0]
            gate.append({"finding": f, "backbone": b, "head_random_r": g["head_random_r"],
                         "full_random_r": g["full_random_r"], "mean_pairwise_r": g["input_invariance"],
                         "invalid": g["invalid"]})
            print(f"{f:<14} {b:<16} Grad-CAM randomisation {g['head_random_r']:+.3f} / {g['full_random_r']:+.3f}"
                  f"   input invariance {g['input_invariance']:.3f}")
            del model
            free_memory()
    gate = pd.DataFrame(gate)
    gate[["finding", "backbone", "head_random_r", "full_random_r"]].to_csv(args.out / "randomisation.csv", index=False)
    gate[["finding", "backbone", "mean_pairwise_r", "invalid"]].to_csv(args.out / "input_invariance.csv", index=False)
    valid = [b for b in BACKBONES if not gate[gate.backbone == b].invalid.any()]
    print("Valid backbones:", valid, f"(input invariance at most {INVALID_ABOVE})")

    by_method = []
    for f in FINDING_TYPES:
        rand_images, inv_images = samples(test, f)
        for b in valid:
            model = load_specialist(args.models / f"{specialist_tag(f, b, 42)}_best.pth", b, DEVICE)
            for row in validity_by_method(model, b, rand_images, inv_images, DEVICE, METHODS):
                by_method.append({"finding": f, "backbone": b, **row})
            print(f"{f:<14} {b:<16} every method done")
            del model
            free_memory()
    pd.DataFrame(by_method).to_csv(args.out / "validity_by_method.csv", index=False)


if __name__ == "__main__":
    main()
