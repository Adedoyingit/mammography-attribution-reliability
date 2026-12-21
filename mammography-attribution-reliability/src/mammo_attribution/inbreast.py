"""Lesion crops and masks from INbreast (external evaluation only).

Each mass or calcification-cluster outline in the INbreast XML files gives a crop of the full-field
mammogram (the outline's bounding box plus 6.35% padding per side, resized to 224 x 224, normalised per
crop) and a lesion mask (the outline filled in). Labels come from the BI-RADS assessment of the image:
1-2 benign, 4a-6 malignant, 3 excluded.
"""
import plistlib
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

BENIGN, MALIGNANT = {"1", "2"}, {"4a", "4b", "4c", "5", "6"}
PAD = 0.0635
_POINT = re.compile(r"\(\s*([-\d.]+)\s*,\s*([-\d.]+)")


def _to_uint8(a):
    a = a.astype(np.float32)
    a -= a.min()
    return (a / a.max() * 255).astype(np.uint8) if a.max() > 0 else a.astype(np.uint8)


def _case_id(v):
    try:
        return str(int(float(v)))
    except (ValueError, TypeError):
        return str(v).strip()


def extract(inbreast_root, out_dir):
    """Write crops to out_dir/inbreast_rois and masks to out_dir/inbreast_masks; return the ROI table."""
    import pydicom
    root, out_dir = Path(inbreast_root), Path(out_dir)
    xml_dir = next(p for p in root.rglob("AllXML") if p.is_dir())
    dcm_dir = next(p for p in root.rglob("AllDICOMs") if p.is_dir())
    meta = pd.read_excel(next(root.rglob("INbreast.xls")))
    meta.columns = [str(c).strip() for c in meta.columns]
    meta["case_id"] = meta["File Name"].map(_case_id)
    meta["bi_rads"] = meta["Bi-Rads"].astype(str).str.strip().str.lower()
    meta = meta.dropna(subset=["case_id"]).drop_duplicates("case_id").set_index("case_id")
    (out_dir / "inbreast_rois").mkdir(parents=True, exist_ok=True)
    (out_dir / "inbreast_masks").mkdir(parents=True, exist_ok=True)

    rows = []
    for xml in sorted(xml_dir.glob("*.xml")):
        case = xml.stem
        dcms = sorted(dcm_dir.glob(f"{case}_*.dcm"))
        br = meta.bi_rads.get(case)
        if not dcms or br not in BENIGN | MALIGNANT:
            continue
        rois = plistlib.load(open(xml, "rb"))["Images"][0].get("ROIs", [])
        wanted = [(r.get("Name", "").strip().lower(), r) for r in rois]
        wanted = [(n, r) for n, r in wanted if n in ("mass", "cluster")]
        if not wanted:
            continue
        ds = pydicom.dcmread(dcms[0])
        img = ds.pixel_array.astype(np.float32)
        if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
            img = img.max() - img
        H, W = img.shape
        patient = dcms[0].stem.split("_")[1]
        for i, (name, r) in enumerate(wanted):
            pts = np.array([[float(a), float(b)] for a, b in (_POINT.search(p).groups() for p in r.get("Point_px", []))])
            if len(pts) < 3:
                continue
            x0, y0 = pts.min(0)
            x1, y1 = pts.max(0)
            w, h = x1 - x0, y1 - y0
            x0, x1 = int(max(0, x0 - PAD * w)), int(min(W, x1 + PAD * w))
            y0, y1 = int(max(0, y0 - PAD * h)), int(min(H, y1 + PAD * h))
            if x1 - x0 < 8 or y1 - y0 < 8:
                continue
            crop = cv2.resize(_to_uint8(img[y0:y1, x0:x1]), (224, 224), interpolation=cv2.INTER_AREA)
            outline = np.zeros((y1 - y0, x1 - x0), np.uint8)
            cv2.fillPoly(outline, [np.round(pts - [x0, y0]).astype(np.int32)], 1)
            mask = cv2.resize(outline.astype(np.float32), (224, 224), interpolation=cv2.INTER_AREA)
            cat = "Mass" if name == "mass" else "Calcification"
            rel = f"inbreast_rois/{case}_{cat}_{i}.png"
            cv2.imwrite(str(out_dir / rel), crop)
            np.save(out_dir / "inbreast_masks" / f"{case}_{cat}_{i}.npy", mask)
            rows.append({"case_id": case, "patient_id": patient, "category": cat, "bi_rads": br,
                         "label": "Malignant" if br in MALIGNANT else "Benign", "label_idx": int(br in MALIGNANT),
                         "roi_path": rel, "mask_area_frac": float(mask.mean())})
    return pd.DataFrame(rows)


def load_mask(out_dir, roi_path):
    return np.load(Path(out_dir) / "inbreast_masks" / (Path(roi_path).stem + ".npy"))
