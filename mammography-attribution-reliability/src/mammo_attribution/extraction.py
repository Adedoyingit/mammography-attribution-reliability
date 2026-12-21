"""Extraction of lesion crops and masks from CBIS-DDSM.

CBIS-DDSM
    Each abnormality folder of the TCIA download is identified by the six fields in its
    name (finding type, original split, patient, laterality, view, abnormality number).
    Within a folder, the cropped lesion image and the binary lesion mask are told apart
    by pixel content (a mask has at most two grey levels) rather than by the series
    description, which is unreliable in the collection."""
import hashlib
import re
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

FOLDER_KEY = re.compile(r"(Mass|Calc)-(Training|Test)_(P_\d+)_(LEFT|RIGHT)_(CC|MLO)_(\d+)", re.I)


def to_uint8(arr, photometric="MONOCHROME2"):
    arr = arr.astype(np.float32)
    if photometric == "MONOCHROME1":
        arr = arr.max() - arr
    arr -= arr.min()
    if arr.max() > 0:
        arr /= arr.max()
    return (arr * 255).astype(np.uint8)


def parse_folder_key(text):
    """(finding type, original split, patient, laterality, view, abnormality number) or None."""
    m = FOLDER_KEY.search(str(text))
    if not m:
        return None
    cat, split, pid, lat, view, abn = m.groups()
    return ("Mass" if cat.lower() == "mass" else "Calcification", "train" if split.lower() == "training" else "test",
            pid.upper(), lat.upper(), view.upper(), int(abn))


def index_cbis_dicoms(dicom_root):
    """Map every abnormality key to the crop and mask DICOM files found in its folder."""
    import pydicom
    dicom_root = Path(dicom_root)
    index = defaultdict(list)
    for p in sorted(dicom_root.rglob("*.dcm")):
        key = next((parse_folder_key(a.name) for a in p.parents if FOLDER_KEY.fullmatch(a.name)), None)
        if key is None:
            continue                                   # full mammograms and other series
        dcm = pydicom.dcmread(str(p))
        arr = dcm.pixel_array
        index[key].append({"path": str(p), "shape": arr.shape,
                           "kind": "mask" if len(np.unique(arr)) <= 2 else "crop",
                           "photometric": str(getattr(dcm, "PhotometricInterpretation", "MONOCHROME2"))})
    return index


def pick_crop_and_mask(entries):
    crops = sorted((e for e in entries if e["kind"] == "crop"), key=lambda e: e["shape"][0] * e["shape"][1])
    masks = [e for e in entries if e["kind"] == "mask"]
    return (crops[0] if crops else None), (masks[0] if masks else None)


def extract_cbis_roi(crop_entry, mask_entry, out_root, relpath, img_size=224):
    """Write the 224-pixel crop and the lesion mask cropped to its bounding box."""
    import pydicom
    out_root = Path(out_root)
    img = to_uint8(pydicom.dcmread(crop_entry["path"]).pixel_array, crop_entry["photometric"])
    small = cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_AREA)
    (out_root / "cbis_rois" / relpath).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_root / "cbis_rois" / relpath), small)
    rec = {"crop_h": img.shape[0], "crop_w": img.shape[1], "crop_md5": hashlib.md5(small.tobytes()).hexdigest()}
    if mask_entry is not None:
        m = pydicom.dcmread(mask_entry["path"]).pixel_array > 0
        ys, xs = np.where(m)
        if len(ys):
            y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            (out_root / "cbis_masks" / relpath).parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out_root / "cbis_masks" / relpath), (m[y0:y1, x0:x1] * 255).astype(np.uint8))
            rec.update({"mask_relpath": relpath, "mask_bbox_y0": int(y0), "mask_bbox_y1": int(y1),
                        "mask_bbox_x0": int(x0), "mask_bbox_x1": int(x1), "mask_area_px": int(m.sum())})
    return rec
