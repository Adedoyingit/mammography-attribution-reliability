"""Lesion masks aligned to each region of interest.

CBIS-DDSM provides each lesion mask cropped to the lesion's bounding box, but not the
offset of the lesion crop relative to that box. The mask is therefore placed centred in
the crop and resized with it. The placement is checked by comparing mean intensity
inside and outside the mask (lesions are expected to be brighter than surroundings).
"""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


def aligned_mask(row, data_dir, size=224):
    """Mask of shape (size, size) in [0, 1], or None if the ROI has no mask."""
    if not isinstance(row.mask_relpath, str):
        return None
    m = cv2.imread(str(Path(data_dir) / "cbis_masks" / row.mask_relpath), cv2.IMREAD_GRAYSCALE)
    if m is None:
        return None
    m = (m > 127).astype(np.float32)
    H, W = int(row.crop_h), int(row.crop_w)
    h, w = m.shape
    canvas = np.zeros((H, W), np.float32)
    ys, xs = (H - h) // 2, (W - w) // 2                      # centred placement
    y0, x0 = max(0, ys), max(0, xs)
    y1, x1 = min(H, ys + h), min(W, xs + w)
    canvas[y0:y1, x0:x1] = m[y0 - ys:y1 - ys, x0 - xs:x1 - xs]
    return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)


def alignment_table(test_df, masks):
    """Intensity inside vs outside each placed mask, per ROI."""
    rows = []
    for r in test_df.itertuples():
        m = masks.get(r.roi_path)
        if m is None:
            continue
        img = cv2.imread(r.roi_path, cv2.IMREAD_GRAYSCALE).astype(np.float32)
        inside, outside = img[m > 0.5], img[m <= 0.5]
        rows.append({"roi_path": r.roi_path, "category": r.category, "mask_area_frac_224": float((m > 0.5).mean()),
                     "mean_in": inside.mean() if inside.size else np.nan,
                     "mean_out": outside.mean() if outside.size else np.nan})
    out = pd.DataFrame(rows)
    out["in_brighter"] = out.mean_in > out.mean_out
    return out
