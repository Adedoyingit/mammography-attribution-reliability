"""Metrics computed from an attribution map (no deep-learning dependencies)."""
import cv2
import numpy as np


def normalise(cam):
    c = cam - cam.min()
    return c / c.max() if c.max() > 0 else c


def spatial_entropy(cam):
    """Entropy (bits) of the map treated as a probability distribution; lower = more concentrated."""
    p = np.clip(cam.astype(np.float64).ravel(), 0, None)
    if p.sum() == 0:
        return np.nan
    p = p / p.sum()
    p = p[p > 1e-10]
    return float(-(p * np.log2(p)).sum())


def localisation(cam, mask224):
    """Area fraction, energy in lesion, lift, pointing hit and its chance rate, on the map's own grid."""
    n = cam.shape[0]
    m = cv2.resize(mask224, (n, n), interpolation=cv2.INTER_AREA)
    area = float(m.mean())
    if cam.sum() <= 0 or area == 0:
        return {}
    e_in = float((cam * m).sum() / cam.sum())
    hit = m >= 0.5
    return {"area_frac": area, "energy_in_lesion": e_in, "lift": e_in / area,
            "pointing_hit": float(hit.ravel()[cam.argmax()]), "pointing_chance": float(hit.mean())}
