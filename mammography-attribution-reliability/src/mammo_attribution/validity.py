"""Validity gate for attribution maps (step 1 of the framework).

Cascading randomisation (Adebayo et al. 2018): maps of the trained model are compared with maps after
re-initialising the classification head and after re-initialising all weights.

Input invariance: mean pairwise Spearman correlation between the maps of different images of one group.
A map that barely changes between images cannot describe them, even if it passes randomisation.
A model-method pair above a threshold fixed in advance (0.5) is invalid.

Faithfulness against a random map is computed with the other metrics (attribution.deletion_insertion).
"""
import copy
import itertools

import numpy as np
from scipy.stats import spearmanr

INVALID_ABOVE = 0.5


def rank_r(a, b):
    r = spearmanr(np.ravel(a), np.ravel(b)).correlation
    return np.nan if r is None else r


def mean_pairwise_r(maps):
    """Input-invariance statistic: mean pairwise Spearman correlation over all pairs of maps."""
    return float(np.nanmean([rank_r(maps[i], maps[j]) for i, j in itertools.combinations(range(len(maps)), 2)]))


def randomised_copy(model, backbone, full, device):
    """The model with its classification head (full=False) or all weights (full=True) re-initialised."""
    import torch
    import torch.nn as nn

    from .models import SingleBackbone
    torch.manual_seed(42)
    if full:
        return SingleBackbone(backbone, pretrained=False).to(device).eval()
    m = copy.deepcopy(model)
    for layer in m.classifier:
        if isinstance(layer, nn.Linear):
            nn.init.kaiming_uniform_(layer.weight, a=np.sqrt(5))
            nn.init.zeros_(layer.bias)
        elif isinstance(layer, nn.BatchNorm1d):
            layer.reset_parameters()
    return m.eval()


def validity_by_method(model, backbone, rand_images, inv_images, device, methods):
    """Randomisation and input invariance for every method of one specialist.
    `rand_images` and `inv_images` are lists of (input tensor, target class)."""
    from .attribution import all_maps
    head, full = randomised_copy(model, backbone, False, device), randomised_copy(model, backbone, True, device)
    r_head, r_full = {m: [] for m in methods}, {m: [] for m in methods}
    for x, t in rand_images:
        trained = all_maps(model, backbone, x, t, device)[0]
        hm, fm = all_maps(head, backbone, x, t, device)[0], all_maps(full, backbone, x, t, device)[0]
        for m in methods:
            r_head[m].append(rank_r(trained[m], hm[m]))
            r_full[m].append(rank_r(trained[m], fm[m]))
    inv = {m: [] for m in methods}
    for x, t in inv_images:
        maps = all_maps(model, backbone, x, t, device)[0]
        for m in methods:
            inv[m].append(maps[m])
    rows = []
    for m in methods:
        r_inv = mean_pairwise_r(inv[m])
        rows.append({"method": m, "head_random_r": float(np.nanmean(r_head[m])),
                     "full_random_r": float(np.nanmean(r_full[m])), "input_invariance": r_inv,
                     "invalid": r_inv > INVALID_ABOVE})
    return rows


def fixed_pattern_sensitivity(maps, shares=(0, 0.1, 0.2, 0.3, 0.4, 0.5), sigma=1.5, n_random=20, seed=0):
    """What the input-invariance test detects. Each normalised map is mixed with a fixed, input-independent
    pattern (a centred Gaussian on the map's grid) making up `share` of it, and the statistic is recomputed.
    Independent uniform random maps of the same size are scored for comparison (mean over `n_random` draws)."""
    maps = [np.asarray(m, float) for m in maps]
    n = maps[0].shape[0]
    yy, xx = np.mgrid[0:n, 0:n]
    c = (n - 1) / 2
    pattern = np.exp(-((yy - c) ** 2 + (xx - c) ** 2) / (2 * (sigma * n / 7) ** 2))
    pattern = (pattern - pattern.min()) / (pattern.max() - pattern.min())
    norm = [(m - m.min()) / (m.max() - m.min()) if m.max() > m.min() else m * 0 for m in maps]
    out = {f"share_{int(round(w * 100))}": mean_pairwise_r([(1 - w) * m + w * pattern for m in norm])
           for w in shares}
    rng = np.random.default_rng(seed)
    out["random_maps"] = float(np.mean([mean_pairwise_r([rng.random((n, n)) for _ in maps])
                                        for _ in range(n_random)]))
    return out
