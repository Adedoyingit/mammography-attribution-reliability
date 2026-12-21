"""Attribution maps and deletion/insertion faithfulness.

All maps are computed for the logit of the ground-truth class.

Final feature map A (7 x 7 for a 224-pixel input), gradient G = dy/dA:
    Grad-CAM     ReLU( sum_k mean_ij(G_k) * A_k )                       (Selvaraju et al. 2017)
    HiResCAM     ReLU( sum_k G_k * A_k )                                (Draelos and Carin 2020)
    Grad-CAM++   second-order weights of Chattopadhay et al. (2018)
    ShapleyCAM   weights = spatial mean of (gradient - 0.5 * Hessian-vector product) of the
                 ReST utility (logit - cross-entropy)                    (Cai 2025)
    KPCA-CAM     first kernel principal component (sigmoid kernel) of the activations; no gradients
                                                                         (Karmani et al. 2024)
Stride-8 stage (28 x 28):
    LayerCAM     ReLU( sum_k ReLU(G_k) * A_k ), elementwise              (Jiang et al. 2021)

HiResCAM equals Grad-CAM when global average pooling directly follows the final feature map,
as in every backbone here. The implementations were checked against pytorch-grad-cam 1.5.7.
"""
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.decomposition import KernelPCA

from .metrics import normalise

# Stride-8 stage of each backbone, used for LayerCAM.
LAYERCAM_LAYER = {"resnet50": "layer2", "efficientnet_b0": "blocks.2",
                  "densenet121": "features.denseblock2", "convnext_tiny": "stages.1"}
METHODS = ["gradcam", "hirescam", "gradcampp", "shapleycam", "kpcacam", "layercam"]
# Label-preserving test-time flips used for consensus maps (dims of an N x C x H x W tensor).
FLIPS = {"h": [3], "v": [2], "hv": [2, 3]}
DELETION_STEPS = np.linspace(0, 1, 11)


def _module(model, dotted):
    m = model.backbone
    for part in dotted.split("."):
        m = m[int(part)] if part.isdigit() else getattr(m, part)
    return m


def _capture(model, backbone):
    """Keep the final and the stride-8 feature maps, with their gradients."""
    store = {}

    def keep(module, inputs, output):          # a forward hook must return None
        output.retain_grad()
        store["mid"] = output

    hook = _module(model, LAYERCAM_LAYER[backbone]).register_forward_hook(keep)
    forward_features = model.backbone.forward_features

    def capture(inp):
        f = forward_features(inp)
        f.retain_grad()
        store["last"] = f
        return f

    model.backbone.forward_features = capture

    def release():
        model.backbone.forward_features = forward_features
        hook.remove()

    return store, release


def kpca_map(act):
    """KPCA-CAM from a K x H x W activation array (float32, as in the reference implementation)."""
    act = np.nan_to_num(act.astype(np.float32))
    r = act.reshape(act.shape[0], -1).T
    r = r - r.mean(axis=0)
    proj = KernelPCA(n_components=1, kernel="sigmoid", gamma=None).fit_transform(r)
    return np.maximum(proj.reshape(act.shape[1:]), 0).astype(np.float32)


def gradient_maps(model, backbone, x, target, device):
    """One forward/backward pass: Grad-CAM, HiResCAM, Grad-CAM++, KPCA-CAM and LayerCAM.
    Returns (dict of maps, true-class probability)."""
    store, release = _capture(model, backbone)
    try:
        logits = model(x.to(device))["main_logits"]
        model.zero_grad()
        logits[0, target].backward()
        prob = F.softmax(logits, 1)[0, target].item()
        a, g = store["last"].detach(), store["last"].grad.detach()
        gradcam = F.relu((g.mean(dim=(2, 3), keepdim=True) * a).sum(1))[0]
        hirescam = F.relu((g * a).sum(1))[0]
        g2, g3 = g ** 2, g ** 3
        alpha = g2 / (2 * g2 + a.sum(dim=(2, 3), keepdim=True) * g3 + 1e-6)
        alpha = torch.where(g != 0, alpha, torch.zeros_like(alpha))
        gradcampp = F.relu(((F.relu(g) * alpha).sum(dim=(2, 3), keepdim=True) * a).sum(1))[0]
        am, gm = store["mid"].detach(), store["mid"].grad.detach()
        layercam = F.relu((F.relu(gm) * am).sum(1))[0]
        maps = {k: v.cpu().numpy() for k, v in dict(gradcam=gradcam, hirescam=hirescam, gradcampp=gradcampp,
                                                       layercam=layercam).items()}
        maps["kpcacam"] = kpca_map(a[0].cpu().numpy())
    finally:
        release()
    return maps, prob


def shapley_map(model, backbone, x, target, device):
    """ShapleyCAM at the final feature map."""
    store, release = _capture(model, backbone)
    try:
        logits = model(x.to(device))["main_logits"]
        u = logits[0, target] - F.cross_entropy(logits, torch.tensor([target], device=logits.device))
        a = store["last"]
        g = torch.autograd.grad(u, a, create_graph=True)[0]
        hvp = torch.autograd.grad(g, a, grad_outputs=a, allow_unused=True)[0]
        if hvp is None:
            hvp = torch.zeros_like(g)
        w = (g - 0.5 * hvp).detach().mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * a.detach()).sum(1))[0].cpu().numpy()
    finally:
        release()
        model.zero_grad(set_to_none=True)
    return cam


def all_maps(model, backbone, x, target, device):
    """Every method in METHODS for one image. Returns (dict of raw maps, true-class probability)."""
    maps, prob = gradient_maps(model, backbone, x, target, device)
    maps["shapleycam"] = shapley_map(model, backbone, x, target, device)
    return maps, prob


def flip_averaged(model, backbone, x, target, device, first, methods=("gradcam", "layercam")):
    """Normalised maps averaged over the identity (`first`, the maps already computed) and the three flips,
    each flipped map mapped back to the original frame."""
    acc = {m: [normalise(first[m])] for m in methods}
    for dims in FLIPS.values():
        fm, _ = gradient_maps(model, backbone, torch.flip(x, dims), target, device)
        for m in methods:
            acc[m].append(normalise(np.flip(fm[m], axis=tuple(d - 2 for d in dims)).copy()))
    return {m: np.mean(v, axis=0) for m, v in acc.items()}


def _blur(x):
    img = x[0].permute(1, 2, 0).numpy()
    return torch.from_numpy(cv2.GaussianBlur(img, (51, 51), 0)).permute(2, 0, 1)[None]


def _perturbed(x, blurred, cam):
    sal = cv2.resize(cam.astype(np.float32), (224, 224), interpolation=cv2.INTER_NEAREST).ravel()
    order = np.argsort(-sal + 1e-9 * np.random.default_rng(0).random(sal.size))     # reproducible tie-breaking
    ranks = np.empty_like(order)
    ranks[order] = np.arange(order.size)
    ranks = torch.from_numpy(ranks.reshape(224, 224))
    deleted, inserted = [], []
    for f in DELETION_STEPS:
        top = (ranks < int(round(f * ranks.numel()))).float()[None, None]
        deleted.append(x * (1 - top) + blurred * top)
        inserted.append(blurred * (1 - top) + x * top)
    return torch.cat(deleted + inserted)


@torch.no_grad()
def deletion_insertion(model, x, cams, target, device, chunk=176):
    """Area under the true-class probability curve as the most-attributed pixels are replaced by a blurred copy
    (deletion; lower = more faithful) or revealed on it (insertion; higher = more faithful), for several maps
    of one image. Returns {name: {'deletion_auc', 'insertion_auc'}}; empty maps are skipped."""
    names = [k for k, c in cams.items() if c is not None and c.max() > 0]
    if not names:
        return {}
    blurred = _blur(x)
    batch = torch.cat([_perturbed(x, blurred, cams[k]) for k in names])
    probs = torch.cat([F.softmax(model(batch[i:i + chunk].to(device))["main_logits"], 1)[:, target].cpu()
                       for i in range(0, len(batch), chunk)]).numpy()
    trap = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    k, out = len(DELETION_STEPS), {}
    for j, name in enumerate(names):
        p = probs[j * 2 * k:(j + 1) * 2 * k]
        out[name] = {"deletion_auc": float(trap(p[:k], DELETION_STEPS)),
                     "insertion_auc": float(trap(p[k:], DELETION_STEPS))}
    return out
