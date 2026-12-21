"""Predictions of trained checkpoints."""
import torch
import torch.nn.functional as F

from .reproducibility import DEVICE

META_COLUMNS = ["patient_id", "laterality", "view", "abnormality_id", "category", "category_idx",
                "label", "label_idx", "roi_path"]


@torch.no_grad()
def predict(model, loader, device=None):
    """Malignancy logits and probabilities for every image in `loader`."""
    device = device or DEVICE
    model.eval()
    logits = []
    for imgs, _labels, _cats in loader:
        imgs = imgs.to(device)
        out = model(imgs)
        logits.append(out["main_logits"].float().cpu())
    lg = torch.cat(logits)
    return {"logit_benign": lg[:, 0].numpy(), "logit_malignant": lg[:, 1].numpy(),
            "prob_malignant": F.softmax(lg, dim=1)[:, 1].numpy()}


def predictions_frame(df, res, model_key, seed, split):
    """One row per ROI with its metadata and the model outputs."""
    cols = [c for c in META_COLUMNS if c in df.columns]
    out = df[cols].copy()
    out.insert(0, "split", split)
    out.insert(0, "seed", seed)
    out.insert(0, "model_key", model_key)
    for k, v in res.items():
        out[k] = v
    return out
