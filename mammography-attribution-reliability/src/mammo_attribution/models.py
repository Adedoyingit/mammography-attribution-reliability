"""Single-backbone classifier used for every finding-type specialist.

Attribute names (backbone, classifier) and construction order define the checkpoint
format; do not rename or reorder them.
"""
import timm
import torch
import torch.nn as nn


class SingleBackbone(nn.Module):
    """ImageNet-pretrained backbone with global average pooling and a three-layer head."""

    def __init__(self, backbone, num_classes=2, pretrained=True):
        super().__init__()
        self.backbone = timm.create_model(backbone, pretrained=pretrained, num_classes=0, global_pool="avg")
        d = self.backbone.num_features
        self.classifier = nn.Sequential(
            nn.Linear(d, 512), nn.BatchNorm1d(512), nn.ReLU(inplace=True), nn.Dropout(0.4),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(inplace=True), nn.Dropout(0.3),
            nn.Linear(256, num_classes))

    def forward(self, x):
        f = self.backbone(x)
        return {"main_logits": self.classifier(f), "features": f}


def load_specialist(checkpoint, backbone, device):
    """Load a trained specialist for inference."""
    model = SingleBackbone(backbone, pretrained=False)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model_state"], strict=True)
    return model.to(device).eval()
