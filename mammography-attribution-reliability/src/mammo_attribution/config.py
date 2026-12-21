"""Training recipe, backbones, finding types and seeds used for every model in the paper."""
from dataclasses import dataclass, field

BACKBONES = ["resnet50", "efficientnet_b0", "densenet121", "convnext_tiny"]
BACKBONE_LABELS = {"resnet50": "ResNet-50", "efficientnet_b0": "EfficientNet-B0",
                   "densenet121": "DenseNet-121", "convnext_tiny": "ConvNeXt-Tiny"}
FINDING_TYPES = ["Mass", "Calcification"]
SEEDS = [42, 123, 456]


@dataclass
class TrainConfig:
    img_size: int = 224
    batch_size: int = 32
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    max_epochs: int = 60
    patience: int = 15              # early stopping on validation AUC
    min_delta: float = 1e-4
    focal_gamma: float = 2.0
    minority_boost: float = 1.5     # sampler boost for the rarest stratum
    gradient_clip: float = 1.0
    # CLAHE clip limit of the validation images used for early stopping. None = random in [1, 4] on every call,
    # as when the released models were trained; test predictions and all attribution use a fixed 4.0.
    validation_clip: float = None
    num_workers: int = 2
    seeds: list = field(default_factory=lambda: list(SEEDS))


def specialist_tag(finding, backbone, seed):
    """Checkpoint and prediction name of a finding-type specialist."""
    return f"S_{finding}_{backbone}_seed{seed}"
