"""The maps agree with pytorch-grad-cam 1.5.7 (skipped if it is not installed: pip install grad-cam==1.5.7).

Both maps are min-max normalised and resized to 224 x 224 as pytorch-grad-cam does, and must correlate above 0.999.
Untrained weights can give an all-zero map; such inputs are skipped and another input is tried.
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")
cv2 = pytest.importorskip("cv2")
gc = pytest.importorskip("pytorch_grad_cam")
from pytorch_grad_cam.utils.model_targets import ClassifierOutputReST, ClassifierOutputTarget  # noqa: E402

from mammo_attribution.attribution import LAYERCAM_LAYER, _module, all_maps  # noqa: E402
from mammo_attribution.models import SingleBackbone  # noqa: E402

REFERENCE = {"gradcam": gc.GradCAM, "hirescam": gc.HiResCAM, "gradcampp": gc.GradCAMPlusPlus,
             "kpcacam": gc.KPCA_CAM, "shapleycam": gc.ShapleyCAM, "layercam": gc.LayerCAM}


class Wrapped(torch.nn.Module):
    """The classifier with an identity layer on the final feature map, for pytorch-grad-cam to hook."""

    def __init__(self, model):
        super().__init__()
        self.model, self.last = model, torch.nn.Identity()

    def forward(self, x):
        f = self.last(self.model.backbone.forward_features(x))
        return self.model.classifier(self.model.backbone.forward_head(f))


def _resized(cam):
    cam = cam - cam.min()
    return cv2.resize((cam / (1e-7 + cam.max())).astype(np.float32), (224, 224))


@pytest.mark.parametrize("backbone", list(LAYERCAM_LAYER))
def test_maps_match_pytorch_grad_cam(backbone):
    torch.manual_seed(0)
    model = SingleBackbone(backbone, pretrained=False).eval()
    wrapped = Wrapped(model).eval()
    checked = set()
    for trial in range(6):
        x, target = torch.randn(1, 3, 224, 224), trial % 2
        ours, _ = all_maps(model, backbone, x, target, torch.device("cpu"))
        for name, cls in REFERENCE.items():
            if name in checked:
                continue
            layer = _module(model, LAYERCAM_LAYER[backbone]) if name == "layercam" else wrapped.last
            goal = ClassifierOutputReST(target) if name == "shapleycam" else ClassifierOutputTarget(target)
            with cls(model=wrapped, target_layers=[layer]) as cam:
                ref = cam(input_tensor=x, targets=[goal])[0]
            mine = _resized(ours[name])
            if mine.std() == 0 or ref.std() == 0:
                continue                                          # all-zero map: try another input
            assert np.corrcoef(mine.ravel(), ref.ravel())[0, 1] > 0.999, name
            checked.add(name)
    assert checked, "every map was all-zero"
