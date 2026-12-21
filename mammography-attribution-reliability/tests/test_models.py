"""Model and attribution maps on a random input (requires PyTorch, timm and scikit-learn)."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")
pytest.importorskip("sklearn")

from mammo_attribution.attribution import LAYERCAM_LAYER, METHODS, all_maps  # noqa: E402
from mammo_attribution.models import SingleBackbone  # noqa: E402


@pytest.mark.parametrize("backbone", list(LAYERCAM_LAYER))
def test_map_shapes(backbone):
    model = SingleBackbone(backbone, pretrained=False).eval()
    maps, prob = all_maps(model, backbone, torch.randn(1, 3, 224, 224), 1, torch.device("cpu"))
    assert set(METHODS) <= set(maps) and 0 <= prob <= 1
    assert maps["layercam"].shape == (28, 28)
    assert all(maps[m].shape == (7, 7) for m in METHODS if m != "layercam")


def test_hirescam_equals_gradcam_after_global_pooling():
    model = SingleBackbone("resnet50", pretrained=False).eval()
    maps, _ = all_maps(model, "resnet50", torch.randn(1, 3, 224, 224), 0, torch.device("cpu"))
    assert abs(maps["hirescam"] - maps["gradcam"]).max() < 1e-4 * max(1.0, maps["gradcam"].max())
