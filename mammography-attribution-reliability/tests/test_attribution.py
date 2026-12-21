"""Checks of the map metrics and the patient bootstrap."""
import numpy as np
import pandas as pd

from mammo_attribution.analysis import patient_interval
from mammo_attribution.metrics import localisation, spatial_entropy


def test_entropy_bounds():
    assert np.isclose(spatial_entropy(np.ones((7, 7))), np.log2(49))
    peak = np.zeros((7, 7))
    peak[3, 3] = 1
    assert spatial_entropy(peak) == 0
    assert np.isnan(spatial_entropy(np.zeros((7, 7))))


def test_localisation_of_a_perfect_map():
    mask = np.zeros((224, 224), np.float32)
    mask[96:128, 96:128] = 1
    cam = np.zeros((7, 7))
    cam[3, 3] = 1                                                        # peak in the centre cell of a 7 x 7 map
    out = localisation(cam, mask)
    assert out["pointing_hit"] == 1 and out["lift"] > 1


def test_uniform_map_has_lift_one():
    mask = np.zeros((224, 224), np.float32)
    mask[:112] = 1
    assert np.isclose(localisation(np.ones((7, 7)), mask)["lift"], 1)


def test_patient_bootstrap_is_reproducible():
    df = pd.DataFrame({"patient_id": np.repeat(np.arange(50), 2), "x": np.random.default_rng(0).random(100)})
    assert patient_interval(df, "x", 200) == patient_interval(df, "x", 200)


def test_input_invariance_flags_a_fixed_pattern():
    from mammo_attribution.validity import fixed_pattern_sensitivity
    rng = np.random.default_rng(1)
    res = fixed_pattern_sensitivity([rng.random((7, 7)) for _ in range(30)], shares=(0, 0.9))
    assert res["share_0"] < 0.1 and res["share_90"] > 0.5 and abs(res["random_maps"]) < 0.1
