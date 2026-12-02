import json

import numpy as np

from lumen import adjust, imageio as io, masks
from lumen.document import Edit


def ramp():
    x = np.linspace(0, 1, 256, dtype=np.float32)
    return np.repeat(np.repeat(x[None, :, None], 64, 0), 3, 2)


def test_srgb_roundtrip():
    x = np.linspace(0, 1, 1000, dtype=np.float32)
    assert np.allclose(io.linear_to_srgb(io.srgb_to_linear(x)), x, atol=1e-5)


def test_identity_is_noop():
    img = ramp()
    assert adjust.apply(img, adjust.Adjustments()) is img


def test_exposure_one_stop_doubles():
    img = ramp() * 0.4
    out = adjust.apply(img, adjust.Adjustments(exposure=1))
    assert np.allclose(out, img * 2, atol=1e-5)


def test_shadows_lift_dark_more_than_bright():
    img = ramp()
    out = adjust.apply(img, adjust.Adjustments(shadows=80))
    gain = out[32, :, 1] / np.maximum(img[32, :, 1], 1e-6)
    assert gain[20] > gain[230] >= 0.99


def test_saturation_minus_100_is_grey():
    img = np.random.default_rng(0).random((32, 32, 3)).astype(np.float32)
    out = adjust.apply(img, adjust.Adjustments(saturation=-100))
    assert np.allclose(out[..., 0], out[..., 1], atol=1e-5)


def test_radial_mask_center_and_outside():
    m = masks.radial((100, 200), 0.5, 0.5, 0.2, 0.2, feather=30)
    assert m[50, 100] == 1.0 and m[0, 0] == 0.0


def test_brush_and_erase():
    shape = (100, 100)
    m = masks.brush(shape, [{"points": [[0.2, 0.5], [0.8, 0.5]], "size": 0.05, "feather": 0},
                            {"points": [[0.5, 0.5]], "size": 0.05, "feather": 0, "erase": True}])
    assert m[50, 25] > 0.9 and m[50, 50] < 0.1 and m[10, 10] == 0


def test_local_layer_only_affects_mask_and_json_roundtrip(tmp_path):
    img = np.full((50, 100, 3), 0.18, np.float32)
    e = Edit.from_dict({"layers": [{"name": "izq", "adjustments": {"exposure": 1},
                                    "components": [{"kind": "linear",
                                                    "params": {"x0": 0, "y0": 0.5, "x1": 0.01, "y1": 0.5}}]}]})
    out = e.render(img)
    assert out[25, 0, 0] > 0.3 and np.isclose(out[25, 99, 0], 0.18)
    p = tmp_path / "e.json"
    e.save(p)
    assert Edit.load(p).to_dict() == json.loads(p.read_text())


def test_inverted_layer():
    img = np.full((50, 50, 3), 0.18, np.float32)
    e = Edit.from_dict({"layers": [{"name": "fondo", "invert": True, "adjustments": {"exposure": -1},
                                    "components": [{"kind": "radial", "params":
                                                    {"cx": .5, "cy": .5, "rx": .2, "ry": .2, "feather": 1}}]}]})
    out = e.render(img)
    assert np.isclose(out[25, 25, 0], 0.18) and np.isclose(out[0, 0, 0], 0.09)
