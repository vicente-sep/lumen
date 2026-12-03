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


# ---------------- v0.2 ----------------
from lumen.adjust import Adjustments, apply_effects, curve_lut
from lumen.document import Crop
from lumen.presets import BUILTIN


def test_curve_identity_and_monotone():
    assert np.allclose(curve_lut([[0, 0], [1, 1]], 256), np.linspace(0, 1, 256), atol=1e-6)
    lut = curve_lut([[0, 0], [0.25, 0.15], [0.75, 0.85], [1, 1]])
    assert np.all(np.diff(lut) >= -1e-6)


def test_hsl_only_touches_target_color():
    img = np.zeros((2, 2, 3), np.float32)
    img[0, 0] = [0.5, 0.02, 0.02]   # rojo
    img[1, 1] = [0.02, 0.02, 0.5]   # azul
    out = adjust.apply(img, Adjustments(hsl={"red": [0, -100, 0]}))
    assert np.ptp(out[0, 0]) < np.ptp(img[0, 0]) * 0.5
    assert np.allclose(out[1, 1], img[1, 1], atol=1e-3)


def test_adjustments_roundtrip():
    a = Adjustments(exposure=0.5, curve=[[0, 0.1], [1, 0.9]], hsl={"blue": [10, 0, 0]}, grade_high_sat=20)
    b = Adjustments.from_dict(a.to_dict())
    assert b.to_dict() == a.to_dict() and Adjustments().is_identity()


def test_lasso_mask():
    m = masks.lasso((100, 100), [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]], feather=0)
    assert m[50, 50] > 0.99 and m[5, 5] == 0


def test_crop_view_source_roundtrip():
    e = Edit(crop=Crop(0.1, 0.2, 0.8, 0.9, 7.0))
    x, y = e.view_to_source(0.3, 0.6, 1600, 900)
    u, v = e.source_to_view(x, y, 1600, 900)
    assert abs(u - 0.3) < 1e-6 and abs(v - 0.6) < 1e-6


def test_crop_output_size():
    img = np.random.default_rng(1).random((100, 200, 3)).astype(np.float32)
    e = Edit(crop=Crop(0.25, 0.5, 0.75, 1.0, 3.0))
    assert e.render(img).shape == (50, 100, 3)


def test_vignette_darkens_corners():
    img = np.full((60, 80, 3), 0.18, np.float32)
    out = apply_effects(img, Adjustments(vignette=-80))
    assert out[0, 0, 0] < out[30, 40, 0] - 0.03


def test_all_presets_render():
    img = np.random.default_rng(2).random((40, 60, 3)).astype(np.float32) * 0.5
    for name, p in BUILTIN.items():
        a = Adjustments.from_dict(p)
        out = apply_effects(adjust.apply(img, a), a)
        assert np.isfinite(out).all(), name


def test_ai_subject_segmentation():
    import pytest

    pytest.importorskip("onnxruntime")
    from lumen.ai import Segmenter, models_dir

    try:
        models_dir()
    except FileNotFoundError:
        pytest.skip("modelos no disponibles")
    img = np.full((300, 400, 3), 30, np.uint8)
    img[100:200, 150:260] = (230, 200, 60)
    s = Segmenter.get()
    s.set_image(img)
    m = s.predict([[205 / 400, 150 / 300]]) > 0.5
    inside = m[110:190, 160:250].mean()
    outside = np.concatenate([m[:80].ravel(), m[220:].ravel()]).mean()
    assert inside > 0.9 and outside < 0.05
