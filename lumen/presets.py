"""Ajustes preestablecidos (incluidos + los del usuario en ~/.lumen/presets/*.json)."""
from __future__ import annotations

import json
from pathlib import Path

BUILTIN = {
    "Natural": {"vibrance": 15, "clarity": 8, "sharpness": 30},
    "Vívido": {"contrast": 18, "vibrance": 35, "saturation": 6, "clarity": 12, "dehaze": 8, "sharpness": 40},
    "Hora dorada": {"temperature": 22, "tint": 6, "highlights": -25, "shadows": 20, "vibrance": 18,
                    "grade_high_hue": 40, "grade_high_sat": 25, "grade_shadows_hue": 25, "grade_shadows_sat": 10},
    "Mate cinematográfico": {"contrast": -10, "blacks": 25, "highlights": -30, "saturation": -12,
                             "curve": [[0, 0.08], [0.25, 0.22], [0.75, 0.8], [1, 0.95]],
                             "grade_shadows_hue": 200, "grade_shadows_sat": 22, "grade_high_hue": 38,
                             "grade_high_sat": 18, "vignette": -18},
    "Teal & Orange": {"contrast": 12, "hsl": {"orange": [0, 20, 5], "aqua": [10, 25, 0], "blue": [-15, 15, -10],
                                               "green": [40, -30, 0]},
                      "grade_shadows_hue": 190, "grade_shadows_sat": 25, "grade_high_hue": 32, "grade_high_sat": 22},
    "Blanco y negro": {"saturation": -100, "contrast": 20, "clarity": 15, "blacks": -10, "grain": 15},
    "B&N alto contraste": {"saturation": -100, "contrast": 45, "clarity": 25, "dehaze": 10, "whites": 15,
                           "blacks": -25, "vignette": -25},
    "Pastel suave": {"exposure": 0.2, "contrast": -20, "highlights": -20, "shadows": 30, "saturation": -15,
                     "clarity": -10, "tint": 6},
    "Paisaje": {"dehaze": 18, "vibrance": 25, "clarity": 18, "texture": 15, "highlights": -40, "shadows": 25,
                "hsl": {"blue": [0, 15, -12], "green": [5, 10, 0]}},
    "Retrato": {"texture": -15, "clarity": -8, "vibrance": 10, "highlights": -15, "shadows": 15,
                "hsl": {"orange": [0, -8, 8]}, "vignette": -12},
    "Película": {"contrast": 8, "curve": [[0, 0.05], [0.3, 0.27], [0.7, 0.74], [1, 0.96]], "saturation": -8,
                 "grain": 28, "grain_size": 35, "grade_shadows_hue": 160, "grade_shadows_sat": 12},
}


def user_dir() -> Path:
    d = Path.home() / ".lumen" / "presets"
    d.mkdir(parents=True, exist_ok=True)
    return d


def all_presets() -> dict[str, dict]:
    out = dict(BUILTIN)
    for f in sorted(user_dir().glob("*.json")):
        try:
            out[f.stem] = json.loads(f.read_text())
        except Exception:
            pass
    return out


def save_user(name: str, adjustments: dict) -> None:
    (user_dir() / f"{name}.json").write_text(json.dumps(adjustments, indent=2, ensure_ascii=False))
