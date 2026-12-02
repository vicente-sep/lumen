"""Ajustes tipo Lightroom sobre RGB lineal. Rangos de sliders: -100..100 salvo exposure (EV) y temp/tint."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields

import cv2
import numpy as np

LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
MID_GREY = 0.18


@dataclass
class Adjustments:
    exposure: float = 0.0      # EV, -5..5
    contrast: float = 0.0      # -100..100
    highlights: float = 0.0
    shadows: float = 0.0
    whites: float = 0.0
    blacks: float = 0.0
    temperature: float = 0.0   # -100 (frío) .. 100 (cálido)
    tint: float = 0.0          # -100 (verde) .. 100 (magenta)
    saturation: float = 0.0
    vibrance: float = 0.0
    clarity: float = 0.0
    sharpness: float = 0.0     # 0..100

    def is_identity(self) -> bool:
        return all(getattr(self, f.name) == 0 for f in fields(self))

    def to_dict(self) -> dict:
        return {k: v for k, v in asdict(self).items() if v != 0}

    @classmethod
    def from_dict(cls, d: dict) -> "Adjustments":
        names = {f.name for f in fields(cls)}
        return cls(**{k: float(v) for k, v in d.items() if k in names})


def luminance(img: np.ndarray) -> np.ndarray:
    return img @ LUMA


def _blur(x: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(x, (0, 0), sigmaX=max(sigma, 0.1))


def _scale_lum(img: np.ndarray, y_old: np.ndarray, y_new: np.ndarray) -> np.ndarray:
    ratio = y_new / np.maximum(y_old, 1e-6)
    return img * ratio[..., None]


def apply(img: np.ndarray, a: Adjustments) -> np.ndarray:
    """Aplica los ajustes. img: RGB lineal float32."""
    if a.is_identity():
        return img
    out = img.astype(np.float32, copy=True)
    diag = float(np.hypot(*out.shape[:2]))

    # Balance de blancos (ganancias por canal)
    if a.temperature or a.tint:
        t, g = a.temperature / 100.0, a.tint / 100.0
        gains = np.array([1 + 0.25 * t + 0.08 * g, 1 - 0.18 * g, 1 - 0.25 * t + 0.08 * g], np.float32)
        y0 = luminance(out)
        out = out * gains
        out = _scale_lum(out, luminance(out), y0)  # conserva brillo

    if a.exposure:
        out *= 2.0 ** a.exposure

    # Tono en espacio log2 relativo al gris medio
    if a.contrast or a.highlights or a.shadows or a.whites or a.blacks:
        y = np.maximum(luminance(out), 1e-6)
        ev = np.log2(y / MID_GREY)
        # base suavizada para que sombras/altas luces sean locales (menos halos que per-pixel puro)
        base = _blur(ev, diag * 0.01)
        new = ev.copy()
        if a.contrast:
            new = new * (1 + a.contrast / 100.0 * 0.6)
        hi_w = np.clip((base + 0.5) / 2.5, 0, 1) ** 1.5   # zonas sobre ~gris+0.5EV
        sh_w = np.clip((-base - 0.5) / 4.0, 0, 1) ** 1.2  # zonas bajo gris-0.5EV
        if a.highlights:
            new += a.highlights / 100.0 * 1.2 * hi_w
        if a.shadows:
            new += a.shadows / 100.0 * 1.8 * sh_w
        if a.whites:
            new += a.whites / 100.0 * 0.8 * np.clip((ev + 0.5) / 2.5, 0, 1) ** 2
        if a.blacks:
            new += a.blacks / 100.0 * 1.5 * np.clip((-ev - 2.0) / 4.0, 0, 1)
        out = _scale_lum(out, y, MID_GREY * np.exp2(new))

    if a.clarity:
        y = np.maximum(luminance(out), 1e-6)
        ly = np.log2(y)
        detail = ly - _blur(ly, diag * 0.006)
        mid_w = np.exp(-((ly - np.log2(MID_GREY)) ** 2) / 8.0)  # concentra en medios tonos
        out = _scale_lum(out, y, np.exp2(ly + a.clarity / 100.0 * 0.9 * detail * mid_w))

    if a.saturation or a.vibrance:
        y = luminance(out)[..., None]
        chroma = out - y
        s = 1 + a.saturation / 100.0
        if a.vibrance:
            sat_now = np.abs(chroma).max(axis=-1, keepdims=True) / np.maximum(y, 1e-4)
            s = s * (1 + a.vibrance / 100.0 * np.clip(1 - sat_now, 0, 1))
        out = y + chroma * s

    if a.sharpness > 0:
        y = np.maximum(luminance(out), 1e-6)
        ly = np.log2(y)
        detail = ly - _blur(ly, 1.0)
        out = _scale_lum(out, y, np.exp2(ly + a.sharpness / 100.0 * 1.5 * detail))

    return np.maximum(out, 0).astype(np.float32)
