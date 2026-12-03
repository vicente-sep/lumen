"""Motor de ajustes tipo Lightroom sobre RGB lineal float32.

Orden del pipeline (igual que un revelador RAW):
  balance de blancos → exposición → tono (contraste, altas luces, sombras, blancos, negros)
  → neblina → presencia (textura, claridad) → color (intensidad, saturación, HSL, gradación)
  → curva → detalle (reducción de ruido, nitidez)
Viñeta y grano son efectos de salida y se aplican tras el recorte (ver document.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields

import cv2
import numpy as np

LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
MID_GREY = 0.18
HSL_COLORS = ["red", "orange", "yellow", "green", "aqua", "blue", "purple", "magenta"]
HSL_CENTERS = [0, 30, 60, 120, 180, 240, 280, 320]

# Ajustes que solo tienen sentido a nivel global (no en máscaras)
GLOBAL_ONLY = {"vignette", "vignette_midpoint", "grain", "grain_size", "noise_reduction", "color_noise"}


@dataclass
class Adjustments:
    temperature: float = 0.0   # -100 frío .. 100 cálido
    tint: float = 0.0          # -100 verde .. 100 magenta
    exposure: float = 0.0      # EV
    contrast: float = 0.0
    highlights: float = 0.0
    shadows: float = 0.0
    whites: float = 0.0
    blacks: float = 0.0
    texture: float = 0.0
    clarity: float = 0.0
    dehaze: float = 0.0
    vibrance: float = 0.0
    saturation: float = 0.0
    sharpness: float = 0.0     # 0..150
    noise_reduction: float = 0.0  # 0..100
    color_noise: float = 0.0   # 0..100
    vignette: float = 0.0      # -100 oscurece .. 100 aclara
    vignette_midpoint: float = 50.0
    grain: float = 0.0         # 0..100
    grain_size: float = 25.0
    # gradación de color: matiz (0..360) y saturación (0..100) para sombras / medios / altas luces
    grade_shadows_hue: float = 220.0
    grade_shadows_sat: float = 0.0
    grade_mid_hue: float = 40.0
    grade_mid_sat: float = 0.0
    grade_high_hue: float = 45.0
    grade_high_sat: float = 0.0
    curve: list = field(default_factory=list)   # [[x, y], ...] en 0..1 (espacio de pantalla)
    hsl: dict = field(default_factory=dict)     # {"blue": [hue, sat, lum], ...} cada uno -100..100

    def is_identity(self) -> bool:
        return not self.to_dict()

    def to_dict(self) -> dict:
        out = {}
        for f in fields(self):
            v = getattr(self, f.name)
            if f.name == "curve":
                if v and not _is_identity_curve(v):
                    out["curve"] = [list(map(float, p)) for p in v]
            elif f.name == "hsl":
                h = {k: list(map(float, vv)) for k, vv in v.items() if any(abs(x) > 1e-9 for x in vv)}
                if h:
                    out["hsl"] = h
            elif f.name in ("vignette_midpoint", "grain_size", "grade_shadows_hue", "grade_mid_hue",
                            "grade_high_hue"):
                if v != f.default:
                    out[f.name] = float(v)
            elif v != 0:
                out[f.name] = float(v)
        # parámetros dependientes no cuentan solos
        for dep, main in [("vignette_midpoint", "vignette"), ("grain_size", "grain"),
                          ("grade_shadows_hue", "grade_shadows_sat"), ("grade_mid_hue", "grade_mid_sat"),
                          ("grade_high_hue", "grade_high_sat")]:
            if dep in out and main not in out:
                out.pop(dep)
        return out

    @classmethod
    def from_dict(cls, d: dict) -> "Adjustments":
        a = cls()
        names = {f.name for f in fields(cls)}
        for k, v in d.items():
            if k not in names:
                continue
            if k == "curve":
                a.curve = [list(map(float, p)) for p in v]
            elif k == "hsl":
                a.hsl = {kk: list(map(float, vv)) for kk, vv in v.items()}
            else:
                setattr(a, k, float(v))
        return a

    def copy(self) -> "Adjustments":
        return Adjustments.from_dict(self.to_dict())


def _is_identity_curve(pts) -> bool:
    return all(abs(x - y) < 1e-4 for x, y in pts)


def luminance(img: np.ndarray) -> np.ndarray:
    return img @ LUMA


def _blur(x: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.GaussianBlur(x, (0, 0), sigmaX=max(sigma, 0.3))


def _scale_lum(img, y_old, y_new):
    return img * (y_new / np.maximum(y_old, 1e-6))[..., None]


def _to_srgb(x):
    x = np.clip(x, 0, None)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055).astype(np.float32)


def _to_lin(x):
    return np.where(x <= 0.04045, x / 12.92, np.power((np.maximum(x, 0) + 0.055) / 1.055, 2.4)).astype(np.float32)


def hue_to_rgb(hue_deg: float) -> np.ndarray:
    hsv = np.array([[[hue_deg, 1.0, 1.0]]], np.float32)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[0, 0]


def curve_lut(points, n=1024) -> np.ndarray:
    """Curva monótona suave (PCHIP) que pasa por los puntos."""
    pts = sorted([(float(x), float(y)) for x, y in points])
    if not pts or pts[0][0] > 0:
        pts.insert(0, (0.0, 0.0))
    if pts[-1][0] < 1:
        pts.append((1.0, 1.0))
    xs = np.array([p[0] for p in pts])
    ys = np.array([p[1] for p in pts])
    xs, idx = np.unique(xs, return_index=True)
    ys = ys[idx]
    t = np.linspace(0, 1, n)
    if len(xs) < 3:
        return np.interp(t, xs, ys).astype(np.float32)
    h = np.diff(xs)
    d = np.diff(ys) / h
    m = np.zeros_like(ys)
    for k in range(1, len(xs) - 1):
        if d[k - 1] * d[k] > 0:
            w1, w2 = 2 * h[k] + h[k - 1], h[k] + 2 * h[k - 1]
            m[k] = (w1 + w2) / (w1 / d[k - 1] + w2 / d[k])
    m[0], m[-1] = d[0], d[-1]
    k = np.clip(np.searchsorted(xs, t) - 1, 0, len(xs) - 2)
    s = (t - xs[k]) / h[k]
    h00, h10 = 2 * s ** 3 - 3 * s ** 2 + 1, s ** 3 - 2 * s ** 2 + s
    h01, h11 = -2 * s ** 3 + 3 * s ** 2, s ** 3 - s ** 2
    y = h00 * ys[k] + h10 * h[k] * m[k] + h01 * ys[k + 1] + h11 * h[k] * m[k + 1]
    return np.clip(y, 0, 1).astype(np.float32)


def apply(img: np.ndarray, a: Adjustments, local: bool = False) -> np.ndarray:
    """Aplica los ajustes a img (RGB lineal). local=True ignora los ajustes solo-globales."""
    if a.is_identity():
        return img
    out = img.astype(np.float32, copy=True)
    diag = float(np.hypot(*out.shape[:2]))

    # --- balance de blancos ---
    if a.temperature or a.tint:
        t, g = a.temperature / 100.0, a.tint / 100.0
        gains = np.array([1 + 0.30 * t + 0.08 * g, 1 - 0.20 * g, 1 - 0.30 * t + 0.08 * g], np.float32)
        y0 = luminance(out)
        out = out * gains
        out = _scale_lum(out, luminance(out), y0)

    if a.exposure:
        out *= np.float32(2.0 ** a.exposure)

    # --- tono, en EV relativos al gris medio ---
    if a.contrast or a.highlights or a.shadows or a.whites or a.blacks:
        y = np.maximum(luminance(out), 1e-6)
        ev = np.log2(y / MID_GREY)
        base = _blur(ev, diag * 0.008)
        new = ev.copy()
        if a.contrast:
            k = a.contrast / 100.0
            new = new * (1 + 0.55 * k) if k > 0 else new * (1 + 0.45 * k)
        if a.highlights:
            new += a.highlights / 100.0 * 1.3 * np.clip((base + 0.3) / 2.5, 0, 1) ** 1.5
        if a.shadows:
            new += a.shadows / 100.0 * 1.8 * np.clip((-base - 0.5) / 4.0, 0, 1) ** 1.2
        if a.whites:
            new += a.whites / 100.0 * 0.8 * np.clip((ev + 0.5) / 2.5, 0, 1) ** 2
        if a.blacks:
            new += a.blacks / 100.0 * 1.5 * np.clip((-ev - 2.0) / 4.0, 0, 1)
        out = _scale_lum(out, y, MID_GREY * np.exp2(new))

    # --- neblina ---
    if a.dehaze:
        k = a.dehaze / 100.0
        dark = _blur(cv2.erode(out.min(axis=-1), np.ones((15, 15), np.uint8)), diag * 0.01)
        airlight = np.float32(np.percentile(luminance(out), 99.5))
        if k > 0:
            t = np.clip(1 - 0.85 * k * dark / max(airlight, 1e-4), 0.15, 1)[..., None]
            out = (out - airlight * (1 - t)) / t
        else:
            out = out * (1 + k * 0.6) - airlight * k * 0.6
        out = np.maximum(out, 0)

    # --- presencia: textura (detalle fino) y claridad (contraste local en medios tonos) ---
    if a.texture or a.clarity:
        y = np.maximum(luminance(out), 1e-6)
        ly = np.log2(y)
        new = ly.copy()
        if a.texture:
            new += a.texture / 100.0 * 1.0 * (ly - _blur(ly, diag * 0.0012))
        if a.clarity:
            mid_w = np.exp(-((ly - np.log2(MID_GREY)) ** 2) / 8.0)
            new += a.clarity / 100.0 * 0.9 * (ly - _blur(ly, diag * 0.006)) * mid_w
        out = _scale_lum(out, y, np.exp2(new))

    # --- color ---
    if a.saturation or a.vibrance:
        y = luminance(out)[..., None]
        chroma = out - y
        s = np.float32(1 + a.saturation / 100.0)
        if a.vibrance:
            sat_now = np.abs(chroma).max(axis=-1, keepdims=True) / np.maximum(y, 1e-4)
            # protege tonos de piel (rojo-naranja) como Lightroom
            s = s * (1 + a.vibrance / 100.0 * np.clip(1 - sat_now, 0, 1))
        out = np.maximum(y + chroma * s, 0)

    if a.hsl:
        out = _apply_hsl(out, a.hsl)

    if a.grade_shadows_sat or a.grade_mid_sat or a.grade_high_sat:
        y = luminance(out)
        ys = _to_srgb(y)
        w_sh = np.clip(1 - ys / 0.45, 0, 1) ** 1.5
        w_hi = np.clip((ys - 0.55) / 0.45, 0, 1) ** 1.5
        w_mid = np.clip(1 - w_sh - w_hi, 0, 1)
        tint = np.zeros_like(out)
        for hue, sat, w in [(a.grade_shadows_hue, a.grade_shadows_sat, w_sh),
                            (a.grade_mid_hue, a.grade_mid_sat, w_mid),
                            (a.grade_high_hue, a.grade_high_sat, w_hi)]:
            if sat:
                c = hue_to_rgb(hue) - 1.0 / 3.0 * hue_to_rgb(hue).sum()
                tint += (sat / 100.0 * 0.35) * w[..., None] * c
        graded = out * (1 + tint)
        out = np.maximum(_scale_lum(graded, luminance(graded), y), 0)

    if a.curve and not _is_identity_curve(a.curve):
        lut = curve_lut(a.curve)
        s = np.clip(_to_srgb(out), 0, 1)
        idx = (s * (len(lut) - 1)).astype(np.int32)
        out = _to_lin(lut[idx])

    # --- detalle ---
    if not local and (a.noise_reduction or a.color_noise):
        out = _denoise(out, a.noise_reduction, a.color_noise)

    if a.sharpness > 0:
        y = np.maximum(luminance(out), 1e-6)
        ly = np.log2(y)
        detail = ly - _blur(ly, 1.0)
        # umbral suave: no afila el ruido plano
        detail = detail * np.clip(np.abs(detail) / 0.03, 0, 1)
        out = _scale_lum(out, y, np.exp2(ly + a.sharpness / 100.0 * 1.4 * detail))

    return np.maximum(out, 0).astype(np.float32)


def _apply_hsl(out, hsl):
    s = np.clip(_to_srgb(out), 0, 1)
    hsv = cv2.cvtColor(s, cv2.COLOR_RGB2HSV)  # H 0..360
    h = hsv[..., 0]
    dh = np.zeros_like(h)
    ds = np.ones_like(h)
    dl = np.zeros_like(h)
    for name, center in zip(HSL_COLORS, HSL_CENTERS):
        if name not in hsl:
            continue
        hv, sv, lv = hsl[name]
        dist = np.abs((h - center + 180) % 360 - 180)
        w = np.clip(1 - dist / 35.0, 0, 1) ** 1.2 * np.clip(hsv[..., 1] * 3, 0, 1)
        dh += w * hv / 100.0 * 30.0
        ds += w * sv / 100.0
        dl += w * lv / 100.0 * 1.2
    hsv[..., 0] = (h + dh) % 360
    hsv[..., 1] = np.clip(hsv[..., 1] * ds, 0, 1)
    res = _to_lin(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB))
    y = luminance(res)
    return _scale_lum(res, y, y * np.exp2(dl))


def _denoise(out, luma_amt, chroma_amt):
    y = np.maximum(luminance(out), 1e-6)
    res = out
    if chroma_amt:
        ratio = out / y[..., None]
        sm = cv2.GaussianBlur(ratio, (0, 0), 1 + chroma_amt / 100.0 * 4)
        k = chroma_amt / 100.0
        res = (ratio * (1 - k) + sm * k) * y[..., None]
    if luma_amt:
        ly = np.log2(y).astype(np.float32)
        sig = 0.05 + luma_amt / 100.0 * 0.5
        sm = cv2.bilateralFilter(ly, d=0, sigmaColor=sig, sigmaSpace=1.5 + luma_amt / 100.0 * 3)
        res = _scale_lum(res, y, np.exp2(sm))
    return res


def apply_effects(img: np.ndarray, a: Adjustments, seed: int = 7) -> np.ndarray:
    """Viñeta y grano (después del recorte)."""
    out = img
    h, w = img.shape[:2]
    if a.vignette:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        r = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2) / np.sqrt(2)
        mid = 0.15 + a.vignette_midpoint / 100.0 * 0.7
        t = np.clip((r - mid) / (1.0 - mid + 1e-3), 0, 1)
        fall = t * t * (3 - 2 * t)
        out = out * np.exp2(a.vignette / 100.0 * 2.0 * fall)[..., None]
    if a.grain:
        rng = np.random.default_rng(seed)
        size = 0.5 + a.grain_size / 100.0 * 3.0
        sh, sw = max(1, int(h / size)), max(1, int(w / size))
        n = cv2.resize(rng.standard_normal((sh, sw)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        y = np.maximum(luminance(out), 1e-6)
        ys = _to_srgb(y)
        amp = a.grain / 100.0 * 0.12 * (4 * ys * (1 - ys) + 0.15)
        out = _scale_lum(out, y, _to_lin(np.clip(ys + amp * n, 0, None)))
    return out.astype(np.float32)
