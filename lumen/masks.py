"""Máscaras estilo Lightroom: sujeto con IA (SAM), radial, lineal, pincel, lazo y luminancia.

Cada componente produce un mapa float32 en [0, 1] del tamaño de la imagen.
Una capa combina componentes con modo 'add' (unión), 'subtract' o 'intersect'.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


# ---------- componentes ----------

def radial(shape, cx, cy, rx, ry, angle=0.0, feather=50.0) -> np.ndarray:
    """Elipse (coords normalizadas 0..1). feather 0..100 = suavidad del borde."""
    h, w = shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    x = (xx / w - cx) * w
    y = (yy / h - cy) * h
    th = np.deg2rad(angle)
    xr = x * np.cos(th) + y * np.sin(th)
    yr = -x * np.sin(th) + y * np.cos(th)
    d = np.sqrt((xr / max(rx * w, 1)) ** 2 + (yr / max(ry * h, 1)) ** 2)
    f = np.clip(feather / 100.0, 1e-3, 1.0)
    return _smoothstep(1.0, 1.0 - f, d)


def linear(shape, x0, y0, x1, y1) -> np.ndarray:
    """Degradado: 1 en (x0,y0) -> 0 en (x1,y1). Coords normalizadas."""
    h, w = shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    px, py = xx / w - x0, yy / h - y0
    dx, dy = x1 - x0, y1 - y0
    t = (px * dx + py * dy) / max(dx * dx + dy * dy, 1e-9)
    return 1.0 - _smoothstep(0.0, 1.0, t)


def brush(shape, strokes: list[dict]) -> np.ndarray:
    """strokes: [{'points': [[x,y],...], 'size': px_norm, 'feather': 0..100, 'erase': bool}]"""
    h, w = shape[:2]
    m = np.zeros((h, w), np.float32)
    for s in strokes:
        layer = np.zeros((h, w), np.float32)
        r = max(1, int(s.get("size", 0.02) * max(h, w)))
        pts = [(int(x * w), int(y * h)) for x, y in s["points"]]
        for a, b in zip(pts, pts[1:] or pts):
            cv2.line(layer, a, b, 1.0, thickness=2 * r, lineType=cv2.LINE_AA)
        feather = s.get("feather", 50) / 100.0
        if feather > 0:
            layer = cv2.GaussianBlur(layer, (0, 0), sigmaX=max(r * feather * 0.6, 0.5))
        flow = s.get("flow", 1.0)
        m = np.clip(m - layer * flow, 0, 1) if s.get("erase") else np.maximum(m, layer * flow)
    return m


def luminance_range(img_linear: np.ndarray, lo: float, hi: float, smooth: float = 0.1) -> np.ndarray:
    """Rango de luminancia (en sRGB 0..1), como 'Rango de luminancia' de Lightroom."""
    from .imageio import linear_to_srgb
    from .adjust import luminance

    y = linear_to_srgb(luminance(img_linear))
    return _smoothstep(lo - smooth, lo, y) * (1 - _smoothstep(hi, hi + smooth, y))


def lasso(shape, points: list, feather: float = 20.0) -> np.ndarray:
    """Polígono a mano alzada (coords normalizadas) con borde difuminado."""
    h, w = shape[:2]
    m = np.zeros((h, w), np.float32)
    if len(points) >= 3:
        pts = np.array([[x * w, y * h] for x, y in points], np.float32)
        cv2.fillPoly(m, [np.round(pts * 16).astype(np.int32)], 1.0, lineType=cv2.LINE_AA, shift=4)
    if feather > 0:
        m = cv2.GaussianBlur(m, (0, 0), sigmaX=max(0.5, feather / 100.0 * 0.03 * max(h, w)))
    return m


def refine_edges(mask: np.ndarray, guide_srgb_u8: np.ndarray, radius: int = 6, eps: float = 1e-3) -> np.ndarray:
    """Guided filter (He et al.): el borde de la máscara sigue los bordes reales de la foto."""
    I = cv2.cvtColor(guide_srgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    p = mask.astype(np.float32)
    k = (2 * radius + 1, 2 * radius + 1)
    box = lambda x: cv2.boxFilter(x, -1, k)
    mI, mp = box(I), box(p)
    a = (box(I * p) - mI * mp) / (box(I * I) - mI * mI + eps)
    b = mp - a * mI
    out = np.clip(box(a) * I + box(b), 0, 1)
    # el refinado solo actúa en la franja del borde: interior sólido y exterior limpio
    binary = (p > 0.5).astype(np.uint8)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4 * radius + 1, 4 * radius + 1))
    inner = cv2.erode(binary, ker).astype(np.float32)
    outer = cv2.dilate(binary, ker).astype(np.float32)
    return (np.maximum(out, inner) * outer).astype(np.float32)


# ---------- capa ----------

@dataclass
class MaskComponent:
    kind: str                      # 'subject' | 'radial' | 'linear' | 'brush' | 'lasso' | 'luminance'
    params: dict = field(default_factory=dict)
    mode: str = "add"              # 'add' | 'subtract' | 'intersect'
    invert: bool = False

    def to_dict(self):
        return {"kind": self.kind, "params": self.params, "mode": self.mode, "invert": self.invert}

    @classmethod
    def from_dict(cls, d):
        return cls(d["kind"], d.get("params", {}), d.get("mode", "add"), d.get("invert", False))


def render_component(c: MaskComponent, img_linear: np.ndarray, cache_dir: Path | None = None) -> np.ndarray:
    from .imageio import to_display

    shape = img_linear.shape
    p = c.params
    if c.kind == "radial":
        m = radial(shape, p["cx"], p["cy"], p["rx"], p["ry"], p.get("angle", 0), p.get("feather", 50))
    elif c.kind == "linear":
        m = linear(shape, p["x0"], p["y0"], p["x1"], p["y1"])
    elif c.kind == "brush":
        m = brush(shape, p.get("strokes", []))
    elif c.kind == "lasso":
        m = lasso(shape, p.get("points", []), p.get("feather", 20))
    elif c.kind == "luminance":
        m = luminance_range(img_linear, p.get("lo", 0.0), p.get("hi", 1.0), p.get("smooth", 0.1))
    elif c.kind == "subject":
        m = _subject_mask(c, img_linear, to_display(img_linear), cache_dir)
    else:
        raise ValueError(f"tipo de máscara desconocido: {c.kind}")
    return 1.0 - m if c.invert else m


def _subject_mask(c, img_linear, disp, cache_dir):
    import hashlib, json

    p = c.params
    if not p.get("pos"):
        return np.zeros(img_linear.shape[:2], np.float32)
    key = hashlib.sha1(json.dumps([p.get("pos"), p.get("neg"), "onnx1"]).encode()).hexdigest()[:12]
    path = Path(cache_dir) / f"subject_{key}.png" if cache_dir else None
    if path and path.exists():
        m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
    else:
        from .ai import Segmenter

        seg = Segmenter.get()
        seg.set_image(disp)
        m = seg.predict(p["pos"], p.get("neg"))
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(path), (m * 255).astype(np.uint8))
    if m.shape != img_linear.shape[:2]:
        m = cv2.resize(m, (img_linear.shape[1], img_linear.shape[0]), interpolation=cv2.INTER_LINEAR)
    if p.get("refine", True):
        m = refine_edges(m, disp, radius=max(2, int(0.003 * max(m.shape))))
    return m


def combine(components: list[MaskComponent], img_linear: np.ndarray, cache_dir=None) -> np.ndarray:
    m = None
    for c in components:
        cm = render_component(c, img_linear, cache_dir)
        if m is None:
            m = cm if c.mode != "subtract" else np.zeros_like(cm)
        elif c.mode == "add":
            m = np.maximum(m, cm)
        elif c.mode == "subtract":
            m = np.clip(m - cm, 0, 1)
        elif c.mode == "intersect":
            m = m * cm
    if m is None:
        return np.zeros(img_linear.shape[:2], np.float32)
    return m.astype(np.float32)


def _smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return (t * t * (3 - 2 * t)).astype(np.float32)
