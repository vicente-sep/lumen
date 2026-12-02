"""Máscaras estilo Lightroom: sujeto con IA (SAM), radial, lineal y pincel.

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


class SubjectSegmenter:
    """Segmentación por clics con Segment Anything (MobileSAM por defecto, ~40 MB)."""

    _cache: dict[str, object] = {}

    def __init__(self, model: str = "mobile_sam.pt"):
        from ultralytics import SAM

        if model not in self._cache:
            self._cache[model] = SAM(model)
        self.model = self._cache[model]

    def segment(self, img_srgb_u8: np.ndarray, pos: list, neg: list | None = None) -> np.ndarray:
        """pos/neg: listas de [x, y] normalizados. Devuelve máscara binaria float32."""
        h, w = img_srgb_u8.shape[:2]
        neg = neg or []
        pts = [[x * w, y * h] for x, y in pos + neg]
        labels = [1] * len(pos) + [0] * len(neg)
        res = self.model(img_srgb_u8[..., ::-1].copy(), points=[pts], labels=[labels], verbose=False)
        m = res[0].masks.data[0].cpu().numpy().astype(np.float32)
        if m.shape != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_LINEAR)
        return m


def refine_edges(mask: np.ndarray, guide_srgb_u8: np.ndarray, radius: int = 6) -> np.ndarray:
    """Suaviza el borde siguiendo la imagen (guided filter) para que no se vea 'recortado'."""
    try:
        gf = cv2.ximgproc.guidedFilter(guide_srgb_u8, mask.astype(np.float32), radius, 1e-3)
        return np.clip(gf, 0, 1).astype(np.float32)
    except AttributeError:
        return cv2.GaussianBlur(mask, (0, 0), radius / 2)


# ---------- capa ----------

@dataclass
class MaskComponent:
    kind: str                      # 'subject' | 'radial' | 'linear' | 'brush' | 'luminance'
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
    key = hashlib.sha1(json.dumps([p.get("pos"), p.get("neg"), p.get("model", "mobile_sam.pt"),
                                   img_linear.shape[:2]]).encode()).hexdigest()[:12]
    path = cache_dir / f"subject_{key}.png" if cache_dir else None
    if path and path.exists():
        m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
    else:
        m = SubjectSegmenter(p.get("model", "mobile_sam.pt")).segment(disp, p["pos"], p.get("neg"))
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(path), (m * 255).astype(np.uint8))
    if m.shape != img_linear.shape[:2]:
        m = cv2.resize(m, (img_linear.shape[1], img_linear.shape[0]), interpolation=cv2.INTER_LINEAR)
    if p.get("refine", True):
        m = refine_edges(m, disp, radius=max(2, int(0.004 * max(m.shape))))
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
