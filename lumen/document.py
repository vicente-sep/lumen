"""Edición no destructiva: ajustes globales + capas de máscara + recorte, en un sidecar JSON.

El original nunca se modifica. foto.jpg -> foto.jpg.lumen.json (+ carpeta de caché de máscaras IA).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import adjust as adj
from .masks import MaskComponent, combine

VERSION = 2


@dataclass
class MaskLayer:
    name: str
    components: list[MaskComponent] = field(default_factory=list)
    adjustments: adj.Adjustments = field(default_factory=adj.Adjustments)
    opacity: float = 1.0
    enabled: bool = True
    invert: bool = False

    def to_dict(self):
        return {"name": self.name, "components": [c.to_dict() for c in self.components],
                "adjustments": self.adjustments.to_dict(), "opacity": self.opacity,
                "enabled": self.enabled, "invert": self.invert}

    @classmethod
    def from_dict(cls, d):
        return cls(d["name"], [MaskComponent.from_dict(c) for c in d.get("components", [])],
                   adj.Adjustments.from_dict(d.get("adjustments", {})),
                   d.get("opacity", 1.0), d.get("enabled", True), d.get("invert", False))


@dataclass
class Crop:
    x0: float = 0.0
    y0: float = 0.0
    x1: float = 1.0
    y1: float = 1.0
    angle: float = 0.0   # enderezar, grados

    def is_identity(self):
        return (self.x0, self.y0, self.x1, self.y1, self.angle) == (0, 0, 1, 1, 0)

    def to_dict(self):
        return {"x0": self.x0, "y0": self.y0, "x1": self.x1, "y1": self.y1, "angle": self.angle}

    @classmethod
    def from_any(cls, d):
        if not d:
            return cls()
        if isinstance(d, (list, tuple)):
            return cls(*map(float, d[:4]))
        return cls(**{k: float(v) for k, v in d.items()})


@dataclass
class Edit:
    global_adjustments: adj.Adjustments = field(default_factory=adj.Adjustments)
    layers: list[MaskLayer] = field(default_factory=list)
    crop: Crop = field(default_factory=Crop)
    rating: int = 0
    flag: int = 0   # 1 = elegida, -1 = rechazada

    # ---- persistencia ----
    def to_dict(self):
        d = {"version": VERSION, "global": self.global_adjustments.to_dict(),
             "layers": [l.to_dict() for l in self.layers]}
        if not self.crop.is_identity():
            d["crop"] = self.crop.to_dict()
        if self.rating:
            d["rating"] = self.rating
        if self.flag:
            d["flag"] = self.flag
        return d

    @classmethod
    def from_dict(cls, d):
        return cls(adj.Adjustments.from_dict(d.get("global", {})),
                   [MaskLayer.from_dict(l) for l in d.get("layers", [])],
                   Crop.from_any(d.get("crop")), int(d.get("rating", 0)), int(d.get("flag", 0)))

    def copy(self) -> "Edit":
        return Edit.from_dict(json.loads(json.dumps(self.to_dict())))

    def save(self, path):
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False))

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text()))

    # ---- render ----
    def layer_mask(self, layer: MaskLayer, img: np.ndarray, cache_dir=None) -> np.ndarray:
        m = combine(layer.components, img, cache_dir)
        if layer.invert:
            m = 1.0 - m
        return m * layer.opacity

    @staticmethod
    def mask_key(layer: MaskLayer, img: np.ndarray) -> str:
        return json.dumps([[c.to_dict() for c in layer.components], layer.invert, layer.opacity,
                           img.shape[:2]], sort_keys=True)

    def cached_mask(self, layer, img, cache_dir=None, mask_cache: dict | None = None):
        if mask_cache is None:
            return self.layer_mask(layer, img, cache_dir)
        k = self.mask_key(layer, img)
        if k not in mask_cache:
            if len(mask_cache) > 24:
                mask_cache.pop(next(iter(mask_cache)))
            mask_cache[k] = self.layer_mask(layer, img, cache_dir)
        return mask_cache[k]

    def develop(self, img: np.ndarray, cache_dir=None, mask_cache: dict | None = None) -> np.ndarray:
        """Revelado sin geometría ni efectos (lo que se ve mientras se edita una máscara)."""
        out = adj.apply(img, self.global_adjustments)
        for layer in self.layers:
            if not layer.enabled or layer.adjustments.is_identity() or not layer.components:
                continue
            m = self.cached_mask(layer, img, cache_dir, mask_cache)
            local = adj.apply(out, layer.adjustments, local=True)
            out = out + (local - out) * m[..., None]
        return out

    def finish(self, developed: np.ndarray, crop: bool = True) -> np.ndarray:
        out = self.apply_crop(developed) if crop else developed
        return adj.apply_effects(out, self.global_adjustments)

    def render(self, img: np.ndarray, cache_dir=None, mask_cache=None) -> np.ndarray:
        return self.finish(self.develop(img, cache_dir, mask_cache))

    def rotation_matrix(self, w, h):
        a = self.crop.angle
        return cv2.getRotationMatrix2D((w / 2, h / 2), a, _rotation_fill_scale(w, h, a))

    def apply_rotation(self, img: np.ndarray) -> np.ndarray:
        if not self.crop.angle:
            return img
        h, w = img.shape[:2]
        return cv2.warpAffine(img, self.rotation_matrix(w, h), (w, h), flags=cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_REFLECT)

    def apply_crop(self, img: np.ndarray) -> np.ndarray:
        c = self.crop
        if c.is_identity():
            return img
        img = self.apply_rotation(img)
        h, w = img.shape[:2]
        return img[round(c.y0 * h):round(c.y1 * h), round(c.x0 * w):round(c.x1 * w)]

    def view_to_source(self, u, v, w, h):
        """Punto normalizado en la vista recortada -> punto normalizado en la foto original."""
        c = self.crop
        x = (c.x0 + u * (c.x1 - c.x0)) * w
        y = (c.y0 + v * (c.y1 - c.y0)) * h
        if c.angle:
            inv = cv2.invertAffineTransform(self.rotation_matrix(w, h))
            x, y = inv @ np.array([x, y, 1.0])
        return float(x / w), float(y / h)

    def source_to_view(self, x, y, w, h):
        c = self.crop
        px, py = x * w, y * h
        if c.angle:
            px, py = self.rotation_matrix(w, h) @ np.array([px, py, 1.0])
        return float((px / w - c.x0) / (c.x1 - c.x0)), float((py / h - c.y0) / (c.y1 - c.y0))


def _rotation_fill_scale(w, h, angle):
    """Escala necesaria para que la imagen rotada no deje esquinas vacías."""
    t = np.deg2rad(abs(angle))
    return float(max((w * np.cos(t) + h * np.sin(t)) / w, (w * np.sin(t) + h * np.cos(t)) / h))


def sidecar_paths(photo: str | Path) -> tuple[Path, Path]:
    photo = Path(photo)
    return photo.with_name(photo.name + ".lumen.json"), photo.with_name(photo.name + ".lumen-cache")
