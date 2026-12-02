"""Edición no destructiva: ajustes globales + capas de máscara, guardadas en un sidecar JSON.

El original nunca se modifica. foto.jpg -> foto.jpg.lumen.json (+ carpeta de caché de máscaras IA).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import adjust as adj
from .masks import MaskComponent, combine

VERSION = 1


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
                "adjustments": self.adjustments.to_dict(), "opacity": self.opacity, "enabled": self.enabled, "invert": self.invert}

    @classmethod
    def from_dict(cls, d):
        return cls(d["name"], [MaskComponent.from_dict(c) for c in d.get("components", [])],
                   adj.Adjustments.from_dict(d.get("adjustments", {})),
                   d.get("opacity", 1.0), d.get("enabled", True), d.get("invert", False))


@dataclass
class Edit:
    global_adjustments: adj.Adjustments = field(default_factory=adj.Adjustments)
    layers: list[MaskLayer] = field(default_factory=list)
    crop: list[float] | None = None  # [x0, y0, x1, y1] normalizado, se aplica al exportar

    # ---- persistencia ----
    def to_dict(self):
        return {"version": VERSION, "global": self.global_adjustments.to_dict(),
                "layers": [l.to_dict() for l in self.layers], "crop": self.crop}

    @classmethod
    def from_dict(cls, d):
        return cls(adj.Adjustments.from_dict(d.get("global", {})),
                   [MaskLayer.from_dict(l) for l in d.get("layers", [])], d.get("crop"))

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

    def render(self, img: np.ndarray, cache_dir=None, mask_cache: dict | None = None) -> np.ndarray:
        """img: RGB lineal. Las máscaras se calculan sobre la imagen original (como Lightroom)."""
        out = adj.apply(img, self.global_adjustments)
        for i, layer in enumerate(self.layers):
            if not layer.enabled or layer.adjustments.is_identity():
                continue
            if mask_cache is not None and i in mask_cache:
                m = mask_cache[i]
            else:
                m = self.layer_mask(layer, img, cache_dir)
                if mask_cache is not None:
                    mask_cache[i] = m
            local = adj.apply(out, layer.adjustments)
            out = out + (local - out) * m[..., None]
        return out

    def apply_crop(self, img: np.ndarray) -> np.ndarray:
        if not self.crop:
            return img
        h, w = img.shape[:2]
        x0, y0, x1, y1 = self.crop
        return img[round(y0 * h):round(y1 * h), round(x0 * w):round(x1 * w)]


def sidecar_paths(photo: str | Path) -> tuple[Path, Path]:
    photo = Path(photo)
    return photo.with_name(photo.name + ".lumen.json"), photo.with_name(photo.name + ".lumen-cache")
