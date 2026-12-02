"""Carga y guardado de imágenes. Internamente todo es float32 RGB lineal (0..1+)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

RAW_EXT = {".cr2", ".cr3", ".nef", ".arw", ".raf", ".rw2", ".orf", ".dng", ".pef", ".srw"}


def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055).astype(np.float32)


def load(path: str | Path, max_side: int | None = None) -> np.ndarray:
    """Devuelve RGB lineal float32 (H, W, 3)."""
    path = Path(path)
    if path.suffix.lower() in RAW_EXT:
        import rawpy

        with rawpy.imread(str(path)) as raw:
            rgb = raw.postprocess(
                gamma=(1, 1), no_auto_bright=True, output_bps=16,
                use_camera_wb=True, output_color=rawpy.ColorSpace.sRGB,
            )
        img = rgb.astype(np.float32) / 65535.0
    else:
        with Image.open(path) as im:
            im = im.convert("RGB")
            img = srgb_to_linear(np.asarray(im, dtype=np.float32) / 255.0)
    if max_side and max(img.shape[:2]) > max_side:
        img = resize(img, max_side / max(img.shape[:2]))
    return img


def resize(img: np.ndarray, scale: float) -> np.ndarray:
    import cv2

    h, w = img.shape[:2]
    return cv2.resize(img, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)


def to_display(img_linear: np.ndarray) -> np.ndarray:
    """RGB lineal -> uint8 sRGB."""
    return (linear_to_srgb(img_linear) * 255.0 + 0.5).astype(np.uint8)


def save(img_linear: np.ndarray, path: str | Path, quality: int = 95) -> None:
    path = Path(path)
    if path.suffix.lower() in {".tif", ".tiff"}:
        import cv2

        out = (linear_to_srgb(img_linear) * 65535.0 + 0.5).astype(np.uint16)
        cv2.imwrite(str(path), out[..., ::-1])
    else:
        Image.fromarray(to_display(img_linear)).save(path, quality=quality, subsampling=0)
