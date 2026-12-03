"""Segmentación 'Seleccionar sujeto' con MobileSAM en ONNX Runtime (sin PyTorch).

El encoder corre una sola vez por foto (~1 s en CPU) y su resultado queda en caché;
cada clic posterior solo ejecuta el decoder (~20 ms), así la máscara aparece al instante.
"""
from __future__ import annotations

import sys
import threading
from pathlib import Path

import cv2
import numpy as np

MEAN = np.array([123.675, 116.28, 103.53], np.float32)
STD = np.array([58.395, 57.12, 57.375], np.float32)


def models_dir() -> Path:
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))
    for cand in (base / "models", Path(__file__).resolve().parent / "models", Path.cwd() / "models"):
        if (cand / "sam_encoder.onnx").exists():
            return cand
    raise FileNotFoundError("No se encontraron los modelos de IA (models/sam_encoder.onnx). "
                            "Ejecuta: python tools/download_models.py")


class Segmenter:
    _inst: "Segmenter | None" = None
    _lock = threading.Lock()

    def __init__(self):
        import onnxruntime as ort

        d = models_dir()
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        self.enc = ort.InferenceSession(str(d / "sam_encoder.onnx"), opts, providers=["CPUExecutionProvider"])
        self.dec = ort.InferenceSession(str(d / "sam_decoder.onnx"), opts, providers=["CPUExecutionProvider"])
        self._key = None
        self._emb = None
        self._geom = None

    @classmethod
    def get(cls) -> "Segmenter":
        with cls._lock:
            if cls._inst is None:
                cls._inst = Segmenter()
            return cls._inst

    def set_image(self, rgb_u8: np.ndarray, key=None):
        key = key if key is not None else (rgb_u8.shape, int(rgb_u8[::97, ::97].sum()))
        if key == self._key:
            return
        h, w = rgb_u8.shape[:2]
        s = 1024.0 / max(h, w)
        nh, nw = int(h * s + 0.5), int(w * s + 0.5)
        x = cv2.resize(rgb_u8, (nw, nh), interpolation=cv2.INTER_AREA).astype(np.float32)
        x = (x - MEAN) / STD
        pad = np.zeros((1024, 1024, 3), np.float32)
        pad[:nh, :nw] = x
        self._emb = self.enc.run(None, {"image": pad.transpose(2, 0, 1)[None]})[0]
        self._geom = (h, w, nh, nw, s)
        self._key = key

    def predict(self, pos: list, neg: list | None = None) -> np.ndarray:
        """pos/neg en coordenadas normalizadas (0..1). Devuelve máscara float32 (H, W) suave."""
        h, w, nh, nw, s = self._geom
        neg = neg or []
        pts = [[x * w * s, y * h * s] for x, y in pos + neg] + [[0.0, 0.0]]
        lab = [1.0] * len(pos) + [0.0] * len(neg) + [-1.0]
        masks, iou = self.dec.run(None, {"embeddings": self._emb,
                                         "point_coords": np.array([pts], np.float32),
                                         "point_labels": np.array([lab], np.float32)})
        # 1 punto: SAM es ambiguo -> elegimos la mejor de las 3 propuestas; varios puntos: salida 0
        idx = 1 + int(np.argmax(iou[0, 1:])) if len(pos) + len(neg) == 1 else 0
        logit = cv2.resize(masks[0, idx], (1024, 1024), interpolation=cv2.INTER_LINEAR)[:nh, :nw]
        logit = cv2.resize(logit, (w, h), interpolation=cv2.INTER_LINEAR)
        return (1.0 / (1.0 + np.exp(-np.clip(logit * 4.0, -30, 30)))).astype(np.float32)
