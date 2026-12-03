"""Trabajo en segundo plano: render (el último pedido gana), miniaturas y exportación."""
from __future__ import annotations

import traceback
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal

from .. import imageio as io


class _Sig(QObject):
    done = Signal(object)
    error = Signal(str)
    progress = Signal(int, int)


class Job(QRunnable):
    _alive: set = set()   # mantiene vivos los objetos Python hasta que sus señales se entregan

    def __init__(self, fn, *args):
        super().__init__()
        self.fn, self.args = fn, args
        self.sig = _Sig()
        self.setAutoDelete(False)
        Job._alive.add(self)
        self.sig.done.connect(self._release)
        self.sig.error.connect(self._release)

    def _release(self, *_):
        from PySide6.QtCore import QTimer

        QTimer.singleShot(0, lambda: Job._alive.discard(self))

    def run(self):
        try:
            self.sig.done.emit(self.fn(*self.args))
        except Exception:
            self.sig.error.emit(traceback.format_exc(limit=3))


class Renderer(QObject):
    """Un único hilo de render; si llegan pedidos mientras trabaja, solo se procesa el más reciente."""

    ready = Signal(object)
    failed = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(1)
        self._pending = None
        self._running = False

    def request(self, fn, *args):
        self._pending = (fn, args)
        if not self._running:
            self._launch()

    def _launch(self):
        if self._pending is None:
            return
        fn, args = self._pending
        self._pending = None
        self._running = True
        job = Job(fn, *args)
        job.sig.done.connect(self._finished)
        job.sig.error.connect(self._failed)
        self.pool.start(job)

    def _finished(self, result):
        self._running = False
        if self._pending is None:
            self.ready.emit(result)
        self._launch()

    def _failed(self, msg):
        self._running = False
        self.failed.emit(msg)
        self._launch()


def make_thumb(path: Path, size=160) -> np.ndarray:
    """Miniatura rápida: la vista previa embebida del RAW, o reducción del JPEG."""
    from PIL import Image

    if path.suffix.lower() in io.RAW_EXT:
        import rawpy
        import io as _io

        try:
            with rawpy.imread(str(path)) as raw:
                th = raw.extract_thumb()
            if th.format == rawpy.ThumbFormat.JPEG:
                im = Image.open(_io.BytesIO(th.data)).convert("RGB")
            else:
                im = Image.fromarray(th.data)
        except Exception:
            im = Image.fromarray(io.to_display(io.load(path, 800)))
    else:
        im = Image.open(path)
        im.draft("RGB", (size * 2, size * 2))
        im = im.convert("RGB")
    im.thumbnail((size, size))
    return np.asarray(im)
