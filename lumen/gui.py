"""Editor gráfico (PySide6).

Herramientas sobre la imagen:
  Sujeto IA : clic izq = incluir, clic der = excluir (re-segmenta al instante)
  Radial    : arrastrar para dibujar la elipse
  Pincel    : arrastrar para pintar, clic der arrastrando = borrar
Tecla O = mostrar/ocultar máscara.  \\ = ver original.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, Qt, QTimer
from PySide6.QtGui import QAction, QImage, QKeySequence, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QCheckBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel,
    QListWidget, QMainWindow, QMessageBox, QPushButton, QSlider, QSplitter, QVBoxLayout, QWidget,
)

from . import imageio as io
from .adjust import Adjustments
from .document import Edit, MaskLayer, sidecar_paths
from .masks import MaskComponent

PREVIEW_MAX = 1600
SLIDERS = [  # (campo, etiqueta, min, max, escala)
    ("exposure", "Exposición", -500, 500, 100.0),
    ("contrast", "Contraste", -100, 100, 1.0),
    ("highlights", "Altas luces", -100, 100, 1.0),
    ("shadows", "Sombras", -100, 100, 1.0),
    ("whites", "Blancos", -100, 100, 1.0),
    ("blacks", "Negros", -100, 100, 1.0),
    ("temperature", "Temperatura", -100, 100, 1.0),
    ("tint", "Matiz", -100, 100, 1.0),
    ("vibrance", "Intensidad", -100, 100, 1.0),
    ("saturation", "Saturación", -100, 100, 1.0),
    ("clarity", "Claridad", -100, 100, 1.0),
    ("sharpness", "Nitidez", 0, 100, 1.0),
]


def to_qimage(rgb_u8: np.ndarray) -> QImage:
    h, w = rgb_u8.shape[:2]
    rgb_u8 = np.ascontiguousarray(rgb_u8)
    return QImage(rgb_u8.data, w, h, 3 * w, QImage.Format_RGB888).copy()


class Canvas(QLabel):
    def __init__(self, win: "MainWindow"):
        super().__init__()
        self.win = win
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(400, 300)
        self.setMouseTracking(True)
        self._drag = None
        self._stroke = None

    def img_pos(self, p: QPointF):
        pm = self.pixmap()
        if pm is None or pm.isNull():
            return None
        ox = (self.width() - pm.width()) / 2
        oy = (self.height() - pm.height()) / 2
        x, y = (p.x() - ox) / pm.width(), (p.y() - oy) / pm.height()
        return (x, y) if 0 <= x <= 1 and 0 <= y <= 1 else None

    def mousePressEvent(self, e):
        pos = self.img_pos(e.position())
        if pos is None:
            return
        right = e.button() == Qt.RightButton
        tool = self.win.tool
        if tool == "subject":
            self.win.add_subject_point(pos, positive=not right)
        elif tool == "radial":
            self._drag = pos
        elif tool == "brush":
            self._stroke = {"points": [list(pos)], "size": self.win.brush_size.value() / 1000.0,
                            "feather": self.win.brush_feather.value(), "erase": right}

    def mouseMoveEvent(self, e):
        pos = self.img_pos(e.position())
        if pos is None:
            return
        if self._stroke is not None:
            self._stroke["points"].append(list(pos))
            self.win.preview_stroke(self._stroke)
        elif self._drag is not None:
            self.win.preview_radial(self._drag, pos)

    def mouseReleaseEvent(self, e):
        pos = self.img_pos(e.position())
        if self._stroke is not None:
            self.win.add_stroke(self._stroke)
            self._stroke = None
        elif self._drag is not None and pos is not None:
            self.win.add_radial(self._drag, pos)
            self._drag = None

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.win.refresh_view()


class MainWindow(QMainWindow):
    def __init__(self, photo: str | None = None):
        super().__init__()
        self.setWindowTitle("Lumen")
        self.resize(1500, 900)
        self.photo: Path | None = None
        self.img = None              # preview lineal
        self.edit = Edit()
        self.mask_cache: dict[int, np.ndarray] = {}
        self.rendered = None
        self.tool = "subject"
        self.show_mask = True
        self.show_original = False
        self._overlay = None
        self._loading = False

        self.timer = QTimer(self, singleShot=True, interval=40)
        self.timer.timeout.connect(self.render)

        self.canvas = Canvas(self)
        side = QWidget()
        lay = QVBoxLayout(side)

        # capas
        lay.addWidget(QLabel("<b>Capas</b>"))
        self.layers = QListWidget()
        self.layers.currentRowChanged.connect(self.on_layer_selected)
        lay.addWidget(self.layers, 1)
        row = QHBoxLayout()
        for text, kind in [("+ Sujeto IA", "subject"), ("+ Radial", "radial"), ("+ Pincel", "brush")]:
            b = QPushButton(text)
            b.clicked.connect(lambda _=False, k=kind: self.new_layer(k))
            row.addWidget(b)
        lay.addLayout(row)
        row = QHBoxLayout()
        self.inv = QCheckBox("Invertir")
        self.inv.toggled.connect(self.on_invert)
        dup = QPushButton("Duplicar invertida")
        dup.clicked.connect(self.duplicate_inverted)
        rm = QPushButton("Eliminar")
        rm.clicked.connect(self.delete_layer)
        row.addWidget(self.inv), row.addWidget(dup), row.addWidget(rm)
        lay.addLayout(row)

        # herramientas
        lay.addWidget(QLabel("<b>Herramienta</b> (clic der = excluir/borrar)"))
        row = QHBoxLayout()
        self.tools = QButtonGroup(self)
        for text, t in [("Sujeto IA", "subject"), ("Radial", "radial"), ("Pincel", "brush")]:
            b = QPushButton(text, checkable=True)
            b.setChecked(t == "subject")
            b.clicked.connect(lambda _=False, tt=t: self.set_tool(tt))
            self.tools.addButton(b)
            row.addWidget(b)
        lay.addLayout(row)
        form = QFormLayout()
        self.brush_size = QSlider(Qt.Horizontal, minimum=2, maximum=150, value=20)
        self.brush_feather = QSlider(Qt.Horizontal, minimum=0, maximum=100, value=60)
        form.addRow("Tamaño pincel", self.brush_size)
        form.addRow("Difuminado", self.brush_feather)
        lay.addLayout(form)

        # ajustes
        lay.addWidget(QLabel("<b>Ajustes</b> (doble clic = reset)"))
        form = QFormLayout()
        self.sliders: dict[str, tuple[QSlider, float, QLabel]] = {}
        for name, label, lo, hi, scale in SLIDERS:
            s = QSlider(Qt.Horizontal, minimum=lo, maximum=hi, value=0)
            val = QLabel("0")
            val.setMinimumWidth(36)
            s.valueChanged.connect(lambda v, n=name: self.on_slider(n, v))
            s.mouseDoubleClickEvent = lambda e, ss=s: ss.setValue(0)
            w = QWidget()
            h = QHBoxLayout(w)
            h.setContentsMargins(0, 0, 0, 0)
            h.addWidget(s), h.addWidget(val)
            form.addRow(label, w)
            self.sliders[name] = (s, scale, val)
        lay.addLayout(form)

        split = QSplitter()
        split.addWidget(self.canvas)
        split.addWidget(side)
        split.setSizes([1100, 400])
        self.setCentralWidget(split)
        self._menu()
        self.statusBar().showMessage("Abre una foto (Ctrl+O)")
        if photo:
            self.open(photo)

    # ---------- menú ----------
    def _menu(self):
        m = self.menuBar().addMenu("Archivo")
        for text, key, fn in [("Abrir…", QKeySequence.Open, self.open_dialog),
                              ("Guardar edición", QKeySequence.Save, self.save_edit),
                              ("Exportar…", "Ctrl+E", self.export)]:
            a = QAction(text, self, shortcut=key)
            a.triggered.connect(fn)
            m.addAction(a)
        v = self.menuBar().addMenu("Ver")
        for text, key, fn in [("Mostrar máscara", "O", self.toggle_mask),
                              ("Antes / después", "\\", self.toggle_original)]:
            a = QAction(text, self, shortcut=key)
            a.triggered.connect(fn)
            v.addAction(a)

    # ---------- archivo ----------
    def open_dialog(self):
        f, _ = QFileDialog.getOpenFileName(self, "Abrir foto", "", "Imágenes (*.jpg *.jpeg *.png *.tif *.tiff "
                                           "*.dng *.cr2 *.cr3 *.nef *.arw *.raf *.rw2 *.orf)")
        if f:
            self.open(f)

    def open(self, path):
        self.photo = Path(path)
        self.img = io.load(self.photo, PREVIEW_MAX)
        side, _ = sidecar_paths(self.photo)
        self.edit = Edit.load(side) if side.exists() else Edit()
        self.mask_cache.clear()
        self.rebuild_layer_list(0)
        self.render()
        self.statusBar().showMessage(f"{self.photo.name}  ·  edición en {side.name}")

    def save_edit(self):
        if self.photo:
            side, _ = sidecar_paths(self.photo)
            self.edit.save(side)
            self.statusBar().showMessage(f"Guardado {side.name}", 3000)

    def export(self):
        if not self.photo:
            return
        f, _ = QFileDialog.getSaveFileName(self, "Exportar", str(self.photo.with_name(self.photo.stem + "_lumen.jpg")),
                                           "JPEG (*.jpg);;TIFF 16 bits (*.tif)")
        if not f:
            return
        self.save_edit()
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            full = io.load(self.photo)
            _, cache = sidecar_paths(self.photo)
            io.save(self.edit.apply_crop(self.edit.render(full, cache)), f)
        finally:
            QApplication.restoreOverrideCursor()
        self.statusBar().showMessage(f"Exportado {f}", 5000)

    # ---------- capas ----------
    def rebuild_layer_list(self, select: int):
        self._loading = True
        self.layers.clear()
        self.layers.addItem("Global")
        for l in self.edit.layers:
            self.layers.addItem(("◐ " if l.invert else "● ") + l.name)
        self._loading = False
        self.layers.setCurrentRow(select)

    def current_layer(self) -> MaskLayer | None:
        r = self.layers.currentRow()
        return self.edit.layers[r - 1] if r >= 1 else None

    def current_adjust(self) -> Adjustments:
        l = self.current_layer()
        return l.adjustments if l else self.edit.global_adjustments

    def on_layer_selected(self, row):
        if self._loading or row < 0:
            return
        self._loading = True
        a = self.current_adjust()
        for name, (s, scale, val) in self.sliders.items():
            v = getattr(a, name)
            s.setValue(int(round(v * scale)))
            val.setText(f"{v:g}")
        l = self.current_layer()
        self.inv.setChecked(bool(l and l.invert))
        self._loading = False
        self._overlay = None
        self.refresh_view()

    def new_layer(self, kind):
        if self.img is None:
            return
        n = sum(1 for _ in self.edit.layers) + 1
        names = {"subject": "Sujeto", "radial": "Radial", "brush": "Pincel"}
        self.edit.layers.append(MaskLayer(f"{names[kind]} {n}"))
        self.set_tool(kind)
        self.rebuild_layer_list(len(self.edit.layers))
        self.statusBar().showMessage({"subject": "Haz clic sobre el sujeto (clic der = excluir zona)",
                                      "radial": "Arrastra para dibujar la elipse",
                                      "brush": "Pinta la zona (clic der = borrar)"}[kind])

    def delete_layer(self):
        r = self.layers.currentRow()
        if r >= 1:
            del self.edit.layers[r - 1]
            self.mask_cache.clear()
            self.rebuild_layer_list(r - 1)
            self.schedule()

    def duplicate_inverted(self):
        l = self.current_layer()
        if not l:
            return
        new = MaskLayer.from_dict(l.to_dict())
        new.name, new.invert, new.adjustments = f"{l.name} (fondo)", not l.invert, Adjustments()
        self.edit.layers.append(new)
        self.mask_cache.clear()
        self.rebuild_layer_list(len(self.edit.layers))

    def on_invert(self, checked):
        l = self.current_layer()
        if self._loading or not l:
            return
        l.invert = checked
        self.invalidate_current()
        self.rebuild_layer_list(self.layers.currentRow())

    def invalidate_current(self):
        self.mask_cache.pop(self.layers.currentRow() - 1, None)
        self._overlay = None
        self.schedule()

    def set_tool(self, t):
        self.tool = t
        for b in self.tools.buttons():
            b.setChecked(b.text().lower().startswith({"subject": "sujeto", "radial": "radial", "brush": "pincel"}[t]))

    # ---------- edición de máscara ----------
    def _ensure_layer(self, kind):
        if self.current_layer() is None:
            self.new_layer(kind)
        return self.current_layer()

    def _component(self, layer, kind):
        for c in layer.components:
            if c.kind == kind:
                return c
        c = MaskComponent(kind, {})
        layer.components.append(c)
        return c

    def add_subject_point(self, pos, positive):
        l = self._ensure_layer("subject")
        c = self._component(l, "subject")
        c.params.setdefault("pos", [])
        c.params.setdefault("neg", [])
        if positive:
            c.params["pos"].append([round(pos[0], 4), round(pos[1], 4)])
        else:
            if not c.params["pos"]:
                return
            c.params["neg"].append([round(pos[0], 4), round(pos[1], 4)])
        self.statusBar().showMessage("Segmentando con IA…")
        QApplication.processEvents()
        self.invalidate_current()
        self.render()
        self.statusBar().showMessage(f"Puntos: {len(c.params['pos'])} incluir, {len(c.params['neg'])} excluir")

    def add_radial(self, a, b):
        l = self._ensure_layer("radial")
        cx, cy = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
        rx, ry = max(abs(b[0] - a[0]) / 2, 0.01), max(abs(b[1] - a[1]) / 2, 0.01)
        l.components.append(MaskComponent("radial", {"cx": cx, "cy": cy, "rx": rx, "ry": ry, "feather": 60}))
        self.invalidate_current()

    def add_stroke(self, stroke):
        l = self._ensure_layer("brush")
        c = self._component(l, "brush")
        c.params.setdefault("strokes", []).append(stroke)
        self.invalidate_current()

    def preview_stroke(self, stroke):
        pm = self.canvas.pixmap()
        if pm is None:
            return
        p = QPainter(pm)
        color = Qt.blue if stroke["erase"] else Qt.red
        p.setPen(QPen(color, max(2, stroke["size"] * max(pm.width(), pm.height()) * 2), Qt.SolidLine, Qt.RoundCap))
        pts = stroke["points"][-2:]
        if len(pts) == 2:
            p.drawLine(QPointF(pts[0][0] * pm.width(), pts[0][1] * pm.height()),
                       QPointF(pts[1][0] * pm.width(), pts[1][1] * pm.height()))
        p.end()
        self.canvas.setPixmap(pm)

    def preview_radial(self, a, b):
        self.refresh_view()
        pm = self.canvas.pixmap()
        p = QPainter(pm)
        p.setPen(QPen(Qt.white, 2, Qt.DashLine))
        p.drawEllipse(QPointF((a[0] + b[0]) / 2 * pm.width(), (a[1] + b[1]) / 2 * pm.height()),
                      abs(b[0] - a[0]) / 2 * pm.width(), abs(b[1] - a[1]) / 2 * pm.height())
        p.end()
        self.canvas.setPixmap(pm)

    # ---------- render ----------
    def on_slider(self, name, v):
        s, scale, val = self.sliders[name]
        val.setText(f"{v / scale:g}")
        if self._loading:
            return
        setattr(self.current_adjust(), name, v / scale)
        self.schedule()

    def schedule(self):
        self.timer.start()

    def render(self):
        if self.img is None:
            return
        _, cache = sidecar_paths(self.photo)
        try:
            out = self.edit.render(self.img, cache, self.mask_cache)
        except Exception as ex:  # p.ej. modelo IA no disponible
            QMessageBox.warning(self, "Error", str(ex))
            return
        self.rendered = io.to_display(out)
        self._overlay = None
        self.refresh_view()

    def current_mask(self):
        l = self.current_layer()
        if l is None or not l.components:
            return None
        i = self.layers.currentRow() - 1
        if i not in self.mask_cache:
            _, cache = sidecar_paths(self.photo)
            self.mask_cache[i] = self.edit.layer_mask(l, self.img, cache)
        return self.mask_cache[i]

    def refresh_view(self):
        if self.rendered is None:
            return
        base = io.to_display(self.img) if self.show_original else self.rendered
        if self.show_mask and not self.show_original:
            if self._overlay is None:
                m = self.current_mask()
                if m is not None:
                    red = np.array([255, 40, 40], np.float32)
                    a = (m[..., None] * 0.45)
                    self._overlay = (base * (1 - a) + red * a).astype(np.uint8)
            if self._overlay is not None:
                base = self._overlay
        pm = QPixmap.fromImage(to_qimage(base))
        self.canvas.setPixmap(pm.scaled(self.canvas.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def toggle_mask(self):
        self.show_mask = not self.show_mask
        self._overlay = None
        self.refresh_view()

    def toggle_original(self):
        self.show_original = not self.show_original
        self.refresh_view()


def run(photo=None):
    app = QApplication.instance() or QApplication(sys.argv)
    w = MainWindow(photo)
    w.show()
    return app.exec()


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else None)
