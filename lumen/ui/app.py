"""Ventana principal de Lumen."""
from __future__ import annotations

import json
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np
from PySide6.QtCore import QEasingCurve, QPropertyAnimation, QSize, Qt, QTimer
from PySide6.QtGui import QAction, QColor, QIcon, QKeySequence, QPixmap
from PySide6.QtWidgets import (
    QApplication, QButtonGroup, QComboBox, QDialog, QFileDialog, QFrame, QGridLayout, QHBoxLayout,
    QInputDialog, QLabel, QListWidget, QListWidgetItem, QMainWindow, QMessageBox, QPushButton, QScrollArea,
    QSizePolicy, QSpinBox, QSplitter, QStackedWidget, QTabBar, QToolButton, QVBoxLayout, QWidget,
    QGraphicsOpacityEffect,
)

from .. import imageio as io
from ..adjust import HSL_COLORS, Adjustments, hue_to_rgb, luminance
from ..document import Crop, Edit, MaskLayer, sidecar_paths
from ..masks import MaskComponent
from ..presets import all_presets, save_user
from . import theme
from .canvas import Canvas, to_qimage
from .icons import icon
from .widgets import CollapsiblePanel, CurveEditor, Histogram, LSlider, Toast, section_label
from .workers import Job, Renderer, make_thumb

APP_NAME = "Lumen"
PREVIEW = 1600
FAST = 900
EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"} | io.RAW_EXT

TEMP_G = ["#3d7bff", "#d8d8d8", "#ffc23d"]
TINT_G = ["#3ec95a", "#d8d8d8", "#e04bd6"]
SAT_G = ["#8a8a8a", "#ff4d6d"]
HUE_G = ["#ff3b30", "#ff9500", "#ffcc00", "#34c759", "#5ac8fa", "#007aff", "#af52de", "#ff2d55", "#ff3b30"]
HSL_HEX = {"red": "#ff453a", "orange": "#ff9f0a", "yellow": "#ffd60a", "green": "#32d74b", "aqua": "#64d2ff",
           "blue": "#0a84ff", "purple": "#bf5af2", "magenta": "#ff375f"}
HSL_ES = {"red": "Rojo", "orange": "Naranja", "yellow": "Amarillo", "green": "Verde", "aqua": "Aguamarina",
          "blue": "Azul", "purple": "Púrpura", "magenta": "Magenta"}

BASIC = [  # campo, etiqueta, min, max, paso, degradado, formato
    ("temperature", "Temperatura", -100, 100, 1, TEMP_G, "{:+.0f}"),
    ("tint", "Matiz", -100, 100, 1, TINT_G, "{:+.0f}"),
    None,
    ("exposure", "Exposición", -5, 5, 0.01, None, "{:+.2f}"),
    ("contrast", "Contraste", -100, 100, 1, None, "{:+.0f}"),
    None,
    ("highlights", "Altas luces", -100, 100, 1, None, "{:+.0f}"),
    ("shadows", "Sombras", -100, 100, 1, None, "{:+.0f}"),
    ("whites", "Blancos", -100, 100, 1, None, "{:+.0f}"),
    ("blacks", "Negros", -100, 100, 1, None, "{:+.0f}"),
    None,
    ("texture", "Textura", -100, 100, 1, None, "{:+.0f}"),
    ("clarity", "Claridad", -100, 100, 1, None, "{:+.0f}"),
    ("dehaze", "Neblina", -100, 100, 1, None, "{:+.0f}"),
    None,
    ("vibrance", "Intensidad", -100, 100, 1, SAT_G, "{:+.0f}"),
    ("saturation", "Saturación", -100, 100, 1, SAT_G, "{:+.0f}"),
]
DETAIL = [("sharpness", "Nitidez", 0, 150, 1, None, "{:.0f}"),
          ("noise_reduction", "Reducción de ruido", 0, 100, 1, None, "{:.0f}"),
          ("color_noise", "Ruido de color", 0, 100, 1, None, "{:.0f}")]
EFFECTS = [("vignette", "Viñeta", -100, 100, 1, None, "{:+.0f}"),
           ("vignette_midpoint", "Punto medio", 0, 100, 1, None, "{:.0f}"),
           ("grain", "Grano", 0, 100, 1, None, "{:.0f}"),
           ("grain_size", "Tamaño del grano", 0, 100, 1, None, "{:.0f}")]
LOCAL = ["temperature", "tint", "exposure", "contrast", "highlights", "shadows", "whites", "blacks", "texture",
         "clarity", "dehaze", "saturation", "sharpness"]
ASPECTS = [("Original", "orig"), ("Libre", None), ("1:1", 1.0), ("4:5", 0.8), ("5:4", 1.25), ("3:2", 1.5),
           ("2:3", 2 / 3), ("16:9", 16 / 9), ("9:16", 9 / 16)]
MASK_KINDS = [("subject", "Seleccionar sujeto", "subject"), ("brush", "Pincel", "brush"),
              ("lasso", "Lazo", "lasso"), ("radial", "Radial", "radial"), ("linear", "Lineal", "linear")]


def auto_tone(img: np.ndarray) -> dict:
    """Ajuste automático: centra la exposición y recupera extremos (similar al botón Auto de Lightroom)."""
    y = luminance(img[::4, ::4])
    p50, p99, p1 = np.percentile(y, [50, 99.5, 0.5])
    exp = float(np.clip(np.log2(0.12 / max(p50, 1e-4)) * 0.7, -2.5, 2.5))
    # no quemar: las altas luces (p99.5) no deben pasar de ~0.95 tras la exposición
    exp = float(min(exp, np.log2(0.95 / max(p99, 1e-4))))
    hi = float(np.clip(-60 * max(0.0, p99 * 2 ** exp - 0.85) / 0.6, -80, 0))
    sh = float(np.clip(40 * max(0.0, 0.03 - p1 * 2 ** exp) / 0.03, 0, 50))
    return {"exposure": round(exp, 2), "highlights": round(hi), "shadows": round(sh), "contrast": 8,
            "vibrance": 12, "whites": 6, "blacks": -6}


class MainWindow(QMainWindow):
    def __init__(self, path: str | None = None):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.resize(1600, 980)
        self.setMinimumSize(1100, 700)
        self.files: list[Path] = []
        self.photo: Path | None = None
        self.src = self.src_fast = None
        self.edit = Edit()
        self.mask_cache: dict = {}
        self.history: list[tuple[str, dict]] = []
        self.hidx = -1
        self.mode = "edit"
        self.layer_idx = -1
        self.show_overlay = True
        self.clipboard: dict | None = None
        self._loading = False
        self._dragging = False
        self._preview_edit: Edit | None = None
        self._last_rendered = None

        self.renderer = Renderer(self)
        self.renderer.ready.connect(self._on_render)
        self.renderer.failed.connect(lambda m: self.toast.show_msg("Error de render: " + m.splitlines()[-1], 4000))
        self.pool_thumbs = __import__("PySide6.QtCore", fromlist=["QThreadPool"]).QThreadPool(self)
        self.pool_thumbs.setMaxThreadCount(2)
        self.pool_misc = __import__("PySide6.QtCore", fromlist=["QThreadPool"]).QThreadPool(self)
        self.pool_misc.setMaxThreadCount(1)
        self.render_timer = QTimer(self, singleShot=True, interval=15)
        self.render_timer.timeout.connect(self._request_render)
        self.save_timer = QTimer(self, singleShot=True, interval=600)
        self.save_timer.timeout.connect(self._autosave)

        self._build()
        self._shortcuts()
        if path:
            QTimer.singleShot(50, lambda: self.open_path(path))

    # =============================== UI ===============================
    def _build(self):
        root = QWidget(objectName="root")
        self.setCentralWidget(root)
        v = QVBoxLayout(root)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        v.addWidget(self._topbar())
        split = QSplitter(Qt.Horizontal)
        split.setHandleWidth(1)
        split.addWidget(self._left_panel())
        center = QWidget()
        cv = QVBoxLayout(center)
        cv.setContentsMargins(0, 0, 0, 0)
        cv.setSpacing(0)
        self.canvas = Canvas()
        cv.addWidget(self.canvas, 1)
        cv.addWidget(self._filmstrip())
        split.addWidget(center)
        split.addWidget(self._right_panel())
        split.setStretchFactor(1, 1)
        split.setSizes([250, 1000, 350])
        v.addWidget(split, 1)
        self.toast = Toast(self.canvas)
        c = self.canvas
        c.subjectClick.connect(self.on_subject_click)
        c.strokeDone.connect(self.on_stroke)
        c.lassoDone.connect(self.on_lasso)
        c.radialDone.connect(self.on_radial)
        c.linearDone.connect(self.on_linear)
        c.cropChanged.connect(self.on_crop_drag)
        c.cropReleased.connect(lambda: self.commit("Recorte"))
        c.zoomChanged.connect(lambda s: self.zoom_lbl.setText(f"{s * 100:.0f}%"))

    def _topbar(self):
        bar = QWidget()
        bar.setFixedHeight(52)
        bar.setStyleSheet(f"background: {theme.BG}; border-bottom: 1px solid {theme.LINE};")
        h = QHBoxLayout(bar)
        h.setContentsMargins(16, 0, 12, 0)
        logo = QLabel()
        logo.setPixmap(self._logo_pixmap(26))
        h.addWidget(logo)
        name = QLabel("Lumen", objectName="title")
        h.addWidget(name)
        h.addSpacing(18)
        for text, ic, fn in [("Abrir", "folder", self.open_dialog)]:
            b = QPushButton(icon(ic), f" {text}", objectName="flat")
            b.clicked.connect(fn)
            h.addWidget(b)
        h.addStretch(1)
        self.file_lbl = QLabel("", objectName="dim")
        h.addWidget(self.file_lbl)
        h.addStretch(1)
        self.btn_undo = self._tb("undo", "Deshacer (Ctrl+Z)", self.undo)
        self.btn_redo = self._tb("redo", "Rehacer (Ctrl+Shift+Z)", self.redo)
        h.addWidget(self.btn_undo)
        h.addWidget(self.btn_redo)
        self.btn_cmp = self._tb("compare", "Antes / después (Y = dividido, \\ = alternar)", self.cycle_compare)
        self.btn_cmp.setCheckable(True)
        h.addWidget(self.btn_cmp)
        self.zoom_lbl = QLabel("Ajustar", objectName="dim")
        self.zoom_lbl.setMinimumWidth(52)
        self.zoom_lbl.setAlignment(Qt.AlignCenter)
        h.addWidget(self.zoom_lbl)
        h.addSpacing(8)
        exp = QPushButton(icon("export", "#ffffff"), "  Exportar", objectName="primary")
        exp.clicked.connect(self.export_dialog)
        h.addWidget(exp)
        return bar

    def _logo_pixmap(self, s):
        from PySide6.QtGui import QPainter, QRadialGradient, QLinearGradient
        from PySide6.QtCore import QPointF, QRectF

        pm = QPixmap(s * 2, s * 2)
        pm.fill(Qt.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.Antialiasing)
        g = QLinearGradient(0, 0, s * 2, s * 2)
        g.setColorAt(0, QColor("#7aa8ff"))
        g.setColorAt(1, QColor("#a35bff"))
        p.setBrush(g)
        p.setPen(Qt.NoPen)
        p.drawRoundedRect(QRectF(0, 0, s * 2, s * 2), s * 0.55, s * 0.55)
        rg = QRadialGradient(QPointF(s * 0.84, s * 0.84), s * 1.0)
        rg.setColorAt(0, QColor(255, 255, 255, 255))
        rg.setColorAt(0.35, QColor(255, 255, 255, 150))
        rg.setColorAt(1, QColor(255, 255, 255, 0))
        p.setBrush(rg)
        p.drawRoundedRect(QRectF(0, 0, s * 2, s * 2), s * 0.55, s * 0.55)
        p.end()
        pm.setDevicePixelRatio(2)
        return pm

    def _tb(self, ic, tip, fn):
        b = QToolButton()
        b.setIcon(icon(ic))
        b.setIconSize(QSize(18, 18))
        b.setToolTip(tip)
        b.clicked.connect(fn)
        return b

    def _scroll(self, w):
        s = QScrollArea()
        s.setWidgetResizable(True)
        s.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        s.setWidget(w)
        return s

    # ---------- panel izquierdo: presets + historial ----------
    def _left_panel(self):
        side = QWidget(objectName="side")
        side.setMinimumWidth(210)
        side.setMaximumWidth(320)
        v = QVBoxLayout(side)
        v.setContentsMargins(10, 12, 10, 10)
        v.addWidget(section_label("Ajustes preestablecidos"))
        self.presets = QListWidget()
        self.presets.setMouseTracking(True)
        self.presets.itemEntered.connect(self.preview_preset)
        self.presets.itemClicked.connect(self.apply_preset)
        self.presets.viewport().installEventFilter(self)
        v.addWidget(self.presets, 3)
        b = QPushButton(icon("plus"), " Guardar ajuste actual", objectName="flat")
        b.clicked.connect(self.save_preset)
        v.addWidget(b)
        v.addSpacing(6)
        v.addWidget(section_label("Historial"))
        self.hist_list = QListWidget()
        self.hist_list.itemClicked.connect(lambda it: self.goto_history(self.hist_list.row(it)))
        v.addWidget(self.hist_list, 2)
        self._fill_presets()
        return side

    def _fill_presets(self):
        self.presets.clear()
        self._preset_data = all_presets()
        for name in self._preset_data:
            self.presets.addItem(QListWidgetItem(name))

    # ---------- panel derecho ----------
    def _right_panel(self):
        side = QWidget(objectName="side")
        side.setMinimumWidth(320)
        side.setMaximumWidth(420)
        v = QVBoxLayout(side)
        v.setContentsMargins(0, 10, 0, 0)
        v.setSpacing(6)
        hw = QWidget()
        hl = QVBoxLayout(hw)
        hl.setContentsMargins(12, 0, 12, 0)
        self.histogram = Histogram()
        hl.addWidget(self.histogram)
        self.info_lbl = QLabel("", objectName="dim")
        self.info_lbl.setAlignment(Qt.AlignCenter)
        hl.addWidget(self.info_lbl)
        v.addWidget(hw)
        # barra de módulos
        tools = QWidget()
        th = QHBoxLayout(tools)
        th.setContentsMargins(12, 4, 12, 4)
        self.mode_group = QButtonGroup(self)
        self.mode_btns = {}
        for key, ic, tip in [("edit", "eye", "Editar (E)"), ("crop", "crop", "Recortar y enderezar (R)"),
                             ("mask", "mask", "Máscaras (M)")]:
            b = QToolButton()
            b.setIcon(icon(ic))
            b.setIconSize(QSize(20, 20))
            b.setCheckable(True)
            b.setToolTip(tip)
            b.setText({"edit": "Editar", "crop": "Recortar", "mask": "Máscaras"}[key])
            b.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
            b.setMinimumWidth(86)
            b.clicked.connect(partial(self.set_mode, key))
            self.mode_group.addButton(b)
            self.mode_btns[key] = b
            th.addWidget(b)
        self.mode_btns["edit"].setChecked(True)
        v.addWidget(tools)
        self.stack = QStackedWidget()
        self.stack.addWidget(self._scroll(self._edit_page()))
        self.stack.addWidget(self._scroll(self._crop_page()))
        self.stack.addWidget(self._scroll(self._mask_page()))
        v.addWidget(self.stack, 1)
        return side

    def _slider(self, spec, target="global"):
        field, label, lo, hi, step, grad, fmt = spec
        default = getattr(Adjustments(), field)
        s = LSlider(label, lo, hi, default, step, grad, fmt)
        s.valueChanged.connect(partial(self.on_slider, field, target))
        s.released.connect(partial(self.on_slider_released, label))
        return s

    def _edit_page(self):
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 20)
        v.setSpacing(0)
        self.g_sliders: dict[str, LSlider] = {}
        # Básico
        basic = QWidget()
        bl = QVBoxLayout(basic)
        bl.setContentsMargins(0, 0, 0, 0)
        bl.setSpacing(0)
        top = QHBoxLayout()
        top.addWidget(section_label("Tono"))
        top.addStretch(1)
        auto = QPushButton("Auto")
        auto.setToolTip("Ajuste automático de tono")
        auto.clicked.connect(self.do_auto)
        top.addWidget(auto)
        bl.addLayout(top)
        for spec in BASIC:
            if spec is None:
                bl.addSpacing(8)
                continue
            s = self._slider(spec)
            self.g_sliders[spec[0]] = s
            bl.addWidget(s)
        v.addWidget(CollapsiblePanel("Básico", basic))
        # Curva
        cw = QWidget()
        cl = QVBoxLayout(cw)
        cl.setContentsMargins(0, 0, 0, 0)
        self.curve = CurveEditor()
        self.curve.changed.connect(self.on_curve)
        self.curve.released.connect(lambda: self.commit("Curva de tonos"))
        cl.addWidget(self.curve)
        hint = QLabel("Clic: añadir punto · arrastrar: mover · doble clic: quitar", objectName="dim")
        hint.setWordWrap(True)
        cl.addWidget(hint)
        v.addWidget(CollapsiblePanel("Curva de tonos", cw, expanded=False))
        # HSL
        hw = QWidget()
        hl = QVBoxLayout(hw)
        hl.setContentsMargins(0, 0, 0, 0)
        self.hsl_tabs = QTabBar()
        for t in ("Matiz", "Saturación", "Luminancia"):
            self.hsl_tabs.addTab(t)
        self.hsl_tabs.currentChanged.connect(self._load_hsl_tab)
        hl.addWidget(self.hsl_tabs)
        self.hsl_sliders = {}
        for c in HSL_COLORS:
            s = LSlider(HSL_ES[c], -100, 100, 0, 1, None, "{:+.0f}")
            s.valueChanged.connect(partial(self.on_hsl, c))
            s.released.connect(partial(self.on_slider_released, "HSL " + HSL_ES[c]))
            self.hsl_sliders[c] = s
            hl.addWidget(s)
        self._load_hsl_tab(0)
        v.addWidget(CollapsiblePanel("Mezcla de color (HSL)", hw, expanded=False))
        # Gradación
        gw = QWidget()
        gl = QVBoxLayout(gw)
        gl.setContentsMargins(0, 0, 0, 0)
        for key, label in [("shadows", "Sombras"), ("mid", "Medios tonos"), ("high", "Altas luces")]:
            gl.addWidget(section_label(label))
            hs = self._slider((f"grade_{key}_hue", "Tono", 0, 360, 1, HUE_G, "{:.0f}°"))
            ss = self._slider((f"grade_{key}_sat", "Saturación", 0, 100, 1, SAT_G, "{:.0f}"))
            self.g_sliders[f"grade_{key}_hue"] = hs
            self.g_sliders[f"grade_{key}_sat"] = ss
            gl.addWidget(hs)
            gl.addWidget(ss)
            gl.addSpacing(6)
        v.addWidget(CollapsiblePanel("Gradación de color", gw, expanded=False))
        for title, specs in [("Detalle", DETAIL), ("Efectos", EFFECTS)]:
            dw = QWidget()
            dl = QVBoxLayout(dw)
            dl.setContentsMargins(0, 0, 0, 0)
            for spec in specs:
                s = self._slider(spec)
                self.g_sliders[spec[0]] = s
                dl.addWidget(s)
            v.addWidget(CollapsiblePanel(title, dw, expanded=False))
        reset = QPushButton(icon("reset"), " Restablecer todo", objectName="flat")
        reset.clicked.connect(self.reset_all)
        v.addSpacing(10)
        v.addWidget(reset)
        v.addStretch(1)
        return w

    def _crop_page(self):
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(12, 6, 12, 12)
        v.addWidget(section_label("Proporción"))
        grid = QGridLayout()
        self.aspect_group = QButtonGroup(self)
        for i, (label, val) in enumerate(ASPECTS):
            b = QPushButton(label)
            b.setCheckable(True)
            b.clicked.connect(partial(self.set_aspect, val))
            self.aspect_group.addButton(b)
            grid.addWidget(b, i // 3, i % 3)
            if label == "Libre":
                b.setChecked(True)
        v.addLayout(grid)
        v.addSpacing(10)
        v.addWidget(section_label("Enderezar"))
        self.angle_slider = LSlider("Ángulo", -45, 45, 0, 0.1, None, "{:+.1f}°")
        self.angle_slider.valueChanged.connect(self.on_angle)
        self.angle_slider.released.connect(lambda: self.commit("Enderezar"))
        v.addWidget(self.angle_slider)
        row = QHBoxLayout()
        r = QPushButton(icon("reset"), " Restablecer")
        r.clicked.connect(self.reset_crop)
        done = QPushButton("Listo", objectName="primary")
        done.clicked.connect(lambda: self.set_mode("edit"))
        row.addWidget(r)
        row.addWidget(done)
        v.addLayout(row)
        tip = QLabel("Arrastra las esquinas o los bordes. Arrastra dentro para mover. "
                     "Haz doble clic en la foto para ampliarla.", objectName="dim")
        tip.setWordWrap(True)
        v.addWidget(tip)
        v.addStretch(1)
        return w

    def _mask_page(self):
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(12, 6, 12, 20)
        v.addWidget(section_label("Crear máscara nueva"))
        grid = QGridLayout()
        for i, (kind, label, ic) in enumerate(MASK_KINDS):
            b = QPushButton(icon(ic), "  " + label)
            b.setStyleSheet("text-align: left; padding: 8px 10px;")
            b.clicked.connect(partial(self.new_mask, kind))
            grid.addWidget(b, i // 2, i % 2)
        v.addLayout(grid)
        v.addSpacing(8)
        head = QHBoxLayout()
        head.addWidget(section_label("Máscaras"))
        head.addStretch(1)
        self.overlay_btn = self._tb("eye", "Mostrar superposición (O)", self.toggle_overlay)
        self.overlay_btn.setCheckable(True)
        self.overlay_btn.setChecked(True)
        head.addWidget(self.overlay_btn)
        v.addLayout(head)
        self.mask_list = QListWidget()
        self.mask_list.setMinimumHeight(110)
        self.mask_list.setMaximumHeight(170)
        self.mask_list.currentRowChanged.connect(self.select_layer)
        self.mask_list.itemChanged.connect(self._mask_item_changed)
        v.addWidget(self.mask_list)
        # acciones sobre la capa
        self.mask_tools = QWidget()
        mt = QVBoxLayout(self.mask_tools)
        mt.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        row.addWidget(QLabel("Añadir:", objectName="dim"))
        self.tool_group = QButtonGroup(self)
        self.tool_btns = {}
        for kind, label, ic in MASK_KINDS:
            b = QToolButton()
            b.setIcon(icon(ic))
            b.setIconSize(QSize(18, 18))
            b.setCheckable(True)
            b.setToolTip(f"{label}: Alt / clic derecho para restar")
            b.clicked.connect(partial(self.set_tool, kind))
            self.tool_group.addButton(b)
            self.tool_btns[kind] = b
            row.addWidget(b)
        row.addStretch(1)
        mt.addLayout(row)
        row = QHBoxLayout()
        inv = QPushButton(icon("invert"), " Invertir")
        inv.clicked.connect(self.invert_layer)
        dup = QPushButton(icon("copy"), " Duplicar e invertir")
        dup.clicked.connect(self.dup_invert)
        rm = self._tb("trash", "Eliminar máscara", self.delete_layer)
        row.addWidget(inv)
        row.addWidget(dup)
        row.addWidget(rm)
        mt.addLayout(row)
        self.brush_box = QWidget()
        bb = QVBoxLayout(self.brush_box)
        bb.setContentsMargins(0, 4, 0, 0)
        self.brush_size_s = LSlider("Tamaño del pincel  ( [ ] )", 1, 100, 30, 1, None, "{:.0f}")
        self.brush_size_s.valueChanged.connect(lambda val: setattr(self.canvas, "brush_size", val / 1000.0))
        self.brush_feather_s = LSlider("Difuminado", 0, 100, 60, 1, None, "{:.0f}")
        self.brush_feather_s.valueChanged.connect(lambda val: setattr(self.canvas, "brush_feather", val))
        bb.addWidget(self.brush_size_s)
        bb.addWidget(self.brush_feather_s)
        mt.addWidget(self.brush_box)
        mt.addSpacing(6)
        mt.addWidget(section_label("Ajustes de la máscara"))
        self.amount = LSlider("Cantidad", 0, 100, 100, 1, None, "{:.0f}")
        self.amount.valueChanged.connect(self.on_amount)
        self.amount.released.connect(lambda: self.commit("Cantidad de máscara"))
        mt.addWidget(self.amount)
        self.l_sliders = {}
        all_specs = {s[0]: s for s in BASIC + DETAIL if s}
        for f in LOCAL:
            s = self._slider(all_specs[f], target="local")
            self.l_sliders[f] = s
            mt.addWidget(s)
        v.addWidget(self.mask_tools)
        self.mask_hint = QLabel("Crea una máscara para editar solo una parte de la foto.\n\n"
                                "• Seleccionar sujeto: haz clic sobre él; la IA lo recorta.\n"
                                "• Clic derecho o Alt + clic: excluir una zona.\n"
                                "• Pincel: [ y ] cambian el tamaño; Alt borra.\n"
                                "• Lazo: rodea la zona a mano alzada.", objectName="dim")
        self.mask_hint.setWordWrap(True)
        v.addWidget(self.mask_hint)
        v.addStretch(1)
        return w

    def _filmstrip(self):
        self.film = QListWidget()
        self.film.setViewMode(QListWidget.IconMode)
        self.film.setFlow(QListWidget.LeftToRight)
        self.film.setWrapping(False)
        self.film.setMovement(QListWidget.Static)
        self.film.setIconSize(QSize(128, 84))
        self.film.setFixedHeight(128)
        self.film.setSpacing(4)
        self.film.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.film.setStyleSheet(f"QListWidget {{ background: {theme.PANEL}; border-top: 1px solid {theme.LINE}; }}"
                                f"QListWidget::item {{ color: {theme.TEXT_DIM}; font-size: 11px; padding: 4px; }}"
                                f"QListWidget::item:selected {{ background: rgba(79,140,255,0.25); color: white; }}")
        self.film.itemClicked.connect(lambda it: self.open_photo(Path(it.data(Qt.UserRole))))
        return self.film

    def _shortcuts(self):
        m = self.menuBar()
        m.hide()
        acts = [
            ("Abrir", QKeySequence.Open, self.open_dialog),
            ("Exportar", "Ctrl+E", self.export_dialog),
            ("Deshacer", QKeySequence.Undo, self.undo),
            ("Rehacer", "Ctrl+Shift+Z", self.redo),
            ("Rehacer2", "Ctrl+Y", self.redo),
            ("Copiar ajustes", "Ctrl+Shift+C", self.copy_settings),
            ("Pegar ajustes", "Ctrl+Shift+V", self.paste_settings),
            ("Editar", "E", lambda: self.set_mode("edit")),
            ("Recortar", "R", lambda: self.set_mode("crop")),
            ("Máscaras", "M", lambda: self.set_mode("mask")),
            ("Pincel", "B", lambda: self.mode == "mask" and self.set_tool("brush")),
            ("Lazo", "L", lambda: self.mode == "mask" and self.set_tool("lasso")),
            ("Superposición", "O", self.toggle_overlay),
            ("Antes", "\\", lambda: self.set_compare("off" if self.canvas.compare == "full" else "full")),
            ("Dividido", "Y", lambda: self.set_compare("off" if self.canvas.compare == "split" else "split")),
            ("Zoom 100", "Z", lambda: self.canvas.zoom_to(1.0) if self.canvas.fit else self.canvas.fit_view()),
            ("Ajustar", "F", self.canvas_fit),
            ("Siguiente", Qt.Key_Right, lambda: self.step_photo(1)),
            ("Anterior", Qt.Key_Left, lambda: self.step_photo(-1)),
            ("Restablecer", "Ctrl+Shift+R", self.reset_all),
        ] + [(f"Estrellas {i}", str(i), partial(self.set_rating, i)) for i in range(6)]
        for name, key, fn in acts:
            a = QAction(name, self)
            a.setShortcut(QKeySequence(key))
            a.setShortcutContext(Qt.WindowShortcut)
            a.triggered.connect(fn)
            self.addAction(a)

    def canvas_fit(self):
        self.canvas.fit_view()
        self.zoom_lbl.setText("Ajustar")

    def eventFilter(self, obj, ev):
        from PySide6.QtCore import QEvent

        if obj is self.presets.viewport() and ev.type() == QEvent.Leave and self._preview_edit is not None:
            self._preview_edit = None
            self.schedule()
        return super().eventFilter(obj, ev)

    # =============================== archivos ===============================
    def open_dialog(self):
        f, _ = QFileDialog.getOpenFileName(self, "Abrir foto (se cargará toda su carpeta)", "",
                                           "Fotos (" + " ".join("*" + e for e in sorted(EXTS)) + ")")
        if f:
            self.open_path(f)

    def open_path(self, path):
        path = Path(path)
        folder = path if path.is_dir() else path.parent
        self.files = sorted([p for p in folder.iterdir() if p.suffix.lower() in EXTS and not p.name.startswith(".")])
        self.film.clear()
        for f in self.files:
            it = QListWidgetItem(f.name[:18])
            it.setData(Qt.UserRole, str(f))
            it.setSizeHint(QSize(140, 112))
            self.film.addItem(it)
            job = Job(make_thumb, f)
            job.sig.done.connect(partial(self._set_thumb, it))
            self.pool_thumbs.start(job)
        target = path if path.is_file() else (self.files[0] if self.files else None)
        if target:
            self.open_photo(target)
        else:
            self.toast.show_msg("No hay fotos compatibles en esa carpeta")

    def _set_thumb(self, item, arr):
        try:
            item.setIcon(QIcon(QPixmap.fromImage(to_qimage(arr))))
        except RuntimeError:
            pass

    def open_photo(self, path: Path):
        if self.photo == path:
            return
        self._autosave()
        self.photo = path
        self.canvas.set_busy(True)
        self.file_lbl.setText(f"Cargando {path.name}…")
        job = Job(self._load_job, path)
        job.sig.done.connect(self._on_loaded)
        job.sig.error.connect(lambda m: (self.canvas.set_busy(False), QMessageBox.warning(self, APP_NAME, m)))
        self.pool_misc.start(job)

    @staticmethod
    def _load_job(path):
        img = io.load(path, PREVIEW)
        fast = io.resize(img, FAST / max(img.shape[:2])) if max(img.shape[:2]) > FAST else img
        return path, img, fast

    def _on_loaded(self, res):
        path, img, fast = res
        if path != self.photo:
            return
        self.src, self.src_fast = img, fast
        side, _ = sidecar_paths(path)
        try:
            self.edit = Edit.load(side) if side.exists() else Edit()
        except Exception:
            self.edit = Edit()
        self.mask_cache.clear()
        self.history = []
        self.hidx = -1
        self.push_history("Abrir")
        self.layer_idx = -1
        self.canvas.set_busy(False)
        self.canvas.fit = True
        self.load_controls()
        self.refresh_masks_list()
        self._select_film(path)
        self.file_lbl.setText(path.name)
        self.schedule()
        # calienta la IA en segundo plano para que el primer clic sea instantáneo
        self.pool_misc.start(Job(self._warm_ai, io.to_display(img)))

    @staticmethod
    def _warm_ai(disp):
        try:
            from ..ai import Segmenter

            Segmenter.get().set_image(disp)
        except Exception:
            pass

    def _select_film(self, path):
        for i in range(self.film.count()):
            if self.film.item(i).data(Qt.UserRole) == str(path):
                self.film.setCurrentRow(i)
                self.film.scrollToItem(self.film.item(i))
                break

    def step_photo(self, d):
        if not self.files or self.photo not in self.files:
            return
        i = (self.files.index(self.photo) + d) % len(self.files)
        self.open_photo(self.files[i])

    def _autosave(self):
        if self.photo and self.src is not None:
            side, _ = sidecar_paths(self.photo)
            d = self.edit.to_dict()
            if d.get("global") or d.get("layers") or d.get("crop") or d.get("rating") or side.exists():
                self.edit.save(side)
            self._mark_edited()

    def _mark_edited(self):
        for i in range(self.film.count()):
            it = self.film.item(i)
            if it.data(Qt.UserRole) == str(self.photo):
                stars = "★" * self.edit.rating
                edited = bool(self.edit.global_adjustments.to_dict() or self.edit.layers or not self.edit.crop.is_identity())
                it.setText((("● " if edited else "") + self.photo.name[:14] + ("  " + stars if stars else "")))

    # =============================== historial ===============================
    def push_history(self, label):
        snap = self.edit.to_dict()
        if self.hidx >= 0 and self.history[self.hidx][1] == snap:
            return
        self.history = self.history[: self.hidx + 1]
        self.history.append((label, snap))
        self.hidx = len(self.history) - 1
        self.hist_list.clear()
        for i, (lab, _) in enumerate(reversed(self.history)):
            self.hist_list.addItem(lab)
        self.hist_list.setCurrentRow(0)
        self.save_timer.start()

    def commit(self, label):
        self.push_history(label)

    def goto_history(self, row_from_top):
        idx = len(self.history) - 1 - row_from_top
        self._restore(idx)

    def undo(self):
        if self.hidx > 0:
            self._restore(self.hidx - 1)
            self.toast.show_msg(f"Deshacer: {self.history[self.hidx + 1][0]}", 1100)

    def redo(self):
        if self.hidx < len(self.history) - 1:
            self._restore(self.hidx + 1)
            self.toast.show_msg(f"Rehacer: {self.history[self.hidx][0]}", 1100)

    def _restore(self, idx):
        self.hidx = idx
        self.edit = Edit.from_dict(self.history[idx][1])
        self.hist_list.setCurrentRow(len(self.history) - 1 - idx)
        self.layer_idx = min(self.layer_idx, len(self.edit.layers) - 1)
        self.load_controls(animate=True)
        self.refresh_masks_list()
        self.schedule()
        self.save_timer.start()

    # =============================== controles ===============================
    def load_controls(self, animate=False):
        self._loading = True
        a = self.edit.global_adjustments
        for f, s in self.g_sliders.items():
            s.setValue(getattr(a, f), animate=animate)
        self.curve.set_points(a.curve)
        self._load_hsl_tab(self.hsl_tabs.currentIndex())
        self.angle_slider.setValue(self.edit.crop.angle)
        self._load_local()
        self._loading = False

    def _load_local(self):
        l = self.current_layer()
        was = self._loading
        self._loading = True
        if l:
            for f, s in self.l_sliders.items():
                s.setValue(getattr(l.adjustments, f), animate=True)
            self.amount.setValue(l.opacity * 100)
        self._loading = was

    def _load_hsl_tab(self, idx):
        was = self._loading
        self._loading = True
        for c, s in self.hsl_sliders.items():
            val = self.edit.global_adjustments.hsl.get(c, [0, 0, 0])[idx]
            s.setValue(val)
            base = HSL_HEX[c]
            if idx == 0:
                h0 = [0, 30, 60, 120, 180, 240, 280, 320][HSL_COLORS.index(c)]
                rgb = lambda hh: "#%02x%02x%02x" % tuple(int(x * 255) for x in hue_to_rgb(hh % 360))
                s.gradient = [rgb(h0 - 30), base, rgb(h0 + 30)]
            elif idx == 1:
                s.gradient = ["#8a8a8a", base]
            else:
                s.gradient = ["#202020", base, "#ffffff"]
            s.update()
        self._loading = was

    def on_slider(self, field, target, value):
        if self._loading:
            return
        if target == "global":
            setattr(self.edit.global_adjustments, field, value)
        else:
            l = self.current_layer()
            if not l:
                return
            setattr(l.adjustments, field, value)
        self._dragging = True
        self.schedule(fast=True)

    def on_slider_released(self, label):
        if self._loading:
            return
        self._dragging = False
        self.schedule()
        self.commit(label)

    def on_curve(self, pts):
        self.edit.global_adjustments.curve = pts
        self.schedule(fast=True)

    def on_hsl(self, color, value):
        if self._loading:
            return
        idx = self.hsl_tabs.currentIndex()
        cur = list(self.edit.global_adjustments.hsl.get(color, [0.0, 0.0, 0.0]))
        cur[idx] = value
        self.edit.global_adjustments.hsl[color] = cur
        self._dragging = True
        self.schedule(fast=True)

    def do_auto(self):
        if self.src is None:
            return
        a = self.edit.global_adjustments
        for k, val in auto_tone(self.src).items():
            setattr(a, k, val)
        self.load_controls(animate=True)
        self.schedule()
        self.commit("Auto")
        self.toast.show_msg("✨ Tono automático aplicado")

    def reset_all(self):
        self.edit = Edit(rating=self.edit.rating)
        self.layer_idx = -1
        self.load_controls(animate=True)
        self.refresh_masks_list()
        self.schedule()
        self.commit("Restablecer")

    # presets
    def _preset_edit(self, name):
        e = self.edit.copy()
        base = Adjustments.from_dict(self._preset_data[name])
        e.global_adjustments = base
        return e

    def preview_preset(self, item):
        if self.src is None:
            return
        self._preview_edit = self._preset_edit(item.text())
        self.schedule(fast=True)

    def apply_preset(self, item):
        if self.src is None:
            return
        self._preview_edit = None
        self.edit = self._preset_edit(item.text())
        self.load_controls(animate=True)
        self.schedule()
        self.commit(f"Preset: {item.text()}")
        self.toast.show_msg(f"Preset «{item.text()}» aplicado")

    def save_preset(self):
        name, ok = QInputDialog.getText(self, "Guardar ajuste", "Nombre del ajuste preestablecido:")
        if ok and name.strip():
            save_user(name.strip(), self.edit.global_adjustments.to_dict())
            self._fill_presets()
            self.toast.show_msg(f"Guardado «{name.strip()}»")

    def copy_settings(self):
        self.clipboard = self.edit.to_dict()
        self.toast.show_msg("Ajustes copiados")

    def paste_settings(self):
        if self.clipboard and self.src is not None:
            rating = self.edit.rating
            self.edit = Edit.from_dict(self.clipboard)
            self.edit.rating = rating
            self.mask_cache.clear()
            self.load_controls(animate=True)
            self.refresh_masks_list()
            self.schedule()
            self.commit("Pegar ajustes")
            self.toast.show_msg("Ajustes pegados")

    def set_rating(self, n):
        if self.src is None:
            return
        self.edit.rating = n
        self.commit(f"Calificación {n}")
        self._mark_edited()
        self.toast.show_msg("★" * n if n else "Sin calificación", 900)

    # =============================== modos ===============================
    def set_mode(self, mode):
        prev = self.mode
        self.mode = mode
        self.mode_btns[mode].setChecked(True)
        self._fade_stack({"edit": 0, "crop": 1, "mask": 2}[mode])
        if mode == "crop":
            self.canvas.crop = [self.edit.crop.x0, self.edit.crop.y0, self.edit.crop.x1, self.edit.crop.y1]
            self.canvas.set_tool("crop")
        elif mode == "mask":
            if self.layer_idx < 0 and self.edit.layers:
                self.layer_idx = len(self.edit.layers) - 1
            self.refresh_masks_list()
            self.set_tool(self._default_tool())
        else:
            self.canvas.set_tool("none")
            self.canvas.set_mask(None)
        if prev != mode:
            self.schedule()

    def _fade_stack(self, idx):
        if self.stack.currentIndex() == idx:
            return
        self.stack.setCurrentIndex(idx)
        w = self.stack.currentWidget()
        eff = QGraphicsOpacityEffect(w)
        w.setGraphicsEffect(eff)
        a = QPropertyAnimation(eff, b"opacity", w, duration=220, easingCurve=QEasingCurve.OutCubic)
        a.setStartValue(0.0)
        a.setEndValue(1.0)
        a.finished.connect(lambda: w.setGraphicsEffect(None))
        a.start(QPropertyAnimation.DeleteWhenStopped)

    def _default_tool(self):
        l = self.current_layer()
        if l and l.components:
            return l.components[-1].kind if l.components[-1].kind in self.tool_btns else "brush"
        return "subject"

    def set_tool(self, kind):
        self.canvas.set_tool(kind)
        for k, b in self.tool_btns.items():
            b.setChecked(k == kind)
        self.brush_box.setVisible(kind == "brush")

    def cycle_compare(self):
        nxt = {"off": "split", "split": "full", "full": "off"}[self.canvas.compare]
        self.set_compare(nxt)

    def set_compare(self, mode):
        self.canvas.compare = mode
        self.btn_cmp.setChecked(mode != "off")
        self.canvas.update()
        if mode != "off":
            self.toast.show_msg({"split": "Antes | Después — arrastra el divisor", "full": "Mostrando el original"}[mode], 1200)

    def set_aspect(self, val):
        if val == "orig" and self.src is not None:
            h, w = self.src.shape[:2]
            val = w / h
        self.canvas.crop_aspect = val
        if val and self.src is not None:
            h, w = self.src.shape[:2]
            x0, y0, x1, y1 = self.canvas.crop
            cw, ch = (x1 - x0) * w, (y1 - y0) * h
            if cw / ch > val:
                cw = ch * val
            else:
                ch = cw / val
            cx, cy = (x0 + x1) / 2 * w, (y0 + y1) / 2 * h
            nx0, ny0 = max(0, cx - cw / 2) / w, max(0, cy - ch / 2) / h
            self.canvas.crop = [nx0, ny0, min(1, nx0 + cw / w), min(1, ny0 + ch / h)]
            self.on_crop_drag(self.canvas.crop)
            self.commit("Proporción")
        self.canvas.update()

    def on_crop_drag(self, rect):
        c = self.edit.crop
        c.x0, c.y0, c.x1, c.y1 = rect
        self.canvas.update()

    def on_angle(self, v):
        if self._loading:
            return
        self.edit.crop.angle = v
        self.schedule(fast=True)

    def reset_crop(self):
        self.edit.crop = Crop()
        self.canvas.crop = [0, 0, 1, 1]
        self.angle_slider.setValue(0, animate=True)
        self.schedule()
        self.commit("Restablecer recorte")

    # =============================== máscaras ===============================
    def current_layer(self) -> MaskLayer | None:
        if 0 <= self.layer_idx < len(self.edit.layers):
            return self.edit.layers[self.layer_idx]
        return None

    def refresh_masks_list(self):
        self.mask_list.blockSignals(True)
        self.mask_list.clear()
        for l in self.edit.layers:
            kinds = {c.kind for c in l.components}
            ic = "subject" if "subject" in kinds else next(iter(kinds), "mask")
            it = QListWidgetItem(icon(ic if ic in ("subject", "brush", "lasso", "radial", "linear") else "mask"),
                                 ("  ◐ " if l.invert else "  ") + l.name)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked if l.enabled else Qt.Unchecked)
            self.mask_list.addItem(it)
        self.mask_list.setCurrentRow(self.layer_idx)
        self.mask_list.blockSignals(False)
        has = self.current_layer() is not None
        self.mask_tools.setVisible(has)
        self.mask_hint.setVisible(not has)
        self._load_local()

    def _mask_item_changed(self, item):
        i = self.mask_list.row(item)
        if 0 <= i < len(self.edit.layers):
            self.edit.layers[i].enabled = item.checkState() == Qt.Checked
            self.schedule()
            self.commit("Mostrar/ocultar máscara")

    def select_layer(self, row):
        self.layer_idx = row
        has = self.current_layer() is not None
        self.mask_tools.setVisible(has)
        self.mask_hint.setVisible(not has)
        self._load_local()
        if self.mode == "mask" and has:
            self.set_tool(self._default_tool())
        self.schedule()

    def new_mask(self, kind):
        if self.src is None:
            return
        if self.mode != "mask":
            self.set_mode("mask")
        names = {"subject": "Sujeto", "brush": "Pincel", "lasso": "Lazo", "radial": "Radial", "linear": "Lineal"}
        n = len(self.edit.layers) + 1
        layer = MaskLayer(f"{names[kind]} {n}")
        layer.adjustments.exposure = 0.0
        self.edit.layers.append(layer)
        self.layer_idx = len(self.edit.layers) - 1
        self.refresh_masks_list()
        self.set_tool(kind)
        self.toast.show_msg({"subject": "Haz clic sobre el sujeto ✨", "brush": "Pinta la zona · Alt para borrar",
                             "lasso": "Rodea la zona con el lazo", "radial": "Arrastra para dibujar la elipse",
                             "linear": "Arrastra para crear el degradado"}[kind], 2200)

    def _ensure_layer(self, kind):
        if self.current_layer() is None:
            self.new_mask(kind)
        return self.current_layer()

    def _src_dims(self):
        h, w = self.src.shape[:2]
        return w, h

    def _map(self, u, v):
        w, h = self._src_dims()
        x, y = self.edit.view_to_source(u, v, w, h)
        return [round(x, 5), round(y, 5)]

    def _view_scale(self):
        """Factor para pasar tamaños relativos de la vista a la foto original."""
        w, h = self._src_dims()
        c = self.edit.crop
        from ..document import _rotation_fill_scale

        s = _rotation_fill_scale(w, h, c.angle) if c.angle else 1.0
        return max((c.x1 - c.x0) * w, (c.y1 - c.y0) * h) / max(w, h) / s

    def on_subject_click(self, u, v, positive):
        l = self._ensure_layer("subject")
        comp = next((c for c in reversed(l.components) if c.kind == "subject"), None)
        if comp is None or (not positive and comp is None):
            comp = MaskComponent("subject", {"pos": [], "neg": []})
            l.components.append(comp)
        pt = self._map(u, v)
        if positive:
            comp.params.setdefault("pos", []).append(pt)
        else:
            if not comp.params.get("pos"):
                return
            comp.params.setdefault("neg", []).append(pt)
        self.canvas.set_busy(True)
        self.schedule()
        self.commit("Seleccionar sujeto")

    def on_stroke(self, stroke):
        l = self._ensure_layer("brush")
        comp = next((c for c in reversed(l.components) if c.kind == "brush"), None)
        if comp is None:
            comp = MaskComponent("brush", {"strokes": []})
            l.components.append(comp)
        s = dict(stroke)
        s["points"] = [self._map(u, v) for u, v in stroke["points"]]
        s["size"] = round(stroke["size"] * self._view_scale(), 5)
        comp.params["strokes"].append(s)
        self.schedule()
        self.commit("Pincel" if not stroke["erase"] else "Borrar pincel")

    def on_lasso(self, pts, subtract):
        l = self._ensure_layer("lasso")
        l.components.append(MaskComponent("lasso", {"points": [self._map(u, v) for u, v in pts], "feather": 15},
                                          mode="subtract" if subtract else "add"))
        self.schedule()
        self.commit("Lazo")

    def on_radial(self, p):
        l = self._ensure_layer("radial")
        cx, cy = self._map(p["cx"], p["cy"])
        w, h = self._src_dims()
        c = self.edit.crop
        from ..document import _rotation_fill_scale

        sc = _rotation_fill_scale(w, h, c.angle) if c.angle else 1.0
        rx = p["rx"] * (c.x1 - c.x0) / sc
        ry = p["ry"] * (c.y1 - c.y0) / sc
        l.components.append(MaskComponent("radial", {"cx": cx, "cy": cy, "rx": rx, "ry": ry, "feather": 60,
                                                     "angle": -c.angle}))
        self.schedule()
        self.commit("Radial")

    def on_linear(self, p):
        l = self._ensure_layer("linear")
        x0, y0 = self._map(p["x0"], p["y0"])
        x1, y1 = self._map(p["x1"], p["y1"])
        l.components.append(MaskComponent("linear", {"x0": x0, "y0": y0, "x1": x1, "y1": y1}))
        self.schedule()
        self.commit("Lineal")

    def on_amount(self, v):
        l = self.current_layer()
        if l and not self._loading:
            l.opacity = v / 100.0
            self.schedule(fast=True)

    def invert_layer(self):
        l = self.current_layer()
        if l:
            l.invert = not l.invert
            self.refresh_masks_list()
            self.schedule()
            self.commit("Invertir máscara")

    def dup_invert(self):
        l = self.current_layer()
        if l:
            n = MaskLayer.from_dict(l.to_dict())
            n.name = l.name + " · fondo"
            n.invert = not l.invert
            n.adjustments = Adjustments()
            self.edit.layers.append(n)
            self.layer_idx = len(self.edit.layers) - 1
            self.refresh_masks_list()
            self.schedule()
            self.commit("Duplicar e invertir")

    def delete_layer(self):
        if self.current_layer():
            del self.edit.layers[self.layer_idx]
            self.layer_idx = min(self.layer_idx, len(self.edit.layers) - 1)
            self.refresh_masks_list()
            self.schedule()
            self.commit("Eliminar máscara")

    def toggle_overlay(self):
        self.show_overlay = not self.show_overlay
        self.overlay_btn.setChecked(self.show_overlay)
        self.schedule()

    # =============================== render ===============================
    def schedule(self, fast=False):
        self._want_fast = fast
        self.render_timer.start()

    def _request_render(self):
        if self.src is None:
            return
        edit = (self._preview_edit or self.edit).copy()
        fast = getattr(self, "_want_fast", False) and self._dragging or self._preview_edit is not None
        src = self.src_fast if fast else self.src
        want_mask = self.mode == "mask" and self.show_overlay and self.current_layer() is not None
        layer = edit.layers[self.layer_idx] if want_mask and self.layer_idx < len(edit.layers) else None
        self.renderer.request(self._render_job, edit, src, self.mode, layer, self.mask_cache,
                              self.photo, time.monotonic())

    @staticmethod
    def _render_job(edit: Edit, src, mode, layer, mask_cache, photo, t0):
        _, cache = sidecar_paths(photo)
        dev = edit.develop(src, cache, mask_cache)
        if mode == "crop":
            out = edit.apply_rotation(dev)
            before = edit.apply_rotation(src)
        else:
            out = edit.finish(dev)
            before = edit.apply_crop(src)
        mask = None
        if layer is not None and layer.components:
            m = edit.cached_mask(layer, src, cache, mask_cache)
            mask = edit.apply_crop(m) if mode != "crop" else m
        return {"img": io.to_display(out), "before": io.to_display(before), "mask": mask,
                "ms": (time.monotonic() - t0) * 1000, "shape": src.shape}

    def _on_render(self, r):
        self.canvas.set_busy(False)
        self.canvas.set_image(r["img"])
        self.canvas.set_before(r["before"])
        self.canvas.set_mask(r["mask"] if self.mode == "mask" else None)
        self.histogram.set_image(r["img"])
        if self.src is not None and self.photo:
            h, w = r["img"].shape[:2]
            self.info_lbl.setText(f"{self.photo.suffix.upper()[1:]}  ·  {w}×{h} vista  ·  {r['ms']:.0f} ms")
        # si veníamos de una vista rápida, completa en alta calidad
        if r["shape"][:2] != self.src.shape[:2] and not self._dragging and self._preview_edit is None:
            self.schedule()

    # =============================== exportar ===============================
    def export_dialog(self):
        if self.src is None:
            return
        self._autosave()
        dlg = ExportDialog(self, self.photo, self.files)
        if dlg.exec() != QDialog.Accepted:
            return
        opts = dlg.options()
        targets = opts.pop("targets")
        self.toast.show_msg(f"Exportando {len(targets)} foto(s)…", 60000)
        job = Job(None)
        job.fn = partial(export_many, targets, opts, job.sig.progress.emit)
        job.sig.progress.connect(lambda i, n: self.toast.show_msg(f"Exportando {i}/{n}…", 60000))
        job.sig.done.connect(lambda outs: self.toast.show_msg(f"✓ {len(outs)} foto(s) exportadas en {opts['folder']}", 3500))
        job.sig.error.connect(lambda m: QMessageBox.warning(self, APP_NAME, m))
        self.pool_misc.start(job)

    def closeEvent(self, e):
        self._autosave()
        super().closeEvent(e)


class ExportDialog(QDialog):
    def __init__(self, parent, photo: Path, files: list[Path]):
        super().__init__(parent)
        self.setWindowTitle("Exportar")
        self.setMinimumWidth(420)
        self.photo, self.files = photo, files
        v = QVBoxLayout(self)
        v.setContentsMargins(20, 18, 20, 18)
        t = QLabel("Exportar", objectName="title")
        v.addWidget(t)
        g = QGridLayout()
        g.addWidget(QLabel("Fotos"), 0, 0)
        self.which = QComboBox()
        self.which.addItems(["Solo esta foto", "Todas las editadas de la carpeta", "Todas las de la carpeta"])
        g.addWidget(self.which, 0, 1)
        g.addWidget(QLabel("Formato"), 1, 0)
        self.fmt = QComboBox()
        self.fmt.addItems(["JPEG", "TIFF 16 bits", "PNG"])
        g.addWidget(self.fmt, 1, 1)
        g.addWidget(QLabel("Lado mayor (px)"), 2, 0)
        self.size = QSpinBox()
        self.size.setRange(0, 20000)
        self.size.setSpecialValueText("Original")
        self.size.setSingleStep(500)
        g.addWidget(self.size, 2, 1)
        v.addLayout(g)
        self.quality = LSlider("Calidad JPEG", 50, 100, 92, 1, None, "{:.0f}")
        v.addWidget(self.quality)
        row = QHBoxLayout()
        self.folder = photo.parent / "Lumen"
        self.folder_lbl = QLabel(str(self.folder), objectName="dim")
        self.folder_lbl.setWordWrap(True)
        b = QPushButton(icon("folder"), " Carpeta…")
        b.clicked.connect(self.pick)
        row.addWidget(self.folder_lbl, 1)
        row.addWidget(b)
        v.addLayout(row)
        row = QHBoxLayout()
        row.addStretch(1)
        c = QPushButton("Cancelar")
        c.clicked.connect(self.reject)
        ok = QPushButton("Exportar", objectName="primary")
        ok.clicked.connect(self.accept)
        row.addWidget(c)
        row.addWidget(ok)
        v.addLayout(row)

    def pick(self):
        d = QFileDialog.getExistingDirectory(self, "Carpeta de destino", str(self.folder.parent))
        if d:
            self.folder = Path(d)
            self.folder_lbl.setText(d)

    def options(self):
        i = self.which.currentIndex()
        if i == 0:
            targets = [self.photo]
        elif i == 1:
            targets = [f for f in self.files if sidecar_paths(f)[0].exists()]
        else:
            targets = list(self.files)
        return {"targets": targets, "format": ["jpg", "tif", "png"][self.fmt.currentIndex()],
                "long_edge": self.size.value(), "quality": int(self.quality.value()), "folder": str(self.folder)}


def export_many(targets, opts, progress):
    out_dir = Path(opts["folder"])
    out_dir.mkdir(parents=True, exist_ok=True)
    outs = []
    for i, f in enumerate(targets, 1):
        progress(i, len(targets))
        side, cache = sidecar_paths(f)
        edit = Edit.load(side) if side.exists() else Edit()
        img = io.load(f)
        res = edit.render(img, cache)
        if opts["long_edge"] and max(res.shape[:2]) > opts["long_edge"]:
            res = io.resize(res, opts["long_edge"] / max(res.shape[:2]))
        out = out_dir / f"{f.stem}.{opts['format']}"
        io.save(res, out, quality=opts["quality"])
        outs.append(out)
    return outs


def run(path=None):
    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setStyle("Fusion")
    app.setFont(theme.load_fonts())
    app.setStyleSheet(theme.QSS)
    w = MainWindow(path)
    w.setWindowIcon(QIcon(w._logo_pixmap(64)))
    w.show()
    return app.exec()
