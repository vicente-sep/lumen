"""Lienzo de la foto: zoom/desplazamiento, antes/después y herramientas animadas.

Animaciones:
  - Pincel: anillo de tamaño/difuminado que sigue al cursor + lápiz, trazo con brillo.
  - Lazo: 'hormigas marchantes' mientras se dibuja y destello de relleno al cerrar.
  - Sujeto IA: onda expansiva en cada clic y barrido luminoso mientras la IA calcula.
  - Máscara: aparece y desaparece con fundido.
  - Recorte: rejilla de tercios que aparece al arrastrar, exterior oscurecido.
"""
from __future__ import annotations

import time

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal, QVariantAnimation, QEasingCurve
from PySide6.QtGui import (QBrush, QColor, QCursor, QImage, QLinearGradient, QPainter, QPainterPath, QPen,
                           QRadialGradient)
from PySide6.QtWidgets import QWidget

from . import theme
from .icons import pixmap

HANDLE = 9


def to_qimage(rgb_u8: np.ndarray) -> QImage:
    rgb_u8 = np.ascontiguousarray(rgb_u8)
    h, w = rgb_u8.shape[:2]
    return QImage(rgb_u8.data, w, h, 3 * w, QImage.Format_RGB888).copy()


def mask_qimage(mask: np.ndarray, color: QColor) -> QImage:
    h, w = mask.shape
    rgba = np.empty((h, w, 4), np.uint8)
    rgba[..., 0], rgba[..., 1], rgba[..., 2] = color.red(), color.green(), color.blue()
    rgba[..., 3] = (np.clip(mask, 0, 1) * 150).astype(np.uint8)
    return QImage(rgba.data, w, h, 4 * w, QImage.Format_RGBA8888).copy()


class Canvas(QWidget):
    subjectClick = Signal(float, float, bool)      # u, v, incluir
    strokeDone = Signal(dict)
    lassoDone = Signal(list, bool)                 # puntos, restar
    radialDone = Signal(dict)
    linearDone = Signal(dict)
    cropChanged = Signal(list)                     # [x0, y0, x1, y1]
    cropReleased = Signal()
    zoomChanged = Signal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMinimumSize(300, 200)
        self.img: QImage | None = None
        self.before: QImage | None = None
        self.mask_img: QImage | None = None
        self._mask_alpha = 0.0
        self.tool = "none"
        self.brush_size = 0.03      # fracción del lado mayor
        self.brush_feather = 60.0
        self.compare = "off"        # off | full | split
        self.split = 0.5
        self.fit = True
        self.scale = 1.0
        self.offset = QPointF(0, 0)
        self.crop = [0.0, 0.0, 1.0, 1.0]
        self.crop_aspect = None
        self.busy = False
        self.empty_text = "Abre una foto o una carpeta para empezar"
        # estado de interacción
        self._mouse = QPointF(-100, -100)
        self._inside = False
        self._pan = None
        self._space = False
        self._stroke = None
        self._lasso = None
        self._shape_drag = None
        self._crop_drag = None
        self._grid = 0.0
        self._ripples: list[tuple[QPointF, float, bool]] = []
        self._flash = None
        self._t0 = time.monotonic()
        self.timer = QTimer(self, interval=16)
        self.timer.timeout.connect(self._tick)
        self.timer.start()
        self._mask_anim = QVariantAnimation(self, duration=260, easingCurve=QEasingCurve.OutCubic)
        self._mask_anim.valueChanged.connect(lambda v: (setattr(self, "_mask_alpha", float(v)), self.update()))

    # ---------- API ----------
    def set_image(self, rgb_u8: np.ndarray | None, reset_view=False):
        self.img = to_qimage(rgb_u8) if rgb_u8 is not None else None
        if reset_view:
            self.fit = True
        self.update()

    def set_before(self, rgb_u8):
        self.before = to_qimage(rgb_u8) if rgb_u8 is not None else None

    def set_mask(self, mask: np.ndarray | None, animate=True):
        show = mask is not None
        if show:
            self.mask_img = mask_qimage(mask, theme.MASK_RED)
        target = 1.0 if show else 0.0
        if animate and abs(target - self._mask_alpha) > 0.01:
            self._mask_anim.stop()
            self._mask_anim.setStartValue(self._mask_alpha)
            self._mask_anim.setEndValue(target)
            self._mask_anim.start()
        else:
            self._mask_alpha = target
            self.update()

    def set_tool(self, tool):
        self.tool = tool
        self._stroke = self._lasso = self._shape_drag = None
        self.setCursor(Qt.BlankCursor if tool == "brush" else
                       Qt.CrossCursor if tool in ("subject", "lasso", "radial", "linear") else Qt.ArrowCursor)
        self.update()

    def set_busy(self, on):
        self.busy = on
        self.update()

    def zoom_to(self, s, anchor: QPointF | None = None):
        if self.img is None:
            return
        anchor = anchor or QPointF(self.width() / 2, self.height() / 2)
        r = self.image_rect()
        rel = QPointF((anchor.x() - r.x()) / r.width(), (anchor.y() - r.y()) / r.height())
        self.fit = False
        self.scale = float(np.clip(s, 0.05, 8.0))
        w, h = self.img.width() * self.scale, self.img.height() * self.scale
        self.offset = QPointF(anchor.x() - rel.x() * w - (self.width() - w) / 2,
                              anchor.y() - rel.y() * h - (self.height() - h) / 2)
        self.zoomChanged.emit(self.scale)
        self.update()

    def fit_view(self):
        self.fit = True
        self.update()

    # ---------- geometría ----------
    def image_rect(self) -> QRectF:
        if self.img is None:
            return QRectF()
        iw, ih = self.img.width(), self.img.height()
        if self.fit:
            pad = 24
            s = min((self.width() - 2 * pad) / iw, (self.height() - 2 * pad) / ih)
            self.scale = s
            return QRectF((self.width() - iw * s) / 2, (self.height() - ih * s) / 2, iw * s, ih * s)
        w, h = iw * self.scale, ih * self.scale
        return QRectF((self.width() - w) / 2 + self.offset.x(), (self.height() - h) / 2 + self.offset.y(), w, h)

    def to_norm(self, q: QPointF):
        r = self.image_rect()
        return ((q.x() - r.x()) / r.width(), (q.y() - r.y()) / r.height())

    def to_widget(self, u, v) -> QPointF:
        r = self.image_rect()
        return QPointF(r.x() + u * r.width(), r.y() + v * r.height())

    def brush_px(self):
        r = self.image_rect()
        return self.brush_size * max(r.width(), r.height())

    # ---------- animación ----------
    def _tick(self):
        now = time.monotonic()
        self._ripples = [rp for rp in self._ripples if now - rp[1] < 0.9]
        if self._flash and now - self._flash[1] > 0.6:
            self._flash = None
        target = 1.0 if (self._crop_drag is not None) else 0.0
        self._grid += (target - self._grid) * 0.2
        animating = (self._ripples or self._flash or self.busy or self._lasso or self._stroke
                     or self.tool in ("brush", "lasso", "crop", "radial") or abs(self._grid - target) > 0.01)
        if animating:
            self.update()

    # ---------- eventos ----------
    def keyPressEvent(self, e):
        if e.key() == Qt.Key_Space and not e.isAutoRepeat():
            self._space = True
            self.setCursor(Qt.OpenHandCursor)
        elif e.key() == Qt.Key_BracketLeft:
            self.brush_size = max(0.003, self.brush_size / 1.15)
        elif e.key() == Qt.Key_BracketRight:
            self.brush_size = min(0.3, self.brush_size * 1.15)
        else:
            super().keyPressEvent(e)
        self.update()

    def keyReleaseEvent(self, e):
        if e.key() == Qt.Key_Space and not e.isAutoRepeat():
            self._space = False
            self.set_tool(self.tool)
        else:
            super().keyReleaseEvent(e)

    def wheelEvent(self, e):
        if self.img is None:
            return
        if self.tool == "brush" and e.modifiers() & Qt.ControlModifier:
            self.brush_size *= 1.1 if e.angleDelta().y() > 0 else 1 / 1.1
            self.brush_size = float(np.clip(self.brush_size, 0.003, 0.3))
            self.update()
            return
        self.image_rect()
        f = 1.15 if e.angleDelta().y() > 0 else 1 / 1.15
        self.zoom_to(self.scale * f, e.position())

    def mouseDoubleClickEvent(self, e):
        if self.tool in ("none", "crop") and self.img is not None:
            if self.fit:
                self.zoom_to(1.0, e.position())
            else:
                self.fit_view()

    def mousePressEvent(self, e):
        self.setFocus()
        if self.img is None:
            return
        pos = e.position()
        if e.button() == Qt.MiddleButton or self._space or (self.tool == "none" and e.button() == Qt.LeftButton
                                                             and not self.fit):
            self._pan = (pos, QPointF(self.offset))
            self.setCursor(Qt.ClosedHandCursor)
            return
        if self.compare == "split" and abs(pos.x() - self._split_x()) < 8:
            self._shape_drag = ("split", None)
            return
        u, v = self.to_norm(pos)
        right = e.button() == Qt.RightButton
        alt = bool(e.modifiers() & Qt.AltModifier)
        if self.tool == "subject":
            if 0 <= u <= 1 and 0 <= v <= 1:
                self._ripples.append((pos, time.monotonic(), not (right or alt)))
                self.subjectClick.emit(u, v, not (right or alt))
        elif self.tool == "brush":
            self._stroke = {"points": [[u, v]], "size": self.brush_size, "feather": self.brush_feather,
                            "erase": right or alt}
        elif self.tool == "lasso":
            self._lasso = {"points": [[u, v]], "subtract": right or alt}
        elif self.tool in ("radial", "linear"):
            self._shape_drag = (self.tool, (u, v), (u, v))
        elif self.tool == "crop":
            self._crop_drag = (self._crop_hit(pos), (u, v), list(self.crop))

    def mouseMoveEvent(self, e):
        pos = e.position()
        self._mouse = pos
        self._inside = True
        if self._pan:
            start, off = self._pan
            self.fit = False
            self.offset = off + (pos - start)
            self.update()
            return
        u, v = self.to_norm(pos)
        if self._shape_drag and self._shape_drag[0] == "split":
            r = self.image_rect()
            self.split = float(np.clip((pos.x() - r.x()) / r.width(), 0, 1))
        elif self._stroke is not None:
            last = self._stroke["points"][-1]
            if abs(u - last[0]) + abs(v - last[1]) > 0.002:
                self._stroke["points"].append([u, v])
        elif self._lasso is not None:
            last = self._lasso["points"][-1]
            if abs(u - last[0]) + abs(v - last[1]) > 0.003:
                self._lasso["points"].append([u, v])
        elif self._shape_drag:
            self._shape_drag = (self._shape_drag[0], self._shape_drag[1], (u, v))
        elif self._crop_drag:
            self._drag_crop(u, v)
        elif self.tool == "crop":
            h = self._crop_hit(pos)
            self.setCursor({"move": Qt.SizeAllCursor, "tl": Qt.SizeFDiagCursor, "br": Qt.SizeFDiagCursor,
                            "tr": Qt.SizeBDiagCursor, "bl": Qt.SizeBDiagCursor, "l": Qt.SizeHorCursor,
                            "r": Qt.SizeHorCursor, "t": Qt.SizeVerCursor, "b": Qt.SizeVerCursor}.get(h, Qt.ArrowCursor))
        self.update()

    def mouseReleaseEvent(self, e):
        if self._pan:
            self._pan = None
            self.set_tool(self.tool)
            return
        if self._stroke is not None:
            self.strokeDone.emit(self._stroke)
            self._stroke = None
        elif self._lasso is not None:
            pts = self._lasso["points"]
            if len(pts) > 4:
                self._flash = (pts, time.monotonic(), self._lasso["subtract"])
                self.lassoDone.emit(pts, self._lasso["subtract"])
            self._lasso = None
        elif self._shape_drag:
            kind = self._shape_drag[0]
            if kind in ("radial", "linear"):
                (u0, v0), (u1, v1) = self._shape_drag[1], self._shape_drag[2]
                if abs(u1 - u0) + abs(v1 - v0) > 0.01:
                    if kind == "radial":
                        self.radialDone.emit({"cx": (u0 + u1) / 2, "cy": (v0 + v1) / 2, "rx": abs(u1 - u0) / 2,
                                              "ry": abs(v1 - v0) / 2, "feather": 60})
                    else:
                        self.linearDone.emit({"x0": u0, "y0": v0, "x1": u1, "y1": v1})
            self._shape_drag = None
        elif self._crop_drag:
            self._crop_drag = None
            self.cropReleased.emit()
        self.update()

    def leaveEvent(self, e):
        self._inside = False
        self.update()

    # ---------- recorte ----------
    def _crop_rect_w(self):
        r = self.image_rect()
        x0, y0, x1, y1 = self.crop
        return QRectF(r.x() + x0 * r.width(), r.y() + y0 * r.height(), (x1 - x0) * r.width(), (y1 - y0) * r.height())

    def _crop_hit(self, q):
        c = self._crop_rect_w()
        pts = {"tl": c.topLeft(), "tr": c.topRight(), "bl": c.bottomLeft(), "br": c.bottomRight()}
        for k, p in pts.items():
            if (p - q).manhattanLength() < 18:
                return k
        if abs(q.x() - c.left()) < 8 and c.top() < q.y() < c.bottom():
            return "l"
        if abs(q.x() - c.right()) < 8 and c.top() < q.y() < c.bottom():
            return "r"
        if abs(q.y() - c.top()) < 8 and c.left() < q.x() < c.right():
            return "t"
        if abs(q.y() - c.bottom()) < 8 and c.left() < q.x() < c.right():
            return "b"
        return "move" if c.contains(q) else "new"

    def _drag_crop(self, u, v):
        mode, (su, sv), orig = self._crop_drag
        x0, y0, x1, y1 = orig
        u, v = float(np.clip(u, 0, 1)), float(np.clip(v, 0, 1))
        if mode == "move":
            dx = float(np.clip(u - su, -x0, 1 - x1))
            dy = float(np.clip(v - sv, -y0, 1 - y1))
            self.crop = [x0 + dx, y0 + dy, x1 + dx, y1 + dy]
        else:
            if mode == "new":
                x0, y0, x1, y1 = su, sv, u, v
            else:
                if "l" in mode:
                    x0 = u
                if "r" in mode:
                    x1 = u
                if "t" in mode:
                    y0 = v
                if "b" in mode:
                    y1 = v
            x0, x1 = sorted((x0, x1))
            y0, y1 = sorted((y0, y1))
            if self.crop_aspect and self.img is not None:
                iw, ih = self.img.width(), self.img.height()
                w_px, h_px = (x1 - x0) * iw, (y1 - y0) * ih
                target = self.crop_aspect
                if mode in ("t", "b"):
                    w_px = h_px * target
                else:
                    h_px = w_px / target
                if "t" in mode:
                    y0 = y1 - h_px / ih
                else:
                    y1 = y0 + h_px / ih
                if "l" in mode:
                    x0 = x1 - w_px / iw
                else:
                    x1 = x0 + w_px / iw
            x0, y0 = max(0.0, x0), max(0.0, y0)
            x1, y1 = min(1.0, x1), min(1.0, y1)
            if x1 - x0 > 0.02 and y1 - y0 > 0.02:
                self.crop = [x0, y0, x1, y1]
        self.cropChanged.emit(list(self.crop))

    def _split_x(self):
        r = self.image_rect()
        return r.x() + self.split * r.width()

    # ---------- dibujo ----------
    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        p.fillRect(self.rect(), QColor(theme.BG))
        if self.img is None:
            self._paint_empty(p)
            return
        r = self.image_rect()
        # sombra suave bajo la foto
        for i in range(8, 0, -2):
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(0, 0, 0, 10))
            p.drawRoundedRect(r.adjusted(-i, -i + 4, i, i + 4), i, i)
        if self.compare == "full" and self.before is not None:
            p.drawImage(r, self.before)
            self._badge(p, r, "ANTES", left=True)
        else:
            p.drawImage(r, self.img)
            if self.compare == "split" and self.before is not None:
                sx = self._split_x()
                p.save()
                p.setClipRect(QRectF(r.x(), r.y(), sx - r.x(), r.height()))
                p.drawImage(r, self.before)
                p.restore()
                p.setPen(QPen(QColor(255, 255, 255, 220), 1.5))
                p.drawLine(QPointF(sx, r.top()), QPointF(sx, r.bottom()))
                p.setBrush(QColor(255, 255, 255))
                p.setPen(Qt.NoPen)
                p.drawEllipse(QPointF(sx, r.center().y()), 11, 11)
                p.setPen(QPen(QColor(30, 30, 30), 1.6))
                cy = r.center().y()
                p.drawLine(QPointF(sx - 5, cy), QPointF(sx - 2, cy - 3))
                p.drawLine(QPointF(sx - 5, cy), QPointF(sx - 2, cy + 3))
                p.drawLine(QPointF(sx + 5, cy), QPointF(sx + 2, cy - 3))
                p.drawLine(QPointF(sx + 5, cy), QPointF(sx + 2, cy + 3))
                self._badge(p, r, "ANTES", left=True)
                self._badge(p, r, "DESPUÉS", left=False)
        if self.mask_img is not None and self._mask_alpha > 0.01 and self.compare == "off":
            p.setOpacity(self._mask_alpha)
            p.drawImage(r, self.mask_img)
            p.setOpacity(1.0)
        if self.busy:
            self._paint_scan(p, r)
        self._paint_ripples(p)
        if self._flash:
            self._paint_flash(p)
        if self.tool == "crop":
            self._paint_crop(p, r)
        if self._shape_drag and self._shape_drag[0] in ("radial", "linear"):
            self._paint_shape(p)
        if self._lasso:
            self._paint_lasso(p, self._lasso["points"], closed=False, subtract=self._lasso["subtract"])
        if self.tool == "brush":
            self._paint_brush(p)

    def _paint_empty(self, p):
        c = QPointF(self.width() / 2, self.height() / 2 - 20)
        t = time.monotonic() - self._t0
        g = QRadialGradient(c, 120)
        a = 40 + 20 * np.sin(t * 1.5)
        g.setColorAt(0, QColor(79, 140, 255, int(a)))
        g.setColorAt(1, QColor(79, 140, 255, 0))
        p.setBrush(g)
        p.setPen(Qt.NoPen)
        p.drawEllipse(c, 120, 120)
        p.drawPixmap(int(c.x() - 28), int(c.y() - 28), pixmap("folder", "#9fb8ff", 56))
        p.setPen(QColor(theme.TEXT_DIM))
        p.drawText(QRectF(0, c.y() + 50, self.width(), 24), Qt.AlignCenter, self.empty_text)
        self.update()

    def _badge(self, p, r, text, left):
        f = p.font()
        f.setPointSizeF(8.5)
        f.setBold(True)
        p.setFont(f)
        w = p.fontMetrics().horizontalAdvance(text) + 16
        box = QRectF(r.x() + 12 if left else r.right() - w - 12, r.y() + 12, w, 22)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(0, 0, 0, 150))
        p.drawRoundedRect(box, 11, 11)
        p.setPen(QColor(255, 255, 255))
        p.drawText(box, Qt.AlignCenter, text)

    def _paint_scan(self, p, r):
        t = (time.monotonic() * 0.9) % 1.4 - 0.2
        x = r.x() + t * r.width()
        g = QLinearGradient(QPointF(x - 140, 0), QPointF(x + 140, 0))
        g.setColorAt(0, QColor(120, 170, 255, 0))
        g.setColorAt(0.5, QColor(140, 185, 255, 70))
        g.setColorAt(1, QColor(120, 170, 255, 0))
        p.save()
        p.setClipRect(r)
        p.fillRect(r, g)
        p.restore()

    def _paint_ripples(self, p):
        now = time.monotonic()
        for pos, t0, positive in self._ripples:
            k = (now - t0) / 0.9
            col = QColor(theme.ACCENT_2 if positive else theme.DANGER)
            for j in range(2):
                kk = k - j * 0.18
                if 0 < kk < 1:
                    col.setAlphaF(0.8 * (1 - kk))
                    p.setPen(QPen(col, 2.2))
                    p.setBrush(Qt.NoBrush)
                    p.drawEllipse(pos, 6 + 38 * kk, 6 + 38 * kk)
            col.setAlphaF(max(0.0, 1 - k * 0.6))
            p.setBrush(col)
            p.setPen(QPen(QColor(255, 255, 255, int(255 * max(0, 1 - k * 0.6))), 1.5))
            p.drawEllipse(pos, 5, 5)

    def _ants_pen(self, color=QColor(255, 255, 255), width=1.5):
        pen = QPen(color, width, Qt.CustomDashLine)
        pen.setDashPattern([4, 4])
        pen.setDashOffset(-(time.monotonic() * 16) % 8)
        return pen

    def _paint_lasso(self, p, pts, closed, subtract=False, fill_alpha=0.0):
        if len(pts) < 2:
            return
        path = QPainterPath(self.to_widget(*pts[0]))
        for u, v in pts[1:]:
            path.lineTo(self.to_widget(u, v))
        if closed:
            path.closeSubpath()
        if fill_alpha > 0:
            c = QColor(theme.DANGER if subtract else theme.ACCENT_2)
            c.setAlphaF(fill_alpha)
            p.fillPath(path, c)
        p.setPen(QPen(QColor(0, 0, 0, 160), 2.5))
        p.drawPath(path)
        p.setPen(self._ants_pen())
        p.drawPath(path)
        if not closed:
            # línea de cierre punteada hacia el inicio + punto de inicio pulsante
            start = self.to_widget(*pts[0])
            end = self.to_widget(*pts[-1])
            pen = QPen(QColor(255, 255, 255, 90), 1, Qt.DotLine)
            p.setPen(pen)
            p.drawLine(end, start)
            pulse = 4 + 2 * np.sin(time.monotonic() * 8)
            p.setBrush(QColor(theme.ACCENT_2))
            p.setPen(QPen(QColor(255, 255, 255), 1.2))
            p.drawEllipse(start, pulse, pulse)
            p.drawPixmap(int(end.x() + 6), int(end.y() - 22), pixmap("lasso", "#ffffff", 18))

    def _paint_flash(self, p):
        pts, t0, sub = self._flash
        k = (time.monotonic() - t0) / 0.6
        self._paint_lasso(p, pts, closed=True, subtract=sub, fill_alpha=0.45 * (1 - k) ** 2)

    def _paint_brush(self, p):
        if self._stroke and len(self._stroke["points"]) > 1:
            path = QPainterPath(self.to_widget(*self._stroke["points"][0]))
            for u, v in self._stroke["points"][1:]:
                path.lineTo(self.to_widget(u, v))
            w = self._stroke["size"] / self.brush_size * self.brush_px() * 2
            col = QColor(90, 140, 255, 90) if self._stroke["erase"] else QColor(255, 80, 100, 110)
            glow = QColor(col)
            glow.setAlpha(40)
            p.setPen(QPen(glow, w * 1.25, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            p.drawPath(path)
            p.setPen(QPen(col, w, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            p.drawPath(path)
        if not self._inside:
            return
        m = self._mouse
        rad = self.brush_px()
        inner = rad * (1 - self.brush_feather / 100.0 * 0.7)
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor(0, 0, 0, 140), 3))
        p.drawEllipse(m, rad, rad)
        p.setPen(QPen(QColor(255, 255, 255, 230), 1.3))
        p.drawEllipse(m, rad, rad)
        p.setPen(QPen(QColor(255, 255, 255, 120), 1, Qt.DashLine))
        p.drawEllipse(m, inner, inner)
        erase = bool(QApplication_mods() & Qt.AltModifier)
        p.setPen(QPen(QColor(255, 255, 255), 1.5))
        p.drawLine(m + QPointF(-3, 0), m + QPointF(3, 0))
        if not erase:
            p.drawLine(m + QPointF(0, -3), m + QPointF(0, 3))
        # lápiz que acompaña al cursor, con leve balanceo
        sway = 3 * np.sin(time.monotonic() * 3)
        p.save()
        p.translate(m + QPointF(rad * 0.72 + 6, -rad * 0.72 - 22))
        p.rotate(sway)
        p.drawPixmap(0, 0, pixmap("erase" if erase else "brush", "#ffffff", 22))
        p.restore()

    def _paint_shape(self, p):
        kind, (u0, v0), (u1, v1) = self._shape_drag
        a, b = self.to_widget(u0, v0), self.to_widget(u1, v1)
        if kind == "radial":
            c = (a + b) / 2
            rx, ry = abs(b.x() - a.x()) / 2, abs(b.y() - a.y()) / 2
            g = QRadialGradient(c, max(rx, ry))
            g.setColorAt(0, QColor(255, 80, 100, 90))
            g.setColorAt(1, QColor(255, 80, 100, 0))
            p.setBrush(g)
            p.setPen(Qt.NoPen)
            p.drawEllipse(c, rx, ry)
            p.setBrush(Qt.NoBrush)
            p.setPen(self._ants_pen())
            p.drawEllipse(c, rx, ry)
            p.setPen(QPen(QColor(255, 255, 255, 110), 1, Qt.DashLine))
            p.drawEllipse(c, rx * 0.4, ry * 0.4)
            p.setBrush(QColor("white"))
            p.setPen(QPen(QColor(0, 0, 0, 120), 1))
            for h in (QPointF(c.x() + rx, c.y()), QPointF(c.x() - rx, c.y()), QPointF(c.x(), c.y() + ry),
                      QPointF(c.x(), c.y() - ry), c):
                p.drawEllipse(h, 4, 4)
        else:
            d = b - a
            n = QPointF(-d.y(), d.x())
            ln = max(1e-6, (n.x() ** 2 + n.y() ** 2) ** 0.5)
            n = n / ln * 2000
            for pt, alpha in ((a, 230), ((a + b) / 2, 110), (b, 230)):
                p.setPen(QPen(QColor(255, 255, 255, alpha), 1.4, Qt.SolidLine if alpha > 200 else Qt.DashLine))
                p.drawLine(pt - n, pt + n)
            p.setBrush(QColor("white"))
            p.drawEllipse((a + b) / 2, 5, 5)

    def _paint_crop(self, p, r):
        c = self._crop_rect_w()
        outside = QPainterPath()
        outside.addRect(r)
        inner = QPainterPath()
        inner.addRect(c)
        p.fillPath(outside.subtracted(inner), QColor(10, 10, 12, 170))
        p.setPen(QPen(QColor(255, 255, 255, 230), 1.2))
        p.setBrush(Qt.NoBrush)
        p.drawRect(c)
        a = int(140 * self._grid) + 30
        p.setPen(QPen(QColor(255, 255, 255, a), 1))
        for i in (1, 2):
            p.drawLine(QPointF(c.left() + c.width() * i / 3, c.top()), QPointF(c.left() + c.width() * i / 3, c.bottom()))
            p.drawLine(QPointF(c.left(), c.top() + c.height() * i / 3), QPointF(c.right(), c.top() + c.height() * i / 3))
        p.setPen(QPen(QColor("white"), 3.2, Qt.SolidLine, Qt.SquareCap))
        L = 16
        for corner, dx, dy in ((c.topLeft(), 1, 1), (c.topRight(), -1, 1), (c.bottomLeft(), 1, -1),
                               (c.bottomRight(), -1, -1)):
            p.drawLine(corner, corner + QPointF(L * dx, 0))
            p.drawLine(corner, corner + QPointF(0, L * dy))
        for mid, horiz in ((QPointF(c.center().x(), c.top()), True), (QPointF(c.center().x(), c.bottom()), True),
                           (QPointF(c.left(), c.center().y()), False), (QPointF(c.right(), c.center().y()), False)):
            p.drawLine(mid - (QPointF(8, 0) if horiz else QPointF(0, 8)), mid + (QPointF(8, 0) if horiz else QPointF(0, 8)))
        if self._crop_drag and self.img is not None:
            w = round((self.crop[2] - self.crop[0]) * self.img.width())
            h = round((self.crop[3] - self.crop[1]) * self.img.height())
            self._badge(p, c, f"{w} × {h}", left=True)


def QApplication_mods():
    from PySide6.QtWidgets import QApplication

    return QApplication.keyboardModifiers()
