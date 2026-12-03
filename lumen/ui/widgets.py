"""Widgets propios: slider estilo Lightroom, paneles plegables animados, histograma, curva, toast."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import (QEasingCurve, QPointF, QPropertyAnimation, QRectF, Qt, QTimer, Property,
                            Signal, QVariantAnimation)
from PySide6.QtGui import QBrush, QColor, QLinearGradient, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QSizePolicy, QToolButton, QVBoxLayout, QWidget

from . import theme
from .icons import icon


class LSlider(QWidget):
    """Slider fino con etiqueta, valor editable con rueda, doble clic = reset y pista con degradado opcional."""

    valueChanged = Signal(float)
    released = Signal()

    def __init__(self, label: str, lo: float, hi: float, default: float = 0.0, step: float = 1.0,
                 gradient: list[str] | None = None, fmt: str = "{:+.0f}", parent=None):
        super().__init__(parent)
        self.label, self.lo, self.hi, self.default, self.step = label, lo, hi, default, step
        self.gradient, self.fmt = gradient, fmt
        self._v = default
        self._hover = False
        self._drag = False
        self._glow = 0.0
        self.setFixedHeight(34)
        self.setMouseTracking(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.WheelFocus)
        self._anim = QVariantAnimation(self, duration=220, easingCurve=QEasingCurve.OutCubic)
        self._anim.valueChanged.connect(self._on_anim)

    # valor
    def value(self):
        return self._v

    def setValue(self, v, emit=False, animate=False):
        v = float(np.clip(v, self.lo, self.hi))
        if animate and abs(v - self._v) > 1e-9:
            self._anim.stop()
            self._anim.setStartValue(self._v)
            self._anim.setEndValue(v)
            self._target_emit = emit
            self._anim.start()
            return
        changed = abs(v - self._v) > 1e-9
        self._v = v
        self.update()
        if emit and changed:
            self.valueChanged.emit(v)

    def _on_anim(self, v):
        self._v = float(v)
        self.update()
        if getattr(self, "_target_emit", False):
            self.valueChanged.emit(self._v)
            if abs(self._v - self._anim.endValue()) < 1e-9:
                self.released.emit()

    def _track(self):
        return QRectF(4, 24, self.width() - 8, 3)

    def _pos_to_val(self, x):
        t = self._track()
        f = np.clip((x - t.left()) / t.width(), 0, 1)
        v = self.lo + f * (self.hi - self.lo)
        return round(v / self.step) * self.step

    def _val_to_x(self, v):
        t = self._track()
        return t.left() + (v - self.lo) / (self.hi - self.lo) * t.width()

    # eventos
    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self._drag = True
            self._press_x, self._press_v = e.position().x(), self._v
            if abs(e.position().x() - self._val_to_x(self._v)) > 8:
                self.setValue(self._pos_to_val(e.position().x()), emit=True)
                self._press_v = self._v
            self._glow_to(1.0)

    def mouseMoveEvent(self, e):
        if self._drag:
            fine = 0.25 if e.modifiers() & Qt.AltModifier else 1.0
            t = self._track()
            dv = (e.position().x() - self._press_x) / t.width() * (self.hi - self.lo) * fine
            v = round((self._press_v + dv) / self.step) * self.step
            self.setValue(v, emit=True)

    def mouseReleaseEvent(self, e):
        if self._drag:
            self._drag = False
            self._glow_to(0.0)
            self.released.emit()

    def mouseDoubleClickEvent(self, e):
        self.setValue(self.default, emit=True, animate=True)

    def wheelEvent(self, e):
        if not self.hasFocus():
            e.ignore()
            return
        d = 1 if e.angleDelta().y() > 0 else -1
        self.setValue(self._v + d * self.step * (5 if e.modifiers() & Qt.ShiftModifier else 1), emit=True)
        self.released.emit()

    def enterEvent(self, e):
        self._hover = True
        self.update()

    def leaveEvent(self, e):
        self._hover = False
        self.update()

    def _glow_to(self, target):
        a = QVariantAnimation(self, duration=160, startValue=self._glow, endValue=target)
        a.valueChanged.connect(lambda v: (setattr(self, "_glow", float(v)), self.update()))
        a.start(QVariantAnimation.DeleteWhenStopped)

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        changed = abs(self._v - self.default) > 1e-9
        p.setPen(QColor(theme.TEXT if (self._hover or changed) else "#b9bbc3"))
        p.drawText(QRectF(4, 2, self.width() * 0.7, 18), Qt.AlignLeft | Qt.AlignVCenter, self.label)
        p.setPen(QColor(theme.ACCENT_2 if changed else theme.TEXT_DIM))
        txt = self.fmt.format(self._v) if changed or self.default == 0 else self.fmt.format(self._v)
        if self.fmt.startswith("{:+") and abs(self._v) < 1e-9:
            txt = "0"
        p.drawText(QRectF(0, 2, self.width() - 4, 18), Qt.AlignRight | Qt.AlignVCenter, txt)
        t = self._track()
        if self.gradient:
            g = QLinearGradient(t.topLeft(), t.topRight())
            for i, c in enumerate(self.gradient):
                g.setColorAt(i / (len(self.gradient) - 1), QColor(c))
            p.setPen(Qt.NoPen)
            p.setBrush(g)
            p.drawRoundedRect(t, 1.5, 1.5)
        else:
            p.setPen(Qt.NoPen)
            p.setBrush(QColor("#34363d"))
            p.drawRoundedRect(t, 1.5, 1.5)
            x0 = self._val_to_x(np.clip(0 if self.lo < 0 < self.hi else self.default, self.lo, self.hi))
            x1 = self._val_to_x(self._v)
            p.setBrush(QColor(theme.ACCENT))
            p.drawRoundedRect(QRectF(min(x0, x1), t.top(), abs(x1 - x0), t.height()), 1.5, 1.5)
        x = self._val_to_x(self._v)
        if self._glow > 0:
            c = QColor(theme.ACCENT)
            c.setAlphaF(0.25 * self._glow)
            p.setBrush(c)
            p.drawEllipse(QPointF(x, t.center().y()), 6 + 5 * self._glow, 6 + 5 * self._glow)
        p.setBrush(QColor("white" if (self._hover or self._drag) else "#d9dae0"))
        p.setPen(QPen(QColor(0, 0, 0, 90), 1))
        r = 5.5 + 1.0 * self._glow
        p.drawEllipse(QPointF(x, t.center().y()), r, r)


class CollapsiblePanel(QWidget):
    """Panel con cabecera; se pliega/despliega con animación de altura y chevron que rota."""

    def __init__(self, title: str, content: QWidget, expanded=True, parent=None):
        super().__init__(parent)
        self.content = content
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        from PySide6.QtWidgets import QPushButton

        self.header = QPushButton(title.upper())
        self.header.setObjectName("panelHeader")
        self.header.setCursor(Qt.PointingHandCursor)
        self.header.setStyleSheet(
            f"QPushButton#panelHeader {{ font-size: 10px; font-weight: 600; letter-spacing: 1.4px; "
            f"color: {theme.TEXT_DIM}; text-align: left; padding: 11px 12px; border: none; border-radius: 0; "
            f"background: transparent; border-top: 1px solid {theme.LINE}; }}"
            f" QPushButton#panelHeader:hover {{ color: {theme.TEXT}; background: rgba(255,255,255,0.02); }}")
        self.header.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.header.clicked.connect(self.toggle)
        lay.addWidget(self.header)
        self.wrap = QWidget()
        wl = QVBoxLayout(self.wrap)
        wl.setContentsMargins(12, 2, 12, 12)
        wl.addWidget(content)
        lay.addWidget(self.wrap)
        self._rot = 0.0 if expanded else -90.0
        self.expanded = expanded
        if not expanded:
            self.wrap.setMaximumHeight(0)
        self.anim = QPropertyAnimation(self.wrap, b"maximumHeight", self, duration=260,
                                       easingCurve=QEasingCurve.InOutCubic)
        self.anim.finished.connect(self._done)

    def toggle(self):
        self.set_expanded(not self.expanded)

    def set_expanded(self, on: bool):
        if on == self.expanded:
            return
        self.expanded = on
        full = self.wrap.sizeHint().height()
        self.anim.stop()
        self.anim.setStartValue(self.wrap.height() if self.wrap.maximumHeight() > 0 else 0)
        self.anim.setEndValue(full if on else 0)
        self.anim.start()
        rot = QVariantAnimation(self, duration=220, startValue=self._rot, endValue=0.0 if on else -90.0,
                                easingCurve=QEasingCurve.OutCubic)
        rot.valueChanged.connect(lambda v: (setattr(self, "_rot", float(v)), self.update()))
        rot.start(QVariantAnimation.DeleteWhenStopped)

    def _done(self):
        if self.expanded:
            self.wrap.setMaximumHeight(16777215)

    def paintEvent(self, e):
        super().paintEvent(e)
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.translate(self.width() - 20, self.header.height() / 2)
        p.rotate(self._rot)
        p.setPen(QPen(QColor(theme.TEXT_DIM), 1.5, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        path = QPainterPath(QPointF(-4, -2))
        path.lineTo(0, 2)
        path.lineTo(4, -2)
        p.drawPath(path)


class Histogram(QWidget):
    """Histograma RGB con transición suave entre estados y aviso de recorte."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(110)
        self._cur = np.zeros((3, 128), np.float32)
        self._target = self._cur.copy()
        self._clip = (0.0, 0.0)
        self.timer = QTimer(self, interval=16)
        self.timer.timeout.connect(self._step)

    def set_image(self, rgb_u8: np.ndarray):
        small = rgb_u8[::4, ::4].reshape(-1, 3)
        h = np.stack([np.bincount(small[:, c] >> 1, minlength=128) for c in range(3)]).astype(np.float32)
        h = np.sqrt(h)
        h /= max(h[:, 2:-2].max(), 1)
        self._target = h
        n = len(small)
        self._clip = ((small.max(axis=1) >= 254).sum() / n, (small.min(axis=1) <= 1).sum() / n)
        self.timer.start()

    def _step(self):
        self._cur += (self._target - self._cur) * 0.3
        if np.abs(self._target - self._cur).max() < 0.002:
            self._cur = self._target.copy()
            self.timer.stop()
        self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(0, 0, self.width(), self.height())
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#111215"))
        p.drawRoundedRect(r, 8, 8)
        p.setPen(QPen(QColor(255, 255, 255, 14), 1))
        for i in range(1, 4):
            x = r.width() * i / 4
            p.drawLine(QPointF(x, 6), QPointF(x, r.height() - 6))
        p.setCompositionMode(QPainter.CompositionMode_Plus)
        cols = [QColor(230, 60, 60, 150), QColor(60, 200, 90, 150), QColor(70, 120, 255, 160)]
        for c in range(3):
            path = QPainterPath(QPointF(0, r.height()))
            for i, v in enumerate(self._cur[c]):
                path.lineTo(i / 127 * r.width(), r.height() - 4 - min(v, 1.05) * (r.height() - 12))
            path.lineTo(r.width(), r.height())
            path.closeSubpath()
            p.setBrush(cols[c])
            p.drawPath(path)
        p.setCompositionMode(QPainter.CompositionMode_SourceOver)
        for i, frac in enumerate(self._clip):
            if frac > 0.002:
                p.setBrush(QColor(255, 255, 255, int(min(255, 80 + frac * 4000))) if i == 0
                           else QColor(90, 140, 255, int(min(255, 80 + frac * 4000))))
                x = r.width() - 12 if i == 0 else 4
                p.drawRoundedRect(QRectF(x, 4, 8, 8), 2, 2)


class CurveEditor(QWidget):
    """Curva de tonos: clic para añadir punto, arrastrar para mover, doble clic para quitar."""

    changed = Signal(list)
    released = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(220)
        self.pts = [[0.0, 0.0], [1.0, 1.0]]
        self._drag = None
        self._hover = None
        self.hist = None
        self.setMouseTracking(True)

    def set_points(self, pts):
        self.pts = [list(p) for p in pts] if pts else [[0.0, 0.0], [1.0, 1.0]]
        self.update()

    def _box(self):
        s = min(self.width(), self.height()) - 12
        return QRectF((self.width() - s) / 2, 6, s, s)

    def _to_px(self, pt):
        b = self._box()
        return QPointF(b.left() + pt[0] * b.width(), b.bottom() - pt[1] * b.height())

    def _from_px(self, q):
        b = self._box()
        return [float(np.clip((q.x() - b.left()) / b.width(), 0, 1)), float(np.clip((b.bottom() - q.y()) / b.height(), 0, 1))]

    def _hit(self, q):
        for i, pt in enumerate(self.pts):
            if (self._to_px(pt) - q).manhattanLength() < 12:
                return i
        return None

    def mousePressEvent(self, e):
        i = self._hit(e.position())
        if i is None:
            v = self._from_px(e.position())
            self.pts.append(v)
            self.pts.sort()
            i = self.pts.index(v)
        self._drag = i
        self.update()

    def mouseMoveEvent(self, e):
        if self._drag is not None:
            v = self._from_px(e.position())
            i = self._drag
            if i == 0:
                v[0] = 0.0 if self.pts[0][0] == 0 else min(v[0], self.pts[1][0] - 0.01)
            elif i == len(self.pts) - 1:
                v[0] = 1.0 if self.pts[-1][0] == 1 else max(v[0], self.pts[-2][0] + 0.01)
            else:
                v[0] = float(np.clip(v[0], self.pts[i - 1][0] + 0.01, self.pts[i + 1][0] - 0.01))
            self.pts[i] = v
            self.changed.emit([list(p) for p in self.pts])
        else:
            self._hover = self._hit(e.position())
        self.update()

    def mouseReleaseEvent(self, e):
        if self._drag is not None:
            self._drag = None
            self.released.emit()

    def mouseDoubleClickEvent(self, e):
        i = self._hit(e.position())
        if i is not None and 0 < i < len(self.pts) - 1:
            del self.pts[i]
        elif i is None:
            self.pts = [[0.0, 0.0], [1.0, 1.0]]
        self.changed.emit([list(p) for p in self.pts])
        self.released.emit()
        self.update()

    def paintEvent(self, e):
        from ..adjust import curve_lut

        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        b = self._box()
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#111215"))
        p.drawRoundedRect(b, 6, 6)
        p.setPen(QPen(QColor(255, 255, 255, 18), 1))
        for i in range(1, 4):
            p.drawLine(QPointF(b.left() + b.width() * i / 4, b.top()), QPointF(b.left() + b.width() * i / 4, b.bottom()))
            p.drawLine(QPointF(b.left(), b.top() + b.height() * i / 4), QPointF(b.right(), b.top() + b.height() * i / 4))
        p.setPen(QPen(QColor(255, 255, 255, 30), 1, Qt.DashLine))
        p.drawLine(b.bottomLeft(), b.topRight())
        lut = curve_lut(self.pts, 256)
        path = QPainterPath(self._to_px([0, lut[0]]))
        for i in range(1, 256):
            path.lineTo(self._to_px([i / 255, lut[i]]))
        p.setPen(QPen(QColor("#e8e9ee"), 2))
        p.setBrush(Qt.NoBrush)
        p.drawPath(path)
        for i, pt in enumerate(self.pts):
            c = self._to_px(pt)
            active = i in (self._drag, self._hover)
            p.setBrush(QColor(theme.ACCENT if active else "white"))
            p.setPen(QPen(QColor(0, 0, 0, 120), 1))
            p.drawEllipse(c, 5 if active else 4, 5 if active else 4)


class Toast(QLabel):
    """Notificación flotante que aparece y desaparece con fundido."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setStyleSheet(f"background: rgba(30,31,36,235); border: 1px solid {theme.LINE}; border-radius: 10px;"
                           f" padding: 9px 16px; font-weight: 500;")
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self._op = 0.0
        self.hide()
        self.anim = QPropertyAnimation(self, b"opacity", self, duration=220)
        self.timer = QTimer(self, singleShot=True)
        self.timer.timeout.connect(self._fade_out)

    def _get(self):
        return self._op

    def _set(self, v):
        self._op = v
        from PySide6.QtWidgets import QGraphicsOpacityEffect

        eff = self.graphicsEffect() or QGraphicsOpacityEffect(self)
        eff.setOpacity(v)
        self.setGraphicsEffect(eff)

    opacity = Property(float, _get, _set)

    def show_msg(self, text, ms=1800):
        self.setText(text)
        self.adjustSize()
        par = self.parentWidget()
        self.move((par.width() - self.width()) // 2, par.height() - self.height() - 28)
        self.show()
        self.raise_()
        self.anim.stop()
        self.anim.setStartValue(self._op)
        self.anim.setEndValue(1.0)
        self.anim.start()
        self.timer.start(ms)

    def _fade_out(self):
        self.anim.stop()
        self.anim.setStartValue(self._op)
        self.anim.setEndValue(0.0)
        self.anim.start()


def hline():
    f = QFrame()
    f.setFixedHeight(1)
    f.setStyleSheet(f"background: {theme.LINE};")
    return f


def section_label(text):
    l = QLabel(text.upper())
    l.setObjectName("section")
    return l
