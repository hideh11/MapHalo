"""Map review, drawing and cropping shared between the editor and live view."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QIcon,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
)
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

import desktop
from model import COLORS

STYLE = """
QWidget { background: #101924; color: #f3f6fa; font-size: 14px; }
QLabel { background: transparent; }
QLabel#sub {color:#aabdd2; font-size:13px;}
QLabel#subtitle {color:#a4b7cc; font-size:14px;}
QLabel#brand {color:#62e6ce; font-size:20px; font-weight:700;}
QLabel#big {font-size:23px; font-weight:700;}
QLabel#section {color:#67e1cf; font-weight:600; font-size:13px;}
QLabel#stat {color:#ffd483; font-size:17px; font-weight:700;}
QLabel#status {background:#1b2a3a; border-radius:7px; color:#cfdeee; padding:10px 14px;}
QFrame#panel {background:#162332; border-radius:12px; border:1px solid #293a4b;}
QFrame#panel QCheckBox, QFrame#panel QSlider {background:transparent;}
QLineEdit, QComboBox, QSpinBox { background:#0c1520; border:1px solid #344b61; padding:7px; border-radius:6px; min-height:20px;}
QComboBox QAbstractItemView {background:#182737; selection-background-color:#30516b; padding:3px;}
QPushButton {background:#223346; border:1px solid #334961; border-radius:7px; padding:8px 13px; font-weight:600;}
QPushButton:hover {background:#304860;}
QPushButton:pressed {background:#172837;}
QPushButton:checked {background:#23554f; border:1px solid #57dfc8; color:#cdfff6;}
QPushButton#action {background:#61e5cb; color:#092823; border:1px solid #61e5cb;}
QPushButton#action:hover {background:#92f7e0;}
QPushButton#link {color:#8de5d5; background:transparent; border:0; padding:7px;}
QPushButton#link:hover {background:#1c3640;}
QPushButton#danger {color:#ffb5b8;}
QPushButton#step {padding:1px; font-size:16px;}
QPushButton:disabled,QPushButton#action:disabled,QPushButton#danger:disabled {color:#74879c; background:#172637; border-color:#253848;}
QProgressBar {background:#354557; border:0; height:6px; max-height:6px; border-radius:3px;}
QProgressBar::chunk { background:#64d9c9; border-radius:3px; }
QCheckBox {spacing:7px;}
QCheckBox::indicator {width:14px; height:14px; background:#0c1520; border:1px solid #778da3; border-radius:4px;}
QCheckBox::indicator:checked {background:#64e1ce; border:2px solid #298b83;}
QMenu {background:#203346; padding:5px; border:1px solid #3e536a;}
QMenu::item {background:transparent; padding:8px 16px;}
QMenu::item:selected {background:#375574;}
QSpinBox::up-button,QSpinBox::down-button {background:#344b61; width:20px; border-radius:3px;}
QSpinBox::up-button:hover,QSpinBox::down-button:hover {background:#71c9be;}
QSlider::groove:horizontal {height:5px; border-radius:2px; background:#405569;}
QSlider::sub-page:horizontal {background:#62e6ce; border-radius:2px;}
QSlider::handle:horizontal {background:white; width:13px; margin:-4px 0; border-radius:6px;}
QToolTip {color:white; background:#243748; border:1px solid #62e6ce;}
"""


def label(value, name="", wrap=False):
    w = QLabel(value)
    w.setTextFormat(Qt.PlainText)
    w.setObjectName(name)
    w.setWordWrap(wrap)
    return w


def button(value, callback, name=""):
    w = QPushButton(value)
    w.setObjectName(name)
    w.setAutoDefault(False)
    w.setCursor(Qt.PointingHandCursor)
    w.clicked.connect(lambda checked=False: callback())
    return w


def row(*items, spacing=9):
    box = QHBoxLayout()
    box.setSpacing(spacing)
    for item in items:
        if item is None:
            box.addStretch()
        else:
            box.addWidget(item)
    return box


def fit_dialog(dialog, width=1100, height=740):
    screen = dialog.screen().availableGeometry()
    dialog.resize(min(width, int(screen.width() * 0.94)), min(height, int(screen.height() * 0.90)))


def warn(parent, text):
    QMessageBox.warning(parent, "MapHalo", str(text))


def receive(parent, clipboard=True):
    if clipboard:
        img = QApplication.clipboard().image()
    else:
        path, _ = QFileDialog.getOpenFileName(
            parent, "지도 캡처 선택", "", "지도 캡처 (*.png *.jpg *.jpeg *.bmp *.webp)"
        )
        if not path:
            return None
        img = QImage(path)
    if img.isNull() or min(img.width(), img.height()) < 160 or img.width() * img.height() > 40_000_000:
        warn(
            parent,
            "캡처 이미지를 확인하세요. 가로와 세로가 160픽셀 이상이고 전체가 4천만 픽셀 이하여야 합니다.",
        )
        return None
    img = img.convertToFormat(QImage.Format_RGB888)
    return (
        np.frombuffer(img.constBits(), np.uint8)
        .reshape(img.height(), img.bytesPerLine())[:, : img.width() * 3]
        .reshape(img.height(), img.width(), 3)
        .copy()
    )


def paint_pin(p, xy, kind=0, done=False, radius=12):
    p.save()
    p.translate(*xy)
    p.scale(radius / 12, radius / 12)
    p.setRenderHint(QPainter.Antialiasing)
    color = QColor("#d4dfe7" if done else COLORS[kind])
    p.setPen(QPen(QColor(6, 18, 30, 190), 3))
    p.setBrush(QColor("#364554" if done else "#122131"))
    p.drawEllipse(QPointF(0, 0), 11.7, 11.7)
    p.setPen(QPen(color, 1.8))
    p.drawEllipse(QPointF(0, 0), 10.6, 10.6)
    p.setPen(QPen(color, 1.9, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    if done:
        p.drawPolyline(QPolygonF([QPointF(-5, 0), QPointF(-1, 4), QPointF(5, -4)]))
    elif kind == 0:
        p.drawPolygon(QPolygonF([QPointF(0, -7), QPointF(5.3, 0), QPointF(0, 7), QPointF(-5.3, 0)]))
        p.setBrush(color)
        p.drawEllipse(QPointF(0, 0), 1, 1)
    elif kind == 1:
        p.drawRoundedRect(QRectF(-6, -4.5, 12, 9), 1.2, 1.2)
        p.drawLine(-5, -1, 5, -1)
        p.drawLine(0, -1, 0, 1)
    elif kind == 2:
        path = QPainterPath(QPointF(-4, 4))
        path.cubicTo(-6, -4, 1, -4, 5, -6)
        path.cubicTo(6, 2, 2, 5, -4, 4)
        p.drawPath(path)
        p.drawLine(-6, 6, 1, -1)
    else:
        p.setBrush(color)
        p.drawEllipse(QPointF(0, 0), 3.4, 3.4)
    p.restore()


def app_icon():
    pix = QPixmap(64, 64)
    pix.fill(Qt.transparent)
    p = QPainter(pix)
    paint_pin(p, (32, 32), 0, False, 28)
    p.end()
    return QIcon(pix)


class MapView(QWidget):
    clicked = Signal(float, float, bool)
    cropped = Signal(tuple)

    def __init__(self, empty=""):
        super().__init__()
        self.setMinimumSize(210, 155)
        self.empty = empty
        self.img = QImage()
        self.pins, self.anchors = [], []
        self.kind, self.zoom, self.pan = 0, 1.0, QPointF()
        self.drag = self.selection = None
        self.crop_mode = False
        self.outline = False
        self.radius = 12
        self.setCursor(Qt.CrossCursor)

    def sizeHint(self):
        return QSize(580, 345)

    def image(self, rgb):
        if rgb is None:
            self.img = QImage()
        else:
            a = np.ascontiguousarray(rgb)
            h, w = a.shape[:2]
            self.img = QImage(a.data, w, h, 3 * w, QImage.Format_RGB888).copy()
        self.reset()

    def reset(self):
        self.zoom, self.pan = 1.0, QPointF()
        self.drag = self.selection = None
        self.update()

    def transform(self):
        w, h = max(1, self.img.width()), max(1, self.img.height())
        ratio = min(self.width() / w, self.height() / h) * self.zoom
        origin = QPointF((self.width() - w * ratio) / 2, (self.height() - h * ratio) / 2) + self.pan
        return max(0.001, ratio), origin

    def coords(self, point):
        ratio, origin = self.transform()
        pos = (point - origin) / ratio
        return pos.x(), pos.y()

    def paintEvent(self, event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#0a121c"))
        if self.img.isNull():
            p.setPen(QColor("#93adbf"))
            p.drawText(
                self.rect().adjusted(18, 18, -18, -18), Qt.AlignCenter | Qt.TextWordWrap, self.empty
            )
            p.end()
            return
        p.setRenderHints(QPainter.SmoothPixmapTransform | QPainter.Antialiasing)
        ratio, start = self.transform()
        p.drawImage(
            QRectF(start.x(), start.y(), ratio * self.img.width(), ratio * self.img.height()), self.img
        )
        for x, y, found in self.pins:
            pos = start + QPointF(x, y) * ratio
            if self.outline:
                r = self.radius
                for width, color in [(5, "#152339"), (2.5, "#ffcd66")]:
                    p.setPen(QPen(QColor(color), width))
                    p.drawEllipse(pos, r, r)
            else:
                paint_pin(p, (pos.x(), pos.y()), self.kind, found, self.radius)
        for i, (x, y) in enumerate(self.anchors):
            pos = start + QPointF(x, y) * ratio
            p.setBrush(QColor("#0a2433"))
            p.setPen(QPen(QColor("#ffcf6a"), 2))
            p.drawEllipse(pos, 12, 12)
            p.drawText(QRectF(pos.x() - 12, pos.y() - 12, 24, 24), Qt.AlignCenter, str(i + 1))
        if self.selection is not None:
            p.setPen(QPen(QColor("#69f3db"), 2))
            p.setBrush(QColor(15, 45, 60, 32))
            p.drawRect(self.selection)
        p.end()

    def wheelEvent(self, event):
        if self.crop_mode or self.img.isNull():
            return
        pos = event.position()
        x, y = self.coords(pos)
        self.zoom = min(8.0, max(1.0, self.zoom * 1.22 ** (event.angleDelta().y() / 120)))
        ratio, start = self.transform()
        self.pan += pos - start - QPointF(x, y) * ratio
        if self.zoom <= 1:
            self.pan = QPointF()
        self.update()

    def mousePressEvent(self, event):
        if self.img.isNull():
            return
        self.drag = (event.position(), self.pan)
        if self.crop_mode:
            self.selection = None
            self.cropped.emit(())
            self.update()

    def mouseMoveEvent(self, event):
        if self.drag is None:
            return
        if self.crop_mode:
            self.selection = QRectF(self.drag[0], event.position()).normalized()
        elif event.buttons() & Qt.LeftButton and self.zoom > 1:
            self.pan = self.drag[1] + (event.position() - self.drag[0])
        self.update()

    def mouseReleaseEvent(self, event):
        if self.drag is None:
            return
        first = self.drag[0]
        self.drag = None
        if self.crop_mode:
            self.selection = QRectF(first, event.position()).normalized()
            x1, y1 = self.coords(self.selection.topLeft())
            x2, y2 = self.coords(self.selection.bottomRight())
            self.cropped.emit(
                (
                    max(0, round(x1)),
                    max(0, round(y1)),
                    min(self.img.width(), round(x2)),
                    min(self.img.height(), round(y2)),
                )
            )
            self.update()
            return
        if (event.position() - first).manhattanLength() < 5:
            x, y = self.coords(event.position())
            if 0 <= x < self.img.width() and 0 <= y < self.img.height():
                self.clicked.emit(x, y, event.button() == Qt.RightButton)


class CropDialog(QDialog):
    def __init__(self, parent, image):
        super().__init__(parent)
        self.setWindowTitle("지도 영역 선택")
        self.box = (0, 0, image.shape[1], image.shape[0])
        view = MapView()
        view.crop_mode = True
        view.image(image)
        layout = QVBoxLayout(self)
        layout.addWidget(label("지도만 남도록 드래그하세요", "big"))
        layout.addWidget(
            label(
                "브라우저 메뉴, 광고, UID 등은 제외하세요. 이미 잘라 둔 이미지라면 바로 적용하세요.",
                "sub",
                True,
            )
        )
        layout.addWidget(view, 1)
        size = label("", "stat")
        use = button("영역 적용", self.accept, "action")
        layout.addLayout(row(size, None, button("취소", self.reject), use))

        def cropped(box):
            self.box = box
            w = box[2] - box[0] if box else 0
            h = box[3] - box[1] if box else 0
            size.setText(f"{w} × {h}" if min(w, h) >= 160 else "160 × 160 이상 선택")
            use.setEnabled(min(w, h) >= 160)

        view.cropped.connect(cropped)
        cropped(self.box)
        fit_dialog(self)


class Overlay(QWidget):
    def __init__(self):
        super().__init__(
            None,
            Qt.FramelessWindowHint
            | Qt.Tool
            | Qt.WindowStaysOnTopHint
            | Qt.WindowTransparentForInput
            | Qt.WindowDoesNotAcceptFocus,
        )
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.last = None
        self.items, self.kind, self.radius, self.alpha = [], 0, 14, 0.9

    def present(self, box, items, kind, radius, alpha):
        self.items, self.kind, self.radius, self.alpha = items, kind, radius, alpha
        refresh = box != self.last or not self.isVisible()
        self.last = box
        if not self.isVisible():
            self.show()
        if refresh and not desktop.place(int(self.winId()), box):
            self.hide()
            return False
        self.update()
        return True

    def paintEvent(self, event):
        if not self.last:
            return
        p = QPainter(self)
        p.setOpacity(self.alpha)
        p.scale(self.width() / self.last[2], self.height() / self.last[3])
        for _, x, y, done in self.items:
            paint_pin(p, (x, y), self.kind, done, self.radius)
        p.end()
