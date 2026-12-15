"""TM3D Viewer の見た目: 配色テーマ・アイコン・画面の部品。

画面の考え方（3.0）:
  地図を主役にして、操作は「上の細いバー」「左のアイコンの列と引き出しパネル」
  「地図の上に浮かぶ小さなカード（時刻・方位・建物の情報）」に分ける。
"""
from __future__ import annotations

import json
import math
import struct
import weakref
import zlib

from PySide6.QtCore import Property, QPropertyAnimation, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (QBrush, QColor, QFont, QFontDatabase, QFontMetricsF, QIcon, QPainter, QPainterPath, QPalette,
                           QPen, QPixmap, QPolygonF, QRadialGradient)
from PySide6.QtCore import QPointF
from PySide6.QtWidgets import (QAbstractButton, QFrame, QHBoxLayout, QLabel, QMenu, QPushButton, QSizePolicy,
                               QToolButton, QVBoxLayout, QWidget)

# ----------------------------------------------------------------------- 配色
THEMES = {
    "dark": dict(
        label="ダーク", bg="#0d1116", panel="#141920", raised="#1c232c", hover="#26303b", press="#323d4a",
        border="#27303a", text="#e9edf2", sub="#909baa", faint="#566170",
        accent="#4aa3ff", accent_hover="#74b9ff", on_accent="#04121f", accent_soft="rgba(74, 163, 255, 46)",
        card="rgba(17, 22, 29, 238)", card_border="rgba(255, 255, 255, 30)", danger="#ff6b5e"),
    "light": dict(
        label="ライト", bg="#eef1f5", panel="#ffffff", raised="#f0f3f7", hover="#e3e8ef", press="#d3dbe5",
        border="#d5dbe4", text="#17202b", sub="#5c6878", faint="#a0a9b6",
        accent="#1f6feb", accent_hover="#3d85f5", on_accent="#ffffff", accent_soft="rgba(31, 111, 235, 36)",
        card="rgba(255, 255, 255, 244)", card_border="rgba(15, 23, 42, 36)", danger="#d6382c"),
}
T = dict(THEMES["dark"])          # いまの配色（部品は描くたびにここを見る）
ICON_FONT = None                  # Windows のアイコン用フォント（無ければ記号で代用）

GLYPH = {"menu": 0xE700, "search": 0xE721, "layers": 0xE81E, "pin": 0xE840, "sun": 0xE706, "moon": 0xE708,
         "info": 0xE946, "camera": 0xE722, "home": 0xE80F, "add": 0xE710, "remove": 0xE738, "close": 0xE711,
         "folder": 0xE838, "setting": 0xE713, "view": 0xE890, "hide": 0xED1A, "walk": 0xE805, "globe": 0xE774,
         "help": 0xE897, "full": 0xE740, "save": 0xE74E, "delete": 0xE74D, "check": 0xE73E, "down": 0xE70D,
         "right": 0xE76C, "left": 0xE76B, "up": 0xE70E, "city": 0xEC06, "building": 0xE731, "clock": 0xE823,
         "light": 0xE793, "edit": 0xE70F, "contrast": 0xE7A1, "bulb": 0xEA80, "rotate": 0xE7AD,
         "play": 0xE768, "power": 0xE7E8, "mouse": 0xE962, "keyboard": 0xE765, "location": 0xE81D,
         "star": 0xE734}
FALLBACK = {"menu": "≡", "search": "⌕", "layers": "▤", "pin": "⚑", "sun": "☀", "moon": "☾", "info": "i",
            "camera": "◉", "home": "⌂", "add": "+", "remove": "−", "close": "×", "folder": "▣", "setting": "⚙",
            "view": "●", "hide": "○", "walk": "♟", "globe": "◍", "help": "?", "full": "⤢", "save": "▼",
            "delete": "✕", "check": "✓", "down": "▾", "right": "›", "left": "‹", "up": "▴", "city": "▥",
            "building": "▥", "clock": "◷", "light": "◐", "edit": "✎", "contrast": "◐", "bulb": "✦", "rotate": "⟳",
            "play": "▶", "power": "⏻", "mouse": "◔", "keyboard": "⌨", "location": "◎", "star": "☆"}

QSS = """
QWidget#root { background: @bg@; }
QWidget#topbar { background: @bg@; border-bottom: 1px solid @border@; }
QWidget#rail { background: @bg@; border-right: 1px solid @border@; }
QWidget#side { background: @panel@; border-right: 1px solid @border@; }
QWidget#welcome { background: @bg@; }
QFrame#card { background: @card@; border: 1px solid @card_border@; border-radius: 12px; }
QFrame#line { background: @border@; max-height: 1px; min-height: 1px; border: none; }
QLabel { background: transparent; color: @text@; }
QLabel#h0 { font-size: 26px; font-weight: 700; }
QLabel#h1 { font-size: 15px; font-weight: 700; }
QLabel#cap { font-size: 11px; font-weight: 700; color: @sub@; padding: 10px 2px 2px 2px; }
QLabel#sub { color: @sub@; font-size: 12px; }
QLabel#glyph { font-family: "@iconfont@"; font-size: 16px; color: @sub@; }
QLabel#pill { background: @card@; border: 1px solid @card_border@; border-radius: 9px; padding: 4px 10px;
              color: @sub@; font-size: 12px; }
QLabel#attr { background: @card@; border: 1px solid @card_border@; border-radius: 9px; padding: 4px 10px;
              color: @sub@; font-size: 11px; }
QWidget#scrim { background: rgba(4, 8, 12, 150); }
QLabel#hint { background: rgba(10, 14, 19, 190); color: #e9edf2; border: 1px solid rgba(255, 255, 255, 30);
              border-radius: 10px; padding: 6px 14px; font-size: 12px; }
QLabel#toast { background: @accent@; color: @on_accent@; border-radius: 10px; padding: 8px 16px; font-weight: 700; }
QToolButton#icon, QToolButton#railbtn { font-family: "@iconfont@"; background: transparent; border: none;
              border-radius: 8px; color: @sub@; }
QToolButton#icon { font-size: 16px; } QToolButton#railbtn { font-size: 19px; border-radius: 10px; }
QToolButton#icon:hover, QToolButton#railbtn:hover { background: @hover@; color: @text@; }
QToolButton#icon:pressed, QToolButton#railbtn:pressed { background: @press@; }
QToolButton#icon:checked { background: @accent_soft@; color: @accent@; }
QToolButton#railbtn:checked { background: @accent_soft@; color: @accent@; }
QPushButton { background: @raised@; color: @text@; border: 1px solid @border@; border-radius: 8px; padding: 7px 12px; }
QPushButton:hover { background: @hover@; } QPushButton:pressed { background: @press@; }
QPushButton:disabled { color: @faint@; }
QPushButton#primary { background: @accent@; color: @on_accent@; border: none; font-weight: 700; padding: 9px 12px; }
QPushButton#primary:hover { background: @accent_hover@; }
QPushButton#primary:checked { background: @danger@; color: #ffffff; }
QPushButton#title { background: transparent; border: none; font-size: 15px; font-weight: 700; padding: 6px 10px; }
QPushButton#title:hover { background: @hover@; }
QPushButton#link { background: transparent; border: none; color: @accent@; padding: 4px 6px; text-align: left; }
QPushButton#link:hover { color: @accent_hover@; }
QFrame#seg { background: @raised@; border: 1px solid @border@; border-radius: 9px; }
QPushButton#segbtn { background: transparent; border: none; border-radius: 6px; padding: 5px 14px; color: @sub@; }
QPushButton#segbtn:hover { color: @text@; }
QPushButton#segbtn:checked { background: @accent@; color: @on_accent@; font-weight: 700; }
QLineEdit, QPlainTextEdit { background: @raised@; color: @text@; border: 1px solid @border@; border-radius: 8px;
              padding: 6px 10px; selection-background-color: @accent@; selection-color: @on_accent@; }
QLineEdit:focus, QPlainTextEdit:focus { border: 1px solid @accent@; }
QLineEdit#search { border-radius: 17px; padding: 0 12px; }
QListWidget, QTextBrowser { background: transparent; color: @text@; border: none; outline: 0; }
QListWidget::item { padding: 7px 8px; border-radius: 6px; }
QListWidget::item:hover { background: @hover@; } QListWidget::item:selected { background: @raised@; color: @text@; }
QAbstractItemView#popup { background: @panel@; color: @text@; border: 1px solid @border@; padding: 4px; outline: 0;
              selection-background-color: @hover@; selection-color: @text@; }
QMenu { background: @panel@; color: @text@; border: 1px solid @border@; border-radius: 10px; padding: 6px; }
QMenu::item { padding: 7px 28px 7px 14px; border-radius: 6px; } QMenu::item:selected { background: @hover@; }
QMenu::item:disabled { color: @faint@; }
QMenu::separator { height: 1px; background: @border@; margin: 5px 8px; }
QSlider::groove:horizontal { height: 4px; background: @press@; border-radius: 2px; }
QSlider::sub-page:horizontal { background: @accent@; border-radius: 2px; }
QSlider::handle:horizontal { background: @text@; width: 14px; height: 14px; margin: -5px 0; border-radius: 7px; }
QSlider::handle:horizontal:disabled { background: @faint@; } QSlider::sub-page:horizontal:disabled { background: @faint@; }
QScrollArea { border: none; background: transparent; }
QScrollArea > QWidget > QWidget { background: transparent; }
QScrollBar:vertical { background: transparent; width: 10px; margin: 2px; }
QScrollBar::handle:vertical { background: @press@; border-radius: 3px; min-height: 30px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical { background: transparent; }
QToolTip { background: @panel@; color: @text@; border: 1px solid @border@; padding: 4px 8px; }
QDialog, QMessageBox { background: @panel@; }
QProgressBar { background: @press@; border: none; border-radius: 2px; max-height: 4px; }
QProgressBar::chunk { background: @accent@; border-radius: 2px; }
"""


def init(app):
    """起動時に 1 回: アイコン用フォントを探す"""
    global ICON_FONT
    fams = set(QFontDatabase.families())
    ICON_FONT = next((f for f in ("Segoe Fluent Icons", "Segoe MDL2 Assets") if f in fams), None)
    app.setStyle("Fusion")
    f = app.font()
    f.setFamilies(["Yu Gothic UI", "Meiryo UI", "Segoe UI"])
    f.setPixelSize(13)
    app.setFont(f)


def apply(app, name):
    """配色を切り替える"""
    T.clear()
    T.update(THEMES.get(name) or THEMES["dark"])
    T["name"] = name if name in THEMES else "dark"
    s = QSS.replace("@iconfont@", ICON_FONT or "Segoe UI Symbol")
    for k, v in T.items():
        s = s.replace("@" + k + "@", v)
    pal = QPalette()
    for role, key in ((QPalette.Window, "panel"), (QPalette.Base, "raised"), (QPalette.AlternateBase, "panel"),
                      (QPalette.Button, "raised"), (QPalette.WindowText, "text"), (QPalette.Text, "text"),
                      (QPalette.ButtonText, "text"), (QPalette.ToolTipBase, "panel"), (QPalette.ToolTipText, "text"),
                      (QPalette.Highlight, "accent"), (QPalette.HighlightedText, "on_accent"), (QPalette.Link, "accent"),
                      (QPalette.PlaceholderText, "faint")):
        pal.setColor(role, QColor(T[key]))
    pal.setColor(QPalette.Disabled, QPalette.Text, QColor(T["faint"]))
    pal.setColor(QPalette.Disabled, QPalette.ButtonText, QColor(T["faint"]))
    pal.setColor(QPalette.Disabled, QPalette.WindowText, QColor(T["faint"]))
    app.setPalette(pal)
    app.setStyleSheet(s)
    refresh_icons()


def titlebar(win, dark):
    """Windows のタイトルバーの色を配色に合わせる（できなければ何もしない）"""
    try:
        import ctypes
        v = ctypes.c_int(1 if dark else 0)
        ctypes.windll.dwmapi.DwmSetWindowAttribute(int(win.winId()), 20, ctypes.byref(v), ctypes.sizeof(v))
    except Exception:  # noqa: BLE001
        pass


def color(key, alpha=None):
    v = T[key]
    if v.startswith("rgba"):
        c = QColor(*(int(x) for x in v[5:-1].split(",")))
    else:
        c = QColor(v)
    if alpha is not None:
        c.setAlpha(alpha)
    return c


def g(name):
    return chr(GLYPH[name]) if ICON_FONT else FALLBACK.get(name, "•")


def icon_font(px):
    f = QFont(ICON_FONT or "Segoe UI Symbol")
    f.setPixelSize(int(px))
    return f


def make_icon(name, col, px=16):
    pm = QPixmap(px * 2, px * 2)
    pm.setDevicePixelRatio(2.0)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.TextAntialiasing)
    p.setFont(icon_font(px))
    p.setPen(QColor(col))
    p.drawText(QRectF(0, 0, px, px), Qt.AlignCenter, g(name))
    p.end()
    return QIcon(pm)


_icons = []


def set_icon(target, name, key="text", px=16):
    """ボタンやメニュー項目にアイコンを付ける（配色を変えたら色も付け直す）"""
    _icons.append((weakref.ref(target), name, key, px))
    target.setIcon(make_icon(name, T[key], px))


def refresh_icons():
    alive = []
    for ref, name, key, px in _icons:
        t = ref()
        if t is None:
            continue
        try:
            t.setIcon(make_icon(name, T[key], px))
        except RuntimeError:        # Qt 側で先に消えている
            continue
        alive.append((ref, name, key, px))
    _icons[:] = alive


def peek_meta(path):
    """地図ファイルの先頭にある情報（名前・説明）だけを読む。全体は読まない"""
    try:
        with open(path, "rb") as f:
            if f.read(64)[:4] != b"TM3D":
                return {}
            typ, flags, length = struct.unpack("<4sIQ", f.read(16))
            if typ != b"META" or length > (8 << 20):
                return {}
            data = f.read(length)
        return json.loads(zlib.decompress(data) if flags & 1 else data)
    except Exception:  # noqa: BLE001
        return {}


# ----------------------------------------------------------------------- 部品
def menu(parent, title=None):
    m = QMenu(parent)
    if title:
        m.setTitle(title)
    m.setWindowFlags(m.windowFlags() | Qt.FramelessWindowHint | Qt.NoDropShadowWindowHint)
    m.setAttribute(Qt.WA_TranslucentBackground)
    return m


def caption(text):
    lb = QLabel(text)
    lb.setObjectName("cap")
    return lb


def sub(text, wrap=True):
    lb = QLabel(text)
    lb.setObjectName("sub")
    lb.setWordWrap(wrap)
    return lb


def line():
    f = QFrame()
    f.setObjectName("line")
    f.setFixedHeight(1)
    return f


class IconButton(QToolButton):
    def __init__(self, glyph, tip="", size=34, checkable=False, name="icon", parent=None):
        super().__init__(parent)
        self.setObjectName(name)
        self.set_glyph(glyph)
        self.setToolTip(tip)
        self.setFixedSize(size, size)
        self.setCheckable(checkable)
        self.setFocusPolicy(Qt.NoFocus)
        self.setCursor(Qt.PointingHandCursor)

    def set_glyph(self, glyph):
        self.setText(g(glyph))


class Card(QFrame):
    """地図の上に浮かべる枠"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("card")
        self.setAttribute(Qt.WA_StyledBackground, True)


class Segmented(QFrame):
    changed = Signal(str)

    def __init__(self, items, parent=None):
        super().__init__(parent)
        self.setObjectName("seg")
        self.setAttribute(Qt.WA_StyledBackground, True)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(3, 3, 3, 3)
        lay.setSpacing(2)
        self.btns = {}
        for key, text in items:
            b = QPushButton(text)
            b.setObjectName("segbtn")
            b.setCheckable(True)
            b.setFocusPolicy(Qt.NoFocus)
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda _=False, k=key: self.select(k, True))
            lay.addWidget(b)
            self.btns[key] = b
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)

    def select(self, key, emit=False):
        for k, b in self.btns.items():
            b.setChecked(k == key)
        if emit:
            self.changed.emit(key)


class Switch(QAbstractButton):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setCheckable(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.NoFocus)
        self._t = 0.0
        self._anim = QPropertyAnimation(self, b"knob", self)
        self._anim.setDuration(130)
        self.toggled.connect(self._go)

    def sizeHint(self):
        return QSize(40, 22)

    def _go(self, on):
        self._anim.stop()
        self._anim.setStartValue(self._t)
        self._anim.setEndValue(1.0 if on else 0.0)
        self._anim.start()

    def _get(self):
        return self._t

    def _set(self, v):
        self._t = float(v)
        self.update()

    knob = Property(float, _get, _set)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        if not self.isEnabled():
            p.setOpacity(0.45)
        a, b, t = color("press"), color("accent"), self._t
        c = QColor(round(a.red() + (b.red() - a.red()) * t), round(a.green() + (b.green() - a.green()) * t),
                   round(a.blue() + (b.blue() - a.blue()) * t))
        p.setPen(Qt.NoPen)
        p.setBrush(c)
        p.drawRoundedRect(QRectF(1, 1, 38, 20), 10, 10)
        p.setBrush(QColor(255, 255, 255))
        p.drawEllipse(QRectF(4 + t * 18, 4, 14, 14))
        p.end()


class SwitchRow(QWidget):
    """説明つきのスイッチ。行のどこを押しても切り替わる"""
    toggled = Signal(bool)

    def __init__(self, text, hint="", checked=False, parent=None):
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(2, 5, 2, 5)
        col = QVBoxLayout()
        col.setSpacing(1)
        col.addWidget(QLabel(text))
        if hint:
            col.addWidget(sub(hint))
        lay.addLayout(col, 1)
        self.sw = Switch()
        self.sw.setChecked(checked)
        self.sw._t = 1.0 if checked else 0.0
        lay.addWidget(self.sw, 0, Qt.AlignVCenter)
        self.sw.toggled.connect(self.toggled)
        self.setCursor(Qt.PointingHandCursor)

    def isChecked(self):
        return self.sw.isChecked()

    def setChecked(self, on):
        self.sw.setChecked(bool(on))

    def toggle(self):
        self.sw.toggle()

    def mouseReleaseEvent(self, e):
        if self.isEnabled() and self.rect().contains(e.position().toPoint()):
            self.sw.toggle()


class LayerRow(QAbstractButton):
    """レイヤーの表示・非表示（目のアイコン ＋ 名前 ＋ 面の数）"""

    def __init__(self, text, count="", checked=True, parent=None):
        super().__init__(parent)
        self.setText(text)
        self.count = count
        self.setCheckable(True)
        self.setChecked(checked)
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.NoFocus)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setAttribute(Qt.WA_Hover, True)

    def sizeHint(self):
        return QSize(240, 34)

    def set_count(self, count):
        self.count = count
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.TextAntialiasing)
        w, h, on = self.width(), self.height(), self.isChecked()
        if self.underMouse():
            p.setPen(Qt.NoPen)
            p.setBrush(color("hover"))
            p.drawRoundedRect(QRectF(0, 1, w, h - 2), 7, 7)
        p.setFont(icon_font(16))
        p.setPen(color("accent" if on else "faint"))
        p.drawText(QRectF(8, 0, 22, h), Qt.AlignCenter, g("view" if on else "hide"))
        f2 = QFont(self.font())
        f2.setPixelSize(11)
        cw = QFontMetricsF(f2).horizontalAdvance(self.count) if self.count else 0
        p.setFont(self.font())
        p.setPen(color("text" if on else "faint"))
        fm = QFontMetricsF(self.font())
        p.drawText(QRectF(38, 0, w - 38 - cw - 18, h), Qt.AlignVCenter | Qt.AlignLeft,
                   fm.elidedText(self.text(), Qt.ElideRight, w - 38 - cw - 18))
        if self.count:
            p.setFont(f2)
            p.setPen(color("sub" if on else "faint"))
            p.drawText(QRectF(w - cw - 10, 0, cw, h), Qt.AlignVCenter | Qt.AlignRight, self.count)
        p.end()


class Compass(QAbstractButton):
    """方位。押すと北が上になる"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.yaw = 0.0
        self.setFixedSize(36, 36)
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.NoFocus)
        self.setToolTip("方位（押すと北を上にします）")
        self.setAttribute(Qt.WA_Hover, True)

    def set_yaw(self, yaw):
        if abs(yaw - self.yaw) > 1e-3:
            self.yaw = yaw
            self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        if self.underMouse():
            p.setPen(Qt.NoPen)
            p.setBrush(color("hover"))
            p.drawRoundedRect(QRectF(0, 0, self.width(), self.height()), 8, 8)
        p.translate(self.width() / 2, self.height() / 2)
        p.rotate(math.degrees(self.yaw))
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(255, 91, 74))
        p.drawPolygon(QPolygonF([QPointF(0, -13), QPointF(5, 0), QPointF(-5, 0)]))
        p.setBrush(color("sub"))
        p.drawPolygon(QPolygonF([QPointF(0, 13), QPointF(5, 0), QPointF(-5, 0)]))
        p.setBrush(color("panel"))
        p.drawEllipse(QPointF(0, 0), 1.8, 1.8)
        p.end()


class MapCard(QAbstractButton):
    """はじめの画面に並べる地図の札"""

    def __init__(self, title, desc, note="", glyph="city", parent=None):
        super().__init__(parent)
        self.title, self.desc, self.note, self.glyph = title, desc, note, glyph
        self.setFixedHeight(88)
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.NoFocus)
        self.setAttribute(Qt.WA_Hover, True)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.TextAntialiasing)
        w, h = self.width(), self.height()
        hov = self.underMouse()
        p.setPen(QPen(color("accent") if hov else color("border"), 1))
        p.setBrush(color("hover" if hov else "panel"))
        p.drawRoundedRect(QRectF(0.5, 0.5, w - 1, h - 1), 12, 12)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(T["accent"]))
        p.setOpacity(0.16)
        p.drawRoundedRect(QRectF(16, 18, 52, 52), 12, 12)
        p.setOpacity(1.0)
        p.setFont(icon_font(26))
        p.setPen(color("accent"))
        p.drawText(QRectF(16, 18, 52, 52), Qt.AlignCenter, g(self.glyph))
        ft = QFont(self.font())
        ft.setPixelSize(15)
        ft.setBold(True)
        fs = QFont(self.font())
        fs.setPixelSize(12)
        nw = QFontMetricsF(fs).horizontalAdvance(self.note) if self.note else 0
        x0, x1 = 84, w - 40
        p.setFont(ft)
        p.setPen(color("text"))
        p.drawText(QRectF(x0, 14, x1 - x0 - nw - 12, 24), Qt.AlignVCenter | Qt.AlignLeft,
                   QFontMetricsF(ft).elidedText(self.title, Qt.ElideRight, x1 - x0 - nw - 12))
        p.setFont(fs)
        p.setPen(color("sub"))
        if self.note:
            p.drawText(QRectF(x1 - nw, 14, nw, 24), Qt.AlignVCenter | Qt.AlignRight, self.note)
        fm = QFontMetricsF(fs)
        words, lines, cur = self.desc, [], ""
        for ch in words:                       # 日本語は文字ごとに折り返す（2 行まで）
            if fm.horizontalAdvance(cur + ch) > x1 - x0:
                lines.append(cur)
                cur = ch
                if len(lines) == 2:
                    break
            else:
                cur += ch
        if len(lines) < 2:
            lines.append(cur)
        elif cur:
            lines[1] = fm.elidedText(lines[1] + "…", Qt.ElideRight, x1 - x0)
        for i, ln in enumerate(lines[:2]):
            p.drawText(QRectF(x0, 40 + i * 18, x1 - x0, 18), Qt.AlignVCenter | Qt.AlignLeft, ln)
        p.setFont(icon_font(14))
        p.setPen(color("accent" if hov else "faint"))
        p.drawText(QRectF(w - 34, 0, 20, h), Qt.AlignCenter, g("right"))
        p.end()


class MenuItem(QAbstractButton):
    """メニューの 1 行（アイコン ＋ 名前 ＋ キーの案内）"""

    def __init__(self, glyph, text, key="", primary=False, parent=None):
        super().__init__(parent)
        self.glyph, self.key, self.primary = glyph, key, primary
        self.setText(text)
        self.setFixedHeight(38)
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.NoFocus)
        self.setAttribute(Qt.WA_Hover, True)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def sizeHint(self):
        return QSize(300, 38)

    def set_text(self, text):
        if text != self.text():
            self.setText(text)
            self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.TextAntialiasing)
        w, h = self.width(), self.height()
        hov, down = self.underMouse(), self.isDown()
        p.setPen(Qt.NoPen)
        if self.primary:
            p.setBrush(color("accent_hover" if hov else "accent"))
            p.drawRoundedRect(QRectF(0, 0, w, h), 9, 9)
            fg, ic, kc = color("on_accent"), color("on_accent"), color("on_accent", 170)
        else:
            if hov or down:
                p.setBrush(color("press" if down else "hover"))
                p.drawRoundedRect(QRectF(0, 0, w, h), 9, 9)
            fg, ic, kc = color("text"), color("sub"), color("faint")
        p.setFont(icon_font(16))
        p.setPen(ic)
        p.drawText(QRectF(10, 0, 24, h), Qt.AlignCenter, g(self.glyph))
        fk = QFont(self.font())
        fk.setPixelSize(11)
        kw = QFontMetricsF(fk).horizontalAdvance(self.key) if self.key else 0
        f = QFont(self.font())
        f.setBold(self.primary)
        p.setFont(f)
        p.setPen(fg)
        p.drawText(QRectF(44, 0, w - 44 - kw - 22, h), Qt.AlignVCenter | Qt.AlignLeft, self.text())
        if self.key:
            p.setFont(fk)
            p.setPen(kc)
            p.drawText(QRectF(w - kw - 12, 0, kw, h), Qt.AlignVCenter | Qt.AlignRight, self.key)
        p.end()


class MiniMap(QWidget):
    """右上のミニマップ。真上から描いた画像（北が上）から、いまいる場所のまわりを切り出して見せる。

    座標は描画と同じ（x: 東、z: 南）。yaw は視点の向き（0 で北向き、左へ回ると増える）。"""
    jump = Signal(float, float)        # 押した場所へ移動する
    SIZE = 208                         # 地図の部分（正方形）の 1 辺
    COVER = 1.75                       # 描いてもらう半径 ÷ 表示する半径（回転と移動のゆとり）

    def __init__(self, parent=None):
        super().__init__(parent)
        self.img, self.icx, self.icz, self.irad = None, 0.0, 0.0, 1.0
        self.wx = self.wz = self.yaw = 0.0   # いまいる場所と向き
        self.R = 130.0
        self.walk = False
        self.north_up = False
        self.pins = []                 # [(x, z, (r, g, b))]
        self.place = ""
        self.dim = 0.0
        self.setFixedSize(self.SIZE, self.SIZE + 30)
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip("ミニマップ（M キーで表示・非表示）\n押した場所へ移動します")

    # ---- 中身の更新
    def clear(self):
        self.img, self.pins, self.place = None, [], ""
        self.update()

    def set_image(self, img, cx, cz, rad):
        self.img, self.icx, self.icz, self.irad = img, cx, cz, rad
        self.update()

    def set_view(self, x, z, yaw, radius, walk):
        s = (self.SIZE / 2) / max(radius, 1.0)
        if (abs(x - self.wx) * s > 0.2 or abs(z - self.wz) * s > 0.2 or abs(yaw - self.yaw) > 0.002
                or abs(radius / self.R - 1) > 0.004 or walk != self.walk):
            self.wx, self.wz, self.yaw, self.R, self.walk = x, z, yaw, radius, walk
            self.update()

    def set_place(self, text):
        if text != self.place:
            self.place = text
            self.update()

    def set_dim(self, k):
        if abs(k - self.dim) > 0.02:
            self.dim = k
            self.update()

    def set_north_up(self, on):
        self.north_up = bool(on)
        self.update()

    def needs_render(self):
        """いまの画像では足りない（端が切れる・粗い）なら True"""
        if self.img is None:
            return True
        off = math.hypot(self.wx - self.icx, self.wz - self.icz)
        return 1.4143 * self.R + off > self.irad or self.irad > 2.4 * self.R

    # ---- 座標
    def _angle(self):
        return 0.0 if self.north_up else self.yaw

    def to_widget(self, wx, wz):
        s, a = (self.SIZE / 2) / self.R, self._angle()
        dx, dz = (wx - self.wx) * s, (wz - self.wz) * s
        return (self.SIZE / 2 + dx * math.cos(a) - dz * math.sin(a), self.SIZE / 2 + dx * math.sin(a) + dz * math.cos(a))

    def to_world(self, mx, my):
        s, a = (self.SIZE / 2) / self.R, self._angle()
        dx, dy = mx - self.SIZE / 2, my - self.SIZE / 2
        return (self.wx + (dx * math.cos(a) + dy * math.sin(a)) / s, self.wz + (-dx * math.sin(a) + dy * math.cos(a)) / s)

    def mouseReleaseEvent(self, e):
        pos = e.position()
        if e.button() == Qt.LeftButton and 0 <= pos.x() <= self.SIZE and 0 <= pos.y() <= self.SIZE:
            self.jump.emit(*self.to_world(pos.x(), pos.y()))

    def scale_text(self):
        d = self.R * 2
        return f"幅 {d / 1000:.1f} km" if d >= 1000 else f"幅 {round(d / 10) * 10:.0f} m"

    # ---- 描画
    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.TextAntialiasing)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        S, w, h = self.SIZE, self.width(), self.height()
        card = QPainterPath()
        card.addRoundedRect(QRectF(0.5, 0.5, w - 1, h - 1), 12, 12)
        p.setClipPath(card)
        p.fillRect(QRectF(0, 0, w, h), color("panel"))
        # 地図
        p.save()
        p.setClipRect(QRectF(0, 0, S, S), Qt.IntersectClip)
        p.fillRect(QRectF(0, 0, S, S), QColor(92, 102, 110))
        a = self._angle()
        s = (S / 2) / self.R
        if self.img is not None:
            p.save()
            p.translate(S / 2, S / 2)
            p.rotate(math.degrees(a))
            p.scale(s, s)
            p.drawImage(QRectF(self.icx - self.irad - self.wx, self.icz - self.irad - self.wz, 2 * self.irad, 2 * self.irad),
                        self.img)
            p.restore()
        if self.dim > 0.02:
            p.fillRect(QRectF(0, 0, S, S), QColor(6, 10, 22, int(95 * self.dim)))
        # ピン（範囲の外にあるものは端に寄せて、方向が分かるようにする）
        for wx, wz, col in self.pins:
            x, y = self.to_widget(wx, wz)
            inside = 9 <= x <= S - 9 and 9 <= y <= S - 9
            x, y = min(max(x, 9), S - 9), min(max(y, 9), S - 9)
            p.setPen(QPen(QColor(255, 255, 255), 1.6))
            p.setBrush(QColor(*col))
            p.drawEllipse(QPointF(x, y), 5.0 if inside else 3.6, 5.0 if inside else 3.6)
        # 視界と現在地
        p.save()
        p.translate(S / 2, S / 2)
        p.rotate(math.degrees(a - self.yaw))             # 向いている方向が上になるように回す
        half, rad = (38, 50) if self.walk else (26, 60)
        grad = QRadialGradient(QPointF(0, 0), rad)
        acc = QColor(T["accent"])
        grad.setColorAt(0.0, QColor(acc.red(), acc.green(), acc.blue(), 150))
        grad.setColorAt(1.0, QColor(acc.red(), acc.green(), acc.blue(), 0))
        p.setPen(Qt.NoPen)
        p.setBrush(QBrush(grad))
        p.drawPie(QRectF(-rad, -rad, 2 * rad, 2 * rad), (90 - half) * 16, 2 * half * 16)
        p.setPen(QPen(QColor(255, 255, 255), 1.8))
        p.setBrush(acc)
        p.drawPolygon(QPolygonF([QPointF(0, -10), QPointF(7, 7.5), QPointF(0, 4), QPointF(-7, 7.5)]))
        p.restore()
        # 北の印
        nx, ny = S / 2 + math.sin(a) * (S / 2 - 15), S / 2 - math.cos(a) * (S / 2 - 15)
        p.setPen(QPen(QColor(255, 255, 255, 60), 1))
        p.setBrush(QColor(13, 17, 22, 215))
        p.drawEllipse(QPointF(nx, ny), 9.5, 9.5)
        fn = QFont(self.font())
        fn.setPixelSize(11)
        fn.setBold(True)
        p.setFont(fn)
        p.setPen(QColor(255, 110, 94))
        p.drawText(QRectF(nx - 10, ny - 10, 20, 20), Qt.AlignCenter, "N")
        p.restore()
        # 下の帯: いまいる場所の名前と、表示している幅
        p.setPen(QPen(color("border"), 1))
        p.drawLine(QPointF(0, S + 0.5), QPointF(w, S + 0.5))
        fs = QFont(self.font())
        fs.setPixelSize(11)
        fm = QFontMetricsF(fs)
        sc = self.scale_text()
        sw = fm.horizontalAdvance(sc)
        p.setFont(icon_font(12))
        p.setPen(color("accent"))
        p.drawText(QRectF(8, S + 1, 16, 29), Qt.AlignCenter, g("location"))
        p.setFont(fs)
        p.setPen(color("text"))
        p.drawText(QRectF(27, S + 1, w - 27 - sw - 18, 29), Qt.AlignVCenter | Qt.AlignLeft,
                   fm.elidedText(self.place or "現在地", Qt.ElideRight, w - 27 - sw - 18))
        p.setPen(color("faint"))
        p.drawText(QRectF(w - sw - 10, S + 1, sw, 29), Qt.AlignVCenter | Qt.AlignRight, sc)
        p.setClipping(False)
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(color("card_border"), 1))
        p.drawRoundedRect(QRectF(0.5, 0.5, w - 1, h - 1), 12, 12)
        p.end()
