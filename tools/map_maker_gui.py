"""TM3D 地図作成（画面）。地図の上で範囲を選び、tools/make_map.py などで .tm3d を作る。

    python tools/map_maker_gui.py [regions/<地域>.json]

1. 地名で探すか、地図を動かして作りたい場所を出す
2. 左ドラッグで範囲を囲む（角をつかむと大きさを、内側をつかむと位置を変えられる）
3. 名前を付けて「地図を作る」。PLATEAU の建物データは、範囲の市区町村から自動で探す

背景の地図は国土地理院の地理院タイル（標準地図）。
"""
from __future__ import annotations

import json
import shutil
import math
import os
import re
import sys
import time
import traceback
import urllib.parse
import urllib.request

from PySide6.QtCore import (QPointF, QProcess, QProcessEnvironment, QRectF, QSettings, Qt, QThread, QTimer, QUrl,
                            Signal)
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPixmap
from PySide6.QtNetwork import QNetworkAccessManager, QNetworkDiskCache, QNetworkReply, QNetworkRequest
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
                               QGridLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPlainTextEdit,
                               QProgressBar, QPushButton, QScrollArea, QSplitter, QVBoxLayout, QWidget)

FROZEN = getattr(sys, "frozen", False)          # インストーラーで入れた EXE として動いている
SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = getattr(sys, "_MEIPASS", SRC)
APP_NAME = "TM3D 地図作成"
APP_VERSION = "1.1.0"


def work_dir():
    """地図・地域定義・取得したデータを置くフォルダー。ソースから動かすときはプロジェクトのフォルダー"""
    if os.environ.get("TM3D_WORK"):
        return os.environ["TM3D_WORK"]
    if not FROZEN:
        return SRC
    docs = os.path.join(os.path.expanduser("~"), "Documents")
    try:
        import ctypes
        from ctypes import wintypes
        buf = ctypes.create_unicode_buffer(wintypes.MAX_PATH)
        if ctypes.windll.shell32.SHGetFolderPathW(None, 5, None, 0, buf) == 0:     # CSIDL_PERSONAL
            docs = buf.value
    except Exception:  # noqa: BLE001
        pass
    return os.path.join(docs, APP_NAME)


ROOT = work_dir()
os.environ["TM3D_WORK"] = ROOT                   # make_map.py・bake_views.py もこのフォルダーに書く
CACHE = os.path.join(ROOT, "data", "cache")
sys.path.insert(0, os.path.join(SRC, "native"))
sys.path.insert(0, os.path.join(SRC, "tools"))
import tm3d_library as lib  # noqa: E402  ビューアと共通の「自分の地図」フォルダー
try:
    import ui  # 専用ビューアと同じ配色
except Exception:  # noqa: BLE001
    ui = None

UA = "TM3D-MapMaker/1.0"
GSI_STD = "https://cyberjapandata.gsi.go.jp/xyz/std/{z}/{x}/{y}.png"
GSI_PHOTO = "https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto/{z}/{x}/{y}.jpg"
GSI_SEARCH = "https://msearch.gsi.go.jp/address-search/AddressSearch?q={q}"
GSI_REVERSE = "https://mreversegeocoder.gsi.go.jp/reverse-geocoder/LonLatToAddress?lat={lat}&lon={lon}"
PLATEAU_CATALOG = "https://api.plateau.reearth.io/datacatalog/plateau-datasets"
TILE = 256
WARN_KM = 2.0      # これより広いと時間がかかる
MAX_KM = 6.0       # これより広い範囲は作らない


# ------------------------------------------------------------------ 座標（Web メルカトル）
def to_px(lon, lat, z):
    n = TILE * 2 ** z
    s = math.sin(math.radians(max(-85.0, min(85.0, lat))))
    return (lon + 180.0) / 360.0 * n, (0.5 - math.log((1 + s) / (1 - s)) / (4 * math.pi)) * n


def to_ll(x, y, z):
    n = TILE * 2 ** z
    lon = x / n * 360.0 - 180.0
    lat = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n))))
    return lon, lat


def size_m(b):
    lon0, lat0, lon1, lat1 = b
    kx = math.cos(math.radians((lat0 + lat1) / 2)) * 111320.0
    return (lon1 - lon0) * kx, (lat1 - lat0) * 110540.0


def apply_sapporo_extent(reg, base):
    """札幌市街の専用モデルは範囲の中央でなく、駅の位置が座標原点。"""
    if not (base.get("sapporo_detail") or base.get("sapporo_streets")):
        return
    if reg["osm_bbox"] == [round(x, 6) for x in base["osm_bbox"]]:
        for key in ("origin", "aerial_outer_radius_m"):
            if key in base:
                reg[key] = base[key]
        return
    # 別範囲を切り出した場合、固定位置の建物・線路を範囲外や別都市に描かない。
    reg.pop("sapporo_detail", None)
    reg.pop("sapporo_streets", None)
    if reg.get("landmarks"):
        reg["landmarks"] = [name for name in reg["landmarks"]
                            if name not in ("sapporo_station", "sapporo_heritage")]


def viewer_exe(settings=None):
    """インストールした TM3D Viewer の EXE（ソースから動かすときも、入っていればそれを使う）"""
    if settings is not None:
        p = str(settings.value("viewer_exe", "") or "")
        if p and os.path.isfile(p):
            return p
    return lib.find_viewer()


def migrate_old_maps():
    """1.0.0 は「ドキュメント\\TM3D 地図作成\\maps」に保存していた。共通の地図フォルダーへ移す"""
    if not FROZEN:
        return
    old = os.path.join(ROOT, "maps")
    if not os.path.isdir(old):
        return
    dst = lib.library_dir()
    for f in os.listdir(old):
        if f.lower().endswith(".tm3d") and not os.path.exists(os.path.join(dst, f)):
            try:
                shutil.move(os.path.join(old, f), os.path.join(dst, f))
            except OSError:
                pass
    try:
        os.rmdir(old)
    except OSError:
        pass


def std_streams():
    """画面のない EXE（--windowed）では sys.stdout がない。親（画面）につながった標準出力を開き直す"""
    for num, name in ((-11, "stdout"), (-12, "stderr")):
        stream = getattr(sys, name)
        if stream is not None:
            stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
            continue
        try:
            import ctypes
            import msvcrt
            handle = ctypes.windll.kernel32.GetStdHandle(num)
            if handle in (0, -1, None):
                raise OSError
            fd = msvcrt.open_osfhandle(handle, 0)
            setattr(sys, name, open(fd, "w", encoding="utf-8", errors="replace", buffering=1))
        except Exception:  # noqa: BLE001
            setattr(sys, name, open(os.devnull, "w", encoding="utf-8"))


def run_tool(mod, args):
    """インストール版で、地図作成の各処理を別のプロセスとして動かす（python tools/<mod>.py と同じ）"""
    std_streams()
    os.chdir(ROOT)
    sys.argv = [mod + ".py"] + args
    if mod == "make_map":
        import make_map
        make_map.build(args[0])
    elif mod == "bake_surface":
        import bake_surface
        bake_surface.main()
    elif mod == "bake_views":
        import bake_views
        bake_views.main()
    else:
        raise SystemExit(f"知らない処理です: {mod}")


def http_json(url, timeout=30):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


# ------------------------------------------------------------------ 地図の画面
class MapView(QWidget):
    """地理院タイルを並べて表示し、範囲（経緯度の四角）を選ぶ"""
    rectChanged = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(480, 400)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.z = 15
        self.lon, self.lat = 139.7671, 35.6812   # 東京駅
        self.sel = None                          # (lon0, lat0, lon1, lat1)
        self.layer = "std"
        self.tiles = {}
        self.pending = set()
        self.drag = None
        self.net = QNetworkAccessManager(self)
        cache = QNetworkDiskCache(self)
        cache.setCacheDirectory(os.path.join(CACHE, "gui_tiles"))
        cache.setMaximumCacheSize(400 * 1024 * 1024)
        self.net.setCache(cache)
        self.net.finished.connect(self._loaded)

    # --- 座標の変換
    def center_px(self):
        return to_px(self.lon, self.lat, self.z)

    def ll_to_screen(self, lon, lat):
        cx, cy = self.center_px()
        x, y = to_px(lon, lat, self.z)
        return QPointF(x - cx + self.width() / 2, y - cy + self.height() / 2)

    def screen_to_ll(self, p):
        cx, cy = self.center_px()
        return to_ll(p.x() - self.width() / 2 + cx, p.y() - self.height() / 2 + cy, self.z)

    def sel_rect(self):
        if not self.sel:
            return None
        a = self.ll_to_screen(self.sel[0], self.sel[3])
        b = self.ll_to_screen(self.sel[2], self.sel[1])
        return QRectF(a, b).normalized()

    # --- 外から使う
    def go(self, lon, lat, z=None):
        self.lon, self.lat = lon, lat
        if z is not None:
            self.z = max(5, min(18, z))
        self.update()

    def set_sel(self, b, fit=True):
        self.sel = tuple(b) if b else None
        if b and fit:
            w, h = size_m(b)
            span = max(w, h, 200) * 1.6
            mpp = span / max(200, min(self.width(), self.height()))
            z = math.log2(156543.0 * math.cos(math.radians(self.lat)) / mpp)
            self.go((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, int(z))
        self.update()
        self.rectChanged.emit(self.sel)

    def set_layer(self, name):
        self.layer = name
        self.tiles.clear()
        self.update()

    # --- タイル
    def _url(self, z, x, y):
        return (GSI_PHOTO if self.layer == "photo" else GSI_STD).format(z=z, x=x, y=y)

    def _tile(self, z, x, y):
        key = (self.layer, z, x, y)
        if key in self.tiles:
            return self.tiles[key]
        if key not in self.pending:
            self.pending.add(key)
            req = QNetworkRequest(QUrl(self._url(z, x, y)))
            req.setRawHeader(b"User-Agent", UA.encode())
            req.setAttribute(QNetworkRequest.CacheLoadControlAttribute, QNetworkRequest.PreferCache)
            req.setAttribute(QNetworkRequest.User, key)
            self.net.get(req)
        return None

    def _loaded(self, reply):
        key = reply.request().attribute(QNetworkRequest.User)
        self.pending.discard(key)
        pm = QPixmap()
        if reply.error() == QNetworkReply.NoError:
            pm.loadFromData(reply.readAll())
        self.tiles[key] = pm if not pm.isNull() else False
        if len(self.tiles) > 600:          # 古いタイルを捨てる
            for k in list(self.tiles)[:200]:
                del self.tiles[k]
        reply.deleteLater()
        self.update()

    # --- 描画
    def paintEvent(self, _):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#d8d8d8"))
        cx, cy = self.center_px()
        x0, y0 = cx - self.width() / 2, cy - self.height() / 2
        n = 2 ** self.z
        for ty in range(int(y0 // TILE), int((y0 + self.height()) // TILE) + 1):
            if ty < 0 or ty >= n:
                continue
            for tx in range(int(x0 // TILE), int((x0 + self.width()) // TILE) + 1):
                pm = self._tile(self.z, tx % n, ty)
                if pm:
                    p.drawPixmap(QPointF(tx * TILE - x0, ty * TILE - y0), pm)
        r = self.sel_rect()
        if r:
            p.setRenderHint(QPainter.Antialiasing)
            shade = QColor(0, 0, 0, 70)
            full = QRectF(self.rect())
            p.fillRect(QRectF(full.left(), full.top(), full.width(), r.top()), shade)
            p.fillRect(QRectF(full.left(), r.bottom(), full.width(), full.bottom() - r.bottom()), shade)
            p.fillRect(QRectF(full.left(), r.top(), r.left(), r.height()), shade)
            p.fillRect(QRectF(r.right(), r.top(), full.right() - r.right(), r.height()), shade)
            km = max(size_m(self.sel)) / 1000
            col = QColor("#e53935") if km > MAX_KM else QColor("#ff9800") if km > WARN_KM else QColor("#1e88e5")
            p.setPen(QPen(col, 2.5))
            p.drawRect(r)
            p.setBrush(QColor("white"))
            p.setPen(QPen(col, 2))
            for c in (r.topLeft(), r.topRight(), r.bottomLeft(), r.bottomRight()):
                p.drawRect(QRectF(c.x() - 5, c.y() - 5, 10, 10))
            w, h = size_m(self.sel)
            txt = f"{w:,.0f} m × {h:,.0f} m"
            p.setFont(QFont(self.font().family(), 10, QFont.Bold))
            tw = p.fontMetrics().horizontalAdvance(txt) + 12
            box = QRectF(r.left(), r.top() - 24, tw, 20) if r.top() > 30 else QRectF(r.left() + 4, r.top() + 4, tw, 20)
            p.setPen(Qt.NoPen)
            p.setBrush(col)
            p.drawRoundedRect(box, 4, 4)
            p.setPen(QColor("white"))
            p.drawText(box, Qt.AlignCenter, txt)
        # 出典と操作の説明
        p.setFont(QFont(self.font().family(), 8))
        credit = "出典：国土地理院（地理院タイル）"
        tw = p.fontMetrics().horizontalAdvance(credit) + 10
        p.fillRect(QRectF(self.width() - tw, self.height() - 18, tw, 18), QColor(255, 255, 255, 200))
        p.setPen(QColor("#333"))
        p.drawText(QRectF(self.width() - tw, self.height() - 18, tw, 18), Qt.AlignCenter, credit)
        hint = "左ドラッグ: 範囲を囲む　右ドラッグ: 地図を動かす　ホイール: 拡大・縮小"
        tw = p.fontMetrics().horizontalAdvance(hint) + 12
        p.fillRect(QRectF(0, 0, tw, 18), QColor(255, 255, 255, 200))
        p.drawText(QRectF(0, 0, tw, 18), Qt.AlignCenter, hint)
        p.end()

    # --- 操作
    def _hit(self, pos):
        r = self.sel_rect()
        if not r:
            return None
        for name, c in (("tl", r.topLeft()), ("tr", r.topRight()), ("bl", r.bottomLeft()), ("br", r.bottomRight())):
            if abs(pos.x() - c.x()) <= 9 and abs(pos.y() - c.y()) <= 9:
                return name
        return "move" if r.contains(pos) else None

    def mousePressEvent(self, e):
        pos = e.position()
        if e.button() in (Qt.RightButton, Qt.MiddleButton):
            self.drag = ("pan", pos, self.center_px())
        elif e.button() == Qt.LeftButton:
            hit = self._hit(pos)
            r = self.sel_rect()
            if hit == "move":
                self.drag = ("move", pos, r)
            elif hit:
                opp = {"tl": r.bottomRight(), "tr": r.bottomLeft(), "bl": r.topRight(), "br": r.topLeft()}[hit]
                self.drag = ("draw", opp, None)
            else:
                self.drag = ("draw", pos, None)

    def mouseMoveEvent(self, e):
        pos = e.position()
        if not self.drag:
            hit = self._hit(pos)
            self.setCursor(Qt.SizeAllCursor if hit == "move" else
                           Qt.SizeFDiagCursor if hit in ("tl", "br") else
                           Qt.SizeBDiagCursor if hit in ("tr", "bl") else Qt.CrossCursor)
            return
        kind, start, data = self.drag
        if kind == "pan":
            cx, cy = data
            self.lon, self.lat = to_ll(cx - (pos.x() - start.x()), cy - (pos.y() - start.y()), self.z)
            self.update()
        elif kind == "draw":
            if (pos - start).manhattanLength() < 4:
                return
            a, b = self.screen_to_ll(start), self.screen_to_ll(pos)
            self._set_from_ll(a, b)
        elif kind == "move":
            d = pos - start
            a = self.screen_to_ll(data.topLeft() + d)
            b = self.screen_to_ll(data.bottomRight() + d)
            self._set_from_ll(a, b)

    def _set_from_ll(self, a, b):
        self.sel = (min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1]))
        self.update()
        self.rectChanged.emit(self.sel)

    def mouseReleaseEvent(self, _):
        self.drag = None

    def wheelEvent(self, e):
        step = 1 if e.angleDelta().y() > 0 else -1
        nz = max(5, min(18, self.z + step))
        if nz == self.z:
            return
        pos = e.position()
        lon, lat = self.screen_to_ll(pos)          # カーソルの下の場所を動かさずに拡大する
        self.z = nz
        x, y = to_px(lon, lat, nz)
        self.lon, self.lat = to_ll(x - (pos.x() - self.width() / 2), y - (pos.y() - self.height() / 2), nz)
        self.update()


# ------------------------------------------------------------------ PLATEAU の自動検索
class PlateauFinder(QThread):
    """範囲の市区町村を国土地理院の逆ジオコーダーで調べ、PLATEAU のカタログから使えるデータを選ぶ"""
    done = Signal(object, str)

    def __init__(self, bbox, outer_radius):
        super().__init__()
        self.bbox, self.outer_radius = bbox, outer_radius

    def catalog(self):
        path = os.path.join(CACHE, "plateau_catalog.json")
        if os.path.exists(path) and time.time() - os.path.getmtime(path) < 7 * 86400:
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        data = http_json(PLATEAU_CATALOG, timeout=120)["datasets"]
        os.makedirs(CACHE, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        return data

    def munis(self, points):
        out = []
        for lon, lat in points:
            try:
                r = http_json(GSI_REVERSE.format(lat=f"{lat:.6f}", lon=f"{lon:.6f}"))
                cd = (r.get("results") or {}).get("muniCd")
                if cd and cd not in out:
                    out.append(cd.zfill(5))
            except Exception:  # noqa: BLE001  海の上などは結果がない
                pass
        return out

    def run(self):
        try:
            lon0, lat0, lon1, lat1 = self.bbox
            cx, cy = (lon0 + lon1) / 2, (lat0 + lat1) / 2
            inner = self.munis([(cx, cy), (lon0, lat0), (lon1, lat0), (lon0, lat1), (lon1, lat1)])
            dlat = self.outer_radius / 110540.0
            dlon = self.outer_radius / (111320.0 * math.cos(math.radians(cy)))
            ring = [(cx + dlon * math.cos(a), cy + dlat * math.sin(a))
                    for a in (k * math.pi / 4 for k in range(8))]
            outer = inner + [m for m in self.munis(ring) if m not in inner]
            cat = self.catalog()

            def mine(d, code):
                return d.get("ward_code") == code or (not d.get("ward_code") and d.get("city_code") == code)

            def city_of(code):
                for d in cat:
                    if d.get("ward_code") == code:
                        return d.get("city_code")
                return code

            def latest(items):
                return max(items, key=lambda d: (d.get("year") or 0, d.get("registration_year") or 0)) if items else None

            res = {"munis": [], "bldg": [], "outer": [], "tran": None, "luse": None}
            names = {}
            for code in outer:
                for d in cat:
                    if mine(d, code) or d.get("city_code") == code:
                        names[code] = (d.get("city") or "") + (d.get("ward") or "") if mine(d, code) else d.get("city")
                        break
            res["munis"] = [names.get(c, c) for c in inner]
            for code in inner:
                b = latest([d for d in cat if d.get("type_en") == "bldg" and mine(d, code)
                            and str(d.get("lod")) == "2" and d.get("texture")])
                if b and b["url"] not in res["bldg"]:
                    res["bldg"].append(b["url"])
            for code in outer:
                b = latest([d for d in cat if d.get("type_en") == "bldg" and mine(d, code) and str(d.get("lod")) == "1"])
                if b and b["url"] not in res["outer"]:
                    res["outer"].append(b["url"])
            if inner:
                city = city_of(inner[0])
                for t in ("tran", "luse"):
                    c = [d for d in cat if d.get("type_en") == t and d.get("city_code") == city
                         and d.get("format") == "MVT" and str(d.get("lod")) in ("1", "None")]
                    hit = latest(c)
                    res[t] = hit["url"] if hit else None
            self.done.emit(res, "")
        except Exception as ex:  # noqa: BLE001
            self.done.emit(None, f"{ex}")


# ------------------------------------------------------------------ 本体の画面
class Window(QWidget):
    def __init__(self, path=None):
        super().__init__()
        self.setObjectName("root")
        self.setWindowTitle(f"{APP_NAME} {APP_VERSION}")
        self.resize(1380, 900)
        self.st = QSettings("TM3D", "MapMaker")
        self.base = {}              # 読み込んだ地域定義（画面にない項目もそのまま残す）
        self.region_path = None
        self.finder = None
        self.proc = None
        self.steps = []
        self.step_i = 0
        self.out_path = None

        root = QHBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        split = QSplitter(Qt.Horizontal)
        root.addWidget(split)

        # 左: 地図
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        bar = QHBoxLayout()
        self.q = QLineEdit()
        self.q.setPlaceholderText("地名・住所で探す（例: 札幌駅、金沢市兼六町）")
        self.q.returnPressed.connect(self.search)
        sb = QPushButton("探す")
        sb.clicked.connect(self.search)
        self.hits = QComboBox()
        self.hits.setMinimumWidth(220)
        self.hits.activated.connect(self.pick_hit)
        self.layer = QComboBox()
        self.layer.addItems(["標準地図", "航空写真"])
        self.layer.currentIndexChanged.connect(lambda i: self.map.set_layer("photo" if i else "std"))
        bar.addWidget(self.q, 1)
        bar.addWidget(sb)
        bar.addWidget(self.hits)
        bar.addWidget(self.layer)
        lv.addLayout(bar)
        self.map = MapView()
        self.map.rectChanged.connect(self.on_rect)
        lv.addWidget(self.map, 1)
        split.addWidget(left)

        # 右: 設定と実行
        panel = QWidget()
        pv = QVBoxLayout(panel)
        pv.setSpacing(10)
        head = QLabel("地図の範囲を選んで、TM3D の 3D 地図を作る")
        head.setStyleSheet("font-size: 17px; font-weight: 600;")
        pv.addWidget(head)
        sub = QLabel("建物・道路・木は OpenStreetMap、地形と地面の写真は国土地理院、"
                     "あれば建物の詳しい形は PLATEAU（国土交通省）から作ります。"
                     f"範囲は {WARN_KM:.0f} km 四方くらいまでがおすすめです（広いほど時間がかかります）。")
        sub.setWordWrap(True)
        pv.addWidget(sub)

        g1 = QGroupBox("地図")
        f1 = QFormLayout(g1)
        self.name = QLineEdit()
        self.name.setPlaceholderText("例: 金沢 兼六園周辺")
        self.slug = QLineEdit()
        self.slug.setPlaceholderText("半角英数字と _（例: kanazawa_kenrokuen）")
        self.desc = QPlainTextEdit()
        self.desc.setPlaceholderText("説明（ビューアに表示されます。空なら自動で書きます）")
        self.desc.setFixedHeight(64)
        self.slug.textChanged.connect(self.update_paths)
        self.paths = QLabel("")
        self.paths.setWordWrap(True)
        self.paths.setStyleSheet("color: gray;")
        f1.addRow("名前", self.name)
        f1.addRow("ファイル名", self.slug)
        f1.addRow("", self.paths)
        f1.addRow("説明", self.desc)
        pv.addWidget(g1)

        g2 = QGroupBox("範囲")
        f2 = QGridLayout(g2)
        self.spins = []
        for i, (lab, lo, hi) in enumerate((("西端の経度", -180, 180), ("南端の緯度", -85, 85),
                                           ("東端の経度", -180, 180), ("北端の緯度", -85, 85))):
            s = QDoubleSpinBox()
            s.setRange(lo, hi)
            s.setDecimals(5)
            s.setSingleStep(0.0005)
            s.editingFinished.connect(self.on_spin)
            self.spins.append(s)
            f2.addWidget(QLabel(lab), i // 2, (i % 2) * 2)
            f2.addWidget(s, i // 2, (i % 2) * 2 + 1)
        self.size_note = QLabel("地図の上で左ドラッグして範囲を囲んでください。")
        self.size_note.setWordWrap(True)
        f2.addWidget(self.size_note, 2, 0, 1, 4)
        pv.addWidget(g2)

        g3 = QGroupBox("建物（PLATEAU 3D 都市モデル）")
        f3 = QFormLayout(g3)
        row = QHBoxLayout()
        self.find_btn = QPushButton("この範囲の PLATEAU を探す")
        self.find_btn.clicked.connect(self.find_plateau)
        row.addWidget(self.find_btn)
        row.addStretch(1)
        f3.addRow(row)
        self.plat_note = QLabel("PLATEAU のない地域では、建物を OpenStreetMap の形と階数から作ります。")
        self.plat_note.setWordWrap(True)
        f3.addRow(self.plat_note)
        self.u_bldg = QPlainTextEdit()
        self.u_outer = QPlainTextEdit()
        for w in (self.u_bldg, self.u_outer):
            w.setFixedHeight(48)
            w.setPlaceholderText("tileset.json の URL（1 行に 1 つ。空なら使わない）")
        self.u_tran = QLineEdit()
        self.u_luse = QLineEdit()
        for w in (self.u_tran, self.u_luse):
            w.setPlaceholderText("…/{z}/{x}/{y}.mvt（空なら使わない）")
        f3.addRow("建物 LOD2", self.u_bldg)
        f3.addRow("周りの建物 LOD1", self.u_outer)
        f3.addRow("道路の範囲", self.u_tran)
        f3.addRow("土地利用", self.u_luse)
        pv.addWidget(g3)

        g4 = QGroupBox("作り方")
        f4 = QFormLayout(g4)
        self.ground = QComboBox()
        self.ground.addItems(["モデル（舗装・芝・水面などを材質で描く）", "航空写真を貼る"])
        self.signal = QComboBox()
        self.signal.addItems(["縦型（雪の多い地域）", "横型"])
        self.signal.setCurrentIndex(1)
        self.spacing = QDoubleSpinBox()
        self.spacing.setRange(2, 20)
        self.spacing.setDecimals(1)
        self.spacing.setSuffix(" m ごと")
        self.spacing.setValue(4.0)
        self.c_vision = QCheckBox("航空写真から道路の白線などを読み取る")
        self.c_trees = QCheckBox("航空写真から木を見つけて植える")
        self.c_signs = QCheckBox("看板・標識を置く")
        self.c_outer = QCheckBox("範囲の外側の道路・川・緑地も薄く描く")
        for c in (self.c_vision, self.c_trees, self.c_signs, self.c_outer):
            c.setChecked(True)
        f4.addRow("地面", self.ground)
        f4.addRow("信号機", self.signal)
        f4.addRow("地形の細かさ", self.spacing)
        for c in (self.c_vision, self.c_trees, self.c_signs, self.c_outer):
            f4.addRow(c)
        pv.addWidget(g4)

        g5 = QGroupBox("空と光")
        v5 = QVBoxLayout(g5)
        self.c_sky = QCheckBox("太陽・月・星・天の川を、この場所から見える実際の位置で描く")
        self.c_sky.setToolTip("TM3D Viewer の「空と光」で、日付と時刻を選んで夕焼けや星空を見られます"
                              "（シェーダー「リアル」以上）。")
        self.c_reflect = QCheckBox("ガラス・水面・雨の路面に、空や画面の外の建物・木を映す")
        self.c_surface = QCheckBox("材質と光を焼き込む（日かげ・照り返し・太陽の光り方・雨の水たまり。GPU を使います）")
        self.c_sky.toggled.connect(self.c_reflect.setEnabled)
        for c in (self.c_sky, self.c_reflect, self.c_surface):
            c.setChecked(True)
            v5.addWidget(c)
        pv.addWidget(g5)

        g6 = QGroupBox("仕上げ")
        v6 = QVBoxLayout(g6)
        self.c_views = QCheckBox("真上から見た画像 3 枚を入れる（地理院地図・航空写真・3D）")
        self.c_open = QCheckBox("できたら TM3D Viewer で開く")
        for c in (self.c_views, self.c_open):
            c.setChecked(True)
            v6.addWidget(c)
        self.lib_note = QLabel()
        self.lib_note.setWordWrap(True)
        v6.addWidget(self.lib_note)
        lrow = QHBoxLayout()
        ob = QPushButton("地図フォルダーを開く")
        ob.clicked.connect(lambda: os.startfile(lib.library_dir()))
        cb = QPushButton("保存先を変える…")
        cb.clicked.connect(self.change_library)
        lrow.addWidget(ob)
        lrow.addWidget(cb)
        lrow.addStretch(1)
        v6.addLayout(lrow)
        self.work_note = QLabel(f"地域定義と取得したデータ: {ROOT}")
        self.work_note.setWordWrap(True)
        self.work_note.setStyleSheet("color: gray;")
        v6.addWidget(self.work_note)
        self.show_library()
        pv.addWidget(g6)

        btns = QHBoxLayout()
        lb = QPushButton("地域定義を開く…")
        lb.clicked.connect(self.open_region)
        self.save_btn = QPushButton("地域定義だけ保存")
        self.save_btn.clicked.connect(self.save_only)
        self.run_btn = QPushButton("地図を作る")
        self.run_btn.setStyleSheet("font-weight: 600; padding: 6px 18px;")
        self.run_btn.clicked.connect(self.run)
        self.stop_btn = QPushButton("中止")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop)
        self.view_btn = QPushButton("ビューアで開く")
        self.view_btn.setEnabled(False)
        self.view_btn.clicked.connect(self.open_viewer)
        for b in (lb, self.save_btn):
            btns.addWidget(b)
        btns.addStretch(1)
        for b in (self.run_btn, self.stop_btn, self.view_btn):
            btns.addWidget(b)
        pv.addLayout(btns)
        self.prog = QProgressBar()
        self.prog.setRange(0, 1000)
        self.prog.setTextVisible(False)
        pv.addWidget(self.prog)
        self.status = QLabel("")
        pv.addWidget(self.status)
        self.logw = QPlainTextEdit()
        self.logw.setReadOnly(True)
        self.logw.setMinimumHeight(160)
        self.logw.setMaximumBlockCount(5000)
        pv.addWidget(self.logw, 1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(panel)
        scroll.setMinimumWidth(500)
        split.addWidget(scroll)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)

        self.update_paths()
        lon = float(self.st.value("lon", 139.7671))
        lat = float(self.st.value("lat", 35.6812))
        QTimer.singleShot(0, lambda: self.map.go(lon, lat, int(self.st.value("z", 15))))
        if path:
            QTimer.singleShot(0, lambda: self.load_region(path))

    # --- 場所を探す
    def search(self):
        q = self.q.text().strip()
        if not q:
            return
        try:
            res = http_json(GSI_SEARCH.format(q=urllib.parse.quote(q)))
        except Exception as ex:  # noqa: BLE001
            QMessageBox.warning(self, "探せませんでした", str(ex))
            return
        self.hits.clear()
        for r in res[:30]:
            lon, lat = r["geometry"]["coordinates"]
            self.hits.addItem(r["properties"].get("title", q), (lon, lat))
        if not res:
            self.status.setText(f"「{q}」は見つかりませんでした。")
            return
        self.pick_hit(0)

    def pick_hit(self, i):
        d = self.hits.itemData(i)
        if d:
            self.map.go(d[0], d[1], 16)

    # --- 範囲
    def on_rect(self, b):
        for s, v in zip(self.spins, b or (0, 0, 0, 0)):
            s.blockSignals(True)
            s.setValue(v)
            s.blockSignals(False)
        if not b:
            self.size_note.setText("地図の上で左ドラッグして範囲を囲んでください。")
            return
        w, h = size_m(b)
        km = max(w, h) / 1000
        txt = f"東西 {w:,.0f} m × 南北 {h:,.0f} m（{w * h / 1e6:.2f} km²）"
        if km > MAX_KM:
            txt += f"\n広すぎます。{MAX_KM:.0f} km 四方より小さくしてください。"
        elif km > WARN_KM:
            txt += "\n広い範囲です。作るのに 1 時間以上かかったり、メモリーが足りなくなることがあります。"
        elif w < 100 or h < 100:
            txt += "\n狭すぎます。100 m 以上にしてください。"
        self.size_note.setText(txt)

    def on_spin(self):
        b = [s.value() for s in self.spins]
        if b[2] > b[0] and b[3] > b[1]:
            self.map.set_sel(b, fit=False)

    def outer_radius(self, b):
        w, h = size_m(b)
        return int(max(1200, math.hypot(w, h) * 1.1) // 100 * 100)

    # --- PLATEAU
    def find_plateau(self):
        b = self.map.sel
        if not b:
            QMessageBox.information(self, "範囲がありません", "先に地図の上で範囲を囲んでください。")
            return
        self.find_btn.setEnabled(False)
        self.plat_note.setText("PLATEAU のカタログを調べています…（初回は 10 MB ほど読み込みます）")
        self.finder = PlateauFinder(b, self.outer_radius(b))
        self.finder.done.connect(self.found)
        self.finder.start()

    def found(self, res, err):
        self.find_btn.setEnabled(True)
        if err or res is None:
            self.plat_note.setText(f"調べられませんでした: {err}")
            return
        self.u_bldg.setPlainText("\n".join(res["bldg"]))
        self.u_outer.setPlainText("\n".join(res["outer"]))
        self.u_tran.setText(res["tran"] or "")
        self.u_luse.setText(res["luse"] or "")
        where = "・".join(res["munis"]) or "（市区町村が分かりませんでした）"
        if res["bldg"]:
            self.plat_note.setText(f"{where}: テクスチャ付きの建物 LOD2 が見つかりました。")
        elif res["outer"]:
            self.plat_note.setText(f"{where}: 建物 LOD2 はありません。範囲の中は OpenStreetMap の建物、周りは LOD1 を使います。")
        else:
            self.plat_note.setText(f"{where}: PLATEAU のデータはありません。建物は OpenStreetMap から作ります。")

    # --- 地域定義
    def update_paths(self):
        s = self.slug.text().strip()
        if s:
            self.paths.setText(f"地図は「{lib.FOLDER_NAME}」フォルダーに {s}.tm3d として保存します"
                               f"（地域定義は regions/{s}.json）。")
        else:
            self.paths.setText("")

    def lines(self, w):
        return [x.strip() for x in w.toPlainText().splitlines() if x.strip()]

    def region(self):
        """画面の内容から地域定義を作る。だめなときは理由の文字列を返す"""
        b = self.map.sel
        name = self.name.text().strip()
        slug = self.slug.text().strip()
        if not b:
            return "地図の上で範囲を囲んでください。"
        w, h = size_m(b)
        if max(w, h) / 1000 > MAX_KM:
            return f"範囲が広すぎます（{MAX_KM:.0f} km 四方まで）。"
        if min(w, h) < 100:
            return "範囲が狭すぎます（100 m 以上）。"
        if not name:
            return "名前を入れてください。"
        if not re.fullmatch(r"[A-Za-z0-9_\-]+", slug or ""):
            return "ファイル名は半角英数字・_・- で入れてください。"
        reg = dict(self.base)
        bldg, outer = self.lines(self.u_bldg), self.lines(self.u_outer)
        desc = self.desc.toPlainText().strip()
        if not desc:
            src = "建物は国交省PLATEAUのテクスチャ付きLOD2" if bldg else "建物は OpenStreetMap"
            desc = f"{name}（約{w / 1000:.1f}km × {h / 1000:.1f}km）。{src}、地形は国土地理院の標高。"
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        reg.update({
            "name": name, "description": desc, "output": self.map_path(slug),
            "signal_style": "vertical" if self.signal.currentIndex() == 0 else "horizontal",
            "origin": [round(cy, 6), round(cx, 6)],
            "osm_bbox": [round(v, 6) for v in b],
            "aerial_inner_zoom": reg.get("aerial_inner_zoom", 18),
            "aerial_outer_zoom": reg.get("aerial_outer_zoom", 17),
            "aerial_outer_radius_m": self.outer_radius(b),
            "aerial_upscale": reg.get("aerial_upscale", 2),
            "terrain_spacing_m": self.spacing.value(),
            "camera": reg.get("camera") or {"target": [0, 0, 0], "distance": int(max(w, h, 300) * 0.6),
                                            "yaw": 0, "pitch": 35},
            "ground": "photo" if self.ground.currentIndex() == 1 else "model",
            "road_vision": self.c_vision.isChecked(),
            "photo_trees": self.c_trees.isChecked(),
            "signs": self.c_signs.isChecked(),
            "outer_osm": self.c_outer.isChecked(),
            "sky": {"enabled": self.c_sky.isChecked(), "reflection": self.c_reflect.isChecked()},
        })
        apply_sapporo_extent(reg, self.base)
        for k, v in (("plateau_bldg_tileset", bldg[0] if len(bldg) == 1 else bldg),
                     ("outer_bldg_tileset", outer),
                     ("plateau_tran_mvt", self.u_tran.text().strip()),
                     ("plateau_luse_mvt", self.u_luse.text().strip())):
            if v:
                reg[k] = v
            else:
                reg.pop(k, None)
        return reg

    def write_region(self):
        reg = self.region()
        if isinstance(reg, str):
            QMessageBox.information(self, "まだ作れません", reg)
            return None
        slug = self.slug.text().strip()
        path = os.path.join(ROOT, "regions", slug + ".json")
        mine = os.path.normcase(path) == os.path.normcase(self.region_path or "")
        clash = [x for x in (path, reg["output"]) if os.path.exists(x)]
        if clash and not mine:
            names = "\n".join(clash)
            if QMessageBox.question(self, "上書きの確認", f"同じ名前のファイルがもうあります。上書きしますか？\n{names}") \
                    != QMessageBox.Yes:
                return None
        os.makedirs(os.path.dirname(path), exist_ok=True)
        os.makedirs(os.path.dirname(reg["output"]), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(reg, f, ensure_ascii=False, indent=2)
            f.write("\n")
        self.region_path = path
        self.base = reg
        return path

    def save_only(self):
        p = self.write_region()
        if p:
            self.status.setText(f"{os.path.relpath(p, ROOT)} に保存しました。")

    def open_region(self):
        p, _ = QFileDialog.getOpenFileName(self, "地域定義を開く", os.path.join(ROOT, "regions"), "地域定義 (*.json)")
        if p:
            self.load_region(p)

    def load_region(self, path):
        try:
            with open(path, encoding="utf-8") as f:
                reg = json.load(f)
            b = reg["osm_bbox"]
        except Exception as ex:  # noqa: BLE001
            QMessageBox.warning(self, "開けませんでした", f"{path}\n{ex}")
            return
        if "osm_bbox" not in reg or path.endswith("_surface.json"):
            QMessageBox.warning(self, "開けませんでした", "地域定義（osm_bbox のある JSON）を選んでください。")
            return
        self.base = reg
        self.region_path = os.path.abspath(path)
        self.name.setText(reg.get("name", ""))
        self.slug.setText(os.path.splitext(os.path.basename(path))[0])
        self.desc.setPlainText(reg.get("description", ""))
        u = reg.get("plateau_bldg_tileset") or []
        self.u_bldg.setPlainText("\n".join([u] if isinstance(u, str) else u))
        u = reg.get("outer_bldg_tileset") or []
        self.u_outer.setPlainText("\n".join([u] if isinstance(u, str) else u))
        self.u_tran.setText(reg.get("plateau_tran_mvt", ""))
        self.u_luse.setText(reg.get("plateau_luse_mvt", ""))
        self.ground.setCurrentIndex(1 if reg.get("ground") == "photo" else 0)
        self.signal.setCurrentIndex(0 if reg.get("signal_style", "vertical") == "vertical" else 1)
        self.spacing.setValue(reg.get("terrain_spacing_m", 4.0))
        self.c_vision.setChecked(reg.get("road_vision", True))
        self.c_trees.setChecked(reg.get("photo_trees", True))
        self.c_signs.setChecked(reg.get("signs", True))
        self.c_outer.setChecked(reg.get("outer_osm", True))
        sky = reg.get("sky", True)
        sky = sky if isinstance(sky, dict) else {"enabled": bool(sky), "reflection": bool(sky)}
        self.c_sky.setChecked(sky.get("enabled", True))
        self.c_reflect.setChecked(sky.get("reflection", True))
        self.map.set_sel(b)
        self.plat_note.setText("地域定義の PLATEAU の設定を読み込みました。")
        self.status.setText(f"{os.path.relpath(path, ROOT)} を開きました。")

    # --- 実行
    def run(self):
        path = self.write_region()
        if not path:
            return
        slug = self.slug.text().strip()
        self.out_path = os.path.join(ROOT, self.base["output"])
        rel_map = self.out_path        # 地図フォルダーは別のドライブのこともあるので、絶対パスで渡す
        rel_reg = os.path.relpath(path, ROOT)
        self.steps = [("地図を作る", ["make_map", rel_reg], 0.0, 0.75)]
        if self.c_surface.isChecked():
            args = ["bake_surface", rel_map]
            surf = os.path.join("regions", slug + "_surface.json")
            if os.path.exists(os.path.join(ROOT, surf)):
                args += ["--region", surf]
            if self.base.get("water_flow"):
                args += ["--water", rel_reg]
            self.steps.append(("材質と光を焼き込む", args, 0.75, 0.93))
        if self.c_views.isChecked():
            self.steps.append(("真上から見た画像を入れる", ["bake_views", rel_map], 0.93, 1.0))
        self.step_i = 0
        self.logw.clear()
        self.prog.setValue(0)
        self.view_btn.setEnabled(False)
        self.set_busy(True)
        self.t0 = time.time()
        self.st.setValue("lon", self.map.lon)
        self.st.setValue("lat", self.map.lat)
        self.st.setValue("z", self.map.z)
        self.next_step()

    def set_busy(self, busy):
        self.run_btn.setEnabled(not busy)
        self.save_btn.setEnabled(not busy)
        self.stop_btn.setEnabled(busy)

    def next_step(self):
        if self.step_i >= len(self.steps):
            self.prog.setValue(1000)
            mins = (time.time() - self.t0) / 60
            self.status.setText(f"できました（{mins:.1f} 分）: {self.out_path}　"
                                "TM3D Viewer の「自分の地図」に出ます。")
            self.set_busy(False)
            self.view_btn.setEnabled(True)
            if self.c_open.isChecked():
                self.open_viewer()
            return
        title, args, a, _ = self.steps[self.step_i]
        self.status.setText(f"{self.step_i + 1}/{len(self.steps)}: {title}…")
        self.prog.setValue(int(a * 1000))
        self.logw.appendPlainText(f"===== {title} =====")
        self.proc = QProcess(self)
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONIOENCODING", "utf-8")
        env.insert("PYTHONUTF8", "1")
        self.proc.setProcessEnvironment(env)
        self.proc.setWorkingDirectory(ROOT)
        self.proc.setProcessChannelMode(QProcess.MergedChannels)
        self.proc.readyReadStandardOutput.connect(self.read_out)
        self.proc.finished.connect(self.step_done)
        mod, rest = args[0], args[1:]
        if FROZEN:      # 同じ EXE を「--run モジュール」で呼ぶ（main() の先頭を参照）
            self.proc.start(sys.executable, ["--run", mod] + rest)
        else:
            self.proc.start(sys.executable, ["-u", os.path.join(SRC, "tools", mod + ".py")] + rest)

    def read_out(self):
        text = bytes(self.proc.readAllStandardOutput()).decode("utf-8", errors="replace")
        for line in text.replace("\r", "\n").splitlines():
            if not line.strip():
                continue
            self.logw.appendPlainText(line)
            m = re.match(r"\s*\[(\d+)/(\d+)\]", line)
            if m:
                _, _, a, b = self.steps[self.step_i]
                k, n = int(m.group(1)), int(m.group(2))
                self.prog.setValue(int((a + (b - a) * (k - 1) / n) * 1000))

    def step_done(self, code, status):
        if self.proc is None:
            return
        self.read_out()
        self.proc = None
        if status != QProcess.NormalExit or code != 0:
            self.set_busy(False)
            title = self.steps[self.step_i][0]
            self.status.setText(f"「{title}」で止まりました（終了コード {code}）。下の記録を見てください。")
            if self.step_i > 0 and os.path.exists(self.out_path):
                self.view_btn.setEnabled(True)    # 地図そのものはできている
            return
        self.step_i += 1
        self.next_step()

    def stop(self):
        if self.proc:
            p, self.proc = self.proc, None
            p.kill()
            p.waitForFinished(3000)
            self.logw.appendPlainText("中止しました。")
            self.status.setText("中止しました。")
        self.set_busy(False)

    def map_path(self, slug):
        """作る地図の保存先（ビューアと共通の地図フォルダー）"""
        return os.path.join(lib.library_dir(), slug + ".tm3d")

    def show_library(self):
        self.lib_note.setText(f"地図の保存先: {lib.library_dir()}\n"
                              "ここに保存した地図は、TM3D Viewer の「自分の地図」に並びます。")

    def change_library(self):
        d = QFileDialog.getExistingDirectory(self, "地図の保存先（TM3D Viewer と共通）", lib.library_dir())
        if not d:
            return
        default = os.path.join(lib.documents_dir(), lib.FOLDER_NAME)
        try:
            lib.set_library_dir(None if os.path.normcase(os.path.abspath(d)) == os.path.normcase(default) else d)
        except OSError as ex:
            QMessageBox.warning(self, "変えられませんでした", str(ex))
            return
        if isinstance(self.base.get("output"), str):
            self.base.pop("output", None)
        self.show_library()

    def open_viewer(self):
        if not (self.out_path and os.path.exists(self.out_path)):
            return
        args = [self.out_path, "--page=sky"]
        exe = viewer_exe(self.st)
        if not FROZEN and os.path.exists(os.path.join(SRC, "native", "tm3d_app.py")):   # ソースから動かすときはソースの版
            QProcess.startDetached(sys.executable, [os.path.join(SRC, "native", "tm3d_app.py")] + args, SRC)
        elif exe:
            QProcess.startDetached(exe, args, os.path.dirname(exe))
        else:
            box = QMessageBox(self)
            box.setWindowTitle("TM3D Viewer が見つかりません")
            box.setText("TM3D Viewer の場所が分かりませんでした。\n"
                        "インストールしてあるときは「場所を選ぶ」で TM3D Viewer.exe を選んでください"
                        "（インストール先の app フォルダーの中にあります）。\n\n"
                        f"できた地図: {self.out_path}")
            pick = box.addButton("場所を選ぶ…", QMessageBox.AcceptRole)
            box.addButton("閉じる", QMessageBox.RejectRole)
            box.exec()
            if box.clickedButton() is pick:
                start = os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "TM3D Viewer", "app")
                p, _ = QFileDialog.getOpenFileName(self, "TM3D Viewer.exe を選ぶ", start, "TM3D Viewer (TM3D Viewer.exe);;EXE (*.exe)")
                if p:
                    self.st.setValue("viewer_exe", p)
                    QProcess.startDetached(p, args, os.path.dirname(p))

    def closeEvent(self, e):
        if self.proc and QMessageBox.question(self, "終了の確認", "地図を作っている途中です。中止して閉じますか？") \
                != QMessageBox.Yes:
            e.ignore()
            return
        self.stop()
        self.st.setValue("lon", self.map.lon)
        self.st.setValue("lat", self.map.lat)
        self.st.setValue("z", self.map.z)
        e.accept()


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--run":
        run_tool(sys.argv[2], sys.argv[3:])
        return
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    migrate_old_maps()
    ico = os.path.join(BASE, "tm3d_mapmaker.ico")
    if ui is not None:
        try:
            ui.init(app)
            ui.apply(app, "dark")
        except Exception:  # noqa: BLE001
            pass
    w = Window(sys.argv[1] if len(sys.argv) > 1 else None)
    if os.path.exists(ico):
        from PySide6.QtGui import QIcon
        w.setWindowIcon(QIcon(ico))
    w.show()
    if ui is not None:
        try:
            ui.titlebar(w, True)
        except Exception:  # noqa: BLE001
            pass
    sys.exit(app.exec())


if __name__ == "__main__":
    try:
        main()
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        sys.exit(1)
