"""地域定義(JSON) から TM3D ファイルを生成する。

    python tools/make_map.py regions/shibuya_scramble.json

データソース（いずれも出典表示を条件に利用可能なオープンデータ）:
  - 建物・道路・横断歩道・樹木: OpenStreetMap (© OpenStreetMap contributors, ODbL)
  - 地表の航空写真: 国土地理院 シームレス空中写真 (地理院タイル)
ダウンロードしたデータは data/cache/ に保存し、2回目以降は再利用します。
"""
from __future__ import annotations

import datetime as dt
import hashlib
import io
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None   # 広い範囲の航空写真は 1 億画素を超える

sys.path.insert(0, os.path.dirname(__file__))
from earcut import earcut  # noqa: E402
import cv2  # noqa: E402
import plateau  # noqa: E402
import road_vision  # noqa: E402
import signs  # noqa: E402
import buildings  # noqa: E402
import ground as ground_model  # noqa: E402
import facade  # noqa: E402
# 札幌・広島の名所を作り込むモジュール（landmarks / sapporo / hiroshima）と、それを使う札幌の街路モジュール
# （sapporo_*）は公開版には入っていない。無いときは、その作り込みを飛ばして PLATEAU / OSM の形のまま地図を作る。
try:
    import landmarks  # noqa: E402
except ImportError:
    landmarks = None
try:
    import sapporo  # noqa: E402
except ImportError:
    sapporo = None
try:
    import hiroshima  # noqa: E402
except ImportError:
    hiroshima = None
import outskirts  # noqa: E402
import streets  # noqa: E402
import survey as road_survey  # noqa: E402
import models  # noqa: E402
from tm3d import LAYER_STREET  # noqa: E402
from terrain import DEM5A, DEM10, DemSampler, fill_nan, grid, terrain_arrays  # noqa: E402
from tm3d import (LAYER_BUILDING, LAYER_CROSSWALK, LAYER_OTHER, LAYER_ROAD,  # noqa: E402
                  LAYER_LIGHT, LAYER_MARKING, LAYER_SIGN, LAYER_TERRAIN, LAYER_WATER, LAYER_TREE, LAYER_VEHICLE, TEX_JPEG, TEX_WEBP, Ground, Heightfield, Mesh, MeshBuilder, TM3DFile)
from PIL import ImageFilter  # noqa: E402

# TM3D_WORK: 地図・地域定義・取得したデータを置くフォルダー（インストールした「TM3D 地図作成」が指定する）
ROOT = os.environ.get("TM3D_WORK") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "data", "cache")
UA = "TM3D-builder/1.0 (personal 3D map viewer)"
R_EARTH = 6378137.0
LEVEL_H = 3.3

GSI_PHOTO = "https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto/{z}/{x}/{y}.jpg"
OSM_MAP = "https://api.openstreetmap.org/api/0.6/map?bbox={0},{1},{2},{3}"
OVERPASS = "https://overpass-api.de/api/interpreter"


# ------------------------------------------------------------------ 取得
def http_get(url: str, retries: int = 8) -> bytes | None:
    for k in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if k == retries - 1:
                raise
        except Exception:  # 接続リセット等の一時的なエラーは再試行
            if k == retries - 1:
                raise
        time.sleep(1.0 * (k + 1))
    return None


def cached(path: str, url: str) -> bytes | None:
    if os.path.exists(path):
        with open(path, "rb") as f:
            return f.read()
    data = http_get(url)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data or b"")
    time.sleep(0.05)  # サーバーへの負荷を抑える
    return data


# ------------------------------------------------------------------ 座標
class Proj:
    def __init__(self, lat0, lon0):
        self.lat0, self.lon0 = lat0, lon0
        self.kx = math.cos(math.radians(lat0)) * R_EARTH * math.pi / 180
        self.ky = R_EARTH * math.pi / 180

    def local(self, lat, lon):
        return ((lon - self.lon0) * self.kx, (lat - self.lat0) * self.ky)

    def latlon(self, x, y):
        return (self.lat0 + y / self.ky, self.lon0 + x / self.kx)


def lonlat_to_px(lon, lat, z):
    n = 256 * 2 ** z
    lr = math.radians(lat)
    return ((lon + 180) / 360 * n,
            (1 - math.log(math.tan(lr) + 1 / math.cos(lr)) / math.pi) / 2 * n)


def px_to_lonlat(px, py, z):
    n = 256 * 2 ** z
    return (px / n * 360 - 180,
            math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * py / n)))))


def aerial_image(proj: Proj, lon_min, lat_min, lon_max, lat_max, z, upscale=1, process=None, encode=True):
    """地理院タイルを結合して範囲を切り出し、(JPEG bytes, ローカル範囲, 画像の大きさ) を返す。
    process(img: PIL.Image, bounds, raw) -> PIL.Image を渡すと、拡大後・鮮明化前に画像を加工する。
    encode=False のときは写真を地表に使わない（読み取りだけ行い、JPEG は None）。"""
    x0, y0 = lonlat_to_px(lon_min, lat_max, z)
    x1, y1 = lonlat_to_px(lon_max, lat_min, z)
    x0, y0, x1, y1 = int(math.floor(x0)), int(math.floor(y0)), int(math.ceil(x1)), int(math.ceil(y1))
    tx0, ty0, tx1, ty1 = x0 // 256, y0 // 256, (x1 - 1) // 256, (y1 - 1) // 256
    total = (tx1 - tx0 + 1) * (ty1 - ty0 + 1)
    canvas = Image.new("RGB", ((tx1 - tx0 + 1) * 256, (ty1 - ty0 + 1) * 256), (90, 90, 90))
    k = 0
    for ty in range(ty0, ty1 + 1):
        for tx in range(tx0, tx1 + 1):
            k += 1
            print(f"\r  航空写真 z{z}: {k}/{total} タイル", end="", flush=True)
            path = os.path.join(CACHE, "gsi_photo", str(z), str(tx), f"{ty}.jpg")
            data = cached(path, GSI_PHOTO.format(z=z, x=tx, y=ty))
            if data:
                canvas.paste(Image.open(io.BytesIO(data)).convert("RGB"),
                             ((tx - tx0) * 256, (ty - ty0) * 256))
    print()
    img = canvas.crop((x0 - tx0 * 256, y0 - ty0 * 256, x1 - tx0 * 256, y1 - ty0 * 256))
    lon_a, lat_a = px_to_lonlat(x0, y1, z)  # 左下
    lon_b, lat_b = px_to_lonlat(x1, y0, z)  # 右上
    ax, ay = proj.local(lat_a, lon_a)
    bx, by = proj.local(lat_b, lon_b)
    if not encode:
        if upscale > 1:
            img = img.resize((img.width * upscale, img.height * upscale), Image.LANCZOS)
        if process:
            process(img, (ax, ay, bx, by), img)
        print(f"  → {img.width}×{img.height}px（読み取り用）")
        return None, (ax, ay, bx, by), img.size
    # ぼけ補正（逆畳み込み）→ 拡大（Lanczos）→ 道路処理 → 仕上げの輪郭強調
    raw = img
    img = Image.fromarray(road_vision.deblur(np.asarray(img)))
    if upscale > 1:
        img = img.resize((img.width * upscale, img.height * upscale), Image.LANCZOS)
        raw = raw.resize(img.size, Image.LANCZOS)
        if process:
            img = process(img, (ax, ay, bx, by), raw)
        img = img.filter(ImageFilter.UnsharpMask(radius=1.6, percent=45, threshold=2))
    else:
        if process:
            img = process(img, (ax, ay, bx, by), raw)
        img = img.filter(ImageFilter.UnsharpMask(radius=1.2, percent=50, threshold=3))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=92, optimize=True)
    print(f"  → {img.width}×{img.height}px, {buf.tell() / 1e3:.0f} KB")
    return buf.getvalue(), (ax, ay, bx, by), img.size


# ------------------------------------------------------------------ OSM
def load_osm(path):
    root = ET.parse(path).getroot()
    nodes, ways, rels = {}, {}, []
    for el in root:
        tags = {t.get("k"): t.get("v") for t in el.findall("tag")}
        if el.tag == "node":
            nodes[int(el.get("id"))] = (float(el.get("lat")), float(el.get("lon")), tags)
        elif el.tag == "way":
            ways[int(el.get("id"))] = ([int(n.get("ref")) for n in el.findall("nd")], tags)
        elif el.tag == "relation":
            mem = [(m.get("type"), int(m.get("ref")), m.get("role")) for m in el.findall("member")]
            rels.append((int(el.get("id")), mem, tags))
    return nodes, ways, rels


def fetch_osm(slug, bbox):
    """OpenStreetMap のデータを取得する。OSM API は 1 回 5 万ノードまでなので、広い範囲は格子に分けて取り、
    つなぎ合わせる。取得した範囲を覚えておき、地域定義の範囲を変えたときは取り直す"""
    lon_min, lat_min, lon_max, lat_max = bbox
    base = os.path.join(CACHE, "osm", slug)
    key = ",".join(f"{v:.5f}" for v in bbox)
    note = base + ".bbox"
    if os.path.exists(base + ".osm") and os.path.exists(note):
        with open(note, encoding="utf-8") as f:
            if f.read().strip() == key:
                return load_osm(base + ".osm")
    tag = hashlib.md5(key.encode()).hexdigest()[:8]
    kx = math.cos(math.radians((lat_min + lat_max) / 2)) * 111.32
    nx = max(1, math.ceil((lon_max - lon_min) * kx / 1.4))
    ny = max(1, math.ceil((lat_max - lat_min) * 111.32 / 1.4))
    nodes, ways, rels = {}, {}, {}

    def get(b, name, depth=0):
        path = f"{base}_{tag}_{name}.osm"
        if not (os.path.exists(path) and os.path.getsize(path) > 100):
            data = None
            try:
                data = http_get(OSM_MAP.format(*(f"{v:.6f}" for v in b)), retries=3)
            except urllib.error.HTTPError as e:
                if e.code != 400:          # 400 = ノードが多すぎる → さらに分けて取り直す
                    raise
            if data and b"<osm" in data[:400]:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path, "wb") as f:
                    f.write(data)
                time.sleep(1.0)            # サーバーへの負荷を抑える
            elif depth >= 2:
                raise RuntimeError(f"OpenStreetMap を取得できませんでした: {b}")
            else:
                mx, my = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                for q, bb in enumerate(((b[0], b[1], mx, my), (mx, b[1], b[2], my), (b[0], my, mx, b[3]), (mx, my, b[2], b[3]))):
                    get(bb, f"{name}{'abcd'[q]}", depth + 1)
                return
        n, w, r = load_osm(path)
        nodes.update(n)
        ways.update(w)
        rels.update({x[0]: x for x in r})

    if nx * ny > 1:
        print(f"  範囲が広いので {nx}×{ny} に分けて取得")
    for j in range(ny):
        for i in range(nx):
            get((lon_min + (lon_max - lon_min) * i / nx, lat_min + (lat_max - lat_min) * j / ny,
                 lon_min + (lon_max - lon_min) * (i + 1) / nx, lat_min + (lat_max - lat_min) * (j + 1) / ny), f"{i}_{j}")
    return nodes, ways, list(rels.values())


def fetch_outer_osm(slug, south, west, north, east):
    """地図の外側の地面を描くための、主な道路・水面・緑地・線路（Overpass API）。取れなければ None"""
    key = hashlib.md5(f"{south:.4f},{west:.4f},{north:.4f},{east:.4f}".encode()).hexdigest()[:8]
    path = os.path.join(CACHE, "osm", f"{slug}_outer_{key}.osm")
    if not os.path.exists(path) or os.path.getsize(path) < 1000:
        q = f"""[out:xml][timeout:180][bbox:{south:.5f},{west:.5f},{north:.5f},{east:.5f}];
(way[highway~"^(motorway|trunk|primary|secondary|tertiary|unclassified|residential|motorway_link|trunk_link|primary_link|secondary_link)$"];
 way[railway=rail];
 way[waterway~"^(river|canal|stream|riverbank)$"];
 way[natural~"^(water|wood|scrub|grassland)$"];
 way[landuse~"^(forest|grass|meadow|farmland|recreation_ground|railway|cemetery|industrial|commercial|retail)$"];
 way[leisure~"^(park|pitch|golf_course|garden|track)$"];
 relation[type=multipolygon][natural~"^(water|wood)$"];
 relation[type=multipolygon][landuse~"^(forest|grass|meadow|farmland)$"];
 relation[type=multipolygon][leisure=park];
);
(._;>;);
out body;"""
        try:
            req = urllib.request.Request(OVERPASS, data=("data=" + urllib.parse.quote(q)).encode(),
                                         headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=240) as r:
                data = r.read()
            if b"<osm" not in data[:2000]:
                raise ValueError("OSM データではありません")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as f:
                f.write(data)
        except Exception as e:  # noqa: BLE001
            print(f"  周辺の地図データを取得できませんでした（{e}）→ 周辺は緑地だけ塗り分けます")
            return None
    try:
        return load_osm(path)
    except ET.ParseError:
        return None


def assemble_rings(lists):
    segs = [list(s) for s in lists if len(s) >= 2]
    rings = []
    while segs:
        cur = segs.pop(0)
        while cur[0] != cur[-1]:
            for k, s in enumerate(segs):
                if s[0] == cur[-1]:
                    cur += s[1:]
                    break
                if s[-1] == cur[-1]:
                    cur += s[::-1][1:]
                    break
            else:
                break
            segs.pop(k)
        if cur[0] == cur[-1] and len(cur) >= 4:
            rings.append(cur)
    return rings


def parse_num(v):
    if not v:
        return None
    m = re.search(r"-?\d+(\.\d+)?", v.replace(",", "."))
    if not m:
        return None
    x = float(m.group())
    if "ft" in v or "'" in v:
        x *= 0.3048
    return x


NAMED_COLORS = {
    "white": (238, 238, 232), "black": (45, 45, 48), "gray": (150, 150, 150), "grey": (150, 150, 150),
    "silver": (192, 192, 196), "red": (170, 60, 50), "brown": (125, 85, 60), "beige": (220, 205, 175),
    "yellow": (225, 205, 110), "blue": (90, 120, 170), "green": (100, 140, 95), "orange": (215, 130, 60),
    "pink": (220, 160, 170), "tan": (210, 180, 140), "maroon": (120, 40, 40), "darkgray": (100, 100, 100),
    "darkgrey": (100, 100, 100), "lightgray": (205, 205, 205), "lightgrey": (205, 205, 205),
}
FACADES = [(222, 220, 212), (205, 200, 190), (190, 190, 192), (232, 226, 212), (178, 172, 165),
           (214, 206, 192), (200, 205, 210), (168, 160, 150), (226, 222, 222), (186, 180, 170)]
GLASS = [(150, 172, 190), (128, 150, 170), (170, 185, 195), (140, 160, 168)]


def parse_color(v):
    if not v:
        return None
    v = v.strip().lower()
    if v in NAMED_COLORS:
        return NAMED_COLORS[v]
    m = re.fullmatch(r"#?([0-9a-f]{6}|[0-9a-f]{3})", v)
    if m:
        h = m.group(1)
        if len(h) == 3:
            h = "".join(c * 2 for c in h)
        return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))
    return None


def ring_area(pts):
    a = 0.0
    for i in range(len(pts)):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % len(pts)]
        a += x1 * y2 - x2 * y1
    return a / 2


def point_in_ring(x, y, pts):
    inside = False
    j = len(pts) - 1
    for i in range(len(pts)):
        xi, yi = pts[i]
        xj, yj = pts[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside


# ------------------------------------------------------------------ メッシュ構築
def extrude(mb: MeshBuilder, outer, holes, zmin, zmax, wall, roof, fid, windows=True):
    if ring_area(outer) < 0:
        outer = outer[::-1]
    holes = [h if ring_area(h) < 0 else h[::-1] for h in holes]
    for ring in [outer] + holes:
        u = 0.0
        n = len(ring)
        for i in range(n):
            ax, ay = ring[i]
            bx, by = ring[(i + 1) % n]
            dx, dy = bx - ax, by - ay
            L = math.hypot(dx, dy)
            if L < 1e-3:
                continue
            nrm = (dy / L, -dx / L, 0.0)
            uv = [(u, zmin), (u + L, zmin), (u + L, zmax), (u, zmax)] if windows else [(-1, -1)] * 4
            mb.quad((ax, ay, zmin), (bx, by, zmin), (bx, by, zmax), (ax, ay, zmax), nrm, wall, uv, fid)
            u += L
    # 屋根（と、浮いている部分の底面）
    flat, hole_idx = [], []
    for k, ring in enumerate([outer] + holes):
        if k:
            hole_idx.append(len(flat) // 2)
        for x, y in ring:
            flat += [x, y]
    tris = earcut(flat, hole_idx)
    pts = [(flat[2 * i], flat[2 * i + 1]) for i in range(len(flat) // 2)]
    faces = [(zmax, (0.0, 0.0, 1.0), roof)]
    if zmin > 0.3:
        faces.append((zmin, (0.0, 0.0, -1.0), wall))
    for z, nrm, c in faces:
        base = len(mb.pos)
        for x, y in pts:
            mb.vert((x, y, z), nrm, c, (-1, -1), fid)
        for t in range(0, len(tris), 3):
            a, b, cc = tris[t:t + 3]
            (x1, y1), (x2, y2), (x3, y3) = pts[a], pts[b], pts[cc]
            ccw = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1) > 0
            if ccw == (nrm[2] > 0):
                mb.idx += [base + a, base + b, base + cc]
            else:
                mb.idx += [base + a, base + cc, base + b]


def strip(mb: MeshBuilder, pts, width, z, col):
    """ポリライン → 平らな帯"""
    hw = width / 2
    for (ax, ay), (bx, by) in zip(pts, pts[1:]):
        dx, dy = bx - ax, by - ay
        L = math.hypot(dx, dy)
        if L < 1e-3:
            continue
        px, py = -dy / L * hw, dx / L * hw
        # 継ぎ目の隙間を防ぐため少し延長
        ex, ey = dx / L * hw * 0.5, dy / L * hw * 0.5
        mb.quad((ax + px - ex, ay + py - ey, z), (ax - px - ex, ay - py - ey, z),
                (bx - px + ex, by - py + ey, z), (bx + px + ex, by + py + ey, z), (0, 0, 1), col)


def elevated_deck(mb: MeshBuilder, pts, width, z, thick, col, side):
    hw = width / 2
    for (ax, ay), (bx, by) in zip(pts, pts[1:]):
        dx, dy = bx - ax, by - ay
        L = math.hypot(dx, dy)
        if L < 1e-3:
            continue
        px, py = -dy / L * hw, dx / L * hw
        A = (ax + px, ay + py); B = (ax - px, ay - py); C = (bx - px, by - py); D = (bx + px, by + py)
        mb.quad((*A, z), (*B, z), (*C, z), (*D, z), (0, 0, 1), col)
        mb.quad((*B, z - thick), (*A, z - thick), (*D, z - thick), (*C, z - thick), (0, 0, -1), side)
        nx, ny = px / hw, py / hw
        mb.quad((*A, z - thick), (*D, z - thick), (*D, z), (*A, z), (nx, ny, 0), side)
        mb.quad((*C, z - thick), (*B, z - thick), (*B, z), (*C, z), (-nx, -ny, 0), side)


class Occupancy:
    """路面に描いた横断歩道の縞の占有格子（0.25 m）。重なりを防ぐ。"""

    def __init__(self, bounds, cell=0.25):
        self.x0, self.y0 = bounds[0] - 50, bounds[1] - 50
        self.cell = cell
        self.g = np.zeros((int((bounds[3] - bounds[1] + 100) / cell) + 1,
                           int((bounds[2] - bounds[0] + 100) / cell) + 1), np.int32)

    def _ij(self, x, y):
        i = np.clip(((np.asarray(y) - self.y0) / self.cell).astype(int), 0, self.g.shape[0] - 1)
        j = np.clip(((np.asarray(x) - self.x0) / self.cell).astype(int), 0, self.g.shape[1] - 1)
        return i, j

    def taken(self, poly, owner):
        """多角形（4 点）の内側が別の owner に使われているか"""
        xs, ys = self._raster(poly)
        i, j = self._ij(xs, ys)
        v = self.g[i, j]
        return bool(((v != 0) & (v != owner)).any())

    def mark(self, poly, owner):
        xs, ys = self._raster(poly)
        i, j = self._ij(xs, ys)
        self.g[i, j] = owner

    def _raster(self, poly):
        P = np.array(poly)
        x0, y0 = P.min(0)
        x1, y1 = P.max(0)
        gx, gy = np.meshgrid(np.arange(x0, x1 + self.cell, self.cell), np.arange(y0, y1 + self.cell, self.cell))
        gx, gy = gx.ravel(), gy.ravel()
        inside = np.ones(len(gx), bool)
        n = len(P)
        for k in range(n):  # 凸多角形の内側判定
            ax, ay = P[k]
            bx, by = P[(k + 1) % n]
            inside &= (bx - ax) * (gy - ay) - (by - ay) * (gx - ax) >= -1e-6
        if not inside.any():
            c = P.mean(0)
            return np.array([c[0]]), np.array([c[1]])
        return gx[inside], gy[inside]


def at_ground(t):
    """地上にある面か（地下街の広場・建物の中・高架の上の面は、地面には描かない）"""
    if t.get("tunnel", "no") != "no" or t.get("indoor", "no") != "no" or t.get("location") in ("underground", "indoor"):
        return False
    for k in ("layer", "level"):
        v = parse_num(str(t.get(k) or "0").split(";")[0])
        if v and (v < 0 or k == "layer"):
            return False
    return True


def level_water(xs, ys, Z, scene, drop=0.3):
    """池・川の下の地形を、なめらかな水面の高さにならす（標高データの細かなでこぼこで、水面が波打たないように）。
    水面の高さ = まわり 12 m でいちばん低い所を、水面に沿って 20 m ほどの幅でならした値 − drop。
    橋・道の下はそのまま。Z を書き換え、ならした格子点の数を返す"""
    h, w = Z.shape
    sx, sy = float(xs[1] - xs[0]), float(ys[1] - ys[0])
    cv = ground_model.Canvas((xs[0] - sx / 2, ys[0] - sy / 2, xs[-1] + sx / 2, ys[-1] + sy / 2), w, h, base=0, color=(0, 0, 0))
    black = (0, 0, 0)
    for _z, ring, holes, mat, _c in scene["zones"]:
        if mat == ground_model.WATER:
            cv.fill(ring, holes, 1, black)
    for pts, wd in scene["waters"]:
        cv.line(pts, max(wd, sx), 1, black)
    for pts, wd, _m in list(scene["roads"]) + list(scene.get("roads_sv", ())):
        cv.line(pts, wd + sx, 0, black)
    for pts, _wd, site in scene.get("bridges") or ():
        cv.line(pts, site + sx, 0, black)
    W = cv.mat[::-1] > 0                           # 絵は北が上、地形の格子は南から
    if not W.any():
        return 0
    Zf = Z.astype(np.float32)
    low = cv2.erode(Zf, np.ones((3, 3), np.uint8), borderType=cv2.BORDER_REPLICATE)
    k = 5.0                                         # ならす幅（格子の数。4 m の格子で 20 m）
    wf = W.astype(np.float32)
    num = cv2.GaussianBlur(low * wf, (0, 0), k, borderType=cv2.BORDER_REPLICATE)
    den = cv2.GaussianBlur(wf, (0, 0), k, borderType=cv2.BORDER_REPLICATE)
    level = num / np.maximum(den, 1e-6) - drop
    Z[W] = level[W]
    return int(W.sum())


def mark_low_bridges(ways, nodes, proj):
    """川や水路をまたぐ短い橋（つながっている橋を合わせて 60 m まで、両端が地上の道）を、地上の道として扱う。
    高架として持ち上げると、板が空中に浮いてしまうため。タグ bridge・layer を外して tm3d:bridge を付ける → 本数"""
    def lay(t):
        return parse_num(str(t.get("layer") or "0")) or 0
    use = {}
    for wid, (refs, t) in ways.items():
        if t.get("highway"):
            for r in refs:
                use.setdefault(r, []).append(wid)
    br = {wid for wid, (refs, t) in ways.items()
          if t.get("highway") and t.get("highway") != "steps" and t.get("bridge", "no") != "no"
          and len(refs) >= 2 and all(r in nodes for r in refs)}
    seen, n = set(), 0
    for w0 in br:
        if w0 in seen:
            continue
        group, stack, low = [], [w0], True
        seen.add(w0)
        while stack:                                   # つながっている橋をまとめる
            w = stack.pop()
            group.append(w)
            refs = ways[w][0]
            for r in (refs[0], refs[-1]):
                for w2 in use.get(r, ()):
                    if w2 in br:
                        if w2 not in seen:
                            seen.add(w2)
                            stack.append(w2)
                    elif ways[w2][1].get("highway") == "steps" or lay(ways[w2][1]) >= 1:
                        low = False                    # 階段や高架につながる橋（歩道橋・立体交差）は高架のまま
        total = 0.0
        for w in group:
            pts = [proj.local(nodes[r][0], nodes[r][1]) for r in ways[w][0]]
            total += sum(math.dist(a, b) for a, b in zip(pts, pts[1:]))
        if not low or total > 60.0:
            continue
        for w in group:
            t = ways[w][1]
            t["tm3d:bridge"] = t.get("bridge", "yes")
            t["bridge"] = "no"
            t.pop("layer", None)
            n += 1
    return n


def crosswalk_runs(pts, width, asphalt, photo=None):
    """横断歩道 1 本 → (写真で確認できた割合, [縞のまとまり])。
    まとまり = {"c": 中心, "u": 渡る向き, "n": 幅の向き, "hl": 渡る向きの半分の長さ, "hw": 幅の半分, "bars": [縞の中心（c からの距離）]}
    縞は車道の上だけに描く（歩道や中央分離帯の上には描かない）。縞の長さは 1 本の横断歩道でそろえる:
    写真で白く写っている範囲がはっきりしていればその幅、なければ OSM の幅"""
    P = np.asarray(pts, float)
    segs = []
    ch = P[-1] - P[0]
    Lc = float(np.hypot(*ch))
    if Lc >= 2.0:
        u = ch / Lc
        if float(np.abs((P - P[0]) @ np.array([-u[1], u[0]])).max()) < 1.2:       # ほぼまっすぐ → 1 本の直線として扱う
            segs = [(P[0], u, Lc)]
    if not segs:
        for a, b in zip(P, P[1:]):
            L = float(np.hypot(*(b - a)))
            if L >= 3.0:
                segs.append((a, (b - a) / L, L))
    best, out = 0.0, []
    for o, u, L in segs:
        nrm = np.array([-u[1], u[0]])
        ts = np.arange(0.525, L - 0.525 + 1e-6, 0.9)
        if len(ts) < 3:
            continue
        C = o[None, :] + ts[:, None] * u[None, :]
        a, b = -width / 2, width / 2
        if photo is not None:
            span = width * 1.3
            k = max(2, int(round(span / 0.5)))
            step = span / k
            offs = (np.arange(k) + 0.5) * step - span / 2
            ins = np.asarray(photo(C[:, None, 0] + offs[None, :] * nrm[0], C[:, None, 1] + offs[None, :] * nrm[1])) > 0
            rows = np.asarray(asphalt(C[:, 0], C[:, 1]))
            if rows.sum() >= 3:
                ratio = float(ins[rows][:, np.abs(offs) <= width / 2].mean())
                best = max(best, ratio)
                if ratio >= 0.3:
                    good = ins[rows].mean(0) >= 0.5
                    i0 = i1 = bi = -1
                    for i in range(k + 1):                      # いちばん長い連続した範囲
                        if i < k and good[i]:
                            bi = i if bi < 0 else bi
                        elif bi >= 0:
                            if i1 < 0 or i - bi > i1 - i0 + 1:
                                i0, i1 = bi, i - 1
                            bi = -1
                    if i1 >= 0 and (i1 - i0 + 1) * step >= 2.0:
                        a, b = offs[i0] - step / 2, offs[i1] + step / 2
        hits = sum(np.asarray(asphalt(C[:, 0] + nrm[0] * q, C[:, 1] + nrm[1] * q)).astype(int)
                   for q in (a + (b - a) * 0.2, (a + b) / 2, a + (b - a) * 0.8))
        on = hits >= 2
        for i in range(1, len(on) - 1):                         # 1 本だけ抜けたところは埋める
            if not on[i] and on[i - 1] and on[i + 1]:
                on[i] = True
        i = 0
        while i < len(on):
            if not on[i]:
                i += 1
                continue
            j = i
            while j + 1 < len(on) and on[j + 1]:
                j += 1
            if j - i + 1 >= 3:
                tc = (ts[i] + ts[j]) / 2
                c = o + u * tc + nrm * (a + b) / 2
                out.append({"c": (float(c[0]), float(c[1])), "u": (float(u[0]), float(u[1])),
                            "n": (float(nrm[0]), float(nrm[1])), "hl": float((ts[j] - ts[i]) / 2 + 0.225),
                            "hw": float((b - a) / 2), "bars": [float(ts[m] - tc) for m in range(i, j + 1)]})
            i = j + 1
    return best, out


def crosswalk_draw(mb: MeshBuilder, run, z=0.07):
    """縞を描く（地面の起伏に沿うよう、長い縞は 2.5 m ごとに分ける）"""
    white = (240, 240, 236, 255)
    (cx, cy), (ux, uy), (nx, ny), hw = run["c"], run["u"], run["n"], run["hw"]
    k = max(1, int(math.ceil(2 * hw / 2.5)))
    for t in run["bars"]:
        for i in range(k):
            v0, v1 = -hw + 2 * hw * i / k, -hw + 2 * hw * (i + 1) / k
            q = [(t - 0.225, v0), (t + 0.225, v0), (t + 0.225, v1), (t - 0.225, v1)]
            mb.quad(*[(cx + ux * s + nx * v, cy + uy * s + ny * v, z) for s, v in q], (0, 0, 1), white)


def crosswalk_plan(pts, width, inside=None):
    """横断歩道の縞を 0.5 m の小片に分けて計画する。
    返り値: (写真で確認できた割合, 小片リスト[(縞番号, 幅方向の番号, 4 頂点)])
    写真で白く写っている範囲（OSM の幅の 1.3 倍まで探す）があればそこだけ、なければ OSM の幅どおり。"""
    stripes = []
    for (ax, ay), (bx, by) in zip(pts, pts[1:]):
        dx, dy = bx - ax, by - ay
        L = math.hypot(dx, dy)
        if L < 1.5:
            continue
        ux, uy = dx / L, dy / L
        t = 0.45
        while t + 0.45 < L - 0.3:
            sx, sy = ax + ux * t, ay + uy * t
            stripes.append((sx, sy, sx + ux * 0.45, sy + uy * 0.45, -uy, ux))
            t += 0.9
    if not stripes:
        return 0.0, []
    span = width * 1.3
    n = max(2, int(round(span / 0.5)))
    step = span / n
    offs = (np.arange(n) + 0.5) * step - span / 2
    core = np.abs(offs) <= width / 2
    use = np.tile(core, (len(stripes), 1))
    ratio = 0.0
    if inside is not None:
        P = np.array([[(p[0] + p[2]) / 2 + p[4] * o, (p[1] + p[3]) / 2 + p[5] * o] for p in stripes for o in offs])
        ins = inside(P[:, 0], P[:, 1]).reshape(len(stripes), n)
        ratio = float(ins[:, core].mean())
        if ratio >= 0.2:
            use = ins
    pieces = []
    for si, (sx, sy, ex, ey, qx, qy) in enumerate(stripes):
        for k in range(n):
            if use[si, k]:
                a, b = offs[k] - step / 2, offs[k] + step / 2
                pieces.append((si, k, [(sx + qx * b, sy + qy * b), (sx + qx * a, sy + qy * a),
                                       (ex + qx * a, ey + qy * a), (ex + qx * b, ey + qy * b)]))
    return ratio, pieces


def crosswalk_emit(mb: MeshBuilder, pieces, z):
    """小片をつなげて縞を描く（同じ縞で隣り合う小片は 1 枚にまとめる）"""
    white = (240, 240, 236, 255)
    pieces = sorted(pieces, key=lambda p: (p[0], p[1]))
    k = 0
    while k < len(pieces):
        si, kk, poly = pieces[k]
        j = k
        while j + 1 < len(pieces) and pieces[j + 1][0] == si and pieces[j + 1][1] == pieces[j][1] + 1:
            j += 1
        last = pieces[j][2]
        # poly: [b側始点, a側始点, a側終点, b側終点]（a < b）→ 最初の小片の a 側と最後の小片の b 側
        A0, A1 = poly[1], poly[2]
        B0, B1 = last[0], last[3]
        mb.quad((*B0, z), (*A0, z), (*A1, z), (*B1, z), (0, 0, 1), white)
        k = j + 1


def prism(mb: MeshBuilder, base, top, z0, z1, side, cap):
    """底面 base・上面 top（いずれも反時計回りの 4 点）を持つ角錐台。底面は描かない。"""
    n = len(base)
    for i in range(n):
        a, b = base[i], base[(i + 1) % n]
        c, d = top[(i + 1) % n], top[i]
        A, B, C = np.array([*a, z0]), np.array([*b, z0]), np.array([*c, z1])
        nrm = np.cross(B - A, C - A)
        nrm = tuple(nrm / (np.linalg.norm(nrm) + 1e-9))
        mb.quad((*a, z0), (*b, z0), (*c, z1), (*d, z1), nrm, side)
    i0 = [mb.vert((*p, z1), (0, 0, 1), cap) for p in top]
    mb.idx += [i0[0], i0[1], i0[2], i0[0], i0[2], i0[3]]


def vehicle(mb: MeshBuilder, x, y, heading, length, width, color):
    """航空写真から読み取った車を簡易 3D モデルにする（乗用車／トラック・バン／バス）"""
    c, s_ = math.cos(heading), math.sin(heading)

    def rect(l0, l1, w):  # 車の前後方向 l0..l1、幅 w の長方形（反時計回り）
        pts = [(l0, -w / 2), (l1, -w / 2), (l1, w / 2), (l0, w / 2)]
        return [(x + u * c - v * s_, y + u * s_ + v * c) for u, v in pts]

    body = tuple(int(min(255, ch * 1.08 + 6)) for ch in color) + (255,)
    glass = (38, 46, 56, 255)
    tire = (28, 28, 30, 255)
    if length < 5.6:  # 乗用車
        L, W = min(max(length, 3.8), 4.9), min(max(width, 1.65), 1.9)
        prism(mb, rect(-L / 2 + 0.35, L / 2 - 0.35, W - 0.1), rect(-L / 2 + 0.35, L / 2 - 0.35, W - 0.1), 0, 0.32, tire, tire)
        prism(mb, rect(-L / 2, L / 2, W), rect(-L / 2 + 0.05, L / 2 - 0.1, W - 0.04), 0.3, 0.95, body, body)
        prism(mb, rect(-L * 0.32, L * 0.22, W - 0.12), rect(-L * 0.25, L * 0.08, W - 0.36), 0.95, 1.48, glass, body)
    elif length < 8.8:  # バン・トラック
        L, W = min(length, 8.5), min(max(width, 1.8), 2.45)
        prism(mb, rect(-L / 2 + 0.5, L / 2 - 0.5, W - 0.15), rect(-L / 2 + 0.5, L / 2 - 0.5, W - 0.15), 0, 0.45, tire, tire)
        prism(mb, rect(-L / 2, L / 2 - 1.9, W), rect(-L / 2, L / 2 - 1.9, W), 0.45, 2.6, body, body)
        prism(mb, rect(L / 2 - 1.9, L / 2, W - 0.05), rect(L / 2 - 1.9, L / 2 - 0.25, W - 0.05), 0.45, 1.5, body, body)
        prism(mb, rect(L / 2 - 1.9, L / 2 - 0.25, W - 0.05), rect(L / 2 - 1.9, L / 2 - 0.55, W - 0.1), 1.5, 2.3, glass, body)
    else:  # バス
        L, W = min(length, 12.0), min(max(width, 2.3), 2.5)
        prism(mb, rect(-L / 2 + 0.8, L / 2 - 0.8, W - 0.2), rect(-L / 2 + 0.8, L / 2 - 0.8, W - 0.2), 0, 0.5, tire, tire)
        prism(mb, rect(-L / 2, L / 2, W), rect(-L / 2, L / 2, W), 0.5, 1.55, body, body)
        prism(mb, rect(-L / 2, L / 2, W), rect(-L / 2, L / 2, W), 1.55, 2.55, glass, glass)
        prism(mb, rect(-L / 2, L / 2, W), rect(-L / 2 + 0.1, L / 2 - 0.1, W - 0.05), 2.55, 3.1, body, body)


def marking(mb: MeshBuilder, x, y, heading, length, width, color, z=0.07):
    c, s_ = math.cos(heading), math.sin(heading)
    hl, hw = length / 2, width / 2
    pts = [(x + u * c - v * s_, y + u * s_ + v * c, z) for u, v in ((-hl, -hw), (hl, -hw), (hl, hw), (-hl, hw))]
    mb.quad(*pts, (0, 0, 1), (*color, 255))


def _icosphere():
    t = (1 + 5 ** 0.5) / 2
    V = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
         (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    F = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6),
         (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10),
         (8, 6, 7), (9, 8, 1)]
    V = [np.array(v, float) / np.linalg.norm(v) for v in V]
    mid = {}

    def m(a, b):
        k = (min(a, b), max(a, b))
        if k not in mid:
            v = V[a] + V[b]
            V.append(v / np.linalg.norm(v))
            mid[k] = len(V) - 1
        return mid[k]
    F2 = []
    for a, b, c in F:
        ab, bc, ca = m(a, b), m(b, c), m(c, a)
        F2 += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
    return np.array(V), F2


ICO_V, ICO_F = _icosphere()
LEAF_COLORS = [(62, 112, 52), (78, 128, 60), (55, 100, 58), (88, 134, 66), (70, 118, 48), (96, 140, 74)]


def night_lightmap(bounds, lamps, ground, res=1.0):
    """夜の地面・壁を照らす光を、地図全体を覆う画像（RGB = 光の色と強さ、A = 地面の高さ）に焼き込む"""
    x0, y0, x1, y1 = bounds
    W, H = int((x1 - x0) / res) + 1, int((y1 - y0) / res) + 1
    acc = np.zeros((H, W, 3), np.float32)
    groups = {}
    for x, y, sigma, inten, col in lamps:
        groups.setdefault(sigma, []).append((x, y, inten, col))
    for sigma, items in groups.items():
        imp = np.zeros((H, W, 3), np.float32)
        sp = sigma / res
        k = 2 * math.pi * sp * sp
        for x, y, inten, col in items:
            u, v = int((x - x0) / res), int((y1 - y) / res)
            if 0 <= u < W and 0 <= v < H:
                imp[v, u] += np.array(col, np.float32) / 255 * inten * k
        acc += cv2.GaussianBlur(imp, (0, 0), sp)
    xs = x0 + (np.arange(W) + 0.5) * res
    ys = y1 - (np.arange(H) + 0.5) * res
    G = np.empty((H, W), float)
    for i in range(0, H, 96):
        X, Y = np.meshgrid(xs, ys[i:i+96])
        G[i:i+96] = ground(X.ravel(), Y.ravel()).reshape(X.shape)
    rgba = np.zeros((H, W, 4), np.uint8)
    rgba[..., :3] = np.clip(np.sqrt(np.clip(acc / 2.0, 0, 1)) * 255, 0, 255)   # √ で暗部の階調を保つ
    rgba[..., 3] = np.clip((G + 30) * 4, 0, 255)
    buf = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buf, "PNG", optimize=True)
    return buf.getvalue()


# ------------------------------------------------------------------ PLATEAU
def enhance_facade(data: bytes) -> bytes:
    """PLATEAU の壁面写真（斜め航空写真から切り出したもの）を鮮明に・色鮮やかにする"""
    img = np.array(Image.open(io.BytesIO(data)).convert("RGB"))
    # 写真のない面に使われている一様な灰色は、そのまま残す（補正でむらが出ないように）
    q = img[::7, ::7].reshape(-1, 3)
    vals, cnt = np.unique(q, axis=0, return_counts=True)
    fill = vals[cnt.argmax()]
    keep = (np.abs(img.astype(np.int16) - fill).max(2) <= 2)
    out = road_vision.deblur(img, sigma=0.8, iters=8, strength=0.55)
    lab = cv2.cvtColor(out, cv2.COLOR_RGB2LAB)
    L = lab[..., 0]
    lab[..., 0] = cv2.addWeighted(cv2.createCLAHE(clipLimit=1.8, tileGridSize=(32, 32)).apply(L), 0.7, L, 0.3, 0)
    for c in (1, 2):  # 彩度 1.28 倍
        lab[..., c] = np.clip((lab[..., c].astype(np.float32) - 128) * 1.28 + 128, 0, 255).astype(np.uint8)
    out = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    out = cv2.addWeighted(out, 1.45, cv2.GaussianBlur(out, (0, 0), 1.1), -0.45, 0)
    out[keep] = img[keep]
    buf = io.BytesIO()
    Image.fromarray(out).save(buf, "WEBP", quality=88, method=5)
    return buf.getvalue()


def plateau_meshes(tiles, proj, origin_alt, ground, bounds, features, textures, name_lookup=None, raw=None):
    """PLATEAU タイル群 → (写真テクスチャ付きの建物メッシュ, テクスチャのない建物の素材)
    raw にリストを渡すと、写真付きの建物はメッシュにせず素材のまま raw に入れる（写真から読み取ったモデルに作り直す用）
    テクスチャのない建物（箱の形）は、用途の分類が済んでから detail_plain() で細部を付ける"""
    R = plateau.enu_rotation(proj.lat0, proj.lon0)
    # 1) ローカル座標へ
    for t in tiles:
        for pr in t["prims"]:
            lat, lon, h = plateau.ecef_to_geodetic(*pr["ecef"].T)
            pr["x"] = (lon - proj.lon0) * proj.kx
            pr["y"] = (lat - proj.lat0) * proj.ky
            pr["h"] = h
    # 2) 楕円体高 → 標高：建物の最下点と地形が一致するようジオイド高を推定
    diffs = []
    per_tile_batches = []
    for t in tiles:
        acc = {}
        for pr in t["prims"]:
            for b in np.unique(pr["batch"]):
                m = pr["batch"] == b
                a = acc.setdefault(int(b), [np.inf, 0.0, 0.0, 0])
                a[0] = min(a[0], pr["h"][m].min())
                a[1] += pr["x"][m].sum(); a[2] += pr["y"][m].sum(); a[3] += int(m.sum())
        per_tile_batches.append(acc)
        for b, (hmin, sx, sy, n) in acc.items():
            cx, cy = sx / n, sy / n
            diffs.append(hmin - (float(ground(cx, cy)) + origin_alt))
    geoid = float(np.median(diffs)) if diffs else 36.7
    print(f"  推定ジオイド高 {geoid:.2f} m（楕円体高 → 標高）")
    x0, y0, x1, y1 = bounds
    plain_parts = []
    meshes = []
    tex_fids = set()
    next_tex = max(textures) + 1 if textures else 1
    for ti, (t, acc) in enumerate(zip(tiles, per_tile_batches)):
        fid_of = {}
        for b, (hmin, sx, sy, n) in acc.items():
            cx, cy = sx / n, sy / n
            if not (x0 <= cx <= x1 and y0 <= cy <= y1):
                continue
            at = plateau.info(t["batch"], b)
            fid = len(features) + 1
            fid_of[b] = fid
            name = at["name"] or (name_lookup(cx, cy) if name_lookup else "") or ""
            hb = None
            if at["height"] is not None:
                try:
                    hb = round(float(at["height"]), 1)
                except (TypeError, ValueError):
                    hb = None
            features.append({"id": fid, "kind": "building", "name": name, "height": hb,
                             "levels": at["levels"], "source": "PLATEAU", "light": at["light"],
                             "tags": at["tags"], "_c": (round(cx, 1), round(cy, 1))})
        if not fid_of:
            continue
        lut = np.zeros(max(acc) + 2, np.uint32)
        for b, f in fid_of.items():
            lut[b] = f
        tex_id = 0
        for pr in t["prims"]:
            fv = lut[np.clip(pr["batch"], 0, len(lut) - 1)]
            faces = pr["faces"][fv[pr["faces"][:, 0]] > 0]
            if not len(faces):
                continue
            used, inv = np.unique(faces.reshape(-1), return_inverse=True)
            pos = np.c_[pr["x"][used], pr["y"][used], pr["h"][used] - geoid - origin_alt].astype(np.float32)
            nor = (pr["normal"][used] @ R.T).astype(np.float32) if pr["normal"] is not None else None
            idx = inv.astype(np.uint32)
            feat = fv[used]
            if pr["uv"] is not None and t["image"] and raw is not None:
                raw.append({"ti": ti, "pos": pos, "idx": idx, "nor": nor, "uv": pr["uv"][used], "feat": feat,
                            "image": t["image"]})
                tex_fids.update(np.unique(feat).tolist())
            elif pr["uv"] is not None and t["image"]:
                if not tex_id:
                    mime, data = t["image"]
                    tex_id = next_tex
                    textures[tex_id] = (TEX_WEBP, enhance_facade(bytes(data)))
                    next_tex += 1
                meshes.append(Mesh(f"建物テクスチャ {ti}", LAYER_BUILDING, pos, idx, nor, None,
                                   pr["uv"][used], feat, tex_id))
                tex_fids.update(np.unique(feat).tolist())
            else:
                plain_parts.append((pos, nor, idx, feat))
    plain = None
    if plain_parts:
        P, Nn, I, F, off = [], [], [], [], 0
        for pos, nor, idx, feat in plain_parts:
            P.append(pos); Nn.append(nor if nor is not None else np.tile([0, 0, 1], (len(pos), 1)))
            I.append(idx + off); F.append(feat); off += len(pos)
        plain = (np.concatenate(P), np.concatenate(Nn).astype(np.float32), np.concatenate(I).astype(np.uint32),
                 np.concatenate(F), tex_fids)
    return meshes, plain


def detail_plain(plain, features):
    """テクスチャのない箱の建物に、屋根・パラペット・塔屋・屋上設備・ベランダを付ける
    → (建物メッシュ, 看板を付ける壁だけのメッシュ, 建物の輪郭 {id: 輪}, 統計)"""
    P, Nn, I, F, tex_fids = plain
    P2, N2, C2, F2, I2, foot, st = buildings.detail(P, Nn, I, F, {f["id"]: f for f in features}, tex_fids)
    uvs = np.full((len(P2), 2), -1, np.float32)
    mesh = Mesh("建物（屋根・屋上・ベランダつき）", LAYER_BUILDING, P2, I2, N2, C2, uvs, F2)
    tri = I2.reshape(-1, 3)
    walls = Mesh("壁", LAYER_BUILDING, P2, tri[C2[tri[:, 0], 3] == 255].reshape(-1), N2, None, None, F2)
    return mesh, walls, foot, st


# ------------------------------------------------------------------ 建物情報を OpenStreetMap で補う
TENANT_KEYS = ("shop", "amenity", "office", "tourism", "leisure", "healthcare", "craft")
TENANT_JA = {"restaurant": "飲食店", "cafe": "カフェ", "fast_food": "ファストフード", "bar": "バー", "pub": "居酒屋",
             "izakaya": "居酒屋", "nightclub": "ナイトクラブ", "karaoke_box": "カラオケ", "bank": "銀行", "atm": "ATM",
             "pharmacy": "薬局", "clinic": "診療所", "dentist": "歯科", "hospital": "病院", "hotel": "ホテル",
             "convenience": "コンビニ", "clothes": "衣料品", "supermarket": "スーパー", "department_store": "百貨店",
             "books": "書店", "electronics": "家電", "cosmetics": "化粧品", "hairdresser": "美容院", "beauty": "エステ",
             "post_office": "郵便局", "police": "警察", "school": "学校", "university": "大学", "library": "図書館",
             "theatre": "劇場", "cinema": "映画館", "museum": "博物館・美術館", "company": "会社", "parking": "駐車場",
             "car_rental": "レンタカー", "travel_agency": "旅行代理店", "mobile_phone": "携帯電話", "shoes": "靴",
             "jewelry": "宝飾品", "bakery": "パン", "confectionery": "菓子", "alcohol": "酒店", "optician": "眼鏡",
             "gift": "土産物", "ice_cream": "アイスクリーム", "fitness_centre": "フィットネス", "place_of_worship": "寺社・教会",
             "guest_house": "ゲストハウス", "hostel": "ホステル", "apartment": "アパートメント", "townhall": "役所",
             "community_centre": "公民館", "kindergarten": "幼稚園", "events_venue": "イベント会場", "arts_centre": "文化施設"}
OSM_BUILDING_JA = {"apartments": "集合住宅", "residential": "住宅", "house": "戸建住宅", "commercial": "商業ビル",
                   "retail": "商業施設", "office": "オフィスビル", "hotel": "ホテル", "hospital": "病院",
                   "school": "学校", "university": "大学", "train_station": "駅舎", "public": "公共施設",
                   "government": "官公庁", "civic": "公共施設", "parking": "立体駐車場", "church": "教会",
                   "temple": "寺院", "shrine": "神社", "warehouse": "倉庫", "industrial": "工場", "dormitory": "寮"}
OSM_LIGHT = {"apartments": 4, "residential": 4, "house": 4, "dormitory": 4, "office": 1, "commercial": 1,
             "retail": 2, "hotel": 3, "hospital": 6, "school": 5, "university": 5, "public": 5, "government": 5,
             "civic": 5, "train_station": 9, "transportation": 9, "parking": 8, "warehouse": 8, "industrial": 8}


def enrich_features(features, items, nodes, proj):
    """PLATEAU の建物に、OSM の建物の情報・入居している店舗や施設・最寄り駅を加える"""
    grid = {}
    blds = [it for it in items if it["kind"] == "building"]
    for k, it in enumerate(blds):
        r = np.array(it["outer"])
        bb = (r[:, 0].min(), r[:, 1].min(), r[:, 0].max(), r[:, 1].max())
        it["_bb"] = bb
        for gx in range(int(bb[0] // 40), int(bb[2] // 40) + 1):
            for gy in range(int(bb[1] // 40), int(bb[3] // 40) + 1):
                grid.setdefault((gx, gy), []).append(k)

    def find(x, y):
        best = None
        for k in grid.get((int(x // 40), int(y // 40)), ()):
            bb = blds[k]["_bb"]
            if bb[0] <= x <= bb[2] and bb[1] <= y <= bb[3] and point_in_ring(x, y, blds[k]["outer"]):
                area = (bb[2] - bb[0]) * (bb[3] - bb[1])
                if best is None or area < best[0]:
                    best = (area, k)
        return best[1] if best else None
    tenants, stations = {}, []
    for nid, (lat, lon, t) in nodes.items():
        nm = t.get("name:ja") or t.get("name")
        if not nm:
            continue
        x, y = proj.local(lat, lon)
        if t.get("railway") == "station" or (t.get("public_transport") == "station" and t.get("railway")):
            stations.append((x, y, nm if nm.endswith("駅") else nm + "駅"))
        kk = next((k for k in TENANT_KEYS if t.get(k) and t.get(k) not in ("yes", "bench", "waste_basket", "vending_machine",
                                                                            "bicycle_parking", "parking_entrance")), None)
        if not kk:
            continue
        k = find(x, y)
        if k is not None:
            v = t[kk]
            tenants.setdefault(k, []).append((nm, TENANT_JA.get(v, v), kk, v))
    n_ten = n_cls = 0
    for f in features:
        c = f.pop("_c", None)
        if not c:
            continue
        tags = f["tags"]
        k = find(*c)
        if k is not None:
            t = blds[k]["tags"]
            b = t.get("building")
            if b and b != "yes":
                tags["建物の種類"] = OSM_BUILDING_JA.get(b, b)
            addr = t.get("addr:full") or "".join(t.get(x_, "") for x_ in ("addr:province", "addr:city", "addr:quarter",
                                                                         "addr:neighbourhood", "addr:block_number", "addr:housenumber"))
            if addr and "住所" not in tags:
                tags["住所"] = addr
            for key, label in (("name:en", "英語名"), ("operator", "管理・運営"), ("website", "Web サイト"),
                               ("opening_hours", "営業時間"), ("start_date", "開業・竣工"), ("architect", "設計")):
                if t.get(key):
                    tags[label] = t[key]
            tl = tenants.get(k, [])
            if tl:
                n_ten += 1
                seen, lst = set(), []
                for nm, ja, _kk, _v in tl:
                    if nm in seen:
                        continue
                    seen.add(nm)
                    lst.append(f"{nm}（{ja}）")
                tags["入居している店舗・施設"] = "、".join(lst[:14]) + (f" ほか {len(lst) - 14} 件" if len(lst) > 14 else "")
                tags["店舗・施設の数"] = f"{len(lst)} 件"
            if not f.get("light"):
                cls = OSM_LIGHT.get(b, 0)
                if not cls and tl:
                    kinds = [v for _n, _j, _kk, v in tl]
                    if any(v in ("hotel", "hostel", "guest_house") for v in kinds):
                        cls = 3
                    elif sum(v in ("bar", "pub", "nightclub", "karaoke_box", "izakaya", "restaurant") for v in kinds) >= 3:
                        cls = 7
                    elif sum(kk_ == "shop" for _n, _j, kk_, _v in tl) >= 2:
                        cls = 2
                    elif any(kk_ == "office" for _n, _j, kk_, _v in tl):
                        cls = 1
                if cls:
                    f["light"] = cls
                    n_cls += 1
        if stations:
            d, nm = min((math.hypot(sx - c[0], sy - c[1]), snm) for sx, sy, snm in stations)
            if d < 1500:
                tags["最寄り駅"] = f"{nm}（約 {d:.0f} m・徒歩 {max(1, round(d / 80))} 分）"
        if f.get("light"):
            tags["夜の明かり"] = plateau.LIGHT_CLASSES[f["light"]]
    print(f"  建物情報: OSM の店舗・施設を {n_ten} 棟に追加 / 用途不明のうち {n_cls} 棟を分類 / 駅 {len(stations)} か所")


# ------------------------------------------------------------------ 本体
def build(region_path):
    # 巨大な地物・画像の作業領域は圧縮・書き出しの前に解放する。
    tm, out = _assemble(region_path)
    print("書き出し")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if os.path.exists(out):  # ビューアで置いたピンは作り直しても残す
        try:
            tm.pins = TM3DFile.load(out).pins
            if tm.pins:
                print(f"  既存のピン {len(tm.pins)} 件を引き継ぎ")
        except Exception as e:  # noqa: BLE001
            print(f"  既存ファイルのピンを読めませんでした: {e}")
    tm.save(out)
    print(f"  → {out} ({os.path.getsize(out) / 1e6:.2f} MB)")
    return out


def _assemble(region_path):
    if os.environ.get("TM3D_TRACE"):      # 調査用: 一定時間ごとに「いま実行中の場所」をファイルへ書き出す
        import faulthandler
        faulthandler.dump_traceback_later(60, repeat=True, file=open(os.environ["TM3D_TRACE"], "w"))
    with open(region_path, encoding="utf-8") as f:
        reg = json.load(f)
    lat0, lon0 = reg["origin"]
    proj = Proj(lat0, lon0)
    lon_min, lat_min, lon_max, lat_max = reg["osm_bbox"]
    slug = os.path.splitext(os.path.basename(region_path))[0]

    print("[1/5] OpenStreetMap データ取得")
    nodes, ways, rels = fetch_osm(slug, reg["osm_bbox"])
    print(f"  ノード {len(nodes):,} / ウェイ {len(ways):,} / リレーション {len(rels):,}")
    n_low = mark_low_bridges(ways, nodes, proj)
    if n_low:
        print(f"  川をまたぐ短い橋 {n_low} 本を、地上の道として扱う")

    # 測量にもとづく道路の敷地（PLATEAU 道路 LOD1）: 車道の幅と歩道を、推定ではなく実測の道路端から決める
    sv, luse_zones, luse_parking = None, [], {}
    ob = reg["osm_bbox"]
    if reg.get("plateau_tran_mvt"):
        url = reg["plateau_tran_mvt"]
        sx0, sy0 = proj.local(ob[1], ob[0])
        sx1, sy1 = proj.local(ob[3], ob[2])
        sv = road_survey.Survey((sx0 - 60, sy0 - 60, sx1 + 60, sy1 + 60), 0.5)
        cdir = os.path.join(CACHE, "plateau_mvt", url.split("/{z}")[0].rstrip("/").split("/")[-1])
        for tx, ty, data in road_survey.tiles(url, cdir, ob, 16, cached, log=print):
            sv.add_roads(data, tx, ty, 16, proj)
        sv.finish()

        def half_width(t, hw):
            w = streets._width(t, hw, streets._lanes(t, hw))
            return (min(w, 4.5) if hw == "service" else w) / 2
        st = road_survey.apply_to_ways(sv, ways, nodes, proj, streets.DRIVE, half_width)
        dws = st.pop("dw")
        tot = sum(L for _d, L in dws) or 1.0
        print(f"  道路の測量データ（PLATEAU）: 道路の面 {sv.n_poly:,} 枚・{sv.area_ha:.0f} ha / 車道 {st['ways']:,} 本のうち "
              f"{st['measured']:,} 本（{st['km']:.0f} km）を実測の幅に（歩道つき {st['two_side']}・片側だけ {st['one_side']}・"
              f"歩道なし {st['narrow']}・歩行者道 {st['ped']}）/ 車道の幅の修正は平均 {sum(abs(d) * L for d, L in dws) / tot:.1f} m")
    if reg.get("plateau_luse_mvt") and reg.get("ground", "model") != "photo":
        url = reg["plateau_luse_mvt"]
        cdir = os.path.join(CACHE, "plateau_mvt", url.split("/{z}")[0].rstrip("/").split("/")[-1])
        GM = ground_model
        style = {"parking": (GM.PARKING, GM.COLOR[GM.PARKING]), "vacant": (GM.GRAVEL, (150, 144, 130)),
                 "yard": (GM.GRAVEL, GM.COLOR[GM.GRAVEL]), "sport": (GM.SOIL, GM.COLOR[GM.SOIL]),
                 "lane": (GM.PARKING, GM.COLOR[GM.ASPHALT])}
        n_kind = {}
        for tx, ty, data in road_survey.tiles(url, cdir, ob, 16, cached, log=print):
            for kind, gid, outer, holes in road_survey.land_use(data, tx, ty, 16, proj):
                a_m2 = road_survey.ring_area_m2(outer)
                if a_m2 < 20:
                    continue
                mat_, col_ = style[kind]
                luse_zones.append((12, outer, holes, mat_, col_))
                n_kind[kind] = n_kind.get(kind, 0) + 1
                if kind == "parking" and a_m2 > luse_parking.get(gid, (0,))[0]:
                    luse_parking[gid] = (a_m2, outer, holes)           # タイルをまたぐ区画は、大きい方の片だけに白線を引く
        print(f"  土地利用（PLATEAU）: 青空駐車場 {n_kind.get('parking', 0):,}・未利用地 {n_kind.get('vacant', 0):,}・"
              f"資材置場 {n_kind.get('yard', 0)}・運動場 {n_kind.get('sport', 0)}・私道など {n_kind.get('lane', 0)} 区画")

    def ring_xy(refs):
        if any(r not in nodes for r in refs):
            return None
        pts = [proj.local(nodes[r][0], nodes[r][1]) for r in refs]
        if pts[0] == pts[-1]:
            pts = pts[:-1]
        # 連続重複点除去
        out = [p for i, p in enumerate(pts) if i == 0 or math.dist(p, pts[i - 1]) > 0.01]
        return out if len(out) >= 3 else None

    photo_ground = reg.get("ground", "model") == "photo"     # "photo" = 旧来どおり航空写真を地表に貼る
    street_detail = bool(reg.get("sapporo_streets")) and not photo_ground
    if street_detail:
        try:
            import sapporo_roads
        except ImportError:
            print("  札幌の街路モジュールが無いので、街路の作り込みを飛ばします")
            street_detail = False
    if street_detail:
        if not np.allclose((lat0, lon0), (43.068, 141.3508), rtol=0, atol=1e-7):
            raise ValueError("札幌の道路細部は札幌駅を原点とする地図用です")
    print("[2/5] 航空写真（国土地理院）取得・道路の読み取り" + ("・鮮明化" if photo_ground else "・緑地の読み取り"))
    vision = {}
    if reg.get("road_vision", True):
        v_roads, v_rails = [], []
        for wid, (refs, t) in ways.items():
            hw = t.get("highway")
            if any(r not in nodes for r in refs):
                continue
            pts = [proj.local(nodes[r][0], nodes[r][1]) for r in refs]
            if t.get("railway") in ("rail", "subway", "light_rail") and not t.get("tunnel"):
                v_rails.append((pts, 5.0))
            if hw not in road_vision.VEHICLE_ROADS or t.get("tunnel") or t.get("area") == "yes":
                continue
            if t.get("bridge", "no") != "no" and (parse_num(t.get("layer")) or 0) >= 1:
                continue
            lanes = parse_num(t.get("lanes"))
            w = parse_num(t.get("width")) or (lanes * 3.1 + 0.6 if lanes else
                                              road_vision.DEFAULT_W.get(hw.replace("_link", ""), 6))
            v_roads.append((pts, w))

        def analyse(img, b, raw):
            a = np.asarray(raw)  # 読み取りは補正前の写真で（補正後はノイズが増えて誤検出しやすい）
            sharp = np.asarray(img) if photo_ground else None
            pm = road_vision.PixelMap(b, a.shape[1], a.shape[0])
            mask = road_vision.road_mask(pm, v_roads)
            segs = []
            for pts, _w in v_roads:
                u, v = pm.to_px([p[0] for p in pts], [p[1] for p in pts])
                segs += [[u[i], v[i], u[i + 1], v[i + 1]] for i in range(len(u) - 1)]
            cars, marks, car_mask, cross_mask = road_vision.detect(
                a, mask, pm.mpp, np.array(segs), road_vision.road_mask(pm, v_rails))
            print(f"  読み取り結果: 車 {len(cars)} 台 / 路面標示 {len(marks)} 本 / 横断歩道らしき白い面 "
                  f"{(cross_mask > 0).sum() * pm.mpp ** 2:.0f} m²")
            os.makedirs(os.path.join(ROOT, "data", "analysis"), exist_ok=True)
            dbg = road_vision.debug_overlay(a, mask, cars, marks, pm.mpp, cross_mask)
            Image.fromarray(dbg).save(os.path.join(ROOT, "data", "analysis", f"{slug}_detect.jpg"), quality=88)
            excl = cv2.dilate(mask, np.ones((3, 3), np.uint8))
            trees_px = road_vision.detect_trees(a, pm.mpp, excl) if reg.get("photo_trees", True) else []
            print(f"  樹冠の読み取り: {len(trees_px)} 本")
            vision.update(pm=pm, cars=cars, marks=marks, trees=trees_px,
                          cross=cv2.dilate(cross_mask, np.ones((5, 5), np.uint8)) > 0)
            if street_detail:
                vision["street_rgb"] = a
            if not photo_ground:
                vision["veg"] = ground_model.veg_mask(a, pm.mpp)       # 緑の広がり（地面の塗り分け用）
                print(f"  緑地の読み取り: {(vision['veg'] > 0).sum() * pm.mpp ** 2 / 1e4:.1f} ha")
                return None
            return Image.fromarray(road_vision.clean_road(sharp, mask, car_mask, pm.mpp))
    inner_jpg, inner_b, inner_size = aerial_image(proj, lon_min, lat_min, lon_max, lat_max, reg["aerial_inner_zoom"],
                                                  upscale=reg.get("aerial_upscale", 2),
                                                  process=analyse if reg.get("road_vision", True) else None,
                                                  encode=photo_ground)
    rad = reg.get("aerial_outer_radius_m", 1200)
    la, lo = proj.latlon(-rad, -rad)
    lb, lob = proj.latlon(rad, rad)
    outer_veg = {}

    def outer_scan(img, b, raw):
        a = np.asarray(raw)
        outer_veg["veg"] = ground_model.veg_mask(a, (b[2] - b[0]) / a.shape[1])
    outer_jpg, outer_b, outer_size = aerial_image(proj, lo, la, lob, lb, reg["aerial_outer_zoom"],
                                                  process=None if photo_ground else outer_scan, encode=photo_ground)
    outer_ll = (la, lo, lb, lob)

    print("[3/5] 地形（国土地理院 標高タイル）")
    dem_cache = lambda name: (lambda z, x, y: os.path.join(CACHE, name, str(z), str(x), f"{y}.png"))
    dem_fine = DemSampler(lon_min - 0.002, lat_min - 0.002, lon_max + 0.002, lat_max + 0.002, 15,
                          DEM5A, dem_cache("gsi_dem5a"), cached)
    dem_coarse = DemSampler(lo, la, lob, lb, 14, DEM10, dem_cache("gsi_dem10"), cached)

    def dem_at(X, Y):
        lat, lon = proj.latlon(X, Y)
        h = dem_fine.sample(lat, lon)
        bad = np.isnan(h)
        if bad.any():
            h = np.where(bad, dem_coarse.sample(lat, lon), h)
        return h

    xs_i, ys_i = grid(inner_b, reg.get("terrain_spacing_m", 4.0))
    Zi = fill_nan(dem_at(*np.meshgrid(xs_i, ys_i)))
    origin_alt = float(fill_nan(dem_at(np.array([[0.0]]), np.array([[0.0]])))[0, 0])
    Zi -= origin_alt
    if not photo_ground:
        n_wc = level_water(xs_i, ys_i, Zi, ground_model.scene_from_osm(nodes, ways, rels, proj.local, assemble_rings))
        print(f"  池・川の水面を平らにならした: 格子点 {n_wc:,} 個（{n_wc * (xs_i[1] - xs_i[0]) * (ys_i[1] - ys_i[0]) / 1e4:.1f} ha）")
    xs_o, ys_o = grid(outer_b, 20.0)
    Xo, Yo = np.meshgrid(xs_o, ys_o)
    lat_o, lon_o = proj.latlon(Xo, Yo)
    Zo = fill_nan(dem_coarse.sample(lat_o, lon_o)) - origin_alt - 0.4
    print(f"  原点標高 {origin_alt:.1f} m / 範囲内の高低差 {Zi.min():.1f}〜{Zi.max():.1f} m")

    def ground(x, y):
        """ローカル座標 → 地表のローカル z（双一次補間、範囲外は端の値）"""
        x = np.asarray(x, float); y = np.asarray(y, float)
        fx = np.clip((x - xs_i[0]) / (xs_i[1] - xs_i[0]), 0, len(xs_i) - 1.001)
        fy = np.clip((y - ys_i[0]) / (ys_i[1] - ys_i[0]), 0, len(ys_i) - 1.001)
        c, r = fx.astype(int), fy.astype(int)
        tx, ty = fx - c, fy - r
        return (Zi[r, c] * (1 - tx) * (1 - ty) + Zi[r, c + 1] * tx * (1 - ty)
                + Zi[r + 1, c] * (1 - tx) * ty + Zi[r + 1, c + 1] * tx * ty)

    tm = TM3DFile(origin=(lat0, lon0, origin_alt))
    tm.textures = {1: (TEX_JPEG, outer_jpg), 2: (TEX_JPEG, inner_jpg)}
    # 旧ビューア向けの平面地表（v1.0 互換）
    tm.grounds = [Ground(1, outer_b, -0.15 - 30), Ground(2, inner_b, -30)]
    for name, xs, ys, Z, tex, b, skip in (("地形（周辺）", xs_o, ys_o, Zo, 1, outer_b, inner_b),
                                          ("地形", xs_i, ys_i, Zi, 2, inner_b, None)):
        pos, nor, uv, tri = terrain_arrays(xs, ys, Z, b, skip, skirt=0.0 if skip is not None else 8.0)
        tm.meshes.append(Mesh(name, LAYER_TERRAIN, pos, tri, nor, None, uv, None, tex))
    tm.heightfields = [Heightfield(tuple(map(float, (xs_i[0], ys_i[0], xs_i[-1], ys_i[-1]))), Zi.astype(np.float32))]

    plateau_tiles = []
    if reg.get("plateau_bldg_tileset"):
        print("[4/5] PLATEAU 3D 都市モデル（テクスチャ付き建物）")
        urls = reg["plateau_bldg_tileset"]
        for url in [urls] if isinstance(urls, str) else urls:  # 区をまたぐ場合は複数指定できる
            plateau_tiles += plateau.fetch_tiles(url, (lon_min, lat_min, lon_max, lat_max), CACHE, cached)
    else:
        print("[4/5] 建物は OpenStreetMap から生成")

    print("[5/5] 3D モデル生成")
    # --- 建物候補を集める
    items = []
    used_ways = set()
    for rid, mem, tags in rels:
        if tags.get("type") != "multipolygon":
            continue
        kind = "part" if tags.get("building:part", "no") != "no" else (
            "building" if tags.get("building", "no") != "no" else None)
        if not kind:
            continue
        outers = assemble_rings([ways[r][0] for t, r, role in mem if t == "way" and role == "outer" and r in ways])
        inners = assemble_rings([ways[r][0] for t, r, role in mem if t == "way" and role == "inner" and r in ways])
        outers = [p for p in (ring_xy(o) for o in outers) if p]
        inners = [p for p in (ring_xy(i) for i in inners) if p]
        for o in outers:
            hs = [h for h in inners if point_in_ring(*h[0], o)]
            items.append({"kind": kind, "outer": o, "holes": hs, "tags": tags, "osm": f"relation/{rid}"})
        for t, r, role in mem:
            if t == "way":
                used_ways.add(r)
    for wid, (refs, tags) in ways.items():
        if len(refs) < 4 or refs[0] != refs[-1]:
            continue
        if tags.get("building:part", "no") != "no":
            kind = "part"
        elif tags.get("building", "no") != "no":
            kind = "building"
        else:
            continue
        if wid in used_ways and not tags.get("height") and not tags.get("building:levels"):
            # リレーションの外周として既に使われている素のウェイ
            if kind == "building" and len(tags) <= 1:
                continue
        pts = ring_xy(refs)
        if pts:
            items.append({"kind": kind, "outer": pts, "holes": [], "tags": tags, "osm": f"way/{wid}"})

    # building:part を持つ建物の外形は描かない（OSM の Simple 3D Buildings 規約）
    parts = [it for it in items if it["kind"] == "part"]
    part_cent = [(sum(p[0] for p in it["outer"]) / len(it["outer"]),
                  sum(p[1] for p in it["outer"]) / len(it["outer"])) for it in parts]
    final = []
    for it in items:
        if it["kind"] == "building":
            xs = [p[0] for p in it["outer"]]
            ys = [p[1] for p in it["outer"]]
            bx0, bx1, by0, by1 = min(xs), max(xs), min(ys), max(ys)
            if any(bx0 <= cx <= bx1 and by0 <= cy <= by1 and point_in_ring(cx, cy, it["outer"])
                   for cx, cy in part_cent):
                continue
        final.append(it)

    # 建物の輪郭（OSM）で「建物の中か」を調べる
    fp_grid = {}
    for it in final:
        if it["kind"] != "building":
            continue
        r = np.array(it["outer"])
        bb = (r[:, 0].min(), r[:, 1].min(), r[:, 0].max(), r[:, 1].max())
        for gx in range(int(bb[0] // 30), int(bb[2] // 30) + 1):
            for gy in range(int(bb[1] // 30), int(bb[3] // 30) + 1):
                fp_grid.setdefault((gx, gy), []).append((bb, it["outer"]))

    def inside(x, y):
        for bb, ring in fp_grid.get((int(x // 30), int(y // 30)), ()):
            if bb[0] <= x <= bb[2] and bb[1] <= y <= bb[3] and point_in_ring(x, y, ring):
                return True
        return False
    shop_lights = []
    night_glow = []       # 夜の光点（ビューアが光のにじみとして描く）: (x, y, z, r, g, b, 大きさ m, 点滅)
    night_marks = []      # 電光時計など
    plateau_lit = set()
    lightup = MeshBuilder("ライトアップ", LAYER_LIGHT)

    bld = MeshBuilder("建物", LAYER_BUILDING, uv=True, feat=True)
    features, pois = [], []
    footprints = {}       # PLATEAU の箱の建物の輪郭（地面の塗り分け用）
    skipped = 0
    for it in final:
        t = it["tags"]
        if t.get("location") == "underground" or t.get("building") == "underground" or (parse_num(t.get("layer")) or 0) < 0:
            skipped += 1
            continue
        btype = t.get("building", t.get("building:part", "yes"))
        levels = parse_num(t.get("building:levels"))
        h = parse_num(t.get("height"))
        if h is None and levels is not None:
            h = levels * LEVEL_H + (parse_num(t.get("roof:levels")) or 0) * LEVEL_H
        min_h = parse_num(t.get("min_height"))
        if min_h is None and parse_num(t.get("building:min_level")) is not None:
            min_h = parse_num(t.get("building:min_level")) * LEVEL_H
        canopy = btype in ("roof", "canopy", "carport")
        if h is None:
            h = 4.0 if canopy else 7.0 if btype in ("house", "detached", "shed", "garage") else 10.0
        if min_h is None:
            min_h = max(h - 0.6, 0) if canopy else 0.0
        min_h = max(min_h, 0.0)
        if h <= min_h + 0.2:
            if h <= 0.2:
                skipped += 1
                continue
            h = min_h + 1.0
        oid = int(re.sub(r"\D", "", it["osm"]))
        wall = parse_color(t.get("building:colour") or t.get("colour"))
        if wall is None:
            pal = GLASS if h >= 60 else FACADES
            wall = pal[oid % len(pal)]
        roof = parse_color(t.get("roof:colour")) or tuple(int(c * 0.82) for c in wall)
        name = t.get("name:ja") or t.get("name") or ""
        ring = np.array(it["outer"])
        base = float(ground(ring[:, 0], ring[:, 1]).min())
        if name and h >= 30:
            cx, cy = ring[:, 0].mean(), ring[:, 1].mean()
            pois.append({"name": name, "kind": "building", "pos": [round(cx, 1), round(cy, 1), round(base + h + 4, 1)]})
        if plateau_tiles:
            continue  # 建物形状は PLATEAU を使う（OSM は名称ラベルのみ）
        fid = len(features) + 1
        features.append({
            "id": fid, "kind": "building_part" if it["kind"] == "part" else "building",
            "name": name, "height": round(h, 1), "min_height": round(min_h, 1),
            "levels": levels, "osm": it["osm"],
            "tags": {k: v for k, v in t.items() if k in (
                "building", "building:part", "amenity", "shop", "addr:full", "addr:housenumber",
                "addr:block_number", "operator", "brand", "start_date", "name:en", "website")},
        })
        v0 = len(bld.pos)
        extrude(bld, it["outer"], it["holes"], min_h, h, (*wall, 255), (*roof, 255), fid,
                windows=not canopy)
        bld.pos[v0:] = [(x, y, z + base) for x, y, z in bld.pos[v0:]]
    if plateau_tiles:
        named = []
        for it in final:
            nm = it["tags"].get("name:ja") or it["tags"].get("name")
            if nm and it["kind"] == "building":
                ring = np.array(it["outer"])
                named.append((ring[:, 0].min(), ring[:, 1].min(), ring[:, 0].max(), ring[:, 1].max(), it["outer"], nm))

        def name_lookup(cx, cy):
            for bx0, by0, bx1, by1, ring, nm in named:
                if bx0 <= cx <= bx1 and by0 <= cy <= by1 and point_in_ring(cx, cy, ring):
                    return nm
            return ""
        raw_tex = [] if reg.get("facade_model") else None     # 写真を貼らず、写真から読み取ったモデルにする地図
        tex_meshes, plain = plateau_meshes(plateau_tiles, proj, origin_alt, ground,
                                           (inner_b[0], inner_b[1], inner_b[2], inner_b[3]), features, tm.textures,
                                           name_lookup, raw_tex)
        if raw_tex is None:
            print(f"  PLATEAU 建物 {len(features)} 棟 / テクスチャ {len(tm.textures) - 2} 枚（色・鮮明さを補正）")
        else:
            print(f"  PLATEAU 建物 {len(features)} 棟")
        enrich_features(features, final, nodes, proj)
        hiro_mesh = None
        if hiroshima and "hiroshima_peace" in (reg.get("landmarks") or []):
            # 原爆ドーム・資料館などは、PLATEAU の形を消して手作りのモデルに置き換える
            h_found = hiroshima.find(nodes, ways, proj)
            h_arrays = [(m.positions, m.features) for m in tex_meshes]
            if plain is not None:
                h_arrays.append((plain[0], plain[3]))
            h_picked = hiroshima.pick_features(hiroshima.centroids_of(h_arrays), hiroshima.zones(h_found))
            h_drop = {f for v in h_picked.values() for f in v}
            for m in tex_meshes:
                hiroshima.drop_mesh(m, h_drop)
            if plain is not None and h_drop:
                pP, pN, pI, pF, ptf = plain
                keep, pI2 = hiroshima.drop_arrays(pP, pI, pF, h_drop)
                plain = (pP[keep], pN[keep], pI2, pF[keep], ptf)
            h_fdict = {f["id"]: f for f in features}

            def h_new_feature(d):
                d["id"] = max(h_fdict) + 1
                features.append(d)
                h_fdict[d["id"]] = d
                return d["id"]
            h_mb = MeshBuilder("ランドマーク（広島）", LAYER_BUILDING, feat=True)
            h_log = hiroshima.build(h_mb, h_found, h_picked, ground, h_new_feature, h_fdict, night_glow)
            hiro_mesh = h_mb.build()
            print(f"  手作りのモデル（PLATEAU の {len(h_drop)} 棟と置き換え）: " + " / ".join(h_log))
        model_lit = set()
        facade_styles = None
        lm_mesh = None
        if raw_tex:
            # 外壁の写真から色・窓の割合・窓のない壁を読み取り、写真を貼らないモデルに作り直す
            conv = facade.Converter()
            imgs = {}
            for r in raw_tex:
                if r["ti"] not in imgs:
                    imgs[r["ti"]] = np.array(Image.open(io.BytesIO(bytes(r["image"][1]))).convert("RGB"))
                conv.add(r["pos"], r["nor"], r["idx"], r["uv"], r["feat"], imgs[r["ti"]])
            imgs = raw_tex = None
            fdict = {f["id"]: f for f in features}
            summ = conv.summary()

            def new_feature(d):
                d["id"] = len(features) + 1
                features.append(d)
                fdict[d["id"]] = d
                return d["id"]
            # 作り込むランドマーク
            station = None
            if landmarks and "sapporo_station" in (reg.get("landmarks") or []):
                station = landmarks.Station(summ, fdict, new_feature)
                if not station.ok:
                    station = None
            heritage = None
            if landmarks and "sapporo_heritage" in (reg.get("landmarks") or []):
                heritage = landmarks.Heritage(summ, fdict, conv.points)
            towers = {}
            for spec in reg.get("light_up", []):
                if spec.get("model") != "tv_tower" or not landmarks:
                    continue
                hit = None
                for wid, (refs, tg) in ways.items():
                    if (tg.get("name") == spec["osm_name"]) and all(r in nodes for r in refs):
                        hit = np.array([proj.local(nodes[r][0], nodes[r][1]) for r in refs]).mean(0)
                near = [f for f, c in summ.items() if hit is not None and math.hypot(c[0] - hit[0], c[1] - hit[1]) < 25]
                if near:
                    fid = max(near, key=lambda f: summ[f][2])
                    towers[fid] = (spec, conv.points(fid))

            def lm_hook(fid, info):
                if fid in towers:
                    return {"drop": True}
                r = heritage.hook(fid, info) if heritage else None
                return r or (station.hook(fid, info) if station else None)
            parts, fst = conv.finish(fdict, lm_hook, landmarks.STYLES if landmarks else [])
            tex_meshes = [Mesh(f"建物 {i}", LAYER_BUILDING, P, I, N, C, UV, Fe, 0)
                          for i, (P, I, N, C, UV, Fe) in enumerate(parts)]
            parts = None
            print(f"  外壁の写真から作り直し: {fst['bld']} 棟（ガラス張り {fst['curtain']} 棟）/ 壁 {fst['walls']:,} 面のうち"
                  f"窓のない壁 {fst['blank']:,} 面")
            lm_mb = MeshBuilder("ランドマーク", LAYER_BUILDING, uv=True, feat=True)
            if station or heritage:
                facade_styles = landmarks.STYLES
            if heritage:
                night_marks += heritage.marks()
                print(f"  赤れんが庁舎・時計台: 写真に合わせた色と窓（時計台の時計 {len(heritage.marks())} 面）")
            if station:
                night_marks += station.build(lm_mb)
                print(f"  札幌駅: JR タワー・大丸・ステラプレイス・エスタの外壁を作り込み（パネル {len(lm_mb.idx) // 6} 枚・星の大時計）")
            lm_mesh = lm_mb.build()
            tw_mb = MeshBuilder("ランドマーク（塔）", LAYER_BUILDING, feat=True)
            for fid, (spec, P) in towers.items():
                g, clks, nq = landmarks.tv_tower(tw_mb, P, fid, lightup, tuple(spec.get("color", (255, 150, 60))))
                night_glow += g
                night_marks += clks
                model_lit.add(fid)
                fdict[fid]["height"] = round(float(P[:, 2].max() - np.percentile(P[:, 2], 0.5)), 1)
                print(f"  {spec['osm_name']}: 鉄骨の立体モデル（{nq:,} 面・時計 {len(clks)} 面・光点 {len(g)}）")
            if tw_mb.pos:
                tex_meshes.append(tw_mb.build())
        wall_meshes = list(tex_meshes[:-1] if model_lit else tex_meshes) + ([lm_mesh] if lm_mesh is not None else [])
        if lm_mesh is not None:
            tex_meshes.append(lm_mesh)
        if plain is not None:
            bmesh, bwalls, footprints, bst = detail_plain(plain, features)
            tex_meshes = tex_meshes + [bmesh]
            wall_meshes.append(bwalls)
            print(f"  箱の建物 {bst.get('rebuilt', 0)} 棟を作り直し: 切妻 {bst.get('gable', 0)}・寄棟 {bst.get('hip', 0)}・"
                  f"片流れ {bst.get('shed', 0)}・陸屋根 {bst.get('flat', 0)}（塔屋階 {bst.get('crown', 0)}）/ "
                  f"屋上の設備 {bst.get('equip', 0)} 基 / ベランダ {bst.get('balcony', 0)} 段 / {len(bmesh.indices) // 3:,} 面")
        tm.meshes += tex_meshes
        if hiro_mesh is not None:
            tm.meshes.append(hiro_mesh)
        # 建物ごとの最高点（航空障害灯・ライトアップ用）
        tops = {}
        for m in tex_meshes:
            if m.features is None or len(m.features) == 0:
                continue
            Pm, Fm = m.positions, m.features
            order = np.lexsort((Pm[:, 2], Fm))
            last = np.r_[Fm[order][1:] != Fm[order][:-1], True]
            for i in order[last]:
                f = int(Fm[i])
                if f and (f not in tops or Pm[i, 2] > tops[f][2]):
                    tops[f] = Pm[i].astype(float)
        lit_fids = set(model_lit)
        plateau_lit = lit_fids
        for spec in reg.get("light_up", []):
            if not landmarks or (spec.get("model") and model_lit):      # 立体モデルで作った塔は、ライトアップもそちらで済んでいる
                continue
            hit = None
            for wid, (refs, tg) in ways.items():
                if (tg.get("name") == spec["osm_name"]) and all(r in nodes for r in refs):
                    hit = np.array([proj.local(nodes[r][0], nodes[r][1]) for r in refs]).mean(0)
            if hit is None:
                continue
            near = [f for f, t in tops.items() if math.hypot(t[0] - hit[0], t[1] - hit[1]) < 25]
            if not near:
                continue
            fid = max(near, key=lambda f: tops[f][2])
            lit_fids.add(fid)
            P = np.concatenate([m.positions[m.features == fid] for m in tex_meshes if m.features is not None])
            g, clk = landmarks.tower_lightup(lightup, P, tuple(spec.get("color", (255, 150, 60))),
                                             clock=spec.get("clock", False))
            night_glow += g
            if clk:
                night_marks.append(clk)
            print(f"  ライトアップ: {spec['osm_name']}（光点 {len(g)}・時計 {'あり' if clk else 'なし'}）")
        n_av = 0
        for f, t in tops.items():   # 高さ 60 m 以上の建物の屋上に赤い航空障害灯（点滅）
            if f in lit_fids or t[2] < 60:
                continue
            night_glow.append((float(t[0]), float(t[1]), float(t[2]) + 1.0, 255, 35, 25, 1.8, 1))
            n_av += 1
        print(f"  航空障害灯 {n_av} 灯")
        if reg.get("signs", True):
            # 店舗・施設の看板を建物の壁に取り付ける
            cands = [c for c in signs.candidates(nodes, proj)
                     if inner_b[0] <= c[0] <= inner_b[2] and inner_b[1] <= c[1] <= inner_b[3]]
            walls = signs.Walls(wall_meshes)
            geo, pages, n_f, n_b, shop_lights = signs.build_signs(cands, walls, ground, inside)
            for page, img in enumerate(pages):
                if page not in geo:
                    continue
                tid = max(tm.textures) + 1
                buf = io.BytesIO()
                img.save(buf, "WEBP", quality=92, method=5)
                tm.textures[tid] = (TEX_WEBP, buf.getvalue())
                pos, uv, nor, idx = geo[page]
                tm.meshes.append(Mesh(f"看板 {page + 1}", LAYER_SIGN, np.array(pos, np.float32),
                                      np.array(idx, np.uint32), np.array(nor, np.float32), None,
                                      np.array(uv, np.float32), None, tid))
            print(f"  看板: 横長 {n_f} 枚 / 袖看板 {n_b} 枚（店舗候補 {len(cands)} 件）")
    else:
        print(f"  建物 {len(features)} 棟（地下等 {skipped} 件除外）")

    # --- 道路・高架・横断歩道・樹木
    if street_detail and not (plateau_tiles and facade_styles):
        print("  札幌専用の街路に必要な PLATEAU の外壁と建物がないため、通常の街路を生成します")
        street_detail = False
    road = MeshBuilder("道路", LAYER_ROAD)
    elev = MeshBuilder("高架橋", LAYER_OTHER)
    cross = MeshBuilder("横断歩道", LAYER_CROSSWALK)
    trees = MeshBuilder("街路樹", LAYER_TREE)
    road_w = {"motorway": 11, "trunk": 13, "primary": 12, "secondary": 10, "tertiary": 8,
              "unclassified": 6, "residential": 5, "service": 4, "living_street": 5,
              "pedestrian": 5, "footway": 2.5, "steps": 2.5, "cycleway": 2, "path": 2}
    road_c = {"motorway": (200, 120, 70), "trunk": (205, 140, 80), "primary": (215, 170, 90),
              "secondary": (220, 200, 110), "tertiary": (210, 210, 200)}
    cross_inside = None
    if vision:
        def cross_inside(x, y):
            u, v = vision["pm"].to_px(x, y)
            m = vision["cross"]
            u = np.clip(np.asarray(u).astype(int), 0, m.shape[1] - 1)
            v = np.clip(np.asarray(v).astype(int), 0, m.shape[0] - 1)
            return m[v, u]
    n_cross = n_tree = 0
    crossings = []
    for wid, (refs, tags) in ways.items():
        hw = tags.get("highway")
        rw = tags.get("railway")
        if not hw and rw not in ("rail", "subway", "light_rail", "monorail"):
            continue
        if tags.get("tunnel") in ("yes", "building_passage") or (parse_num(tags.get("layer")) or 0) < 0:
            continue
        if tags.get("area") == "yes" or tags.get("indoor") == "yes":
            continue
        if any(r not in nodes for r in refs):
            continue
        pts = [proj.local(nodes[r][0], nodes[r][1]) for r in refs]
        layer = parse_num(tags.get("layer")) or 0
        bridge = tags.get("bridge", "no") != "no"
        if rw:
            if bridge or layer >= 1:
                elevated_deck(elev, pts, 4.2, 6.0 * max(layer, 1) + 1.0, 1.4,
                              (120, 116, 110, 255), (150, 146, 140, 255))
            continue
        if hw == "footway" and tags.get("footway") == "crossing":
            if street_detail and not sapporo_roads.marked(tags):
                continue
            w = parse_num(tags.get("width")) or 4.0
            crossings.append((pts, w))
            continue
        if hw not in road_w:
            continue
        w = parse_num(tags.get("width")) or road_w[hw] * (1 if tags.get("oneway") == "yes" else 1.0)
        if bridge and layer >= 1:
            elevated_deck(elev, pts, w, 6.5 * layer + 1.0, 1.6, (95, 95, 100, 255), (160, 158, 152, 255))
        else:
            if "tm3d:bridge" in tags and hw in streets.DRIVE and len(pts) >= 2:
                # 橋の欄干（道路の敷地の両端に、高さ 1 m の壁）
                reach = parse_num(tags.get("tm3d:reach")) or (w / 2 + 2.5)
                for sd in (1, -1):
                    off = []
                    for i_, (px_, py_) in enumerate(pts):
                        (ax_, ay_), (bx_, by_) = pts[max(i_ - 1, 0)], pts[min(i_ + 1, len(pts) - 1)]
                        L_ = math.hypot(bx_ - ax_, by_ - ay_) or 1.0
                        off.append((px_ - (by_ - ay_) / L_ * sd * (reach - 0.15), py_ + (bx_ - ax_) / L_ * sd * (reach - 0.15)))
                    elevated_deck(elev, off, 0.3, 1.0, 1.0, (176, 174, 168, 255), (164, 162, 156, 255))
            c = road_c.get(hw, (235, 235, 235))
            strip(road, pts, w, 0.05 + (0.01 if hw in road_c else 0), (*c, 255))
    # 横断歩道: 写真でよく確認できたものから順に描き、既に縞がある場所には重ねない
    cw_polys = []
    occ = Occupancy(inner_b) if photo_ground else None
    plans = [crosswalk_plan(pts, w, cross_inside) for pts, w in crossings] if photo_ground else []
    order = sorted(range(len(plans)), key=lambda k: -plans[k][0])
    n_overlap = 0
    for owner, k in enumerate(order, start=1):
        keep = []
        for piece in plans[k][1]:
            if occ.taken(piece[2], owner):
                n_overlap += 1
                continue
            keep.append(piece)
        for piece in keep:
            occ.mark(piece[2], owner)
            # 写真側の縞を消すための領域（縞と縞の間も含むよう、歩く方向に 0.3 m ずつ広げる）
            B0, A0, A1, B1 = map(np.array, piece[2])
            along = (A1 - A0) / (np.linalg.norm(A1 - A0) + 1e-9) * 0.3
            cw_polys.append([B0 - along, A0 - along, A1 + along, B1 + along])
        crosswalk_emit(cross, keep, 0.08)
        n_cross += 1
    if photo_ground:
        print(f"  横断歩道: 重なり {n_overlap} 片を除去")
    # 地面のモデル用: OSM から面（公園・競技場・駐車場・水面…）と線（道・線路・川）を集める
    scene, no_tree = None, None
    if not photo_ground:
        scene = ground_model.scene_from_osm(nodes, ways, rels, proj.local, assemble_rings)
        if luse_zones:
            scene["zones"] = sorted(scene["zones"] + luse_zones, key=lambda z: z[0])
        # 競技場・トラック・プール・水面には、写真から読み取った木を置かない（緑の面を木と見誤るため）
        no_tree = ground_model.Canvas(inner_b, max(8, int((inner_b[2] - inner_b[0]) / 2)),
                                      max(8, int((inner_b[3] - inner_b[1]) / 2)), base=0, color=(0, 0, 0))
        for z_, ring_, holes_, _m, _c in scene["zones"]:
            if z_ in (45, 46, 58, 60):
                no_tree.fill(ring_, holes_, 255, (0, 0, 0))
    # 地面の塗り分け（材質ごと）を先に作る: 横断歩道と縁石を、塗り分けた車道の形に合わせるため
    cv_in, n_green, zones, kerb_ls, asphalt, roads_detail = None, 0, None, [], None, None
    if not photo_ground:
        fps = [r[0] for r in footprints.values() if r]
        fps += [np.array(it["outer"]) for it in final if it["kind"] == "building" and not plateau_tiles]
        cv_in = ground_model.Canvas(inner_b, inner_size[0], inner_size[1])
        n_green = ground_model.paint(cv_in, scene, vision.get("veg"), fps, survey=sv)
        if street_detail:
            roads_detail = sapporo_roads.RoadPainter(cv_in, ways, nodes, proj)
            roads_detail.inside = inside
            if "street_rgb" in vision:
                roads_detail.parking_rgb = vision.pop("street_rgb")
                roads_detail.aerial = vision["pm"], cv2.cvtColor(roads_detail.parking_rgb, cv2.COLOR_RGB2GRAY)
            asphalt = roads_detail.asphalt
        else:
            asphalt = ground_model.asphalt_test(cv_in)
        zones = streets.CrossZones()
        plans = [crosswalk_runs(pts, w, asphalt, cross_inside) for pts, w in crossings]
        order = sorted(range(len(plans)), key=lambda k: (-plans[k][0], -sum(len(r_["bars"]) for r_ in plans[k][1])))
        n_dup = 0
        if street_detail:
            zones, n_cross, n_dup = sapporo_roads.draw_crossings(plans, asphalt, cross, crosswalk_draw)
            import sapporo_transit
            sapporo_transit.reserve(roads_detail,ways,nodes,proj,zones)
            roads_detail.stats.update(crossings=n_cross, crossing_runs=len(zones.rects), crossing_paths=len(plans))
            order = ()
        for k in order:
            drew = False
            for run in plans[k][1]:
                (cx_, cy_), (ux_, uy_) = run["c"], run["u"]
                keep = [t_ for t_ in run["bars"] if not zones.hit(cx_ + ux_ * t_, cy_ + uy_ * t_, 0.25, (ux_, uy_))]
                if len(keep) < 3 or len(keep) < 0.75 * len(run["bars"]):
                    n_dup += 1                      # 同じ向きの横断歩道と重なる（同じ横断歩道が二重に登録されている）
                    continue
                # 交わる向きの横断歩道（スクランブル交差点の斜め横断など）とは、重なる縞だけを省く
                keep = [t_ for t_ in keep if not zones.hit(cx_ + ux_ * t_, cy_ + uy_ * t_, 0.25)]
                if len(keep) < 3:
                    continue
                tm_ = (min(keep) + max(keep)) / 2
                zones.add(cx_ + ux_ * tm_, cy_ + uy_ * tm_, ux_, uy_, (max(keep) - min(keep)) / 2 + 0.225, run["hw"])
                crosswalk_draw(cross, dict(run, bars=keep))
                drew = True
            n_cross += drew
        print(f"  横断歩道 {n_cross} 本（車道の上だけに描く。重なり {n_dup} か所を除去）")
        if sv is not None:
            kerb_ls = ground_model.kerb_lines(cv_in)

    # 噴水の場所（木や街灯を水盤の中に立てないように、先に調べておく）
    fountains = []
    for nid, (lat, lon, tags) in nodes.items():
        if tags.get("amenity") == "fountain":
            x, y = proj.local(lat, lon)
            fountains.append((x, y, 4.0, nid))
    for wid, (refs, tags) in ways.items():
        if tags.get("amenity") == "fountain" and all(r in nodes for r in refs) and len(refs) > 3:
            pts = np.array([proj.local(nodes[r][0], nodes[r][1]) for r in refs])
            area = ring_area(pts.tolist())
            fountains.append((pts[:, 0].mean(), pts[:, 1].mean(), min(max(math.sqrt(abs(area) / math.pi), 2.5), 16), wid))
    fountains = [f for f in fountains if inner_b[0] <= f[0] <= inner_b[2] and inner_b[1] <= f[1] <= inner_b[3] and not inside(f[0], f[1])]

    def in_fountain(x, y, pad):
        return any(math.hypot(x - fx, y - fy) < fr + pad for fx, fy, fr, _ in fountains)

    def off_road(x, y):
        """車道の上の点を、いちばん近い車道の外（4 m 以内）へずらす。なければ None。車道の上でなければそのまま"""
        if asphalt is None or not bool(asphalt(x, y)):
            return x, y
        for r_ in (1.0, 1.75, 2.5, 3.25, 4.0):
            for k_ in range(12):
                a_ = k_ * math.pi / 6
                px_, py_ = x + math.cos(a_) * r_, y + math.sin(a_) * r_
                qx_, qy_ = x + math.cos(a_) * (r_ + 0.6), y + math.sin(a_) * (r_ + 0.6)
                if not bool(asphalt(px_, py_)) and not bool(asphalt(qx_, qy_)) and not inside(qx_, qy_):
                    return qx_, qy_
        return None

    # 樹木: OSM の木・並木 ＋ 航空写真から読み取った樹冠
    tree_pts = []
    for nid, (lat, lon, tags) in nodes.items():
        if tags.get("natural") == "tree":
            x, y = proj.local(lat, lon)
            tree_pts.append((x, y, parse_num(tags.get("height")) or 8.0, nid, None,
                             tags.get("leaf_type") == "needleleaved"))
    for wid, (refs, tags) in ways.items():
        if tags.get("natural") == "tree_row" and all(r in nodes for r in refs):
            pts = [proj.local(nodes[r][0], nodes[r][1]) for r in refs]
            for (ax, ay), (bx, by) in zip(pts, pts[1:]):
                L = math.hypot(bx - ax, by - ay)
                for k in range(int(L // 9) + 1):
                    f = k * 9 / L if L else 0
                    tree_pts.append((ax + (bx - ax) * f, ay + (by - ay) * f, 8.0, wid + k, None, False))
    # 車道の上に来た木は歩道側へ寄せ（寄せられなければ置かない）、噴水の水盤の中には置かない
    moved = [(off_road(t[0], t[1]), t) for t in tree_pts]
    tree_pts = [(p[0], p[1]) + t[2:] for p, t in moved if p is not None and not in_fountain(p[0], p[1], 1.0)]
    n_osm_tree = len(tree_pts)
    tgrid = {}
    for t in tree_pts:
        tgrid.setdefault((int(t[0] // 5), int(t[1] // 5)), []).append(t)
    n_photo_tree = 0
    if vision.get("trees"):
        pm = vision["pm"]
        for u, v, rp in vision["trees"]:
            x, y = pm.to_local(u, v)
            p_ = off_road(float(x), float(y))        # 車道の上に来た木は歩道側へ寄せる（寄せられなければ置かない）
            if p_ is None:
                continue
            x, y = p_
            gx, gy = int(x // 5), int(y // 5)
            if any(math.hypot(t[0] - x, t[1] - y) < 3.5 for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                   for t in tgrid.get((gx + dx, gy + dy), ())):
                continue
            if inside(x, y) or in_fountain(x, y, 1.5):
                continue
            if no_tree is not None:
                tu, tv = no_tree._px([(x, y)])[0]
                if 0 <= tu < no_tree.w and 0 <= tv < no_tree.h and no_tree.mat[int(tv), int(tu)] == 255:
                    continue
            cr = min(max(rp * pm.mpp * 1.05, 1.6), 7.0)
            h = min(cr * 2.3 + 2.0, 20.0)
            sd_ = int(u * 7919 + v)
            con = sd_ % 9 == 0 and cr < 4.0           # 一部は針葉樹（細く高い）
            if con:
                h = min(cr * 3.2 + 3.0, 20.0)
            t = (x, y, h, sd_, cr, con)
            tree_pts.append(t)
            tgrid.setdefault((gx, gy), []).append(t)
            n_photo_tree += 1
    detail = sapporo and reg.get("sapporo_detail") and plateau_tiles and facade_styles
    if roads_detail:
        tree_pts = [p for p in tree_pts if roads_detail.post_ok(*p[:2], zones, avenue=True)]
        avenue_trees = list(roads_detail.median_trees())
        tree_pts.extend(avenue_trees)
        roads_detail.stats["median_trees"] = len(avenue_trees)
    for x, y, h, sd, cr, con in tree_pts:
        if detail:
            x, y = sapporo.tree_position(x, y)
        models.tree(trees, x, y, h, sd, cr, con)
        if roads_detail:
            trees.flush()
            roads_detail.trunks.add(x, y, .95)
    n_tree = len(tree_pts)
    if roads_detail:
        print(f"  樹木: OSM {n_osm_tree} 本 ＋ 航空写真 {n_photo_tree} 本の候補から位置を確認、中央帯を含めて {n_tree} 本")
    else:
        print(f"  樹木: OSM {n_osm_tree} 本 ＋ 航空写真から読み取り {n_photo_tree} 本")

    # 噴水
    water = MeshBuilder("水面・噴水", LAYER_WATER)
    fstone = MeshBuilder("噴水の水盤", LAYER_OTHER)
    for x, y, r, sd in fountains:
        if True:
            models.fountain(fstone, water, x, y, r, sd)
            gz = float(ground(np.array([x]), np.array([y]))[0])
            night_glow.append((x, y, gz + 0.8, 170, 210, 255, min(r * 0.9, 8), 0))   # 水中照明
    print(f"  噴水 {len(fountains)} 基")

    # 街灯: 道路沿いに間隔をあけて立てる（公園の園路には公園灯）
    parks = []
    for wid, (refs, tags) in ways.items():
        if tags.get("leisure") in ("park", "garden") and refs and refs[0] == refs[-1] and all(r in nodes for r in refs):
            pts = [proj.local(nodes[r][0], nodes[r][1]) for r in refs]
            xs_, ys_ = [p[0] for p in pts], [p[1] for p in pts]
            parks.append(((min(xs_), min(ys_), max(xs_), max(ys_)), pts))

    def in_park(x, y):
        return any(b[0] <= x <= b[2] and b[1] <= y <= b[3] and point_in_ring(x, y, r) for b, r in parks)
    lamps_mb = MeshBuilder("街灯", LAYER_LIGHT)
    lamp_lights = []
    lgrid = set()

    def put_lamp(lx, ly, d, h, park_path):
        lgrid.add((int(lx // 7), int(ly // 7)))
        if roads_detail:
            roads_detail.lamps.add(lx, ly, 8.)
        start = len(lamps_mb.pos)
        hx, hy, hz = models.street_lamp(lamps_mb, lx, ly, d[0], d[1], h, park_path)
        gz = float(ground(lx, ly))
        lamps_mb.pos[start:] = [(px, py, pz + gz) for px, py, pz in lamps_mb.pos[start:]]
        if roads_detail:
            lamps_mb.flush()
        if park_path:
            lamp_lights.append((hx, hy, 5.0, 0.8, (255, 228, 185)))
            night_glow.append((hx, hy, hz + gz, 255, 226, 180, 1.1, 0))
        else:
            lamp_lights.append((hx, hy, 4.5 + h * 0.55, 1.15, (255, 222, 175)))
            night_glow.append((hx, hy, hz + gz - 0.12, 255, 220, 170, 1.4, 0))

    if roads_detail:
        for lx, ly, d, h, park_path in roads_detail.mapped_lamps(nodes, proj, zones, inside, in_park):
            if not in_fountain(lx, ly, .8):
                put_lamp(lx, ly, d, h, park_path)
        roads_detail.stats["mapped_lamps"] = len(lamp_lights)
        for site in roads_detail.avenue_lamps(zones, inside):
            put_lamp(*site)
        roads_detail.stats["avenue_lamps"] = len(lamp_lights) - roads_detail.stats["mapped_lamps"]
    LAMP_ROADS = {"trunk": (28, 9.5), "primary": (28, 9.5), "secondary": (30, 9.0), "tertiary": (32, 8.0),
                  "unclassified": (34, 7.0), "residential": (34, 6.5), "living_street": (34, 6.0),
                  "pedestrian": (22, 5.0)}
    for wid, (refs, tags) in ways.items():
        hw = tags.get("highway")
        if tags.get("tunnel") or tags.get("bridge", "no") != "no" or any(r not in nodes for r in refs):
            continue
        if roads_detail and (not at_ground(tags) or sapporo_roads.station_road(tags)):
            continue
        park_path = hw in ("footway", "path", "pedestrian") and tags.get("footway") != "crossing"
        if hw not in LAMP_ROADS and not park_path:
            continue
        pts = [proj.local(nodes[r][0], nodes[r][1]) for r in refs]
        if park_path and not in_park(*pts[len(pts) // 2]):
            if hw not in LAMP_ROADS:
                continue
            park_path = False
        if park_path:
            step, h, w = 20.0, 4.2, 0.0
        else:
            step, h = LAMP_ROADS[hw]
            w = parse_num(tags.get("width")) or road_w.get(hw, 6)
        dist_acc, side = step * 0.5, 1
        for (ax, ay), (bx, by) in zip(pts, pts[1:]):
            L = math.hypot(bx - ax, by - ay)
            if L < 1e-6:
                continue
            ux, uy = (bx - ax) / L, (by - ay) / L
            t = dist_acc
            while t < L:
                cx_, cy_ = ax + ux * t, ay + uy * t
                if park_path:
                    lx, ly, d = cx_ + uy * 1.2, cy_ - ux * 1.2, (0, 0)
                else:
                    off = w / 2 + 0.7
                    nx_, ny_ = -uy * side, ux * side
                    lx, ly, d = cx_ + nx_ * off, cy_ + ny_ * off, (-nx_, -ny_)
                    if asphalt is not None:                  # 測量の車道のほうが広い所では、車道の外まで寄せる
                        for k_ in range(9):
                            if not bool(asphalt(lx, ly)):
                                break
                            lx, ly = lx + nx_ * 0.5, ly + ny_ * 0.5
                    side = -side if hw in ("trunk", "primary", "secondary") else side
                if roads_detail:
                    site = roads_detail.lamp_site(lx, ly, d, zones, inside)
                    if site is None:
                        t += step
                        continue
                    lx, ly = site
                key = (int(lx // 7), int(ly // 7))
                if (inner_b[0] <= lx <= inner_b[2] and inner_b[1] <= ly <= inner_b[3] and key not in lgrid
                        and not inside(lx, ly) and not in_fountain(lx, ly, 0.8)):
                    put_lamp(lx, ly, d, h, park_path)
                t += step
            dist_acc = t - L
    print(f"  街灯 {len(lamp_lights)} 本")

    # --- 街路の再現（車道・歩道・縁石・車線・公園の芝生・園路・広場・ベンチ・池）
    def areas(pred):
        out = []
        for rid, mem, tg in rels:
            if tg.get("type") == "multipolygon" and pred(tg):
                outs = [p for p in (ring_xy(o) for o in assemble_rings([ways[r][0] for t_, r, role in mem
                                                                         if t_ == "way" and role == "outer" and r in ways])) if p]
                ins = [p for p in (ring_xy(i) for i in assemble_rings([ways[r][0] for t_, r, role in mem
                                                                        if t_ == "way" and role == "inner" and r in ways])) if p]
                for o in outs:
                    xs_, ys_ = [q[0] for q in o], [q[1] for q in o]
                    out.append(((min(xs_), min(ys_), max(xs_), max(ys_)), o, [h for h in ins if point_in_ring(*h[0], o)]))
        for wid, (refs, tg) in ways.items():
            if pred(tg) and len(refs) >= 4 and refs[0] == refs[-1]:
                o = ring_xy(refs)
                if o:
                    xs_, ys_ = [q[0] for q in o], [q[1] for q in o]
                    out.append(((min(xs_), min(ys_), max(xs_), max(ys_)), o, []))
        return out
    park_areas = areas(lambda t: t.get("leisure") in ("park", "garden") or
                       t.get("landuse") in ("grass", "village_green", "recreation_ground"))
    plaza_areas = areas(lambda t: ((t.get("highway") == "pedestrian" and t.get("area") == "yes") or t.get("place") == "square")
                        and at_ground(t))
    water_areas = areas(lambda t: t.get("natural") == "water" or t.get("waterway") == "riverbank"
                        or t.get("landuse") == "basin")
    wgrid = {}
    for bb, ring, holes in water_areas:
        for gx in range(int(bb[0] // 40), int(bb[2] // 40) + 1):
            for gy in range(int(bb[1] // 40), int(bb[3] // 40) + 1):
                wgrid.setdefault((gx, gy), []).append((bb, ring, holes))

    def is_water(x, y):
        for bb, ring, holes in wgrid.get((int(x // 40), int(y // 40)), ()):
            if bb[0] <= x <= bb[2] and bb[1] <= y <= bb[3] and point_in_ring(x, y, ring) \
                    and not any(point_in_ring(x, y, h) for h in holes):
                return True
        return False
    for bb, ring, holes in water_areas:   # 池・川の水面
        if not photo_ground:
            break                           # 地面のモデルでは、水面は地形の上に直接描く（別の板を重ねると、岸でちぐはぐになる）
        if bb[2] < inner_b[0] or bb[0] > inner_b[2] or bb[3] < inner_b[1] or bb[1] > inner_b[3]:
            continue
        streets._fill(water, lambda x, y: (0, 0), ring, holes, -0.25 if photo_ground else 0.05, (52, 84, 104, 255),
                      lambda x, y: inner_b[0] <= x <= inner_b[2] and inner_b[1] <= y <= inner_b[3], 8.0)
    bench_nodes = []
    for nid, (lat, lon, tg) in nodes.items():
        if tg.get("amenity") == "bench" or tg.get("leisure") == "picnic_table":
            x, y = proj.local(lat, lon)
            try:
                ang = math.radians(90 - float(tg.get("direction", "")))
            except ValueError:
                ang = (nid % 628) / 100
            bench_nodes.append((x, y, ang))
    ib0, ib1, ib2, ib3 = inner_b
    if photo_ground:
        def uvf(x, y):
            return ((x - ib0) / (ib2 - ib0), (ib3 - y) / (ib3 - ib1))
        parking_areas = []
    else:
        g_c, g_s = math.cos(scene["grid_rot"]), math.sin(scene["grid_rot"])

        def uvf(x, y):                      # 模様の座標: 街区の向きに合わせた m 単位
            return (g_c * x + g_s * y, -g_s * x + g_c * y)
        parking_areas = areas(lambda t: t.get("amenity") == "parking" and not t.get("building")
                              and t.get("parking", "surface") in ("surface", "lane", "street_side", "yes"))
        n_osm_p = len(parking_areas)
        for _a, outer, holes in luse_parking.values():      # 土地利用の青空駐車場（OSM に無いもの）にも駐車ますを引く
            cx_, cy_ = float(outer[:, 0].mean()), float(outer[:, 1].mean())
            if any(bb[0] <= cx_ <= bb[2] and bb[1] <= cy_ <= bb[3] and point_in_ring(cx_, cy_, ring)
                   for bb, ring, _h in parking_areas[:n_osm_p]):
                continue
            ring = [(float(x), float(y)) for x, y in outer]
            parking_areas.append(((float(outer[:, 0].min()), float(outer[:, 1].min()), float(outer[:, 0].max()),
                                   float(outer[:, 1].max())), ring, [[(float(x), float(y)) for x, y in h] for h in holes]))
        if luse_parking:
            print(f"  駐車場: OSM {n_osm_p} か所 ＋ 土地利用から {len(parking_areas) - n_osm_p} か所")
    street_mb, lane_mb, bench_mb, signal_mb, sig_glow, sst = streets.build_streets(
        MeshBuilder, ways, nodes, proj, uvf, inside, is_water, park_areas, plaza_areas, bench_nodes,
        LAYER_STREET, LAYER_MARKING, LAYER_OTHER, LAYER_LIGHT, tuple(inner_b),
        model_ground=not photo_ground, parkings=parking_areas, flat_roads=bool(kerb_ls), zones=zones,
        signal_style=reg.get("signal_style", "vertical"), avoid=[f[:3] for f in fountains],
        on_asphalt=(lambda x_, y_: bool(asphalt(x_, y_))) if asphalt is not None else None,
        road_detail=roads_detail)
    if kerb_ls:
        kerb_m = streets.kerbs(street_mb, kerb_ls, zones, compact=bool(roads_detail))
        print(f"  縁石と側溝 {kerb_m / 1000:.1f} km（塗り分けた車道の端に沿って {len(kerb_ls):,} 本）")
    for gx_, gy_, gz_, rgb in sig_glow:        # 信号の灯
        g0 = float(ground(np.array([gx_]), np.array([gy_]))[0])
        night_glow.append((float(gx_), float(gy_), float(gz_) + g0, *rgb, 0.5, 0))
    print(f"  街路: 車道 {sst['roads_m'] / 1000:.1f} km（交差点 {sst['junctions']}）/ 歩道 {sst['sidewalk_m'] / 1000:.1f} km / "
          f"車線 {sst['lane_m'] / 1000:.1f} km・停止線 {sst['stop']}・信号機 {sst['signals']} 基 / 芝生 {sst['lawn']} 面 / ベンチ {sst['benches']} 基 / "
          f"池・川 {len(water_areas)} か所 / 駐車ます {sst['stalls']} 台分 / 線路 {sst['rail_m'] / 1000:.1f} km")
    print(f"  横断歩道 {n_cross} 本 / 樹木 {n_tree} 本")

    # --- POI
    poi_keys = ("tourism", "historic", "memorial")
    for nid, (lat, lon, tags) in nodes.items():
        name = tags.get("name:ja") or tags.get("name")
        if not name:
            continue
        station = tags.get("railway") == "station" or (
            tags.get("public_transport") == "station" and tags.get("railway") != "halt")
        if tags.get("tourism") in ("information", "hostel", "guest_house", "apartment"):
            continue
        if any(k in tags for k in poi_keys) or station:
            x, y = proj.local(lat, lon)
            kind = "station" if station else tags.get("historic") or tags.get("tourism") or "poi"
            z = float(ground(x, y)) + (3.0 if not station else 12.0)
            pois.append({"name": name, "kind": kind, "pos": [round(x, 1), round(y, 1), round(z, 1)]})
    # 同名重複除去
    seen, uniq = set(), []
    for p in pois:
        if p["name"] in seen:
            continue
        seen.add(p["name"])
        uniq.append(p)
    pois = uniq
    print(f"  POI {len(pois)} 件")

    # --- 航空写真から読み取った車と路面標示
    cars_mb = MeshBuilder("車両（写真から立体化）", LAYER_VEHICLE)
    marks_mb = MeshBuilder("路面標示（写真から読み取り）", LAYER_MARKING)
    if vision:
        pm = vision["pm"]
        for c in vision["cars"]:
            x, y = pm.to_local(c["u"], c["v"])
            hd = -c["angle"]
            if roads_detail:
                site = roads_detail.vehicle(float(x), float(y), hd, c["length"], c["width"], zones)
                if site is None:
                    continue
                x, y, hd = site
            models.vehicle(cars_mb, float(x), float(y), hd, c["length"], c["width"], c["color"])
            if roads_detail:
                cars_mb.flush()
            ca, sa = math.cos(hd), math.sin(hd)
            L2 = min(max(c["length"], 3.8), 12) / 2
            gz = float(ground(np.array([x]), np.array([y]))[0])
            for sgn, rgb, sz in ((1, (255, 246, 225), 0.55), (-1, (255, 40, 30), 0.4)):   # 前照灯・尾灯
                for lat_ in (-0.6, 0.6):
                    night_glow.append((float(x) + ca * L2 * sgn - sa * lat_, float(y) + sa * L2 * sgn + ca * lat_,
                                       gz + 0.75, *rgb, sz, 0))
        for m in vision["marks"]:
            x, y = pm.to_local(m["u"], m["v"])
            if roads_detail and not roads_detail.photo_mark(float(x), float(y), m, zones):
                continue
            if zones is not None and zones.hit(float(x), float(y), 1.0):
                continue                    # 横断歩道の縞を、別の路面標示として読み取ったもの
            marking(marks_mb, float(x), float(y), -m["angle"], m["length"], m["width"], m["color"])
    drape = (elev, road, cross, trees, cars_mb, marks_mb, water, fstone, street_mb, lane_mb, bench_mb, signal_mb)
    for mb in (bld, elev, road, cross, trees, marks_mb, cars_mb, water, fstone, lamps_mb, signal_mb, lightup, street_mb, lane_mb, bench_mb):
        if not roads_detail and mb in drape and mb.pos:
            P = np.array(mb.pos)
            P[:, 2] += ground(P[:, 0], P[:, 1])
            mb.pos = P.tolist()
        m = mb.build()
        if roads_detail:
            mb.clear()
        if m is not None:
            if roads_detail and mb in drape:
                for start in range(0, len(m.positions), 131072):
                    P = m.positions[start:start+131072]
                    P[:, 2] += ground(P[:, 0], P[:, 1])
            if mb is street_mb:
                m.texture = 2     # 航空写真の濃淡を混ぜる
            tm.meshes.append(m)
    # 地図の外側（周辺）の建物: PLATEAU LOD1 から、壁と屋根だけの軽い立体を作る
    if roads_detail:
        vision.clear()
    outer_bld = 0
    if reg.get("outer_bldg_tileset"):
        print("  周辺の建物（PLATEAU LOD1）")
        o_urls = reg["outer_bldg_tileset"]
        o_urls = [o_urls] if isinstance(o_urls, str) else o_urls
        la_, lo_, lb_, lob_ = outer_ll

        def outer_tiles():
            for u_ in o_urls:
                yield from plateau.iter_tiles(u_, (lo_, la_, lob_, lb_), CACHE, cached, "周辺の建物")

        def ground_o(x, y):
            """周辺の地形（粗い格子）の高さ"""
            fx = np.clip((np.asarray(x, float) - xs_o[0]) / (xs_o[1] - xs_o[0]), 0, len(xs_o) - 1.001)
            fy = np.clip((np.asarray(y, float) - ys_o[0]) / (ys_o[1] - ys_o[0]), 0, len(ys_o) - 1.001)
            c_, r_ = fx.astype(int), fy.astype(int)
            tx_, ty_ = fx - c_, fy - r_
            return (Zo[r_, c_] * (1 - tx_) * (1 - ty_) + Zo[r_, c_ + 1] * tx_ * (1 - ty_)
                    + Zo[r_ + 1, c_] * (1 - tx_) * ty_ + Zo[r_ + 1, c_ + 1] * tx_ * ty_)
        o_parts, o_feats, o_st = outskirts.build(outer_tiles(), proj, ground_o, tuple(inner_b), tuple(outer_b),
                                                 max((f["id"] for f in features), default=0) + 1)
        for k_, (P_, N_, C_, F_, I_) in enumerate(o_parts):
            tm.meshes.append(Mesh(f"建物（周辺） {k_}", LAYER_BUILDING, P_, I_, N_, C_, None, F_, 0))
        features = features + o_feats
        outer_bld = len(o_feats)
        print(f"  周辺の建物 {outer_bld} 棟: 切妻 {o_st.get('gable', 0)}・寄棟 {o_st.get('hip', 0)}・片流れ {o_st.get('shed', 0)}・"
              f"陸屋根 {o_st.get('flat', 0)} / {o_st['faces']:,} 面")
    tm.features = features
    tm.pois = pois
    x0, y0 = proj.local(lat_min, lon_min)
    x1, y1 = proj.local(lat_max, lon_max)
    tm.meta = {
        "name": reg["name"], "description": reg.get("description", ""),
        "created": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "generator": "tm3d-builder 3.0",
        "bounds": [round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)],
        "attribution": (["建物: 国土交通省 PLATEAU 3D都市モデル (CC BY 4.0)"] if plateau_tiles else [])
                       + ["道路・名称: © OpenStreetMap contributors (ODbL)",
                          "航空写真・標高: 国土地理院"],
        "camera": reg.get("camera", {}),
    }
    if "sky" in reg:      # 空と光（実際の太陽・月・星、街の映り込み）の入・切。省略時はビューアがすべて描く
        tm.meta["sky"] = reg["sky"]
    if plateau_tiles and facade_styles:
        tm.meta["facade_styles"] = facade_styles          # 写真に合わせて決めた窓割りの表（番号 1 から）
    # 夜の光（街灯・店先）を焼き込んだライトマップ
    lights = lamp_lights + [(x, y, 4.0, 0.75, (255, 214, 160)) for x, y in shop_lights]
    if roads_detail:
        import sapporo_walk
        lights.extend(sapporo_walk.lighting())
    if lights:
        lb = [float(v) for v in inner_b]
        tid = max(tm.textures) + 1
        tm.textures[tid] = (2, night_lightmap(lb, lights, ground))
        tm.meta["night"] = {"lightmap": tid, "bounds": [round(v, 2) for v in lb], "ground_offset": 30, "ground_scale": 4}
    if night_glow or night_marks:
        tm.meta.setdefault("night", {})
        tm.meta["night"]["glow"] = [round(float(v), 2) for gl in night_glow for v in gl]
        tm.meta["night"]["marks"] = night_marks
        if plateau_lit:
            tm.meta["night"]["no_windows"] = sorted(plateau_lit)   # ライトアップする塔には窓明かりを付けない
        print(f"  夜の光点 {len(night_glow)} 個")
        print(f"  夜の光: 街灯 {len(lamp_lights)} ＋ 店先 {len(shop_lights)} をライトマップに焼き込み")

    if not photo_ground:
        # 地面のモデル: 材質ごとに塗り分けた画像（色 ＋ 材質の番号）。写真は表示しない
        if sv is not None:
            rp, sp = scene["survey_px"]
            print(f"  測量の道路を地面に反映: 道路の敷地 {rp * cv_in.mpp ** 2 / 1e4:.0f} ha（うち歩道 {sp * cv_in.mpp ** 2 / 1e4:.0f} ha）")
        cv_in.soften()
        tm.textures[2] = (TEX_JPEG, cv_in.jpeg(93))
        mat_id = max(tm.textures) + 1
        tm.textures[mat_id] = (2, cv_in.mat_png(1))
        print(f"  地面のモデル: {cv_in.w}×{cv_in.h}px（1 画素 {cv_in.mpp * 100:.0f} cm）/ 面 {len(scene['zones'])}・"
              f"車道 {len(scene['roads'])} 本 / 写真から読み取った緑 {n_green * cv_in.mpp ** 2 / 1e4:.1f} ha")
        outer_osm = fetch_outer_osm(slug, *outer_ll) if reg.get("outer_osm", True) else None
        cv_out = ground_model.Canvas(outer_b, outer_size[0], outer_size[1])
        if outer_osm is not None:
            o_scene = ground_model.scene_from_osm(*outer_osm, proj.local, assemble_rings)
            ground_model.paint(cv_out, o_scene, outer_veg.get("veg"), (), detail=False)
            print(f"  周辺の地面: 面 {len(o_scene['zones'])}・道路 {len(o_scene['roads'])} 本")
        else:
            cv_out.greens(outer_veg.get("veg"))
        ground_model.paint(cv_out, dict(scene, zones=[z for z in scene["zones"] if z[0] >= 40], under=[], paths=[]),
                           None, (), detail=False, survey=sv)
        tm.textures[1] = (TEX_JPEG, cv_out.jpeg(90))
        tm.meta["style"] = {"buildings": 1 if plateau_tiles else 0, "ground": 1, "ground_mat": mat_id,
                            "ground_bounds": [round(float(v), 2) for v in inner_b],
                            "grid_rot": round(scene["grid_rot"], 4)}
        # 川の流れ（向き・岸からの距離・速さ）。ビューアが水面の波を流れに沿って動かす
        fst = ground_model.add_flow(tm, reg, cv_in)
        if fst is not None:
            print(f"  川の流れ: 水面 {fst['water_ha']:.1f} ha（流れのある川 {fst['river_ha']:.1f} ha）/ {fst['size'][0]}×{fst['size'][1]}px")
        if outer_bld:
            tm.meta["style"]["outer_buildings"] = 1          # 周辺にも建物の形がある（地面に屋根の模様を描かない）
        tm.meta["attribution"] = [a_ for a_ in tm.meta["attribution"] if "航空写真" not in a_] + [
            "標高: 国土地理院 標高タイル", "緑地・樹木・車の位置の読み取り: 国土地理院 シームレス空中写真（表示には使っていません）"]
        if sv is not None or luse_zones:
            tm.meta["attribution"].append("道路の形・土地利用: 国土交通省 PLATEAU 3D都市モデル (CC BY 4.0)")
    elif plateau_tiles:
        tm.meta["style"] = {"buildings": 1}
    if photo_ground and vision and cw_polys:
        # 縞を引き直した横断歩道は、写真のぼやけた縞を消して路面で埋める（二重に見えないように）
        pm = vision["pm"]
        tex = np.array(Image.open(io.BytesIO(tm.textures[2][1])).convert("RGB"))
        m = np.zeros(tex.shape[:2], np.uint8)
        for poly in cw_polys:
            P = np.array(poly)
            u, v = pm.to_px(P[:, 0], P[:, 1])
            cv2.fillPoly(m, [np.stack([u, v], -1).round().astype(np.int32)], 255)
        tex = cv2.inpaint(tex, m, 7, cv2.INPAINT_TELEA)
        buf = io.BytesIO()
        Image.fromarray(tex).save(buf, "JPEG", quality=92, optimize=True)
        tm.textures[2] = (TEX_JPEG, buf.getvalue())
        print(f"  横断歩道の写真上の縞を消去: {(m > 0).sum() * pm.mpp ** 2:.0f} m²")
    if detail:
        print("  札幌の建築細部", sapporo.enhance(tm, ground))
    if roads_detail:
        import sapporo_city
        # 地面の画像は圧縮済み。歩道・建物の判定用には材質グリッドだけあればよい。
        del cv_out, cv_in.rgb, outer_osm
        print("  札幌の街路細部", sapporo_city.enhance(tm, ground, roads_detail, zones, kerb_ls, ways, nodes, proj))
    return tm, os.path.join(ROOT, reg["output"])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if len(sys.argv) != 2:
        print("使い方: python tools/make_map.py regions/<地域>.json")
        sys.exit(1)
    build(sys.argv[1])
