"""測量にもとづく道路の形と土地利用（国交省 PLATEAU のベクトルタイル）を読む。

- 道路（tran / LOD1）… 道路の敷地（車道＋歩道）の面。数値地形図（公共測量）由来なので、
  OpenStreetMap の中心線に「車線数からの推定幅」を付けるより、幅も角の丸みも正確。
- 土地利用（luse）… 都市計画基礎調査の区画。青空駐車場・公園・未利用地などが分かる。

使い方:
    sv = Survey(bounds, mpp=0.5)
    for (x, y, data) in tiles(url, cache_dir, lonlat_bbox, 16, cached): sv.add_roads(data, x, y, 16, proj)
    sv.finish()
    sv.measure(pts)   →  (左の道路端までの距離, 右の…, 測れた割合)   ※ 進行方向に対して
"""
from __future__ import annotations

import math
import os

import cv2
import numpy as np

import mvt

SHIFT = 4          # cv2 の固定小数点（1/16 画素）


def tile_range(lon_min, lat_min, lon_max, lat_max, z):
    n = 2 ** z

    def tx(lon):
        return int((lon + 180) / 360 * n)

    def ty(lat):
        return int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n)
    return tx(lon_min), ty(lat_max), tx(lon_max), ty(lat_min)


def tiles(url, cache_dir, bbox, z, cached, log=None):
    """bbox =（西, 南, 東, 北）を覆うタイルを順に返す → (x, y, バイト列)。無いタイルは飛ばす"""
    x0, y0, x1, y1 = tile_range(*bbox, z)
    total, got = (x1 - x0 + 1) * (y1 - y0 + 1), 0
    for x in range(x0, x1 + 1):
        for y in range(y0, y1 + 1):
            data = cached(os.path.join(cache_dir, str(z), str(x), f"{y}.mvt"),
                          url.replace("{z}", str(z)).replace("{x}", str(x)).replace("{y}", str(y)))
            got += 1
            if log and got % 40 == 0:
                log(f"    タイル {got}/{total}")
            if data:
                yield x, y, data


def to_local(ring, extent, x, y, z, proj):
    """タイル内の整数座標の輪 → ローカル座標（m、x 東・y 北）の配列"""
    r = np.asarray(ring, np.float64)
    n = 2.0 ** z
    lon = (x + r[:, 0] / extent) / n * 360.0 - 180.0
    lat = np.degrees(np.arctan(np.sinh(math.pi * (1 - 2 * (y + r[:, 1] / extent) / n))))
    return np.stack([(lon - proj.lon0) * proj.kx, (lat - proj.lat0) * proj.ky], -1)


def polygons(data, x, y, z, proj, layer=None):
    """タイルの面を順に返す → (属性, [輪（ローカル座標）, …])。輪は外周と穴が混ざったまま（偶奇規則で塗る）"""
    for name, lay in mvt.decode(data).items():
        if layer and name != layer:
            continue
        ext = lay["extent"]
        for f in lay["features"]:
            if f["type"] != 3:
                continue
            rings = [to_local(r, ext, x, y, z, proj) for r in f["rings"] if len(r) >= 3]
            if rings:
                yield f["tags"], rings


class Survey:
    """道路の敷地のマスク（1 画素 mpp m）と、そこからの計測"""

    def __init__(self, bounds, mpp=0.5):
        self.x0, self.y0, self.x1, self.y1 = [float(v) for v in bounds]
        self.mpp = mpp
        self.w = int(math.ceil((self.x1 - self.x0) / mpp))
        self.h = int(math.ceil((self.y1 - self.y0) / mpp))
        self.road = np.zeros((self.h, self.w), np.uint8)
        self.polys = []           # 道路の面（輪の配列のリスト、ローカル座標）。地面の画像には、その解像度で描き直す
        self.n_poly = 0

    def _px(self, pts):
        p = np.asarray(pts, np.float64)
        return np.stack([(p[:, 0] - self.x0) / self.mpp, (self.y1 - p[:, 1]) / self.mpp], -1)

    def add_roads(self, data, x, y, z, proj):
        for tags, rings in polygons(data, x, y, z, proj):
            if tags.get("uro_RoadStructureAttribute_uro_sectionType") == "トンネル":
                continue                       # 地下の道路は地表に描かない
            px = [(self._px(r) * (1 << SHIFT)).round().astype(np.int32) for r in rings]
            cv2.fillPoly(self.road, px, 1, lineType=cv2.LINE_8, shift=SHIFT)
            self.polys.append(rings)
            self.n_poly += 1

    def finish(self):
        # タイルの継ぎ目にできる 1 画素のすき間を閉じる
        self.road = cv2.morphologyEx(self.road, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        return self

    def raster(self, bounds, w, h):
        """道路の面を、別の範囲・大きさの格子に描く（0 / 1）"""
        bx0, by0, bx1, by1 = bounds
        kx, ky = w / (bx1 - bx0) * (1 << SHIFT), h / (by1 - by0) * (1 << SHIFT)
        m = np.zeros((h, w), np.uint8)
        for rings in self.polys:
            if all(r[:, 0].max() < bx0 or r[:, 0].min() > bx1 or r[:, 1].max() < by0 or r[:, 1].min() > by1 for r in rings):
                continue
            px = [np.stack([(r[:, 0] - bx0) * kx, (by1 - r[:, 1]) * ky], -1).round().astype(np.int32) for r in rings]
            cv2.fillPoly(m, px, 1, lineType=cv2.LINE_8, shift=SHIFT)
        return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    @property
    def area_ha(self):
        return float(self.road.sum()) * self.mpp ** 2 / 1e4

    def on_road(self, x, y):
        u, v = int((x - self.x0) / self.mpp), int((self.y1 - y) / self.mpp)
        return 0 <= u < self.w and 0 <= v < self.h and bool(self.road[v, u])

    def _reach(self, x, y, dx, dy, limit):
        """(x, y) から (dx, dy) の向きに進み、道路の敷地を出るまでの距離（出なければ limit）"""
        step = self.mpp * 0.5
        n = int(limit / step)
        t = np.arange(1, n + 1) * step
        u = ((x + dx * t - self.x0) / self.mpp).astype(np.int64)
        v = ((self.y1 - (y + dy * t)) / self.mpp).astype(np.int64)
        ok = (u >= 0) & (u < self.w) & (v >= 0) & (v < self.h)
        inside = np.zeros(n, bool)
        inside[ok] = self.road[v[ok], u[ok]] > 0
        out = np.nonzero(~inside)[0]
        return float(t[out[0]] - step * 0.5) if len(out) else float(limit)

    def measure(self, pts, step=4.0, limit=45.0):
        """道の中心線 pts に沿って、左右の道路端までの距離を測る。
        → (左の中央値, 右の中央値, 中心線が道路の敷地に乗っていた割合)。測れなければ None"""
        left, right, hit, tot = [], [], 0, 0
        for a, b in zip(pts, pts[1:]):
            L = math.dist(a, b)
            if L < 1e-3:
                continue
            dx, dy = (b[0] - a[0]) / L, (b[1] - a[1]) / L
            nx, ny = -dy, dx
            for k in range(max(1, int(L / step))):
                s = (k + 0.5) * L / max(1, int(L / step))
                x, y = a[0] + dx * s, a[1] + dy * s
                if not (self.x0 <= x <= self.x1 and self.y0 <= y <= self.y1):
                    continue
                tot += 1
                if not self.on_road(x, y):
                    continue
                hit += 1
                left.append(self._reach(x, y, nx, ny, limit))
                right.append(self._reach(x, y, -nx, -ny, limit))
        if tot == 0 or hit < 2:
            return None
        # 交差点では道路端が遠のくので、中央値ではなく狭い側（25% 点）を「ふつうの区間」の値とする
        return float(np.percentile(left, 25)), float(np.percentile(right, 25)), hit / tot



# ---------------------------------------------------------------- 道路の幅を決める
def sidewalk_for(row_w):
    """道路の敷地の幅 → 片側の歩道の幅（m）。札幌の道路は「間」で割り付けられていて、歩道は幅のおよそ 2 割
    （6 間 = 10.9 m: 歩道 1 間 / 8 間: 1.5 間 / 11 間 = 20 m: 2 間 / 15 間: 3 間 / 20 間 = 36 m: 4 間）"""
    if row_w < 10.0:
        return 0.0
    return max(1.6, min(7.3, row_w * 0.19))


def apply_to_ways(sv, ways, nodes, proj, drive, default_half, log=None):
    """車道の中心線ごとに道路の敷地を測り、タグに書き込む:
        width         … 車道の幅（m）
        tm3d:sw_l/r   … 左右の歩道の幅（m、0 = 歩道なし）
        tm3d:row      … 道路の敷地の幅（測れた道の印）
    default_half(tags, hw) → 車線数などから推定した車道の半幅（測れないとき・片側が開いているときに使う）"""
    st = {"ways": 0, "measured": 0, "two_side": 0, "one_side": 0, "narrow": 0, "ped": 0, "km": 0.0, "dw": []}
    for _wid, (refs, t) in ways.items():
        hw = t.get("highway")
        if hw not in drive and hw != "pedestrian":
            continue
        if t.get("area") == "yes" or t.get("tunnel") in ("yes", "building_passage") or t.get("bridge", "no") != "no":
            continue
        try:
            if int(float(t.get("layer", 0))) != 0:
                continue
        except ValueError:
            pass
        if len(refs) < 2 or any(r not in nodes for r in refs):
            continue
        pts = [proj.local(nodes[r][0], nodes[r][1]) for r in refs]
        st["ways"] += 1
        m = sv.measure(pts)
        if not m or m[2] < 0.6:
            continue
        dl, dr, _cov = m
        length = sum(math.dist(a, b) for a, b in zip(pts, pts[1:]))
        h0 = default_half(t, hw)
        old_w = 2 * h0
        FAR = 9.5          # 車道の端からこれ以上先に道路端がある側は「開いている」（中央分離帯・並行する車道・広場）
        open_l, open_r = dl > max(h0 + FAR, 16.0), dr > max(h0 + FAR, 16.0)
        if hw == "pedestrian":
            if open_l or open_r:
                continue
            t["width"] = f"{max(dl, dr) * 2 + 1.0:.2f}"
            t["tm3d:row"] = f"{dl + dr:.2f}"
            st["ped"] += 1
            continue
        no_walk = t.get("sidewalk") in ("no", "none")
        if not open_l and not open_r:
            row = dl + dr
            sw = 0.0 if (no_walk or hw in ("service", "living_street") and row < 11.0) else sidewalk_for(row)
            half = max(min(dl, dr) - sw, 1.4)
            swl, swr = (max(dl - half, 0.0), max(dr - half, 0.0)) if sw > 0 else (0.0, 0.0)
            st["two_side" if sw > 0 else "narrow"] += 1
        else:
            # 片側（または両側）が開いている: 車道の幅は車線数から。閉じている側だけ、道路端まで歩道にする
            row = 0.0
            half = h0
            sides = []
            for d, op in ((dl, open_l), (dr, open_r)):
                gap = d - half
                sides.append(0.0 if (op or no_walk or gap < 1.2) else min(gap, 7.5))
            swl, swr = sides
            if not open_l and dl - half < 1.2:
                half = min(half, dl) if dl >= 1.5 else half
            if not open_r and dr - half < 1.2:
                half = min(half, dr) if dr >= 1.5 else half
            st["one_side"] += 1
        t["width"] = f"{2 * half:.2f}"
        t["tm3d:sw_l"], t["tm3d:sw_r"] = f"{swl:.2f}", f"{swr:.2f}"
        t["tm3d:row"] = f"{row:.2f}"
        closed = [d for d, op in ((dl, open_l), (dr, open_r)) if not op]
        t["tm3d:reach"] = f"{max(closed) if closed else half:.2f}"
        st["measured"] += 1
        st["km"] += length / 1000
        st["dw"].append((2 * half - old_w, length))
    return st


# ---------------------------------------------------------------- 土地利用
LUSE_KIND = (("青空駐車場", "parking"), ("屋外展示場", "parking"), ("未利用宅地", "vacant"), ("資材置場", "yard"),
             ("屋外運動場", "sport"), ("指定道路", "lane"), ("その他道路", "lane"))


def land_use(data, x, y, z, proj, min_area=20.0):
    """土地利用タイルから、地面の塗り分けに使う区画を返す → (種類, ID, 外周, [穴, …])（ローカル座標）"""
    for name, lay in mvt.decode(data).items():
        ext = lay["extent"]
        for f in lay["features"]:
            if f["type"] != 3:
                continue
            org = str(f["tags"].get("uro_orgLandUse", ""))
            kind = next((k for key, k in LUSE_KIND if key in org), None)
            if not kind:
                continue
            cur = None
            for r in f["rings"]:
                if len(r) < 3:
                    continue
                if mvt.ring_area(r) > 0:                    # 外周（タイル座標では面積が正）
                    if cur:
                        yield (kind, f["tags"].get("gml_id"), *cur)
                    cur = (to_local(r, ext, x, y, z, proj), [])
                elif cur:
                    cur[1].append(to_local(r, ext, x, y, z, proj))
            if cur:
                yield (kind, f["tags"].get("gml_id"), *cur)


def ring_area_m2(p):
    return 0.5 * abs(float(np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1))))
