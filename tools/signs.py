"""店舗・施設の名前から看板を作り、建物の壁面に取り付ける。

- OpenStreetMap の店舗ノード（名前・種類・ブランド）から看板の文字と配色を決める
- 看板の位置は、店舗の点から水平に光線を飛ばして一番近い建物の壁（PLATEAU の形状）を探す
- 1 階の店は壁に平行な横長の看板、同じ建物の 2 軒目以降は縦長の袖看板として上へ積む
- 看板の絵はまとめて 1 枚以上のテクスチャ（アトラス）に描く
"""
from __future__ import annotations

import hashlib
import math
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_PATHS = ["C:/Windows/Fonts/meiryob.ttc", "C:/Windows/Fonts/YuGothB.ttc", "C:/Windows/Fonts/msgothic.ttc",
              "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", "/System/Library/Fonts/ヒラギノ角ゴシック W6.ttc"]
PX_PER_M = 80          # 看板テクスチャの解像度（1 m あたりの画素数）
ATLAS = 4096

SKIP = {"atm", "vending_machine", "bicycle_rental", "bicycle_parking", "parking", "parking_entrance", "toilets",
        "bench", "waste_basket", "telephone", "post_box", "information", "artwork", "fountain", "drinking_water",
        "taxi", "bus_station", "motorcycle_parking", "charging_station", "clock", "shelter", "smoking_area",
        "recycling", "photo_booth", "loading_dock", "events_venue", "attraction", "viewpoint", "picnic_site"}

# (背景, 文字, 帯の色 or None)
BRANDS = [
    (("セブン-イレブン", "セブンイレブン", "7-Eleven"), ((250, 250, 248), (0, 128, 70), [(240, 130, 0), (225, 30, 40), (0, 140, 80)])),
    (("ローソン", "LAWSON"), ((0, 104, 183), (255, 255, 255), None)),
    (("ファミリーマート", "FamilyMart"), ((250, 250, 250), (0, 90, 170), [(0, 160, 80), (0, 90, 170)])),
    (("セイコーマート",), ((243, 152, 0), (255, 255, 255), None)),
    (("マクドナルド", "McDonald"), ((210, 25, 30), (255, 200, 20), None)),
    (("スターバックス", "Starbucks"), ((0, 100, 65), (255, 255, 255), None)),
    (("ドトール",), ((30, 30, 30), (240, 190, 40), None)),
    (("タリーズ",), ((25, 45, 70), (255, 255, 255), None)),
    (("ユニクロ", "UNIQLO"), ((220, 20, 30), (255, 255, 255), None)),
    (("郵便局",), ((220, 30, 30), (255, 255, 255), None)),
    (("ツルハ", "サツドラ", "マツモトキヨシ"), ((255, 210, 0), (20, 60, 140), None)),
]
CATEGORY = {
    "restaurant": [((140, 25, 25), (255, 255, 255)), ((40, 40, 40), (255, 255, 255)), ((245, 238, 220), (90, 30, 20))],
    "fast_food": [((215, 70, 20), (255, 255, 255)), ((250, 200, 30), (150, 20, 20))],
    "cafe": [((80, 55, 40), (250, 235, 205)), ((235, 225, 205), (70, 45, 30))],
    "pub": [((25, 25, 28), (255, 205, 70)), ((120, 20, 20), (255, 255, 255)), ((245, 240, 225), (30, 30, 30))],
    "bar": [((20, 20, 35), (120, 220, 255)), ((25, 25, 28), (255, 205, 70))],
    "hotel": [((20, 35, 70), (230, 200, 120)), ((245, 245, 245), (20, 50, 100))],
    "bank": [((20, 55, 120), (255, 255, 255)), ((0, 110, 90), (255, 255, 255))],
    "pharmacy": [((255, 255, 255), (0, 130, 60))],
    "clinic": [((255, 255, 255), (20, 100, 170))],
    "karaoke_box": [((120, 30, 140), (255, 255, 255)), ((230, 40, 120), (255, 255, 255))],
    "convenience": [((255, 255, 255), (0, 120, 60))],
    "shop": [((245, 245, 245), (30, 30, 30)), ((30, 30, 30), (255, 255, 255)), ((180, 30, 60), (255, 255, 255))],
    "office": [((70, 75, 80), (255, 255, 255))],
    "default": [((40, 90, 150), (255, 255, 255)), ((240, 240, 240), (40, 40, 40))],
}
CAT_OF = {"doctors": "clinic", "dentist": "clinic", "hospital": "clinic", "veterinary": "clinic",
          "ice_cream": "cafe", "nightclub": "bar", "biergarten": "pub", "food_court": "restaurant",
          "guest_house": "hotel", "hostel": "hotel", "apartment": "hotel", "motel": "hotel"}


def _font(size):
    for p in FONT_PATHS:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def style_of(tags, name):
    for keys, st in BRANDS:
        if any(k in name or k == tags.get("brand") or k in (tags.get("brand") or "") for k in keys):
            return st
    kind = tags.get("shop") and ("convenience" if tags.get("shop") == "convenience" else "shop") \
        or tags.get("amenity") or tags.get("tourism") or ("office" if "office" in tags else "default")
    kind = CAT_OF.get(kind, kind)
    pal = CATEGORY.get(kind, CATEGORY["default"])
    h = int(hashlib.md5(name.encode()).hexdigest(), 16)
    bg, fg = pal[h % len(pal)]
    return bg, fg, None


def candidates(nodes, proj):
    """看板にする店舗・施設（x, y, 名前, タグ）"""
    out = []
    for _, (lat, lon, t) in nodes.items():
        name = t.get("name:ja") or t.get("name") or t.get("brand:ja") or t.get("brand")
        if not name:
            continue
        kind = t.get("shop") or t.get("amenity") or t.get("tourism") or t.get("office") or t.get("craft") \
            or t.get("leisure")
        if not kind or kind in SKIP:
            continue
        if t.get("location") == "underground" or (t.get("level") or "").startswith("-"):
            continue  # 地下街の店は外から見えない
        x, y = proj.local(lat, lon)
        out.append((float(x), float(y), name.strip(), t))
    return out


# ------------------------------------------------------------------ 絵を描く
def render(text, style, vertical):
    bg, fg, stripes = style
    if vertical:
        cw = int(0.9 * PX_PER_M)               # 袖看板の幅 0.9 m → 文字 0.67 m
        fs = int(cw * 0.74)
        font = _font(fs)
        chars = [c for c in text if c.strip()][:10]
        step = int(fs * 1.06)
        h = step * len(chars) + int(fs * 0.6)
        img = Image.new("RGB", (cw, h), bg)
        d = ImageDraw.Draw(img)
        y = int(fs * 0.3)
        for c in chars:
            rot = c in "ーｰ-－〜～" or c.isascii() and c.isalnum()
            if rot and c in "ーｰ-－〜～":
                tmp = Image.new("RGB", (step, step), bg)
                ImageDraw.Draw(tmp).text((step / 2, step / 2), c, font=font, fill=fg, anchor="mm")
                img.paste(tmp.rotate(-90), ((cw - step) // 2, y))
            else:
                d.text((cw / 2, y + step / 2), c, font=font, fill=fg, anchor="mm")
            y += step
        d.rectangle([0, 0, cw - 1, h - 1], outline=tuple(int(c * 0.6) for c in bg), width=3)
        return img
    hgt = int(1.15 * PX_PER_M)                 # 横長看板の高さ 1.15 m
    fs = int(hgt * 0.62)
    font = _font(fs)
    tw = font.getlength(text)
    if tw > 13.0 * PX_PER_M:                   # 長すぎる名前は文字を小さく
        fs = max(int(fs * 13.0 * PX_PER_M / tw), 24)
        font = _font(fs)
        tw = font.getlength(text)
    w = int(tw + hgt * 0.9)
    img = Image.new("RGB", (w, hgt), bg)
    d = ImageDraw.Draw(img)
    top = 0
    if stripes:
        sh = max(hgt // 14, 3)
        for i, c in enumerate(stripes):
            d.rectangle([0, hgt - (i + 1) * sh, w, hgt - i * sh], fill=c)
        top = -len(stripes) * sh // 2
    d.text((w / 2, hgt / 2 + top), text, font=font, fill=fg, anchor="mm")
    d.rectangle([0, 0, w - 1, hgt - 1], outline=tuple(int(c * 0.6) for c in bg), width=3)
    return img


class Atlas:
    """看板の絵を棚詰めでアトラスへ並べる"""

    def __init__(self):
        self.pages = []
        self._new()

    def _new(self):
        self.pages.append(Image.new("RGB", (ATLAS, ATLAS), (128, 128, 128)))
        self.x = self.y = self.row = 0

    def add(self, img):
        w, h = img.size
        if self.x + w + 2 > ATLAS:
            self.x, self.y, self.row = 0, self.y + self.row + 2, 0
        if self.y + h + 2 > ATLAS:
            self._new()
        self.pages[-1].paste(img, (self.x + 1, self.y + 1))
        u0, v0 = (self.x + 1.5) / ATLAS, (self.y + 1.5) / ATLAS
        u1, v1 = (self.x + w + 0.5) / ATLAS, (self.y + h + 0.5) / ATLAS
        self.x += w + 2
        self.row = max(self.row, h)
        return len(self.pages) - 1, (u0, v0, u1, v1)

    def trimmed(self):
        """最後のページは使った高さまで切り詰める（高さは 2 の累乗に）"""
        out = list(self.pages)
        used = self.y + self.row + 2
        hh = 256
        while hh < used:
            hh *= 2
        out[-1] = out[-1].crop((0, 0, ATLAS, min(hh, ATLAS)))
        return out


# ------------------------------------------------------------------ 壁を探す
class Walls:
    """建物メッシュの鉛直な面（壁）だけを集め、水平な光線との交差を調べる"""

    def __init__(self, meshes, cell=25.0):
        tris, nors, feats = [], [], []
        for m in meshes:
            P = np.asarray(m.positions, np.float64)
            I = np.asarray(m.indices).reshape(-1, 3)
            T = P[I]
            gn = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
            ln = np.linalg.norm(gn, axis=1) + 1e-12
            gn = gn / ln[:, None]
            ok = (np.abs(gn[:, 2]) < 0.3) & (ln > 0.05)
            if m.normals is not None:   # 外向きはデータの法線に合わせる
                vn = np.asarray(m.normals, np.float64)[I].mean(1)
                flip = (vn * gn).sum(1) < 0
                gn[flip] *= -1
            tris.append(T[ok]); nors.append(gn[ok])
            feats.append(np.asarray(m.features)[I[ok, 0]] if m.features is not None else np.zeros(ok.sum(), np.uint32))
        self.T = np.concatenate(tris) if tris else np.zeros((0, 3, 3))
        self.N = np.concatenate(nors) if nors else np.zeros((0, 3))
        self.F = np.concatenate(feats) if feats else np.zeros(0, np.uint32)
        self.cell = cell
        self.grid = {}
        lo = self.T[:, :, :2].min(1)
        hi = self.T[:, :, :2].max(1)
        for i, (a, b) in enumerate(zip(lo, hi)):
            for gx in range(int(a[0] // cell), int(b[0] // cell) + 1):
                for gy in range(int(a[1] // cell), int(b[1] // cell) + 1):
                    self.grid.setdefault((gx, gy), []).append(i)

    def near(self, x, y, r):
        c = self.cell
        ids = set()
        for gx in range(int((x - r) // c), int((x + r) // c) + 1):
            for gy in range(int((y - r) // c), int((y + r) // c) + 1):
                ids.update(self.grid.get((gx, gy), ()))
        return np.fromiter(ids, np.int64)

    def cast(self, o, dirs, ids):
        """o から各方向へ光線を飛ばし、(t, 三角形番号) を返す（当たらなければ inf）"""
        T = self.T[ids]
        e1, e2 = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
        res = []
        for d in dirs:
            p = np.cross(d, e2)
            det = (e1 * p).sum(1)
            with np.errstate(divide="ignore", invalid="ignore"):
                inv = np.divide(1., det, out=np.zeros_like(det), where=np.abs(det) > 1e-9)
                s = o - T[:, 0]
                u = (s * p).sum(1) * inv
                q = np.cross(s, e1)
                v = (q * d).sum(1) * inv
                t = (e2 * q).sum(1) * inv
            ok = (np.abs(det) > 1e-9) & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0.05)
            if ok.any():
                k = np.argmin(np.where(ok, t, np.inf))
                res.append((float(t[k]), int(ids[k])))
            else:
                res.append((math.inf, -1))
        return res


# ------------------------------------------------------------------ 本体
def build_signs(cands, walls: Walls, ground, inside=None, max_dist=22.0):
    """看板のメッシュ材料（ページごとの pos/uv/nor/idx）とアトラス画像を作る"""
    atlas = Atlas()
    geo = {}            # page -> lists
    per_building = {}   # 建物 → 袖看板の段数・位置
    used_names = set()
    n_fascia = n_blade = 0
    lights = []         # 夜の店先の明かり（x, y）
    angs = np.linspace(0, 2 * math.pi, 32, endpoint=False)
    dirs = np.c_[np.cos(angs), np.sin(angs), np.zeros_like(angs)]

    def quad(page, corners, uv, n):
        g = geo.setdefault(page, ([], [], [], []))
        base = len(g[0])
        u0, v0, u1, v1 = uv
        g[0].extend(corners)
        g[1].extend([(u0, v1), (u1, v1), (u1, v0), (u0, v0)])
        g[2].extend([n] * 4)
        g[3].extend([base, base + 1, base + 2, base, base + 2, base + 3])

    def rim(page, uv, size, a, b, z0, z1, depth):
        """看板の箱の側面。a→b が正面の下辺、depth は奥行きのベクトル。縁の色（絵の外枠）で塗る"""
        u0, v0, u1, v1 = uv
        du, dv = (u1 - u0) / size[0], (v1 - v0) / size[1]
        e = (u0 + du * 0.5, v0 + dv * 0.5, u0 + du * 1.5, v0 + dv * 1.5)   # 外枠の 1 画素
        a, b, d = np.asarray(a, float), np.asarray(b, float), np.asarray(depth, float)
        al = (b - a) / (np.linalg.norm(b - a) + 1e-9)
        A0, B0, A1, B1 = a, b, a + d, b + d
        quad(page, [(*A0[:2], z1), (*B0[:2], z1), (*B1[:2], z1), (*A1[:2], z1)], e, (0, 0, 1))      # 上
        quad(page, [(*A1[:2], z0), (*B1[:2], z0), (*B0[:2], z0), (*A0[:2], z0)], e, (0, 0, -1))     # 下
        quad(page, [(*A1[:2], z0), (*A0[:2], z0), (*A0[:2], z1), (*A1[:2], z1)], e, tuple(-al))     # 端
        quad(page, [(*B0[:2], z0), (*B1[:2], z0), (*B1[:2], z1), (*B0[:2], z1)], e, tuple(al))

    for x, y, name, tags in cands:
        key = (name, round(x / 30), round(y / 30))
        if key in used_names:
            continue
        gz = float(ground(np.array([x]), np.array([y]))[0])
        o = np.array([x, y, gz + 3.6])
        ids = walls.near(x, y, max_dist)
        if not len(ids):
            continue
        hits = walls.cast(o, dirs, ids)
        found = None
        for t, tri in sorted(hits):
            if tri < 0 or t > max_dist:
                break
            k = hits.index((t, tri))
            hit = o + dirs[k] * t
            n = walls.N[tri].copy()
            n[2] = 0
            n /= np.linalg.norm(n) + 1e-12
            if inside is not None:
                # 壁のどちら側が屋外かを建物の輪郭で確かめる（データの法線が内向きの壁もあるため）
                a, b = inside(*(hit + n * 1.2)[:2]), inside(*(hit - n * 1.2)[:2])
                if a and not b:
                    n = -n
                elif a and b:
                    continue   # 建物どうしの境の壁
            found = (t, tri, hit, n)
            break
        if found is None:
            continue
        t, tri, hit, n = found
        used_names.add(key)
        along = np.array([-n[1], n[0], 0.0])
        fid = int(walls.F[tri])
        style = style_of(tags, name)
        b = per_building.setdefault(fid if fid else (round(hit[0]), round(hit[1])), {"count": 0})
        if b["count"] == 0:
            # 1 軒目: 1 階の上に壁と平行な横長看板。壁からはみ出す分は縮める
            img = render(name, style, False)
            w, h = img.size[0] / PX_PER_M, img.size[1] / PX_PER_M
            T = walls.T[tri]
            proj_ = (T - hit) @ along
            room = 2 * min(-proj_.min(), proj_.max())   # 当たった壁三角形の中で使える幅
            if room < w and room > 1.2:
                s = room / w
                w, h = w * s, h * s
            c = hit + n * 0.12
            z0 = gz + 3.1
            p = [c - along * w / 2, c + along * w / 2]
            corners = [(*p[0][:2], z0), (*p[1][:2], z0), (*p[1][:2], z0 + h), (*p[0][:2], z0 + h)]
            page, uv = atlas.add(img)
            quad(page, corners, uv, tuple(n))
            rim(page, uv, img.size, p[0], p[1], z0, z0 + h, -n * 0.14)   # 箱の側面（壁まで）
            b.update(base=hit, n=n, along=along, gz=gz, z=gz + 4.8)
            n_fascia += 1
            lights.append((float(c[0] + n[0] * 1.5), float(c[1] + n[1] * 1.5)))
        else:
            # 2 軒目以降: 縦長の袖看板を壁から突き出して上へ積む
            img = render(name, style, True)
            w, h = img.size[0] / PX_PER_M, img.size[1] / PX_PER_M
            bn, ba = b["n"], b["along"]
            root = b["base"] + ba * (1.6 if b["count"] % 2 else -1.6) * (1 if fid % 2 else -1)
            z0 = b["z"] if b["count"] % 2 else b.get("z2", b["z"])
            page, uv = atlas.add(img)
            c0 = root + bn * 0.15
            c1 = c0 + bn * w
            T = 0.09                                     # 箱の厚みの半分
            for side in (1, -1):
                # side の側から見たとき、画面の右は side > 0 なら壁側（-bn）、side < 0 なら外側（+bn）。
                # 文字は左から右へ読むので、左端になる角から並べる
                o = ba * (T * side)
                l, r = (c1, c0) if side > 0 else (c0, c1)
                corners = [(*(l + o)[:2], z0), (*(r + o)[:2], z0), (*(r + o)[:2], z0 + h), (*(l + o)[:2], z0 + h)]
                quad(page, corners, uv, tuple(ba * side))
            rim(page, uv, img.size, c0 - ba * T, c1 - ba * T, z0, z0 + h, ba * (2 * T))
            if b["count"] % 2:
                b["z"] = z0 + h + 0.25
            else:
                b["z2"] = z0 + h + 0.25
            n_blade += 1
        b["count"] += 1
    return geo, atlas.trimmed(), n_fascia, n_blade, lights
