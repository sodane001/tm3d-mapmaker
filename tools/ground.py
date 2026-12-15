"""地面を航空写真ではなく「モデル」として作る。

土地の使われ方（OpenStreetMap）と、航空写真から読み取った緑の広がりをもとに、
地面を材質ごとに塗り分けた 2 枚の画像を作る:

- 色の画像   … 材質の基本の色（遠くから見た色。ビューアはこれに質感を重ねる）
- 材質の画像 … 1 画素 = 材質の番号（アスファルト・舗装・芝・土・砂利・水 …）

写真そのものは表示に使わない（木・車・路面標示・緑地の読み取りにだけ使う）。
"""
from __future__ import annotations

import io
import math

import cv2
import numpy as np
from PIL import Image

# 材質の番号（ビューアのシェーダと共通。街路メッシュの頂点色 α にも同じ番号を入れる）
ASPHALT, SIDEWALK, CURB, GRASS, PATH_PARK, PATH_TOWN, PLAZA, PARKING, SOIL, BALLAST = 1, 2, 3, 4, 5, 6, 7, 8, 9, 10
CONCRETE, GRAVEL, WOOD, FIELD, WATER, COURT, LOT = 11, 12, 13, 14, 15, 16, 17

COLOR = {
    ASPHALT: (62, 64, 68), SIDEWALK: (178, 172, 162), CURB: (196, 194, 188), GRASS: (86, 128, 60),
    PATH_PARK: (198, 186, 160), PATH_TOWN: (172, 168, 160), PLAZA: (186, 180, 170), PARKING: (72, 74, 78),
    SOIL: (176, 152, 112), BALLAST: (120, 110, 98), CONCRETE: (146, 146, 142), GRAVEL: (158, 152, 140),
    WOOD: (66, 102, 52), FIELD: (132, 124, 82), WATER: (46, 74, 92), COURT: (60, 112, 98), LOT: (112, 112, 110),
}
TRACK_RED = (150, 86, 68)
POOL_BLUE = (96, 170, 200)
SOFT = {0, GRAVEL, LOT, SOIL, CONCRETE, FIELD, BALLAST}       # 写真の緑で上書きしてよい材質

ROAD_W = {"motorway": 14, "trunk": 14, "primary": 13, "secondary": 10, "tertiary": 8, "unclassified": 6,
          "residential": 5.5, "living_street": 4.5, "service": 4, "pedestrian": 5, "footway": 2.5, "path": 2,
          "cycleway": 2.2, "steps": 2.5, "track": 3}
WATER_W = {"river": 14, "canal": 6, "stream": 2.5, "ditch": 1.5, "drain": 1.5}


def veg_mask(img: np.ndarray, mpp: float, exclude=None) -> np.ndarray:
    """航空写真から緑を読み取る → uint8（0 = なし, 1 = 芝・草地, 2 = 木立）"""
    f = img.astype(np.float32)
    R, G, B = f[..., 0], f[..., 1], f[..., 2]
    exg = 2 * G - R - B
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    k = max(int(round(1.6 / mpp)) | 1, 3)
    mu = cv2.blur(gray, (k, k))
    sd = np.sqrt(np.maximum(cv2.blur(gray * gray, (k, k)) - mu * mu, 0))
    green = (exg > 16) | ((exg > 9) & (gray < 72) & (G > R + 4))
    green = green.astype(np.uint8)
    if exclude is not None:
        green[exclude > 0] = 0
    r = max(int(round(0.9 / mpp)), 1)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    green = cv2.morphologyEx(green, cv2.MORPH_OPEN, ker)
    green = cv2.morphologyEx(green, cv2.MORPH_CLOSE, ker)
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(green, 8)     # 小さな緑のしみ（車・屋根の色）は捨てる
    keep = stats[:, cv2.CC_STAT_AREA] * mpp * mpp >= 9.0
    keep[0] = False
    green = keep[lbl]
    out = np.zeros(green.shape, np.uint8)
    out[green] = 1
    out[green & (cv2.blur(sd, (k, k)) > 7.0)] = 2
    return out


def area_material(t: dict):
    """OSM のタグ → (材質, 色, 重ね順)。地面に関係しない面は None"""
    lu, na, le, am = t.get("landuse"), t.get("natural"), t.get("leisure"), t.get("amenity")
    su, sp = t.get("surface", ""), t.get("sport", "")
    if t.get("building") or t.get("building:part") or t.get("indoor") or t.get("tunnel"):
        return None
    try:
        if int(float(t.get("layer", 0))) != 0:
            return None
    except ValueError:
        pass
    if na == "water" or t.get("waterway") in ("riverbank", "dock") or lu in ("basin", "reservoir"):
        return WATER, COLOR[WATER], 60
    if le == "swimming_pool":
        return COURT, POOL_BLUE, 58
    if (t.get("highway") in ("pedestrian", "footway") and t.get("area") == "yes") or t.get("place") == "square":
        return PLAZA, COLOR[PLAZA], 55
    if am == "parking" and t.get("parking", "surface") in ("surface", "lane", "street_side", "yes"):
        return PARKING, COLOR[PARKING], 50
    if le == "track":
        return COURT, TRACK_RED, 46
    if le == "pitch":
        if su in ("grass", "artificial_turf") or any(k in sp for k in ("soccer", "football", "rugby", "hockey", "golf")):
            return GRASS, (78, 134, 62), 45
        if any(k in sp for k in ("tennis", "basketball", "volleyball", "futsal", "badminton", "skate")):
            return COURT, COLOR[COURT], 45
        return SOIL, COLOR[SOIL], 45
    if le == "playground":
        return SOIL, (186, 164, 126), 44
    if na in ("wood",) or lu == "forest":
        return WOOD, COLOR[WOOD], 32
    if le in ("park", "garden", "dog_park", "golf_course", "nature_reserve") or na in ("scrub", "heath", "grassland", "wetland") \
            or lu in ("grass", "village_green", "recreation_ground", "meadow", "greenfield", "flowerbed"):
        return GRASS, COLOR[GRASS], 30
    if na in ("sand", "beach", "shingle"):
        return SOIL, (196, 182, 150), 30
    if lu in ("farmland", "farmyard", "orchard", "allotments", "plant_nursery", "vineyard"):
        return FIELD, COLOR[FIELD], 24
    if am in ("school", "kindergarten", "college"):
        return SOIL, (182, 160, 124), 20
    if am in ("university", "hospital", "grave_yard") or lu in ("cemetery", "religious", "education"):
        return GRAVEL, COLOR[GRAVEL], 18
    if lu == "railway":
        return BALLAST, COLOR[BALLAST], 14
    if lu in ("construction", "brownfield", "landfill", "quarry"):
        return SOIL, (160, 140, 110), 14
    if lu in ("commercial", "retail", "industrial", "garages", "depot"):
        return LOT, COLOR[LOT], 10
    if lu == "residential":
        return GRAVEL, (150, 146, 136), 8
    return None


class Canvas:
    """色の画像と材質の画像を同じ形で塗る"""

    def __init__(self, bounds, w, h, base=LOT, color=None):
        self.x0, self.y0, self.x1, self.y1 = bounds
        self.w, self.h = w, h
        self.mpp = (self.x1 - self.x0) / w
        # 画像の縦横は別々に整数に丸められる。縦にも横の縮尺を使うと南端で 1 画素以上ずれる。
        self.mpp_y = (self.y1 - self.y0) / h
        self.rgb = np.empty((h, w, 3), np.uint8)
        self.rgb[:] = color or COLOR[base]
        self.mat = np.full((h, w), base, np.uint8)

    def _px(self, pts):
        p = np.asarray(pts, np.float64)
        u = (p[:, 0] - self.x0) / (self.x1 - self.x0) * self.w
        v = (self.y1 - p[:, 1]) / (self.y1 - self.y0) * self.h
        return np.stack([u, v], -1)

    def _vis(self, px):
        return not (px[:, 0].max() < 0 or px[:, 0].min() > self.w or px[:, 1].max() < 0 or px[:, 1].min() > self.h)

    def fill(self, ring, holes, mat, color=None):
        px = self._px(ring)
        if not self._vis(px):
            return
        polys = [(px * 16).round().astype(np.int32)] + [(self._px(h) * 16).round().astype(np.int32) for h in holes or ()]
        c = color or COLOR[mat]
        cv2.fillPoly(self.rgb, polys, c, lineType=cv2.LINE_AA, shift=4)
        cv2.fillPoly(self.mat, polys, int(mat), lineType=cv2.LINE_8, shift=4)

    def line(self, pts, width, mat, color=None):
        if len(pts) < 2:
            return
        px = self._px(pts)
        if not self._vis(px):
            return
        th = max(int(round(width / self.mpp)), 1)
        p = [(px * 16).round().astype(np.int32)]
        c = color or COLOR[mat]
        cv2.polylines(self.rgb, p, False, c, th, cv2.LINE_AA, 4)
        cv2.polylines(self.mat, p, False, int(mat), th, cv2.LINE_8, 4)

    def greens(self, veg):
        """写真から読み取った緑を、舗装されていない地面に重ねる"""
        if veg is None:
            return 0
        if veg.shape != self.mat.shape:
            veg = cv2.resize(veg, (self.w, self.h), interpolation=cv2.INTER_NEAREST)
        soft = np.isin(self.mat, list(SOFT))
        lawn, trees = soft & (veg == 1), soft & (veg == 2)
        self.rgb[lawn] = COLOR[GRASS]
        self.mat[lawn] = GRASS
        self.rgb[trees] = (72, 110, 54)
        self.mat[trees] = WOOD
        return int(lawn.sum() + trees.sum())

    def soften(self):
        """材質の境目をわずかにぼかして、ぎざぎざを目立たなくする"""
        self.rgb = cv2.GaussianBlur(self.rgb, (0, 0), 0.6)

    def jpeg(self, quality=92):
        buf = io.BytesIO()
        Image.fromarray(self.rgb).save(buf, "JPEG", quality=quality, subsampling=0, optimize=False)
        return buf.getvalue()

    def mat_png(self, step=2):
        buf = io.BytesIO()
        Image.fromarray(np.ascontiguousarray(self.mat[::step, ::step])).save(buf, "PNG", optimize=False)
        return buf.getvalue()

    def shore_png(self, step=2):
        """水際までの符号付き距離。128 が境界で水面側が正、1 目盛り 5 cm。"""
        w = np.ascontiguousarray(self.mat == 15, dtype=np.uint8)
        h0, w0 = w.shape
        size = ((w0+step-1)//step, (h0+step-1)//step)
        # 元の解像度で岸を求めてから面積平均。画像の拡大時にも階段状になりにくい。
        def side(mask):
            d = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
            np.subtract(d, .5, out=d)
            np.clip(d, 0., 7./self.mpp, out=d)
            return cv2.resize(d, size, interpolation=cv2.INTER_AREA)
        signed = side(w) - side(1-w)
        encoded = np.clip(np.rint(128.+signed*(20.*self.mpp)),0.,255.).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(encoded).save(buf, "PNG", optimize=True)
        return buf.getvalue()

    def flow_png(self, step=4, hint=(0.0, -1.0), river_half_width=8.0, min_run=0.0):
        """水面（材質 15）の流れの画像（RGBA PNG、材質の画像と同じ範囲、北が上）→ (PNG, 統計) or (None, None)
        R, G = 流れの向き（東, 北。128 が 0）、B = 岸からの距離（1/6 m）、A = 流れの速さ（0〜255）。
        流れの向きは岸に沿う向き（岸からの距離の等高線の向き）で、hint（下流のおおよその向き: 東, 北）に合わせる。
        いちばん深い所でも岸から river_half_width m 未満の水面（池・水路）と、
        東西・南北ともに min_run m より短い水面（公園の池など）は流れなし"""
        import cv2
        w = np.ascontiguousarray(self.mat[::step, ::step] == 15).astype(np.uint8)
        if not w.any():
            return None, None
        mpp = self.mpp * step
        D = cv2.distanceTransform(w, cv2.DIST_L2, 5).astype(np.float32) * mpp
        n, lab, stats, _ = cv2.connectedComponentsWithStats(w, connectivity=8)
        mx = np.zeros(n, np.float32)
        np.maximum.at(mx, lab.ravel(), D.ravel())
        span = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]) * mpp
        river = ((mx >= river_half_width) & (span >= min_run))[lab] & (w > 0)
        Ds = cv2.GaussianBlur(D, (0, 0), 2.5 / mpp)
        gy, gx = np.gradient(Ds)
        ge, gn = gx, -gy                                 # 画像の行は南向きなので北は −
        te, tn = -gn, ge                                 # 岸からの距離の勾配に直交 = 岸に沿う向き
        flip = te * hint[0] + tn * hint[1] < 0
        te, tn = np.where(flip, -te, te), np.where(flip, -tn, tn)
        mag = np.hypot(te, tn) * river
        sig = 6.0 / mpp                                  # 向きをならす（川の中ほどは勾配が小さいので周りから補う）
        se = cv2.GaussianBlur((te * river).astype(np.float32), (0, 0), sig)
        sn = cv2.GaussianBlur((tn * river).astype(np.float32), (0, 0), sig)
        L = np.hypot(se, sn) + 1e-9
        # 川幅が広いと中央は両岸からの距離の勾配がほぼゼロになる。流下方向で補う。
        if min_run and math.hypot(*hint) > 0:
            guide = np.asarray(hint, 'f4') / math.hypot(*hint)
            weight = np.clip(1. - L * 5., 0., 1.) * .18
            se, sn = se + weight * guide[0], sn + weight * guide[1]
            L = np.hypot(se, sn) + 1e-9
        se, sn = se / L, sn / L
        spd = np.clip(D / (2.2 * river_half_width), 0, 1) ** 0.6 * river
        img = np.zeros(w.shape + (4,), np.uint8)
        img[..., 0] = np.clip(128 + 127 * se * river, 0, 255)
        img[..., 1] = np.clip(128 + 127 * sn * river, 0, 255)
        img[..., 0][~river] = 128
        img[..., 1][~river] = 128
        img[..., 2] = np.clip(D * 6.0, 0, 255) * (w > 0)
        img[..., 3] = np.clip(spd * 255, 0, 255)
        buf = io.BytesIO()
        Image.fromarray(img, "RGBA").save(buf, "PNG", optimize=True)
        st = {"size": (w.shape[1], w.shape[0]), "river_ha": float(river.sum() * mpp * mpp / 1e4),
              "water_ha": float(w.sum() * mpp * mpp / 1e4), "bodies": int(n - 1), "mag": float(mag.mean())}
        return buf.getvalue(), st


def add_flow(tm, region, canvas=None):
    """地図の生成時と、既存の地図の水面だけを更新するときに同じ流れを使う。"""
    st = tm.meta["style"]
    if canvas is None:
        mat = Image.open(io.BytesIO(tm.textures[st["ground_mat"]][1])).convert("L")
        canvas = Canvas.__new__(Canvas)
        canvas.mat = np.asarray(mat)
        bounds = st["ground_bounds"]
        canvas.mpp = (bounds[2] - bounds[0]) / mat.width
    flow, stats = canvas.flow_png(step=4, hint=tuple(region.get("water_flow", (0., -1.))),
                                  min_run=float(region.get("water_flow_min_run_m", 0.)))
    if flow is not None:
        tid = st.get("water_flow") or max(tm.textures) + 1
        tm.textures[tid] = (2, flow)
        st["water_flow"] = tid
        if region.get("water_shore"):
            sid = st.get("water_shore") or max(tm.textures) + 1
            tm.textures[sid] = (2, canvas.shore_png())
            st["water_shore"] = sid
    return stats


def _num(v):
    try:
        return float(str(v).split()[0].replace("m", ""))
    except (TypeError, ValueError, IndexError):
        return None


def scene_from_osm(nodes, ways, rels, local, assemble_rings):
    """OSM データ → 塗る順に並べた面と線。
    → dict(zones=[(順, 輪, 穴, 材質, 色)], under=[(点列, 幅, 材質)], roads=[…], rails=[点列], grid_rot=街区の向き)"""
    def xy(refs):
        if any(r not in nodes for r in refs):
            return None
        return [local(nodes[r][0], nodes[r][1]) for r in refs]

    zones, under, roads, paths, rails, waters = [], [], [], [], [], []
    bridges = []                                    # 川をまたぐ短い橋（地上の道として描く）: (点列, 車道の幅, 敷地の幅)
    walks, roads_sv, paths_sv = [], [], []          # 測量データで測った道（歩道の幅の帯・車道・歩行者道）
    for _rid, mem, tg in rels:
        if tg.get("type") != "multipolygon":
            continue
        am = area_material(tg)
        if not am:
            continue
        outs = [xy(o) for o in assemble_rings([ways[r][0] for t_, r, role in mem if t_ == "way" and role == "outer" and r in ways])]
        ins = [xy(i) for i in assemble_rings([ways[r][0] for t_, r, role in mem if t_ == "way" and role == "inner" and r in ways])]
        ins = [i for i in ins if i and len(i) >= 3]
        for o in outs:
            if o and len(o) >= 3:
                zones.append((am[2], o, ins, am[0], am[1]))
    hist = np.zeros(90)
    for _wid, (refs, tg) in ways.items():
        pts = xy(refs)
        if not pts or len(pts) < 2:
            continue
        hw, rw, ww = tg.get("highway"), tg.get("railway"), tg.get("waterway")
        closed = len(refs) >= 4 and refs[0] == refs[-1]
        if closed and not (hw and tg.get("area") != "yes") and not rw:
            am = area_material(tg)
            if am:
                zones.append((am[2], pts[:-1], [], am[0], am[1]))
                continue
        if tg.get("tunnel") in ("yes", "building_passage", "culvert") or tg.get("indoor") == "yes":
            continue
        try:
            lay = int(float(tg.get("layer", 0)))
        except ValueError:
            lay = 0
        if lay < 0 or (tg.get("bridge", "no") != "no" and lay >= 1):
            continue
        if ww in WATER_W:
            waters.append((pts, _num(tg.get("width")) or WATER_W[ww]))
        elif rw in ("rail", "light_rail", "narrow_gauge") and lay == 0 and tg.get("bridge", "no") == "no":
            rails.append(pts)
        elif hw in ROAD_W and tg.get("area") != "yes":
            base = hw.replace("_link", "")
            if hw in ("footway", "path", "cycleway", "steps", "pedestrian", "track"):
                if "tm3d:row" in tg:
                    paths_sv.append((pts, _num(tg.get("width")), PATH_TOWN))
                elif tg.get("footway") != "crossing":
                    paths.append((pts, _num(tg.get("width")) or ROAD_W[hw], PATH_TOWN))
                continue
            lanes = _num(tg.get("lanes"))
            w = _num(tg.get("width")) or (lanes * 3.1 + 0.6 if lanes else ROAD_W.get(base, 6))
            if "tm3d:bridge" in tg:
                sws = [v for v in (_num(tg.get("tm3d:sw_l")), _num(tg.get("tm3d:sw_r"))) if v and v >= 0.8]
                sw_b = max(sws) if sws else {"trunk": 4.5, "primary": 4.5, "secondary": 3.5, "tertiary": 3.0}.get(base, 2.0)
                bridges.append((pts, w, w + 2 * sw_b))
            if "tm3d:row" in tg:
                sws = [v for v in (_num(tg.get("tm3d:sw_l")), _num(tg.get("tm3d:sw_r"))) if v and v >= 0.8]
                reach = _num(tg.get("tm3d:reach")) or w / 2
                if sws:
                    walks.append((pts, 2 * (reach + 1.5), min(sws)))
                elif _num(tg.get("tm3d:row")):
                    walks.append((pts, 2 * reach, 0.0))
                roads_sv.append((pts, w, ASPHALT))
                continue
            if hw == "service":
                w = min(w, 4.5)
            sw = {"trunk": 4.5, "primary": 4.5, "secondary": 3.5, "tertiary": 3.0, "unclassified": 2.5,
                  "residential": 2.5, "living_street": 2.0}.get(base, 0.0)
            if sw and tg.get("sidewalk", "both") not in ("no", "none", "separate"):
                under.append((pts, w + 2 * sw, SIDEWALK))
            roads.append((pts, w, PARKING if hw == "service" else ASPHALT))
            if base in ("primary", "secondary", "tertiary", "residential", "unclassified", "trunk"):
                p = np.asarray(pts)
                d = p[1:] - p[:-1]
                L = np.hypot(d[:, 0], d[:, 1])
                a = (np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 90).astype(int) % 90
                np.add.at(hist, a, L)
        elif hw and hw.endswith("_link") and hw[:-5] in ROAD_W and tg.get("area") != "yes":
            lanes = _num(tg.get("lanes"))
            roads.append((pts, _num(tg.get("width")) or (lanes * 3.1 + 0.6 if lanes else 5.5), ASPHALT))
    zones.sort(key=lambda z: z[0])
    hs = np.convolve(np.r_[hist[-3:], hist, hist[:3]], np.ones(7) / 7, "valid")
    grid = math.radians(float(np.argmax(hs)) + 0.5) if hist.sum() > 0 else 0.0
    return {"zones": zones, "under": under, "roads": roads, "paths": paths, "rails": rails, "waters": waters,
            "walks": walks, "roads_sv": roads_sv, "paths_sv": paths_sv, "grid_rot": grid, "bridges": bridges}


def _line_mask(cv: Canvas, lines, value=None):
    """線（点列, 幅, …）を塗ったマスク。value を渡すと、線ごとの値（3 番目）を小さい順に重ねる"""
    m = np.zeros(cv.mat.shape, np.uint8)
    for ln in (sorted(lines, key=lambda q: q[2]) if value else lines):
        px = cv._px(ln[0])
        if len(ln[0]) >= 2 and cv._vis(px):
            cv2.polylines(m, [(px * 16).round().astype(np.int32)], False, value(ln) if value else 1,
                          max(int(round(ln[1] / cv.mpp)), 1), cv2.LINE_8, 4)
    return m


def paint_survey(cv: Canvas, scene, survey):
    """測量にもとづく道路の敷地を塗る: 敷地全体を車道の色に → 道路端に沿って歩道の帯 → 車道
    （歩道の帯は道路端の形そのままなので、交差点の角の丸みや隅切りも実際の形になる）"""
    full = survey.raster((cv.x0, cv.y0, cv.x1, cv.y1), cv.w, cv.h)
    road = (full > 0) & ~np.isin(cv.mat, (WATER, PLAZA))
    cv.rgb[road] = COLOR[ASPHALT]
    cv.mat[road] = ASPHALT
    # 路地の丸い線端で本線の歩道を削らない。幅 0 の道路は先に、幅の広い歩道は後から描く。
    walks = scene.get("walks", ())
    zone = _line_mask(cv, walks, value=lambda q: int(min(q[2] * 10, 255)))
    dist = cv2.distanceTransform(full, cv2.DIST_L2, 5)
    del full
    np.multiply(dist, cv.mpp * 10.0, out=dist)             # 0.1 m 単位
    # どの道の帯にも入らない道路端（並行する車道から遠い側・広場など）: 広い道路（半幅 9 m 以上）なら 4 m の歩道
    k = max(1, int(round(2.0 / cv.mpp)))
    wide = cv2.dilate(np.ascontiguousarray(dist[::k, ::k]), np.ones((15, 15), np.uint8)) >= 90.0     # まわり 15 m の最大
    wide = cv2.resize(wide.astype(np.uint8), (cv.w, cv.h), interpolation=cv2.INTER_NEAREST) > 0
    wide &= _line_mask(cv, walks) == 0
    zone[wide] = 40
    del wide
    # 幅の段差は数 m かけてつなぐ。道路外の未設定値で歩道の外縁が細らないようにする。
    zone = cv2.dilate(zone, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
    zone = cv2.GaussianBlur(zone, (0, 0), 3.0 / cv.mpp)
    # 敷地の凹凸や歩行者道の丸い線端が、交差する車道の途中まで張り出すのを防ぐ。
    # OpenCV の太線は指定幅より 1〜2 画素広いため、その分を差し引く。
    core = _line_mask(cv, [(p, w - 1.5 * cv.mpp) for p, w, _ in scene.get("roads_sv", ())])
    # 幹線の歩道幅が路地の両側まで回り込んでも、路地の中央は通せるようにする。
    local = cv2.dilate(dist, np.ones((4 * k + 1, 4 * k + 1), np.uint8))
    local *= 0.60
    side = road & (dist < zone) & (dist < local) & (core == 0)
    del dist, zone, local
    cv.rgb[side] = COLOR[SIDEWALK]
    cv.mat[side] = SIDEWALK
    m = (_line_mask(cv, scene.get("paths_sv", ())) > 0) & road & (core == 0)
    cv.rgb[m] = COLOR[PATH_TOWN]
    cv.mat[m] = PATH_TOWN
    return int(road.sum()), int(side.sum())


def _on_road(survey, pts):
    """点列の大半が道路の敷地の上にあるか"""
    hit = sum(1 for x, y in pts if survey.on_road(x, y))
    return hit >= max(2, int(len(pts) * 0.8))


def paint(cv: Canvas, scene, veg=None, footprints=(), detail=True, survey=None):
    """面 → 写真の緑 → 線路 → 歩道の下地 → 小道・進入路 → 測量の道路 → 車道 → 水 → 建物の足元 の順に塗る"""
    late = []
    for z, ring, holes, mat, col in scene["zones"]:
        if z >= 40:
            late.append((ring, holes, mat, col))            # 競技場・駐車場・広場・水面は緑より後
        else:
            cv.fill(ring, holes, mat, col)
    n_green = cv.greens(veg)
    for ring, holes, mat, col in late:
        cv.fill(ring, holes, mat, col)
    for pts in scene["rails"]:
        cv.line(pts, 3.6, BALLAST)
    for pts, w, mat in scene["under"]:
        cv.line(pts, w, mat)
    if survey is None:                      # 測量データなし: 測った道も中心線と幅で描く
        for pts, w, mat in list(scene.get("paths_sv", ())) + list(scene.get("roads_sv", ())):
            cv.line(pts, w, mat)
    if detail:
        for pts, w, mat in scene["paths"]:
            if survey is not None and mat == PATH_TOWN and w <= 3.0 and _on_road(survey, pts):
                continue                    # 歩道の上をなぞる歩行者道（歩道はもう塗ってある）
            cv.line(pts, w, mat)
    # 歩道の補助線や駐車場の進入路は、測量された車道に丸い端を突き出さない。
    for pts, w, mat in scene["roads"]:
        if survey is None or mat == PARKING:
            cv.line(pts, w, mat)
    if survey is not None:
        scene["survey_px"] = paint_survey(cv, scene, survey)
        for pts, w, mat in scene["roads"]:
            if mat != PARKING:
                cv.line(pts, w, mat)
    # 橋: 川の線を塗る前の状態を覚えておき、橋の上だけ元に戻す（川が道の上を横切らないように）
    br = scene.get("bridges") or ()
    site = keep_mat = keep_rgb = None
    if br:
        site = _line_mask(cv, [(p, s_) for p, _w, s_ in br]) > 0
        keep_mat, keep_rgb = cv.mat[site], cv.rgb[site]
    for pts, w in scene["waters"]:
        cv.line(pts, w, WATER)
    if br:
        cv.mat[site], cv.rgb[site] = keep_mat, keep_rgb
        wet = site & (cv.mat == WATER)              # 水面の面の上に架かる橋: 橋の形で歩道と車道を塗る
        if wet.any():
            cv.mat[wet], cv.rgb[wet] = SIDEWALK, COLOR[SIDEWALK]
            car = wet & (_line_mask(cv, [(p, w_) for p, w_, _s in br]) > 0)
            cv.mat[car], cv.rgb[car] = ASPHALT, COLOR[ASPHALT]
        del site, keep_mat, keep_rgb
    for ring in footprints:
        cv.fill(ring, None, CONCRETE, (138, 138, 134))
    return n_green


# ---------------------------------------------------------------- 縁石を置く線
def _bevel_tips(points):
    """細い島の先端など、内角 75 度未満の角を短く隅切りする。直線や通常の街区の角は残す。"""
    closed = np.array_equal(points[0], points[-1])
    p = points[:-1] if closed else points
    if len(p) < 3:
        return points
    d = np.roll(p, -1, axis=0) - p
    lengths = np.linalg.norm(d, axis=1)
    unit = d / np.maximum(lengths[:, None], 1e-6)
    prev = np.roll(unit, 1, axis=0)
    tips = (prev * unit).sum(1) < math.cos(math.radians(105))
    if not closed:
        tips[[0, -1]] = False
    if not tips.any():
        return points
    # 隣の角も隅切りする場合に備え、各辺の半分未満で止める。
    cut = np.minimum(1.2, 0.45 * np.minimum(lengths, np.roll(lengths, 1)))[tips, None]
    first = np.arange(len(p)) + np.cumsum(tips) - tips
    out = np.repeat(p, 1 + tips, axis=0)
    out[first[tips]] -= prev[tips] * cut
    out[first[tips] + 1] += unit[tips] * cut
    return np.vstack((out, out[0])) if closed else out


def kerb_lines(cv: Canvas, eps=0.35, min_len=5.0):
    """車道（アスファルト）と、歩道・広場・緑地との境目を折れ線で返す → [点列 (N, 2)]。
    点列の進む向きの右が歩道側。塗り分けた材質の画像の輪郭から作るので、地面の模様とずれない"""
    mpp = cv.mpp
    car = (cv.mat == ASPHALT).astype(np.uint8)
    walk = np.isin(cv.mat, (SIDEWALK, PLAZA, PATH_TOWN, PATH_PARK, GRASS, WOOD))
    cs, _h = cv2.findContours(car, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)

    def at(img, x, y):
        u = np.clip(((x - cv.x0) / mpp).astype(int), 0, cv.w - 1)
        v = np.clip(((cv.y1 - y) / cv.mpp_y).astype(int), 0, cv.h - 1)
        return img[v, u]
    out = []
    for c in cs:
        if len(c) < 6 or cv2.arcLength(c, True) * mpp < 12.0:
            continue
        # 直線上の画素の階段を折れ角と誤認しないよう、等間隔の輪郭を一周つないで平滑化する。
        # 先に頂点を減らすと斜めの直線のところだけ点の間隔が不揃いになる。
        radius = max(1, round(1.5 / mpp))
        c = np.pad(c.astype(np.float32), ((radius, radius), (0, 0), (0, 0)), mode="wrap")
        c = cv2.GaussianBlur(c, (1, 2 * radius + 1), 0)[radius:-radius]
        c = cv2.approxPolyDP(c, eps / mpp, True)[:, 0, :].astype(np.float64)
        if len(c) < 3:
            continue
        ring = np.stack([cv.x0 + (c[:, 0] + 0.5) * mpp, cv.y1 - (c[:, 1] + 0.5) * cv.mpp_y], 1)
        # 2 m ごとに区切り、区間ごとに「左右どちらが車道で、反対側が歩道か」を調べる
        nxt = np.roll(ring, -1, 0)
        L = np.hypot(*(nxt - ring).T)
        k = np.maximum(np.ceil(L / 2.0).astype(int), 1)
        t = np.concatenate([np.arange(n) / n for n in k])
        i0 = np.repeat(np.arange(len(ring)), k)
        Q = ring[i0] + (nxt[i0] - ring[i0]) * t[:, None]
        Qn = np.roll(Q, -1, 0)
        d = Qn - Q
        dl = np.hypot(d[:, 0], d[:, 1])
        ok = dl > 1e-6
        nl = np.stack([-d[:, 1], d[:, 0]], 1) / np.maximum(dl, 1e-6)[:, None]      # 左向き
        mid = (Q + Qn) / 2
        lx, ly = (mid + nl * 0.85).T
        rx, ry = (mid - nl * 0.85).T
        car_l, car_r = at(car, lx, ly) > 0, at(car, rx, ry) > 0
        kerb_r = ok & car_l & ~car_r & at(walk, rx, ry)        # 右が歩道
        kerb_l = ok & car_r & ~car_l & at(walk, lx, ly)        # 左が歩道
        if kerb_l.sum() > kerb_r.sum():                        # 右が歩道になる向きにそろえる
            Q = Q[::-1].copy()
            kerb = np.roll(kerb_l[::-1], -1)
        else:
            kerb = kerb_r
        if not kerb.any():
            continue
        n = len(Q)
        # 輪郭は車道の端の画素の中心を通る → 画素の縁（歩道側へ半画素）まで寄せる
        Qn = np.roll(Q, -1, 0)
        d = Qn - Q
        dl = np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-6)
        nr = np.stack([d[:, 1], -d[:, 0]], 1) / dl[:, None]
        nv = nr + np.roll(nr, 1, 0)
        nv /= np.maximum(np.hypot(nv[:, 0], nv[:, 1]), 1e-6)[:, None]
        Q = Q + nv * (0.5 * mpp)
        start = 0
        if kerb.all():
            runs = [(0, n)]
        else:
            start = int(np.argmin(kerb))                       # 縁石のない区間から数え始める（輪を 1 周）
            runs, a = [], None
            for j in range(1, n + 1):
                i = (start + j) % n
                if kerb[i] and a is None:
                    a = j
                if not kerb[i] and a is not None:
                    runs.append((a, j))
                    a = None
        for a, b in runs:
            idx = [(start + j) % n for j in range(a, b + 1)]
            P = Q[idx]
            if np.hypot(*(P[1:] - P[:-1]).T).sum() < min_len:
                continue
            P = cv2.approxPolyDP(P.astype(np.float32).reshape(-1, 1, 2), 0.04, False)[:, 0, :].astype(np.float64)
            if len(P) >= 2:
                out.append(_bevel_tips(P))
    return out


def asphalt_test(cv: Canvas):
    """(x, y) の配列 → 車道（アスファルト・構内の道）の上か"""
    car = np.isin(cv.mat, (ASPHALT, PARKING))

    def f(x, y):
        if isinstance(x, float) and isinstance(y, float):
            if not (cv.x0 < x < cv.x1 and cv.y0 < y < cv.y1):
                return False
            u = min(int((x - cv.x0) / cv.mpp), cv.w - 1)
            v = min(int((cv.y1 - y) / cv.mpp_y), cv.h - 1)
            return bool(car[v, u])
        x, y = np.asarray(x, float), np.asarray(y, float)
        u = np.clip(((x - cv.x0) / cv.mpp).astype(int), 0, cv.w - 1)
        v = np.clip(((cv.y1 - y) / cv.mpp_y).astype(int), 0, cv.h - 1)
        return car[v, u] & (x > cv.x0) & (x < cv.x1) & (y > cv.y0) & (y < cv.y1)      # 範囲の外には描かない
    return f
