"""街路の再現: 車道（アスファルト）・歩道と縁石・車線と停止線・公園の芝生と園路・広場・ベンチ。

OpenStreetMap の道路・公園から形を作る。質感（アスファルトの粒・舗装の目地など）はビューアが描く
（頂点色 = 材質の色、α = 材質の番号（ground.py と共通）、UV = 模様の座標（m）。ビューアの描画モード 4）。
高さ z は地面からの高さで作り、最後に呼び出し側で地形に沿わせる。
"""
from __future__ import annotations

import math

import numpy as np

from earcut import earcut
from models import traffic_signal

DRIVE = {"motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential",
         "living_street", "service", "motorway_link", "trunk_link", "primary_link", "secondary_link", "tertiary_link"}
DEFAULT_LANES = {"motorway": 4, "trunk": 4, "primary": 4, "secondary": 2, "tertiary": 2, "unclassified": 2,
                 "residential": 2, "living_street": 1, "service": 1}
MAIN = {"motorway", "trunk", "primary", "secondary", "tertiary"}
SIDEWALK_W = {"trunk": 4.5, "primary": 4.5, "secondary": 3.5, "tertiary": 3.0, "unclassified": 2.5,
              "residential": 2.5, "living_street": 2.0}
PATH_W = {"footway": 2.5, "path": 2.0, "pedestrian": 5.0, "cycleway": 2.2, "steps": 2.5, "bridleway": 2.5}

ASPHALT = (62, 64, 68, 1)            # α = 材質の番号
ASPHALT_JCT = (62, 64, 68, 1)
SIDEWALK = (178, 172, 162, 2)
CURB = (196, 194, 188, 3)
GUTTER = (154, 154, 150, 3)
LAWN = (86, 128, 60, 4)
PATH_PARK = (198, 186, 160, 5)
PATH_TOWN = (172, 168, 160, 6)
PLAZA = (186, 180, 170, 7)
PARKING = (72, 74, 78, 8)
STALL = (226, 226, 220, 255)
RAIL = (112, 108, 104, 255)
RAIL_TRAM = (96, 94, 92, 255)
WHITE = (236, 236, 230, 255)
YELLOW = (240, 190, 40, 255)
BENCH_WOOD = (128, 88, 52, 255)
BENCH_IRON = (48, 52, 56, 255)


def _lanes(tags, hw):
    v = tags.get("lanes")
    try:
        return max(1, int(float(str(v).split(";")[0])))
    except (TypeError, ValueError):
        base = hw.replace("_link", "")
        n = DEFAULT_LANES.get(base, 2)
        return max(1, n // 2) if tags.get("oneway") == "yes" else n


def _width(tags, hw, lanes):
    try:
        return float(str(tags.get("width")).replace("m", ""))
    except (TypeError, ValueError):
        return lanes * 3.2 + (1.0 if hw.replace("_link", "") in MAIN else 0.4)


def densify(pts, step):
    out = [pts[0]]
    for a, b in zip(pts, pts[1:]):
        L = math.dist(a, b)
        n = max(1, int(math.ceil(L / step)))
        for k in range(1, n + 1):
            t = k / n
            out.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t))
    return out


class SegGrid:
    """道路の中心線（半幅つき）の格子索引: ある点が車道の上かを調べる"""

    def __init__(self, cell=20.0):
        self.cell, self.g = cell, {}

    def add(self, a, b, hw):
        c = self.cell
        x0, x1 = sorted((a[0], b[0]))
        y0, y1 = sorted((a[1], b[1]))
        for gx in range(int((x0 - hw) // c), int((x1 + hw) // c) + 1):
            for gy in range(int((y0 - hw) // c), int((y1 + hw) // c) + 1):
                self.g.setdefault((gx, gy), []).append((a, b, hw))

    def on_road(self, x, y, margin=0.0):
        for a, b, hw in self.g.get((int(x // self.cell), int(y // self.cell)), ()):
            dx, dy = b[0] - a[0], b[1] - a[1]
            L2 = dx * dx + dy * dy
            t = 0.0 if L2 < 1e-9 else max(0.0, min(1.0, ((x - a[0]) * dx + (y - a[1]) * dy) / L2))
            if math.hypot(x - a[0] - dx * t, y - a[1] - dy * t) < hw + margin:
                return True
        return False


class PointGrid:
    def __init__(self, cell=30.0):
        self.cell, self.g = cell, {}

    def add(self, x, y, r, data=None):
        self.g.setdefault((int(x // self.cell), int(y // self.cell)), []).append((x, y, r, data))

    def near(self, x, y, extra=0.0):
        """(x, y) を半径内に含む点（交差点など）を返す"""
        gx, gy = int(x // self.cell), int(y // self.cell)
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                for px, py, r, d in self.g.get((gx + i, gy + j), ()):
                    if math.hypot(x - px, y - py) < r + extra:
                        return (px, py, r, d)
        return None


def _band(mb, uvf, a, b, off0, off1, z, col, n=(0, 0, 1), s0=None):
    """中心線 a→b に沿って、左オフセット off0..off1 の帯（平ら）。
    s0 を渡すと UV =（道に沿った距離, 中心からの距離）にする（舗装の目地を道の向きにそろえる）"""
    dx, dy = b[0] - a[0], b[1] - a[1]
    L = math.hypot(dx, dy)
    if L < 1e-3:
        return
    nx, ny = -dy / L, dx / L   # 左向き
    p = [(a[0] + nx * off0, a[1] + ny * off0), (b[0] + nx * off0, b[1] + ny * off0),
         (b[0] + nx * off1, b[1] + ny * off1), (a[0] + nx * off1, a[1] + ny * off1)]
    uv = [uvf(x, y) for x, y in p] if s0 is None else [(s0, off0), (s0 + L, off0), (s0 + L, off1), (s0, off1)]
    if off1 < off0:
        p, uv = p[::-1], uv[::-1]
    mb.quad(*[(x, y, z) for x, y in p], n, col, uv)


def _wall(mb, uvf, a, b, z0, z1, col):
    """a→b の垂直面（法線は進行方向の右）"""
    dx, dy = b[0] - a[0], b[1] - a[1]
    L = math.hypot(dx, dy)
    if L < 1e-3:
        return
    n = (dy / L, -dx / L, 0)
    p = [(a[0], a[1], z0), (b[0], b[1], z0), (b[0], b[1], z1), (a[0], a[1], z1)]
    mb.quad(*p, n, col, [uvf(x, y) for x, y, _ in p])


def _disk(mb, uvf, cx, cy, r, z, col, k=14):
    c = mb.vert((cx, cy, z), (0, 0, 1), col, uvf(cx, cy))
    ring = [(cx + r * math.cos(2 * math.pi * i / k), cy + r * math.sin(2 * math.pi * i / k)) for i in range(k)]
    vs = [mb.vert((x, y, z), (0, 0, 1), col, uvf(x, y)) for x, y in ring]
    for i in range(k):
        mb.idx += [c, vs[i], vs[(i + 1) % k]]


def _subdiv(tris, max_edge):
    out = []
    stack = list(tris)
    while stack:
        a, b, c = stack.pop()
        e = [math.dist(a, b), math.dist(b, c), math.dist(c, a)]
        m = max(e)
        if m <= max_edge or len(out) > 400000:
            out.append((a, b, c))
            continue
        i = e.index(m)
        if i == 0:
            mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
            stack += [(a, mid, c), (mid, b, c)]
        elif i == 1:
            mid = ((b[0] + c[0]) / 2, (b[1] + c[1]) / 2)
            stack += [(a, b, mid), (a, mid, c)]
        else:
            mid = ((c[0] + a[0]) / 2, (c[1] + a[1]) / 2)
            stack += [(a, b, mid), (mid, b, c)]
    return out


def _fill(mb, uvf, outer, holes, z, col, keep=None, max_edge=6.0):
    """多角形を三角形分割して塗る。keep(x, y) が False の三角形は捨てる（建物・水面・車道の上など）"""
    coords, hidx = [], []
    for x, y in outer:
        coords += [x, y]
    for h in holes:
        hidx.append(len(coords) // 2)
        for x, y in h:
            coords += [x, y]
    pts = [(coords[i], coords[i + 1]) for i in range(0, len(coords), 2)]
    tri = earcut(coords, hidx or None)
    tris = _subdiv([(pts[tri[i]], pts[tri[i + 1]], pts[tri[i + 2]]) for i in range(0, len(tri), 3)], max_edge)
    n = 0
    for a, b, c in tris:
        cx, cy = (a[0] + b[0] + c[0]) / 3, (a[1] + b[1] + c[1]) / 3
        if keep and not keep(cx, cy):
            continue
        if (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]) < 0:
            b, c = c, b
        i = [mb.vert((x, y, z), (0, 0, 1), col, uvf(x, y)) for x, y in (a, b, c)]
        mb.idx += i
        n += 1
    return n


def _box(mb, cx, cy, ang, l, w, z0, z1, col):
    """向き ang の直方体（長さ l, 奥行 w）"""
    ca, sa = math.cos(ang), math.sin(ang)

    def P(u, v, z):
        return (cx + u * ca - v * sa, cy + u * sa + v * ca, z)
    c = [(-l / 2, -w / 2), (l / 2, -w / 2), (l / 2, w / 2), (-l / 2, w / 2)]
    mb.quad(*[P(u, v, z1) for u, v in c], (0, 0, 1), col)
    for k in range(4):
        (u0, v0), (u1, v1) = c[k], c[(k + 1) % 4]
        ex, ey = (u1 - u0), (v1 - v0)
        L = math.hypot(ex, ey)
        nu, nv = ey / L, -ex / L
        n = (nu * ca - nv * sa, nu * sa + nv * ca, 0)
        mb.quad(P(u0, v0, z0), P(u1, v1, z0), P(u1, v1, z1), P(u0, v0, z1), n, col)


def bench(mb, x, y, ang):
    """ベンチ（座面・背もたれ・脚）。ang = 座る人が向く方向"""
    ca, sa = math.cos(ang), math.sin(ang)
    side = ang + math.pi / 2
    for k in (-0.7, 0.7):    # 脚
        _box(mb, x + math.cos(side) * k, y + math.sin(side) * k, side, 0.08, 0.45, 0, 0.42, BENCH_IRON)
    _box(mb, x, y, side, 1.7, 0.45, 0.40, 0.46, BENCH_WOOD)                                    # 座面
    _box(mb, x - ca * 0.24, y - sa * 0.24, side, 1.7, 0.06, 0.50, 0.86, BENCH_WOOD)          # 背もたれ


class CrossZones:
    """横断歩道の範囲（向きのある長方形）。ある点が横断歩道の上か・近くかを調べる"""

    def __init__(self, cell=24.0):
        self.cell, self.rects, self.g = cell, [], {}

    def add(self, cx, cy, ux, uy, hl, hw):
        """中心・渡る向き（単位ベクトル）・渡る向きの半分の長さ・幅の半分"""
        k = len(self.rects)
        self.rects.append((cx, cy, ux, uy, hl, hw))
        r = math.hypot(hl, hw) + 10.0
        c = self.cell
        for gx in range(int((cx - r) // c), int((cx + r) // c) + 1):
            for gy in range(int((cy - r) // c), int((cy + r) // c) + 1):
                self.g.setdefault((gx, gy), []).append(k)

    def hit(self, x, y, grow=0.0, along=None, road=None):
        """grow（10 m まで）だけ広げた長方形の中か。along =（渡る向き）を渡すと、ほぼ同じ向きの横断歩道だけを調べる
        （スクランブル交差点の斜め横断のように、交わる向きのものは重なりと見なさない）。
        road =（道の向き）を渡すと、その道を横切る向きの横断歩道だけを調べる（停止線の位置決め用）"""
        for k in self.g.get((int(x // self.cell), int(y // self.cell)), ()):
            cx, cy, ux, uy, hl, hw = self.rects[k]
            if along is not None and abs(ux * along[0] + uy * along[1]) < 0.8:
                continue
            if road is not None and abs(ux * road[0] + uy * road[1]) > 0.5:
                continue
            dx, dy = x - cx, y - cy
            if abs(dx * ux + dy * uy) <= hl + grow and abs(dy * ux - dx * uy) <= hw + grow:
                return True
        return False


def _right_normals(pts):
    """各区間の右法線と、隣り合う帯が角で同じ端点を共有するための頂点法線。"""
    normals = []
    for a, b in zip(pts, pts[1:]):
        length = math.dist(a, b)
        normals.append(((b[1] - a[1]) / length, (a[0] - b[0]) / length))
    closed = len(pts) > 3 and math.dist(pts[0], pts[-1]) < 0.05
    joins = []
    for i in range(len(pts)):
        a = normals[i - 1] if i or closed else normals[0]
        b = normals[i] if i < len(normals) else normals[0 if closed else -1]
        x, y = a[0] + b[0], a[1] + b[1]
        length = math.hypot(x, y)
        # 鋭角での留め継ぎの長さを幅の約 2.2 倍までに抑える。
        scale = max(x * b[0] + y * b[1], 0.45 * length)
        joins.append((x / scale, y / scale) if length > 1e-6 else b)
    return normals, joins


def _on_pavement(a, b, test):
    """両端だけでなく途中も調べ、歩道や分離帯をまたぐ白線を描かない。"""
    if test is None:
        return True
    steps = 2 * max(1, math.ceil(math.dist(a, b) / 0.70))
    dx, dy = (b[0] - a[0]) / steps, (b[1] - a[1]) / steps
    return all(test(a[0] + i * dx, a[1] + i * dy) for i in range(steps + 1))


def kerbs(mb, lines, zones=None, step=6.0, compact=False):
    """縁石と側溝。lines = 進む向きの右が歩道側の折れ線（ground.kerb_lines）。
    側溝（車道側 0.5 m のコンクリート）＋ 縁石（幅 0.18 m・高さ 0.15 m）。横断歩道の前では縁石を下げる。
    UV =（線に沿った距離, 線からの距離）→ 縁石の継ぎ目を 0.6 m ごとに描く。→ 延長（m）"""
    total = 0.0
    W_G, W_K, Z_G = 0.5, 0.18, 0.03
    for line in lines:
        pts = densify([(float(x), float(y)) for x, y in line], step)
        if zones is not None:                     # 横断歩道の近くは細かく区切る（縁石を下げる区間を作る）
            fine = [pts[0]]
            for a, b in zip(pts, pts[1:]):
                if zones.hit((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, 7.0):
                    fine += densify([a, b], 1.2)[1:]
                else:
                    fine.append(b)
            pts = fine
        pts = [p for i, p in enumerate(pts) if i == 0 or math.dist(p, pts[i - 1]) > 1e-3]
        n = len(pts)
        if n < 2:
            continue
        seg_n, vn = _right_normals(pts)
        hk = [0.05 if (zones is not None and zones.hit(x, y, 0.9)) else 0.15 for x, y in pts]
        s = 0.0
        for i in range(n - 1):
            a, b, na, nb, nr = pts[i], pts[i + 1], vn[i], vn[i + 1], seg_n[i]
            L = math.dist(a, b)
            ha, hb = hk[i], hk[i + 1]

            def P(p, nv, off, z):
                return (p[0] + nv[0] * off, p[1] + nv[1] * off, z)
            # 側溝（車道側）
            mb.quad(P(a, na, 0, Z_G), P(b, nb, 0, Z_G), P(b, nb, -W_G, Z_G), P(a, na, -W_G, Z_G), (0, 0, 1), GUTTER,
                    [(s, 0.0), (s + L, 0.0), (s + L, -W_G), (s, -W_G)])
            # 縁石: 車道側の立ち上がり・天端・歩道側
            mb.quad(P(b, nb, 0, Z_G), P(a, na, 0, Z_G), P(a, na, 0, ha), P(b, nb, 0, hb), (-nr[0], -nr[1], 0), CURB,
                    [(s + L, 0.0), (s, 0.0), (s, 0.12), (s + L, 0.12)])
            mb.quad(P(a, na, W_K, ha), P(b, nb, W_K, hb), P(b, nb, 0, hb), P(a, na, 0, ha), (0, 0, 1), CURB,
                    [(s, W_K), (s + L, W_K), (s + L, 0.0), (s, 0.0)])
            mb.quad(P(a, na, W_K, 0.0), P(b, nb, W_K, 0.0), P(b, nb, W_K, hb), P(a, na, W_K, ha), (nr[0], nr[1], 0), CURB,
                    [(s, 0.0), (s + L, 0.0), (s + L, 0.12), (s, 0.12)])
            s += L
        total += s
        if compact:
            mb.flush()
    return total


def build_streets(Builder, ways, nodes, proj, uvf, inside, is_water, parks, plazas, bench_nodes,
                  layer_street, layer_mark, layer_other, layer_light, bounds, model_ground=False, parkings=(),
                  flat_roads=False, zones=None, signal_style="vertical", avoid=(), on_asphalt=None, road_detail=None):
    """→ (街路メッシュ, 車線メッシュ, ベンチメッシュ, 信号機メッシュ, 信号の光 [(x, y, z, 色)], 統計)
    flat_roads: 車道・歩道は地面の塗り分け（測量にもとづく形）に任せ、ここでは帯を作らない（縁石は kerbs で別に作る）
    zones: 横断歩道の範囲（CrossZones）。車線は横断歩道の手前で止め、停止線はその手前に引く
    avoid: ベンチを置かない円 [(x, y, 半径), ...]（噴水の水盤）
    on_asphalt: (x, y) が塗り分けた車道の上か（測量にもとづく車道の形）。信号機の柱を車道の外に立てるのに使う"""

    def avoided(x, y):
        return any(math.hypot(x - ax_, y - ay_) < ar_ + 0.6 for ax_, ay_, ar_ in avoid)
    x0, y0, x1, y1 = bounds
    street = Builder("街路（車道・歩道・公園）", layer_street, uv=True)
    lanes_mb = Builder("車線・停止線", layer_mark)
    benches = Builder("ベンチ", layer_other)
    signals = Builder("信号機", layer_light)
    sig_glow = []
    stats = {"roads_m": 0.0, "sidewalk_m": 0.0, "lane_m": 0.0, "lawn": 0, "benches": 0, "junctions": 0, "stop": 0,
             "signals": 0, "stalls": 0, "rail_m": 0.0}

    def inb(x, y, m=0):
        return x0 - m <= x <= x1 + m and y0 - m <= y <= y1 + m

    # 1) 車道を集める
    roads = []
    use = {}
    for wid, (refs, t) in ways.items():
        hw = t.get("highway")
        if hw not in DRIVE or t.get("area") == "yes":
            continue
        if t.get("tunnel") in ("yes", "building_passage") or t.get("bridge", "no") != "no":
            continue
        try:
            if int(float(t.get("layer", 0))) != 0:
                continue
        except ValueError:
            pass
        if any(r not in nodes for r in refs) or len(refs) < 2:
            continue
        pts = [proj.local(nodes[r][0], nodes[r][1]) for r in refs]
        if not any(inb(x, y, 50) for x, y in pts):
            continue
        ln = _lanes(t, hw)
        w = _width(t, hw, ln)
        if hw == "service" and "tm3d:row" not in t:
            w = min(w, 4.5)
        roads.append({"refs": refs, "pts": pts, "tags": t, "hw": hw.replace("_link", ""), "lanes": ln, "w": w})
        for r in refs:
            use.setdefault(r, []).append(len(roads) - 1)
    seg = SegGrid()
    for rd in roads:
        for a, b in zip(rd["pts"], rd["pts"][1:]):
            seg.add(a, b, rd["w"] / 2)
    # 2) 交差点（2 本以上の道路が接する点、または道路の途中で別の道路の端が接する点）
    jct = PointGrid()
    jct_major = PointGrid()                 # 道どうしの交差点（構内の道の出入口を除く）: 車線を手前で止める
    for r, ids in use.items():
        idset = set(ids)
        end_or_shared = len(idset) >= 2
        if not end_or_shared:
            continue
        ws = [roads[i]["w"] for i in idset]
        x, y = proj.local(nodes[r][0], nodes[r][1])
        rad = max(ws) / 2 + 1.0
        jct.add(x, y, rad, len(idset))
        if sum(1 for i in idset if roads[i]["tags"].get("highway") != "service") >= 2:
            jct_major.add(x, y, rad, len(idset))
        if not flat_roads:
            _disk(street, uvf, x, y, rad + 0.6, 0.03, ASPHALT_JCT)
        stats["junctions"] += 1
    # 3) 車道・歩道・縁石・車線
    for rd in roads:
        pts, t, hw, w = rd["pts"], rd["tags"], rd["hw"], rd["w"]
        hwid = w / 2
        dpts = densify(pts, 6.0)
        for a, b in zip(dpts, dpts[1:]):
            if not (inb(*a, 40) or inb(*b, 40)):
                continue
            if not flat_roads:
                _band(street, uvf, a, b, -hwid, hwid, 0.03, ASPHALT)
            stats["roads_m"] += math.dist(a, b)
        # 歩道
        sw = SIDEWALK_W.get(hw)
        sidewalk = t.get("sidewalk", "both" if sw else "no")
        if "tm3d:row" in t:                 # 測量データで測った道: 歩道は左右それぞれ、道路端までの幅
            side_w = {s: float(t[k]) for s, k in ((1, "tm3d:sw_l"), (-1, "tm3d:sw_r")) if float(t[k]) >= 0.8}
        elif sw and sidewalk not in ("no", "none", "separate"):
            side_w = {s: sw for s in {"both": (1, -1), "left": (1,), "right": (-1,), "yes": (1, -1)}.get(sidewalk, (1, -1))}
        else:
            side_w = {}
        if flat_roads:
            side_w = {}
        if side_w:
            sw_max = max(side_w.values())
            fine = densify(pts, 2.0)
            sacc = 0.0
            for a, b in zip(fine, fine[1:]):
                mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
                s_here = sacc
                sacc += math.dist(a, b)
                if not inb(mx, my, 10):
                    continue
                if jct.near(mx, my, sw_max + 0.5):
                    continue
                dx, dy = b[0] - a[0], b[1] - a[1]
                L = math.hypot(dx, dy)
                if L < 1e-3:
                    continue
                nx, ny = -dy / L, dx / L
                for s, sw in side_w.items():
                    cx, cy = mx + nx * s * (hwid + sw / 2), my + ny * s * (hwid + sw / 2)
                    if inside(cx, cy) or is_water(cx, cy) or seg.on_road(cx, cy, -0.2):
                        continue
                    o0, o1 = s * hwid, s * (hwid + sw)
                    _band(street, uvf, a, b, o0, o1, 0.15, SIDEWALK, s0=s_here)
                    # 縁石（車道側の立ち上がり）
                    ea = (a[0] + nx * o0, a[1] + ny * o0)
                    eb = (b[0] + nx * o0, b[1] + ny * o0)
                    if s > 0:
                        _wall(street, uvf, ea, eb, 0.0, 0.15, CURB)
                    else:
                        _wall(street, uvf, eb, ea, 0.0, 0.15, CURB)
                    stats["sidewalk_m"] += L
        # 車線（主要道路と 2 車線以上の道路）
        if road_detail is None and (hw in MAIN or rd["lanes"] >= 2):
            oneway = t.get("oneway") == "yes"
            ln = rd["lanes"]
            lines = []   # (オフセット, 種類, 色)
            lines += [(hwid - 0.45, "solid", WHITE), (-(hwid - 0.45), "solid", WHITE)]
            if oneway:
                for k in range(1, ln):
                    lines.append((-hwid + 0.45 + (w - 0.9) * k / ln, "dash", WHITE))
            else:
                center = YELLOW if hw in ("trunk", "primary", "secondary") else WHITE
                lines.append((0.0, "solid" if hw in MAIN else "dash", center))
                per = max(1, ln // 2)
                for k in range(1, per):
                    off = (hwid - 0.45) * k / per
                    lines += [(off, "dash", WHITE), (-off, "dash", WHITE)]
            fine = densify(pts, 5.0)
            fine = [p for i, p in enumerate(fine) if not i or math.dist(p, fine[i - 1]) > 1e-3]
            if len(fine) < 2:
                continue
            _, joins = _right_normals(fine)
            for kseg, (a, b) in enumerate(zip(fine, fine[1:])):
                L = math.dist(a, b)
                mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
                if not inb(mx, my) or jct.near(mx, my, 3.0) or jct_major.near(mx, my, 8.5):
                    continue
                if zones is not None and (zones.hit(mx, my, 0.6) or zones.hit(*a, 0.3) or zones.hit(*b, 0.3)):
                    continue
                for off, kind, col in lines:
                    if kind == "dash" and kseg % 2:
                        continue
                    # 車線は左向きが正。急カーブの内側で折り返す区間はつながない。
                    na, nb = joins[kseg], joins[kseg + 1]
                    q = [(p[0] - n[0] * d, p[1] - n[1] * d)
                         for p, n, d in ((a, na, off - 0.08), (b, nb, off - 0.08),
                                         (b, nb, off + 0.08), (a, na, off + 0.08))]
                    if any((v[0] - u[0]) * (b[0] - a[0]) + (v[1] - u[1]) * (b[1] - a[1]) <= 0
                           or not _on_pavement(u, v, on_asphalt) for u, v in ((q[0], q[1]), (q[3], q[2]))):
                        continue
                    lanes_mb.quad(*[(x, y, 0.06) for x, y in q], (0, 0, 1), col)
                stats["lane_m"] += L
            # 停止線（交差点の手前、左側通行なので進行方向の左半分）
            if hw in MAIN:
                for end in (0, -1):
                    r = rd["refs"][end]
                    if len(set(use.get(r, ()))) < 2:
                        continue
                    jx, jy = proj.local(nodes[r][0], nodes[r][1])
                    j = jct.near(jx, jy)
                    rad = j[2] if j else hwid
                    seq = pts if end == -1 else pts[::-1]     # 交差点へ向かう向き
                    # 交差点から rad + 7 m 手前の点。横断歩道があれば、その 1.6 m 手前
                    dist_back = rad + 7.0
                    if zones is not None:
                        acc3, last_hit, kk, far = 0.0, None, len(seq) - 1, rad + 22.0
                        while kk > 0 and acc3 < far:
                            (qx0, qy0), (qx1, qy1) = seq[kk], seq[kk - 1]
                            Ls = math.dist(seq[kk], seq[kk - 1])
                            for u_ in range(int(Ls / 0.5) + 1):
                                f_ = min(u_ * 0.5 / Ls, 1.0) if Ls > 1e-6 else 0.0
                                d_ = acc3 + f_ * Ls
                                if d_ > far or (last_hit is not None and d_ - last_hit > 5.0):
                                    far = -1.0
                                    break
                                if Ls > 1e-6 and zones.hit(qx0 + (qx1 - qx0) * f_, qy0 + (qy1 - qy0) * f_, 0.1,
                                                           road=((qx1 - qx0) / Ls, (qy1 - qy0) / Ls)):
                                    last_hit = d_
                            acc3 += Ls
                            kk -= 1
                        if last_hit is not None:
                            dist_back = last_hit + 1.6
                    acc2, k = 0.0, len(seq) - 1
                    while k > 0:
                        L = math.dist(seq[k - 1], seq[k])
                        if acc2 + L >= dist_back:
                            break
                        acc2 += L
                        k -= 1
                    if k <= 0:
                        continue
                    a, b = seq[k - 1], seq[k]
                    L = math.dist(a, b)
                    t_ = 1 - (dist_back - acc2) / L
                    px, py = a[0] + (b[0] - a[0]) * t_, a[1] + (b[1] - a[1]) * t_
                    dx, dy = (b[0] - a[0]) / L, (b[1] - a[1]) / L
                    nx, ny = -dy, dx
                    o0, o1 = (-hwid + 0.5, hwid - 0.5) if oneway else (0.1, hwid - 0.5)
                    q = [(px + nx * o0 - dx * 0.22, py + ny * o0 - dy * 0.22), (px + nx * o1 - dx * 0.22, py + ny * o1 - dy * 0.22),
                         (px + nx * o1 + dx * 0.22, py + ny * o1 + dy * 0.22), (px + nx * o0 + dx * 0.22, py + ny * o0 + dy * 0.22)]
                    if zones is not None and zones.hit(px, py, 0.6):
                        continue                    # 横断歩道の上（スクランブル交差点の中など）には引かない
                    if not inb(px, py) or not (_on_pavement(q[0], q[1], on_asphalt)
                                               and _on_pavement(q[3], q[2], on_asphalt)):
                        continue
                    lanes_mb.quad(*[(x, y, 0.065) for x, y in q[::-1]], (0, 0, 1), WHITE)
                    stats["stop"] += 1

    if road_detail is not None:
        markings = road_detail.paint_lines(lanes_mb, roads, use, zones, inb)
        for key in ("lane_m", "stop"):
            stats[key] = markings[key]

    # 3.5) 信号機: 信号のある交差点へ入ってくる道ごとに、交差点の奥・左側の柱から腕を出して灯器を吊る
    sig = PointGrid(40)
    for nid, nd in nodes.items():
        if nd[2].get("highway") == "traffic_signals":
            sx, sy = proj.local(nd[0], nd[1])
            if inb(sx, sy, 40):
                sig.add(sx, sy, 0.0)
    placed_sig = PointGrid(12)
    for r, ids in use.items():
        idset = set(ids)
        if len(idset) < 2:
            continue
        jx, jy = proj.local(nodes[r][0], nodes[r][1])
        if not inb(jx, jy):
            continue
        if nodes[r][2].get("highway") != "traffic_signals" and not sig.near(jx, jy, 26):
            continue
        j = jct.near(jx, jy)
        rad = j[2] if j else 6.0
        for ri in idset:
            rd = roads[ri]
            if rd["tags"].get("highway") == "service":
                continue
            refs, pts = rd["refs"], rd["pts"]
            oneway = rd["tags"].get("oneway") == "yes"
            for i, ref in enumerate(refs):
                if ref != r:
                    continue
                for k in (i - 1, i + 1):
                    if k < 0 or k >= len(refs) or (oneway and k == i + 1):
                        continue
                    L = math.hypot(jx - pts[k][0], jy - pts[k][1])
                    if L < 1.0:
                        continue
                    dx, dy = (jx - pts[k][0]) / L, (jy - pts[k][1]) / L       # 交差点へ入る向き
                    lx_, ly_ = -dy, dx
                    hw_ = rd["w"] / 2
                    sx = jx + dx * (rad + 1.2) + lx_ * (hw_ + 0.9)
                    sy = jy + dy * (rad + 1.2) + ly_ * (hw_ + 0.9)
                    push = 0.0
                    while push <= 12.0 and (seg.on_road(sx + lx_ * push, sy + ly_ * push, 0.5)
                                            or (on_asphalt is not None and (on_asphalt(sx + lx_ * push, sy + ly_ * push)
                                                                            or on_asphalt(sx + lx_ * (push - 0.5), sy + ly_ * (push - 0.5))))):
                        push += 1.0                                          # 柱が車道の中に入るなら、歩道側へずらす
                    if push > 12.0:
                        continue
                    sx, sy = sx + lx_ * push, sy + ly_ * push
                    if road_detail is not None:
                        if (road_detail.tram_space.on_road(sx, sy, .55) or zones.hit(sx, sy, .2)
                                or road_detail.trunks.near(sx, sy) or road_detail.lamps.near(sx, sy, -6.7)):
                            continue
                    if not inb(sx, sy) or inside(sx, sy) or is_water(sx, sy) or placed_sig.near(sx, sy):
                        continue
                    placed_sig.add(sx, sy, 4.0)
                    lit = "g" if abs(dy) >= abs(dx) else "r"                 # 南北方向が青、東西方向が赤
                    # 歩行者用信号: この道を横切る横断歩道の向き（車が赤のとき青）と、交わる道を渡る向き（車と同じ）
                    ped = ((-lx_, -ly_, "r" if lit == "g" else "g"), (-dx, -dy, lit))
                    sig_glow += traffic_signal(signals, sx, sy, -dx, -dy, -lx_, -ly_,
                                               min(max(hw_ * 0.8, 2.2) + push, 9.0), lit,
                                               horizontal=signal_style == "horizontal", ped=ped,
                                               dark=signal_style == "horizontal", box=stats["signals"] % 4 == 0)
                    if road_detail is not None:
                        signals.flush()
                        road_detail.signals.append((r, sx, sy, dx, dy, min(max(hw_*.8, 2.2)+push, 9.0)))
                    stats["signals"] += 1

    # 4) 公園の芝生
    def lawn_ok(x, y):
        return inb(x, y) and not inside(x, y) and not is_water(x, y) and not seg.on_road(x, y, 0.3) \
            and not any(bb[0] <= x <= bb[2] and bb[1] <= y <= bb[3] and _pip(x, y, ring) for bb, ring, _h in plazas)
    for bb, ring, holes in parks:
        if model_ground or bb[2] < x0 or bb[0] > x1 or bb[3] < y0 or bb[1] > y1:
            continue                       # 地面がモデルの地図では、芝生は地面の材質として塗ってある
        stats["lawn"] += _fill(street, uvf, ring, holes, 0.05, LAWN, lawn_ok, 6.0)
    # 5) 広場・駐車場
    for bb, ring, holes, kind in [(p[0], p[1], p[2], "plaza") for p in plazas]:
        if model_ground or bb[2] < x0 or bb[0] > x1 or bb[3] < y0 or bb[1] > y1:
            continue                       # 地面がモデルの地図では、広場は地面の材質として塗ってある
        _fill(street, uvf, ring, holes, 0.06, PLAZA, lambda x, y: inb(x, y) and not inside(x, y), 8.0)

    # 6) 園路・歩行者道（公園の中は砂利・石畳の色）
    def in_park(x, y):
        return any(bb[0] <= x <= bb[2] and bb[1] <= y <= bb[3] and _pip(x, y, ring) for bb, ring, _h in parks)
    path_pts = []
    for wid, (refs, t) in ways.items():
        hw = t.get("highway")
        if hw not in PATH_W or t.get("area") == "yes" or t.get("footway") == "crossing":
            continue
        if t.get("tunnel") in ("yes", "building_passage") or t.get("bridge", "no") != "no" or t.get("indoor") == "yes":
            continue
        if any(r not in nodes for r in refs):
            continue
        pts = [proj.local(nodes[r][0], nodes[r][1]) for r in refs]
        if not any(inb(x, y) for x, y in pts):
            continue
        try:
            w = float(t.get("width"))
        except (TypeError, ValueError):
            w = PATH_W[hw]
        mid = pts[len(pts) // 2]
        park = in_park(*mid)
        col = PATH_PARK if park else PATH_TOWN
        d = densify(pts, 4.0)
        sacc = 0.0
        for a, b in zip(d, d[1:]):
            mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
            s_here = sacc
            sacc += math.dist(a, b)
            if model_ground or not inb(mx, my) or inside(mx, my) or seg.on_road(mx, my, -0.3):
                continue                   # 地面がモデルの地図では、園路・歩行者道も地面に塗ってある
            _band(street, uvf, a, b, -w / 2, w / 2, 0.08 if park else 0.07, col, s0=s_here)
        if park:
            path_pts.append((d, w))
    # 6.5) 駐車場の白線（駐車ます）
    if road_detail is not None:
        import sapporo_parking
        stats["stalls"] = sapporo_parking.paint(lanes_mb, parkings, road_detail, seg, zones)
        road_detail.aerial = road_detail.parking_rgb = None
        parkings = ()
    flat = lambda x, y: (0, 0)  # noqa: E731
    for bb, ring, holes in parkings:
        if bb[2] < x0 or bb[0] > x1 or bb[3] < y0 or bb[1] > y1 or len(ring) < 3:
            continue
        best, ux, uy = 0.0, 1.0, 0.0
        for (ax, ay), (bx, by) in zip(ring, ring[1:] + ring[:1]):     # いちばん長い辺の向きに並べる
            L = math.hypot(bx - ax, by - ay)
            if L > best:
                best, ux, uy = L, (bx - ax) / L, (by - ay) / L
        if best < 6:
            continue
        vx, vy = -uy, ux
        ss = [x * ux + y * uy for x, y in ring]
        ts = [x * vx + y * vy for x, y in ring]

        def ok(sv, tv):
            x, y = sv * ux + tv * vx, sv * uy + tv * vy
            return (inb(x, y) and _pip(x, y, ring) and not any(_pip(x, y, h) for h in holes)
                    and not inside(x, y) and not seg.on_road(x, y, 0.3))

        def seg_line(s_a, t_a, s_b, t_b):
            a = (s_a * ux + t_a * vx, s_a * uy + t_a * vy)
            b = (s_b * ux + t_b * vx, s_b * uy + t_b * vy)
            _band(lanes_mb, flat, a, b, -0.06, 0.06, 0.055, STALL)
        t0 = min(ts) + 0.6
        while t0 + 10.0 <= max(ts) - 0.3:
            sv = min(ss) + 0.6
            while sv <= max(ss) - 0.6:
                if ok(sv, t0 + 0.2) and ok(sv, t0 + 5.0) and ok(sv, t0 + 9.8):
                    seg_line(sv, t0, sv, t0 + 10.0)
                    stats["stalls"] += 2
                    if ok(sv + 2.5, t0 + 5.0):
                        seg_line(sv, t0 + 5.0, sv + 2.5, t0 + 5.0)
                sv += 2.5
            t0 += 16.0
    # 6.7) 線路（地上の鉄道）と路面電車の軌道: 2 本のレール
    for wid, (refs, t) in ways.items():
        rw = t.get("railway")
        if rw not in ("rail", "light_rail", "narrow_gauge", "tram"):
            continue
        if t.get("tunnel") in ("yes", "building_passage") or t.get("bridge", "no") != "no":
            continue
        try:
            if int(float(t.get("layer", 0))) != 0:
                continue
        except ValueError:
            pass
        if any(r not in nodes for r in refs) or len(refs) < 2:
            continue
        pts = [proj.local(nodes[r][0], nodes[r][1]) for r in refs]
        if not any(inb(x, y) for x, y in pts):
            continue
        tram = rw == "tram"
        if tram and road_detail is not None:
            continue  # 軌道敷・溝付きレールは札幌の交通施設と合わせて作る。
        zr, col = (0.05, RAIL_TRAM) if tram else (0.14, RAIL)
        d = densify(pts, 6.0)
        for a, b in zip(d, d[1:]):
            mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
            if not inb(mx, my) or inside(mx, my):
                continue
            for off in (-0.5335, 0.5335):
                _band(lanes_mb, flat, a, b, off - 0.04, off + 0.04, zr, col)
            stats["rail_m"] += math.dist(a, b)
    # 7) ベンチ: OSM のベンチ ＋ 公園の園路沿いに約 24 m ごと
    for x, y, ang in bench_nodes:
        if inb(x, y) and not inside(x, y) and not avoided(x, y):
            bench(benches, x, y, ang)
            stats["benches"] += 1
    placed = PointGrid(10)
    for d, w in path_pts:
        acc, side = 0.0, 1
        for a, b in zip(d, d[1:]):
            L = math.dist(a, b)
            acc += L
            if acc < 24 or L < 1e-3:
                continue
            acc = 0.0
            side = -side
            dx, dy = (b[0] - a[0]) / L, (b[1] - a[1]) / L
            nx, ny = -dy * side, dx * side
            bx, by = (a[0] + b[0]) / 2 + nx * (w / 2 + 0.9), (a[1] + b[1]) / 2 + ny * (w / 2 + 0.9)
            if (not inb(bx, by) or inside(bx, by) or is_water(bx, by) or seg.on_road(bx, by, 1.0) or placed.near(bx, by)
                    or avoided(bx, by)):
                continue
            placed.add(bx, by, 6.0)
            bench(benches, bx, by, math.atan2(-ny, -nx))
            stats["benches"] += 1
    return street, lanes_mb, benches, signals, sig_glow, stats


def _pip(x, y, ring):
    inside_ = False
    j = len(ring) - 1
    for i in range(len(ring)):
        xi, yi = ring[i]
        xj, yj = ring[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi:
            inside_ = not inside_
        j = i
    return inside_
