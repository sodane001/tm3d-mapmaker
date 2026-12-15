"""箱だけの建物（PLATEAU LOD1 など、屋根が平らな柱状の形）を、細部のある建物に作り直す。

- 戸建て・小さな建物: 切妻・寄棟・片流れ・無落雪（陸屋根）の屋根、軒の出、煙突
- 中高層の建物: パラペット（屋上の立ち上がり）、塔屋、空調機・高架水槽・冷却塔、高層ビルの塔屋階
- 集合住宅: 各階のベランダ（床板と腰壁）
- 倉庫・工場: ゆるい勾配の金属屋根

壁の窓はビューアが描く。ここで足す部分は頂点色の α = SOLID にして「窓を描かない面」にする。
"""
from __future__ import annotations

import math
from array import array

import cv2
import numpy as np

from earcut import earcut

SOLID = 200          # 頂点色の α: 窓を描かない壁（パラペット・塔屋・ベランダ・妻壁など）

# 外壁の色（用途ごと）。(色, 重み)
WALLS_HOUSE = [((236, 232, 222), 5), ((222, 214, 198), 5), ((205, 196, 180), 4), ((188, 180, 170), 3), ((170, 150, 128), 3),
               ((132, 112, 96), 2), ((96, 92, 92), 2), ((70, 74, 82), 2), ((196, 204, 208), 2), ((150, 160, 170), 1),
               ((212, 196, 160), 2), ((176, 132, 104), 1), ((228, 226, 228), 3)]
WALLS_APART = [((226, 220, 208), 5), ((204, 192, 174), 4), ((178, 150, 124), 4), ((150, 108, 86), 3), ((232, 230, 226), 4),
               ((190, 188, 184), 3), ((128, 118, 110), 2), ((104, 78, 66), 2), ((216, 204, 180), 3), ((160, 168, 172), 1)]
WALLS_OFFICE = [((208, 208, 204), 4), ((184, 186, 190), 4), ((228, 226, 220), 3), ((150, 156, 164), 3), ((112, 120, 132), 2),
                ((90, 96, 106), 2), ((196, 184, 166), 2), ((168, 140, 118), 2), ((70, 74, 80), 1)]
WALLS_SHOP = [((232, 228, 220), 4), ((214, 204, 188), 3), ((196, 196, 196), 3), ((176, 144, 116), 2), ((150, 100, 84), 2),
              ((238, 236, 232), 3), ((120, 122, 128), 2), ((208, 180, 140), 1)]
WALLS_PUBLIC = [((224, 218, 204), 4), ((204, 196, 182), 3), ((186, 160, 136), 3), ((160, 112, 92), 2), ((214, 214, 210), 3)]
WALLS_PLAIN = [((198, 198, 194), 4), ((176, 178, 180), 3), ((214, 208, 196), 3), ((150, 152, 156), 2), ((186, 176, 160), 2)]
# 屋根の色
ROOF_METAL = [((52, 62, 86), 4), ((92, 62, 48), 4), ((50, 50, 54), 4), ((126, 60, 50), 3), ((58, 86, 72), 2),
              ((132, 136, 142), 3), ((84, 88, 96), 3), ((104, 44, 40), 1), ((70, 96, 120), 1)]
ROOF_FLAT = [((178, 178, 174), 4), ((150, 150, 148), 4), ((122, 124, 126), 3), ((132, 146, 134), 2), ((146, 116, 104), 1),
             ((196, 194, 186), 2), ((104, 108, 112), 2)]
ROOF_SHED = [((150, 156, 162), 3), ((176, 180, 184), 3), ((120, 132, 148), 2), ((98, 112, 100), 1), ((132, 108, 96), 1)]
EQUIP = (196, 198, 198)
EQUIP_DARK = (120, 124, 128)
TANK = (214, 216, 212)
COPING = (206, 204, 198)


def _h(seed: int, k: int) -> float:
    """建物ごと・用途ごとに決まる 0〜1 の乱数"""
    x = (seed * 2654435761 + k * 40503 + 12345) & 0xFFFFFFFF
    x ^= x >> 15
    x = (x * 2246822519) & 0xFFFFFFFF
    x ^= x >> 13
    return (x & 0xFFFFFF) / float(0x1000000)


def _pick(pal, r):
    tot = sum(w for _c, w in pal)
    t = r * tot
    for c, w in pal:
        t -= w
        if t <= 0:
            return c
    return pal[-1][0]


def _shade(c, f):
    return tuple(int(min(max(v * f, 0), 255)) for v in c)


class Soup:
    """三角形の集まりを、少ないメモリで貯める"""

    def __init__(self):
        self.pos, self.nor = array("f"), array("f")
        self.col = array("B")
        self.feat, self.idx = array("I"), array("I")
        self.n = 0

    def tri(self, a, b, c, n, col, alpha, fid):
        self.pos.extend(a); self.pos.extend(b); self.pos.extend(c)
        self.nor.extend(n * 3)
        self.col.extend((col[0], col[1], col[2], alpha) * 3)
        self.feat.extend((fid, fid, fid))
        k = self.n
        self.idx.extend((k, k + 1, k + 2))
        self.n += 3

    def quad(self, a, b, c, d, n, col, alpha, fid):
        self.pos.extend(a); self.pos.extend(b); self.pos.extend(c); self.pos.extend(d)
        self.nor.extend(n * 4)
        self.col.extend((col[0], col[1], col[2], alpha) * 4)
        self.feat.extend((fid, fid, fid, fid))
        k = self.n
        self.idx.extend((k, k + 1, k + 2, k, k + 2, k + 3))
        self.n += 4

    def arrays(self):
        P = np.frombuffer(self.pos, np.float32).reshape(-1, 3).copy()
        N = np.frombuffer(self.nor, np.float32).reshape(-1, 3).copy()
        C = np.frombuffer(self.col, np.uint8).reshape(-1, 4).copy()
        F = np.frombuffer(self.feat, np.uint32).copy()
        I = np.frombuffer(self.idx, np.uint32).copy()
        return P, N, C, F, I


# ---------------------------------------------------------------- 輪郭
def _area(r):
    x, y = r[:, 0], r[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def _simplify(r, tol=0.03):
    """重なった点と、一直線上の点を取り除く"""
    r = np.asarray(r, float)
    keep = [r[0]]
    for p in r[1:]:
        if math.hypot(p[0] - keep[-1][0], p[1] - keep[-1][1]) > 0.02:
            keep.append(p)
    if len(keep) > 1 and math.hypot(keep[0][0] - keep[-1][0], keep[0][1] - keep[-1][1]) <= 0.02:
        keep.pop()
    r = np.array(keep)
    changed = True
    while changed and len(r) > 3:
        changed = False
        a, b, c = np.roll(r, 1, 0), r, np.roll(r, -1, 0)
        cr = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
        L = np.hypot(c[:, 0] - a[:, 0], c[:, 1] - a[:, 1]) + 1e-9
        drop = np.abs(cr) / L < tol
        if drop.any():
            d2 = drop.copy()                 # 隣り合う点を同時に消さない
            d2[1:] &= ~drop[:-1]
            if d2[0] and d2[-1]:
                d2[-1] = False
            if (~d2).sum() < 3:
                break
            if d2.any():
                r = r[~d2]
                changed = True
    return r


def rings_from_triangles(tri_xy):
    """平らな屋根の三角形 (T,3,2) → 輪郭の輪（外周は反時計回り、穴は時計回り）。作れなければ None"""
    q = np.round(tri_xy * 200).astype(np.int64)            # 5 mm で同じ点とみなす
    key = q[..., 0] * 4000003 + q[..., 1]
    cnt, dire = {}, {}
    for t in range(len(key)):
        k0, k1, k2 = int(key[t, 0]), int(key[t, 1]), int(key[t, 2])
        a = tri_xy[t]
        ccw = (a[1, 0] - a[0, 0]) * (a[2, 1] - a[0, 1]) - (a[1, 1] - a[0, 1]) * (a[2, 0] - a[0, 0]) > 0
        es = ((k0, k1), (k1, k2), (k2, k0)) if ccw else ((k0, k2), (k2, k1), (k1, k0))
        for e in es:
            if e[0] == e[1]:
                continue
            u = (e[0], e[1]) if e[0] < e[1] else (e[1], e[0])
            cnt[u] = cnt.get(u, 0) + 1
            dire[u] = e
    pos = {}
    kf, pf = key.reshape(-1), tri_xy.reshape(-1, 2)
    for i in range(len(kf)):
        pos[int(kf[i])] = pf[i]
    nxt = {}
    for u, c in cnt.items():
        if c != 1:
            continue
        a, b = dire[u]
        if a in nxt:
            return None                                     # 1 点から 2 本出る（くびれた形）は扱わない
        nxt[a] = b
    if len(nxt) < 3:
        return None
    rings, seen = [], set()
    for s in list(nxt):
        if s in seen:
            continue
        loop, v = [], s
        while v not in seen:
            seen.add(v)
            loop.append(pos[v])
            v = nxt.get(v)
            if v is None:
                return None
        if v != s or len(loop) < 3:
            return None
        r = _simplify(np.array(loop, float))
        if len(r) >= 3 and abs(_area(r)) > 0.5:
            rings.append(r)
    if not rings:
        return None
    rings.sort(key=lambda r: -abs(_area(r)))
    out = [rings[0] if _area(rings[0]) > 0 else rings[0][::-1]]
    for r in rings[1:]:
        out.append(r if _area(r) < 0 else r[::-1])
    return out


def _pip(x, y, r):
    xi, yi = r[:, 0], r[:, 1]
    xj, yj = np.roll(xi, 1), np.roll(yi, 1)
    c = ((yi > y) != (yj > y)) & (x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi)
    return bool(c.sum() & 1)


def _edge_dist(x, y, r):
    a, b = r, np.roll(r, -1, 0)
    d = b - a
    L2 = (d * d).sum(1) + 1e-12
    t = np.clip(((x - a[:, 0]) * d[:, 0] + (y - a[:, 1]) * d[:, 1]) / L2, 0, 1)
    return float(np.hypot(a[:, 0] + t * d[:, 0] - x, a[:, 1] + t * d[:, 1] - y).min())


def _inside(x, y, rings, margin=0.0):
    if not _pip(x, y, rings[0]):
        return False
    for h in rings[1:]:
        if _pip(x, y, h):
            return False
    if margin > 0:
        for r in rings:
            if _edge_dist(x, y, r) < margin:
                return False
    return True


def _offset(r, d):
    """輪を内側（進行方向の左）へ d だけずらす。形が崩れるときは None"""
    a, b, c = np.roll(r, 1, 0), r, np.roll(r, -1, 0)
    e0, e1 = b - a, c - b
    l0 = np.hypot(e0[:, 0], e0[:, 1]) + 1e-9
    l1 = np.hypot(e1[:, 0], e1[:, 1]) + 1e-9
    n0 = np.c_[-e0[:, 1] / l0, e0[:, 0] / l0]
    n1 = np.c_[-e1[:, 1] / l1, e1[:, 0] / l1]
    den = 1.0 + (n0 * n1).sum(1)
    m = (n0 + n1) / np.maximum(den, 0.25)[:, None]
    out = b + m * d
    f0, f1 = np.roll(out, -1, 0) - out, c - b              # 辺の向きが反転していないか
    if ((f0 * f1).sum(1) <= 0).any():
        return None
    if abs(_area(out)) < 1.0 or (_area(out) > 0) != (_area(r) > 0):
        return None
    return out


def _obb(r):
    (cx, cy), (w, h), ang = cv2.minAreaRect(r.astype(np.float32))
    th = math.radians(ang)
    u = np.array([math.cos(th), math.sin(th)])
    if h > w:
        w, h = h, w
        u = np.array([-u[1], u[0]])
    v = np.array([-u[1], u[0]])
    return np.array([cx, cy]), u, v, w / 2, h / 2


# ---------------------------------------------------------------- 部品
def _walls(s, r, z0, z1, col, alpha, fid):
    n = len(r)
    for i in range(n):
        ax, ay = r[i]
        bx, by = r[(i + 1) % n]
        dx, dy = bx - ax, by - ay
        L = math.hypot(dx, dy)
        if L < 1e-3:
            continue
        s.quad((ax, ay, z0), (bx, by, z0), (bx, by, z1), (ax, ay, z1), (dy / L, -dx / L, 0.0), col, alpha, fid)


def _cap(s, rings, z, col, fid, alpha=255):
    flat, holes = [], []
    for k, r in enumerate(rings):
        if k:
            holes.append(len(flat) // 2)
        flat += r.reshape(-1).tolist()
    tris = earcut(flat, holes)
    for t in range(0, len(tris), 3):
        a, b, c = tris[t:t + 3]
        A, B, C = (flat[2 * a], flat[2 * a + 1]), (flat[2 * b], flat[2 * b + 1]), (flat[2 * c], flat[2 * c + 1])
        if (B[0] - A[0]) * (C[1] - A[1]) - (B[1] - A[1]) * (C[0] - A[0]) < 0:
            B, C = C, B
        s.tri((A[0], A[1], z), (B[0], B[1], z), (C[0], C[1], z), (0.0, 0.0, 1.0), col, alpha, fid)


def _parapet(s, r, z, h, t, wall, cop, fid):
    """輪 r（内側が左）の縁に、高さ h・厚さ t の立ち上がりを付ける"""
    inn = _offset(r, t)
    n = len(r)
    for i in range(n):
        j = (i + 1) % n
        ax, ay = r[i]
        bx, by = r[j]
        dx, dy = bx - ax, by - ay
        L = math.hypot(dx, dy)
        if L < 1e-3:
            continue
        nx, ny = dy / L, -dx / L
        s.quad((ax, ay, z), (bx, by, z), (bx, by, z + h), (ax, ay, z + h), (nx, ny, 0.0), wall, SOLID, fid)
        if inn is None:
            continue
        cx, cy = inn[i]
        ex, ey = inn[j]
        s.quad((ax, ay, z + h), (bx, by, z + h), (ex, ey, z + h), (cx, cy, z + h), (0.0, 0.0, 1.0), cop, SOLID, fid)
        s.quad((ex, ey, z), (cx, cy, z), (cx, cy, z + h), (ex, ey, z + h), (-nx, -ny, 0.0), cop, SOLID, fid)


def _box(s, c, u, v, hl, hw, z0, z1, side, top, fid, bottom=False):
    cx, cy = c
    p = [(cx + u[0] * a * hl + v[0] * b * hw, cy + u[1] * a * hl + v[1] * b * hw)
         for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    nrm = ((-v[0], -v[1], 0.0), (u[0], u[1], 0.0), (v[0], v[1], 0.0), (-u[0], -u[1], 0.0))
    for i in range(4):
        a, b = p[i], p[(i + 1) % 4]
        s.quad((a[0], a[1], z0), (b[0], b[1], z0), (b[0], b[1], z1), (a[0], a[1], z1), nrm[i], side, SOLID, fid)
    s.quad((p[0][0], p[0][1], z1), (p[1][0], p[1][1], z1), (p[2][0], p[2][1], z1), (p[3][0], p[3][1], z1),
           (0.0, 0.0, 1.0), top, SOLID, fid)
    if bottom:
        s.quad((p[0][0], p[0][1], z0), (p[3][0], p[3][1], z0), (p[2][0], p[2][1], z0), (p[1][0], p[1][1], z0),
               (0.0, 0.0, -1.0), _shade(side, 0.7), SOLID, fid)


def _cyl(s, c, r, z0, z1, side, top, fid, k=10):
    cx, cy = c
    pts = [(cx + r * math.cos(2 * math.pi * i / k), cy + r * math.sin(2 * math.pi * i / k)) for i in range(k)]
    for i in range(k):
        a, b = pts[i], pts[(i + 1) % k]
        m = 2 * math.pi * (i + 0.5) / k
        s.quad((a[0], a[1], z0), (b[0], b[1], z0), (b[0], b[1], z1), (a[0], a[1], z1),
               (math.cos(m), math.sin(m), 0.0), side, SOLID, fid)
        s.tri((cx, cy, z1), (a[0], a[1], z1), (b[0], b[1], z1), (0.0, 0.0, 1.0), top, SOLID, fid)


def _fits(c, u, v, hl, hw, rings, margin):
    for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1), (0, 0)):
        x = c[0] + u[0] * a * hl + v[0] * b * hw
        y = c[1] + u[1] * a * hl + v[1] * b * hw
        if not _inside(x, y, rings, margin):
            return False
    return True


# ---------------------------------------------------------------- 勾配屋根
def _pitched(s, rings, zb, zt, kind, tp, wall, roofc, fid, seed, over=0.45, lite=False):
    """切妻(gable)・寄棟(hip)・片流れ(shed) の屋根と、その下の壁
    lite: 遠くから見る建物用。屋根の裏・小口・煙突を省く"""
    r = rings[0]
    c, u, v, a, b = _obb(r)
    if kind == "shed":
        rise = 2 * b * tp
        ze = zt - rise * 0.5
    else:
        rise = b * tp
        ze = zt - rise * 0.45
    if ze < zb + 2.1:
        ze = zb + 2.1

    def zr(x, y):
        t_ = (x - c[0]) * u[0] + (y - c[1]) * u[1]
        q = (x - c[0]) * v[0] + (y - c[1]) * v[1]
        if kind == "shed":
            return ze + (q + b) * tp
        g = (b - abs(q)) * tp
        if kind == "hip":
            g = min(g, (a - abs(t_)) * tp)
        return ze + max(g, 0.0)

    # 壁: 軒の高さまでは窓のある壁、その上（妻壁など）は窓なし
    for ring in rings:
        n = len(ring)
        for i in range(n):
            ax, ay = ring[i]
            bx, by = ring[(i + 1) % n]
            dx, dy = bx - ax, by - ay
            L = math.hypot(dx, dy)
            if L < 1e-3:
                continue
            nrm = (dy / L, -dx / L, 0.0)
            s.quad((ax, ay, zb), (bx, by, zb), (bx, by, ze), (ax, ay, ze), nrm, wall, 255, fid)
            qa = (ax - c[0]) * v[0] + (ay - c[1]) * v[1]      # 棟をまたぐ辺は棟の位置で分ける
            qb = (bx - c[0]) * v[0] + (by - c[1]) * v[1]
            ts = [0.0, 1.0]
            if kind != "shed" and qa * qb < 0:
                ts.append(qa / (qa - qb))
            if kind == "hip":
                if lite:
                    continue
                ts += [0.25, 0.5, 0.75]
            ts = sorted(set(ts))
            for t0, t1 in zip(ts, ts[1:]):
                p0 = (ax + dx * t0, ay + dy * t0)
                p1 = (ax + dx * t1, ay + dy * t1)
                z0, z1 = zr(*p0), zr(*p1)
                if z0 - ze < 0.02 and z1 - ze < 0.02:
                    continue
                s.quad((p0[0], p0[1], ze), (p1[0], p1[1], ze), (p1[0], p1[1], z1), (p0[0], p0[1], z0),
                       nrm, wall, SOLID, fid)

    def P(t_, q, z):
        return (c[0] + u[0] * t_ + v[0] * q, c[1] + u[1] * t_ + v[1] * q, z)

    def N(du, dv):
        m = math.sqrt(du * du + dv * dv + 1.0)
        return ((u[0] * du + v[0] * dv) / m, (u[1] * du + v[1] * dv) / m, 1.0 / m)

    th = 0.16                                   # 屋根の厚み
    under = _shade(roofc, 0.62)
    fascia = _shade(roofc, 0.8)
    og = 0.3
    planes = []                                 # (4 点 or 3 点, 法線)
    if kind == "gable":
        zo, zrd = ze - over * tp, ze + b * tp
        planes.append(([P(-a - og, b + over, zo), P(a + og, b + over, zo), P(a + og, 0, zrd), P(-a - og, 0, zrd)], N(0, tp)))
        planes.append(([P(a + og, -b - over, zo), P(-a - og, -b - over, zo), P(-a - og, 0, zrd), P(a + og, 0, zrd)], N(0, -tp)))
        ridge_z = zrd
    elif kind == "hip":
        zo, zrd = ze - over * tp, ze + b * tp
        e = max(a - b, 0.0)
        planes.append(([P(-a - over, b + over, zo), P(a + over, b + over, zo), P(e, 0, zrd), P(-e, 0, zrd)], N(0, tp)))
        planes.append(([P(a + over, -b - over, zo), P(-a - over, -b - over, zo), P(-e, 0, zrd), P(e, 0, zrd)], N(0, -tp)))
        planes.append(([P(a + over, b + over, zo), P(a + over, -b - over, zo), P(e, 0, zrd)], N(tp, 0)))
        planes.append(([P(-a - over, -b - over, zo), P(-a - over, b + over, zo), P(-e, 0, zrd)], N(-tp, 0)))
        ridge_z = zrd
    else:
        zlo, zhi = ze - over * tp, ze + (2 * b + over) * tp
        planes.append(([P(-a - og, -b - over, zlo), P(a + og, -b - over, zlo), P(a + og, b + over, zhi), P(-a - og, b + over, zhi)],
                       N(0, -tp)))
        ridge_z = zhi
    for pts, n_ in planes:
        dn = (-n_[0], -n_[1], -n_[2])
        lo = [(x, y, z - th) for x, y, z in pts]
        if len(pts) == 4:
            s.quad(pts[0], pts[1], pts[2], pts[3], n_, roofc, SOLID, fid)
        else:
            s.tri(pts[0], pts[1], pts[2], n_, roofc, SOLID, fid)
        if lite:
            continue
        if len(pts) == 4:
            s.quad(lo[0], lo[3], lo[2], lo[1], dn, under, SOLID, fid)
        else:
            s.tri(lo[0], lo[2], lo[1], dn, under, SOLID, fid)
        m = len(pts)                                        # 軒先・けらばの小口
        for i in range(m):
            p0, p1 = pts[i], pts[(i + 1) % m]
            if kind != "shed" and abs(p0[2] - ridge_z) < 1e-6 and abs(p1[2] - ridge_z) < 1e-6:
                continue                                    # 棟は反対側の面とつながる
            if kind == "hip" and (abs(p0[2] - ridge_z) < 1e-6 or abs(p1[2] - ridge_z) < 1e-6):
                continue                                    # 隅棟も隣の面とつながる
            ex, ey = p1[0] - p0[0], p1[1] - p0[1]
            L = math.hypot(ex, ey)
            if L < 1e-3:
                continue
            fx, fy = ey / L, -ex / L
            s.quad((p0[0], p0[1], p0[2] - th), (p1[0], p1[1], p1[2] - th), p1, p0, (fx, fy, 0.0), fascia, SOLID, fid)
    # 煙突（北国の集合煙突）
    if not lite and kind != "shed" and _h(seed, 31) < 0.3 and b > 2.2:
        t_ = (0.2 + 0.5 * _h(seed, 32)) * a * (1 if _h(seed, 33) < 0.5 else -1)
        q = 0.35 * b * (1 if _h(seed, 34) < 0.5 else -1)
        px, py = c[0] + u[0] * t_ + v[0] * q, c[1] + u[1] * t_ + v[1] * q
        _box(s, (px, py), u, v, 0.3, 0.3, zr(px, py) - 0.2, ridge_z + 0.7, (150, 146, 140), (70, 70, 72), fid)
    return ze


# ---------------------------------------------------------------- 1 棟
def _balconies(s, rings, zb, zt, wall, fid, seed, floor_h=2.9):
    """集合住宅のベランダ: 長い壁（南・東・西向きを優先）に、各階の床板と腰壁を張り出す"""
    r = rings[0]
    n = len(r)
    cand = []
    for i in range(n):
        a, b = r[i], r[(i + 1) % n]
        dx, dy = b[0] - a[0], b[1] - a[1]
        L = math.hypot(dx, dy)
        if L < 7.0:
            continue
        nx, ny = dy / L, -dx / L
        cand.append((L * (1.0 - 0.6 * ny), i, L, nx, ny))        # 南向き（ny < 0）ほど優先
    if not cand:
        return 0
    cand.sort(reverse=True)
    use = cand[:2] if (len(cand) > 1 and cand[1][0] > cand[0][0] * 0.8 and _h(seed, 41) < 0.6) else cand[:1]
    panel = _shade(wall, 1.08) if _h(seed, 42) < 0.6 else (226, 226, 222)
    slab = _shade(wall, 0.9)
    depth = 1.1 + 0.4 * _h(seed, 43)
    cnt = 0
    for _sc, i, L, nx, ny in use:
        a, b = r[i], r[(i + 1) % n]
        ux, uy = (b[0] - a[0]) / L, (b[1] - a[1]) / L
        e0, e1 = 0.5, L - 0.5
        k = 1
        while zb + k * floor_h + 1.15 <= zt + 0.3:
            z = zb + k * floor_h
            p0 = (a[0] + ux * e0, a[1] + uy * e0)
            p1 = (a[0] + ux * e1, a[1] + uy * e1)
            q0 = (p0[0] + nx * depth, p0[1] + ny * depth)
            q1 = (p1[0] + nx * depth, p1[1] + ny * depth)
            # 床板（上・下）
            s.quad((p0[0], p0[1], z), (p1[0], p1[1], z), (q1[0], q1[1], z), (q0[0], q0[1], z), (0.0, 0.0, 1.0), slab, SOLID, fid)
            s.quad((p0[0], p0[1], z - 0.15), (q0[0], q0[1], z - 0.15), (q1[0], q1[1], z - 0.15), (p1[0], p1[1], z - 0.15),
                   (0.0, 0.0, -1.0), _shade(slab, 0.8), SOLID, fid)
            # 腰壁（正面・その内側・両端）
            s.quad((q0[0], q0[1], z - 0.15), (q1[0], q1[1], z - 0.15), (q1[0], q1[1], z + 1.1), (q0[0], q0[1], z + 1.1),
                   (nx, ny, 0.0), panel, SOLID, fid)
            i0 = (q0[0] - nx * 0.1, q0[1] - ny * 0.1)
            i1 = (q1[0] - nx * 0.1, q1[1] - ny * 0.1)
            s.quad((i1[0], i1[1], z), (i0[0], i0[1], z), (i0[0], i0[1], z + 1.1), (i1[0], i1[1], z + 1.1),
                   (-nx, -ny, 0.0), _shade(panel, 0.85), SOLID, fid)
            s.quad((p0[0], p0[1], z - 0.15), (q0[0], q0[1], z - 0.15), (q0[0], q0[1], z + 1.1), (p0[0], p0[1], z + 1.1),
                   (-ux, -uy, 0.0), panel, SOLID, fid)
            s.quad((q1[0], q1[1], z - 0.15), (p1[0], p1[1], z - 0.15), (p1[0], p1[1], z + 1.1), (q1[0], q1[1], z + 1.1),
                   (ux, uy, 0.0), panel, SOLID, fid)
            k += 1
            cnt += 1
    return cnt


def _rooftop(s, rings, zt, cls, H, A, fid, seed, wall):
    """塔屋と屋上の設備"""
    c, u, v, a, b = _obb(rings[0])
    n_eq = 0
    placed = []                                    # (中心, 半径)

    def free(p, rad):
        return all(math.hypot(p[0] - q[0], p[1] - q[1]) > rad + rq + 0.4 for q, rq in placed)

    def at(ft, fq):
        return (c[0] + u[0] * ft * a + v[0] * fq * b, c[1] + u[1] * ft * a + v[1] * fq * b)
    # 塔屋（階段室・エレベーター機械室）
    if A > 70 and H > 6.5 and (H > 12 or _h(seed, 51) < 0.55):
        hl = min(max(a * 0.22, 1.6), 5.0)
        hw = min(max(b * 0.3, 1.4), 3.6)
        hh = 2.6 + 0.9 * _h(seed, 52) + (1.2 if H > 40 else 0.0)
        for k in range(6):
            p = at((_h(seed, 53 + k * 2) - 0.5) * 1.3, (_h(seed, 54 + k * 2) - 0.5) * 1.1)
            if _fits(p, u, v, hl, hw, rings, 0.5):
                _box(s, p, u, v, hl, hw, zt, zt + hh, _shade(wall, 0.96), (150, 150, 148), fid)
                placed.append((p, math.hypot(hl, hw)))
                n_eq += 1
                break
    kinds = []
    if cls == 4:
        if H > 9 and _h(seed, 61) < 0.55:
            kinds.append("tank")
        kinds += ["ac"] * int(min(A / 260, 3))
    elif cls in (1, 2, 3, 5, 6, 7, 9):
        kinds += ["ac"] * int(min(max(A / 110, 1), 10))
        if A > 380:
            kinds += ["tower"] * (1 + int(_h(seed, 62) * 2.2))
        if cls in (3, 6) and _h(seed, 63) < 0.6:
            kinds.append("tank")
    elif cls == 8:
        kinds += ["vent"] * int(min(A / 400, 4))
    elif H > 9:
        kinds += ["ac"] * int(min(A / 200, 4))
        if _h(seed, 64) < 0.3:
            kinds.append("tank")
    for k, kind in enumerate(kinds):
        for tr in range(5):
            p = at((_h(seed, 70 + k * 7 + tr) - 0.5) * 1.7, (_h(seed, 170 + k * 7 + tr) - 0.5) * 1.6)
            if kind == "ac":
                hl, hw, hh = 0.9 + 0.5 * _h(seed, 300 + k), 0.55, 1.1 + 0.5 * _h(seed, 320 + k)
                if not (_fits(p, u, v, hl, hw, rings, 0.7) and free(p, 1.2)):
                    continue
                _box(s, p, u, v, hl, hw, zt + 0.15, zt + 0.15 + hh, EQUIP, EQUIP_DARK, fid)
                if _h(seed, 340 + k) < 0.5:                       # 2 台並び
                    p2 = (p[0] + v[0] * 1.5, p[1] + v[1] * 1.5)
                    if _fits(p2, u, v, hl, hw, rings, 0.7):
                        _box(s, p2, u, v, hl, hw, zt + 0.15, zt + 0.15 + hh, EQUIP, EQUIP_DARK, fid)
                placed.append((p, 1.6))
            elif kind == "tank":
                rad = 1.0 + 0.5 * _h(seed, 360 + k)
                if not (_fits(p, u, v, rad, rad, rings, 0.6) and free(p, rad)):
                    continue
                _box(s, p, u, v, rad * 0.8, rad * 0.8, zt, zt + 0.7, EQUIP_DARK, EQUIP_DARK, fid)
                _cyl(s, p, rad, zt + 0.7, zt + 0.7 + 1.8 + 0.8 * _h(seed, 380 + k), TANK, _shade(TANK, 0.9), fid, 10)
                placed.append((p, rad))
            elif kind == "tower":
                rad = 1.1 + 0.6 * _h(seed, 400 + k)
                if not (_fits(p, u, v, rad, rad, rings, 0.8) and free(p, rad)):
                    continue
                _cyl(s, p, rad, zt + 0.3, zt + 0.3 + 2.0 + 0.8 * _h(seed, 420 + k), (176, 180, 178), (60, 64, 66), fid, 10)
                placed.append((p, rad))
            else:
                if not (_fits(p, u, v, 0.6, 0.6, rings, 0.8) and free(p, 0.9)):
                    continue
                _box(s, p, u, v, 0.6, 0.6, zt, zt + 0.9, EQUIP, EQUIP_DARK, fid)
                placed.append((p, 0.9))
            n_eq += 1
            break
    return n_eq


def build_one(s, rings, zb, zt, info, fid, stats):
    """1 棟を作る。rings[0] = 外周（反時計回り）、rings[1:] = 穴。→ 外壁の色"""
    H = zt - zb
    A = abs(_area(rings[0])) - sum(abs(_area(h)) for h in rings[1:])
    cls = int(info.get("light") or 0)
    seed = fid * 7919 + int(abs(rings[0][0, 0]) * 10) + int(abs(rings[0][0, 1]) * 10) * 31
    c, u, v, a, b = _obb(rings[0])
    fill = A / max(4 * a * b, 1e-6)
    house = cls in (0, 4) and H <= 10.5 and A <= 260 and len(rings) == 1
    shed_like = cls in (0, 8) and H <= 5.0 and A <= 40
    if house or shed_like:
        wall = _pick(WALLS_HOUSE, _h(seed, 1))
    elif cls == 4:
        wall = _pick(WALLS_APART, _h(seed, 1))
    elif cls in (1, 3):
        wall = _pick(WALLS_OFFICE, _h(seed, 1))
    elif cls in (2, 7, 9):
        wall = _pick(WALLS_SHOP, _h(seed, 1))
    elif cls in (5, 6):
        wall = _pick(WALLS_PUBLIC, _h(seed, 1))
    else:
        wall = _pick(WALLS_PLAIN if cls == 8 else WALLS_APART, _h(seed, 1))
    wall = _shade(wall, 0.94 + 0.12 * _h(seed, 2))

    # --- 勾配屋根（戸建て・物置・倉庫）
    kind = None
    if H >= 2.6 and b >= 1.3 and fill >= 0.72 and len(rings) == 1:
        t = _h(seed, 3)
        if shed_like:
            kind = "shed" if t < 0.7 else None
        elif house:
            kind = "gable" if t < 0.42 else "hip" if t < 0.6 else "shed" if t < 0.76 else None
        elif cls == 8 and H <= 13 and A <= 4000 and fill >= 0.85:
            kind = "gable" if t < 0.75 else None
    if kind:
        if cls == 8 and not house and not shed_like:
            tp, roofc, over = 0.12 + 0.1 * _h(seed, 4), _pick(ROOF_SHED, _h(seed, 5)), 0.25
        elif kind == "shed":
            tp, roofc, over = 0.1 + 0.14 * _h(seed, 4), _pick(ROOF_METAL, _h(seed, 5)), 0.35
        else:
            tp, roofc, over = 0.36 + 0.26 * _h(seed, 4), _pick(ROOF_METAL, _h(seed, 5)), 0.45
        rise = (2 * b if kind == "shed" else b) * tp
        if rise > H * 0.45:
            tp *= H * 0.45 / rise
        _pitched(s, rings, zb, zt, kind, tp, wall, roofc, fid, seed, over)
        stats[kind] = stats.get(kind, 0) + 1
        return wall
    # --- 陸屋根
    for r in rings:
        _walls(s, r, zb, zt, wall, 255, fid)
    roofc = _pick(ROOF_METAL if (house and _h(seed, 6) < 0.6) else ROOF_FLAT, _h(seed, 5))
    _cap(s, rings, zt, roofc, fid)
    if H < 2.6 or A < 12:
        stats["plain"] = stats.get("plain", 0) + 1
        return wall
    ph = 0.3 if house else 0.55 + 0.5 * _h(seed, 7) if H < 31 else 1.1
    cop = COPING if _h(seed, 8) < 0.6 else _shade(wall, 0.9)
    for r in rings:
        _parapet(s, r, zt, ph, 0.22, wall, cop, fid)
    stats["flat"] = stats.get("flat", 0) + 1
    top, top_rings = zt, rings
    # 高層ビルの塔屋階（屋上の一回り内側を 1 層立ち上げる）
    if H >= 45 and len(rings) == 1 and A > 300:
        inn = _offset(rings[0], 2.2 + 1.2 * _h(seed, 9))
        if inn is not None and abs(_area(inn)) > A * 0.35:
            ch = 3.8 + 2.4 * _h(seed, 10)
            crown = _shade(wall, 0.86)
            _walls(s, inn, zt, zt + ch, crown, SOLID, fid)
            _cap(s, [inn], zt + ch, roofc, fid)
            _parapet(s, inn, zt + ch, 0.5, 0.2, crown, cop, fid)
            stats["crown"] = stats.get("crown", 0) + 1
            top, top_rings = zt + ch, [inn]
    if not house:
        stats["equip"] = stats.get("equip", 0) + _rooftop(s, top_rings, top, cls, H, A, fid, seed, wall)
    if cls == 4 and H >= 8.5 and A >= 120:
        stats["balcony"] = stats.get("balcony", 0) + _balconies(s, rings, zb, zt, wall, fid, seed)
    return wall


# ---------------------------------------------------------------- 全体
def detail(P, N, I, F, features, keep_fids=()):
    """建物メッシュ（位置・法線・添字・建物 ID）を作り直す。
    features: {id: 建物情報}（"light" = 用途の分類）
    keep_fids: 形を変えない建物（写真テクスチャ付きの部分を持つ建物）
    → (P, N, C, F, I, 輪郭 {id: [輪…]}, 統計)"""
    tris = I.reshape(-1, 3)
    tf = F[tris[:, 0]]
    order = np.argsort(tf, kind="stable")
    tris, tf = tris[order], tf[order]
    starts = np.r_[0, np.nonzero(tf[1:] != tf[:-1])[0] + 1, len(tf)]
    s = Soup()
    stats, foot = {}, {}
    keep = set(int(k) for k in keep_fids)
    kp, kn, kc, kf, ki, koff = [], [], [], [], [], 0
    n_keep = n_new = 0
    for a, b in zip(starts[:-1], starts[1:]):
        fid = int(tf[a])
        t = tris[a:b]
        tp = P[t].astype(np.float64)                          # (T,3,3)
        fn = np.cross(tp[:, 1] - tp[:, 0], tp[:, 2] - tp[:, 0])
        ln = np.linalg.norm(fn, axis=1) + 1e-12
        nz = fn[:, 2] / ln
        roof = nz > 0.7
        rings = None
        zb = zt = 0.0
        if fid and fid not in keep and roof.any():
            zr = tp[roof][..., 2]
            zt = float(np.median(zr))
            zb = float(tp[..., 2].min())
            if float(zr.max() - zr.min()) < 0.25 and zt - zb >= 1.0:
                rings = rings_from_triangles(tp[roof][..., :2])
                if rings is not None:
                    area = abs(_area(rings[0])) - sum(abs(_area(h)) for h in rings[1:])
                    tri_a = 0.5 * float(np.abs(fn[roof][:, 2]).sum())
                    if abs(area - tri_a) > max(0.05 * tri_a, 1.0):
                        rings = None
        if rings is not None:
            n0, i0 = s.n, len(s.idx)
            try:
                build_one(s, rings, zb, zt, features.get(fid, {}), fid, stats)
                foot[fid] = rings
                n_new += 1
                continue
            except Exception:                                 # noqa: BLE001  形が特殊なら元のまま使う
                stats["error"] = stats.get("error", 0) + 1
                del s.pos[n0 * 3:], s.nor[n0 * 3:], s.col[n0 * 4:], s.feat[n0:], s.idx[i0:]
                s.n = n0
        # 元の形のまま（底面は見えないので捨てる）
        t = t[nz > -0.7]
        if not len(t):
            continue
        used, inv = np.unique(t.reshape(-1), return_inverse=True)
        kp.append(P[used]); kn.append(N[used]); kf.append(F[used])
        cls = int(features.get(fid, {}).get("light") or 0)
        pal = WALLS_OFFICE if cls in (1, 3) else WALLS_SHOP if cls in (2, 7, 9) else WALLS_PUBLIC if cls in (5, 6) else WALLS_APART
        col = np.tile(np.array(_pick(pal, _h(fid * 7919, 1)), np.float32), (len(used), 1))
        col[np.abs(N[used][:, 2]) > 0.7] = np.array(_pick(ROOF_FLAT, _h(fid * 7919, 5)), np.float32)
        kc.append(np.c_[col, np.full(len(used), 255)].astype(np.uint8))
        ki.append(inv.reshape(-1).astype(np.uint32) + koff)
        koff += len(used)
        n_keep += 1
    Pn, Nn, Cn, Fn, In = s.arrays()
    if kp:
        off = len(Pn)
        Pn = np.concatenate([Pn] + [p.astype(np.float32) for p in kp])
        Nn = np.concatenate([Nn] + [n.astype(np.float32) for n in kn])
        Cn = np.concatenate([Cn] + kc)
        Fn = np.concatenate([Fn] + [f.astype(np.uint32) for f in kf])
        In = np.concatenate([In] + [i + off for i in ki])
    stats["rebuilt"], stats["kept"] = n_new, n_keep
    return Pn, Nn, Cn, Fn, In, foot, stats
