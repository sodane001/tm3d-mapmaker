"""街の小物の 3D モデル: 木（広葉樹・針葉樹）・車・信号機（車両用・歩行者用）・街灯・噴水。

どれも地面を z = 0 として作り、呼び出し側が地形の高さを足す。
頂点色の α = 254 は「夜に光る部分」（ビューアが夜に発光させる）。
木の葉はなめらかな法線で作る（ビューアが輪郭を葉の形に欠かし、葉むらの濃淡を付ける）。
"""
from __future__ import annotations

import math

import numpy as np

GLOW_A = 254


def _ico(sub):
    t = (1 + 5 ** 0.5) / 2
    V = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
         (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    F = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6),
         (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10),
         (8, 6, 7), (9, 8, 1)]
    V = [np.array(v, float) / np.linalg.norm(v) for v in V]
    for _ in range(sub):
        mid, F2 = {}, []
        for a, b, c in F:
            m = []
            for p, q in ((a, b), (b, c), (c, a)):
                k = (min(p, q), max(p, q))
                if k not in mid:
                    v = V[p] + V[q]
                    V.append(v / np.linalg.norm(v))
                    mid[k] = len(V) - 1
                m.append(mid[k])
            F2 += [(a, m[0], m[2]), (b, m[1], m[0]), (c, m[2], m[1]), (m[0], m[1], m[2])]
        F = F2
    return np.array(V), [tuple(int(i) for i in f) for f in F]


ICO0 = _ico(0)     # 12 頂点・20 面
ICO1 = _ico(1)     # 42 頂点・80 面


def _add(mb, P, N, C):
    """頂点をまとめて足す（C は RGBA）。最初の頂点番号を返す"""
    v0 = len(mb.pos)
    n = len(P)
    mb.pos.extend(np.asarray(P, float).tolist())
    mb.nor.extend(np.asarray(N, float).tolist())
    mb.col.extend(np.clip(np.asarray(C, float), 0, 255).astype(int).tolist())
    if mb.uv is not None:
        mb.uv.extend([(0, 0)] * n)
    if mb.feat is not None:
        mb.feat.extend([0] * n)
    return v0


def _tube(mb, pts, col, sides=6, shade=(0.78, 1.0)):
    """折れ線 pts = [(x, y, z, 半径), ...] に沿った先細りの筒"""
    P = np.array([p[:3] for p in pts], float)
    d = P[-1] - P[0]
    d /= np.linalg.norm(d) + 1e-9
    u = np.cross(d, (0.0, 0.0, 1.0))
    if np.linalg.norm(u) < 1e-3:
        u = np.array((1.0, 0.0, 0.0))
    u /= np.linalg.norm(u)
    v = np.cross(d, u)
    ang = np.arange(sides) * 2 * math.pi / sides
    dirs = np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * v
    col = np.asarray(col, float)[:3]
    v0 = len(mb.pos)
    for i, (c, p) in enumerate(zip(P, pts)):
        s = shade[0] + (shade[1] - shade[0]) * i / max(len(P) - 1, 1)
        _add(mb, c + dirs * p[3], dirs, np.tile(np.r_[col * s, 255], (sides, 1)))
    for i in range(len(P) - 1):
        for k in range(sides):
            a, b = v0 + i * sides + k, v0 + i * sides + (k + 1) % sides
            mb.idx += [a, b, b + sides, a, b + sides, a + sides]


# ====================================================================== 木
BARK = [(86, 74, 62), (100, 88, 72), (72, 62, 54), (92, 80, 70), (150, 146, 138)]      # 最後はシラカバ
LEAF = [(50, 82, 38), (62, 96, 44), (44, 76, 42), (74, 102, 50), (56, 90, 34), (68, 98, 56), (84, 108, 48)]
NEEDLE = [(32, 62, 44), (38, 70, 48), (28, 56, 46)]
# 樹形: (名前, 樹冠の横幅の倍率, 樹冠の高さの倍率, 枝の開き 0 = 上向き〜1 = 横向き, 葉のかたまりの大きさ, 葉の色の候補)
SHAPES = (
    ("丸い木（ハルニレ・カエデ）", 1.00, 0.95, 0.60, 0.52, (0, 1, 4, 5)),
    ("盃形（ケヤキ）", 1.08, 0.92, 0.38, 0.46, (1, 3, 6)),
    ("卵形（イチョウ・シナノキ）", 0.80, 1.28, 0.30, 0.50, (2, 3, 6)),
    ("横広（サクラ）", 1.15, 0.72, 0.85, 0.48, (0, 4, 5)),
    ("シラカバ", 0.78, 1.18, 0.45, 0.40, (3, 6)),
)


def _path(mb, pts, col, sides=6, shade=(0.8, 1.0), tw=None):
    """折れ線 pts = [(x, y, z, 半径), ...] に沿った筒（曲がりに合わせて輪を傾ける）。tw = 色を筒のまわりで変える幅"""
    P = np.array([p[:3] for p in pts], float)
    n = len(P)
    col = np.asarray(col, float)[:3]
    ang = np.arange(sides) * 2 * math.pi / sides
    v0 = len(mb.pos)
    u = None
    for i in range(n):
        d = P[min(i + 1, n - 1)] - P[max(i - 1, 0)]
        d /= np.linalg.norm(d) + 1e-9
        if u is None:
            u = np.cross(d, (0.0, 0.0, 1.0))
            if np.linalg.norm(u) < 1e-3:
                u = np.array((1.0, 0.0, 0.0))
        u = u - d * float(u @ d)
        u /= np.linalg.norm(u) + 1e-9
        v = np.cross(d, u)
        dirs = np.cos(ang)[:, None] * u + np.sin(ang)[:, None] * v
        s = shade[0] + (shade[1] - shade[0]) * i / max(n - 1, 1)
        C = np.tile(np.r_[col * s, 255], (sides, 1))
        if tw:
            C[:, :3] *= (1 + tw * np.cos(ang * 2 + i * 1.3))[:, None]
        _add(mb, P[i] + dirs * pts[i][3], dirs, C)
    for i in range(n - 1):
        for k in range(sides):
            a, b = v0 + i * sides + k, v0 + i * sides + (k + 1) % sides
            mb.idx += [a, b, b + sides, a, b + sides, a + sides]


def _sway(mb, v0, x, y, h, crown):
    """木の揺れやすさを頂点色の α に書く（255 = 動かない … 155 = いちばん揺れる）。根元は動かず、梢と枝先ほど揺れる"""
    for i in range(v0, len(mb.pos)):
        px, py, pz = mb.pos[i]
        w = min(max(pz / max(h, 1.0), 0.0), 1.0) ** 1.6
        w *= 0.7 + 0.3 * min(math.hypot(px - x, py - y) / max(crown, 0.5), 1.0)
        c = mb.col[i]
        mb.col[i] = [c[0], c[1], c[2], 255 - int(round(min(w, 1.0) * 100))]


def _blob(mb, c, rad, base, rng, ico, axis, lump):
    """葉のかたまり: でこぼこの楕円体。下側と幹に近い側を暗くして、葉の重なりの陰を付ける"""
    V, F = ico
    k = rng.normal(size=(3, 3)) * 1.7
    ph = rng.uniform(0, 6.283, 3)
    bump = (np.sin(V @ k[0] + ph[0]) + np.sin(V @ k[1] + ph[1]) + np.sin(V @ k[2] + ph[2])) / 3
    rad = np.asarray(rad, float)
    P = V * (1 + lump * bump)[:, None] * rad + np.asarray(c, float)
    N = V / rad
    N /= np.linalg.norm(N, axis=1)[:, None]
    up = N[:, 2] * 0.5 + 0.5
    out = np.clip(np.hypot(P[:, 0] - axis[0], P[:, 1] - axis[1]) / axis[2], 0, 1)
    s = (0.46 + 0.6 * up) * (0.74 + 0.26 * out) * (1 + 0.14 * bump)
    C = np.c_[base[None, :] * s[:, None] + up[:, None] * np.array((12.0, 11.0, 0.0)), np.full(len(V), 255.0)]
    v0 = _add(mb, P, N, C)
    for a, b, c_ in F:
        mb.idx += [v0 + a, v0 + b, v0 + c_]


def _conifer(mb, x, y, h, crown, seed, rng):
    """針葉樹（トドマツ・エゾマツ風）: 段ごとに、枝先の垂れた枝を放射状に出す。枝の付け根は暗い芯の円錐でふさぐ"""
    base = np.array(NEEDLE[seed % len(NEEDLE)], float) * rng.uniform(0.9, 1.1)
    lean = rng.uniform(-0.012, 0.012, 2) * h
    r0 = 0.06 + h * 0.012
    _path(mb, [(x, y, 0, r0 * 1.5), (x, y, 0.3, r0), (x + lean[0], y + lean[1], h * 0.72, 0.04)], (78, 62, 50), 5, (0.8, 1.0), 0.06)
    tiers = 5 if h < 7 else 6 if h < 12 else 7
    th = h * rng.uniform(0.10, 0.17)
    R = min(crown, h * 0.3)
    S = 6
    for t in range(tiers):
        f = t / (tiers - 1)
        z0 = th + (h - th) * 0.80 * f
        rr = R * (1 - 0.80 * f) * rng.uniform(0.92, 1.08)
        zt = h if t == tiers - 1 else z0 + (h - th) * (0.40 - 0.1 * f)
        cx, cy = x + lean[0] * z0 / (h * 0.72), y + lean[1] * z0 / (h * 0.72)
        # 芯（暗い円錐）
        ang = (np.arange(S) + rng.uniform(0, 1)) * 2 * math.pi / S
        ring = np.c_[cx + rr * 0.52 * np.cos(ang), cy + rr * 0.52 * np.sin(ang), np.full(S, z0 - rr * 0.04)]
        nr = np.c_[np.cos(ang) * 0.8, np.sin(ang) * 0.8, np.full(S, 0.6)]
        v0 = _add(mb, ring, nr, np.tile(np.r_[base * (0.5 + 0.2 * f), 255], (S, 1)))
        v1 = _add(mb, np.tile((cx, cy, zt), (S, 1)), nr * (0.5, 0.5, 1.3), np.tile(np.r_[base * (0.62 + 0.2 * f), 255], (S, 1)))
        for i in range(S):
            mb.idx += [v0 + i, v0 + (i + 1) % S, v1 + i]
        # 枝: 付け根 → 中ほど（幅がいちばん広い）→ 垂れた枝先
        nb = 8 if t < tiers - 2 else 6 if t < tiers - 1 else 5
        a0 = rng.uniform(0, 6.283)
        for k in range(nb):
            a = a0 + (k + rng.uniform(-0.22, 0.22)) * 2 * math.pi / nb
            ca, sa = math.cos(a), math.sin(a)
            ln = rr * rng.uniform(0.82, 1.1)
            wd = ln * rng.uniform(0.26, 0.34)
            zr = z0 + rr * rng.uniform(0.22, 0.34)
            root = (cx + ca * rr * 0.08, cy + sa * rr * 0.08, zr)
            mid = (cx + ca * ln * 0.56, cy + sa * ln * 0.56, z0 + rr * 0.06)
            tip = (cx + ca * ln, cy + sa * ln, z0 - ln * rng.uniform(0.2, 0.34))
            P = [root, (mid[0] - sa * wd, mid[1] + ca * wd, mid[2] - wd * 0.2), tip, (mid[0] + sa * wd, mid[1] - ca * wd, mid[2] - wd * 0.2)]
            nrm = (ca * 0.5, sa * 0.5, 0.86)
            tc = base * (0.86 + 0.34 * f) * rng.uniform(0.92, 1.08)
            C = [np.r_[tc * 0.72, 255], np.r_[tc, 255], np.r_[tc * 1.12 + (6, 10, 0), 255], np.r_[tc, 255]]
            b0 = _add(mb, P, [nrm] * 4, C)
            mb.idx += [b0, b0 + 1, b0 + 2, b0, b0 + 2, b0 + 3]


def tree(mb, x, y, h=7.0, seed=0, crown=None, conifer=False):
    """木。広葉樹は、根張りのある曲がった幹・上へ伸びる大枝・枝先ごとの葉のかたまりで作る。crown = 樹冠の半径。
    樹形は 5 種類（丸い木・盃形・卵形・横広・シラカバ）。頂点色の α は風での揺れやすさ（255 = 動かない）"""
    seed = int(seed) & 0xFFFFFFFF
    rng = np.random.default_rng(seed)
    crown = float(crown or h * 0.32)
    v_first = len(mb.pos)
    if conifer:
        _conifer(mb, x, y, h, crown, seed, rng)
        return _sway(mb, v_first, x, y, h, crown)
    kind = (0, 0, 0, 1, 1, 1, 2, 2, 3, 3, 4)[(seed // 3) % 11]
    _name, sx, sz, spread, lumpR, leafs = SHAPES[kind]
    R = crown * sx
    ch = min(crown * 2 * sz, h * 0.84)        # 樹冠の高さ
    cz = h - ch / 2
    base = np.array(LEAF[leafs[seed % len(leafs)]], float) * rng.uniform(0.9, 1.1)
    if kind == 4:
        bark = np.array(BARK[4], float)
    else:
        bark = np.array(BARK[(seed // 7) % 4], float) * rng.uniform(0.9, 1.08)
    tier = 0 if crown < 2.3 else 1 if crown < 4.0 else 2    # 小さい木ほど簡略に（数が多いので）
    th = max(cz - ch * (0.28 if spread < 0.5 else 0.18), h * 0.22)      # 枝分かれの高さ
    r0 = (0.05 + h * 0.0125) * (0.8 if kind == 4 else 1.0)
    lean = rng.uniform(-0.04, 0.04, 2) * h
    bend = rng.uniform(-0.025, 0.025, 2) * h
    top = (x + lean[0], y + lean[1], cz + ch * 0.12)       # 幹は樹冠の中まで伸ばす

    def trunk_at(z):
        t = min(max(z / top[2], 0.0), 1.0)
        s = math.sin(t * math.pi)
        return (x + lean[0] * t + bend[0] * s, y + lean[1] * t + bend[1] * s, z)
    zs = (0.0, min(0.35, th * 0.2), th * 0.55, th, top[2])
    rs = (r0 * 1.6, r0 * 1.08, r0 * 0.94, r0 * 0.8, r0 * 0.28)
    if tier == 0:
        zs, rs = (zs[0], zs[1], zs[3], zs[4]), (rs[0], rs[1], rs[3], rs[4])
    _path(mb, [(*trunk_at(z), r) for z, r in zip(zs, rs)], bark, (5, 6, 7)[tier], (0.78, 1.0), 0.07)
    cx, cy = top[0], top[1]
    axis = (cx, cy, max(R, 0.5))
    a0 = rng.uniform(0, 6.283)
    # 葉のかたまりの位置: 樹冠の楕円体の表面近くに、らせん状に散らす（盃形は下ほど細く、横広は平たく）
    n = (3, 5, 7)[tier] + (int(rng.integers(0, 2)) if tier else 0)
    clus = []
    for k in range(n):
        f = (k + 0.5) / n
        up = 0.92 - 1.25 * f                      # 上（1）→ 下（-0.33）
        a = a0 + k * 2.39996 + rng.uniform(-0.25, 0.25)
        ring = math.sqrt(max(1 - up * up, 0.0))
        if kind == 1:
            ring *= 0.55 + 0.45 * (up * 0.5 + 0.5)
        d = R * (0.5 + 0.12 * rng.uniform(-1, 1)) * ring
        zz = cz + ch * 0.5 * up * 0.62
        rr = R * lumpR * rng.uniform(0.86, 1.12) * (0.82 + 0.18 * ring)
        rr = min(rr, max(R * 1.08 - d, R * 0.3))
        clus.append((cx + d * math.cos(a), cy + d * math.sin(a), zz, rr))
    # 大枝: 幹から、葉のかたまりの中心へ（途中で上へ反る）
    nb = (0, 4, 6)[tier]
    for k, (bx, by, bz, rr) in enumerate(clus[:nb] if nb else ()):
        f = 0.5 + 0.45 * (k / max(nb - 1, 1))
        zb = th * (1.02 - 0.42 * (1 - f)) if bz > th else th * 0.8
        s = trunk_at(min(zb, top[2] * 0.9))
        mx, my = s[0] + (bx - s[0]) * 0.55, s[1] + (by - s[1]) * 0.55
        mz = s[2] + (bz - s[2]) * (0.35 + 0.3 * spread)
        rb = r0 * (0.42 - 0.03 * k)
        _path(mb, [(*s, rb), (mx, my, mz, rb * 0.62), (bx, by, bz, rb * 0.2)], bark * 0.92, 4 if tier == 2 else 3, (0.95, 0.85))
        if tier == 2 and k % 2 == 0:               # 小枝
            a = rng.uniform(0, 6.283)
            _path(mb, [(mx, my, mz, rb * 0.4), (mx + math.cos(a) * rr * 0.8, my + math.sin(a) * rr * 0.8, mz + rr * 0.7, rb * 0.12)],
                  bark * 0.88, 3, (0.9, 0.85))
    _blob(mb, (cx, cy, cz + ch * 0.06), (R * 0.66, R * 0.66, ch * 0.4), base * 0.94, rng, ICO1 if tier else ICO0, axis, 0.16)
    for bx, by, bz, rr in clus:
        _blob(mb, (bx, by, bz), (rr, rr, rr * rng.uniform(0.72, 0.92)), base * rng.uniform(0.9, 1.1), rng, ICO0, axis, 0.13)
    _sway(mb, v_first, x, y, h, crown)


# ====================================================================== 車
GLASS = (30, 38, 48, 255)
TIRE = (24, 24, 26, 255)
HUB = (158, 160, 164, 255)
HEAD = (255, 250, 232, GLOW_A)
TAIL = (214, 26, 22, GLOW_A)
GRILLE = (34, 36, 40, 255)


def _prism(mb, base, top, z0, z1, side, cap=None):
    """底面 base・上面 top（反時計回りの 4 点）を持つ角錐台。cap を渡すと上面も張る"""
    n = len(base)
    for i in range(n):
        a, b = base[i], base[(i + 1) % n]
        c, d = top[(i + 1) % n], top[i]
        A, B, C = np.array([*a, z0]), np.array([*b, z0]), np.array([*c, z1])
        nrm = np.cross(B - A, C - A)
        nrm = tuple(nrm / (np.linalg.norm(nrm) + 1e-9))
        mb.quad((*a, z0), (*b, z0), (*c, z1), (*d, z1), nrm, side)
    if cap is not None:
        i0 = [mb.vert((*p, z1), (0, 0, 1), cap) for p in top]
        mb.idx += [i0[0], i0[1], i0[2], i0[0], i0[2], i0[3]]


def _wheel(mb, cx, cy, ax, ay, r, w):
    """タイヤ。(cx, cy) = 外側の面の中心、(ax, ay) = 車の外向き"""
    fx, fy = -ay, ax
    n = 8
    cs = [(math.cos(2 * math.pi * k / n), math.sin(2 * math.pi * k / n)) for k in range(n)]
    nrm = (ax, ay, 0)
    for rad, col, off in ((r, TIRE, 0.0), (r * 0.56, HUB, 0.008)):
        ox, oy = cx + ax * off, cy + ay * off
        c = mb.vert((ox, oy, r), nrm, col)
        vs = [mb.vert((ox + fx * rad * c_, oy + fy * rad * c_, r + rad * s_), nrm, col) for c_, s_ in cs]
        for k in range(n):
            mb.idx += [c, vs[k], vs[(k + 1) % n]]
    for k in range(n):
        (c0, s0), (c1, s1) = cs[k], cs[(k + 1) % n]
        cm, sm = (c0 + c1) / 2, (s0 + s1) / 2
        p0 = (cx + fx * r * c0, cy + fy * r * c0, r + r * s0)
        p1 = (cx + fx * r * c1, cy + fy * r * c1, r + r * s1)
        q0 = (p0[0] - ax * w, p0[1] - ay * w, p0[2])
        q1 = (p1[0] - ax * w, p1[1] - ay * w, p1[2])
        mb.quad(p0, p1, q1, q0, (fx * cm, fy * cm, sm), TIRE)


def vehicle(mb, x, y, heading, length, width, color):
    """航空写真から読み取った車を 3D モデルにする（軽・乗用車・ミニバン／トラック／バス）。
    車体・窓・タイヤ・前照灯・尾灯つき"""
    c, s_ = math.cos(heading), math.sin(heading)

    def P(u, v):
        return (x + u * c - v * s_, y + u * s_ + v * c)

    def rect(l0, l1, w):    # 前後 l0..l1・幅 w（反時計回り）
        return [P(l0, -w / 2), P(l1, -w / 2), P(l1, w / 2), P(l0, w / 2)]

    def face(l, v0, v1, z0, z1, col, front):   # 前面・後面に貼る小さな板
        n = (c, s_, 0) if front else (-c, -s_, 0)
        a, b = P(l, v0), P(l, v1)
        mb.quad((*a, z0), (*b, z0), (*b, z1), (*a, z1), n, col)

    def wheels(L, W, r, wb):
        for u in (-wb, wb):
            for sgn in (-1, 1):
                wx, wy = P(u, sgn * (W / 2 + 0.015))
                _wheel(mb, wx, wy, -s_ * sgn, c * sgn, r, 0.22)

    def lights(L, W, z0, z1, inset=0.0):
        for sgn in (-1, 1):
            face(L / 2 + 0.012 - inset, sgn * (W / 2 - 0.42), sgn * (W / 2 - 0.1), z0, z1, HEAD, True)
            face(-L / 2 - 0.012, sgn * (W / 2 - 0.42), sgn * (W / 2 - 0.1), z0 + 0.05, z1 + 0.08, TAIL, False)
        face(L / 2 + 0.01 - inset, -(W / 2 - 0.5), W / 2 - 0.5, z0 - 0.02, z1 - 0.03, GRILLE, True)

    body = tuple(int(min(255, ch * 1.08 + 6)) for ch in color) + (255,)
    dark = tuple(int(ch * 0.55) for ch in body[:3]) + (255,)
    seed = int(abs(x) * 13 + abs(y) * 7)
    if length < 5.6:  # 乗用車
        L, W = min(max(length, 3.3), 4.9), min(max(width, 1.48), 1.88)
        if L < 3.75:        # 軽自動車: 背が高い箱形
            cab, top, H, belt = (-0.47, 0.30), (-0.45, 0.20), 1.68, 0.95
            W = min(W, 1.5)
        elif seed % 3 == 0:  # ミニバン・SUV
            cab, top, H, belt = (-0.47, 0.25), (-0.44, 0.11), 1.74, 1.0
        elif seed % 3 == 1:  # ハッチバック
            cab, top, H, belt = (-0.46, 0.17), (-0.40, 0.03), 1.5, 0.92
        else:                # セダン
            cab, top, H, belt = (-0.31, 0.17), (-0.21, 0.04), 1.43, 0.9
        _prism(mb, rect(-L / 2 + 0.03, L / 2 - 0.03, W - 0.06), rect(-L / 2, L / 2, W), 0.18, 0.5, body)      # 裾
        _prism(mb, rect(-L / 2, L / 2, W), rect(-L / 2 + 0.05, L / 2 - 0.1, W - 0.07), 0.5, belt, body, body)  # 胴
        _prism(mb, rect(L * cab[0], L * cab[1], W - 0.1), rect(L * top[0], L * top[1], W - 0.34), belt, H, GLASS, body)
        # 窓の柱（前後の窓と横の窓を分ける）
        for u in (cab[0] * 0.3 + cab[1] * 0.7, cab[0] * 0.72 + cab[1] * 0.28):
            tu = top[0] + (top[1] - top[0]) * (u - cab[0]) / (cab[1] - cab[0])
            for sgn in (-1, 1):
                a, b = P(L * u - 0.04, sgn * (W / 2 - 0.045)), P(L * u + 0.04, sgn * (W / 2 - 0.045))
                a2, b2 = P(L * tu - 0.04, sgn * (W / 2 - 0.165)), P(L * tu + 0.04, sgn * (W / 2 - 0.165))
                mb.quad((*a, belt), (*b, belt), (*b2, H), (*a2, H), (-s_ * sgn, c * sgn, 0.25), body)
        wheels(L, W, 0.31, L / 2 - 0.78)
        lights(L, W, 0.56, 0.7, 0.03)
    elif length < 8.8:  # バン・トラック
        L, W = min(length, 8.5), min(max(width, 1.8), 2.45)
        _prism(mb, rect(-L / 2 + 0.2, L / 2 - 0.2, W - 0.2), rect(-L / 2 + 0.2, L / 2 - 0.2, W - 0.2), 0.3, 0.6, dark)   # 車台
        _prism(mb, rect(-L / 2, L / 2 - 2.0, W), rect(-L / 2, L / 2 - 2.0, W), 0.6, 2.75, body, body)                    # 荷箱
        _prism(mb, rect(L / 2 - 1.9, L / 2, W - 0.06), rect(L / 2 - 1.9, L / 2 - 0.12, W - 0.06), 0.45, 1.55, body)
        _prism(mb, rect(L / 2 - 1.9, L / 2 - 0.12, W - 0.06), rect(L / 2 - 1.85, L / 2 - 0.5, W - 0.14), 1.55, 2.35, GLASS, body)
        wheels(L, W, 0.42, L / 2 - 1.15)
        lights(L, W, 0.62, 0.8)
    else:  # バス
        L, W = min(length, 12.0), min(max(width, 2.3), 2.5)
        _prism(mb, rect(-L / 2 + 0.02, L / 2 - 0.02, W - 0.04), rect(-L / 2, L / 2, W), 0.32, 0.6, dark)
        _prism(mb, rect(-L / 2, L / 2, W), rect(-L / 2, L / 2, W), 0.6, 1.55, body)
        _prism(mb, rect(-L / 2, L / 2, W), rect(-L / 2, L / 2, W), 1.55, 2.5, GLASS)
        _prism(mb, rect(-L / 2, L / 2, W), rect(-L / 2 + 0.12, L / 2 - 0.12, W - 0.1), 2.5, 3.05, body, body)
        for k in range(1, int(L // 1.5)):          # 窓の柱
            u = -L / 2 + k * L / int(L // 1.5)
            for sgn in (-1, 1):
                a, b = P(u - 0.05, sgn * (W / 2 + 0.006)), P(u + 0.05, sgn * (W / 2 + 0.006))
                mb.quad((*a, 1.55), (*b, 1.55), (*b, 2.5), (*a, 2.5), (-s_ * sgn, c * sgn, 0), body)
        wheels(L, W, 0.48, L / 2 - 2.0)
        lights(L, W, 0.7, 0.9)


# ====================================================================== 信号機
SIG_POLE = (146, 148, 146)          # 亜鉛めっきの柱
SIG_POLE_DARK = (78, 66, 56)        # 景観色（こげ茶）の柱
SIG_BOX = (150, 154, 156, 255)
SIG_BACK = (128, 132, 134, 255)
SIG_HOOD = (60, 62, 66, 255)
SIG_ON = {"r": (255, 44, 30), "y": (255, 190, 40), "g": (20, 230, 170)}
SIG_OFF = {"r": (70, 20, 16, 255), "y": (72, 58, 14, 255), "g": (12, 56, 42, 255)}
PED_BG = (16, 17, 19, 255)
# 歩行者用信号の人形（-0.5〜0.5 のマスの中。頭の中心と半径、四角形のならび）
PED_STOP = ((0.0, 0.30, 0.085), (((-0.12, 0.19), (0.12, 0.19), (0.12, -0.04), (-0.12, -0.04)),
                                 ((-0.11, -0.04), (-0.015, -0.04), (-0.015, -0.40), (-0.11, -0.40)),
                                 ((0.015, -0.04), (0.11, -0.04), (0.11, -0.40), (0.015, -0.40)),
                                 ((-0.20, 0.18), (-0.14, 0.18), (-0.14, -0.06), (-0.20, -0.06)),
                                 ((0.14, 0.18), (0.20, 0.18), (0.20, -0.06), (0.14, -0.06))))
PED_WALK = ((0.03, 0.30, 0.085), (((-0.08, 0.19), (0.12, 0.19), (0.08, -0.04), (-0.10, -0.04)),
                                  ((-0.10, -0.04), (0.0, -0.04), (-0.16, -0.40), (-0.27, -0.40)),
                                  ((0.0, -0.04), (0.08, -0.04), (0.26, -0.36), (0.16, -0.40)),
                                  ((0.10, 0.17), (0.13, 0.12), (0.27, 0.02), (0.24, -0.03)),
                                  ((-0.07, 0.17), (-0.10, 0.12), (-0.24, 0.0), (-0.20, -0.04))))


def _box3(mb, c, r, f, u, hw, hd, hh, col, top=None):
    """中心 c・右 r・前 f・上 u（単位ベクトル）の直方体。hw・hd・hh = 幅・奥行・高さの半分"""
    c, r, f, u = (np.asarray(v, float) for v in (c, r, f, u))
    for n, a, b, ha, hb, hn in ((f, r, u, hw, hh, hd), (-f, -r, u, hw, hh, hd), (r, -f, u, hd, hh, hw), (-r, f, u, hd, hh, hw),
                                (u, r, -f, hw, hd, hh), (-u, r, f, hw, hd, hh)):
        o = c + n * hn
        q = [o - a * ha - b * hb, o + a * ha - b * hb, o + a * ha + b * hb, o - a * ha + b * hb]
        mb.quad(*[tuple(p) for p in q], tuple(n), top if (top is not None and n is u) else col)


def _lens(mb, c, r, f, u, rad, col, n=10):
    c, r, f, u = (np.asarray(v, float) for v in (c, r, f, u))
    i0 = mb.vert(tuple(c), tuple(f), col)
    vs = [mb.vert(tuple(c + r * rad * math.cos(2 * math.pi * j / n) + u * rad * math.sin(2 * math.pi * j / n)), tuple(f),
                  tuple(int(v * 0.82) for v in col[:3]) + (col[3],)) for j in range(n)]
    for j in range(n):
        mb.idx += [i0, vs[j], vs[(j + 1) % n]]


def _hood(mb, c, r, f, u, rad, length, col, n=5):
    """灯の上半分を覆うひさし（半円筒）"""
    c, r, f, u = (np.asarray(v, float) for v in (c, r, f, u))
    prev = None
    for j in range(n + 1):
        a = math.pi * (j / n) * 1.16 - 0.08 * math.pi
        d = r * math.cos(a) + u * math.sin(a)
        p0 = c + d * rad
        p1 = c + d * rad * 1.04 + f * length * (0.55 + 0.45 * math.sin(max(a, 0.0)))
        if prev is not None:
            mb.quad(tuple(prev[0]), tuple(p0), tuple(p1), tuple(prev[1]), tuple(d), col)
        prev = (p0, p1)


def _ped_signal(mb, c, r, f, state):
    """歩行者用信号（上 = 赤の止まれ、下 = 青の進め）。c = 箱の中心、r = 見る人から見て右、f = 灯面の向き。点いている灯の位置を返す"""
    u = np.array((0.0, 0.0, 1.0))
    c, r, f = np.asarray(c, float), np.asarray(r, float), np.asarray(f, float)
    _box3(mb, c, r, f, u, 0.19, 0.075, 0.43, SIG_BOX)
    out = None
    for k, (key, fig, dz) in enumerate((("r", PED_STOP, 0.205), ("g", PED_WALK, -0.205))):
        on = key == state
        o = c + u * dz + f * 0.079
        s = 0.34
        q = [o + r * a * s / 2 + u * b * s / 2 for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        mb.quad(*[tuple(p) for p in q], tuple(f), PED_BG)
        col = (*SIG_ON[key], GLOW_A) if on else SIG_OFF[key]
        o2 = o + f * 0.004
        (hx, hy, hr), quads = fig
        _lens(mb, o2 + r * hx * s + u * hy * s, r, f, u, hr * s, col, 6)
        for qd in quads:
            mb.quad(*[tuple(o2 + r * a * s + u * b * s) for a, b in qd], tuple(f), col)
        top = o + u * (s / 2 + 0.012)
        mb.quad(tuple(top - r * 0.19), tuple(top + r * 0.19), tuple(top + r * 0.19 + f * 0.15 - u * 0.02),
                tuple(top - r * 0.19 + f * 0.15 - u * 0.02), (0, 0, 1), SIG_HOOD)
        if on:
            out = (float(o[0] + f[0] * 0.05), float(o[1] + f[1] * 0.05), float(o[2]), SIG_ON[key])
    return out


def traffic_signal(mb, x, y, fx, fy, ax, ay, arm, lit="g", horizontal=False, ped=(), dark=False, box=False):
    """車両用信号機。(fx, fy) = 灯面の向く方向、(ax, ay) = 腕を伸ばす方向。
    horizontal = 横型（左から青・黄・赤）。そうでなければ雪の積もりにくい縦型（上から赤・黄・青）。
    ped = 柱に付ける歩行者用信号 [(向き x, 向き y, "r" か "g"), ...]。box = 柱に制御機の箱を付ける。
    点いている灯の (x, y, z, (r, g, b)) のリストを返す"""
    H = 6.6
    pole = SIG_POLE_DARK if dark else SIG_POLE
    _path(mb, [(x, y, 0, 0.17), (x, y, 0.42, 0.17), (x, y, 0.47, 0.115), (x, y, H, 0.085)], pole, 6, (0.86, 1.0))
    za = H - 0.95
    ex, ey = x + ax * arm, y + ay * arm
    _path(mb, [(x, y, za, 0.07), (x + ax * arm * 0.5, y + ay * arm * 0.5, za + 0.1, 0.062), (ex, ey, za + 0.14, 0.052)], pole, 5, (1.0, 1.0))
    bx, by = x + ax * arm * 0.62, y + ay * arm * 0.62
    _path(mb, [(x, y, H - 0.06, 0.03), (bx, by, za + 0.13, 0.026)], pole, 3, (0.95, 0.95))       # 腕を吊る斜めの支え
    f = np.array((fx, fy, 0.0))
    r = np.array((-fy, fx, 0.0))            # 灯を見る人から見て右（灯の並びの向き）
    u = np.array((0.0, 0.0, 1.0))
    if horizontal:
        hw, hh, hd = 0.64, 0.225, 0.07
        hc = np.array((ex, ey, za + 0.14)) + f * 0.14
        offs = {"g": -r * 0.41, "y": r * 0.0, "r": r * 0.41}      # 見る人から見て左が青、右が赤
    else:
        hw, hh, hd = 0.225, 0.64, 0.07
        hc = np.array((ex, ey, za - 0.42)) + f * 0.14
        offs = {"r": u * 0.41, "y": u * 0.0, "g": -u * 0.41}
    _box3(mb, hc, r, f, u, hw, hd, hh, SIG_BOX)
    _box3(mb, hc - f * (hd + 0.03), r, f, u, hw * 0.55, 0.03, hh * 0.55, SIG_BACK)       # 背面のふた
    _path(mb, [(ex, ey, za + 0.14, 0.03), (*(hc - f * (hd + 0.05))[:2], hc[2], 0.03)], pole, 3, (1.0, 1.0))
    out = []
    for k in "ryg":
        on = k == lit
        col = (*SIG_ON[k], GLOW_A) if on else SIG_OFF[k]
        lc = hc + offs[k] + f * (hd + 0.006)
        _lens(mb, lc, r, f, u, 0.15, col)
        _hood(mb, lc - f * 0.004, r, f, u, 0.165, 0.2, SIG_HOOD)
        if on:
            out.append((float(lc[0] + fx * 0.05), float(lc[1] + fy * 0.05), float(lc[2]), SIG_ON[k]))
    for px, py, st in ped:
        pf = np.array((px, py, 0.0))
        pr = np.array((-py, px, 0.0))
        g = _ped_signal(mb, np.array((x, y, 2.95)) + pf * 0.24, pr, pf, st)
        _box3(mb, np.array((x, y, 2.95)) + pf * 0.13, pr, pf, u, 0.035, 0.05, 0.035, pole + (255,))
        if g:
            out.append(g)
    if box:                                      # 信号の制御機（柱に取り付けた灰色の箱）
        bf = -f
        _box3(mb, np.array((x, y, 1.75)) + bf * 0.27, np.array((fy, -fx, 0.0)), bf, u, 0.22, 0.15, 0.36, (176, 178, 176, 255))
    return out


# ====================================================================== 街灯
LAMP_GLOW = (255, 236, 200, GLOW_A)
LAMP_POLE = (112, 116, 120)
PARK_POLE = (46, 60, 52)


def street_lamp(mb, x, y, dx, dy, h=8.0, park=False):
    """街灯。(dx, dy) は灯具を伸ばす向き（道路側）。灯具の位置を返す。
    道路灯 = 先細りの柱から弓なりの腕を出した LED 灯。公園灯 = 柱の上に笠つきの灯ろう"""
    u = np.array((0.0, 0.0, 1.0))
    if park:
        _path(mb, [(x, y, 0, 0.11), (x, y, 0.3, 0.1), (x, y, 0.36, 0.06), (x, y, h, 0.048)], PARK_POLE, 6, (0.85, 1.0))
        n = 8
        ang = np.arange(n) * 2 * math.pi / n
        ring = lambda rr, z: [(x + rr * math.cos(a), y + rr * math.sin(a), z) for a in ang]   # noqa: E731
        b0, b1, t1 = ring(0.11, h), ring(0.2, h + 0.1), ring(0.21, h + 0.5)
        cap, tip = ring(0.3, h + 0.52), (x, y, h + 0.7)
        for k in range(n):
            k2 = (k + 1) % n
            nm = (math.cos(ang[k] + math.pi / n), math.sin(ang[k] + math.pi / n), 0)
            mb.quad(b0[k], b0[k2], b1[k2], b1[k], (nm[0] * 0.6, nm[1] * 0.6, -0.8), PARK_POLE + (255,))
            mb.quad(b1[k], b1[k2], t1[k2], t1[k], nm, LAMP_GLOW)
            i = [mb.vert(p, (nm[0] * 0.5, nm[1] * 0.5, 0.86), PARK_POLE + (255,)) for p in (cap[k], cap[k2], tip)]
            mb.idx += i
            mb.quad(t1[k], t1[k2], cap[k2], cap[k], (0, 0, -1), PARK_POLE + (255,))
        return (x, y, h + 0.3)
    L = 1.9
    d = np.array((dx, dy, 0.0))
    _path(mb, [(x, y, 0, 0.14), (x, y, 0.5, 0.135), (x, y, 0.56, 0.1), (x, y, h - 0.9, 0.065)], LAMP_POLE, 6, (0.86, 1.0))
    pts = []
    for t in (0.0, 0.3, 0.62, 1.0):                # 弓なりの腕
        s = math.sin(t * math.pi / 2)
        p = np.array((x, y, h - 0.9)) + d * L * (1 - math.cos(t * math.pi / 2)) * 0.92 + u * (0.9 + 0.12) * s
        pts.append((*p, 0.065 - 0.02 * t))
    pts[-1] = (x + dx * L * 0.92, y + dy * L * 0.92, h + 0.12, 0.045)
    _path(mb, pts, LAMP_POLE, 5, (1.0, 1.0))
    c = np.array((x + dx * (L * 0.92 + 0.32), y + dy * (L * 0.92 + 0.32), h + 0.1))
    r = np.array((-dy, dx, 0.0))
    _box3(mb, c, r, d, u, 0.13, 0.36, 0.045, LAMP_POLE + (255,))
    q = [c - u * 0.05 + r * a * 0.105 + d * b * 0.31 for a, b in ((-1, -1), (-1, 1), (1, 1), (1, -1))]
    mb.quad(*[tuple(p) for p in q], (0, 0, -1), LAMP_GLOW)
    return (float(c[0]), float(c[1]), h + 0.04)


# ====================================================================== 噴水
SPRAY_UP, SPRAY_DOWN, FOAM = 254, 252, 250       # 水しぶきの印（頂点色の α）: 吹き上がる水・落ちる水・水面の泡
F_STONE, F_COPING, F_DARK = (168, 163, 154, 255), (196, 191, 182, 255), (120, 116, 110, 255)
F_WATER = (70, 132, 176, 255)


def _lathe(mb, x, y, prof, n, cols, flip=False):
    """断面 prof = [(半径, 高さ), ...] を回して作る面。cols = 区間ごとの色"""
    ang = [2 * math.pi * k / n for k in range(n + 1)]
    for i in range(len(prof) - 1):
        (r0, z0), (r1, z1) = prof[i], prof[i + 1]
        dr, dz = r1 - r0, z1 - z0
        ln = math.hypot(dr, dz) or 1.0
        nr, nz = dz / ln, -dr / ln
        if flip:
            nr, nz = -nr, -nz
        for k in range(n):
            a0, a1 = ang[k], ang[k + 1]
            am = (a0 + a1) / 2
            p = [(x + r0 * math.cos(a0), y + r0 * math.sin(a0), z0), (x + r0 * math.cos(a1), y + r0 * math.sin(a1), z0),
                 (x + r1 * math.cos(a1), y + r1 * math.sin(a1), z1), (x + r1 * math.cos(a0), y + r1 * math.sin(a0), z1)]
            mb.quad(*p, (nr * math.cos(am), nr * math.sin(am), nz), cols[i])


def _disc(mb, x, y, r0, r1, z, n, col):
    for k in range(n):
        a0, a1 = 2 * math.pi * k / n, 2 * math.pi * (k + 1) / n
        p = [(x + r0 * math.cos(a0), y + r0 * math.sin(a0), z), (x + r1 * math.cos(a0), y + r1 * math.sin(a0), z),
             (x + r1 * math.cos(a1), y + r1 * math.sin(a1), z), (x + r0 * math.cos(a1), y + r0 * math.sin(a1), z)]
        if r0 <= 1e-6:
            mb.idx += [mb.vert(p[0], (0, 0, 1), col), mb.vert(p[1], (0, 0, 1), col), mb.vert(p[2], (0, 0, 1), col)]
        else:
            mb.quad(*p, (0, 0, 1), col)


def _ribbon(mb, pts, w0, w1, side, up_a, down_a):
    """放物線の水の筋: 縦と横の 2 枚の帯を十字に重ねる。pts = [(x, y, z), ...]、幅 w0 → w1"""
    P = np.asarray(pts, float)
    n = len(P)
    side = np.asarray(side, float)
    zmax = int(np.argmax(P[:, 2]))
    for axis in (side, None):
        prev = None
        for i in range(n):
            d = P[min(i + 1, n - 1)] - P[max(i - 1, 0)]
            d /= np.linalg.norm(d) + 1e-9
            a = axis if axis is not None else np.cross(d, side)
            w = (w0 + (w1 - w0) * i / (n - 1)) / 2
            cur = (P[i] - a * w, P[i] + a * w)
            if prev is not None:
                alpha = up_a if i <= zmax else down_a
                nrm = np.cross(d, a)
                if nrm[2] < 0:
                    nrm = -nrm
                mb.quad(tuple(prev[0]), tuple(prev[1]), tuple(cur[1]), tuple(cur[0]), tuple(nrm), (226, 238, 248, alpha))
            prev = cur


def fountain(mb, water, x, y, r=4.0, seed=0):
    """噴水: 笠石のある石の水盤・水面、中央の台と上の水盤（あふれて落ちる水の幕）、中央の高い噴き上げ、
    まわりから内側へ弧を描く水の筋、落ちた所の泡。水しぶきは頂点色の α（254 吹き上げ・252 落ちる水・250 泡）で印を付け、
    ビューアが流れを動かして描く"""
    rng = np.random.default_rng(seed & 0xFFFFFFFF)
    n = 32 if r >= 5 else 24
    wl = 0.38                                        # 水面の高さ
    rin = r - 0.46
    _lathe(mb, x, y, [(r, 0.0), (r, 0.44), (r + 0.05, 0.44), (r + 0.05, 0.57), (rin, 0.57), (rin, 0.46), (rin + 0.05, 0.46), (rin + 0.05, 0.2)],
           n, [F_STONE, F_DARK, F_COPING, F_COPING, F_COPING, F_DARK, F_STONE])
    _disc(water, x, y, 0.0, rin + 0.05, wl, n, F_WATER)
    big = r >= 3.2
    top_z = wl
    R2 = 0.0
    if big:
        # 中央の台と、上の水盤
        rp = max(0.32, r * 0.085)
        R2 = min(max(r * 0.3, 1.0), 3.2)
        zb = 1.05 + min(r * 0.06, 0.6)
        m = 16
        _lathe(mb, x, y, [(rp * 1.5, 0.2), (rp * 1.5, wl + 0.12), (rp, wl + 0.2), (rp, zb - 0.25), (R2 * 0.55, zb - 0.1), (R2, zb + 0.16),
                           (R2 + 0.03, zb + 0.16), (R2 + 0.03, zb + 0.27), (R2 - 0.12, zb + 0.27), (R2 - 0.14, zb + 0.14)],
               m, [F_STONE, F_COPING, F_STONE, F_STONE, F_STONE, F_DARK, F_COPING, F_COPING, F_STONE])
        top_z = zb + 0.22
        _disc(water, x, y, 0.0, R2 - 0.12, top_z, m, F_WATER)
        # あふれて落ちる水の幕と、落ちた所の泡
        _lathe(water, x, y, [(R2 + 0.045, zb + 0.27), (R2 + 0.07, zb + 0.1), (R2 + 0.1, wl)], m, [(226, 238, 248, SPRAY_DOWN)] * 2, flip=True)
        _disc(water, x, y, R2 - 0.1, R2 + 0.5, wl + 0.012, m, (232, 242, 250, FOAM))
    # 中央の噴き上げ: 細い柱が上がり、てっぺんから傘のように広がって落ちる
    hj = min(1.6 + r * 0.55, 8.0) if big else min(1.2 + r * 0.5, 3.0)
    zt = top_z + hj
    _path(water, [(x, y, top_z, 0.06), (x, y, top_z + hj * 0.6, 0.075), (x, y, zt, 0.1)], (226, 238, 248), 6, (1.0, 1.0))
    v0 = len(water.pos) - 18
    for i in range(v0, len(water.pos)):
        water.col[i][3] = SPRAY_UP
    sp = min(0.27 * hj, (R2 - 0.2) if big else (rin * 0.45))
    um = [(sp * t, zt + 0.06 - hj * 0.96 * t * t) for t in (0.0, 0.28, 0.55, 0.8, 1.0)]
    _lathe(water, x, y, um, 10, [(226, 238, 248, SPRAY_DOWN)] * 4, flip=True)
    _disc(water, x, y, max(sp - 0.35, 0.0), sp + 0.3, top_z + 0.012, 10, (232, 242, 250, FOAM))
    # まわりの噴き口から内側へ弧を描く水
    if r >= 2.4:
        m = int(min(max(round(r * 2.4), 6), 24))
        rn = rin * 0.84
        rl = (R2 + 0.45) if big else rin * 0.3
        hm = min(0.8 + r * 0.2, 3.0)
        ph = rng.uniform(0, 6.283)
        for k in range(m):
            a = ph + 2 * math.pi * k / m
            ca, sa = math.cos(a), math.sin(a)
            pts = []
            for i in range(7):
                t = i / 6
                rr = rn + (rl - rn) * t
                pts.append((x + rr * ca, y + rr * sa, wl + 0.05 + 4 * hm * t * (1 - t)))
            _ribbon(water, pts, 0.05, 0.17, (-sa, ca, 0.0), SPRAY_UP, SPRAY_DOWN)
            fx_, fy_ = x + rl * ca, y + rl * sa
            _disc(water, fx_, fy_, 0.0, 0.3, wl + 0.014, 6, (232, 242, 250, FOAM))
            # 噴き口（小さな金具）
            _path(mb, [(x + rn * ca, y + rn * sa, 0.25, 0.045), (x + (rn - 0.05) * ca, y + (rn - 0.05) * sa, wl + 0.06, 0.03)],
                  (70, 72, 74), 4, (1.0, 1.0))
