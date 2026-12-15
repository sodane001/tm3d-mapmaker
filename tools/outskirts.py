"""地図の外側（周辺）の建物を、軽い立体モデルで作る。

PLATEAU LOD1（箱の形）から輪郭と高さを取り出し、壁と屋根だけの形に作り直す。
遠くから眺める範囲なので、パラペット・屋上の設備・ベランダ・屋根の裏は作らない。
戸建ては切妻・寄棟・片流れの屋根にする（どの屋根かは推定）。
建物は周辺の地形（粗い標高格子）の上に置く。
"""
import math

import numpy as np

import buildings as B
import plateau


def _attrs(bt, i):
    """(夜の分類, 高さ m or None)。plateau.info より軽い読み方"""
    try:
        at = plateau.info(bt, i)
        h = at.get("height")
        try:
            h = float(h) if h is not None else None
        except (TypeError, ValueError):
            h = None
        return int(at.get("light") or 0), h
    except Exception:                                         # noqa: BLE001
        return 0, None


def _one(s, rings, zb, zt, cls, fid, seed, stats):
    H = zt - zb
    A = abs(B._area(rings[0])) - sum(abs(B._area(h)) for h in rings[1:])
    c, u, v, a, b = B._obb(rings[0])
    fill = A / max(4 * a * b, 1e-6)
    house = cls in (0, 4) and H <= 10.5 and A <= 260 and len(rings) == 1
    shed_like = cls in (0, 8) and H <= 5.0 and A <= 40
    if house or shed_like:
        pal = B.WALLS_HOUSE
    elif cls == 4:
        pal = B.WALLS_APART
    elif cls in (1, 3):
        pal = B.WALLS_OFFICE
    elif cls in (2, 7, 9):
        pal = B.WALLS_SHOP
    elif cls in (5, 6):
        pal = B.WALLS_PUBLIC
    else:
        pal = B.WALLS_PLAIN if cls == 8 else B.WALLS_APART
    wall = B._shade(B._pick(pal, B._h(seed, 1)), 0.94 + 0.12 * B._h(seed, 2))
    kind = None
    if H >= 2.6 and b >= 1.3 and fill >= 0.72 and len(rings) == 1:
        t = B._h(seed, 3)
        if shed_like:
            kind = "shed" if t < 0.7 else None
        elif house:
            kind = "gable" if t < 0.42 else "hip" if t < 0.6 else "shed" if t < 0.76 else None
        elif cls == 8 and H <= 13 and A <= 4000 and fill >= 0.85:
            kind = "gable" if t < 0.75 else None
    if kind:
        if cls == 8 and not house and not shed_like:
            tp, roofc, over = 0.12 + 0.1 * B._h(seed, 4), B._pick(B.ROOF_SHED, B._h(seed, 5)), 0.25
        elif kind == "shed":
            tp, roofc, over = 0.1 + 0.14 * B._h(seed, 4), B._pick(B.ROOF_METAL, B._h(seed, 5)), 0.35
        else:
            tp, roofc, over = 0.36 + 0.26 * B._h(seed, 4), B._pick(B.ROOF_METAL, B._h(seed, 5)), 0.45
        rise = (2 * b if kind == "shed" else b) * tp
        if rise > H * 0.45:
            tp *= H * 0.45 / rise
        B._pitched(s, rings, zb, zt, kind, tp, wall, roofc, fid, seed, over, lite=True)
        stats[kind] = stats.get(kind, 0) + 1
        return
    for r in rings:
        B._walls(s, r, zb, zt, wall, 255, fid)
    roofc = B._pick(B.ROOF_METAL if (house and B._h(seed, 6) < 0.6) else B.ROOF_FLAT, B._h(seed, 5))
    B._cap(s, rings, zt, roofc, fid)
    if H >= 12 and A >= 150:                                  # 中高層: 屋上の立ち上がりを 1 段だけ
        for r in rings[:1]:
            B._parapet(s, r, zt, 0.7, 0.25, wall, B.COPING, fid)
    stats["flat"] = stats.get("flat", 0) + 1


def build(tiles, proj, zfun, inner_b, outer_b, first_fid, chunk=900000, skirt=0.8):
    """tiles: plateau.fetch_tiles() が返すタイルのイテレータ（1 枚ずつ処理して捨てる）
    zfun(x, y) → 周辺の地形の高さ。inner_b の中（地図の本体）と outer_b の外の建物は作らない。
    → (メッシュの素材 [(P, N, C, F, I)], 地物 [dict], 統計)"""
    ix0, iy0, ix1, iy1 = inner_b
    ox0, oy0, ox1, oy1 = outer_b
    feats, parts, stats = [], [], {}
    s = B.Soup()
    fid = first_fid
    seen = set()

    def flush():
        nonlocal s
        if s.n:
            parts.append(s.arrays())
            s = B.Soup()

    for t in tiles:
        for pr in t["prims"]:
            lat, lon, h = plateau.ecef_to_geodetic(*pr["ecef"].T)
            x = (lon - proj.lon0) * proj.kx
            y = (lat - proj.lat0) * proj.ky
            P = np.stack([x, y, h], 1)
            faces = pr["faces"]
            fb = pr["batch"][faces[:, 0]]
            order = np.argsort(fb, kind="stable")
            faces, fb = faces[order], fb[order]
            starts = np.r_[0, np.nonzero(fb[1:] != fb[:-1])[0] + 1, len(fb)]
            for a, b in zip(starts[:-1], starts[1:]):
                tp = P[faces[a:b]]                              # (T,3,3)
                cx, cy = float(tp[..., 0].mean()), float(tp[..., 1].mean())
                if not (ox0 <= cx <= ox1 and oy0 <= cy <= oy1) or (ix0 <= cx <= ix1 and iy0 <= cy <= iy1):
                    continue
                key = (round(cx, 1), round(cy, 1))               # 区の境で 2 つのタイルセットに入っている建物
                if key in seen:
                    stats["dup"] = stats.get("dup", 0) + 1
                    continue
                seen.add(key)
                fn = np.cross(tp[:, 1] - tp[:, 0], tp[:, 2] - tp[:, 0])
                nz = fn[:, 2] / (np.linalg.norm(fn, axis=1) + 1e-12)
                roof = nz > 0.7
                if not roof.any():
                    continue
                zr = tp[roof][..., 2]
                H = float(np.median(zr) - tp[..., 2].min())
                if H < 1.8 or float(zr.max() - zr.min()) > 0.5:
                    stats["skip"] = stats.get("skip", 0) + 1
                    continue
                rings = B.rings_from_triangles(tp[roof][..., :2])
                if rings is None:
                    hull = B.cv2.convexHull(tp[roof][..., :2].reshape(-1, 2).astype(np.float32)).reshape(-1, 2).astype(float)
                    if len(hull) < 3 or abs(B._area(hull)) < 4:
                        stats["skip"] = stats.get("skip", 0) + 1
                        continue
                    rings = [hull if B._area(hull) > 0 else hull[::-1]]
                    stats["hull"] = stats.get("hull", 0) + 1
                if abs(B._area(rings[0])) < 6:                   # 物置より小さいものは作らない
                    stats["tiny"] = stats.get("tiny", 0) + 1
                    continue
                cls, hb = _attrs(t["batch"], int(fb[a]))
                r0 = rings[0]
                zg = zfun(r0[:, 0], r0[:, 1])
                zb = float(np.min(zg)) - skirt                   # 斜面でも足元が浮かないように、低い側まで壁を下ろす
                zt = float(np.mean(zg)) + H
                seed = fid * 7919 + int(abs(r0[0, 0]) * 10) + int(abs(r0[0, 1]) * 10) * 31
                n0, i0 = s.n, len(s.idx)
                try:
                    _one(s, rings, zb, zt, cls, fid, seed, stats)
                except Exception:                                 # noqa: BLE001
                    stats["error"] = stats.get("error", 0) + 1
                    del s.pos[n0 * 3:], s.nor[n0 * 3:], s.col[n0 * 4:], s.feat[n0:], s.idx[i0:]
                    s.n = n0
                    continue
                feats.append({"id": fid, "kind": "building", "name": "", "height": round(hb if hb else H, 1),
                              "light": cls, "source": "PLATEAU", "outer": 1})
                fid += 1
                if s.n >= chunk:
                    flush()
    flush()
    stats["buildings"] = len(feats)
    stats["faces"] = sum(len(p[4]) for p in parts) // 3
    stats["verts"] = sum(len(p[0]) for p in parts)
    return parts, feats, stats
