"""外壁の写真（PLATEAU のテクスチャ）を読み取って、写真を貼らない建物モデルに作り直す

PLATEAU LOD2 の壁面写真は斜めの航空写真から切り出したもので、近くで見るとぼやける。そこで写真そのものは使わず、
写真から「壁の色・ガラスの色・窓の割合・窓のない壁」を面ごと・建物ごとに読み取り、
形（LOD2 の測量された立体）＋ 頂点色 ＋ 窓割り（ビューアがくっきり描く）のモデルに置き換える。

  conv = Converter()
  conv.add(pos, nor, idx, uv, feat, img)      # タイルごと（img = RGB の配列）
  meshes = conv.finish(features, styles, hook) # features = {fid: 地物}。各地物に "facade"（窓割り 12 個の数）を書き込む

窓割り（12 個の数）= [窓の範囲 x0, x1, y0, y1,  ガラスの色 r, g, b, 縦の桟の数,  マスの幅 m, 階高 m, 指定, 枠の明るさ]
  指定: 1 = 1 階も上と同じ窓  2 = 窓の中ほどに横の桟  4 = ベランダの腰壁
頂点色の α: 255 = その建物の窓割りで窓を描く / 200 = 窓を描かない / 1〜170 = 地図の窓割りの表（styles）の番号
UV: (柱間の番号, 階)。壁の端から端までをちょうど整数個のマスに割るので、窓が壁の端で切れない。
"""
import math

import numpy as np

SOLID = 200
DEF_GLASS = (0.13, 0.17, 0.22)
FLOOR_H = {0: 3.3, 1: 3.8, 2: 4.2, 3: 3.2, 4: 2.95, 5: 3.7, 6: 3.8, 7: 3.6, 8: 3.0, 9: 4.2}
BAY_W = {0: 2.7, 1: 3.2, 2: 3.4, 3: 3.7, 4: 3.3, 5: 3.0, 6: 3.2, 7: 3.4, 8: 5.0, 9: 3.4}


def luma(c):
    c = np.asarray(c, np.float32)
    return c[..., 0] * 0.299 + c[..., 1] * 0.587 + c[..., 2] * 0.114


def vivid(rgb, sat=1.25, gamma=0.75):
    """航空写真は暗く、かすんで写る: 明るさを持ち上げ（ガンマ）、彩度を少し上げる"""
    c = np.asarray(rgb, np.float32)
    m = np.maximum(luma(c), 1.0)[..., None]
    m2 = 255.0 * (m / 255.0) ** gamma
    return np.clip((m + (c - m) * sat) * (m2 / m), 0, 255)


def glass_tint(rgb):
    """写真の窓の色 → 昼のガラスの奥の色（暗め。色味は残す）"""
    c = np.asarray(rgb, np.float32) / 255.0
    l = float(luma(c))
    if l < 1e-3:
        return DEF_GLASS
    c = c / l                                              # 明るさ 1 にそろえた色味
    c = c * 0.6 + np.array(DEF_GLASS) / float(luma(np.array(DEF_GLASS))) * 0.4
    t = min(max(l * 0.72, 0.10), 0.24)
    return tuple(float(v) for v in np.clip(c * t, 0.02, 0.5))


def style_for(cls, H, levels, fwin, wall_rgb, glass_rgb, rnd):
    """建物の用途・高さ・写真の窓の割合 → (窓割り 12 個, ガラス張りかどうか)"""
    fh = FLOOR_H.get(cls, 3.3)
    if levels and 2.5 <= H / max(levels, 1) <= 6.0:
        fh = H / levels
    cw = BAY_W.get(cls, 3.0) * (0.88 + 0.26 * rnd[0])
    frame = 0.62 if rnd[1] < 0.5 else 0.21
    tint = glass_tint(glass_rgb) if glass_rgb is not None else DEF_GLASS
    flags, mul, curtain = 0, 2.0, False
    wl = float(luma(wall_rgb))
    if H < 5.5 and cls != 8:                               # 小さな平屋（売店・出入口の上屋など）: 小さな窓だけ
        fh, cw = max(H, 2.6), 3.0
        rc, mul, flags = (0.22, 0.78, 0.36, 0.74), 2.0, 1
    elif cls == 8:                                         # 駐車場・倉庫: 横長の開口
        rc, mul, flags = (0.0, 1.0, 0.45, 0.92), 0.0, 1
    elif (cls in (4, 0)) and H < 10.5:                     # 戸建て: 腰窓
        fh, cw = 2.75, 3.5 * (0.9 + 0.2 * rnd[0])
        rc = (0.24, 0.76, 0.30, 0.78)
    elif wl < 84 and H > 20 and cls != 4 and wall_rgb[2] >= wall_rgb[0] - 3:   # 写真の壁が暗く青みがある = ガラス張り
        curtain = True
        rc, mul, frame = (0.02, 0.98, 0.06, 0.94), 2.0, 0.42
        tint = glass_tint(wall_rgb)
    elif cls == 4:                                         # 集合住宅: 掃き出し窓とベランダ
        rc = (0.10, 0.66, 0.07, 0.80)
        flags = 4 if rnd[2] < 0.75 else 0
    else:
        f = fwin if fwin > 0.05 else 0.26
        f = min(max(f * 1.15 + 0.08, 0.18), 0.62)
        if cls in (1, 2, 5, 6, 7, 9) and f >= 0.36:         # 横に連なる窓
            hh = min(max(f / 0.94, 0.38), 0.68)
            rc = (0.03, 0.97, 0.27, 0.27 + hh)
            mul = 3.0 if cls in (2, 7, 9) else 2.0
        else:                                              # ぽつ窓
            wx = min(max(math.sqrt(f * 1.3), 0.42), 0.86)
            wy = min(max(f / wx, 0.36), 0.62)
            y0 = 0.24 if cls == 3 else 0.28
            rc = (0.5 - wx / 2, 0.5 + wx / 2, y0, y0 + wy)
            mul = 1.0 if wx < 0.56 else 2.0
    st = [*rc, *tint, mul, cw, fh, float(flags), frame]
    return [round(float(v), 4) for v in st], curtain


class Converter:
    def __init__(self, seed=7):
        self.parts = []
        self.rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------ 読み取り
    def add(self, pos, nor, idx, uv, feat, img):
        """1 つのメッシュ（位置は地図のローカル座標 x 東・y 北・z 上）を面のまとまりに分け、写真の色を読み取る"""
        pos = np.asarray(pos, np.float32)
        T = np.asarray(idx, np.int64).reshape(-1, 3)
        A, B, C = pos[T[:, 0]], pos[T[:, 1]], pos[T[:, 2]]
        gn = np.cross(B - A, C - A).astype(np.float64)
        ar = np.linalg.norm(gn, axis=1) / 2
        ok = ar > 1e-5
        T, A, gn, ar = T[ok], A[ok], gn[ok], ar[ok]
        gn /= (2 * ar)[:, None]
        if nor is not None:
            flip = (gn * nor[T[:, 0]]).sum(1) < 0
            gn[flip] *= -1
        fid = np.asarray(feat)[T[:, 0]].astype(np.int64)
        d = (A * gn).sum(1)
        key = np.c_[fid, np.round(gn / 0.05).astype(np.int64), np.round(d / 0.25).astype(np.int64)]
        _, g = np.unique(key, axis=0, return_inverse=True)
        g = g.reshape(-1)
        G = int(g.max()) + 1 if len(g) else 0
        if not G:
            return
        area = np.bincount(g, ar, G)
        n = np.stack([np.bincount(g, gn[:, k] * ar, G) for k in range(3)], 1)
        n /= np.linalg.norm(n, axis=1)[:, None] + 1e-12
        gfid = np.zeros(G, np.int64)
        gfid[g] = fid
        # 面ごとの範囲: 壁に沿う水平方向 u と高さ z
        hl = np.hypot(n[:, 0], n[:, 1]) + 1e-9
        tg = np.c_[-n[:, 1] / hl, n[:, 0] / hl]
        umin, umax = np.full(G, np.inf), np.full(G, -np.inf)
        zmin, zmax = np.full(G, np.inf), np.full(G, -np.inf)
        for k in range(3):
            p = pos[T[:, k]]
            u = p[:, 0] * tg[g, 0] + p[:, 1] * tg[g, 1]
            np.minimum.at(umin, g, u); np.maximum.at(umax, g, u)
            np.minimum.at(zmin, g, p[:, 2]); np.maximum.at(zmax, g, p[:, 2])
        ctr = (pos[T[:, 0]] + pos[T[:, 1]] + pos[T[:, 2]]).astype(np.float64) / 3
        cen = np.stack([np.bincount(g, ctr[:, k] * ar, G) for k in range(3)], 1) / np.maximum(area, 1e-9)[:, None]
        part = {"pos": pos, "nor": nor, "T": T, "g": g, "feat": np.asarray(feat), "n": n, "fid": gfid, "area": area,
                "tg": tg, "umin": umin, "umax": umax, "zmin": zmin, "zmax": zmax, "cen": cen}
        # 写真の色: 三角形の中に点を打って読む（面積に応じた数）
        st = {k: np.zeros((G, 3), np.float32) for k in ("wall", "glass", "mid")}
        st.update(fwin=np.zeros(G, np.float32), std=np.zeros(G, np.float32), ns=np.zeros(G, np.int64),
                  wl=np.zeros(G, np.float32))
        if uv is not None and img is not None:
            Hh, Ww = img.shape[:2]
            sz = np.array([Ww, Hh], np.float32)
            a, b, c = uv[T[:, 0]] * sz, uv[T[:, 1]] * sz, uv[T[:, 2]] * sz
            apx = np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])) / 2
            ns = np.clip(np.ceil(apx / 3.0), 1, 60).astype(np.int64)
            ti = np.repeat(np.arange(len(T)), ns)
            r1, r2 = self.rng.random(len(ti), np.float32), self.rng.random(len(ti), np.float32)
            s1 = np.sqrt(r1)
            w0, w1, w2 = (1 - s1)[:, None], (s1 * (1 - r2))[:, None], (s1 * r2)[:, None]
            px = a[ti] * w0 + b[ti] * w1 + c[ti] * w2
            x = np.clip(px[:, 0].astype(np.int64), 0, Ww - 1)
            y = np.clip(px[:, 1].astype(np.int64), 0, Hh - 1)
            col = img[y, x].astype(np.float32)
            lum = luma(col)
            gs = g[ti]
            order = np.lexsort((lum, gs))
            gs, col, lum = gs[order], col[order], lum[order]
            cnt = np.bincount(gs, minlength=G)
            start = np.r_[0, np.cumsum(cnt)[:-1]]
            cs = np.vstack([np.zeros((1, 3)), np.cumsum(col.astype(np.float64), 0)])
            has = cnt > 0
            m1 = np.maximum(cnt - 1, 0)

            def band(lo, hi):
                i0 = start + np.floor(m1 * lo).astype(np.int64)
                i1 = start + np.floor(m1 * hi).astype(np.int64)
                out = np.zeros((G, 3), np.float32)
                out[has] = ((cs[i1[has] + 1] - cs[i0[has]]) / (i1[has] - i0[has] + 1)[:, None]).astype(np.float32)
                return out
            wall = band(0.5, 0.9)                                  # 壁 = 明るい側（窓は暗い）
            wl = luma(wall)
            thr = wl - np.maximum(30.0, wl * 0.22)
            dark = lum < thr[gs]
            nd = np.bincount(gs[dark], minlength=G)
            glass = np.stack([np.bincount(gs[dark], col[dark, k], G) for k in range(3)], 1)
            glass = (glass / np.maximum(nd, 1)[:, None]).astype(np.float32)
            mean = np.bincount(gs, lum, G) / np.maximum(cnt, 1)
            sq = np.bincount(gs, lum * lum, G) / np.maximum(cnt, 1)
            st.update(wall=wall, glass=glass, mid=band(0.3, 0.7), fwin=(nd / np.maximum(cnt, 1)).astype(np.float32),
                      std=np.sqrt(np.maximum(sq - mean * mean, 0)).astype(np.float32), ns=cnt, wl=wl.astype(np.float32))
        part.update(st)
        self.parts.append(part)

    def points(self, fid):
        """その建物の頂点（N,3）"""
        out = [p["pos"][np.unique(p["T"][p["fid"][p["g"]] == fid])] for p in self.parts if (p["fid"] == fid).any()]
        return np.concatenate(out) if out else np.zeros((0, 3), np.float32)

    def summary(self):
        """建物ごとの {fid: (中心 x, y, 最高点 z, 底面積の目安)}（ランドマークを場所で探すため）"""
        acc = {}
        for p in self.parts:
            for gi in np.nonzero(p["fid"] > 0)[0]:
                a = acc.setdefault(int(p["fid"][gi]), [0.0, 0.0, 0.0, -1e9, 0.0])
                w = p["area"][gi]
                a[0] += p["cen"][gi, 0] * w; a[1] += p["cen"][gi, 1] * w; a[2] += w
                a[3] = max(a[3], float(p["zmax"][gi]))
                if p["n"][gi, 2] > 0.7:
                    a[4] += w
        return {f: (a[0] / a[2], a[1] / a[2], a[3], a[4]) for f, a in acc.items() if a[2] > 0}

    # ------------------------------------------------------------------ 作り直し
    def finish(self, features, hook=None, styles=None):
        """→ [(pos, idx, nor, col, uv, feat)]（メッシュごと）, 統計。features[fid]["facade"] に窓割りを書く。
        hook(fid, info) → None または {"style": 表の番号 | 0 = 窓なし, "color": (r,g,b), "fid": 置き換える ID, "drop": 面を捨てる}
          info = {"c": 面の中心 (x,y,z), "n": 法線, "z0", "z1", "len": 壁の長さ, "area", "kind": "wall" | "roof" | "under",
                  "color": 写真から決めた色, "win": 写真から決めた窓の有無}
        styles = 地図の窓割りの表（番号 1 から。hook が返す番号のマスの大きさを知るため）"""
        parts = self.parts
        # --- 建物ごとの集計
        acc = {}
        for pi, p in enumerate(parts):
            wallish = np.abs(p["n"][:, 2]) < 0.35
            for gi in np.nonzero(p["fid"] > 0)[0]:
                a = acc.setdefault(int(p["fid"][gi]), {"z0": np.inf, "z1": -np.inf, "w": []})
                a["z0"] = min(a["z0"], p["zmin"][gi]); a["z1"] = max(a["z1"], p["zmax"][gi])
                if wallish[gi] and p["ns"][gi] >= 24 and p["std"][gi] >= 1.5 and p["area"][gi] >= 8:
                    a["w"].append((pi, gi))
        info, stats = {}, {"curtain": 0, "blank": 0, "walls": 0, "bld": 0}
        for fid, a in acc.items():
            f = features.get(fid) or {}
            cls = int(f.get("light") or 0)
            H = float(a["z1"] - a["z0"])
            wall, glass, fwin, share = np.array([168, 166, 160], np.float32), None, 0.0, 1.0
            if a["w"]:
                ar = np.array([parts[pi]["area"][gi] for pi, gi in a["w"]])
                wl = np.array([parts[pi]["wl"][gi] for pi, gi in a["w"]])
                wc = np.array([parts[pi]["wall"][gi] for pi, gi in a["w"]])
                fw = np.array([parts[pi]["fwin"][gi] for pi, gi in a["w"]])
                gc = np.array([parts[pi]["glass"][gi] for pi, gi in a["w"]])
                o = np.argsort(wl)
                med = wl[o][np.searchsorted(np.cumsum(ar[o]), ar.sum() * 0.5)]     # 面積で重みを付けた中央値
                k = wl >= med - 1e-3                                                  # 日陰の面は色の基準にしない
                wall = (wc[k] * ar[k, None]).sum(0) / ar[k].sum()
                kw = fw > 0.035
                if kw.any():
                    fwin = float((fw[kw] * ar[kw]).sum() / ar[kw].sum())
                    glass = (gc[kw] * (ar[kw] * fw[kw])[:, None]).sum(0) / (ar[kw] * fw[kw]).sum()
                share = float(ar[kw].sum() / ar.sum())
            h = (fid * 0.6180339) % 1.0
            rnd = ((h * 7.13) % 1.0, (h * 3.1) % 1.0, (h * 5.3) % 1.0)
            lv = f.get("levels")
            try:
                lv = int(lv) if lv else 0
            except (TypeError, ValueError):
                lv = 0
            st, curtain = style_for(cls, H, lv, fwin, wall, glass, rnd)
            wall = vivid(wall)
            if curtain:
                wall = np.clip(wall * 1.25 + 14, 0, 255)       # 方立・スパンドレル（ガラスより少し明るい）
                stats["curtain"] += 1
            if fid in features:
                features[fid]["facade"] = st
            info[fid] = {"z0": float(a["z0"]), "H": H, "wall": wall, "wl": float(luma(wall)), "st": st,
                         "curtain": curtain, "share": share, "cls": cls}
            stats["bld"] += 1
        # --- 面ごとの色・窓の有無・UV を決めて、頂点を作り直す
        out = []
        for p in parts:
            G = len(p["fid"])
            n, T, g, pos = p["n"], p["T"], p["g"], p["pos"]
            col = np.zeros((G, 4), np.float32)
            cw, fh, zb = np.ones(G), np.ones(G), np.zeros(G)
            newfid = p["fid"].copy()
            keepg = np.ones(G, bool)
            L = p["umax"] - p["umin"]
            Hg = p["zmax"] - p["zmin"]
            for gi in range(G):
                fid = int(p["fid"][gi])
                bi = info.get(fid)
                if bi is None:
                    col[gi] = (150, 150, 148, SOLID)
                    continue
                nz = n[gi, 2]
                reliable = p["ns"][gi] >= 24 and p["std"][gi] >= 1.5 and p["area"][gi] >= 8
                st = bi["st"]
                cw[gi], fh[gi], zb[gi] = st[8], st[9], bi["z0"]
                kind = "wall" if abs(nz) < 0.35 else ("roof" if nz > 0 else "under")
                if kind == "wall":
                    c = bi["wall"]
                    if reliable:
                        own = vivid(p["wall"][gi])
                        if bi["curtain"]:
                            win = p["wl"][gi] < bi["wl"] / 1.25 + 45        # 明るい面 = ガラスではない壁
                            if not win:
                                c = own
                        elif float(luma(own)) < 0.62 * bi["wl"]:
                            # 建物の壁の色よりずっと暗い面 = 写真では日陰でつぶれている。色も窓の有無も建物全体に合わせる
                            win = bi["share"] >= 0.45
                        else:
                            win = p["fwin"][gi] >= 0.035
                            dc = own - c
                            chroma = float(np.abs(dc - dc.mean()).max())      # 色味の違い（明るさの差は除く）
                            if chroma > 14 or luma(own) > bi["wl"] * 1.12:
                                c = own
                            else:                                             # 同じ色の壁: 日陰の暗さは写し取らない
                                c = c * min(max(float(luma(own)) / max(bi["wl"], 1.0), 0.9), 1.0)
                    else:
                        win = bi["share"] >= 0.45
                    if L[gi] < 1.7 or Hg[gi] < 2.2:
                        win = False
                    stats["walls"] += 1
                    stats["blank"] += 0 if win else 1
                    col[gi] = (*c, 255 if win else SOLID)
                elif kind == "roof":
                    c = vivid(p["mid"][gi], 1.12, 0.85) if (p["ns"][gi] >= 6 and p["std"][gi] >= 0.8) else np.array([150, 150, 148])
                    col[gi] = (*c, SOLID)
                else:
                    col[gi] = (*(bi["wall"] * 0.82), SOLID)
                if hook is not None:
                    ctr_u = (p["umin"][gi] + p["umax"][gi]) / 2
                    r = hook(fid, {"kind": kind, "n": n[gi], "z0": float(p["zmin"][gi]), "z1": float(p["zmax"][gi]),
                                   "len": float(L[gi]), "area": float(p["area"][gi]), "c": p["cen"][gi],
                                   "color": col[gi, :3].copy(), "win": col[gi, 3] != SOLID})
                    if r:
                        if r.get("drop"):
                            keepg[gi] = False
                            continue
                        if r.get("color") is not None:
                            col[gi, :3] = r["color"]
                        if "style" in r and r["style"] is not None:
                            s = int(r["style"])
                            col[gi, 3] = s if s > 0 else SOLID
                            if s > 0 and styles:
                                cw[gi], fh[gi] = styles[s - 1][8], styles[s - 1][9]
                            if L[gi] < 1.2 or Hg[gi] < 1.5:
                                col[gi, 3] = SOLID
                        if r.get("fid"):
                            newfid[gi] = int(r["fid"])
                        if r.get("z0") is not None:
                            zb[gi] = r["z0"]
            # 頂点を（面のまとまり, 元の頂点）ごとに作り直す
            if not keepg.all():
                kt = keepg[g]
                T, g = T[kt], g[kt]
                if not len(T):
                    continue
            keyv = g[:, None] * (len(pos) + 1) + T
            uq, inv = np.unique(keyv.reshape(-1), return_inverse=True)
            vg, vi = uq // (len(pos) + 1), uq % (len(pos) + 1)
            P2 = pos[vi]
            u = P2[:, 0] * p["tg"][vg, 0] + P2[:, 1] * p["tg"][vg, 1]
            Lg = np.maximum(L[vg], 1e-3)
            nb = np.maximum(np.round(Lg / cw[vg]), 1)
            uv2 = np.c_[(u - p["umin"][vg]) / Lg * nb, (P2[:, 2] - zb[vg]) / fh[vg]].astype(np.float32)
            N2 = p["nor"][vi] if p["nor"] is not None else n[vg].astype(np.float32)
            out.append((P2.astype(np.float32), inv.astype(np.uint32), np.asarray(N2, np.float32),
                        np.clip(col[vg], 0, 255).astype(np.uint8), uv2, newfid[vg].astype(np.uint32)))
        self.parts = []
        return out, stats
