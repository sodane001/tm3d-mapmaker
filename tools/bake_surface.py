"""地図ファイル（.tm3d）に、頂点ごとの材質と焼き込んだ光（SURF チャンク, 仕様 v1.2）を書き足す。

    python tools/bake_surface.py maps/hiroshima_peace_park.tm3d
    python tools/bake_surface.py maps/sapporo_station.tm3d --region regions/sapporo_station_surface.json --out 出力.tm3d

材質（頂点ごとに 4 つの値）:
    粗さ / 垂直に見たときの反射率 f0 / 金属らしさ / 雨水のたまりやすさ
    レイヤ・頂点色・地面の材質番号から決め、地域定義の "surface" で建物やメッシュごとに上書きできる。
光（頂点ごとに 4 つの値）:
    まわりの面から届く照り返しの色（RGB）/ 空の見える割合
    GPU で、空の全方向（上半分 48 方向・下半分 16 方向）から地図を正射影で描き、
    各頂点からその方向が空いているか、ふさがっていれば何色の面にふさがれているかを数える。
    --samples N は高精度の計算。各頂点から N 本ずつ光線をたどり、一番先に当たった面からの
    照り返しを求める（CPU / 追加の依存 embreex 4.4）。--cache でメッシュ単位で再開できる。

通常は SURF と META の "lighting" だけを更新する。--water で水の流れの画像も入れられる。
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import sys
import time

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tm3d import TM3DFile, Surface  # noqa: E402

Image.MAX_IMAGE_PIXELS = None

# ---------------------------------------------------------------- 材質
# (粗さ, f0, 金属, 雨水)  … どれも 0〜1
M_ASPHALT = (0.78, 0.04, 0.0, 1.0)
M_PAVING = (0.70, 0.04, 0.0, 0.8)
M_CURB = (0.62, 0.04, 0.0, 0.35)
M_GRASS = (0.95, 0.02, 0.0, 0.15)
M_PATH = (0.85, 0.03, 0.0, 0.6)
M_SOIL = (0.95, 0.02, 0.0, 0.5)
M_GRAVEL = (0.95, 0.03, 0.0, 0.15)
M_CONCRETE = (0.62, 0.04, 0.0, 0.8)
M_WATER = (0.04, 0.02, 0.0, 0.0)
M_COURT = (0.50, 0.04, 0.0, 0.7)
M_PAINT = (0.55, 0.05, 0.0, 0.7)        # 路面の白線・横断歩道
# 地面の材質の番号（仕様 3.2）→ 材質
GROUND = {1: M_ASPHALT, 2: M_PAVING, 3: M_CURB, 4: M_GRASS, 5: M_PATH, 6: M_PATH, 7: M_PAVING, 8: M_ASPHALT,
          9: M_SOIL, 10: M_GRAVEL, 11: M_CONCRETE, 12: M_GRAVEL, 13: (0.95, 0.02, 0.0, 0.1), 14: M_SOIL,
          15: M_WATER, 16: M_COURT, 17: M_PAVING}


def materials(mesh, style: dict) -> np.ndarray:
    """メッシュの頂点ごとの材質 (N,4) float32"""
    n = len(mesh.positions)
    out = np.empty((n, 4), np.float32)
    col = mesh.colors.astype(np.float32) / 255 if mesh.colors is not None else np.full((n, 4), [0.7, 0.7, 0.7, 1.0], np.float32)
    rgb, a = col[:, :3], mesh.colors[:, 3] if mesh.colors is not None else np.full(n, 255, np.uint8)
    lum = rgb @ np.array([0.3, 0.55, 0.15], np.float32)
    sat = rgb.max(1) - rgb.min(1)
    ny = mesh.normals[:, 2] if mesh.normals is not None else np.ones(n, np.float32)
    L = mesh.layer
    if L == 12 and style.get("ground"):
        out[:] = M_PAVING
        for k, m in GROUND.items():
            out[a == k] = m
    elif L in (2, 12):
        out[:] = M_ASPHALT
    elif L in (3, 8):
        out[:] = M_PAINT
    elif L == 7:
        out[:] = (0.9, 0.03, 0.0, 0.5)
    elif L == 4:
        out[:] = M_WATER
        out[a < 255] = (0.3, 0.02, 0.0, 0.0)      # 噴き上がる水・泡（仕様 3.4）
    elif L == 5:
        out[:] = (0.62, 0.03, 0.0, 0.0)           # 葉: つやが少しある
        trunk = (rgb[:, 0] > rgb[:, 1]) & (lum < 0.45) | (a == 255)
        out[trunk] = (0.9, 0.03, 0.0, 0.0)
    elif L == 9:
        out[:] = (0.22, 0.05, 0.0, 0.0)           # 車体の塗装（クリア塗装のつや）
        out[lum < 0.16] = (0.06, 0.07, 0.0, 0.0)   # 窓ガラス・黒い部品
        out[(lum < 0.16) & (sat < 0.02) & (ny > 0.5)] = (0.06, 0.07, 0.0, 0.0)
    elif L == 11:
        out[:] = (0.38, 0.30, 0.55, 0.0)          # 塗装した金属の柱
        out[a == 254] = (0.15, 0.06, 0.0, 0.0)     # 灯（カバー）
    elif L == 10:
        out[:] = (0.32, 0.05, 0.0, 0.0)           # 看板（アクリル板）
    elif L == 6:
        out[:] = (0.7, 0.04, 0.0, 0.3)            # 高架・水盤・ベンチ
        out[ny > 0.7, 3] = 0.6
    elif L == 1:
        if mesh.texture:                          # 写真の壁（ガラスかどうかはビューアが画素ごとに決める）
            out[:] = (0.72, 0.04, 0.0, 0.0)
        else:
            out[:] = (0.80, 0.04, 0.0, 0.0)       # 塗装・タイルの壁
            glassy = (rgb[:, 2] > rgb[:, 0] + 0.04) & (lum < 0.62) & (lum > 0.2)
            out[glassy] = (0.30, 0.06, 0.0, 0.0)   # ガラスのカーテンウォールらしい青い壁
        flat = ny > 0.85
        out[flat] = (0.62, 0.04, 0.0, 0.55)        # 陸屋根: 雨がたまる
        slope = (ny > 0.25) & (ny <= 0.85) & (a == 200)
        out[slope] = (0.42, 0.25, 0.45, 0.0)       # 勾配屋根: 金属板・瓦のつや
        out[(ny < -0.5)] = (0.85, 0.04, 0.0, 0.0)  # 軒裏
    else:
        out[:] = (0.7, 0.04, 0.0, 0.0)
    # 雨水は上を向いた面だけにたまる
    out[:, 3] *= np.clip((ny - 0.6) / 0.3, 0.0, 1.0)
    return out


def apply_rules(tm: TM3DFile, mats: list, rules: dict) -> int:
    """地域定義の "surface" で上書きする。
    {"meshes": [{"match": "メッシュ名の一部", "rough": .., "f0": .., "metal": .., "puddle": ..}],
     "features": [{"match": "建物名の一部" または "id": 番号, ...}]}
    "where": "wall" | "roof" で、壁だけ・屋根だけにできる。
    "color": [r, g, b]（と "tol": 許す差, 既定 8）で、頂点色がその色に近い部分だけにできる（ドームの鉄骨・銅像など）。
    複数なら "colors": [[r,g,b], ...]。"alpha" で窓割り番号や無窓部なども絞り込める。
    "feature_exclude_meshes" に挙げたメッシュ名（完全一致）には地物単位の規則を適用しない。
    "puddle" は、上を向いた面にだけ入る（壁にはたまらない）"""
    keys = ("rough", "f0", "metal", "puddle")
    hit = 0

    def put(m, sel, r, mesh):
        nonlocal hit
        ny = mesh.normals[:, 2] if mesh.normals is not None else np.ones(len(m), np.float32)
        if mesh.normals is not None and r.get("where") in ("wall", "roof"):
            sel = sel & ((np.abs(ny) < 0.5) if r["where"] == "wall" else (ny >= 0.5))
        if any(k in r for k in ("color", "colors", "alpha")):
            if mesh.colors is None:
                return
            if "alpha" in r:
                sel = sel & np.isin(mesh.colors[:, 3], r["alpha"])
            if "color" in r or "colors" in r:
                colors = [r["color"]] if "color" in r else r["colors"]
                # 地物が大きなメッシュの一部だけのときは、その頂点に限って比較する。
                rgb = mesh.colors[sel, :3].astype(np.int16)
                match = np.zeros(len(rgb), bool)
                for c in colors:
                    match |= np.abs(rgb - np.asarray(c, np.int16)).max(1) <= int(r.get("tol", 8))
                sel[sel] = match
        for i, k in enumerate(keys):
            if k in r:
                v = float(r[k])
                m[sel, i] = v * np.clip((ny[sel] - 0.6) / 0.3, 0.0, 1.0) if k == "puddle" else v
        hit += int(sel.sum())
    for r in rules.get("meshes", []):
        for mesh, m in zip(tm.meshes, mats):
            if r.get("match", "\0") in mesh.name:
                put(m, np.ones(len(m), bool), r, mesh)
    feats = rules.get("features", [])
    if feats:
        exclude = set(rules.get("feature_exclude_meshes", []))
        names = {f["id"]: (f.get("name") or "") for f in tm.features}
        for r in feats:
            ids = {r["id"]} if "id" in r else {fid for fid, nm in names.items() if nm and r.get("match", "\0") in nm}
            if not ids:
                print(f"  ! 地域定義の surface: 「{r.get('match', r.get('id'))}」に当たる建物がありません")
                continue
            idarr = np.array(sorted(ids), np.uint32)
            for mesh, m in zip(tm.meshes, mats):
                if mesh.features is not None and mesh.name not in exclude:
                    sel = np.isin(mesh.features, idarr)
                    if sel.any():
                        put(m, sel, r, mesh)
    return hit


# ---------------------------------------------------------------- 光（GPU）
OCC_VS = """#version 330 core
in vec3 aPos; in vec4 aCol; in vec2 aUv;
uniform mat4 uLVP;
out vec3 vAlb; out vec2 vUv;
void main() { vAlb = aCol.rgb; vUv = aUv; gl_Position = uLVP * vec4(aPos, 1.0); }"""
OCC_FS = """#version 330 core
in vec3 vAlb; in vec2 vUv;
uniform int uMode; uniform sampler2D uTex; uniform vec3 uConst;
out vec4 o;
void main() {
  vec3 c = uMode == 0 ? vAlb : uMode == 1 ? texture(uTex, vUv).rgb : uConst;
  o = vec4(c, 1.0);
}"""
ACC_VS = """#version 330 core
in vec3 aPos; in vec3 aNor;
uniform mat4 uLVP; uniform vec3 uDir; uniform float uW, uBias, uUp, uTexel;   // uTexel = 影の絵の 1 画素（m）
uniform vec4 uTile;                 // この区画の範囲（x0, y0, x1, y1）… ほかの区画の頂点は数えない
uniform int uBase, uWidth, uHeight;
uniform sampler2D uDepth, uAlb;
out vec4 vA, vB;
void main() {
  int i = uBase + gl_VertexID;
  vec2 px = vec2(float(i % uWidth) + 0.5, float(i / uWidth) + 0.5);
  gl_Position = vec4(px.x / float(uWidth) * 2.0 - 1.0, px.y / float(uHeight) * 2.0 - 1.0, 0.0, 1.0);
  gl_PointSize = 1.0;
  vA = vec4(0.0); vB = vec4(0.0);
  if (aPos.x < uTile.x || aPos.y < uTile.y || aPos.x >= uTile.z || aPos.y >= uTile.w) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); return; }
  vec3 n = length(aNor) > 0.1 ? normalize(aNor) : vec3(0.0, 0.0, 1.0);
  float w = max(dot(n, uDir), 0.0) * uW;
  if (w <= 0.0) return;
  float c = max(dot(n, uDir), 0.05), tn = sqrt(1.0 - c * c) / c;      // 浅い角度ほど、自分の面で自分をふさがないよう離す
  vec4 lp = uLVP * vec4(aPos + n * (0.12 + 1.2 * uTexel) + uDir * (0.10 + uTexel * min(tn, 8.0)), 1.0);
  vec2 uv = lp.xy * 0.5 + 0.5;
  float d = lp.z * 0.5 + 0.5;
  bool open = true;
  vec3 alb = vec3(0.0);
  if (all(greaterThan(uv, vec2(0.0))) && all(lessThan(uv, vec2(1.0)))) {
    float s = textureLod(uDepth, uv, 0.0).r;
    if (d > s + uBias) { open = false; alb = textureLod(uAlb, uv, 0.0).rgb; }
  }
  if (uUp > 0.5) {
    vA = vec4(open ? w : 0.0, w, w, 0.0);
    if (!open) vB = vec4(alb * w, 0.0);
  } else {
    vA = vec4(0.0, 0.0, w, 0.0);
    vB = vec4((open ? vec3(0.25) : alb) * w, 0.0);     // 下向き: 地図の外は、ふつうの地面の明るさとみなす
  }
}"""
ACC_FS = """#version 330 core
in vec4 vA, vB;
layout(location=0) out vec4 o0;
layout(location=1) out vec4 o1;
void main() { o0 = vA; o1 = vB; }"""


def fib_dirs(k, upper=True):
    """半球の上（または下）を、ほぼ等しい立体角に分ける k 方向"""
    out = []
    ga = math.pi * (3 - math.sqrt(5))
    for i in range(k):
        z = 1 - (i + 0.5) / k          # 1 → 0
        r = math.sqrt(max(0.0, 1 - z * z))
        a = i * ga
        out.append((r * math.cos(a), r * math.sin(a), z if upper else -z))
    return np.array(out, np.float64)


def light_matrix(d, box):
    """方向 d（光の来る向き）から、箱 box = (x0,y0,z0,x1,y1,z1) 全体を正射影で写す行列（ENU → クリップ）"""
    d = np.asarray(d, float)
    up = np.array([0, 0, 1.0]) if abs(d[2]) < 0.95 else np.array([0, 1.0, 0])
    zf = d / np.linalg.norm(d)              # 視点の後ろ向き（光の方へ）
    xf = np.cross(up, zf); xf /= np.linalg.norm(xf)
    yf = np.cross(zf, xf)
    x0, y0, z0, x1, y1, z1 = box
    cs = np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)])
    lx, ly, lz = cs @ xf, cs @ yf, cs @ zf
    l, r, b, t = lx.min(), lx.max(), ly.min(), ly.max()
    n, f = -lz.max() - 1.0, -lz.min() + 1.0     # 視点空間の z は -lz
    V = np.eye(4)
    V[0, :3], V[1, :3], V[2, :3] = xf, yf, zf
    P = np.eye(4)
    P[0, 0], P[1, 1], P[2, 2] = 2 / (r - l), 2 / (t - b), -2 / (f - n)
    P[0, 3], P[1, 3], P[2, 3] = -(r + l) / (r - l), -(t + b) / (t - b), -(f + n) / (f - n)
    return P @ V, (f - n), max(r - l, t - b)


def bake_light(tm: TM3DFile, res=8192, tile=1200.0, margin=260.0, n_up=48, n_down=16, log=print):
    import moderngl
    ctx = moderngl.create_standalone_context(require=330)
    occ = ctx.program(vertex_shader=OCC_VS, fragment_shader=OCC_FS)
    acc = ctx.program(vertex_shader=ACC_VS, fragment_shader=ACC_FS)
    # テクスチャ（小さく縮めて、平均の色に近い濃淡だけを使う）
    texs = {}
    for tid in {m.texture for m in tm.meshes if m.texture}:
        fmt, data = tm.textures[tid]
        im = Image.open(io.BytesIO(data)).convert("RGB")
        im.thumbnail((1024, 1024))
        t = ctx.texture(im.size, 3, im.tobytes())
        t.build_mipmaps()
        texs[tid] = t
    meshes, total = [], 0
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for m in tm.meshes:
        n = len(m.positions)
        if n == 0 or len(m.indices) == 0:
            meshes.append(None)
            continue
        pos = np.ascontiguousarray(m.positions, "f4")
        nor = np.ascontiguousarray(m.normals if m.normals is not None else np.tile([0, 0, 1.0], (n, 1)), "f4")
        col = np.ascontiguousarray(m.colors if m.colors is not None else np.full((n, 4), 160, np.uint8), "u1")
        uv = np.ascontiguousarray(m.uvs if m.uvs is not None else np.zeros((n, 2)), "f4")
        bp, bn, bc, bu = (ctx.buffer(a.tobytes()) for a in (pos, nor, col, uv))
        ib = ctx.buffer(np.ascontiguousarray(m.indices, "u4").tobytes())
        ovao = ctx.vertex_array(occ, [(bp, "3f", "aPos"), (bc, "4f1", "aCol"), (bu, "2f", "aUv")], index_buffer=ib, index_element_size=4)
        avao = ctx.vertex_array(acc, [(bp, "3f", "aPos"), (bn, "3f", "aNor")])
        mode = 0 if m.colors is not None and not (m.layer in (1, 7) and m.texture) else (1 if m.texture in texs else 2)
        meshes.append({"o": ovao, "a": avao, "n": n, "base": total, "mode": mode, "tex": texs.get(m.texture),
                       "bufs": (bp, bn, bc, bu, ib), "mn": pos.min(0), "mx": pos.max(0), "layer": m.layer})
        total += n
        if m.layer != 7:
            lo, hi = np.minimum(lo, pos.min(0)), np.maximum(hi, pos.max(0))
    W = 8192
    H = (total + W - 1) // W
    log(f"  頂点 {total:,}・方向 {n_up}+{n_down}・影の絵 {res}²")
    t0 = ctx.texture((W, H), 4, dtype="f4")
    t1 = ctx.texture((W, H), 4, dtype="f4")
    afb = ctx.framebuffer([t0, t1])
    afb.clear(0, 0, 0, 0)
    dep = ctx.depth_texture((res, res))
    dep.compare_func = ""
    dep.filter = (moderngl.NEAREST, moderngl.NEAREST)
    alb = ctx.texture((res, res), 4)
    alb.filter = (moderngl.NEAREST, moderngl.NEAREST)
    ofb = ctx.framebuffer([alb], dep)
    dirs = [(d, True) for d in fib_dirs(n_up, True)] + [(d, False) for d in fib_dirs(n_down, False)]
    w_up, w_down = 2 * math.pi / n_up, 2 * math.pi / n_down       # 1 方向あたりの立体角
    # 頂点のある範囲（地形の周辺部も含む）を区画に分ける
    allmn = np.min([d["mn"] for d in meshes if d], 0)
    allmx = np.max([d["mx"] for d in meshes if d], 0)
    zr = (min(lo[2], allmn[2]) - 5, max(hi[2], allmn[2]) + 5)
    xs = np.arange(allmn[0], allmx[0] + tile, tile)
    ys = np.arange(allmn[1], allmx[1] + tile, tile)
    tiles = [(x, y, x + tile, y + tile) for x in xs[:-1] for y in ys[:-1]] or [(allmn[0], allmn[1], allmx[0] + 1, allmx[1] + 1)]
    # 頂点のない区画は飛ばす（地図の外側の地形だけの区画は、粗い 1 区画にまとめる）
    tiles = [t for t in tiles if any(d and d["mn"][0] < t[2] and d["mx"][0] >= t[0] and d["mn"][1] < t[3] and d["mx"][1] >= t[1] for d in meshes)]
    ctx.enable(moderngl.DEPTH_TEST)
    tstart = time.time()
    for ti, (x0, y0, x1, y1) in enumerate(tiles):
        box = (x0 - margin, y0 - margin, zr[0], x1 + margin, y1 + margin, zr[1])
        for d, up in dirs:
            LVP, depth_range, extent = light_matrix(d, box)
            # 区画に近いメッシュだけを、ふさぐ物として描く
            ofb.use()
            ofb.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
            ctx.enable(moderngl.DEPTH_TEST)
            ctx.disable(moderngl.BLEND)
            occ["uLVP"].write(LVP.T.astype("f4").tobytes())
            for m in meshes:
                if not m or m["mn"][0] > box[3] + 600 or m["mx"][0] < box[0] - 600 or m["mn"][1] > box[4] + 600 or m["mx"][1] < box[1] - 600:
                    continue
                occ["uMode"].value = m["mode"]
                if m["mode"] == 1:
                    m["tex"].use(0)
                    occ["uTex"].value = 0
                occ["uConst"].value = (0.55, 0.55, 0.55)
                m["o"].render(moderngl.TRIANGLES)
            # 各頂点から、この方向が空いているかを数える
            afb.use()
            ctx.disable(moderngl.DEPTH_TEST)
            ctx.enable(moderngl.BLEND)
            ctx.blend_func = (moderngl.ONE, moderngl.ONE)
            dep.use(0)
            alb.use(1)
            acc["uDepth"].value, acc["uAlb"].value = 0, 1
            acc["uLVP"].write(LVP.T.astype("f4").tobytes())
            acc["uDir"].value = tuple(map(float, d))
            acc["uW"].value = w_up if up else w_down
            acc["uUp"].value = 1.0 if up else 0.0
            acc["uBias"].value = float(0.25 / depth_range)
            acc["uTexel"].value = float(extent / res)
            acc["uTile"].value = (float(x0), float(y0), float(x1), float(y1))
            acc["uWidth"].value, acc["uHeight"].value = W, H
            for m in meshes:
                if not m or m["mn"][0] >= x1 or m["mx"][0] < x0 or m["mn"][1] >= y1 or m["mx"][1] < y0:
                    continue
                acc["uBase"].value = m["base"]
                m["a"].render(moderngl.POINTS, vertices=m["n"])
        ctx.finish()
        el = time.time() - tstart
        log(f"  区画 {ti + 1}/{len(tiles)}  {el:.0f} 秒（残り 約 {el / (ti + 1) * (len(tiles) - ti - 1):.0f} 秒）")
    a = np.frombuffer(t0.read(), "f4").reshape(H * W, 4)[:total]
    b = np.frombuffer(t1.read(), "f4").reshape(H * W, 4)[:total]
    sky = np.where(a[:, 1] > 1e-6, a[:, 0] / np.maximum(a[:, 1], 1e-6), 0.0)
    bounce = b[:, :3] / np.maximum(a[:, 2:3], 1e-6)
    light = np.empty((total, 4), np.uint8)
    light[:, :3] = np.clip(bounce * 255 + 0.5, 0, 255).astype(np.uint8)
    light[:, 3] = np.clip(sky * 255 + 0.5, 0, 255).astype(np.uint8)
    out = [light[m["base"]:m["base"] + m["n"]] if m else None for m in meshes]
    ctx.release()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("map")
    ap.add_argument("--out", help="書き出し先（省略すると元のファイルを置き換える）")
    ap.add_argument("--region", help="地域定義（\"surface\" で材質を上書き）")
    ap.add_argument("--water", help="川の流れと岸からの距離も作り直す（水の向きを指定した地域定義 JSON）")
    ap.add_argument("--res", type=int, default=8192, help="影の絵の 1 辺（画素）")
    ap.add_argument("--tile", type=float, default=1200.0, help="区画の 1 辺（m）")
    ap.add_argument("--up", type=int, default=48, help="空の方向の数")
    ap.add_argument("--down", type=int, default=16, help="地面側の方向の数")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--no-light", action="store_true", help="材質だけを書く（光を焼き込まない）")
    group.add_argument("--reuse-light", action="store_true", help="今の光を残して材質を更新する")
    group.add_argument("--samples", type=int, help="光線追跡の方向数（CPU、16〜65536）")
    ap.add_argument("--workers", type=int, default=6, help="光線追跡の並列数")
    ap.add_argument("--cache", help="光線追跡の中間結果を保存・再利用するフォルダー")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    t0 = time.time()
    print(f"読み込み: {args.map}")
    tm = TM3DFile.load(args.map)
    if args.water:
        import ground
        with open(args.water, encoding="utf-8") as f:
            region = json.load(f)
        if not np.allclose(tm.origin[:2], region["origin"][:2], atol=1e-6, rtol=0):
            ap.error("地図と --water の地域定義の原点が一致しません")
        print("川の流れ:", ground.add_flow(tm, region))
    style = tm.meta.get("style") or {}
    mats = [materials(m, style) for m in tm.meshes]
    rules = {}
    if args.region:
        with open(args.region, encoding="utf-8") as f:
            js = json.load(f)
            rules = js.get("surface") or ({} if "name" in js else js)    # 地域定義の "surface"、または材質だけのファイル
        if rules:
            print(f"  地域定義の材質で {apply_rules(tm, mats, rules):,} 頂点を上書き")
    lights = [None] * len(tm.meshes)
    if args.reuse_light:
        old = {sf.mesh: sf.light for sf in tm.surfaces}
        lights = [old.get(i) for i in range(len(tm.meshes))]
        if any(len(m.positions) and (v is None or len(v) != len(m.positions)) for m, v in zip(tm.meshes, lights)):
            ap.error("--reuse-light には全メッシュの頂点に対応する焼き込み済みの光が必要です")
    elif args.samples is not None:
        from bake_indirect import bake
        print("光を焼き込み中（CPU / 光線追跡）…")
        lights = bake(tm, args.samples, args.workers, args.cache)
        tm.meta["lighting"] = {"baked": time.strftime("%Y-%m-%d"), "method": "hemisphere",
                               "samples": args.samples, "passes": 2}
    elif not args.no_light:
        print("光を焼き込み中（GPU）…")
        lights = bake_light(tm, args.res, args.tile, n_up=args.up, n_down=args.down)
    tm.surfaces = []
    for i, (m, mt, lt) in enumerate(zip(tm.meshes, mats, lights)):
        if len(m.positions) == 0:
            continue
        tm.surfaces.append(Surface(i, np.clip(mt * 255 + 0.5, 0, 255).astype(np.uint8), lt))
    if not args.reuse_light and args.samples is None:
        tm.meta["lighting"] = {"baked": time.strftime("%Y-%m-%d"), "dirs": [args.up, args.down] if not args.no_light else [0, 0],
                               "res": args.res, "tile": args.tile}
    out = args.out or args.map
    tmp = out + ".tmp"
    tm.save(tmp)
    os.replace(tmp, out)
    print(f"書き出し: {out}（{os.path.getsize(out) / 1e6:.1f} MB, {time.time() - t0:.0f} 秒）")


if __name__ == "__main__":
    main()
