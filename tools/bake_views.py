"""地図ファイル（.tm3d）に、地図の範囲を真上から見た画像（VIEW チャンク, 仕様 v1.3）を書き足す。

    python tools/bake_views.py maps/hiroshima_peace_park.tm3d
    python tools/bake_views.py maps/sapporo_station.tm3d --only model --out 出力.tm3d

入れる画像（3 枚とも、META の bounds を同じ画素の格子で覆う。北が上）:
    1 国土地理院地図 … 地理院タイル「標準地図」をつなぎ、ローカル座標（ENU）の格子に描き直したもの
    2 航空写真       … 地理院タイル「シームレス空中写真」を同じように描き直したもの
    3 3D モデル      … ファイルの中の 3D モデルを GPU で真上から正射影で描いたもの（日ざしの影つき）

ほかのチャンクには触らない（VIEW を差し替え、META の attribution に出典を足すだけ）。
地図を make_map.py で作り直したときは、bake_surface.py のあとでこれをもう一度実行する。
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import io
import math
import os
import sys
import time
import urllib.error
import urllib.request

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tm3d import (TEX_WEBP, VIEW_GSI_MAP, VIEW_MODEL, VIEW_NAMES, VIEW_PHOTO,  # noqa: E402
                  TM3DFile, View)
from bake_surface import light_matrix  # noqa: E402

Image.MAX_IMAGE_PIXELS = None

# TM3D_WORK: 地図・地域定義・取得したデータを置くフォルダー（インストールした「TM3D 地図作成」が指定する）
ROOT = os.environ.get("TM3D_WORK") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "data", "cache")
UA = "TM3D-builder/1.0 (personal 3D map viewer)"
R_EARTH = 6378137.0

SOURCES = {
    VIEW_GSI_MAP: dict(url="https://cyberjapandata.gsi.go.jp/xyz/std/{z}/{x}/{y}.png", cache="gsi_std", ext="png",
                       title="地理院地図（標準地図）", attribution="国土地理院 地理院タイル（標準地図）"),
    VIEW_PHOTO: dict(url="https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto/{z}/{x}/{y}.jpg", cache="gsi_photo", ext="jpg",
                     title="航空写真（シームレス空中写真）", attribution="国土地理院 地理院タイル（シームレス空中写真）"),
}
ATTRIBUTION = "真上から見た地図・航空写真: 国土地理院 地理院タイル（標準地図・シームレス空中写真）"
MAX_ZOOM = 18                   # 標準地図・シームレス空中写真とも z18 まで


# ---------------------------------------------------------------- 格子
def grid_for(tm: TM3DFile, max_px: int):
    """META の bounds を覆う画素の格子 → (範囲, 幅, 高さ, 1 画素の m)。
    1 画素は、z18 のタイルの細かさと「長辺 max_px 画素」の粗い方に合わせる"""
    x0, y0, x1, y1 = tm.meta["bounds"]
    native = 2 * math.pi * R_EARTH / (256 * 2 ** MAX_ZOOM) * math.cos(math.radians(tm.origin[0]))
    mpp = max(native, max(x1 - x0, y1 - y0) / max_px)
    mpp = math.ceil(mpp * 1000) / 1000                       # 1 mm 単位に丸める（仕様書・表示用）
    w, h = int(math.ceil((x1 - x0) / mpp)), int(math.ceil((y1 - y0) / mpp))
    return (x0, y0, x0 + w * mpp, y0 + h * mpp), w, h, mpp


# ---------------------------------------------------------------- 地理院タイル
def _get(url: str, retries: int = 10) -> bytes | None:
    for k in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if k == retries - 1:
                raise
        except Exception:
            if k == retries - 1:
                raise
        time.sleep(min(3.0 * (k + 1), 30.0))                 # 接続を切られたら、間を空けて取り直す
    return None


def _tile(src, z, x, y):
    path = os.path.join(CACHE, src["cache"], str(z), str(x), f"{y}.{src['ext']}")
    if os.path.exists(path):
        with open(path, "rb") as f:
            return f.read()
    data = _get(src["url"].format(z=z, x=x, y=y))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data or b"")                                 # 無いタイル（範囲外）は空のファイルで覚えておく
    time.sleep(0.05)                                         # サーバーへの負荷を抑える
    return data


def merc_px(lon, lat, z):
    n = 256 * 2 ** z
    lr = np.radians(lat)
    return (lon + 180) / 360 * n, (1 - np.log(np.tan(lr) + 1 / np.cos(lr)) / math.pi) / 2 * n


def tile_view(tm: TM3DFile, kind: int, bounds, w, h, mpp, log=print) -> View:
    src = SOURCES[kind]
    lat0, lon0 = tm.origin[0], tm.origin[1]
    kx = math.cos(math.radians(lat0)) * R_EARTH * math.pi / 180
    ky = R_EARTH * math.pi / 180
    X0, Y0, X1, Y1 = bounds
    # 画素の中心の緯度経度（経度は列だけ、緯度は行だけで決まる）
    lon = lon0 + (X0 + (np.arange(w) + 0.5) * mpp) / kx
    lat = lat0 + (Y1 - (np.arange(h) + 0.5) * mpp) / ky
    z = MAX_ZOOM
    px, _ = merc_px(lon, np.full_like(lon, lat0), z)
    _, py = merc_px(np.full_like(lat, lon0), lat, z)
    tx0, tx1 = int(px.min() // 256), int(px.max() // 256)
    ty0, ty1 = int(py.min() // 256), int(py.max() // 256)
    jobs = [(tx, ty) for ty in range(ty0, ty1 + 1) for tx in range(tx0, tx1 + 1)]
    canvas = np.full(((ty1 - ty0 + 1) * 256, (tx1 - tx0 + 1) * 256, 3), 200, np.uint8)
    done, missing = 0, 0
    with cf.ThreadPoolExecutor(2) as ex:
        for (tx, ty), data in zip(jobs, ex.map(lambda t: _tile(src, z, *t), jobs)):
            done += 1
            if done % 200 == 0 or done == len(jobs):
                print(f"\r  {src['title']} z{z}: {done}/{len(jobs)} タイル", end="", flush=True)
            if not data:
                missing += 1
                continue
            im = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
            canvas[(ty - ty0) * 256:(ty - ty0 + 1) * 256, (tx - tx0) * 256:(tx - tx0 + 1) * 256] = im
    print()
    # タイルの方が細かいときは、先に縮めてから描き直す（文字や細い線のちらつきを防ぐ）
    native = 2 * math.pi * R_EARTH / (256 * 2 ** z) * math.cos(math.radians(lat0))
    s = native / mpp
    gx, gy = (px - tx0 * 256), (py - ty0 * 256)
    if s < 0.95:
        canvas = cv2.resize(canvas, (max(1, round(canvas.shape[1] * s)), max(1, round(canvas.shape[0] * s))),
                            interpolation=cv2.INTER_AREA)
        gx, gy = gx * s, gy * s
    mx = np.broadcast_to((gx - 0.5).astype(np.float32)[None, :], (h, w))
    my = np.broadcast_to((gy - 0.5).astype(np.float32)[:, None], (h, w))
    out = cv2.remap(canvas, np.ascontiguousarray(mx), np.ascontiguousarray(my), cv2.INTER_CUBIC,
                    borderMode=cv2.BORDER_REPLICATE)
    data = encode_webp(out, 90)
    log(f"  → {VIEW_NAMES[kind]} {w}×{h}px, {len(data) / 1e6:.1f} MB" + (f"（無いタイル {missing}）" if missing else ""))
    return View(kind, TEX_WEBP, w, h, bounds, data,
                {"title": src["title"], "source": "国土地理院", "attribution": src["attribution"],
                 "url": src["url"], "zoom": z, "fetched": time.strftime("%Y-%m-%d"), "mpp": mpp})


def encode_webp(rgb: np.ndarray, q: int) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "WEBP", quality=q, method=5)
    return buf.getvalue()


# ---------------------------------------------------------------- 3D モデルを真上から描く
VS = """#version 330 core
in vec3 aPos; in vec3 aNor; in vec4 aCol; in vec2 aUv; in float aSky;
uniform mat4 uVP, uLVP; uniform float uLift;
out vec3 vN; out vec4 vC; out vec2 vUv; out float vSky; out vec4 vL;
void main() {
  vN = aNor; vC = aCol; vUv = aUv; vSky = aSky;
  vL = uLVP * vec4(aPos + aNor * 0.08, 1.0);
  gl_Position = uVP * vec4(aPos + vec3(0.0, 0.0, uLift), 1.0);
}"""
FS = """#version 330 core
in vec3 vN; in vec4 vC; in vec2 vUv; in float vSky; in vec4 vL;
uniform int uMode;              // 0 = 頂点色, 1 = テクスチャ, 2 = 街路（材質の色と写真を α で混ぜる）
uniform sampler2D uTex;
uniform sampler2DShadow uShadow;
uniform vec3 uSun; uniform float uBias, uTexel;
out vec4 o;
void main() {
  vec3 c = vC.rgb;
  if (uMode == 1) c = texture(uTex, vUv).rgb;
  else if (uMode == 2) {
    vec3 ph = texture(uTex, vUv).rgb;
    c = mix(vC.rgb * (0.72 + 0.6 * dot(ph, vec3(0.3, 0.55, 0.15))), ph, vC.a);
  }
  vec3 n = length(vN) > 0.1 ? normalize(vN) : vec3(0.0, 0.0, 1.0);
  if (n.z < 0.0) n = -n;                                   // 真上から見える面だけなので、裏向きの面は表として照らす
  vec3 s = vL.xyz / vL.w * 0.5 + 0.5;
  float sh = 0.0;
  for (int i = -1; i <= 1; i++) for (int j = -1; j <= 1; j++)
    sh += texture(uShadow, vec3(s.xy + vec2(i, j) * uTexel, s.z - uBias));
  sh /= 9.0;
  float diff = max(dot(n, uSun), 0.0) * sh;
  float amb = vSky * (0.8 + 0.2 * n.z);
  o = vec4(c * (0.50 * amb + 0.66 * diff), 1.0);
}"""
DEPTH_VS = """#version 330 core
in vec3 aPos; uniform mat4 uLVP;
void main() { gl_Position = uLVP * vec4(aPos, 1.0); }"""
DEPTH_FS = """#version 330 core
void main() {}"""

OVERLAY_LIFT = {2: 0.12, 12: 0.12, 3: 0.20, 8: 0.20}     # 地表に重ねるレイヤーを、真上から見て地面より手前に出す（m）
SUN_AZ, SUN_ALT = 160.0, 50.0                             # 日ざしの向き（北から時計回りの方位・高さ、度）。航空写真の影に合わせて南南東から


def model_view(tm: TM3DFile, bounds, w, h, mpp, tile_px=2048, samples=8, shadow_res=8192, log=print) -> View:
    import moderngl
    ctx = moderngl.create_standalone_context(require=330)
    prog = ctx.program(vertex_shader=VS, fragment_shader=FS)
    dprog = ctx.program(vertex_shader=DEPTH_VS, fragment_shader=DEPTH_FS)
    sky_of = {}
    for sf in tm.surfaces:
        if sf.light is not None:
            sky_of[sf.mesh] = sf.light[:, 3]
    has_terrain = any(m.layer == 7 for m in tm.meshes)
    texs = {}

    def tex(tid):
        if tid not in texs:
            fmt, data = tm.textures[tid]
            im = Image.open(io.BytesIO(data)).convert("RGB")
            t = ctx.texture(im.size, 3, im.tobytes())        # 画像の 1 行目が v = 0（UV は左上原点）
            t.build_mipmaps()
            t.anisotropy = 16.0
            texs[tid] = t
        return texs[tid]

    # 描くもの: (頂点の配列, 添字, レイヤー, テクスチャ id, モード)。地形がなければ GRND の矩形を地面にする
    items = []
    for i, m in enumerate(tm.meshes):
        if len(m.positions) == 0 or len(m.indices) == 0 or m.name == "ライトアップ":   # ライトアップは夜だけの物
            continue
        if m.layer == 2 and any(k.layer == 12 for k in tm.meshes):
            continue                                            # 道路（線の地図）は、街路があるときビューアも既定で出さない
        n = len(m.positions)
        mode = 0
        if m.texture and m.texture in tm.textures:
            mode = 2 if m.layer == 12 else 1
            if m.layer == 12 and (tm.meta.get("style") or {}).get("ground"):
                mode = 0                                        # 地面がモデルの地図: 街路は頂点色が材質の色
            if m.uvs is None:
                mode = 0
        sky = sky_of.get(i)
        items.append(dict(
            pos=np.ascontiguousarray(m.positions, "f4"),
            nor=np.ascontiguousarray(m.normals if m.normals is not None else np.tile([0, 0, 1.0], (n, 1)), "f4"),
            col=np.ascontiguousarray(m.colors if m.colors is not None else np.full((n, 4), 180, np.uint8), "u1"),
            uv=np.ascontiguousarray(m.uvs if m.uvs is not None else np.zeros((n, 2)), "f4"),
            sky=np.ascontiguousarray((sky if sky is not None and len(sky) == n else np.full(n, 255, np.uint8)), "u1"),
            idx=np.ascontiguousarray(m.indices, "u4"), layer=m.layer, tex=m.texture if mode else 0, mode=mode))
    if not has_terrain:
        for g in tm.grounds:
            gx0, gy0, gx1, gy1 = g.bounds
            e = g.elevation
            items.append(dict(
                pos=np.array([[gx0, gy0, e], [gx1, gy0, e], [gx1, gy1, e], [gx0, gy1, e]], "f4"),
                nor=np.tile(np.array([0, 0, 1], "f4"), (4, 1)), col=np.full((4, 4), 255, np.uint8),
                uv=np.array([[0, 1], [1, 1], [1, 0], [0, 0]], "f4"), sky=np.full(4, 255, np.uint8),
                idx=np.array([0, 1, 2, 0, 2, 3], "u4"), layer=0, tex=g.texture_id, mode=1))
    # 重ねるレイヤーはあとに描く（ファイルの中の順番は保つ）
    items.sort(key=lambda d: d["layer"] in OVERLAY_LIFT)
    zlo, zhi = np.inf, -np.inf
    for d in items:
        p = d["pos"]
        d["mn"], d["mx"] = p.min(0), p.max(0)
        zlo, zhi = min(zlo, d["mn"][2]), max(zhi, d["mx"][2])
        bp, bn, bc, bu, bs = (ctx.buffer(d[k].tobytes()) for k in ("pos", "nor", "col", "uv", "sky"))
        ib = ctx.buffer(d["idx"].tobytes())
        d["vao"] = ctx.vertex_array(prog, [(bp, "3f", "aPos"), (bn, "3f", "aNor"), (bc, "4f1", "aCol"),
                                           (bu, "2f", "aUv"), (bs, "1f1", "aSky")],
                                    index_buffer=ib, index_element_size=4)
        d["dvao"] = ctx.vertex_array(dprog, [(bp, "3f", "aPos")], index_buffer=ib, index_element_size=4)
        d["bufs"] = (bp, bn, bc, bu, bs, ib)
        for k in ("pos", "nor", "col", "uv", "sky", "idx"):
            del d[k]
    zlo, zhi = zlo - 2.0, zhi + 2.0
    log(f"  メッシュ {len(items)}・高さ {zlo:.0f}〜{zhi:.0f} m・{w}×{h}px（{mpp:.3f} m/画素）")

    az, alt = math.radians(SUN_AZ), math.radians(SUN_ALT)
    sun = np.array([math.sin(az) * math.cos(alt), math.cos(az) * math.cos(alt), math.sin(alt)])
    margin = (zhi - zlo) / math.tan(alt) + 20.0                # 区画の外の高い建物の影も落とす

    color_ms = ctx.renderbuffer((tile_px, tile_px), 4, samples=samples)
    depth_ms = ctx.depth_renderbuffer((tile_px, tile_px), samples=samples)
    fb_ms = ctx.framebuffer([color_ms], depth_ms)
    color_rs = ctx.texture((tile_px, tile_px), 4)
    fb_rs = ctx.framebuffer([color_rs])
    sdep = ctx.depth_texture((shadow_res, shadow_res))
    sdep.compare_func = "<="
    sdep.filter = (moderngl.LINEAR, moderngl.LINEAR)
    sdep.repeat_x = sdep.repeat_y = False
    sfb = ctx.framebuffer(depth_attachment=sdep)

    X0, Y0, X1, Y1 = bounds
    out = np.zeros((h, w, 3), np.uint8)
    tiles = [(c, r) for r in range(0, h, tile_px) for c in range(0, w, tile_px)]
    t0 = time.time()
    for k, (c0, r0) in enumerate(tiles):
        c1, r1 = min(c0 + tile_px, w), min(r0 + tile_px, h)
        tx0, tx1 = X0 + c0 * mpp, X0 + (c0 + tile_px) * mpp       # 区画はいつも tile_px 四方（はみ出た分は捨てる）
        ty1, ty0 = Y1 - r0 * mpp, Y1 - (r0 + tile_px) * mpp
        near = [d for d in items if not (d["mn"][0] > tx1 + margin or d["mx"][0] < tx0 - margin
                                         or d["mn"][1] > ty1 + margin or d["mx"][1] < ty0 - margin)]
        # 日ざしの影
        box = (tx0 - margin, ty0 - margin, zlo, tx1 + margin, ty1 + margin, zhi)
        LVP, depth_range, extent = light_matrix(sun, box)
        sfb.use()
        sfb.clear(depth=1.0)
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.CULL_FACE)
        dprog["uLVP"].write(LVP.T.astype("f4").tobytes())
        for d in near:
            if d["layer"] not in OVERLAY_LIFT:
                d["dvao"].render(moderngl.TRIANGLES)
        # 真上からの正射影
        zr = zhi - zlo
        VP = np.array([[2 / (tx1 - tx0), 0, 0, -(tx1 + tx0) / (tx1 - tx0)],
                       [0, 2 / (ty1 - ty0), 0, -(ty1 + ty0) / (ty1 - ty0)],
                       [0, 0, -2 / zr, 1 + 2 * zlo / zr],
                       [0, 0, 0, 1]])
        fb_ms.use()
        fb_ms.clear(0.78, 0.78, 0.78, 1.0, depth=1.0)
        ctx.depth_func = "<="
        prog["uVP"].write(VP.T.astype("f4").tobytes())
        prog["uLVP"].write(LVP.T.astype("f4").tobytes())
        prog["uSun"].value = tuple(map(float, sun))
        prog["uBias"].value = float(0.25 / depth_range)
        prog["uTexel"].value = 1.0 / shadow_res
        sdep.use(1)
        prog["uShadow"].value = 1
        prog["uTex"].value = 0
        for d in near:
            if d["mn"][0] > tx1 or d["mx"][0] < tx0 or d["mn"][1] > ty1 or d["mx"][1] < ty0:
                continue
            prog["uLift"].value = OVERLAY_LIFT.get(d["layer"], 0.0)
            prog["uMode"].value = d["mode"]
            if d["mode"]:
                tex(d["tex"]).use(0)
            d["vao"].render(moderngl.TRIANGLES)
        ctx.copy_framebuffer(fb_rs, fb_ms)
        img = np.frombuffer(color_rs.read(), np.uint8).reshape(tile_px, tile_px, 4)[::-1, :, :3]   # 下から上 → 北が上
        out[r0:r1, c0:c1] = img[:r1 - r0, :c1 - c0]
        el = time.time() - t0
        log(f"  区画 {k + 1}/{len(tiles)}  {el:.0f} 秒")
    ctx.release()
    data = encode_webp(out, 92)
    log(f"  → {VIEW_NAMES[VIEW_MODEL]} {w}×{h}px, {len(data) / 1e6:.1f} MB")
    return View(VIEW_MODEL, TEX_WEBP, w, h, bounds, data,
                {"title": "3D モデル（真上から）", "rendered": time.strftime("%Y-%m-%d"), "mpp": mpp,
                 "projection": "orthographic", "sun": [SUN_AZ, SUN_ALT], "shadows": True})


# ---------------------------------------------------------------- まとめ
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("map")
    ap.add_argument("--out", help="書き出し先（省略すると元のファイルを置き換える）")
    ap.add_argument("--only", choices=["map", "photo", "model"], action="append",
                    help="この画像だけを作り直す（何度でも指定できる。ほかの VIEW はそのまま残す）")
    ap.add_argument("--max-px", type=int, default=8192, help="画像の長辺の上限（画素）")
    ap.add_argument("--preview", help="3 枚を並べた確認用の画像（JPEG）をこの名前で書き出す")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    t0 = time.time()
    print(f"読み込み: {args.map}")
    tm = TM3DFile.load(args.map)
    bounds, w, h, mpp = grid_for(tm, args.max_px)
    print(f"範囲 {tuple(round(v, 1) for v in bounds)} → {w}×{h}px（{mpp:.3f} m/画素）")
    want = {"map": VIEW_GSI_MAP, "photo": VIEW_PHOTO, "model": VIEW_MODEL}
    kinds = [want[k] for k in args.only] if args.only else [VIEW_GSI_MAP, VIEW_PHOTO, VIEW_MODEL]
    new = {}
    for kind in kinds:
        print(f"{VIEW_NAMES[kind]}:")
        new[kind] = model_view(tm, bounds, w, h, mpp) if kind == VIEW_MODEL else tile_view(tm, kind, bounds, w, h, mpp)
    keep = [v for v in tm.views if v.kind not in new]
    tm.views = sorted(keep + list(new.values()), key=lambda v: v.kind)
    att = tm.meta.setdefault("attribution", [])
    if any(v.kind in (VIEW_GSI_MAP, VIEW_PHOTO) for v in tm.views) and ATTRIBUTION not in att:
        att.append(ATTRIBUTION)
    out = args.out or args.map
    tmp = out + ".tmp"
    tm.save(tmp)
    os.replace(tmp, out)
    print(f"書き出し: {out}（{os.path.getsize(out) / 1e6:.1f} MB, {time.time() - t0:.0f} 秒）")
    if args.preview:
        ims = [Image.open(io.BytesIO(v.data)).convert("RGB") for v in tm.views]
        k = 1600 / max(w, h)
        ims = [im.resize((round(w * k), round(h * k)), Image.LANCZOS) for im in ims]
        sheet = Image.new("RGB", (sum(im.width for im in ims) + 20 * (len(ims) - 1), ims[0].height), (255, 255, 255))
        x = 0
        for im in ims:
            sheet.paste(im, (x, 0))
            x += im.width + 20
        sheet.save(args.preview, quality=88)
        print(f"確認用: {args.preview}")


if __name__ == "__main__":
    main()
