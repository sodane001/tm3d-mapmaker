"""PLATEAU（国土交通省 3D 都市モデル）の 3D Tiles (b3dm) から、航空写真テクスチャ付き建物を取り出す。

- tileset.json をたどり、指定範囲にかかる最詳細タイル（葉）だけをダウンロード（data/cache に保存）
- b3dm → glTF → Draco 展開（DracoPy）→ ECEF → 緯度経度・楕円体高
- バッチテーブルから建物属性（名称・用途・高さ・階数・住所など）を取得
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import struct

import numpy as np

A_WGS = 6378137.0
E2 = 6.69437999014e-3


def ecef_to_geodetic(x, y, z):
    b = A_WGS * math.sqrt(1 - E2)
    ep2 = (A_WGS ** 2 - b ** 2) / b ** 2
    p = np.hypot(x, y)
    th = np.arctan2(z * A_WGS, p * b)
    lon = np.arctan2(y, x)
    lat = np.arctan2(z + ep2 * b * np.sin(th) ** 3, p - E2 * A_WGS * np.cos(th) ** 3)
    n = A_WGS / np.sqrt(1 - E2 * np.sin(lat) ** 2)
    h = p / np.cos(lat) - n
    return np.degrees(lat), np.degrees(lon), h


def enu_rotation(lat0, lon0):
    la, lo = math.radians(lat0), math.radians(lon0)
    return np.array([
        [-math.sin(lo), math.cos(lo), 0],
        [-math.sin(la) * math.cos(lo), -math.sin(la) * math.sin(lo), math.cos(la)],
        [math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)],
    ])


def leaf_tiles(tileset, lon_min, lat_min, lon_max, lat_max):
    lo0, la0, lo1, la1 = map(math.radians, (lon_min, lat_min, lon_max, lat_max))
    out = []

    def walk(n):
        r = n["boundingVolume"].get("region")
        if r and (r[2] < lo0 or r[0] > lo1 or r[3] < la0 or r[1] > la1):
            return
        ch = n.get("children") or []
        if not ch and "content" in n:
            out.append(n["content"].get("uri") or n["content"].get("url"))
        for c in ch:
            walk(c)

    walk(tileset["root"])
    return out


def parse_b3dm(data: bytes):
    """b3dm → (batch_table dict, glTF json, glTF bin)"""
    magic, _v, _len, fj, fb, bj, bb = struct.unpack_from("<4sIIIIII", data, 0)
    if magic != b"b3dm":
        raise ValueError("b3dm ではありません")
    o = 28 + fj + fb
    bt = json.loads(data[o:o + bj]) if bj else {}
    g = data[o + bj + bb:]
    jl = struct.unpack_from("<I", g, 12)[0]
    gj = json.loads(g[20:20 + jl])
    off = 20 + jl
    binl = struct.unpack_from("<I", g, off)[0]
    return bt, gj, g[off + 8:off + 8 + binl]


def _bv(gj, gbin, idx):
    bv = gj["bufferViews"][idx]
    s = bv.get("byteOffset", 0)
    return gbin[s:s + bv["byteLength"]]


def decode_tile(data: bytes):
    """1 タイルを展開。返り値: dict(prims=[...], batch=..., image=(mime, bytes) or None)"""
    import DracoPy

    bt, gj, gbin = parse_b3dm(data)
    center = np.array(gj.get("extensions", {}).get("CESIUM_RTC", {}).get("center", [0, 0, 0]), float)
    image = None
    if gj.get("images"):
        im = gj["images"][0]
        image = (im.get("mimeType", "image/jpeg"), _bv(gj, gbin, im["bufferView"]))
    prims = []
    for mesh in gj["meshes"]:
        for p in mesh["primitives"]:
            ext = p.get("extensions", {}).get("KHR_draco_mesh_compression")
            if not ext:
                continue
            d = DracoPy.decode(_bv(gj, gbin, ext["bufferView"]))
            ids = ext["attributes"]
            byid = {a["unique_id"]: np.asarray(a["data"]) for a in d.attributes}
            pos = byid[ids["POSITION"]].astype(np.float64)
            nor = byid[ids["NORMAL"]].astype(np.float64) if "NORMAL" in ids else None
            uv = byid[ids["TEXCOORD_0"]].astype(np.float32) if "TEXCOORD_0" in ids else None
            bid = byid[ids["_BATCHID"]].reshape(-1).astype(np.int64) if "_BATCHID" in ids else np.zeros(len(pos), np.int64)
            faces = np.asarray(d.faces, np.int64).reshape(-1, 3)
            # glTF(Y-up) → 3D Tiles(Z-up) → ECEF
            ecef = np.c_[pos[:, 0], -pos[:, 2], pos[:, 1]] + center
            n_ecef = np.c_[nor[:, 0], -nor[:, 2], nor[:, 1]] if nor is not None else None
            mat = gj["materials"][p["material"]] if "material" in p else {}
            textured = uv is not None and "baseColorTexture" in mat.get("pbrMetallicRoughness", {})
            prims.append({"ecef": ecef, "normal": n_ecef, "uv": uv if textured else None,
                          "batch": bid, "faces": faces})
    return {"prims": prims, "batch": bt, "image": image}


def batch_attrs(bt, i):
    def g(key):
        v = bt.get(key)
        if isinstance(v, list) and i < len(v):
            return v[i]
        return None
    return {
        "name": g("gml:name"),
        "usage": g("bldg:usage"),
        "class": g("bldg:class"),
        "height": g("bldg:measuredHeight"),
        "levels": g("bldg:storeysAboveGround"),
        "basement": g("bldg:storeysBelowGround"),
        "address": g("bldg:address"),
        "id": g("uro:BuildingIDAttribute_uro:buildingID") or g("gml_id"),
        "date": g("core:creationDate"),
    }


def fetch_tiles(tileset_url, bbox, cache_dir, getter):
    """範囲内の葉タイルを取得・展開して返す。getter(path, url) -> bytes"""
    key = hashlib.sha1(tileset_url.encode()).hexdigest()[:12]
    base = tileset_url.rsplit("/", 1)[0]
    tdir = os.path.join(cache_dir, "plateau", key)
    ts = json.loads(getter(os.path.join(tdir, "tileset.json"), tileset_url))
    uris = leaf_tiles(ts, *bbox)
    tiles = []
    for k, uri in enumerate(uris):
        print(f"\r  PLATEAU タイル {k + 1}/{len(uris)}", end="", flush=True)
        data = getter(os.path.join(tdir, *uri.split("/")), f"{base}/{uri}")
        if data:
            tiles.append(decode_tile(data))
    print()
    return tiles


def iter_tiles(tileset_url, bbox, cache_dir, getter, label="PLATEAU タイル"):
    """fetch_tiles と同じだが、1 枚ずつ展開して返す（枚数が多いとき用）"""
    key = hashlib.sha1(tileset_url.encode()).hexdigest()[:12]
    base = tileset_url.rsplit("/", 1)[0]
    tdir = os.path.join(cache_dir, "plateau", key)
    ts = json.loads(getter(os.path.join(tdir, "tileset.json"), tileset_url))
    uris = leaf_tiles(ts, *bbox)
    for k, uri in enumerate(uris):
        print(f"\r  {label} {k + 1}/{len(uris)}", end="", flush=True)
        data = getter(os.path.join(tdir, *uri.split("/")), f"{base}/{uri}")
        if data:
            yield decode_tile(data)
    if uris:
        print()


# ---------------------------------------------------------------- 建物の詳しい情報
# 夜の光り方の分類（ビューアのシェーダと共通）
LIGHT_CLASSES = {0: "その他", 1: "オフィス", 2: "商業施設", 3: "ホテル", 4: "住宅", 5: "公共・学校",
                 6: "医療・福祉", 7: "飲食・娯楽", 8: "駐車場・倉庫", 9: "駅・交通"}


def light_class_of(text: str) -> int:
    """用途の文字列 → 夜の光り方の分類"""
    t = text or ""
    for keys, c in ((("宿泊", "ホテル", "旅館"), 3), (("遊技", "娯楽", "風俗", "飲食", "興行"), 7),
                    (("医療", "病院", "診療", "福祉", "厚生"), 6), (("駐車", "倉庫", "車庫", "工場", "運輸倉庫", "処理"), 8),
                    (("駅", "交通", "鉄道"), 9), (("官公", "文教", "学校", "教育", "文化", "宗教", "公益", "国家", "庁"), 5),
                    (("業務", "事務所", "オフィス"), 1), (("商業", "店舗", "百貨", "販売", "物販"), 2),
                    (("住宅", "共同住宅", "集合住宅", "寮", "住居"), 4)):
        if any(k in t for k in keys):
            return c
    return 0


def _valid(v, bad=("不明", "", None)):
    if v in bad:
        return None
    if isinstance(v, (int, float)) and v in (9999, -9999, 9999.0, -9999.0):
        return None
    return v


def _this_year():
    import datetime
    return datetime.date.today().year


def info(bt, i):
    """バッチテーブルから建物の詳しい情報を取り出す（表示順の dict と夜の分類）"""
    attrs = bt.get("attributes")
    a = attrs[i] if isinstance(attrs, list) and i < len(attrs) and isinstance(attrs[i], dict) else {}

    def flat(key):
        v = bt.get(key)
        return v[i] if isinstance(v, list) and i < len(v) else None

    def get(key):
        v = a.get(key)
        return v if v is not None else flat(key)
    det = (a.get("uro:BuildingDetailAttribute") or [{}])[0]
    gen = {g.get("name"): g.get("value") for g in a.get("gen:genericAttribute") or [] if isinstance(g, dict)}

    def d(key):
        v = det.get(key)
        return v if v is not None else flat("uro:BuildingDetailAttribute_" + key)
    usage = _valid(gen.get("建物用途名_基礎")) or _valid(flat("建物用途名_基礎")) or _valid(d("uro:orgUsage2")) or _valid(get("bldg:usage"))
    group = _valid(gen.get("建物用途名_動態図")) or _valid(flat("建物用途名_動態図"))
    if isinstance(group, str) and "_" in group:
        group = group.split("_", 1)[1]
    year = get("bldg:yearOfConstruction")
    try:
        year = int(year)
        year = year if 1850 <= year <= 2100 else None
    except (TypeError, ValueError):
        year = None
    struct = _valid(d("uro:buildingStructureType")) or _valid(gen.get("建物構造")) or _valid(flat("建物構造"))
    fire = _valid(d("uro:fireproofStructureType"))
    up, down = _valid(get("bldg:storeysAboveGround")), _valid(get("bldg:storeysBelowGround"))
    h = _valid(get("bldg:measuredHeight"))

    def area(v):
        v = _valid(v)
        return f"{v:,.0f} m²" if isinstance(v, (int, float)) and v > 0 else None
    zone = _valid(d("uro:districtsAndZonesType"))
    cov = _valid(gen.get("建ぺい率")) or _valid(d("uro:specifiedBuildingCoverageRate"))
    far = _valid(gen.get("容積率")) or _valid(d("uro:specifiedFloorAreaRate"))
    # 洪水の浸水想定（想定最大規模の最大値）
    flood = None
    for f in a.get("uro:RiverFloodingRiskAttribute") or []:
        dep = f.get("uro:depth")
        if isinstance(dep, (int, float)) and (flood is None or dep > flood[0]):
            flood = (dep, f.get("uro:description", ""), f.get("uro:rank", ""), f.get("uro:scale", ""))
    slide = [s.get("uro:description") or s.get("uro:areaType") for s in a.get("uro:LandSlideRiskAttribute") or []]
    parking = _valid(gen.get("駐車場面積"))
    addr = _valid(get("bldg:address"))
    out = {
        "用途": usage, "用途区分": group, "建築年": f"{year} 年（築 {_this_year() - year} 年）" if year else None,
        "構造": struct, "耐火構造": fire,
        "地上階数": f"{up} 階" if up else None, "地下階数": f"{down} 階" if down else None,
        "延床面積": area(d("uro:totalFloorArea")), "建築面積": area(d("uro:buildingFootprintArea")),
        "敷地面積": area(d("uro:siteArea")), "駐車場面積": area(parking),
        "用途地域": zone, "建ぺい率": f"{cov}%" if cov else None, "容積率": f"{far}%" if far else None,
        "浸水想定": (f"{flood[0]:.2f} m（{flood[2]}・{flood[1]}・{flood[3]}）" if flood and flood[0] > 0 else
                  ("想定なし" if flood else None)),
        "土砂災害": "・".join(s for s in slide if s) or None,
        "住所": addr, "調査年": _valid(d("uro:surveyYear")), "PLATEAU ID": get("uro:BuildingIDAttribute_uro:buildingID") or
        ((a.get("uro:BuildingIDAttribute") or [{}])[0].get("uro:buildingID")) or get("gml_id"),
    }
    out = {k: v for k, v in out.items() if v not in (None, "", "不明")}
    cls = light_class_of(f"{usage or ''} {group or ''}")
    return {"name": get("gml:name"), "height": h, "levels": up, "tags": out, "light": cls}
