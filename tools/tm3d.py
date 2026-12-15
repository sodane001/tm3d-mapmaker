"""TM3D (.tm3d) 形式の読み書きライブラリ。仕様は docs/TM3D_SPEC.md を参照。

コマンドラインで使うとファイルの中身を表示します:
    python tools/tm3d.py info maps/hiroshima_peace_park.tm3d
"""
from __future__ import annotations

import json
import os
import struct
import sys
import zlib
from dataclasses import dataclass, field

import numpy as np

MAGIC = b"TM3D"
VERSION = (1, 3)
HEADER_FMT = "<4sHHIdddI"  # 40 bytes + 24 reserved = 64
HEADER_SIZE = 64
CHUNK_HDR = "<4sIQ"
FLAG_ZLIB = 1

LAYER_BUILDING, LAYER_ROAD, LAYER_CROSSWALK, LAYER_WATER, LAYER_TREE, LAYER_OTHER, LAYER_TERRAIN = 1, 2, 3, 4, 5, 6, 7
LAYER_MARKING, LAYER_VEHICLE, LAYER_SIGN, LAYER_LIGHT, LAYER_STREET = 8, 9, 10, 11, 12
LAYER_NAMES = {1: "building", 2: "road", 3: "crosswalk", 4: "water", 5: "tree", 6: "other", 7: "terrain",
               8: "marking", 9: "vehicle", 10: "sign", 11: "streetlight", 12: "street"}
TEX_JPEG, TEX_PNG, TEX_WEBP = 1, 2, 3
ATTR_NORMAL, ATTR_COLOR, ATTR_UV, ATTR_FEATURE = 1, 2, 4, 8


@dataclass
class Mesh:
    name: str
    layer: int
    positions: np.ndarray            # (N,3) float32
    indices: np.ndarray              # (M,) uint32
    normals: np.ndarray | None = None  # (N,3) float32
    colors: np.ndarray | None = None   # (N,4) uint8
    uvs: np.ndarray | None = None      # (N,2) float32
    features: np.ndarray | None = None  # (N,) uint32
    texture: int = 0                   # TEXR の id（0 = テクスチャなし）v1.1

    def attr_mask(self) -> int:
        m = 0
        if self.normals is not None: m |= ATTR_NORMAL
        if self.colors is not None: m |= ATTR_COLOR
        if self.uvs is not None: m |= ATTR_UV
        if self.features is not None: m |= ATTR_FEATURE
        return m

    def encode(self) -> bytes:
        name = self.name.encode("utf-8")
        pad = (-(2 + len(name))) % 4
        out = [struct.pack("<H", len(name)), name, b"\0" * pad]
        n, m = len(self.positions), len(self.indices)
        out.append(struct.pack("<BBHII", self.layer, self.attr_mask(), self.texture, n, m))
        out.append(np.ascontiguousarray(self.positions, "<f4").tobytes())
        if self.normals is not None: out.append(np.ascontiguousarray(self.normals, "<f4").tobytes())
        if self.colors is not None: out.append(np.ascontiguousarray(self.colors, "u1").tobytes())
        if self.uvs is not None: out.append(np.ascontiguousarray(self.uvs, "<f4").tobytes())
        if self.features is not None: out.append(np.ascontiguousarray(self.features, "<u4").tobytes())
        out.append(np.ascontiguousarray(self.indices, "<u4").tobytes())
        return b"".join(out)

    @staticmethod
    def decode(b: bytes) -> "Mesh":
        (nl,) = struct.unpack_from("<H", b, 0)
        name = b[2:2 + nl].decode("utf-8")
        off = 2 + nl + ((-(2 + nl)) % 4)
        layer, mask, tex, n, m = struct.unpack_from("<BBHII", b, off)
        off += 12

        def take(dtype, count, shape):
            nonlocal off
            size = np.dtype(dtype).itemsize * count
            arr = np.frombuffer(b, dtype, count, off).reshape(shape)
            off += size
            return arr

        pos = take("<f4", n * 3, (n, 3))
        nor = take("<f4", n * 3, (n, 3)) if mask & ATTR_NORMAL else None
        col = take("u1", n * 4, (n, 4)) if mask & ATTR_COLOR else None
        uv = take("<f4", n * 2, (n, 2)) if mask & ATTR_UV else None
        feat = take("<u4", n, (n,)) if mask & ATTR_FEATURE else None
        idx = take("<u4", m, (m,))
        return Mesh(name, layer, pos, idx, nor, col, uv, feat, tex)


class MeshBuilder:
    def __init__(self, name, layer, uv=False, feat=False):
        self.name, self.layer = name, layer
        self.pos, self.nor, self.col, self.idx = [], [], [], []
        self.uv = [] if uv else None
        self.feat = [] if feat else None
        self._parts = []

    def vert(self, p, n, c, uv=(0, 0), f=0):
        self.pos.append(p)
        self.nor.append(n)
        self.col.append(c)
        if self.uv is not None:
            self.uv.append(uv)
        if self.feat is not None:
            self.feat.append(f)
        return len(self.pos) - 1

    def quad(self, a, b, c, d, n, col, uvs=None, f=0):
        uvs = uvs or [(0, 0)] * 4
        i = [self.vert(p, n, col, uv, f) for p, uv in zip((a, b, c, d), uvs)]
        self.idx += [i[0], i[1], i[2], i[0], i[2], i[3]]

    def _part(self):
        if not self.pos:
            return None
        return Mesh(self.name, self.layer,
                    np.array(self.pos, np.float32), np.array(self.idx, np.uint32),
                    np.array(self.nor, np.float32), np.array(self.col, np.uint8),
                    np.array(self.uv, np.float32) if self.uv is not None else None,
                    np.array(self.feat, np.uint32) if self.feat is not None else None)

    def flush(self, threshold=131072):
        """独立した物体の境目で、完成した頂点列を圧縮して保持する。次の物体の添字は 0 から。"""
        if self.pos and len(self.pos) >= threshold:
            self._parts.append(self._part())
            self._clear_current()

    def _clear_current(self):
        self.pos.clear()
        self.nor.clear()
        self.col.clear()
        self.idx.clear()
        if self.uv is not None:
            self.uv.clear()
        if self.feat is not None:
            self.feat.clear()

    def clear(self):
        """build 後の配列と作業リストを解放する。既に返した Mesh とは共有していない。"""
        self._parts.clear()
        self._clear_current()

    def build(self):
        last = self._part()
        if not self._parts:
            return last
        parts = self._parts + ([last] if last is not None else [])
        indices = np.empty(sum(p.indices.size for p in parts), np.uint32)
        i = offset = 0
        for p in parts:
            np.add(p.indices, offset, out=indices[i:i+p.indices.size])
            offset += len(p.positions)
            i += p.indices.size

        def join(attr):
            if getattr(parts[0], attr) is not None:
                return np.concatenate([getattr(p, attr) for p in parts])
            return None

        return Mesh(self.name, self.layer, join("positions"), indices, join("normals"),
                    join("colors"), join("uvs"), join("features"))


SURF_MATERIAL, SURF_LIGHT = 1, 2


@dataclass
class Surface:
    """SURF チャンク（v1.2）: メッシュ 1 つ分の、頂点ごとの材質と焼き込んだ光。
    material[:, 0] = 粗さ, 1 = 垂直に見たときの反射率 f0, 2 = 金属らしさ, 3 = 雨水のたまりやすさ（どれも 0〜255 → 0〜1）
    light[:, 0:3] = まわりの面から届く照り返しの色, 3 = 空の見える割合（0〜255 → 0〜1）"""
    mesh: int                               # 何番目の MESH チャンクか（0 から）
    material: np.ndarray | None = None      # (N,4) uint8
    light: np.ndarray | None = None         # (N,4) uint8

    def encode(self) -> bytes:
        n = len(self.material) if self.material is not None else len(self.light)
        mask = (SURF_MATERIAL if self.material is not None else 0) | (SURF_LIGHT if self.light is not None else 0)
        out = [struct.pack("<III", self.mesh, n, mask)]
        if self.material is not None: out.append(np.ascontiguousarray(self.material, "u1").tobytes())
        if self.light is not None: out.append(np.ascontiguousarray(self.light, "u1").tobytes())
        return b"".join(out)

    @staticmethod
    def decode(b: bytes) -> "Surface":
        mesh, n, mask = struct.unpack_from("<III", b, 0)
        off, mat, lit = 12, None, None
        if mask & SURF_MATERIAL:
            mat = np.frombuffer(b, "u1", n * 4, off).reshape(n, 4); off += n * 4
        if mask & SURF_LIGHT:
            lit = np.frombuffer(b, "u1", n * 4, off).reshape(n, 4); off += n * 4
        return Surface(mesh, mat, lit)


VIEW_GSI_MAP, VIEW_PHOTO, VIEW_MODEL = 1, 2, 3
VIEW_NAMES = {1: "国土地理院地図", 2: "航空写真", 3: "3D モデル（真上から）"}
VIEW_HDR = "<HHII4fI"   # kind, format, width, height, min_x, min_y, max_x, max_y, info の長さ = 32 バイト


@dataclass
class View:
    """VIEW チャンク（v1.3）: 地図の範囲を真上から見た 1 枚の画像（北が上）。
    kind = 1 国土地理院地図 / 2 航空写真 / 3 3D モデルを真上から描いたもの"""
    kind: int
    format: int                 # TEX_JPEG / TEX_PNG / TEX_WEBP
    width: int
    height: int
    bounds: tuple               # (min_x, min_y, max_x, max_y) ENU, m … 画像の左下・右上の角
    data: bytes                 # 画像ファイルそのもの
    info: dict = field(default_factory=dict)   # 出典・取得日・ズームなど（JSON）

    def encode(self) -> bytes:
        info = json.dumps(self.info, ensure_ascii=False).encode()
        return (struct.pack(VIEW_HDR, self.kind, self.format, self.width, self.height, *self.bounds, len(info))
                + info + struct.pack("<I", len(self.data)) + self.data)

    @staticmethod
    def decode(b: bytes) -> "View":
        kind, fmt, w, h, x0, y0, x1, y1, n = struct.unpack_from(VIEW_HDR, b, 0)
        off = 32
        info = json.loads(b[off:off + n]) if n else {}
        off += n
        (size,) = struct.unpack_from("<I", b, off)
        return View(kind, fmt, w, h, (x0, y0, x1, y1), bytes(b[off + 4:off + 4 + size]), info)


@dataclass
class Ground:
    texture_id: int
    bounds: tuple  # (min_x, min_y, max_x, max_y)
    elevation: float = 0.0


@dataclass
class Heightfield:
    """地表の標高格子（ローカル z, m）。heights[row, col]、row 0 = 南端 (min_y)。"""
    bounds: tuple  # (min_x, min_y, max_x, max_y)
    heights: np.ndarray  # (ny, nx) float32


def _decoded_chunk(typ, flags, payload, crc):
    if zlib.crc32(payload) & 0xFFFFFFFF != crc:
        raise ValueError(f"チャンク {typ!r} の CRC が一致しません")
    return typ,zlib.decompress(payload) if flags & FLAG_ZLIB else payload


def _chunks(stream, count, workers):
    """ファイル順を保ったまま、大きい地図の圧縮ブロックだけを並行して展開する。"""
    remaining = os.fstat(stream.fileno()).st_size - HEADER_SIZE
    header = struct.Struct(CHUNK_HDR)

    def read():
        nonlocal remaining
        typ,flags,length = header.unpack(stream.read(header.size))
        remaining -= header.size + length + 4
        if remaining < 0:
            raise ValueError(f"チャンク {typ!r} が途中で切れています")
        payload = stream.read(length)
        crc, = struct.unpack("<I",stream.read(4))
        return typ,flags,payload,crc

    if workers <= 1:
        for _ in range(count):
            yield _decoded_chunk(*read())
        return
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor

    # ファイル全体やすべての展開結果を別途保持しない。MESH・SURF は順序が重要。
    workers = min(8,workers)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = deque()
        for _ in range(count):
            pending.append(pool.submit(_decoded_chunk,*read()))
            if len(pending)>=workers*2:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


@dataclass
class TM3DFile:
    origin: tuple  # (lat, lon, alt)
    meta: dict = field(default_factory=dict)
    textures: dict = field(default_factory=dict)  # id -> (format, bytes)
    grounds: list = field(default_factory=list)
    meshes: list = field(default_factory=list)
    features: list = field(default_factory=list)
    pois: list = field(default_factory=list)
    heightfields: list = field(default_factory=list)
    pins: list = field(default_factory=list)  # ユーザーが置いたピン（v1.1）
    surfaces: list = field(default_factory=list)  # 頂点ごとの材質と焼き込んだ光（v1.2, SURF）
    views: list = field(default_factory=list)     # 真上から見た画像（v1.3, VIEW）: 地理院地図・航空写真・3D モデル

    # ---------- 書き込み ----------
    def save(self, path: str) -> None:
        chunks: list[tuple[bytes, bytes, bool]] = []
        chunks.append((b"META", json.dumps(self.meta, ensure_ascii=False).encode(), False))
        for tid, (fmt, data) in self.textures.items():
            chunks.append((b"TEXR", struct.pack("<HHI", tid, fmt, len(data)) + data, False))
        if self.grounds:
            g = [struct.pack("<I", len(self.grounds))]
            for gr in self.grounds:
                g.append(struct.pack("<HH5f", gr.texture_id, 0, *gr.bounds, gr.elevation))
            chunks.append((b"GRND", b"".join(g), False))
        for mesh in self.meshes:
            chunks.append((b"MESH", mesh.encode(), True))
        for sf in self.surfaces:
            chunks.append((b"SURF", sf.encode(), True))
        if self.heightfields:
            h = [struct.pack("<I", len(self.heightfields))]
            for hf in self.heightfields:
                ny, nx = hf.heights.shape
                h.append(struct.pack("<II4f", nx, ny, *hf.bounds))
                h.append(np.ascontiguousarray(hf.heights, "<f4").tobytes())
            chunks.append((b"HGHT", b"".join(h), True))
        if self.features:
            chunks.append((b"FEAT", json.dumps(self.features, ensure_ascii=False).encode(), True))
        if self.pins:
            chunks.append((b"PINS", json.dumps(self.pins, ensure_ascii=False).encode(), False))
        if self.pois:
            chunks.append((b"POIS", json.dumps(self.pois, ensure_ascii=False).encode(), True))
        for v in self.views:
            chunks.append((b"VIEW", v.encode(), False))     # 画像はすでに圧縮済み

        with open(path, "wb") as f:
            hdr = struct.pack(HEADER_FMT, MAGIC, *VERSION, 0, *self.origin, len(chunks))
            f.write(hdr + b"\0" * (HEADER_SIZE - len(hdr)))
            for typ, payload, compress in chunks:
                flags = 0
                if compress:
                    payload = zlib.compress(payload, 9)
                    flags |= FLAG_ZLIB
                f.write(struct.pack(CHUNK_HDR, typ, flags, len(payload)))
                f.write(payload)
                f.write(struct.pack("<I", zlib.crc32(payload) & 0xFFFFFFFF))

    # ---------- 読み込み ----------
    @staticmethod
    def load(path: str, *, workers: int = 1) -> "TM3DFile":
        with open(path, "rb") as f:
            magic, vmaj, vmin, _flags, lat, lon, alt, count = struct.unpack_from(HEADER_FMT,f.read(HEADER_SIZE))
            if magic != MAGIC:
                raise ValueError("TM3D ファイルではありません")
            if vmaj != VERSION[0]:
                raise ValueError(f"未対応のバージョン {vmaj}.{vmin}")
            t = TM3DFile(origin=(lat, lon, alt))
            for typ,payload in _chunks(f,count,workers):
                if typ == b"META":
                    t.meta = json.loads(payload)
                elif typ == b"TEXR":
                    tid, fmt, size = struct.unpack_from("<HHI", payload, 0)
                    t.textures[tid] = (fmt, payload[8:8 + size])
                elif typ == b"GRND":
                    (n,) = struct.unpack_from("<I", payload, 0)
                    for i in range(n):
                        tid, _, *v = struct.unpack_from("<HH5f", payload, 4 + i * 24)
                        t.grounds.append(Ground(tid, tuple(v[:4]), v[4]))
                elif typ == b"MESH":
                    t.meshes.append(Mesh.decode(payload))
                elif typ == b"SURF":
                    t.surfaces.append(Surface.decode(payload))
                elif typ == b"HGHT":
                    (n,) = struct.unpack_from("<I", payload, 0)
                    o = 4
                    for _ in range(n):
                        nx, ny, *bd = struct.unpack_from("<II4f", payload, o)
                        o += 24
                        hs = np.frombuffer(payload, "<f4", nx * ny, o).reshape(ny, nx)
                        o += nx * ny * 4
                        t.heightfields.append(Heightfield(tuple(bd), hs))
                elif typ == b"FEAT":
                    t.features = json.loads(payload)
                elif typ == b"POIS":
                    t.pois = json.loads(payload)
                elif typ == b"PINS":
                    t.pins = json.loads(payload)
                elif typ == b"VIEW":
                    v = View.decode(payload)
                    t.views = [w for w in t.views if w.kind != v.kind] + [v]   # 同じ種類はあとのものが有効
        return t


def _info(path: str) -> None:
    import os
    t = TM3DFile.load(path)
    print(f"ファイル     : {path} ({os.path.getsize(path) / 1e6:.2f} MB)")
    print(f"名前         : {t.meta.get('name')}")
    print(f"原点         : lat {t.origin[0]:.6f}, lon {t.origin[1]:.6f}")
    print(f"範囲 (m)     : {t.meta.get('bounds')}")
    for tid, (fmt, d) in t.textures.items():
        print(f"テクスチャ {tid} : {({1: 'JPEG', 2: 'PNG', 3: 'WebP'}).get(fmt)} {len(d) / 1e3:.0f} KB")
    for g in t.grounds:
        print(f"地表         : tex {g.texture_id} bounds {tuple(round(v, 1) for v in g.bounds)}")
    for m in t.meshes:
        tex = f" tex {m.texture}" if m.texture else ""
        print(f"メッシュ     : {m.name} [{LAYER_NAMES.get(m.layer)}]{tex} 頂点 {len(m.positions):,} 三角形 {len(m.indices) // 3:,}")
    if t.surfaces:
        print(f"材質・光     : {len(t.surfaces)} メッシュ分（{t.meta.get('lighting', {}).get('baked', '')}）")
    for hf in t.heightfields:
        print(f"標高格子     : {hf.heights.shape[1]}×{hf.heights.shape[0]} z {hf.heights.min():.1f}〜{hf.heights.max():.1f} m")
    print(f"地物         : {len(t.features)}")
    print(f"POI          : {len(t.pois)}")
    for v in t.views:
        print(f"真上の画像   : {VIEW_NAMES.get(v.kind, v.kind)} {({1: 'JPEG', 2: 'PNG', 3: 'WebP'}).get(v.format)} "
              f"{v.width}×{v.height}px {(v.bounds[2] - v.bounds[0]) / v.width:.2f} m/画素 {len(v.data) / 1e6:.1f} MB")
    print(f"ピン         : {len(t.pins)}")
    for p in t.pins:
        print(f"  - {p.get('name')}  {p.get('note', '')}")
    print("出典         : " + " / ".join(t.meta.get("attribution", [])))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if len(sys.argv) == 3 and sys.argv[1] == "info":
        _info(sys.argv[2])
    else:
        print("使い方: python tools/tm3d.py info <file.tm3d>")
