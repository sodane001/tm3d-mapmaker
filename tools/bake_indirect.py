"""高精度の SURF 用。実際の三角形との交点から、天空率と周囲の照り返しを求める。

tools/bake_surface.py --samples N から呼ぶ。追加の依存は embreex 4.4。
ビューアには不要。位置・法線は地図の ENU（z が上）で扱う。
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import math
from pathlib import Path
import time

import numpy as np
from PIL import Image


def disk_samples(count):
    """等面積の円盤上の点を半球へ持ち上げる。余弦の重みを含む。"""
    i = np.arange(count, dtype=np.float64)
    r2 = (i + .5) / count
    angle = math.pi * (3 - math.sqrt(5)) * i
    radius = np.sqrt(r2)
    return np.column_stack((radius * np.cos(angle), radius * np.sin(angle), np.sqrt(1. - r2))).astype('f4')


def frame(n):
    """任意の単位法線の接平面に、直交する 2 軸をとる。真下向きも含む。"""
    x, y, z = n.T
    s = np.where(z < 0, np.float32(-1.), np.float32(1.))
    a = -1. / (s + z)
    b = x * y * a
    u = np.column_stack((1 + s * x * x * a, s * b, -s * x))
    v = np.column_stack((b, s + y * y * a, -y))
    return u, v


def _albedo(tm, m, tri, styles):
    """面の平均の色。地形と看板は画像、窓のある壁は窓の割合も使う。"""
    if m.texture and m.uvs is not None and m.layer in (1, 7, 10):
        im = Image.open(io.BytesIO(tm.textures[m.texture][1]))
        im.draft('RGB', (2048, 2048))
        im.thumbnail((4096, 4096))
        pixels = np.asarray(im.convert('RGB'))
        uv = np.clip(m.uvs[tri].mean(1), .0, 1.)
        return pixels[(uv[:, 1] * (im.height - 1)).astype('i4'),
                      (uv[:, 0] * (im.width - 1)).astype('i4')].astype('f4')
    if m.colors is None:
        return np.full((len(tri), 3), 152., 'f4')
    rgb = m.colors[tri, :3].mean(1, dtype='f4')
    if m.layer == 1 and m.features is not None and m.uvs is not None:
        ii = tri[:, 0]
        alpha = m.colors[ii, 3]
        slot = np.where(alpha == 255, m.features[ii] + 256, np.where(alpha <= 170, alpha, 0))
        valid = (slot > 0) & (slot < len(styles))
        if m.normals is not None:
            valid &= np.abs(m.normals[ii, 2]) < .45
        style = styles[slot[valid]]
        ratio = ((style[:, 1] - style[:, 0]) * (style[:, 3] - style[:, 2]) * .88)[:, None]
        rgb[valid] = rgb[valid] * (1. - ratio) + (style[:, 4:7] * 255 + 22) * ratio
    return rgb


def _styles(tm):
    table = np.zeros((257 + max((f["id"] for f in tm.features), default=0), 7), 'f4')
    for i, style in enumerate(tm.meta.get("facade_styles", ())[:170]):
        if style and len(style) == 12:
            table[i + 1] = style[:7]
    for f in tm.features:
        if len(f.get("facade") or ()) == 12:
            table[f["id"] + 256] = f["facade"][:7]
    return table


class Scene:
    """読み取り専用の交差判定を全スレッドで共有する。"""

    def __init__(self, tm):
        from embreex import mesh_construction, rtcore_scene

        self.scene = rtcore_scene.EmbreeScene()
        self.entries = []
        self.geometry = []
        styles = _styles(tm)
        count = 1    # 0 は空
        for i, m in enumerate(tm.meshes):
            # 路面のすぐ下に地形がある。重ねた車線や道路で地形をふさがない。
            if not len(m.indices) or m.layer in (2, 3, 8, 12) or m.name == "ライトアップ":
                continue
            tri = m.indices.reshape(-1, 3)
            self.geometry.append(mesh_construction.TriangleMesh(
                self.scene, np.array(m.positions, 'f4'), tri.astype('i4')))
            color = _albedo(tm, m, tri, styles)
            self.entries.append((i, count, tri, color))
            count += len(tri)
        # geomID == -1、primID == -1（空）を 0 に対応させる。
        self.offset = np.array([e[1] for e in self.entries] + [1], 'i4')
        self.radiance = np.zeros((count, 3), 'f4')
        self.scene.run(np.zeros((1, 3), 'f4'), np.array([[0, 0, 1]], 'f4'))

    def illuminate(self, prev):
        for i, start, tri, color in self.entries:
            values = self.radiance[start:start + len(tri)]
            if prev is None:
                values[:] = color
                continue
            # 日かげの面が照り返す光は弱い。直前の計算でそこへ届いた空・他の面の光を使う。
            light = prev[i][tri].mean(axis=1, dtype='f4') / 255.
            gain = .22 + .78 * np.sqrt(light[:, 3:])
            values[:] = color * np.minimum(gain + .32 * light[:, :3], 1.)

    def trace(self, p, n, samples, bias):
        """局所半球内の方向ごとにいちばん近い面を調べる。大きな一時配列は作らない。"""
        length = np.linalg.norm(n, axis=1, keepdims=True)
        n = n / np.maximum(length, 1e-6)
        n[length[:, 0] < 1e-6] = (0, 0, 1)
        u, v = frame(n)
        base = p + n * bias
        rgb = np.zeros((len(p), 3), 'f4')
        total = np.zeros(len(p), 'i4')
        visible = np.zeros(len(p), 'i4')
        # 方向をそろえたまま送ると、隣り合う面で同じ探索経路を共有しやすい。
        batch = min(len(samples), max(1, 131072 // len(p)))
        origins = np.tile(base, (batch, 1))
        for first in range(0, len(samples), batch):
            seq = samples[first:first + batch]
            x, y, z = seq.T[:, :, None, None]
            rays = u * x + v * y + n * z
            rays = np.ascontiguousarray(rays)
            directions = rays.reshape(-1, 3)
            hit = self.scene.run(origins[:len(directions)], directions, output=1)
            face = (self.offset[hit["geomID"]] + hit["primID"]).reshape(len(seq), -1)
            up = rays[:, :, 2] > 0.
            total += up.sum(0, dtype='i4')
            visible += ((face == 0) & up).sum(0, dtype='i4')
            rgb += self.radiance[face].sum(0)
        light = np.empty((len(p), 4), 'u1')
        light[:, 3] = np.minimum(255., visible * 255. / np.maximum(total, 1) + .5)
        light[:, :3] = np.minimum(255., rgb / len(samples) + .5)
        return light


def _fingerprint(tm):
    """途中再開時、違う版の頂点に古い結果を付けないための識別子。"""
    key = hashlib.sha256(Path(__file__).read_bytes())
    for m in tm.meshes:
        key.update(str((m.name, m.layer, m.texture)).encode())
        for a in (m.positions, m.indices, m.colors, m.normals, m.uvs, m.features):
            if a is not None:
                key.update(np.ascontiguousarray(a).data)
    key.update(_styles(tm).data)
    for tid in sorted({m.texture for m in tm.meshes if m.texture}):
        key.update(tm.textures[tid][1])
    return key.hexdigest()[:20]


def bake(tm, samples, workers=6, cache=None, log=print):
    """第 1 パスは間接光のための下計算、第 2 パスで各面からの照り返しを積分する。"""
    if samples < 16 or samples > 65536 or workers < 1:
        raise ValueError("サンプル数は 16〜65536、並列数は 1 以上です")
    if cache:
        cache = Path(cache) / f"{_fingerprint(tm)}-{samples}"
        cache.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    total = sum(len(m.positions) for m in tm.meshes)
    scene = None
    prev = None
    for k, count in enumerate((min(256, max(16, samples // 4)), samples)):
        seq = disk_samples(count)
        result, completed = [], 0
        log(f"  {k + 1}/2 パス・1 頂点 {count:,} 方向・頂点数 {total:,}")
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for i, m in enumerate(tm.meshes):
                size = len(m.positions)
                cache_file = cache / f"p{k}-{i:03d}.npy" if cache else None
                if cache_file and cache_file.exists():
                    saved = np.load(cache_file, allow_pickle=False)
                    if saved.shape == (size, 4) and saved.dtype == np.uint8:
                        result.append(saved)
                        completed += size
                        continue
                if scene is None:
                    log("  交差判定の準備中…")
                    scene = Scene(tm)
                    scene.illuminate(prev)
                normals = m.normals if m.normals is not None else np.broadcast_to(
                    np.array([0., 0., 1.], 'f4'), (size, 3))
                light = np.empty((size, 4), 'u1')
                # 樹冠は葉のかたまりの内側、地面は路面のわずかな高低差を避ける。
                bias = {5: .14, 7: .12, 12: .15, 3: .15, 8: .15}.get(m.layer, .028)

                def block(begin):
                    end = min(begin + 2048, size)
                    light[begin:end] = scene.trace(m.positions[begin:end], normals[begin:end], seq, bias)
                    return end

                last = time.perf_counter()
                # 大きなメッシュは一部ずつ確定。中断時に完了した範囲まで戻れる。
                parts = []
                for begin in range(0, size, 196608):
                    stop = min(begin + 196608, size)
                    part = cache_file.with_suffix(f".{begin}.npy") if cache_file and size > 196608 else None
                    if part:
                        parts.append(part)
                        if part.exists():
                            light[begin:stop] = np.load(part, allow_pickle=False)
                            continue
                    for end in ex.map(block, range(begin, stop, 2048)):
                        now = time.perf_counter()
                        if now - last > 45 or end == size:
                            log(f"  {i:3} {m.name} {end:,}/{size:,}  {(completed+end)/total:.2%}  "
                                f"通算 {now-start:.0f} 秒")
                            last = now
                    if part:
                        tmp = part.with_suffix(".part")
                        with tmp.open('wb') as out:
                            np.save(out, light[begin:stop], allow_pickle=False)
                        tmp.replace(part)
                if cache_file:
                    tmp = cache_file.with_suffix(".part")
                    with tmp.open('wb') as out:
                        np.save(out, light, allow_pickle=False)
                    tmp.replace(cache_file)
                    for part in parts:
                        part.unlink(missing_ok=True)
                result.append(light)
                completed += size
        prev = result
        if k == 0 and scene is not None:
            scene.illuminate(prev)
    return prev
