"""国土地理院の標高タイル（DEM PNG）から地形を作る。

標高 PNG の符号化: x = R·2^16 + G·2^8 + B
  x < 2^23 → h = x·0.01 m / x = 2^23 → 無効値 / x > 2^23 → h = (x − 2^24)·0.01 m
"""
from __future__ import annotations

import io
import math

import numpy as np
from PIL import Image

DEM5A = "https://cyberjapandata.gsi.go.jp/xyz/dem5a_png/{z}/{x}/{y}.png"   # 5m メッシュ（航空レーザ）z15
DEM10 = "https://cyberjapandata.gsi.go.jp/xyz/dem_png/{z}/{x}/{y}.png"     # 10m メッシュ z14


def _px(lon, lat, z):
    n = 256 * 2 ** z
    lr = np.radians(lat)
    return (lon + 180) / 360 * n, (1 - np.log(np.tan(lr) + 1 / np.cos(lr)) / math.pi) / 2 * n


class DemSampler:
    def __init__(self, lon_min, lat_min, lon_max, lat_max, z, url, cache_path, getter):
        self.z = z
        x0, y0 = _px(lon_min, lat_max, z)
        x1, y1 = _px(lon_max, lat_min, z)
        self.tx0, self.ty0 = int(x0 // 256), int(y0 // 256)
        tx1, ty1 = int(x1 // 256), int(y1 // 256)
        h = np.full(((ty1 - self.ty0 + 1) * 256, (tx1 - self.tx0 + 1) * 256), np.nan, np.float32)
        for ty in range(self.ty0, ty1 + 1):
            for tx in range(self.tx0, tx1 + 1):
                data = getter(cache_path(z, tx, ty), url.format(z=z, x=tx, y=ty))
                if not data:
                    continue
                rgb = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"), np.int64)
                v = rgb[..., 0] * 65536 + rgb[..., 1] * 256 + rgb[..., 2]
                hh = np.where(v < 2 ** 23, v * 0.01, (v - 2 ** 24) * 0.01).astype(np.float32)
                hh[v == 2 ** 23] = np.nan
                h[(ty - self.ty0) * 256:(ty - self.ty0 + 1) * 256, (tx - self.tx0) * 256:(tx - self.tx0 + 1) * 256] = hh
        self.h = h

    def sample(self, lat, lon):
        """双一次補間。無効値は NaN。"""
        px, py = _px(np.asarray(lon, float), np.asarray(lat, float), self.z)
        px = px - self.tx0 * 256 - 0.5
        py = py - self.ty0 * 256 - 0.5
        H, W = self.h.shape
        x0 = np.clip(np.floor(px).astype(int), 0, W - 2)
        y0 = np.clip(np.floor(py).astype(int), 0, H - 2)
        fx = np.clip(px - x0, 0, 1)
        fy = np.clip(py - y0, 0, 1)
        h = self.h
        return (h[y0, x0] * (1 - fx) * (1 - fy) + h[y0, x0 + 1] * fx * (1 - fy)
                + h[y0 + 1, x0] * (1 - fx) * fy + h[y0 + 1, x0 + 1] * fx * fy)


def fill_nan(a, iters=200):
    """NaN を周囲の値で埋める（簡易拡散）。"""
    a = a.copy()
    for _ in range(iters):
        m = np.isnan(a)
        if not m.any():
            break
        p = np.pad(a, 1, mode="edge")
        nb = np.stack([p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]])
        cnt = (~np.isnan(nb)).sum(0)
        s = np.nansum(nb, 0)
        upd = m & (cnt > 0)
        a[upd] = s[upd] / cnt[upd]
    a[np.isnan(a)] = np.nanmean(a) if np.isfinite(a).any() else 0
    return a


def grid(bounds, spacing):
    x0, y0, x1, y1 = bounds
    nx = max(2, int(math.ceil((x1 - x0) / spacing)) + 1)
    ny = max(2, int(math.ceil((y1 - y0) / spacing)) + 1)
    return np.linspace(x0, x1, nx), np.linspace(y0, y1, ny)


def terrain_arrays(xs, ys, Z, img_bounds, skip_rect=None, skirt=0.0):
    """格子 → (positions, normals, uvs, indices)。Z[row=y, col=x]
    skirt > 0 なら、外周を下へ伸ばした「すそ」を付ける（周辺の地形との段差からすき間が見えないように）"""
    X, Y = np.meshgrid(xs, ys)
    pos = np.stack([X, Y, Z], -1).reshape(-1, 3).astype(np.float32)
    gy, gx = np.gradient(Z, ys, xs)
    nor = np.stack([-gx, -gy, np.ones_like(Z)], -1)
    nor /= np.linalg.norm(nor, axis=-1, keepdims=True)
    bx0, by0, bx1, by1 = img_bounds
    uv = np.stack([(X - bx0) / (bx1 - bx0), (by1 - Y) / (by1 - by0)], -1).reshape(-1, 2).astype(np.float32)
    ny, nx = Z.shape
    r, c = np.meshgrid(np.arange(ny - 1), np.arange(nx - 1), indexing="ij")
    a = r * nx + c
    b, d, e = a + 1, a + nx, a + nx + 1
    keep = np.ones_like(a, bool)
    if skip_rect is not None:
        cx = (xs[:-1] + xs[1:])[None, :] / 2
        cy = (ys[:-1] + ys[1:])[:, None] / 2
        sx0, sy0, sx1, sy1 = skip_rect
        keep = ~((cx > sx0) & (cx < sx1) & (cy > sy0) & (cy < sy1))
    tri = np.stack([a, b, e, a, e, d], -1)[keep].reshape(-1).astype(np.uint32)
    nor = nor.reshape(-1, 3).astype(np.float32)
    if skirt > 0:
        ring = np.r_[np.arange(nx), np.arange(1, ny) * nx + nx - 1, (ny - 1) * nx + np.arange(nx - 2, -1, -1),
                     np.arange(ny - 2, 0, -1) * nx]
        low = pos[ring].copy()
        low[:, 2] -= skirt
        k0 = len(pos)
        pos = np.concatenate([pos, low])
        nor = np.concatenate([nor, nor[ring]])
        uv = np.concatenate([uv, uv[ring]])
        i0, i1 = ring, np.roll(ring, -1)
        j0 = k0 + np.arange(len(ring))
        j1 = np.roll(j0, -1)
        tri = np.concatenate([tri, np.stack([i0, i1, j1, i0, j1, j0], -1).reshape(-1).astype(np.uint32)])
    return pos, nor, uv, tri
