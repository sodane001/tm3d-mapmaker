"""札幌の遠景用の起伏を作る。 PYTHONPATH は make_map.py と同じ。

国土地理院「地理院タイル（標高タイル DEM10B）」を加工。
https://maps.gsi.go.jp/development/ichiran.html
原点や投影は TM3D と同じ。行は北から南に並べ、描画側の x,z 座標に合わせる。
"""
import os
from pathlib import Path
import struct

import numpy as np

from make_map import CACHE, Proj, cached
from terrain import DEM10, DemSampler

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "native" / "data" / "sapporo_hills.npz"


def terrain(proj, step, radius, zoom):
    xy = np.arange(-radius, radius+1, dtype=np.float64) * step
    y0, x0 = proj.latlon(xy[0]-100., xy[0]-100.)
    y1, x1 = proj.latlon(xy[-1]+100., xy[-1]+100.)

    def tile(z, x, y):
        return os.path.join(CACHE, "gsi_dem10", str(z), str(x), f"{y}.png")

    print(f"国土地理院 標高タイル z{zoom} 範囲 ±{xy[-1]:.0f} m, 格子 {step} m")
    sample = DemSampler(x0, y0, x1, y1, zoom, DEM10, tile, cached)
    # 0.5 m 刻み。海上の無効値は 0 m とする。大きな標高ファイルでも必要なメモリを抑える。
    grid = np.empty((len(xy), len(xy)), "<i2")
    for i in range(0, len(xy), 96):
        lat, lon = proj.latlon(xy[None, :], -xy[i:i+96, None])
        grid[i:i+96] = np.rint(2*np.nan_to_num(sample.sample(lat, lon)))
    print(f"{grid.shape} {grid.min()/2:.1f} ~ {grid.max()/2:.1f} m")
    if grid.max() < 1700 or np.count_nonzero(grid) < grid.size*.69:
        raise ValueError("標高データが足りません")
    return grid


if __name__ == "__main__":
    with open(ROOT / "maps" / "sapporo_station.tm3d", "rb") as f:
        origin = struct.unpack_from("<ddd", f.read(36), 12)
    proj = Proj(*origin[:2])
    near = terrain(proj, 28., 512, 12)
    far = terrain(proj, 56., 768, 11)
    np.savez_compressed(OUTPUT, origin=origin, near=near, far=far,
                        source="国土地理院 標高タイル DEM10B を加工 https://maps.gsi.go.jp/development/ichiran.html")
    print(f"{OUTPUT.name} {OUTPUT.stat().st_size/1e6:.2f} MB")
