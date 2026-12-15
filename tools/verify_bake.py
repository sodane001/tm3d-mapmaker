"""焼き込み前後の TM3D を比較する。元の形状、地物、画像、ユーザーの記録が残っていることを検査。

python tools/verify_bake.py 変更前.tm3d 変更後.tm3d --samples 8192 --water
"""
import argparse
import hashlib
import io
from pathlib import Path

import numpy as np
from PIL import Image

from tm3d import TM3DFile


def sha(data):
    return hashlib.sha256(data).digest()


def static_data(tm, water):
    """変更してよいのは SURF と照明設定、指定された場合には水の追加情報だけ。"""
    meta = tm.meta.copy()
    meta.pop("lighting", None)
    omit = set()
    if water:
        style = meta["style"] = meta["style"].copy()
        omit = {style.pop(key,None) for key in ("water_flow","water_shore")}
    return dict(origin=tm.origin, meta=meta, grounds=tm.grounds, features=tm.features,
                pois=tm.pois, pins=tm.pins, views=[sha(v.encode()) for v in tm.views],
                heightfields=[(v.bounds,v.heights.shape,sha(v.heights)) for v in tm.heightfields],
                meshes=[sha(v.encode()) for v in tm.meshes],
                textures={k:(f,sha(v)) for k,(f,v) in tm.textures.items() if k not in omit})


def verify(path, original, *, water=False, samples=None, cache=None):
    source = TM3DFile.load(original)
    before = static_data(source, water)
    del source
    tm = TM3DFile.load(path)   # 各チャンクの CRC もここで確認する
    after = static_data(tm, water)
    for key,value in before.items():
        if after[key] != value:
            raise ValueError(f"{key}: 地図データに意図しない変更があります")
    for hf in tm.heightfields:
        if not np.isfinite(hf.heights).all():
            raise ValueError("地形の標高に欠損があります")
    if water:
        for key in ("water_flow","water_shore"):
            tid = tm.meta["style"][key]
            with Image.open(io.BytesIO(tm.textures[tid][1])) as texture:
                print(key,tid,texture.mode,texture.size)
                texture.verify()
    lighting = tm.meta.get("lighting",{})
    if samples is not None:
        if (lighting.get("method"),lighting.get("samples"),lighting.get("passes")) != ("hemisphere",samples,2):
            raise ValueError(f"光線追跡の条件が違います {lighting}")
    if cache is not None:
        import bake_indirect
        cache = Path(cache)/f"{bake_indirect._fingerprint(tm)}-{lighting['samples']}"
    surface = {sf.mesh:sf for sf in tm.surfaces}
    if len(surface) != len(tm.surfaces) or set(surface) != {i for i,m in enumerate(tm.meshes) if len(m.positions)}:
        raise ValueError("SURF の対応に過不足があります")
    vertices = triangles = 0
    sums = np.zeros(4,dtype="int64")
    for i,sf in surface.items():
        m = tm.meshes[i]
        n = len(m.positions)
        if not all(a is None or np.isfinite(a).all() for a in (m.positions,m.normals,m.uvs)):
            raise ValueError(f"{m.name}: 有限ではない頂点属性があります")
        if m.indices.size%3 or (m.indices.size and m.indices.max()>=n):
            raise ValueError(f"{m.name}: 頂点の参照先が不正です")
        if any(a is None or a.shape != (n,4) or a.dtype != np.uint8 for a in (sf.material,sf.light)):
            raise ValueError(f"{m.name}: 材質か光の数が一致しません")
        if cache is not None and not np.array_equal(sf.light,np.load(cache/f"p1-{i:03d}.npy",allow_pickle=False)):
            raise ValueError(f"{m.name}: 焼き込んだ光が計算結果と異なります")
        vertices += n
        triangles += m.indices.size//3
        sums += sf.light.sum(0,dtype="int64")
    if not vertices or not sums.min():
        raise ValueError("焼き込んだ光に有効な値がありません")
    print(f"{vertices:,} vertices, {triangles:,} triangles, {len(surface)} surfaces, {len(tm.features):,} features")
    print(f"views={len(tm.views)} pois={len(tm.pois):,} pins={len(tm.pins)} textures={len(tm.textures)}")
    print(lighting,"平均の照り返し・天空率",(sums/vertices).round(3))
    with open(path,"rb") as f:
        print("SHA-256",hashlib.file_digest(f,"sha256").hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("original",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--samples",type=int)
    p.add_argument("--cache",type=Path,help="焼き込みに使った --cache 内の全頂点とも照合する")
    p.add_argument("--water",action="store_true",help="水の流れと岸からの距離の更新を確認する")
    args = p.parse_args()
    verify(args.output,args.original,water=args.water,samples=args.samples,cache=args.cache)
