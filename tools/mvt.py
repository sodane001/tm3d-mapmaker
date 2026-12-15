"""Mapbox Vector Tile（.mvt / .pbf）を読む小さなデコーダー。外部ライブラリは使わない。

    layers = decode(data)   →  {レイヤー名: {"extent": 4096, "features": [{"type": 1|2|3, "tags": {...}, "rings": [[(x, y), ...], ...]}]}}

座標はタイルの中の整数座標（0〜extent、y は下向き）。type: 1 点 / 2 線 / 3 面。
面は「外周（時計回り＝画面上で面積が正）と、それに続く穴」の並びで入っている。
"""
from __future__ import annotations

import struct


def _varint(b, i):
    v = s = 0
    while True:
        c = b[i]
        i += 1
        v |= (c & 0x7F) << s
        if c < 0x80:
            return v, i
        s += 7


def _fields(b):
    """(番号, 種類, 値) を順に返す。種類 0: 整数 / 1: 64bit / 2: バイト列 / 5: 32bit"""
    i, n = 0, len(b)
    while i < n:
        key, i = _varint(b, i)
        f, w = key >> 3, key & 7
        if w == 0:
            v, i = _varint(b, i)
        elif w == 1:
            v, i = b[i:i + 8], i + 8
        elif w == 2:
            ln, i = _varint(b, i)
            v, i = b[i:i + ln], i + ln
        elif w == 5:
            v, i = b[i:i + 4], i + 4
        else:
            raise ValueError(f"unknown wire type {w}")
        yield f, w, v


def _packed(b):
    out, i, n = [], 0, len(b)
    while i < n:
        v, i = _varint(b, i)
        out.append(v)
    return out


def _value(b):
    for f, w, v in _fields(b):
        if f == 1:
            return bytes(v).decode("utf-8", "replace")
        if f == 2:
            return struct.unpack("<f", v)[0]
        if f == 3:
            return struct.unpack("<d", v)[0]
        if f in (4, 5):
            return v - (1 << 64) if v >= (1 << 63) else v
        if f == 6:
            return (v >> 1) ^ -(v & 1)
        if f == 7:
            return bool(v)
    return None


def _geometry(cmds):
    rings, cur, x, y, i, n = [], None, 0, 0, 0, len(cmds)
    while i < n:
        cid, cnt = cmds[i] & 7, cmds[i] >> 3
        i += 1
        if cid == 1 or cid == 2:              # MoveTo / LineTo
            for _ in range(cnt):
                dx, dy = cmds[i], cmds[i + 1]
                i += 2
                x += (dx >> 1) ^ -(dx & 1)
                y += (dy >> 1) ^ -(dy & 1)
                if cid == 1:
                    cur = [(x, y)]
                    rings.append(cur)
                else:
                    cur.append((x, y))
        elif cid == 7:                        # ClosePath
            pass
        else:
            break
    return rings


def decode(data: bytes) -> dict:
    layers = {}
    for f, w, v in _fields(data):
        if f != 3 or w != 2:
            continue
        name, extent, keys, vals, feats = "", 4096, [], [], []
        for f2, w2, v2 in _fields(v):
            if f2 == 1:
                name = bytes(v2).decode("utf-8", "replace")
            elif f2 == 2:
                feats.append(v2)
            elif f2 == 3:
                keys.append(bytes(v2).decode("utf-8", "replace"))
            elif f2 == 4:
                vals.append(_value(v2))
            elif f2 == 5:
                extent = v2
        out = []
        for fb in feats:
            gtype, tags, geom = 0, [], []
            for f3, w3, v3 in _fields(fb):
                if f3 == 2:
                    tags = _packed(v3) if w3 == 2 else tags + [v3]
                elif f3 == 3:
                    gtype = v3
                elif f3 == 4:
                    geom = _packed(v3) if w3 == 2 else geom + [v3]
            out.append({"type": gtype, "tags": {keys[a]: vals[b] for a, b in zip(tags[::2], tags[1::2])},
                        "rings": _geometry(geom)})
        layers[name] = {"extent": extent, "features": out}
    return layers


def ring_area(r):
    """タイル座標（y 下向き）での符号付き面積。外周は正、穴は負"""
    a = 0.0
    for (x0, y0), (x1, y1) in zip(r, r[1:] + r[:1]):
        a += x0 * y1 - x1 * y0
    return a / 2
