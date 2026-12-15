"""航空写真の道路から、車と路面標示（白線など）を読み取る。

検出は古典的な画像処理（OpenCV）で行う:
  1. OpenStreetMap の車道を写真上に塗って「道路マスク」を作る
  2. 大きなメディアンフィルタで「車がいない路面」を推定し、そこからの差分を取る
  3. 差分の塊のうち、車の大きさ・形（長方形・長さ 3〜13 m・幅 1.4〜3 m）のものを車とする
  4. 明るく細長い成分（トップハット変換）を路面標示とする
  5. 車の部分を周りの路面で埋め（インペイント）、路面のノイズを除いて鮮明化する
"""
from __future__ import annotations

import math

import cv2
import numpy as np

VEHICLE_ROADS = {"motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link",
                 "secondary", "secondary_link", "tertiary", "tertiary_link", "unclassified",
                 "residential", "service", "living_street"}
DEFAULT_W = {"motorway": 11, "trunk": 14, "primary": 13, "secondary": 10, "tertiary": 8,
             "unclassified": 6, "residential": 5, "service": 4, "living_street": 5}


class PixelMap:
    """ローカル座標(m) ⇔ 画像ピクセル"""

    def __init__(self, bounds, w, h):
        self.x0, self.y0, self.x1, self.y1 = bounds
        self.w, self.h = w, h
        self.mpp = (self.x1 - self.x0) / w  # m / px

    def to_px(self, x, y):
        return ((np.asarray(x) - self.x0) / (self.x1 - self.x0) * self.w,
                (self.y1 - np.asarray(y)) / (self.y1 - self.y0) * self.h)

    def to_local(self, u, v):
        return (self.x0 + np.asarray(u) / self.w * (self.x1 - self.x0),
                self.y1 - np.asarray(v) / self.h * (self.y1 - self.y0))


def road_mask(pm: PixelMap, roads):
    """roads: [(pts[(x,y)...], width_m)] → uint8 マスク(255=車道)"""
    m = np.zeros((pm.h, pm.w), np.uint8)
    for pts, w in roads:
        u, v = pm.to_px([p[0] for p in pts], [p[1] for p in pts])
        poly = np.stack([u, v], -1).round().astype(np.int32)
        cv2.polylines(m, [poly], False, 255, max(1, int(round(w / pm.mpp))), cv2.LINE_AA)
    return (m > 127).astype(np.uint8) * 255


def _rect_info(rect, mpp):
    (cx, cy), (a, b), ang = rect
    if a >= b:
        length, width, theta = a, b, ang
    else:
        length, width, theta = b, a, ang + 90
    return cx, cy, length * mpp, width * mpp, math.radians(theta)


def _road_angle_diff(u, v, ang, segs, maxd):
    """(u,v) 付近の道路区間の向きと ang の最小角度差（0〜π/2）。近くに道路がなければ None"""
    if segs is None or not len(segs):
        return 0.0
    ax, ay, bx, by = segs.T
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy + 1e-9
    t = np.clip(((u - ax) * dx + (v - ay) * dy) / L2, 0, 1)
    d = np.hypot(ax + t * dx - u, ay + t * dy - v)
    near = d < maxd
    if not near.any():
        return None
    sa = np.arctan2(dy[near], dx[near])
    diff = np.abs((ang - sa + np.pi / 2) % np.pi - np.pi / 2)
    return float(diff.min())


class _SegIndex:
    """道路の区間を格子に分けて持つ。ある点の近くの区間だけを素早く取り出す（広い地図で遅くならないように）"""

    def __init__(self, segs, cell=64.0):
        self.segs, self.cell, self.g = segs, cell, {}
        ax, ay, bx, by = segs.T
        x0 = np.floor(np.minimum(ax, bx) / cell).astype(int)
        x1 = np.floor(np.maximum(ax, bx) / cell).astype(int)
        y0 = np.floor(np.minimum(ay, by) / cell).astype(int)
        y1 = np.floor(np.maximum(ay, by) / cell).astype(int)
        for i in range(len(segs)):
            for gx in range(x0[i], x1[i] + 1):
                for gy in range(y0[i], y1[i] + 1):
                    self.g.setdefault((gx, gy), []).append(i)

    def near(self, u, v, maxd):
        r = int(math.ceil(maxd / self.cell))
        gx, gy = int(u // self.cell), int(v // self.cell)
        ids = set()
        for ix in range(gx - r, gx + r + 1):
            for iy in range(gy - r, gy + r + 1):
                ids.update(self.g.get((ix, iy), ()))
        return self.segs[sorted(ids)] if ids else self.segs[:0]


def detect(img_rgb: np.ndarray, mask: np.ndarray, mpp: float, segs=None, exclude=None):
    """→ (cars, markings, car_mask, crosswalk_mask)
    segs:    道路の区間 (N,4) [u0,v0,u1,v1]（ピクセル）。向きの判定に使う
    exclude: 解析しない領域（線路など）のマスク
    cars:     [{"u","v","length","width","angle","color"}]  (angle: 画像座標の長辺方向, rad)
    markings: [{"u","v","length","width","angle","color"}]
    """
    idx = _SegIndex(np.asarray(segs, np.float64)) if segs is not None and len(segs) else None

    def angle_diff(u, v, ang, maxd):
        if idx is None:
            return 0.0
        near = idx.near(u, v, maxd)
        return _road_angle_diff(u, v, ang, near, maxd) if len(near) else None

    Hh, Ww = mask.shape[:2]
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[..., 0]
    # 車のいない路面の推定（車より大きい窓のメディアン）
    k = int(round(9.0 / mpp)) | 1
    small = cv2.resize(img_rgb, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    bg = cv2.medianBlur(small, max(3, (k // 2) | 1))
    bg = cv2.resize(bg, (img_rgb.shape[1], img_rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
    bg_lab = cv2.cvtColor(bg, cv2.COLOR_RGB2LAB).astype(np.float32)
    dL = L - bg_lab[..., 0]
    dC = np.hypot(lab[..., 1] - bg_lab[..., 1], lab[..., 2] - bg_lab[..., 2])
    if exclude is not None:
        mask = np.where(exclude > 0, 0, mask).astype(np.uint8)
    road = mask > 0
    inner = cv2.erode(mask, np.ones((3, 3), np.uint8), iterations=int(round(0.8 / mpp))) > 0

    # ---- 路面標示: 明るく細い成分（白線・横断歩道・停止線）
    kt = int(round(1.6 / mpp)) | 1
    tophat = cv2.morphologyEx(L, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kt, kt)))
    yellowish = (lab[..., 2] - bg_lab[..., 2]) > 10
    mark = (((tophat > 16) & (dC < 22)) | ((tophat > 10) & yellowish)) & inner

    # ---- 車: 路面との差が大きい塊（明るい車・暗い車・色の付いた車）
    diff = ((np.abs(dL) > 20) | (dC > 16)) & road
    dm = diff.astype(np.uint8) * 255
    # 細い白線を除いて車らしい太さの塊だけ残す
    ko = max(3, int(round(1.1 / mpp)) | 1)
    dm = cv2.morphologyEx(dm, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ko, ko)))
    dm = cv2.morphologyEx(dm, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    cars, car_mask = [], np.zeros_like(mask)
    contours, _ = cv2.findContours(dm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        area = cv2.contourArea(c) * mpp * mpp
        if area < 3.5 or area > 45:
            continue
        rect = cv2.minAreaRect(c)
        cx, cy, length, width, ang = _rect_info(rect, mpp)
        fill = area / max(length * width, 1e-6)
        if not (2.9 <= length <= 13.0 and 1.3 <= width <= 3.2 and length / width >= 1.25 and fill >= 0.55):
            continue
        if not inner[int(min(max(cy, 0), mask.shape[0] - 1)), int(min(max(cx, 0), mask.shape[1] - 1))]:
            continue
        ad = angle_diff(cx, cy, ang, 12 / mpp)
        if ad is None or (ad > math.radians(28) and ad < math.radians(62)):
            continue  # 道路の向きとも直交方向とも合わない塊（影・ゴミ）は除外
        # 車体色: 中央付近で、影（暗すぎる画素）を除いた中央値（車の周りだけを切り出して調べる）
        shrunk = ((cx, cy), (rect[1][0] * 0.6, rect[1][1] * 0.6), rect[2])
        bp = cv2.boxPoints(shrunk).astype(np.int32)
        bx0, by0 = max(int(bp[:, 0].min()), 0), max(int(bp[:, 1].min()), 0)
        bx1, by1 = min(int(bp[:, 0].max()) + 1, Ww), min(int(bp[:, 1].max()) + 1, Hh)
        if bx1 <= bx0 or by1 <= by0:
            continue
        box = np.zeros((by1 - by0, bx1 - bx0), np.uint8)
        cv2.fillPoly(box, [bp - np.array([bx0, by0], np.int32)], 255)
        px = img_rgb[by0:by1, bx0:bx1][box > 0]
        if len(px) == 0:
            continue
        lum = px.mean(1)
        sel = px[lum >= np.percentile(lum, 35)] if len(px) > 6 else px
        color = np.median(sel, 0).astype(int).tolist()
        cars.append({"u": float(cx), "v": float(cy), "length": float(length), "width": float(width),
                     "angle": float(ang), "color": color})
        grow = ((cx, cy), (rect[1][0] + 1.6 / mpp, rect[1][1] + 1.6 / mpp), rect[2])  # 影も含めて消す
        cv2.fillPoly(car_mask, [cv2.boxPoints(grow).astype(np.int32)], 255)

    # 横断歩道: 白く広い領域（縞は写真の解像度では潰れて白い面に見える）
    # 背景は「周囲 30 m 程度の路面の平均明るさ」（横断歩道は 9 m 窓より大きいため）
    rf = road.astype(np.float32)
    sig = 12.0 / mpp
    bigL = cv2.GaussianBlur(L * rf, (0, 0), sig) / (cv2.GaussianBlur(rf, (0, 0), sig) + 1e-3)
    chroma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
    white = ((L - bigL > 22) & (chroma < 18) & road).astype(np.uint8) * 255
    kc = max(3, int(round(1.2 / mpp)) | 1)
    white = cv2.morphologyEx(white, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kc, kc)))
    white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kc, kc)))
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(white, 8)
    keep = stats[:, cv2.CC_STAT_AREA] * mpp * mpp >= 8
    keep[0] = False
    cross_mask = (keep[lbl] * 255).astype(mask.dtype)
    cross_mask &= ~car_mask

    # 路面標示の成分 → 向き付き長方形
    mark &= ~(cv2.dilate(car_mask, np.ones((3, 3), np.uint8)) > 0)
    mark &= ~(cross_mask > 0)
    mm = mark.astype(np.uint8) * 255
    mm = cv2.morphologyEx(mm, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    markings = []
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(mm, 8)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] * mpp * mpp < 0.25:
            continue
        ys, xs = np.nonzero(lbl[stats[i, 1]:stats[i, 1] + stats[i, 3], stats[i, 0]:stats[i, 0] + stats[i, 2]] == i)
        pts = np.stack([xs + stats[i, 0], ys + stats[i, 1]], -1).astype(np.float32)
        rect = cv2.minAreaRect(pts)
        cx, cy, length, width, ang = _rect_info(rect, mpp)
        length += mpp
        width += mpp
        area = len(pts) * mpp * mpp
        if length < 1.2 or width > 0.9 or length / width < 3.0 or area / (length * width) < 0.45:
            continue  # 細長くないもの・太すぎるものは標示ではない
        ad = angle_diff(cx, cy, ang, 10 / mpp)
        if ad is None or (ad > math.radians(10) and ad < math.radians(78)):
            continue  # 道路と平行（区画線）か直交（停止線）のものだけ
        col = img_rgb[pts[:, 1].astype(int), pts[:, 0].astype(int)]
        yellow = np.median(lab[pts[:, 1].astype(int), pts[:, 0].astype(int), 2] - 128) > 12
        markings.append({"u": float(cx), "v": float(cy), "length": float(length),
                         "width": float(max(width, 0.15)), "angle": float(ang),
                         "color": [235, 190, 60] if yellow else [242, 242, 238]})
    return cars, markings, car_mask, cross_mask


def deblur(img_rgb: np.ndarray, sigma: float = 0.85, iters: int = 10, strength: float = 0.75):
    """Richardson-Lucy 逆畳み込みで、撮影・縮小時のぼけ（ガウスぼけと仮定）を戻す。
    JPEG ノイズの増幅を抑えるため、反復回数は少なめにして元画像と混ぜる。"""
    f = img_rgb.astype(np.float32) / 255.0 + 1e-3
    est = f.copy()
    for _ in range(iters):
        conv = cv2.GaussianBlur(est, (0, 0), sigma)
        est *= cv2.GaussianBlur(f / (conv + 1e-4), (0, 0), sigma)
        est = np.clip(est, 0, 1.2)
    out = f * (1 - strength) + est * strength
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)


def clean_road(img_rgb: np.ndarray, mask: np.ndarray, car_mask: np.ndarray, mpp: float):
    """車を消して（インペイント）、路面のノイズを抑え、くっきりさせた画像を返す。"""
    out = img_rgb.copy()
    if car_mask.any():
        out = cv2.inpaint(out, car_mask, max(3, int(round(1.5 / mpp))), cv2.INPAINT_TELEA)
    # 路面: エッジを保ったまま平滑化 → 局所コントラスト強調（白線・路面のメリハリ）
    smooth = cv2.bilateralFilter(out, 9, 34, 6)
    smooth = cv2.bilateralFilter(smooth, 5, 20, 3)
    lab = cv2.cvtColor(smooth, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(16, 16))
    lab[..., 0] = clahe.apply(lab[..., 0])
    enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    blur = cv2.GaussianBlur(enhanced, (0, 0), 1.6)
    enhanced = cv2.addWeighted(enhanced, 1.6, blur, -0.6, 0)
    a = cv2.GaussianBlur((mask > 0).astype(np.float32), (0, 0), 1.5 / mpp)[..., None]
    return (out * (1 - a) + enhanced * a).clip(0, 255).astype(np.uint8)


def debug_overlay(img_rgb, mask, cars, markings, mpp, cross_mask=None):
    vis = img_rgb.copy()
    if cross_mask is not None:
        vis[cross_mask > 0] = (vis[cross_mask > 0] * 0.4 + np.array([255, 0, 255]) * 0.6).astype(np.uint8)
    tint = vis.copy()
    tint[mask > 0] = (tint[mask > 0] * 0.6 + np.array([0, 80, 160]) * 0.4).astype(np.uint8)
    vis = cv2.addWeighted(vis, 0.5, tint, 0.5, 0)
    for m in markings:
        _draw_rect(vis, m, (255, 255, 0), 1, mpp)
    for c in cars:
        _draw_rect(vis, c, (255, 0, 0), 2, mpp)
    return vis


def _draw_rect(img, d, col, th, mpp):
    L, W = d["length"], d["width"]
    pts = cv2.boxPoints(((d["u"], d["v"]), (L / mpp, W / mpp), math.degrees(d["angle"]))).astype(np.int32)
    cv2.polylines(img, [pts], True, col, th)


def detect_trees(img, mpp, exclude=None):
    """航空写真から樹冠を読み取る。返り値: [(u, v, 半径px)]
    緑の度合い（2G-R-B）が高く、きめが粗い（芝生のように滑らかでない）ところを樹冠とみなし、
    距離変換の極大点を 1 本の木の中心にする。"""
    f = img.astype(np.float32)
    R, G, B = f[..., 0], f[..., 1], f[..., 2]
    exg = 2 * G - R - B
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    k = max(int(round(1.6 / mpp)) | 1, 3)
    mu = cv2.blur(gray, (k, k))
    sd = np.sqrt(np.maximum(cv2.blur(gray * gray, (k, k)) - mu * mu, 0))
    # 木陰の濃い緑も拾う（明るさが低く、緑が勝つ）
    canopy = ((exg > 14) & (sd > 7.5)) | ((exg > 8) & (gray < 70) & (G > R + 4) & (sd > 5))
    canopy = canopy.astype(np.uint8)
    if exclude is not None:
        canopy[exclude > 0] = 0
    r1 = max(int(round(0.8 / mpp)), 1)
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r1 + 1, 2 * r1 + 1))
    canopy = cv2.morphologyEx(canopy, cv2.MORPH_OPEN, ker)
    canopy = cv2.morphologyEx(canopy, cv2.MORPH_CLOSE, ker)
    dt = cv2.distanceTransform(canopy, cv2.DIST_L2, 5)
    md = max(int(round(3.2 / mpp)), 2)              # 木と木の最小間隔 約 3.2 m
    mx = cv2.dilate(dt, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * md + 1, 2 * md + 1)))
    peak = (dt >= mx - 1e-3) & (dt * mpp >= 1.1)
    vs, us = np.nonzero(peak)
    out, taken = [], np.zeros_like(canopy)
    for i in np.argsort(-dt[vs, us]):
        u, v = int(us[i]), int(vs[i])
        if taken[v, u]:
            continue
        r = float(dt[v, u])
        out.append((u, v, r))
        cv2.circle(taken, (u, v), int(max(r * 0.8, md)), 1, -1)
    return out
