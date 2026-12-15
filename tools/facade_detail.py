"""LOD2 の窓の UV に沿って、窓台・方立・庇と屋上設備を組み立てる。"""
import numpy as np

from facade import SOLID
from tm3d import LAYER_BUILDING, Mesh


def _boxes(center, normal, width, depth, height, color, fid, closed=False):
    """複数の直方体をまとめて作る。壁に埋まる裏面は省略する。"""
    n = np.column_stack((normal[:, :2], np.zeros(len(center))))
    t = np.column_stack((-n[:, 1], n[:, 0], n[:, 2]))
    z = np.array([0, 0, 1.])
    a, b = t * (np.asarray(width).reshape(-1, 1)/2), n * (np.asarray(depth).reshape(-1, 1)/2)
    h = z * (np.asarray(height).reshape(-1, 1)/2)
    bottom = np.stack([center-a-b, center+a-b, center+a+b, center-a+b], axis=1) - h[:, None]
    corners = np.concatenate([bottom, bottom + 2*h[:, None]], axis=1)
    faces = [[3,2,6,7], [7,6,5,4], [0,1,2,3], [0,3,7,4], [2,1,5,6], [1,0,4,5]]
    nf = 6 if closed else 5
    normals = np.stack([n, np.broadcast_to(z,n.shape), np.broadcast_to(-z,n.shape), -t, t, -n], axis=1)
    albedo = np.broadcast_to(color, (len(center), 3))[:, None, :] * np.array([1,1.08,.72,.91,.91,.95])[None,:,None]
    colors = np.full((len(center), nf, 4), SOLID, dtype='u1')
    colors[:,:,:3] = np.clip(albedo[:,:nf], 0, 255)
    return (corners[:, faces[:nf]].reshape(-1,3).astype('f4'),
            np.repeat(normals[:,:nf].reshape(-1,3), 4, axis=0).astype('f4'),
            np.repeat(colors.reshape(-1,4), 4, axis=0), np.repeat(fid, 4*nf))


def _cut(p, values, horizontal):
    """三角形と整数の UV 等値線の交差。L 字壁や屋上の段差を長方形で塞がない。"""
    order = values.argsort(axis=1)
    v = np.take_along_axis(values, order, axis=1)
    start = np.floor(v[:, 0] + .002).astype(int) + 1
    count = np.clip(np.ceil(v[:,2] - .002).astype(int) - start, 0, 128)
    i = np.repeat(np.arange(len(p)), count)
    line = start[i] + np.arange(len(i)) - (count.cumsum()-count)[i]
    mid = (line > v[i,1]).astype(int)

    def interp(j, k):
        x, y = v[i,j], v[i,k]
        a, b = p[i,order[i,j]], p[i,order[i,k]]
        return a + (b-a) * ((line-x)/(y-x))[:,None]

    a, b = interp(0,2), interp(mid,mid+1)
    length = np.linalg.norm(b-a, axis=1)
    keep = (length > .025) & (line >= 1)
    if not horizontal:
        keep &= np.abs(b[:,2]-a[:,2]) > .997 * length
    return i[keep], line[keep], a[keep], b[keep]


def _sections(p, uv, n, ids, sill, horizontal):
    # 三角形をまたぐ線分は、同じ建物・同じ向きで端点が重なるものだけつなぐ。
    v = uv[:,:,1] - sill[:,None] if horizontal else uv[:,:,0]
    i, line, a, b = _cut(p, v, horizontal)
    if horizontal:
        flip = (b[:,1]-a[:,1])*n[i,0] < (b[:,0]-a[:,0])*n[i,1]
    else:
        flip = b[:,2] < a[:,2]
    a[flip], b[flip] = b[flip], a[flip].copy()
    keys = np.column_stack((ids[i], line, np.rint(n[i,:2]*100))).astype('i4')
    starts = np.column_stack((keys, np.rint(a*100).astype('i4')))
    ends = np.column_stack((keys, np.rint(b*100).astype('i4')))
    # 端点をキーにたどる。配列の順番は面の作成順と無関係。
    lookup = {row.tobytes(): j for j, row in enumerate(starts)}
    tail = np.array([lookup.get(row.tobytes(), -1) for row in ends], dtype=int)
    first = np.ones(len(i), bool)
    first[tail[tail >= 0]] = False
    head = np.flatnonzero(first)
    last = head.copy()
    for _ in range(64):
        more = tail[last] >= 0
        if not more.any():
            break
        last[more] = tail[last[more]]
    return i[head], line[head], a[head], b[last]


def _fit_floors(m, styles, classes):
    """最も長い水平な軒で窓が切れている棟だけ、階高を少し直して四面をそろえる。"""
    tri = m.indices.reshape(-1, 3)
    window = m.colors[:, 3] == 255
    tri = tri[window[tri[:,0]]]
    if not len(tri):
        return
    j = np.argsort(m.positions[tri, 2], axis=1)
    low, a, b = np.take_along_axis(tri, j, axis=1).T
    span = np.linalg.norm(m.positions[a,:2]-m.positions[b,:2], axis=1)
    height = m.uvs[b,1]
    top = (np.abs(m.positions[a,2]-m.positions[b,2]) < .075) & (span > 4)
    top &= (height > 2.6) & (height-m.uvs[low,1] > 1.4)
    edges = np.flatnonzero(top)
    order = edges[np.argsort(-span[edges])]
    ids, first = np.unique(m.features[b[order]], return_index=True)
    v = height[order[first]]
    frac = v-np.floor(v)
    adjust = (frac > styles[ids,2]) & (frac < styles[ids,3]) & (classes[ids] != 8)
    factor = np.ones(len(styles), 'f4')
    factor[ids[adjust]] = np.clip(np.rint(v[adjust])/v[adjust], .88, 1.12)
    m.uvs = m.uvs.copy()
    m.uvs[window,1] *= factor[m.features[window]]


def _facades(m, styles, classes, pieces, changed):
    tri = m.indices.reshape(-1,3)
    keep = (m.colors[tri[:,0],3] == 255) & (np.abs(m.normals[tri[:,0],2]) < .005)
    tri = tri[keep]
    if not len(tri):
        return
    ids = m.features[tri[:,0]]
    st = styles[ids]
    p = m.positions[tri].astype(float)
    n = m.normals[tri[:,0]].astype(float)
    n[:,2] = 0
    n /= np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1.e-9)
    uv = m.uvs[tri].astype(float)
    cls = classes[ids]
    curtain = st[:,1]-st[:,0] > .95
    # 吹き抜け・倉庫・小屋は店舗の庇を付けない。建物ごとに金属・外壁と同系色の見切りを選ぶ。
    commercial = np.isin(cls, (1,2,3,6,7,9))
    metal = np.where((st[:,11] > .4)[:,None], [149,158,162], [68,78,85])
    stone = np.clip(m.colors[tri[:,0],:3]*1.08 + 8, 96, 244)
    finish = np.where((curtain | (ids % 3 == 0))[:,None], metal, stone)
    for horizontal in (True, False):
        i, line, a, b = _sections(p, uv, n, ids, st[:,2], horizontal)
        length = np.linalg.norm(a-b,axis=1)
        if horizontal:
            # ガラスのすぐ下の水切り。住宅の腰壁はベランダの床板を張り出す。
            bal = (cls[i] == 4) & (st[i,10] == 4) & (length > 3.6)
            shop = commercial[i] & (line == 1) & (length > 5) & ~curtain[i] & (ids[i]%3 != 1)
            width = length - .13
            height = np.where(bal, .19, np.where(shop, .24, .106))
            depth = np.where(bal, .66, np.where(shop, .76, np.where(curtain[i], .09, .16)))
            ok = (length > 1.85) & (cls[i] != 8) & (st[i,9] > 0)
            offset = -.035-height*.5
            # 店先のひさしは 2 階の窓台から階の境界に下げる
            offset -= np.where(shop, st[i,2]*st[i,9], 0)
            color = np.where(shop[:,None], metal[i], finish[i])
        else:
            # 連窓には細い方立、オフィス・ホテルには一部の柱間に縦のリブ。
            rib = commercial[i] & ((line + ids[i]) % 2 == 0) & (ids[i] % 3 == 1)
            ok = (curtain[i] | rib | (commercial[i] & (st[i,0] < .06))) & (length > 4.5)
            width = np.where(rib, .26, .104)
            height = length - .17
            depth = np.where(rib, .225, .119)
            offset = 0
            color = np.where(rib[:,None], stone[i], metal[i])
        if not ok.any():
            continue
        center = (a+b)/2 + n[i]*(depth/2-.015)[:,None]
        center[:,2] += offset
        pieces.append(_boxes(center[ok], n[i[ok]], width[ok], depth[ok], height[ok], color[ok], ids[i[ok]]))
        changed.update(np.unique(ids[i[ok]]).tolist())


def _equipment(m, skip, pieces, changed):
    # 屋上に既にある塔屋や突起を避けるため、最上面の平らで大きな三角形だけを使う。
    tri = m.indices.reshape(-1,3)
    top = np.full(int(m.features.max())+1, -np.inf)
    np.maximum.at(top, m.features, m.positions[:,2])
    fid = m.features[tri[:,0]]
    flat = (m.normals[tri[:,0],2] > .999) & (m.positions[tri,2].min(1) > top[fid]-.07)
    keep = flat & ~np.isin(fid, skip) & (top[fid] > 11)
    p = m.positions[tri[keep]].astype(float)
    if not len(p):
        return 0
    a,b,c = p.transpose(1,0,2)
    area2 = np.linalg.norm(np.cross(b-a,c-a),axis=1)
    edges = np.roll(p,1,axis=1) - np.roll(p,-1,axis=1)
    lengths = np.linalg.norm(edges,axis=2)
    perimeter = np.maximum(lengths.sum(1),.001)
    # 内接円の中に機器と架台を収める。各棟で最も広い場所を 1 つ選ぶ。
    r = area2/perimeter
    order = np.argsort(-r)
    _, first = np.unique(fid[keep][order], return_index=True)
    j = order[first]
    j = j[r[j]>1.95]
    if not len(j):
        return 0
    center = (p[j]*lengths[j,:,None]).sum(1) / perimeter[j,None]
    n = edges[j,lengths[j].argmax(1)]
    n[:,2] = 0
    n /= np.linalg.norm(n,axis=1,keepdims=True)
    tangent = np.column_stack((-n[:,1],n[:,0],n[:,2]))
    ids = fid[keep][j]
    def unit(x,z,w,d,h,color):
        pieces.append(_boxes(center + tangent*x + [0,0,z+h/2], n,w,d,h,color,ids,True))
    unit(0,-.085,3.08,1.67,.25,[91,94,96])
    for x in (-.73,.73):
        unit(x,.16,1.38,1.34,1.08,[177,181,177])
        unit(x,1.24,1.45,1.43,.12,[221,220,208])
        unit(x,1.36,1.1,1.09,.05,[58,66,67])
        for dx in (-.41,-.21,0,.21,.41):
            unit(x+dx,1.41,.043,1.1,.026,[151,154,149])
    changed.update(ids.tolist())
    return len(j)


def build(meshes, features):
    """地図の既存の窓に位置を合わせる。独自の窓割りを持つランドマークは対象外。"""
    stats = {"buildings": 0, "roof_units": 0, "triangles": 0}
    if not meshes:
        return [], stats
    size = max(int(m.features.max()) for m in meshes) + 1
    styles, classes = np.zeros((size,12)), np.zeros(size,int)
    for f in features:
        if f.get("facade") and f["id"] < size:
            fid = f["id"]
            st = f["facade"]
            cls = int(f.get("light") or 0)
            # 昼のガラスが黒くつぶれやすい大きな連窓は、写真の色に薄い青緑を加える。
            if cls in (1,2,3,6,7,9) and st[1]-st[0] > .84:
                mix = .26 + .23*((fid*37) % 17)/16
                glass = np.array([.17, .29, .35]) if fid % 2 else np.array([.19, .29, .30])
                st[4:7] = ((1-mix)*np.array(st[4:7])+mix*glass).round(4).tolist()
            styles[fid] = st
            classes[fid] = cls
    out, changed = [], set()
    for m in meshes:
        pieces = []
        _fit_floors(m, styles, classes)
        _facades(m, styles, classes, pieces, changed)
        skip = np.unique(m.features[m.colors[:,3] < 171])
        stats["roof_units"] += _equipment(m, skip, pieces, changed)
        if pieces:
            p, n, c, f = [np.concatenate(parts) for parts in zip(*pieces)]
            idx = np.arange(0,len(p),4,dtype='u4')[:,None] + np.array([0,1,2,0,2,3], 'u4')
            stats["triangles"] += idx.size//3
            out.append(Mesh(f"外装 {len(out)}", LAYER_BUILDING, p, idx.ravel(), n, c, None, f))
    stats["buildings"] = len(changed)
    return out, stats
