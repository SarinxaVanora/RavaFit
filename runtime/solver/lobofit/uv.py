"""Construct paired resolutions on the same UV domains.

A retained vertex samples an exact source corner. For the reverse direction
we locate removed samples inside the replacement triangles of their own UV
fan. This works even when unrelated pieces use identical texture coordinates.
"""
import numpy as np


def _det(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _weights(triangles, points):
    a, b, c = triangles.transpose(1, 0, 2)
    d = _det(b-a, c-a)
    offset = points[:, None] - a
    u = _det(offset, c-a) / d
    w = _det(b-a, offset) / d
    return np.stack([1-u-w, u, w], axis=-1)


def _ring(center, incident, faces):
    """Return a closed oriented disk, excluding boundary and nonmanifold fans."""
    links = {}
    for fid in incident[center]:
        face = faces[fid]
        j = face.index(center)
        links[face[j-2]] = (face[j-1], fid)
    if len(links) < 3 or len(links) != len(incident[center]):
        return None
    first = v = min(links)
    ring, ids = [], []
    while v in links:
        ring.append(v)
        v, fid = links.pop(v)
        ids.append(fid)
    if links or v != first:
        return None
    return np.array(ring), ids


def _replacement(center, ring, ids, faces, tex, incident, v):
    # Use per-corner UVs. Even a neighbour on a chart boundary can have
    # multiple UVs globally, but it must have one value inside this fan.
    rows = [faces[i].index(center) for i in ids]
    uv = tex[ids, (np.asarray(rows)+1) % 3]
    if not np.array_equal(np.roll(uv, -1, axis=0), tex[ids, (np.asarray(rows)+2) % 3]):
        return None
    ray = uv - tex[ids[0], rows[0]]
    nxt = np.roll(ray, -1, axis=0)
    areas = _det(ray, nxt)
    if not ((areas > 0).all() or (areas < 0).all()):
        return None
    # Reject fans wrapping around a UV pole more than once.
    if abs(np.arctan2(areas, (ray*nxt).sum(1)).sum()) > 3*np.pi:
        return None
    n = len(ring)
    # Try collapsing to every neighbour. Each legal choice fills exactly the
    # same polygon, with two fewer faces and no new vertices.
    i = np.arange(n)[:, None]
    j = (i + np.arange(1, n-1)) % n
    candidates = np.stack(np.broadcast_arrays(i, j, (j+1) % n), axis=-1)
    a, b, c = uv[candidates].transpose(2, 0, 1, 3)
    valid = (_det(b-a, c-a) * areas[0] > 0).all(1)
    if not valid.any():
        return None
    xyz = v[ring]
    a, b, c = xyz[candidates].transpose(2, 0, 1, 3)
    old = xyz - v[center]
    normal = np.cross(old, np.roll(old, -1, axis=0))
    new = np.cross(b-a, c-a)
    valid &= ((new * normal[j]).sum(2) > 0).all(1)
    # Prefer well-shaped triangles and shorter collapses.
    edge = ((b-a)**2 + (c-a)**2 + (c-b)**2).sum(2)
    quality = np.linalg.norm(new, axis=2) / np.maximum(edge, 1.e-30)
    score = quality.min(1) / np.maximum((old**2).sum(1), 1.e-30)
    for choice in np.argsort(-score, kind='stable'):
        if not valid[choice]:
            continue
        apex = ring[choice]
        # A chord already used outside this patch would become nonmanifold.
        if any(incident[apex] & incident[k] for k in ring[j[choice, 1:]]):
            continue
        tri = candidates[choice]
        return ring[tri], uv[tri]
    return None


def paired_maps(v, f, corners, ratio):
    """Reduce chart interiors. Return coarse connectivity and two sampling maps."""
    faces = f.tolist()
    tex = corners.astype(np.float64, copy=True)
    incident = [set() for _ in v]
    for fid, face in enumerate(faces):
        for k in face:
            incident[k].add(fid)
    source_uv = np.empty((len(v), 2))
    source_uv[f] = tex
    locked = np.zeros(len(v), bool)
    locked[f[(source_uv[f] != tex).any(axis=2)]] = True
    # Track removed samples by their containing triangle, never by a global
    # UV lookup. Samples move only when their containing triangle is replaced.
    owned = [[] for _ in faces]
    weights = np.zeros((len(v), 3))
    count = len(f)
    target = max(8, int(np.ceil(count * ratio)))
    points = v.astype(float)
    while count >= target + 2:
        active = np.array([i for i, star in enumerate(incident) if star and not locked[i]], int)
        if not len(active):
            break
        # Process disjoint vertex stars in ascending local edge length.
        ids = np.array([i for i, face in enumerate(faces) if face])
        current = np.array([faces[k] for k in ids])
        lengths = ((points[current] - points[np.roll(current, 1, axis=1)])**2).sum(2)
        priority = np.full(len(v), np.inf)
        np.minimum.at(priority, current, lengths)
        busy = set()
        for center in active[np.argsort(priority[active], kind='stable')]:
            if center in busy:
                continue
            patch = _ring(center, incident, faces)
            if patch is None:
                continue
            ring, ids = patch
            replacement = _replacement(center, ring, ids, faces, tex, incident, points)
            if replacement is None:
                continue
            new_f, new_t = replacement
            samples = [center] + [q for i in ids for q in owned[i]]
            bary = _weights(new_t, source_uv[samples])
            minimum = bary.min(2)
            if (minimum.max(1) < -1.e-8).any():
                continue
            best = minimum.argmax(1)
            w = bary[np.arange(len(samples)), best].clip(0, 1)
            weights[samples] = w / w.sum(1, keepdims=True)
            for fid in ids:
                for k in faces[fid]:
                    incident[k].remove(fid)
                faces[fid] = []
                owned[fid].clear()
            for fid, face, triangle in zip(ids, new_f.tolist(), new_t):
                faces[fid] = face
                tex[fid] = triangle
                for k in face:
                    incident[k].add(fid)
            for q, pos in zip(samples, best):
                owned[ids[pos]].append(q)
            busy.update(ring)
            count -= 2
            if count < target + 2:
                break
        if not busy:
            break

    kept = np.array([i for i, star in enumerate(incident) if star], int)
    compact = np.full(len(v), -1, dtype=int)
    compact[kept] = np.arange(len(kept))
    coarse = []
    up = np.repeat(compact[:, None], 3, axis=1)
    weights[kept, 0] = 1
    for face, samples in zip(faces, owned):
        if face:
            coarse.append(compact[face])
            up[samples] = coarse[-1]
    down = np.repeat(kept[:, None], 3, axis=1)
    return np.array(coarse), (down, weights[kept]), (up, weights)
