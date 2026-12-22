"""Experimental FFXIV assembly displacement, separate from the LoBoFit optimizer."""
from itertools import product

import numpy as np
from scipy import sparse

from surface_distance import closest_surface, crossings


def _basis(vertices, spacing):
    """Quadratic B-spline weights for the 27 neighbouring grid nodes."""
    q = (vertices - vertices.min(0)) / spacing
    centre = np.floor(q + .5).astype(np.int64)
    d = q - centre
    axis = np.stack([.5 * (.5 - d)**2, .75 - d*d, .5 * (.5 + d)**2], axis=2)
    shape = centre.max(0) + 3
    stride = np.array([shape[1] * shape[2], shape[2], 1])
    offsets = np.array(list(product(range(3), repeat=3)))
    ids = (centre @ stride)[:, None] + (offsets @ stride)[None, :]
    weights = np.prod(axis[:, np.arange(3)[:, None], offsets.T], axis=1)
    # Index only occupied nodes. All pieces use the same field.
    _, cols = np.unique(ids, return_inverse=True)
    rows = np.repeat(np.arange(len(vertices)), len(offsets))
    return sparse.csr_matrix((weights.ravel(), (rows, cols.ravel())))


def _limit(delta, distance, gain=1.):
    length = np.linalg.norm(delta, axis=1, keepdims=True)
    return delta * np.minimum(gain, distance / np.maximum(length, 1e-12))


def _transfer(v, area, guides):
    # Retain the original offsets of trim and loose parts. Fit the low
    # frequencies of the raw LoBoFit result instead of matching each vertex.
    z = np.c_[v, np.ones(len(v))]
    count = len(guides)
    w = np.sqrt(area[:count, None])
    transform, _, rank, _ = np.linalg.lstsq(z[:count] * w, guides * w, rcond=None)
    if rank < 4 or np.linalg.det(transform[:3]) <= 0:
        raise ValueError("Assembly guides must determine a positive 3D transform")
    x = z @ transform
    for _ in range(18):
        basis = _basis(x, .21)
        scatter = basis[:count].T.tocsr() @ sparse.diags(area[:count])
        mass = scatter @ np.ones(count)
        delta = (scatter @ (guides - x[:count])) / np.maximum(mass[:, None], 1e-12)
        x += basis @ _limit(delta, .22 * .21, .4)
    return x


def _pressure(x, faces, body, normals, signed, clearance, query):
    push = normals * np.maximum(clearance - signed, 0)[:, None]
    hits = crossings(x[faces], body)
    if len(hits):
        # Sample cut triangle interiors even when all three corners are clear.
        f = faces[np.unique(hits[:, 0])]
        mid = (x[f] + x[f[:, [1, 2, 0]]]) * .5
        samples = np.concatenate([mid, x[f].mean(1)[:, None, :]], axis=1)
        _, n, s, _, _ = query(samples.reshape(-1, 3), body)
        k = s.reshape(-1, 4).argmin(1) + 4 * np.arange(len(f))
        depth = np.clip(clearance - s[k], .001, .01)
        # Keep the strongest face pressure per vertex, independent of the
        # number of incident triangles. Resolve ties by face order.
        order = np.argsort(-depth, kind='stable')
        indices, first = np.unique(f[order].ravel(), return_index=True)
        chosen = order[first // 3]
        push[indices] = n[k[chosen]] * depth[chosen, None]
    return push


def _relax(x, area, faces, gap, body, change, query=closest_surface):
    spacing_floor = .001 + .002 * change
    push_floor = .0007 + .0013 * change
    clearance = .0005 + .001 * change
    # The first pass recovers close-fitting gaps. The second pass only
    # relieves pressure, including triangle cuts between clear corners.
    for recover_gap, spacing, steps in ((True, .055, 20), (False, .032, 22)):
        for step in range(steps):
            if step % 3 == 0:
                basis = _basis(x, spacing)
                scatter = basis.T.tocsr() @ sparse.diags(area)
                mass = scatter @ np.ones(len(x))
            q, normals, signed, distance, _ = query(x, body)
            if recover_gap:
                relative = 1 - np.maximum(spacing_floor, gap) / np.maximum(distance, 1e-10)
                pull = (q - x) * relative[:, None]
                pull[gap > .02] = 0
                push = normals * np.maximum(push_floor - signed, 0)[:, None]
                motion = np.where((signed < push_floor)[:, None], push, .4 * pull)
                weight, limit = mass, .18
            else:
                motion = _pressure(x, faces, body, normals, signed, clearance, query)
                active = np.linalg.norm(motion, axis=1) > .00001
                if not active.any():
                    break
                weight, limit = np.maximum(scatter @ active, .2 * mass), .15
            delta = (scatter @ motion) / np.maximum(weight[:, None], 1e-12)
            x += basis @ _limit(delta, limit * spacing)

    # Residual crossings get a local field update, still shared by all layers.
    for _ in range(15):
        hits = crossings(x[faces], body)
        if not len(hits):
            break
        ids = np.unique(faces[hits[:, 0]])
        _, n, s, _, _ = query(x[ids], body)
        basis = _basis(x, .025)
        scatter = basis[ids].T.tocsr()
        delta = scatter @ (np.maximum(.001, .001 - s[:, None]) * n)
        weight = scatter @ np.ones(len(ids))
        x += basis @ (delta / np.maximum(1, weight)[:, None])


def _body_change(support, target_body):
    # Compare the surfaces under this garment, even when topology differs.
    # Use the same distance scale as the close-fitting region in _relax.
    distances = closest_surface(support, target_body)[3]
    return min(1., float(np.median(distances)) / .02)


def assemble(vertices, faces, raw_guides, source_body, target_body, *, adaptive=False, overlay=None):
    """Use a prefix of fitted layers to carry the entire source assembly."""
    if not 1 <= len(raw_guides) <= len(vertices) or len(vertices) != len(faces):
        raise ValueError("Expected one or more assembly guides and matching meshes")
    if any(x.shape != v.shape for x, v in zip(raw_guides, vertices)):
        raise ValueError("Guide vertices do not match the source layer")
    offsets = np.cumsum([0] + [len(v) for v in vertices[:-1]])
    f = np.vstack([part + start for part, start in zip(faces, offsets)])
    v = np.vstack(vertices).astype(float)
    a, b, c = v[f].transpose(1, 0, 2)
    size = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    area = np.bincount(f.ravel(), weights=np.repeat(size, 3), minlength=len(v))
    guides = np.vstack(raw_guides).astype(float)
    x = _transfer(v, area, guides)
    support, _, _, gap, _ = closest_surface(v, source_body)
    change = _body_change(support, target_body) if adaptive else 1.
    if change < 1.:
        x = v + change * (x - v)
    _relax(x, area, f, gap, target_body, change, overlay or closest_surface)
    if overlay is not None:
        # A cut can persist on the far side of a curled rim. Resolve these
        # against the complete mesh, moving along the underlying surface normal.
        for _ in range(24):
            stored = x.astype(np.float32).astype(float)
            cuts = crossings(stored[f], target_body)
            if not len(cuts):
                break
            ids = np.unique(f[cuts[:, 0]])
            normals = closest_surface(x[ids], overlay.backing)[1]
            basis = _basis(x, .025)
            scatter = basis[ids].T.tocsr()
            weight = scatter @ np.ones(len(ids))
            x += basis @ ((scatter @ (.004 * normals)) / np.maximum(1, weight)[:, None])
        # Keep the original solution if either surface is breached.
        stored = x.astype(np.float32).astype(float)
        if (len(crossings(stored[f], target_body, first=True))
                or (closest_surface(stored, overlay.backing)[2] < -1e-5).any()):
            return assemble(vertices, faces, raw_guides, source_body, target_body, adaptive=adaptive)
    if not np.isfinite(x).all():
        raise FloatingPointError("Non-finite assembly output")
    return np.split(x.astype(np.float32), offsets[1:])
