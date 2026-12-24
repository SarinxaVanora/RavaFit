"""Optional FFXIV displacement for close-fitting cloth, in game model units."""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import factorized

from surface_distance import closest_surface, crossings


def _cotangent(vertices, faces):
    edges = np.roll(vertices[faces], -1, axis=1) - vertices[faces]
    area = np.linalg.norm(np.cross(edges[:, 0], edges[:, 1]), axis=1)
    if np.any(area <= 1e-12):
        raise ValueError("Degenerate source triangle in clearance solve")
    cot = -np.sum(edges * np.roll(edges, 1, axis=1), axis=2) / area[:, None]
    indices = np.roll(faces, 1, 1).ravel(), np.roll(faces, -1, 1).ravel()
    graph = sparse.csr_matrix((cot.ravel(), indices), shape=(len(vertices),) * 2)
    return sparse.csgraph.laplacian((graph + graph.T) * .5).tocsr()


def _contacts(x, faces, body, floor):
    # A body peak can cut through a face with all its corners outside.
    # For each corner keep the deepest active contact, never sum duplicate hits.
    _, normals, signed, _, _ = closest_surface(x, body)
    depth = np.maximum(floor - signed, 0)
    push = depth[:, None] * normals
    hits = crossings(x[faces], body)
    if len(hits):
        ids = faces[hits[:, 0]].ravel()
        tri = body[hits[:, 1]]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        delta = x[ids].reshape(-1, 3, 3) - tri[:, :1]
        penetration = (.0005 - np.sum(delta * n[:, None], axis=2)).ravel()
        order = np.argsort(penetration)
        active = order[penetration[order] > depth[ids[order]]]
        # NumPy does not define the assignment order for repeated indices.
        _, first = np.unique(ids[active[::-1]], return_index=True)
        deepest = active[::-1][first]
        push[ids[deepest]] = n[deepest // 3] * penetration[deepest, None]
    return push


def source_gap(vertices, faces, raw, source, target, *, fallback=None):
    """Refit from the raw fine result. Only near-body cloth has a gap target."""
    v = np.asarray(vertices, dtype=float)
    x = np.array(raw, dtype=float, copy=True)
    target = np.asarray(target, dtype=float)
    gap = closest_surface(v, source)[3]
    supported = gap < .02
    if not supported.any():
        return x if fallback is None else fallback
    # Preserve local detail relative to a global affine transfer. Regularize
    # edge and curvature changes using the original, undistorted triangles.
    design = np.c_[v, np.ones(len(v))]
    rest = design @ np.linalg.lstsq(design, x, rcond=None)[0]
    lap = _cotangent(v, faces)
    normalized = sparse.diags(1 / np.maximum(lap.diagonal(), 1)) @ lap
    penalty = 5 * normalized.T @ normalized + .2 * lap
    identity = sparse.eye(len(v))
    solve = factorized((identity + penalty).tocsc())
    spread = factorized((identity + .65 * lap).tocsc())
    anchor = penalty @ solve(x + penalty @ rest)
    for _ in range(12):
        closest, normals, signed, distance, _ = closest_surface(x, target)
        desired = np.maximum(.002, np.where(supported, gap, distance))
        change = np.clip(desired - distance, -.01, .01)
        offset = (x - closest) * (change / np.maximum(distance, 1e-20))[:, None]
        behind = signed < 0
        offset[behind] = normals[behind] * (desired - signed)[behind, None]
        x = solve(anchor + (x + offset))
        _, normals, signed, _, _ = closest_surface(x, target)
        x += 2 * spread(np.maximum(.002 - signed[:, None], 0) * normals)

    # Distribute pressure over neighbouring faces before local projection.
    # Smooth only the non-affine deformation. A curvature penalty spreads
    # a single contact without applying a uniform shrink to the sleeve.
    curvature = 60 * normalized.T @ normalized
    pressure = factorized((identity + curvature).tocsc())
    x = rest + pressure(x - rest)
    for _ in range(10):
        push = _contacts(x, faces, target, .002)
        if np.max(np.abs(push)) < 1e-6:
            break
        length = np.linalg.norm(push, axis=1, keepdims=True)
        x += pressure(push * np.minimum(1, .005 / np.maximum(length, 1e-10)))
    for _ in range(5):
        push = _contacts(x, faces, target, .0004)
        if not push.any():
            break
        x += push
    return x
