"""Build sampling tables for GLBs which lack the reference data's two authored resolutions."""
from collections import defaultdict

import numpy as np
import open3d as o3d
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from final_geometry_review import _nonadjacent
from .solve import Layer, Sampling


def _components(count, edges):
    i, j = edges.T
    adjacency = coo_matrix((np.ones(len(i)), (i, j)), shape=(count, count))
    return connected_components(adjacency, directed=False)[1]


def indexed_surface(vertices, triangles):
    """Recover UV seams by opposite edge pairs. Keep disconnected vertex fans separate.

    Return face-corner correspondence for inspection even when the raw model
    has several chart vertices at a single location or a nonmanifold vertex.
    """
    v = np.asarray(vertices, dtype=np.float32)
    f = np.asarray(triangles)
    if (v.ndim != 2 or v.shape[1] != 3 or not np.isfinite(v).all() or not len(f)
            or f.ndim != 2 or f.shape[1] != 3 or f.dtype.kind not in "iu"
            or f.min() < 0 or f.max() >= len(v)):
        raise ValueError("Invalid garment triangles")
    coords = np.unique(v, axis=0, return_inverse=True)[1].reshape(-1)
    valid = (np.diff(np.sort(coords[f], axis=1), axis=1) > 0).all(1)
    if not valid.any():
        raise ValueError("No usable garment triangles")
    active = f[valid]
    edges = defaultdict(list)
    for i, row in enumerate(active):
        for j in range(3):
            k = (j + 1) % 3
            edges[tuple(sorted((row[j], row[k])))].append((3*i+j, 3*i+k))

    flat = active.ravel()
    pairs, boundary = [], defaultdict(list)
    for (a, b), uses in edges.items():
        if len(uses) == 2:
            (i, j), (k, l) = uses
            pairs.extend([(i, k), (j, l)] if flat[i] == flat[k] else [(i, l), (j, k)])
        elif len(uses) == 1:
            boundary[tuple(sorted((coords[a], coords[b])))].append(uses[0])
    for uses in boundary.values():
        if len(uses) == 2:
            (i, j), (k, l) = uses
            if coords[flat[i]] == coords[flat[l]]:
                pairs.extend([(i, l), (j, k)])
    ids = _components(len(flat), np.asarray(pairs, dtype=int).reshape(-1, 2))
    _, first = np.unique(ids, return_index=True)
    return v[flat[first]], ids.reshape(-1, 3), np.flatnonzero(valid)


def _sample(v, f, query):
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(np.ascontiguousarray(v, dtype=np.float32),
                        np.ascontiguousarray(f, dtype=np.uint32))
    hit = scene.compute_closest_points(np.ascontiguousarray(query, dtype=np.float32))
    uv = hit['primitive_uvs'].numpy()
    return f[hit['primitive_ids'].numpy()], np.column_stack((1 - uv.sum(1), uv))


def _identity(n):
    return np.repeat(np.arange(n)[:, None], 3, axis=1), np.tile([1., 0., 0.], (n, 1))


def _preserves_surface(v, f, remapped):
    # Sampling alone must not reverse any fine face or create intersections.
    def normals(points):
        a, b, c = points[f].astype(float).transpose(1, 0, 2)
        return np.cross(b - a, c - a)

    if (not np.isfinite(remapped).all()
            or ((normals(v) * normals(remapped)).sum(axis=1) <= 0).any()):
        return False
    pairs = _nonadjacent(remapped.astype(float), f)
    if not len(pairs):
        return True
    existing = _nonadjacent(v.astype(float), f)
    return set(map(tuple, pairs)).issubset(map(tuple, existing))


def _proxy(v, f, ratio):
    count = int(len(f) * ratio)
    if count >= 8 and count < len(f):
        mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v),
                                         o3d.utility.Vector3iVector(f))
        proxy = mesh.simplify_quadric_decimation(count).remove_unreferenced_vertices()
        pv, pf = np.asarray(proxy.vertices), np.asarray(proxy.triangles)
        if (len(pf) >= 4 and proxy.is_vertex_manifold() and proxy.is_edge_manifold()
                and proxy.euler_poincare_characteristic() == mesh.euler_poincare_characteristic()
                and len(np.unique(proxy.cluster_connected_triangles()[0])) == 1):
            down = _sample(v, f, pv)
            up = _sample(pv, pf, v)
            coarse = Sampling(*down)(torch.as_tensor(v, dtype=torch.float32))
            lifted = Sampling(*up)(coarse).numpy()
            if _preserves_surface(v, f, lifted):
                return pf.copy(), down, up
    # Small islands and unsafe reductions keep their input topology at both levels.
    return f, _identity(len(v)), _identity(len(v))


def build_layer(v, f, focus, ratio):
    """No projection between disconnected pieces, even when they overlap."""
    if not 0 < ratio <= 1:
        raise ValueError("Coarse face ratio must be in (0, 1]")
    labels = _components(len(v), np.vstack([f[:, :2], f[:, 1:]]))
    face_ids = labels[f[:, 0]]
    coarse_faces, inputs, bary = [], [], []
    up = np.empty((len(v), 3), dtype=np.int64)
    coeff = np.empty((len(v), 3), dtype=np.float32)
    start = 0
    for key in np.unique(labels):
        ids = np.flatnonzero(labels == key)
        local = np.searchsorted(ids, f[face_ids == key])
        if not len(local):
            raise ValueError("Unreferenced garment vertex")
        cf, (down_ids, down_w), (up_ids, up_w) = _proxy(v[ids], local, ratio)
        coarse_faces.append(cf + start)
        inputs.append(ids[down_ids])
        bary.append(down_w)
        up[ids], coeff[ids] = up_ids + start, up_w
        start += len(down_ids)
    return Layer(v, f, np.vstack(coarse_faces), Sampling(np.vstack(inputs), np.vstack(bary)),
                 Sampling(up, coeff), focus)
