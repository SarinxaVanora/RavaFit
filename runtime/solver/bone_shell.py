"""Recover a single close-fitting tube after a failed race transfer.

Use the original rest geometry for LoBoMap and preserve source ease. This is a
restricted fit candidate, not a general cloth simulator or a rig-weight solver.
"""
import numpy as np
from numba import njit
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import factorized
from scipy.spatial import cKDTree

from lobomap_production import build_bone_frames, compile_lobomap, decode_lobomap
from surface_distance import closest_surface, crossings
from final_geometry_review import _nonadjacent


def frames(rig, names):
    from ffxiv_lobofit import skeleton_global_positions
    p, ids, parents = skeleton_global_positions(rig, names)
    if None in ids or len(set(ids)) != len(ids):
        raise ValueError("Incomplete common rest skeleton")
    index = {j: i for i, j in enumerate(ids)}
    return build_bone_frames(names, p, [index.get(parents.get(j), -1) for j in ids],
                             root_reference=np.array([1., 0., 0.]))


def graph(n, edges):
    a = sparse.coo_matrix((np.ones(len(edges)), edges.T), shape=(n, n))
    return (a + a.T).tocsc()


def topology(n, f):
    edges, count = np.unique(np.sort(np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1),
                             axis=0, return_counts=True)
    if not len(edges) or count.max() > 2 or n - len(edges) + len(f) != 0:
        raise ValueError("Expected a manifold open tube")
    adjacency = graph(n, edges)
    if connected_components(adjacency, directed=False)[0] != 1:
        raise ValueError("Separate parts need an assembly fit")
    ids, indices, degrees = np.unique(edges[count == 1], return_inverse=True, return_counts=True)
    if len(ids) < 6 or np.any(degrees != 2):
        raise ValueError("Open or branching rim")
    loops, labels = connected_components(graph(len(ids), indices.reshape(-1, 2)), directed=False)
    if loops != 2:
        raise ValueError("Expected two boundary loops")
    return edges, adjacency, [ids[labels == k] for k in range(2)]


@njit(cache=True)
def _first_hits(origins, directions, tri):
    # Closest outward ray hit from inside the supporting body. Never jump
    # across the gap to a nearby arm when the shell is wider than the waist.
    a = tri[:, 0]
    u = tri[:, 1] - a
    v = tri[:, 2] - a
    normals = np.cross(u, v)
    result = np.full(len(origins), np.inf)
    for i in range(len(origins)):
        x, y, z = directions[i]
        for j in range(len(tri)):
            nx, ny, nz = normals[j]
            det = nx*x + ny*y + nz*z
            if det <= 1.e-14:
                continue
            ox = a[j, 0] - origins[i, 0]
            oy = a[j, 1] - origins[i, 1]
            oz = a[j, 2] - origins[i, 2]
            t = (nx*ox + ny*oy + nz*oz) / det
            if t <= 0. or t >= result[i]:
                continue
            cx, cy, cz = z*oy-y*oz, x*oz-z*ox, y*ox-x*oy
            s = (cx*v[j, 0]+cy*v[j, 1]+cz*v[j, 2]) / det
            b = -(cx*u[j, 0]+cy*u[j, 1]+cz*u[j, 2]) / det
            if s >= -1.e-8 and b >= -1.e-8 and s+b <= 1.+1.e-8:
                result[i] = t
    return result


def _normals(p, f):
    a, b, c = p[f].transpose(1, 0, 2)
    return np.cross(b-a, c-a)


def fit(data, src, target, src_rig, dst_rig):
    raw = np.asarray(data['V'], float)
    faces = np.asarray(data['F'], np.int64)
    # Weld only coincident positions for solving. Keep raw UV splits on export.
    used = np.unique(faces)
    _, first, inv = np.unique(np.round(raw[used], 7), axis=0, return_inverse=True, return_index=True)
    p = raw[used[first]]
    lookup = np.full(len(raw), -1, np.int64)
    lookup[used] = inv
    f = lookup[faces]
    edges, adjacency, loops = topology(len(p), f)
    st = src['V'][src['F']]
    tt = target['V'][target['F']]
    gap = closest_surface(p, st)[2]
    if gap.min() < 0 or np.percentile(gap, 95) > .04 or len(crossings(p[f], st, first=True)):
        raise ValueError("Requires a close shell clear of the original body")
    if len(_nonadjacent(p, f)):
        raise ValueError("Source shell already intersects itself")
    names = data['joint_names']
    src_frames, dst_frames = frames(src_rig, names), frames(dst_rig, names)
    near = cKDTree(src['V']).query(p)[1]
    weights = src['W'][near]
    mapping = compile_lobomap(p, weights, src['joint_names'], src_frames,
                              max_influences=max(1, int((weights > 0).sum(1).max())), min_weight=0.)
    initial = decode_lobomap(mapping, dst_frames)
    # Infer the longitudinal axis from the two mapped rims. Keep axial
    # coordinates fixed during radial fitting and subsequent fairing.
    center, end = [initial[ids].mean(0) for ids in loops]
    axis = end-center
    if np.linalg.norm(axis) < .001:
        raise ValueError("Collapsed rim centres")
    axis /= np.linalg.norm(axis)
    origins = center + np.outer((initial-center) @ axis, axis)
    radius = np.linalg.norm(initial-origins, axis=1)
    if radius.min() < .001:
        raise ValueError("Ill-defined radial support")
    direction = (initial-origins)/radius[:, None]
    hit = _first_hits(origins, direction, tt)
    valid = np.isfinite(hit)
    if valid.mean() < .8:
        raise ValueError("Incomplete target support")
    L = sparse.csgraph.laplacian(adjacency).tocsc()
    I = sparse.eye(len(p), format='csc')
    smooth = factorized((I + 1.5*L + .8*(L@L)).tocsc())
    desired = np.maximum(gap, .002)
    # Open body slot boundaries may miss some rim rays. Extend the displacement
    # over the garment graph, never across to a separate piece.
    system = sparse.diags(valid.astype(float)) + 1.5*L + .8*(L@L)
    shift = sparse.linalg.spsolve(system.tocsc(), np.where(valid, hit + desired - radius, 0.))
    q = initial + direction*shift[:, None]
    for _ in range(16):
        _, normals, distance, _, _ = closest_surface(q, tt)
        cos = (normals*direction).sum(1).clip(.45, 1.)
        step = smooth(np.clip((desired-distance)/cos, -.008, .008))
        shift += .8*step - .1*(shift-smooth(shift))
        q = initial + direction*shift[:, None]
    q = q.astype(np.float32).astype(float)
    signed = closest_surface(q, tt)[2]
    mae = float(np.mean(np.abs(signed-gap)))
    if not np.isfinite(q).all() or signed.min() < .00035 or mae > .004:
        raise ValueError("Candidate failed spacing checks")
    if len(crossings(q[f], tt, first=True)) or len(_nonadjacent(q, f)):
        raise ValueError("Candidate intersects body or itself")
    n0, n1 = _normals(initial, f), _normals(q, f)
    a, b = edges.T
    stretch = np.linalg.norm(q[a]-q[b], axis=1) / np.maximum(np.linalg.norm(initial[a]-initial[b], axis=1), 1.e-10)
    if (n0*n1).sum(1).min() <= 0 or stretch.min() < .2 or stretch.max() > 3.:
        raise ValueError("Candidate failed normal or edge checks")
    result = raw.copy()
    result[used] = q[inv]
    return result, dict(method='bone_local_radial_shell', mean_ease_error_mm=mae*1000,
                        min_signed_vertex_gap_mm=float(signed.min()*1000),
                        edge_scale_range=[float(stretch.min()), float(stretch.max())])
