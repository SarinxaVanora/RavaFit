"""Recover separation between source-disjoint garment meshes after retargeting."""
from itertools import combinations
import numpy as np

from surface_distance import closest_surface, crossings
from cloth_clearance_envelope import accept_envelope_step


def _recover_sparse_contact(a, b, old, pairs, data, positions, faces, members,
                            source_body, target_body, spread):
    """Recover added crossings on layered cloth without separating interlocked details."""
    # Dense authored contacts can be bracelets, hardware or sewn assemblies.
    if any(len(np.unique(old[:, i])) > .01 * len(faces[name]) for i, name in enumerate((a, b))):
        return None
    authored = set(map(tuple, old.tolist()))
    added = np.array([pair for pair in pairs if tuple(pair) not in authored])
    if not len(added):
        return None
    local, whole = [], []
    for i, name in enumerate((a, b)):
        x = data[name]["V"]
        dist = closest_surface(x, source_body)[3]
        local.append(np.median(dist[np.unique(faces[name][added[:, i]])]))
        whole.append(np.median(dist[np.unique(faces[name])]))
    sign = np.sign(local[0] - local[1])
    if abs(local[0] - local[1]) < .0003 or sign * (whole[0] - whole[1]) < .001:
        return None
    outer, inner = (a, b) if sign > 0 else (b, a)
    f = faces[outer]
    inner_tri = positions[inner][faces[inner]]
    start = positions[outer]
    current = start.copy()
    rigid = np.zeros(len(start), dtype=bool)
    for m in members[outer]:
        if m.structural_classification == "rigid_detail":
            rigid[np.asarray(m.vertex_ids, dtype=int)] = True
    for _ in range(14):
        hits = crossings(current[f], inner_tri)
        if not len(hits):
            break
        ids = np.unique(f[hits[:, 0]])
        if rigid[ids].any():
            return None
        normal = np.zeros_like(current)
        normal[ids] = closest_surface(current[ids], target_body)[1]
        lift = np.zeros(len(start))
        lift[ids] = .00035
        step = spread(current, lift, normal)
        step[rigid] = 0.
        current, _ = accept_envelope_step(current, f, current + step)
        if np.linalg.norm(current-start, axis=1).max() > .004:
            return None
    if len(crossings(current[f], inner_tri, first=True)):
        return None
    positions[outer] = current
    return outer


def repair_crossings(source, positions, layers, source_body, target_body, spread, *, limit=10):
    """Only lift a demonstrably outer layer. Preserve intentional source contacts."""
    data = {n: source.data(n) for n in positions}
    faces = {n: np.asarray(d["F"], dtype=np.int64) for n, d in data.items()}
    members = {n: [] for n in positions}
    for layer in layers:
        for m in layer.members:
            members[m.mesh_name].append(m)
    baseline = {}
    order = {}
    recovered = {}
    total_moves = 0
    initial = {}
    unresolved = {}
    for iteration in range(limit + 1):
        moved = False
        unresolved = {}
        bounds = {n: (v.min(axis=0), v.max(axis=0)) for n, v in positions.items() if len(v)}
        for a, b in combinations(sorted(bounds), 2):
            if (bounds[a][1] < bounds[b][0]).any() or (bounds[b][1] < bounds[a][0]).any():
                continue
            if baseline.get((a, b), False):
                continue
            pairs = crossings(positions[a][faces[a]], positions[b][faces[b]])
            if not len(pairs):
                continue
            if (a, b) not in baseline:
                old = crossings(data[a]["V"][faces[a]], data[b]["V"][faces[b]])
                baseline[a, b] = bool(len(old))
                if len(old):
                    if limit:
                        outer = _recover_sparse_contact(a, b, old, pairs, data, positions, faces,
                                                        members, source_body, target_body, spread)
                        if outer:
                            recovered[f"{a} / {b}"] = dict(outer=outer, before=len(pairs), source=len(old))
                            moved = True
                            total_moves += 1
                    continue
            key = f"{a} / {b}"
            initial.setdefault(key, len(pairs))
            unresolved[key] = len(pairs)
            if iteration == limit:
                continue
            # Compare the two pieces at the actual crossing, in the source
            # frame. A remote loose collar cannot decide the order of a cuff.
            hits = {n: np.unique(faces[n][pairs[:, i]]) for i, n in enumerate((a, b))}
            if key not in order:
                depths = [np.median(closest_surface(data[n]["V"][hits[n]], source_body)[3]) for n in (a, b)]
                if abs(depths[0] - depths[1]) < .00015:
                    continue
                order[key] = a if depths[0] > depths[1] else b
            name = order[key]
            for member in members[name]:
                ids = np.asarray(member.vertex_ids, dtype=np.int64)
                contact = np.isin(ids, hits[name])
                if not contact.any():
                    continue
                current = positions[name][ids]
                normals = np.zeros_like(current)
                normals[contact] = closest_surface(current[contact], target_body)[1]
                if member.structural_classification == "rigid_detail":
                    step = np.broadcast_to(normals[contact].mean(axis=0) * .00085, current.shape)
                else:
                    step = spread(current, contact.astype(float) * .00085, normals)
                lookup = np.full(len(positions[name]), -1, dtype=np.int64)
                lookup[ids] = np.arange(len(ids))
                triangles = lookup[faces[name][list(member.face_ids)]]
                candidate, _ = accept_envelope_step(current, triangles, current + step)
                if np.max(np.linalg.norm(candidate - current, axis=1)) > 1.e-8:
                    positions[name][ids] = candidate
                    moved = True
                    total_moves += 1
        if not moved:
            break
    return {"recovered_sparse_contacts": recovered, "initial": initial, "unresolved": unresolved, "local_lifts": total_moves, "outer": order}
