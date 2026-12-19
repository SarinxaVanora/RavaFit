"""Recover separation between source-disjoint garment meshes after retargeting."""
from itertools import combinations
import numpy as np

from surface_distance import closest_surface, crossings
from cloth_clearance_envelope import accept_envelope_step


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
                baseline[a, b] = bool(len(crossings(data[a]["V"][faces[a]], data[b]["V"][faces[b]], first=True)))
                if baseline[a, b]:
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
    return {"initial": initial, "unresolved": unresolved, "local_lifts": total_moves, "outer": order}
