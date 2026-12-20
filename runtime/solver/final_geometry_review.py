"""Audit triangle crossings in the geometry that will actually be exported."""
from itertools import combinations

import numpy as np

from surface_distance import crossings


def _nonadjacent(vertices, faces):
    triangles = vertices[faces]
    pairs = crossings(triangles, triangles)
    pairs = pairs[pairs[:, 0] < pairs[:, 1]]
    common_index = (faces[pairs[:, 0], :, None] == faces[pairs[:, 1], None, :]).any(axis=(1, 2))
    return pairs[~common_index]


def _delta(old, new):
    # Retain face identities. A crossing at one seam must not excuse another
    # crossing at the other end of the same pair of meshes.
    old_keys = set(map(tuple, old.tolist()))
    new_keys = set(map(tuple, new.tolist()))
    return {
        "original_pairs": len(old_keys),
        "output_pairs": len(new_keys),
        "added_pairs": len(new_keys - old_keys),
        "removed_pairs": len(old_keys - new_keys),
    }


def inspect_final_geometry(original, positions, body_triangles):
    """Use the source's indexed topology and float32 GLB precision.

    This measures transverse surface crossings. It is complementary to signed
    occupancy checks, which detect enclosed patches that have no crossing.
    """
    rows = {}
    triangles = {}
    body = np.asarray(body_triangles, dtype=np.float64)
    if body.ndim != 3 or body.shape[1:] != (3, 3) or not body.size or not np.isfinite(body).all():
        raise ValueError("Cannot verify the final fit without a finite target triangle surface.")
    for name, value in sorted(positions.items()):
        raw = original.data(name)
        old = np.asarray(raw["V"], dtype=np.float64)
        new = np.asarray(value, dtype=np.float32).astype(np.float64)
        faces = np.asarray(raw["F"], dtype=np.int64)
        if old.shape != new.shape or not np.isfinite(new).all():
            raise ValueError(f"{name} has invalid final positions.")
        if faces.ndim != 2 or faces.shape[1] != 3 or (faces.size and (faces.min() < 0 or faces.max() >= len(new))):
            raise ValueError(f"{name} has invalid triangle indices.")
        before, after = triangles[name] = old[faces], new[faces]
        hit = crossings(after, body)
        source_self = _nonadjacent(old, faces)
        final_self = _nonadjacent(new, faces)
        rows[name] = {
            "triangles": len(faces),
            "body_crossing_pairs": len(hit),
            "body_crossing_faces": len(np.unique(hit[:, 0])),
            "self_crossings": _delta(source_self, final_self),
            "source_self_crossing_faces": len(np.unique(source_self)),
            "output_self_crossing_faces": len(np.unique(final_self)),
        }
    layers = []
    for a, b in combinations(triangles, 2):
        old = crossings(triangles[a][0], triangles[b][0])
        new = crossings(triangles[a][1], triangles[b][1])
        if len(old) or len(new):
            layers.append({"meshes": [a, b], **_delta(old, new)})
    return {"meshes": rows, "layer_crossings": layers}


def require_race_clearance(report):
    """Reject a cross-race result before touching either destination file.

    Existing self-contacts are common on interlocked hardware. Report changes on
    those meshes. Block new self-crossings on initially clean meshes.
    """
    failures = []
    for name, row in report["meshes"].items():
        body_faces = row["body_crossing_faces"]
        self_faces = row["output_self_crossing_faces"]
        if body_faces:
            failures.append(f"{name} crosses the target body on {body_faces} faces")
        if not row["source_self_crossing_faces"] and self_faces:
            failures.append(f"{name} acquired self-crossings on {self_faces} faces")
    if failures:
        raise ValueError("Cross-race final geometry failed. " + ". ".join(failures) + ". No fitted output was written.")
