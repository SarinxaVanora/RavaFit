"""Contact at the open rim of a thin, offset body surface."""
import numpy as np

from surface_distance import closest_surface, crossings


def _open_features(triangles):
    # Rejoin coincident positions across UV seams for the edge count only.
    _, ids = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
    ids = ids.reshape(-1, 3)
    pairs = np.stack((ids[:, [1, 2, 0]], ids[:, [2, 0, 1]]), axis=2)
    edges, inverse, count = np.unique(np.sort(pairs.reshape(-1, 2), axis=1),
                                      axis=0, return_inverse=True, return_counts=True)
    return count[inverse.reshape(-1, 3)] == 1, np.isin(ids, edges[count == 1])


def detect(body, parts):
    """Require a clearly separated outer sheet with a close, positive offset."""
    if len(parts) != len(body):
        raise ValueError("Missing body mesh ranges for overlay detection")
    outer = np.zeros(len(body), dtype=bool)
    for part in np.unique(parts):
        selected = parts == part
        if selected.all():
            return None
        points = np.unique(body[selected].reshape(-1, 3), axis=0)
        _, _, signed, d, _ = closest_surface(points, body[~selected])
        # Do not mistake coincident nails, seams or side-by-side slots for a shell.
        if np.mean((signed > 1e-6) & (d < .002)) >= .75:
            outer |= selected
    if not outer.any() or outer.all():
        return None
    edges, corners = _open_features(body)
    if not edges[outer].any():
        return None
    return Overlay(body, outer, edges, corners)


class Overlay:
    def __init__(self, body, outer, edges, corners):
        self.backing = body[~outer]
        self.outer = outer
        self.edges = edges
        self.corners = corners

    def rim(self, body, q, signed, faces):
        # A nearby border on the same triangle is insufficient. The actual
        # closest point must lie on the open segment or its endpoint.
        ids = np.flatnonzero((signed < 0) & self.outer[faces] & self.corners[faces].any(1))
        k = faces[ids]
        r = body[k].astype(float) - q[ids, None, :]
        cross = np.cross(r[:, [1, 2, 0]], r[:, [2, 0, 1]])
        edge = (np.linalg.norm(cross, axis=2) < 1e-11) & self.edges[k]
        vertex = (np.linalg.norm(r, axis=2) < 1e-9) & self.corners[k]
        return ids[(edge | vertex).any(1)]

    def __call__(self, points, body):
        q, n, signed, distance, faces = closest_surface(points, body)
        ids = self.rim(body, q, signed, faces)
        if len(ids):
            # An open edge has no solid half-space. Follow the underlying
            # surface while reserving clearance around the edge itself.
            p, normal, depth, gap, _ = closest_surface(points[ids], self.backing)
            signed[ids] = np.minimum(depth, distance[ids] - .007)
            q[ids], n[ids], distance[ids] = p, normal, gap
        return q, n, signed, distance, faces

    def review(self, v, f, body):
        q, _, s, _, faces = closest_surface(v, body)
        ids = self.rim(body, q, s, faces)
        return dict(inward=int((s < -1e-5).sum()),
                    inward_at_open_rim=int((s[ids] < -1e-5).sum()),
                    backing_inward=int((closest_surface(v, self.backing)[2] < -1e-5).sum()),
                    backing_crossing_faces=len(np.unique(crossings(v[f], self.backing)[:, 0])))
