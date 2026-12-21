"""Optional shape retention for small separate pieces of a carried layer."""
import numpy as np

from final_geometry_review import _nonadjacent
from surface_distance import closest_surface, crossings
from .geometry import _components


def _pieces(vertices, faces):
    return _components(len(vertices), np.vstack([faces[:, :2], faces[:, 1:]]))


def _links(pairs, pieces):
    links = np.sort(pieces[pairs], axis=1)
    return set(map(tuple, links[links[:, 0] != links[:, 1]]))


def _proposal(source, fitted, faces, labels, links, hits, span):
    count = labels.max() + 1
    large = np.array([np.linalg.norm(np.ptp(source[labels == i], axis=0)) > span
                      for i in range(count)])
    # A chain of contacting parts moves together. A long band is an anchor,
    # not a link that should turn all of its studs into one rigid object.
    edges = [(i, j) for i, j in links if not large[i] and not large[j]]
    groups = _components(count, np.asarray(edges, dtype=int).reshape(-1, 2))
    group = groups[labels]
    a, b = np.vstack([hits, hits[:, ::-1]]).T
    anchors = faces[a[large[labels[faces[b, 0]]]]].ravel()
    rigid = fitted.copy()
    growth = np.zeros_like(fitted)
    scale = np.linalg.norm(fitted - fitted.mean(0)) / max(np.linalg.norm(source - source.mean(0)), 1e-12)
    for key in np.unique(groups[~large]):
        ids = np.flatnonzero(group == key)
        if np.linalg.norm(np.ptp(source[ids], axis=0)) > span:
            continue
        pivot = anchors[group[anchors] == key]
        if not len(pivot):
            pivot = ids
        x = source[ids] - source[pivot].mean(0)
        centre = fitted[pivot].mean(0)
        u, s, vt = np.linalg.svd(x.T @ (fitted[ids] - centre))
        if s[1] <= 1e-10 * s[0]:
            continue
        u[:, -1] *= np.sign(np.linalg.det(u @ vt))
        rotated = x @ (u @ vt)
        rigid[ids] = centre + rotated
        growth[ids] = rotated * (scale - 1)
    return groups, rigid, growth


def retain_details(vertices, faces, assembled, body, layer, max_span):
    """Try similarity fits about the existing attachments. Fall back per group."""
    source = vertices[layer].astype(float)
    fitted = assembled[layer].astype(float)
    f = faces[layer]
    labels = _pieces(source, f)
    piece = labels[f[:, 0]]
    source_hits = _nonadjacent(source, f)
    original = _links(source_hits, piece)
    hits = _nonadjacent(fitted, f)
    baseline = _links(hits, piece)
    groups, rigid, growth = _proposal(source, fitted, f, labels, original, hits, max_span)
    group = groups[labels]
    if np.array_equal(fitted, rigid) and not growth.any():
        return assembled[layer]

    # Include attachments to other layers, with a separate component namespace
    # for each layer. Restoring a lost source link is allowed.
    def interface(x, other, other_pieces):
        a, b = crossings(x[f], other).T
        return set(zip(piece[a], other_pieces[b]))

    interfaces = []
    for i, other in enumerate(faces):
        if i == layer:
            continue
        parts = _pieces(vertices[i], other)[other[:, 0]]
        target = assembled[i][other].astype(float)
        before = interface(source, vertices[i][other].astype(float), parts)
        after = interface(fitted, target, parts)
        interfaces.append((target, parts, before & after, before | after))

    # Retaining an attachment alone can hide a stud buried in the band.
    # Bound how many faces on each moving group can intersect its layer.
    def contact_count(pairs):
        return np.bincount(groups[piece[np.unique(pairs)]], minlength=groups.max() + 1)

    movable = np.unique(group[np.any(rigid != fitted, axis=1) | np.any(growth != 0, axis=1)])
    budget = np.maximum(contact_count(source_hits), contact_count(hits))
    old_signed = closest_surface(fitted, body)[2]
    old_cuts = np.unique(crossings(fitted[f], body)[:, 0])
    # Reduce the uniform scale change first, then reduce the correction.
    # Evaluate exactly the coordinates that will be stored, including rounding.
    weight = np.ones(groups.max() + 1)
    for step in range(12):
        w = weight[group, None]
        goal = rigid + np.maximum(w, 0) * growth
        x = (fitted + np.minimum(1 + w, 1) * (goal - fitted)).astype(np.float32).astype(float)
        signed = closest_surface(x, body)[2]
        bad = set(group[(signed < -1e-5) & (signed < old_signed - 1e-6)])
        cuts = np.setdiff1d(crossings(x[f], body)[:, 0], old_cuts)
        bad.update(groups[piece[cuts]])
        pairs = _nonadjacent(x, f)
        excess = contact_count(pairs) > budget
        bad.update(movable[excess[movable]])
        current = _links(pairs, piece)
        for a, b in ((original & baseline) - current) | (current - baseline - original):
            bad.update((groups[a], groups[b]))
        for target, parts, required, allowed in interfaces:
            links = interface(x, target, parts)
            bad.update(groups[a] for a, _ in (required - links) | (links - allowed))
        if not bad:
            return x.astype(np.float32)
        idx = list(bad)
        weight[idx] = np.maximum(-1, weight[idx] - .25) if step < 7 else -1.
    return assembled[layer]
