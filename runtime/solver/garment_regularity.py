"""Condition the deformation field before the last contact and seam solve."""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix, eye
from scipy.sparse.linalg import splu


def _rotation(covariance):
    left, _, right = np.linalg.svd(covariance)
    # Preserve handedness even on planar pieces.
    left[..., :, -1] *= np.where(np.linalg.det(left @ right) < 0., -1., 1.)[..., None]
    return left @ right


def _regularize(rest, fitted, faces, radius=.006):
    """Pull damaged edges towards locally rotated source edges, anchored to the fit.

    Weld in source space so UV islands cannot drift. A screened graph solve
    gives short edges proportionally more support. No link crosses open space.
    """
    _, first, inv = np.unique(np.rint(rest * 1e7).astype(np.int64), axis=0,
                              return_index=True, return_inverse=True)
    x = rest[first]
    delta = np.zeros_like(x)
    np.add.at(delta, inv, fitted - rest)
    y = x + delta / np.bincount(inv)[:, None]
    tri = inv[faces]
    edges = np.vstack((tri[:, :2], tri[:, 1:], tri[:, ::2]))
    i, j = np.unique(np.sort(edges, axis=1), axis=0).T
    i, j = i[i != j], j[i != j]
    if not len(i):
        return fitted
    e = x[i] - x[j]
    lengths = np.linalg.norm(e, axis=1)
    ratio = np.linalg.norm(y[i] - y[j], axis=1) / lengths
    if np.all((ratio >= .67) & (ratio <= 1.5)):
        return fitted
    w = (radius / np.maximum(.0001, lengths)) ** 2
    n = len(x)
    graph = coo_matrix((np.r_[w, w, -w, -w],
                        (np.r_[i, j, i, j], np.r_[i, j, j, i])), shape=(n, n))
    solve = splu(eye(n, format='csc') + graph.tocsc()).solve
    current = x + solve(y - x)
    for _ in range(3):
        covariance = np.zeros((n, 3, 3))
        outer = (w[:, None] * e)[:, :, None] * (current[i] - current[j])[:, None, :]
        np.add.at(covariance, i, outer)
        np.add.at(covariance, j, outer)
        rot = _rotation(covariance)
        rotated = np.einsum('ij,ijk->ik', e, (rot[i] + rot[j]) * .5)
        rhs = y.copy()
        np.add.at(rhs, i, w[:, None] * rotated)
        np.add.at(rhs, j, -w[:, None] * rotated)
        current = solve(rhs)
    return rest + (current - x)[inv]


def _smooth_panel(x, y, radius=.014):
    """Fit a smooth local displacement to a large, strongly resized panel."""
    from scipy.spatial import cKDTree
    tree = cKDTree(x)
    disp = y - x
    out = y.copy()
    for start in range(0, len(x), 4096):
        rows = slice(start, start + 4096)
        dist, indices = tree.query(x[rows], k=min(len(x), 48))
        weights = np.exp(-.5 * (dist / radius)**2)
        weights /= weights.sum(axis=1, keepdims=True)
        centres = np.einsum('ij,ijk->ik', weights, x[indices])
        mean = np.einsum('ij,ijk->ik', weights, disp[indices])
        dx = x[indices] - centres[:, None]
        weighted = (weights[:, :, None] * dx).transpose(0, 2, 1)
        grad = np.linalg.solve(weighted @ dx + np.eye(3) * (.45 * radius)**2, weighted @ disp[indices])
        correction = mean + np.einsum('ij,ijk->ik', x[rows] - centres, grad) - disp[rows]
        out[rows] += correction * (.006 / np.maximum(.006, np.linalg.norm(correction, axis=1)))[:, None]
    return out


def _carrier_frames(source, positions, layers):
    """Move small attached pieces with a shared local frame of the broad cloth.

    Only use this for severe resizes. A flattened fit is a poor orientation
    reference for the hardware itself. Fit the frame to its supporting patch.
    """
    from scipy.spatial import cKDTree
    groups = {}
    for layer in layers:
        for m in layer.members:
            groups.setdefault(m.mesh_name, []).append(m)
    result = {}
    for name, members in groups.items():
        if len(members) < 2:
            continue
        rest = source.data(name)["V"]
        fitted = positions[name]
        spans = [np.linalg.norm(np.ptp(rest[list(m.vertex_ids)], axis=0)) for m in members]
        main = int(np.argmax(spans))
        if spans[main] < .15:
            continue
        ids = list(members[main].vertex_ids)
        x, y = rest[ids], fitted[ids]
        tree = cKDTree(x)
        for member, span in zip(members, spans):
            if span >= .05 or (len(member.vertex_ids) < 80 and member.structural_classification != "rigid_detail"):
                continue
            piece = list(member.vertex_ids)
            if np.linalg.norm(np.ptp(fitted[piece] - rest[piece], axis=0)) < .012:
                continue
            dist, _ = tree.query(rest[piece])
            if np.median(dist) > .015:
                continue
            centre = rest[piece].mean(axis=0)
            d, idx = tree.query(centre, k=min(len(ids), 40))
            w = np.exp(-.5 * (d / .022)**2)
            w /= w.sum()
            origin, destination = w @ x[idx], w @ y[idx]
            a, b = x[idx] - origin, y[idx] - destination
            frame = _rotation((a * w[:, None]).T @ b)
            size = np.sum(w[:, None] * (a @ frame) * b) / max(np.sum(w[:, None] * a * a), 1.e-12)
            scale = 1. if member.structural_classification == 'rigid_detail' else np.clip(size, .62, 1.1)
            mapped = ((rest[piece] - centre) * scale + centre - origin) @ frame + destination
            if np.linalg.norm(mapped.mean(axis=0) - fitted[piece].mean(axis=0)) < .020:
                result[name, member.component_index] = mapped
    return result


def condition_components(source, positions, layers, nearest, target):
    """Keep rigid parts rigid and protect fine detail before fitting the stack."""
    frames = _carrier_frames(source, positions, layers)
    counts = {'rigid': 0, 'conditioned': 0, 'carried': len(frames)}
    for layer in layers:
        offset = 0
        for member in layer.members:
            ids = np.asarray(member.vertex_ids, dtype=np.int64)
            name = member.mesh_name
            x = source.data(name)['V'][ids]
            y = positions[name][ids]
            faces = np.asarray(layer.faces)
            faces = faces[np.all((faces >= offset) & (faces < offset + len(ids)), axis=1)] - offset
            offset += len(ids)
            if len(ids) < 3 or not len(faces):
                continue
            span = np.linalg.norm(np.ptp(x, axis=0))
            if (member.structural_classification == 'open_shell' and span > .15 and
                    np.max(np.linalg.norm(y - x, axis=1)) > .025):
                y = _smooth_panel(x, y)
            compact = (len(ids) >= 80 and span < .050 and
                       np.linalg.norm(np.ptp(y - x, axis=0)) > .005)
            if member.structural_classification == 'rigid_detail' or compact:
                a = x - x.mean(axis=0)
                # Estimate rotation from the conditioned fit. A single pressed
                # edge can otherwise rotate a very thin ornament inside out.
                regular = _regularize(x, y, faces)
                candidate = a @ _rotation(a.T @ (regular - regular.mean(axis=0))) + y.mean(axis=0)
                carried = frames.get((name, getattr(member, "component_index", None)))
                if carried is not None:
                    candidate = carried
                # Seat the complete part with translations. Bending a ring
                # vertex by vertex to clear the body destroys its outline.
                # Small trim across a bend follows one attachment frame.
                # Reserve extra space because it cannot bend with the skin.
                clearance = .0011 if compact else .0006
                samples = np.vstack((candidate, candidate[faces].mean(axis=1)))
                for _ in range(6):
                    _, normals, signed, _, _ = nearest(samples, target)
                    k = np.argmin(signed)
                    if signed[k] >= clearance - .00015:
                        break
                    step = normals[k] * min(.0015, clearance - signed[k])
                    samples += step
                    candidate += step
                if carried is None and np.max(np.linalg.norm(candidate - y, axis=1)) > .008:
                    candidate = regular
                counts['rigid'] += 1
            else:
                candidate = _regularize(x, y, faces)
                if candidate is y and np.array_equal(candidate, positions[name][ids]):
                    continue
                counts['conditioned'] += 1
            positions[name][ids] = candidate
    return counts
