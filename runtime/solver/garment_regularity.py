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


def condition_components(source, positions, layers, nearest, target):
    """Keep rigid parts rigid and protect fine detail before fitting the stack."""
    counts = {'rigid': 0, 'conditioned': 0}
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
            if member.structural_classification == 'rigid_detail':
                a = x - x.mean(axis=0)
                # Estimate rotation from the conditioned fit. A single pressed
                # edge can otherwise rotate a very thin ornament inside out.
                regular = _regularize(x, y, faces)
                candidate = a @ _rotation(a.T @ (regular - regular.mean(axis=0))) + y.mean(axis=0)
                # Seat the complete part with translations. Bending a ring
                # vertex by vertex to clear the body destroys its outline.
                samples = np.vstack((candidate, candidate[faces].mean(axis=1)))
                for _ in range(6):
                    _, normals, signed, _, _ = nearest(samples, target)
                    k = np.argmin(signed)
                    if signed[k] >= .00045:
                        break
                    step = normals[k] * min(.0015, .0006 - signed[k])
                    samples += step
                    candidate += step
                if np.max(np.linalg.norm(candidate - y, axis=1)) > .008:
                    continue
                counts['rigid'] += 1
            else:
                candidate = _regularize(x, y, faces)
                if candidate is y:
                    continue
                counts['conditioned'] += 1
            positions[name][ids] = candidate
    return counts
