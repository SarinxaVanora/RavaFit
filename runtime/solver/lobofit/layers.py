"""Appendix A.4. The target grows after each complete high-resolution solve."""
from copy import copy
from dataclasses import dataclass

import numpy as np
import torch

from .solve import connection_term, solve


@dataclass(frozen=True)
class Stitch:
    inner: int
    # Correspondences are in each level's own vertex indexing, outer then inner.
    fine: np.ndarray
    coarse: np.ndarray


def with_inner_layer(target, layer, result):
    body = copy(target)
    body.vertices = np.vstack((target.vertices, result.fitted.cpu().numpy()))
    body.faces = np.vstack((target.faces, layer.faces + len(target.vertices)))
    body.LBS_weight = np.vstack((target.LBS_weight, result.blending.cpu().numpy()))
    # Both acceleration structures belong to the old geometry.
    body.mesh_h = body.KDTree = None
    return body


def _terms(outer, stitches, layers, solved, device):
    if not stitches:
        return None
    def geometry(layer, level):
        v = torch.as_tensor(layer.vertices, dtype=torch.float32, device=device)
        return layer.down(v) if level == 'coarse' else v

    def combine(terms):
        return lambda vertices: sum(term(vertices) for term in terms)

    result = {}
    for level in ('fine', 'coarse'):
        points = geometry(outer, level)
        terms = []
        for stitch in stitches:
            if not 0 <= stitch.inner < len(solved):
                raise ValueError("A connection must refer to a previously fitted layer")
            pairs = getattr(stitch, level)
            fixed = geometry(layers[stitch.inner], level)
            if (pairs.ndim != 2 or pairs.shape[1] != 2 or not len(pairs)
                    or pairs.dtype.kind not in 'iu' or pairs.min() < 0
                    or pairs[:, 0].max() >= len(points) or pairs[:, 1].max() >= len(fixed)):
                raise ValueError(f"Invalid {level} connection indices")
            fit = solved[stitch.inner]
            anchors = fit.coarse if level == 'coarse' else fit.fitted
            terms.append(connection_term(points, fixed, anchors, *pairs.T))
        result[level] = combine(terms)
    return result


def fit_layers(layers, source, target, *, stitches=None, steps=8000, device='cpu', report=None,
               collision_updates=2, adaptive_optimizer=False, optimizer=None):
    if not layers or (stitches is not None and len(stitches) != len(layers)):
        raise ValueError("Supply ordered layers with matching connection lists")
    if any(layer.clearance != "reference" for layer in layers[1:]):
        raise ValueError("Source gap clearance requires the innermost garment layer")
    results = []
    for i, layer in enumerate(layers):
        terms = _terms(layer, stitches[i] if stitches else [], layers, results, device)
        callback = None if report is None else lambda *args, index=i: report(index, *args)
        result = solve(layer, source, target, device=device, steps=steps,
                       connections=terms, report=callback, collision_updates=collision_updates, adaptive_optimizer=adaptive_optimizer, optimizer=optimizer)
        results.append(result)
        if i + 1 < len(layers):
            target = with_inner_layer(target, layer, result)
    return results
