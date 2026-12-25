"""Coarse-to-fine LoBoFit, parameterised for arbitrary paired avatars."""
from dataclasses import dataclass, field

import numpy as np
import torch

from .reference.data_IO import float_numpy_to_tensor, int_numpy_to_tensor
from .reference.GarmentDeformer import GarmentDeformer, abk_fit_focus
from .reference.mesh_Geo import LaplacianOperator, MeshTopology
from .reference.mesh_utils import sample_from_faces
from .reference.object_Handle import GarmentMesh
from .reference.optimize import W_SCALE, optimize_garment_deformer


@dataclass(frozen=True)
class Sampling:
    """For each output row, three indices into the input and barycentric weights."""
    indices: np.ndarray
    weights: np.ndarray

    def __call__(self, values):
        i, w = self.indices, self.weights
        if (i.ndim != 2 or i.shape[1] != 3 or w.shape != i.shape or not len(i)
                or i.dtype.kind not in 'iu' or i.min() < 0 or i.max() >= len(values)
                or not np.isfinite(w).all() or not np.allclose(w.sum(1), 1, atol=1e-5)):
            raise ValueError("Invalid LoBoFit sampling map")
        return sample_from_faces(values, int_numpy_to_tensor(i, values.device),
                                 float_numpy_to_tensor(w, values.device))


@dataclass(frozen=True)
class Layer:
    vertices: np.ndarray
    faces: np.ndarray
    coarse_faces: np.ndarray
    down: Sampling
    up: Sampling
    focus: str
    # Source pose can differ from the pose used to derive the fit region.
    canonical: np.ndarray | None = None
    clearance: str = "reference"
    authored_vertices: np.ndarray | None = None
    authored_faces: np.ndarray | None = None
    authored_to_joined: np.ndarray | None = None
    joined_edges: int = 0


@dataclass(frozen=True)
class Result:
    initial: torch.Tensor
    coarse: torch.Tensor
    lifted: torch.Tensor
    raw: torch.Tensor
    fitted: torch.Tensor
    blending: torch.Tensor
    optimization: dict = field(default_factory=dict)


def connection_term(source, fixed, fixed_fitted, outer_ids, inner_ids):
    """Appendix A.4, eq. 19. Only the current layer is trainable."""
    rest = torch.linalg.vector_norm(source[outer_ids] - fixed[inner_ids], dim=1).detach()
    anchors = fixed_fitted[inner_ids].detach()

    def energy(positions):
        length = torch.linalg.vector_norm(positions[outer_ids] - anchors, dim=1)
        return (length - rest).square().sum()

    return energy


def _check_mesh(v, f):
    if (v.ndim != 2 or v.shape[1] != 3 or not torch.isfinite(v).all()
            or f.ndim != 2 or f.shape[1] != 3 or not len(f) or f.dtype.kind not in 'iu'
            or f.min() < 0 or f.max() >= len(v)):
        raise ValueError("Expected finite vertices and indexed triangles")


def solve(layer, source, target, *, canonical_body=None, device="cpu", steps=8000,
          connections=None, report=None, collision_updates=2, adaptive_optimizer=False, optimizer=None):
    """One garment layer. Return both pre- and post-displacement positions."""
    if layer.focus not in ("all", "waist", "torso", "torso_waist"):
        raise ValueError("Unknown fit region")
    if layer.clearance not in ("reference", "source_gap"):
        raise ValueError("Unknown clearance mode")
    if type(steps) is not int or steps < 4 or steps % 4:
        raise ValueError("Steps must be a positive multiple of four")
    # The upstream schedule uses integer division after the bone-ray phase.
    # Both phases must have a positive integral interval.
    if (type(collision_updates) is not int or collision_updates < 1
            or (steps // 2) % collision_updates):
        raise ValueError("Collision updates must be a positive divisor of half the steps")
    if type(adaptive_optimizer) is not bool:
        raise ValueError("Adaptive optimizer must be boolean")
    device = torch.device(device)
    can = source if canonical_body is None else canonical_body
    fine = float_numpy_to_tensor(layer.vertices, device)
    canonical = fine if layer.canonical is None else float_numpy_to_tensor(layer.canonical, device)
    if canonical.shape != fine.shape or not torch.isfinite(canonical).all():
        raise ValueError("Incompatible canonical garment")
    coarse = layer.down(fine)
    rest = layer.down(canonical)
    _check_mesh(fine, layer.faces)
    _check_mesh(coarse, layer.coarse_faces)
    if len(layer.up.indices) != len(fine):
        raise ValueError("Missing fine garment vertices")
    garment = GarmentMesh(body_info=can)
    garment.update_mesh_geo_info(rest.cpu().numpy(), layer.coarse_faces)
    garment.create_garment_bone_weights(device=device)
    weights = garment.LBS_weight
    _, coords = source.verts_project_to_abk(coarse)
    initial = target.abk_project_to_verts(coords, weights)
    bones = target.get_bones_information(device)

    statistics={}

    def level(name, v, f, pose, start, local, blend, lr, hits):
        _, abk = can.verts_project_to_abk(pose)
        focus = abk_fit_focus(abk, fit_mode=layer.focus)
        topology = MeshTopology(len(v), f)
        topology.to_tensor(device)
        lap = LaplacianOperator(v, int_numpy_to_tensor(f, device))
        model = GarmentDeformer(local, blend, *bones, w_scale=W_SCALE).to(device)
        adam = torch.optim.AdamW(model.parameters(), lr=lr, betas=(.9, .999),
                                 amsgrad=True, fused=True)
        callback = None if report is None else lambda i, loss: report(name, i, loss)
        result = (optimizer or optimize_garment_deformer)(
            model, adam, blend, start, v, topology, lap, focus, source, target,
            iterations=steps, iter_update_hits=hits, update_factor=collision_updates, if_opt_w=True,
            connection=None if connections is None else connections.get(name),
            report=callback, adaptive=adaptive_optimizer, statistics=statistics.setdefault(name,{}))
        if any(not torch.isfinite(x).all() for x in result):
            raise FloatingPointError(f"Non-finite LoBoFit output at {name} resolution")
        return result

    low, _, _, low_w = level("coarse", coarse, layer.coarse_faces, rest, initial,
                             coords, weights, .005, steps // 2)
    lifted = layer.up(low)
    _, local = target.verts_project_to_abk(lifted)
    final, raw, _, blend = level("fine", fine, layer.faces, canonical, lifted,
                                 local, layer.up(low_w), .001, -1)
    if layer.clearance == "source_gap":
        from .clearance import source_gap
        adjusted = source_gap(layer.vertices, layer.faces, raw.cpu().numpy(),
                              source.vertices[source.faces], target.vertices[target.faces],
                              fallback=final.cpu().numpy())
        final = torch.as_tensor(adjusted, device=device, dtype=raw.dtype)
        if not torch.isfinite(final).all():
            raise FloatingPointError("Non-finite clearance output")
    return Result(initial, low, lifted, raw, final, blend, statistics)
