"""Optional target surface queries for the FFXIV adapter."""
import numpy as np
import torch

from .reference.mesh_Geo import MeshHandling
from .reference.mesh_utils import compute_face_normals, compute_mesh_areas
from .reference.object_Handle import BodyMesh


class SurfaceBody(BodyMesh):
    """Keep the reference refresh schedule, substituting closest surface hits."""

    @torch.no_grad()
    def query_pontential_collision(self, query_verts):
        # Method spelling is the public hook used by the upstream optimizer.
        if self.mesh_h is None:
            self.mesh_h = MeshHandling(self.vertices, self.faces)
        points, ids, _ = self.mesh_h.querry_nearest_points(
            query_verts.detach().to(device='cpu', dtype=torch.float32).numpy())
        if (np.any(ids >= len(self.faces)) or not np.isfinite(points).all()):
            raise ValueError("Invalid closest point on the target surface")
        device = query_verts.device
        indices = torch.as_tensor(ids.astype(np.int64), device=device)
        hits = torch.as_tensor(points, device=device)
        vertices = torch.as_tensor(self.vertices, dtype=torch.float32, device=device)
        faces = torch.as_tensor(self.faces, dtype=torch.long, device=device)[indices]
        return (indices, hits, compute_face_normals(vertices, faces),
                compute_mesh_areas(vertices, faces))
