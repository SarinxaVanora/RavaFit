"""Read-only measurements for diagnostic LoBoFit outputs, in game model units."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from surface_distance import crossings
from .ffxiv import _inputs


def _self_faces(triangles, faces, corners, ranges):
    """Count affected faces using both solver and original GLB adjacency."""
    pairs = crossings(triangles, triangles)
    a, b = pairs[pairs[:, 0] < pairs[:, 1]].T

    def adjacent(indices):
        return (indices[a, :, None] == indices[b, None, :]).any(axis=(1, 2))

    # Different mesh names have independent corner indices.
    parts = np.searchsorted(ranges[:, 1], faces[:, 0], side="right")
    welded = ~adjacent(faces)
    original = ~adjacent(corners) | (parts[a] != parts[b])
    return tuple(len(np.union1d(a[mask], b[mask])) for mask in (welded, original))


def audit(spec):
    _, source, target = _inputs(spec)
    rows = []
    with np.load(spec["output_geometry"], allow_pickle=False) as data:
        query = str(data['collision_query']) if 'collision_query' in data else 'reference'
        updates = int(data['collision_updates']) if 'collision_updates' in data else 2
        if updates != spec.get('collision_updates', 2):
            raise ValueError("Output and collision update count disagree")
        if query != spec.get("collision_query", "reference"):
            raise ValueError("Output and collision query disagree")
        for side, body in (("source", source), ("target", target)):
            key = side + "_frames"
            frames = np.stack([body.Bones.headArray, body.Bones.tailArray], axis=1)
            if key in data and not np.allclose(data[key], frames, atol=1e-7, rtol=0):
                raise ValueError(f"Output and {side} skeleton disagree")
        for side, body in (("source", source), ("lifted", target),
                           ("raw", target), ("fitted", target)):
            body_triangles = body.vertices[body.faces].astype(float)
            previous = []
            for index, layer in enumerate(spec['lobofit_layers']):
                key = f'layer_{index}_'
                if data[key+'meshes'].tolist() != layer["meshes"]:
                    raise ValueError("Output and layer order disagree")
                f = data[key+'faces']
                v = data[key+side].astype(float)
                t = v[f]
                # Measure the gap to the actual avatar, excluding other garment layers.
                points = torch.as_tensor(v, dtype=torch.float32)
                closest, normals = body.query_nn(points)
                signed = ((points - closest) * normals).sum(dim=1).numpy()
                gap = torch.linalg.vector_norm(points - closest, dim=1).numpy()
                cross = crossings(t, body_triangles)
                same, original = _self_faces(t, f, data[key+'source_corners'], data[key+'ranges'])
                inner = sum(len(crossings(t, other)) for other in previous)
                previous.append(t)
                row = dict(side=side, meshes=layer["meshes"], vertices=len(v), triangles=len(f),
                           inward_vertices=int((signed < -1e-5).sum()),
                           max_inward_projection=max(0., -float(signed.min())),
                           gap_p05_p50_p95=np.percentile(gap, [5, 50, 95]).tolist(),
                           body_faces=len(np.unique(cross[:, 0])),
                           self_faces=same, original_index_self_faces=original, inner_pairs=inner)
                if side != "source":
                    delta = np.linalg.norm(v - data[key+'source'], axis=1)
                    row['displacement_p50_p95_max'] = np.percentile(delta, [50, 95, 100]).tolist()
                if side == "fitted":
                    correction = np.linalg.norm(v - data[key+'raw'], axis=1)
                    row['displaced_vertices'] = int((correction > 0).sum())
                    row['negative_blend_rows'] = int((data[key+'blending'] < 0).any(axis=1).sum())
                rows.append(row)
        return dict(steps_per_level=int(data["steps"]), collision_query=query,
                    collision_updates=updates, measurements=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    print(json.dumps(audit(json.loads(parser.parse_args().spec.read_text(encoding='utf-8-sig'))),
                     indent=2))
