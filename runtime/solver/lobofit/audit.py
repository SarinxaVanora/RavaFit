"""Read-only measurements for diagnostic LoBoFit outputs, in game model units."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from surface_distance import crossings
from .ffxiv import _inputs
from .reference.bone_projection import KeyBonesNames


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


def _gap_change(source, fitted, bone_ids):
    """Keep source membership fixed even if a sleeve moves closer to the torso."""
    error = np.abs(fitted - source)
    regions = {}
    for i in np.unique(bone_ids):
        mask = bone_ids == i
        regions[KeyBonesNames[i]] = {
            'vertices': int(mask.sum()),
            'median_source': float(np.median(source[mask])),
            'median_fitted': float(np.median(fitted[mask])),
            'p95_absolute_error': float(np.percentile(error[mask], 95)),
        }
    return dict(absolute_error_p50_p95=np.percentile(error, [50, 95]).tolist(),
                by_source_bone=regions)


def audit(spec):
    _, source, target = _inputs(spec)
    rows = []
    original_gaps = {}
    tree = cKDTree(source.vertices)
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
                mode = str(data[key+'clearance']) if key+'clearance' in data else 'reference'
                if layer.get('clearance', 'reference') != mode:
                    raise ValueError("Output and clearance mode disagree")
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
                row = dict(side=side, clearance=mode, meshes=layer["meshes"], vertices=len(v), triangles=len(f),
                           inward_vertices=int((signed < -1e-5).sum()),
                           max_inward_projection=max(0., -float(signed.min())),
                           gap_p05_p50_p95=np.percentile(gap, [5, 50, 95]).tolist(),
                           body_faces=len(np.unique(cross[:, 0])),
                           self_faces=same, original_index_self_faces=original, inner_pairs=inner)
                if side == "source":
                    nearest = tree.query(v)[1]
                    original_gaps[index] = (gap, source.LBS_weight[nearest].argmax(axis=1))
                if side != "source":
                    delta = np.linalg.norm(v - data[key+'source'], axis=1)
                    row['displacement_p50_p95_max'] = np.percentile(delta, [50, 95, 100]).tolist()
                if side == "fitted":
                    baseline, regions = original_gaps[index]
                    row['gap_change'] = _gap_change(baseline, gap, regions)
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
