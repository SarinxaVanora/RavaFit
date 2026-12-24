"""Read-only measurements for diagnostic LoBoFit outputs, in game model units."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from surface_distance import closest_surface, crossings
from .geometry import _components
from .ffxiv import _inputs, assembly_options, contact_overlay
from .reference.bone_projection import KeyBonesNames


def _self_pairs(triangles, faces, corners, ranges):
    """Return nonadjacent crossing pairs under solver and original GLB adjacency."""
    pairs = crossings(triangles, triangles)
    a, b = pairs[pairs[:, 0] < pairs[:, 1]].T

    def adjacent(indices):
        return (indices[a, :, None] == indices[b, None, :]).any(axis=(1, 2))

    # Different mesh names have independent corner indices.
    parts = np.searchsorted(ranges[:, 1], faces[:, 0], side="right")
    welded = ~adjacent(faces)
    original = ~adjacent(corners) | (parts[a] != parts[b])
    return tuple(np.column_stack((a[m], b[m])) for m in (welded, original))


def _self_faces(triangles, faces, corners, ranges):
    return tuple(len(np.unique(p)) for p in _self_pairs(triangles, faces, corners, ranges))


def _changes(before, after):
    """Compare identities on the unchanged garment topology, never body indices."""
    return dict(retained=len(before & after), added=len(after - before),
                removed=len(before - after))


def _contacts(pairs, left, right, *, same_layer=False):
    # Welded connectivity defines pieces. Original corners still decide
    # adjacency. A buckle meeting a band is different from a folded band.
    a, b = pairs.T
    components = np.column_stack((left[a], right[b]))
    if same_layer:
        components.sort(axis=1)
    within = int((components[:, 0] == components[:, 1]).sum()) if same_layer else 0
    distinct = components[components[:, 0] != components[:, 1]] if same_layer else components
    return dict(face_pairs=set(map(tuple, pairs)), piece_pairs=set(map(tuple, distinct)),
                within_piece=within)


def _comparison(source, current):
    return dict(pairs=len(current['face_pairs']), within_piece_pairs=current['within_piece'],
                contacting_piece_pairs=len(current['piece_pairs']),
                face_pair_changes=_changes(source['face_pairs'], current['face_pairs']),
                piece_pair_changes=_changes(source['piece_pairs'], current['piece_pairs']))


def _support_gap(original, current):
    """Follow the same source vertices, including ones that drift away."""
    near = original < .01
    if not near.any():
        return dict(vertices=0)
    return dict(vertices=int(near.sum()), source_median=float(np.median(original[near])),
                fitted_median=float(np.median(current[near])),
                p95_absolute_change=float(np.percentile(abs(current[near] - original[near]), 95)))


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
    source_body_faces, source_contacts, support, pieces = {}, {}, {}, {}
    tree = cKDTree(source.vertices)
    with np.load(spec["output_geometry"], allow_pickle=False) as data:
        guides, mask = assembly_options(spec, target)
        if ('assembly' in data) != bool(guides) or (guides and json.loads(str(data['assembly'])) != spec['assembly']):
            raise ValueError("Output and assembly options disagree")
        if guides and 'guide_slots' in spec['assembly']:
            if 'contact_slots' not in data or data['contact_slots'].tolist() != [row['slot'] for row in spec['slots']]:
                raise ValueError("Output and assembly contact slots disagree")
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
        overlay = contact_overlay(spec, target)
        for side, body in (("source", source), ("lifted", target),
                           ("raw", target), ("fitted", target)):
            body_triangles = body.vertices[body.faces].astype(float)
            previous = []
            for index, layer in enumerate(spec['lobofit_layers']):
                if guides and index >= guides and side in ('raw', 'lifted'):
                    continue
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
                welded, pairs = _self_pairs(t, f, data[key+'source_corners'], data[key+'ranges'])
                body_faces = set(cross[:, 0])
                if side == 'source':
                    labels = _components(len(v), np.vstack((f[:, :2], f[:, 1:])))
                    pieces[index] = labels[f[:, 0]]
                    source_body_faces[index] = body_faces
                part = pieces[index]
                own = _contacts(pairs, part, part, same_layer=True)
                if side == 'source':
                    source_contacts[index, index] = own
                interfaces = []
                for j, other in enumerate(previous):
                    contact = _contacts(crossings(t, other), part, pieces[j])
                    if side == 'source':
                        source_contacts[index, j] = contact
                        support[index, j] = closest_surface(v, other)[3]
                    interface = _comparison(source_contacts[index, j], contact)
                    interface['inner_layer'] = j
                    if side == 'fitted':
                        interface['source_neighbours'] = _support_gap(
                            support[index, j], closest_surface(v, other)[3])
                    interfaces.append(interface)
                previous.append(t)
                row = dict(side=side, clearance=mode, meshes=layer["meshes"], vertices=len(v), triangles=len(f),
                           inward_vertices=int((signed < -1e-5).sum()),
                           max_inward_projection=max(0., -float(signed.min())),
                           gap_p05_p50_p95=np.percentile(gap, [5, 50, 95]).tolist(),
                           body_faces=len(body_faces),
                           body_face_changes=_changes(source_body_faces[index], body_faces),
                           self_faces=len(np.unique(welded)), original_index_self_faces=len(np.unique(pairs)),
                           self_contacts=_comparison(source_contacts[index, index], own),
                           inner_pairs=sum(r['pairs'] for r in interfaces), interfaces=interfaces)
                if guides:
                    row['role'] = 'guide' if index < guides else 'carried'
                    if side == 'fitted' and mask is not None:
                        selected = mask[cross[:, 1]]
                        row['selected_body_faces'] = len(np.unique(cross[selected, 0]))
                        row['excluded_body_faces'] = len(np.unique(cross[~selected, 0]))
                if side == "source":
                    nearest = tree.query(v)[1]
                    original_gaps[index] = (gap, source.LBS_weight[nearest].argmax(axis=1))
                if side != "source":
                    delta = np.linalg.norm(v - data[key+'source'], axis=1)
                    row['displacement_p50_p95_max'] = np.percentile(delta, [50, 95, 100]).tolist()
                if side == "fitted":
                    baseline, regions = original_gaps[index]
                    if overlay is not None:
                        row['overlay_review'] = overlay.review(v, f, body_triangles)
                    row['gap_change'] = _gap_change(baseline, gap, regions)
                if side == "fitted" and (not guides or index < guides):
                    correction = np.linalg.norm(v - data[key+'raw'], axis=1)
                    row['displaced_vertices'] = int((correction > 0).sum())
                    row['negative_blend_rows'] = int((data[key+'blending'] < 0).any(axis=1).sum())
                rows.append(row)
        result = dict(steps_per_level=int(data["steps"]), collision_query=query,
                      collision_updates=updates, measurements=rows)
        if guides:
            result['assembly'] = spec['assembly']
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    print(json.dumps(audit(json.loads(parser.parse_args().spec.read_text(encoding='utf-8-sig'))),
                     indent=2))
