"""Read native RavaFit inputs for the separate LoBoFit geometry evaluation."""
import json
from dataclasses import replace
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from multi_primitive_glb import ProductionGLB
from rbody_v3_loader import get_cached_rbody

from .geometry import build_layer, indexed_surface
from .seams import joined_layout
from .layers import Stitch, fit_layers
from .rig import avatar, landmarks
from .reference.bone_projection import KeyBonesNames


def _body(spec, side, points):
    surfaces = []
    for row in spec['slots']:
        selection = row[side]
        if selection.get('glb'):
            from .production_spec import reference
            surface = reference(row, side)
        else:
            library = get_cached_rbody(selection['rbody'])
            code = selection.get('payload_race_code', row.get(side + '_race_code', spec.get(side + '_race_code')))
            surface = library.reference(selection['body'], row['slot'], selection['variant'],
                                        code, surface_mode=row.get(side + '_support_surface', 'body'), strip_target_clothing=side=='target')
        # The fitting-only material contract also applies to pre-built specs.
        from .production_spec import anatomical_support_materials
        materials = anatomical_support_materials(
            surface, row.get(side + '_support_surface', 'body'),
            selection.get('support_materials', sorted({m['material'] for m in surface['mesh_records']})))
        if materials is not None:
            chosen = [m for m in surface['mesh_records'] if m['material'] in materials]
            if not chosen or set(materials) != {m['material'] for m in chosen}:
                raise ValueError('Unknown support material')
            chunks, records, vertices = [], [], []
            vo = fo = 0
            for m in chosen:
                faces = surface['F'][m['face_offset']:m['face_offset']+m['face_count']]
                used, inverse = np.unique(faces, return_inverse=True)
                chunks.append(inverse.reshape(-1,3)+vo)
                vertices.append(used)
                records.append(dict(m, vertex_offset=vo, vertex_count=len(used), face_offset=fo))
                vo += len(used)
                fo += len(faces)
            surface = dict(surface, F=np.vstack(chunks), mesh_records=records)
            for key in ('V','N','UV','W'):
                surface[key] = surface[key][np.concatenate(vertices)]
        foot_pose=spec.get('_authored_foot_pose')
        if foot_pose is not None and row['slot']=='Feet':
            # Quantize to the actual game coordinate precision before the
            # shared source/target surface queries, just like unposed support.
            surface=dict(surface,V=foot_pose.transform(surface['V'].astype(np.float32),side=side).astype(np.float32))
        surfaces.append(surface)
    if not surfaces:
        raise ValueError("No catalogue body selected")
    query = spec.get("collision_query", "reference") if side == "target" else "reference"
    body = avatar(points, surfaces, collision_query=query)
    body.native_support_surfaces = tuple(surfaces)
    body.native_points = points
    body.region_slots = np.asarray([row['slot'] for row in spec['slots']])
    body.region_retained = np.asarray([not row.get('temporary_support', False) for row in spec['slots']])
    body.region_vertex_ranges = np.asarray([(sum(len(x['V']) for x in surfaces[:i]), sum(len(x['V']) for x in surfaces[:i+1])) for i in range(len(surfaces))])
    body.region_face_ranges = np.asarray([(sum(len(x['F']) for x in surfaces[:i]), sum(len(x['F']) for x in surfaces[:i+1])) for i in range(len(surfaces))])
    config = spec.get('assembly')
    if isinstance(config, dict) and 'guide_slots' in config:
        slots = config['guide_slots']
        names = [row['slot'] for row in spec['slots']]
        if (not isinstance(slots, list) or not slots
                or any(not isinstance(name, str) or name not in names for name in slots)
                or len(set(slots)) != len(slots)):
            raise ValueError("Expected unique guide slots from the selected body")
        # Keep additional contact surfaces out of the guide optimization.
        selected = [surface for name, surface in zip(names, surfaces) if name in slots]
        body.guide_body = avatar(points, selected, collision_query=query)
    if side == 'target' and 'assembly' in spec:
        body.face_materials = np.asarray([m['material'] for surface in surfaces
                                          for m in surface.get('mesh_records', ())
                                          for _ in range(m['face_count'])])
        if isinstance(config, dict) and config.get('overlay_contact') is True:
            records = [m for surface in surfaces for m in surface.get('mesh_records', ())]
            body.face_parts = np.repeat(np.arange(len(records)), [m['face_count'] for m in records])
    return body


def contact_overlay(spec, target):
    if not spec.get('assembly', {}).get('overlay_contact'):
        return None
    from .overlay import detect
    return detect(target.vertices[target.faces], target.face_parts)


def assembly_options(spec, target):
    """Select a contact view for the experiment only. Never edit body geometry."""
    if 'assembly' not in spec:
        return None, None
    config = spec['assembly']
    if not isinstance(config, dict) or config.keys() - {'guides', 'materials', 'details', 'adaptive', 'guide_slots', 'overlay_contact'}:
        raise ValueError("Invalid assembly configuration")
    guides = config.get('guides')
    if type(guides) is not int or not 1 <= guides <= len(spec['lobofit_layers']):
        raise ValueError("Invalid number of assembly guides")
    if type(config.get('adaptive', False)) is not bool:
        raise ValueError("Expected a boolean adaptive assembly option")
    if type(config.get('overlay_contact', False)) is not bool or (config.get('overlay_contact') and 'materials' in config):
        raise ValueError("Overlay contact requires a boolean and the full target surface")
    if 'details' in config:
        details = config['details']
        if not isinstance(details, dict) or set(details) != {'layer', 'max_span'}:
            raise ValueError("Expected a detail layer and maximum span")
        layer, span = details['layer'], details['max_span']
        if (type(layer) is not int or not guides <= layer < len(spec['lobofit_layers'])
                or type(span) not in (float, int) or not 0 < span < float('inf')):
            raise ValueError("Expected a carried detail layer and positive finite span")
    if 'materials' not in config:
        return guides, None
    names = config['materials']
    if (not isinstance(names, list) or not names or any(not isinstance(n, str) or not n for n in names)
            or len(target.face_materials) != len(target.faces)
            or not set(names).issubset(target.face_materials)):
        raise ValueError("Unknown or missing assembly contact material")
    return guides, np.isin(target.face_materials, names)


def _inputs(spec):
    path = spec['source_glb']
    native_ref=spec.get('_authored_reference') or {}
    rest = native_ref.get('source_rest_glb') or spec.get('source_rest_glb') or path
    source = ProductionGLB(rest)
    if 'target_skeleton' in spec and spec['target_skeleton'] is not None:
        if not spec['target_skeleton']:
            raise ValueError("Empty target skeleton path")
        from .sklb import landmarks_from_skeleton
        if spec.get('target_rig_glb'):
            raise ValueError("Choose only one target rig")
        codes = {row.get('target_race_code', spec.get('target_race_code')) for row in spec['slots']}
        if spec.get('target_race_code') is not None:
            codes.add(spec['target_race_code'])
        if len(codes) != 1:
            raise ValueError("Expected one target skeleton race")
        target = landmarks_from_skeleton(spec['target_skeleton'], codes.pop())
    else:
        target = landmarks(ProductionGLB(native_ref.get('target_rig_glb') or spec.get('target_rig_glb') or path))
    src = _body(spec, 'source', landmarks(source))
    dst = _body(spec, 'target', target)
    if spec.get('race_skeleton_retarget') and np.allclose(src.Bones.headArray, dst.Bones.headArray):
        raise ValueError("Race retarget requested with identical rest frames")
    return source, src, dst


def prepare(spec):
    source, src, dst = _inputs(spec)
    rows = spec['lobofit_layers']
    guides, _ = assembly_options(spec, dst)
    layers, stitches, layout = [], [], []
    used = set()
    for index, row in enumerate(rows):
        verts, faces, parts, charts, authored_weights = [], [], [], [], []
        joint_names = None
        start = 0
        for name in row['meshes']:
            if name in used or source.mesh_names().count(name) != 1:
                raise ValueError(f"Missing, ambiguous or repeated garment mesh {name}")
            used.add(name)
            data = source.data(name)
            v, f, original = indexed_surface(data['V'], data['F'])
            parts.append((name, original, data['F'][original], start, start + len(v)))
            uv = data.get('UV')
            charts.append(np.full((*f.shape, 2), np.nan) if uv is None
                          else uv[data['F'][original], :2])
            verts.append(v)
            faces.append(f + start)
            w = data.get('W')
            names = data.get('joint_names')
            if w is not None and names is not None:
                if joint_names is None:joint_names=list(names)
                if set(names)==set(joint_names):
                    raw_weights=np.asarray(w)[data['F'][original].ravel()][:,[list(names).index(n) for n in joint_names]]
                    ids=f.ravel();_,first=np.unique(ids,return_index=True)
                    chosen=raw_weights[first].copy()
                    bad=ids[np.abs(raw_weights-chosen[ids]).sum(1)>2/255+1e-6]
                    chosen[bad]=np.nan
                    authored_weights.append(chosen)
                else:authored_weights.append(None)
            else:authored_weights.append(None)
            start += len(v)
        if not verts:
            raise ValueError("Empty garment layer")
        ratio = row.get('coarse_ratio', 1/9)
        if not 0 < ratio <= 1:
            raise ValueError('Coarse face ratio must be in (0, 1]')
        # Shared assembly carries these layers at authored density. Their
        # coarse proxy is never optimized or sampled, so do not run expensive
        # UV collapse and intersection checks for an unused representation.
        if guides is not None and index >= guides:
            ratio = 1.0
        authored_v, authored_f = np.vstack(verts), np.vstack(faces)
        joined_v, joined_f, authored_map, join_count = joined_layout(
            authored_v, authored_f, [part[3:] for part in parts],
            np.vstack(authored_weights) if all(w is not None for w in authored_weights) else None)
        layer = build_layer(joined_v, joined_f, row['focus'],
                            ratio, corner_uv=np.vstack(charts))
        layers.append(replace(layer, clearance=row.get("clearance", "reference"),
                              authored_vertices=authored_v if authored_map is not None else None,
                              authored_faces=authored_f if authored_map is not None else None,
                              authored_to_joined=authored_map, joined_edges=join_count))
        stitches.append([Stitch(s['inner'], np.asarray(s['fine']), np.asarray(s['coarse']))
                         for s in row.get('stitches', [])])
        layout.append(parts)
    return src, dst, layers, stitches, layout


def run(spec, report=None, optimizer=None):
    """Internal source-local geometry objective; never a native conversion entry point."""
    path = Path(spec['output_geometry']).resolve()
    if path.suffix != '.npz' or path.exists():
        raise ValueError("Choose a fresh .npz geometry output")
    src, dst, layers, stitches, layout = prepare(spec)
    steps = spec.get('steps', 8000)
    updates = spec.get("collision_updates", 2)
    adaptive_optimizer=spec.get('adaptive_optimizer',False)
    if type(adaptive_optimizer) is not bool:
        raise ValueError('Adaptive optimizer must be boolean')
    guides, mask = assembly_options(spec, dst)
    if guides and (any(stitches[guides:]) or any(layer.clearance != 'reference' for layer in layers[guides:])):
        raise ValueError("Carried layers cannot request stitches or individual clearance")
    from .reference.cpu_projection import projection_stats
    projection_before=projection_stats()
    results = fit_layers(layers[:guides], getattr(src, 'guide_body', src), getattr(dst, 'guide_body', dst),
                         stitches=stitches[:guides], steps=steps,
                         device=spec.get('device', 'cpu'), report=report, collision_updates=updates, adaptive_optimizer=adaptive_optimizer, optimizer=optimizer)
    projection={key:value-projection_before[key] for key,value in projection_stats().items()}
    arrays = {'bones': np.array(KeyBonesNames), 'steps': np.array(steps)}
    for side, body in (('source', src), ('target', dst)):
        for field in ('region_slots','region_retained','region_vertex_ranges','region_face_ranges'):
            arrays[side + '_' + field] = getattr(body, field)
        arrays[side + '_frames'] = np.stack([body.Bones.headArray, body.Bones.tailArray], axis=1)
    arrays['collision_updates'] = np.array(updates)
    arrays['adaptive_optimizer']=np.array(adaptive_optimizer)
    optimization=[r.optimization for r in results]
    arrays['optimization']=np.asarray(json.dumps(optimization,sort_keys=True))
    arrays['cpu_projection']=np.asarray(json.dumps(projection,sort_keys=True))
    arrays['collision_query'] = np.asarray(spec.get('collision_query', 'reference'))
    summary = []
    if guides:
        from .assembly import assemble
        arrays['assembly'] = np.asarray(json.dumps(spec['assembly'], sort_keys=True))
        if 'guide_slots' in spec['assembly']:
            arrays['contact_slots'] = np.asarray([row['slot'] for row in spec['slots']])
        target_faces = dst.faces if mask is None else dst.faces[mask]
        vertices = [layer.vertices for layer in layers]
        faces = [layer.faces for layer in layers]
        assembled = assemble(vertices, faces,
                             [fit.raw.cpu().numpy() for fit in results],
                             src.vertices[src.faces], dst.vertices[target_faces],
                             adaptive=spec['assembly'].get('adaptive', False),
                             overlay=contact_overlay(spec, dst))
        if 'details' in spec['assembly']:
            from .details import retain_details
            details = spec['assembly']['details']
            assembled[details['layer']] = retain_details(
                vertices, faces, assembled, dst.vertices[dst.faces], **details)
    for index, (layer, parts) in enumerate(zip(layers, layout)):
        prefix = f'layer_{index}_'
        if index < len(results):
            for field in ('initial', 'coarse', 'lifted', 'raw', 'fitted', 'blending'):
                arrays[prefix + field] = getattr(results[index], field).cpu().numpy()
            if guides:
                arrays[prefix + 'individual'] = arrays[prefix + 'fitted']
        if guides:
            arrays[prefix + 'fitted'] = assembled[index]
        arrays[prefix + 'clearance'] = np.asarray(layer.clearance)
        if layer.authored_to_joined is not None:
            # Restore the original per-part storage layout only after solving.
            # Every duplicate endpoint receives the identical fitted position.
            for field in ('lifted','raw','fitted','blending','individual'):
                key = prefix + field
                if key in arrays:
                    arrays[key] = arrays[key][layer.authored_to_joined]
            arrays[prefix + 'source'] = layer.authored_vertices
            arrays[prefix + 'faces'] = layer.authored_faces
            arrays[prefix + 'joined_edges'] = np.asarray(layer.joined_edges)
        else:
            arrays[prefix + 'source'] = layer.vertices
            arrays[prefix + 'faces'] = layer.faces
        arrays[prefix + 'coarse_faces'] = layer.coarse_faces
        arrays[prefix + 'meshes'] = np.asarray([part[0] for part in parts])
        arrays[prefix + 'ranges'] = np.asarray([part[3:] for part in parts])
        arrays[prefix + 'source_faces'] = np.concatenate([part[1] for part in parts])
        arrays[prefix + 'source_corners'] = np.vstack([part[2] for part in parts])
        summary.append({'meshes': arrays[prefix + 'meshes'].tolist(), 'clearance': layer.clearance,
                        'coarse': len(results[index].initial) if index < len(results) else None,
                        'fine': len(layer.vertices), 'joined_edges': layer.joined_edges})
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        partial = Path(temp.name)
    try:
        with partial.open('wb') as stream:
            np.savez(stream, **arrays)
        # Linking after close publishes atomically without replacing a concurrent run.
        path.hardlink_to(partial)
    finally:
        partial.unlink(missing_ok=True)
    return dict(ok=True, solver='lobofit', geometry_only=True, steps_per_level=steps,
                output_geometry=str(path), layers=summary, collision_query=str(arrays['collision_query']),
                collision_updates=updates,optimization=optimization,adaptive_optimizer=adaptive_optimizer,cpu_projection=projection)
