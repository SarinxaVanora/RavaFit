"""Read native RavaFit inputs for the separate LoBoFit geometry evaluation."""
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from multi_primitive_glb import ProductionGLB
from rbody_v3_loader import get_cached_rbody

from .geometry import build_layer, indexed_surface
from .layers import Stitch, fit_layers
from .rig import avatar, landmarks
from .reference.bone_projection import KeyBonesNames


def _body(spec, side, rig):
    surfaces = []
    for row in spec['slots']:
        selection = row[side]
        library = get_cached_rbody(selection['rbody'])
        code = row.get(side + '_race_code', spec.get(side + '_race_code'))
        surface = library.reference(selection['body'], row['slot'], selection['variant'],
                                    code, surface_mode=row.get(side + '_support_surface', 'body'))
        surfaces.append(surface)
    if not surfaces:
        raise ValueError("No catalogue body selected")
    return avatar(landmarks(rig), surfaces)


def _inputs(spec):
    path = spec['source_glb']
    rest = spec.get('source_rest_glb') or path
    source = ProductionGLB(rest)
    target = ProductionGLB(spec.get('target_rig_glb') or path)
    src = _body(spec, 'source', source)
    dst = _body(spec, 'target', target)
    if spec.get('race_skeleton_retarget') and np.allclose(src.Bones.headArray, dst.Bones.headArray):
        raise ValueError("Race retarget requested with identical rest frames")
    return source, src, dst


def prepare(spec):
    source, src, dst = _inputs(spec)
    rows = spec['lobofit_layers']
    layers, stitches, layout = [], [], []
    used = set()
    for row in rows:
        verts, faces, parts, charts = [], [], [], []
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
            start += len(v)
        if not verts:
            raise ValueError("Empty garment layer")
        layer = build_layer(np.vstack(verts), np.vstack(faces), row['focus'],
                            row.get('coarse_ratio', 1/9), corner_uv=np.vstack(charts))
        layers.append(layer)
        stitches.append([Stitch(s['inner'], np.asarray(s['fine']), np.asarray(s['coarse']))
                         for s in row.get('stitches', [])])
        layout.append(parts)
    return src, dst, layers, stitches, layout


def run(spec, report=None):
    """Only geometry is exported. No game file can be replaced with a diagnostic."""
    path = Path(spec['output_geometry']).resolve()
    if path.suffix != '.npz' or path.exists():
        raise ValueError("Choose a fresh .npz geometry output")
    src, dst, layers, stitches, layout = prepare(spec)
    steps = spec.get('steps', 8000)
    results = fit_layers(layers, src, dst, stitches=stitches, steps=steps,
                         device=spec.get('device', 'cpu'), report=report)
    arrays = {'bones': np.array(KeyBonesNames), 'steps': np.array(steps)}
    summary = []
    for index, (layer, fit, parts) in enumerate(zip(layers, results, layout)):
        prefix = f'layer_{index}_'
        for field in ('initial', 'coarse', 'lifted', 'raw', 'fitted', 'blending'):
            arrays[prefix + field] = getattr(fit, field).cpu().numpy()
        arrays[prefix + 'source'] = layer.vertices
        arrays[prefix + 'faces'] = layer.faces
        arrays[prefix + 'coarse_faces'] = layer.coarse_faces
        arrays[prefix + 'meshes'] = np.asarray([part[0] for part in parts])
        arrays[prefix + 'ranges'] = np.asarray([part[3:] for part in parts])
        arrays[prefix + 'source_faces'] = np.concatenate([part[1] for part in parts])
        arrays[prefix + 'source_corners'] = np.vstack([part[2] for part in parts])
        summary.append({'meshes': arrays[prefix + 'meshes'].tolist(),
                        'coarse': len(fit.initial), 'fine': len(fit.fitted)})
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
                output_geometry=str(path), layers=summary)


def from_spec(filename, report=None):
    return run(json.loads(Path(filename).read_text(encoding='utf-8-sig')), report)
