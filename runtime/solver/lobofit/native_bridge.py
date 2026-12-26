"""Restore authored vertex domains without exposing research blend coefficients."""
import numpy as np


def validate_proxy_skin(data, dest, bone_map, name):
    """Validate every original weighted influence by exact name or certified remap."""
    weights=np.asarray(dest["W"]);joint_names=list(dest["joint_names"])
    original_names=list(data["joint_names"]);original_weights=np.asarray(data["W"])
    dest_index={bone:i for i,bone in enumerate(joint_names)}
    if len(dest_index)!=len(joint_names) or len(set(original_names))!=len(original_names):
        raise ValueError(f"{name}: ambiguous native skin names")
    expected=np.zeros_like(weights)
    for j,bone in enumerate(original_names):
        mapped=bone_map.get(bone,bone)
        if mapped in dest_index:
            expected[:,dest_index[mapped]]+=original_weights[:,j]
        elif np.any(original_weights[:,j]>1e-8):
            raise ValueError(f"{name}: target export lost authored joint {bone}")
    if not np.allclose(expected,weights,rtol=0,atol=1e-6):
        raise ValueError(f"{name}: target export changed authored weights before fitting")
    return expected

def restore_meshes(source, archive, destination=None, bone_map=None):
    """Use the original source for correspondence, destination only for game skin order.

    The destination is the application's export of the same untouched MDL against
    its target skeleton. Its topology must match exactly. No nearest-point
    transfer between unrelated garment vertices is permitted.
    """
    positions, skinning = {}, {}
    index = 0
    while f'layer_{index}_meshes' in archive:
        p = f'layer_{index}_'
        faces = np.asarray(archive[p+'faces'])
        corners = np.asarray(archive[p+'source_corners'])
        original = np.asarray(archive[p+'source'])
        fitted = np.asarray(archive[p+'fitted'])
        names = archive[p+'meshes']
        ranges = np.asarray(archive[p+'ranges'])
        if (original.shape != fitted.shape or original.ndim != 2 or original.shape[1] != 3
                or not np.isfinite(original).all() or not np.isfinite(fitted).all()
                or faces.shape != corners.shape or faces.ndim != 2 or faces.shape[1] != 3
                or faces.dtype.kind not in 'iu' or corners.dtype.kind not in 'iu'
                or not len(faces) or faces.min() < 0 or faces.max() >= len(original)
                or ranges.shape != (len(names), 2) or not len(names)
                or ranges[0, 0] != 0 or ranges[-1, 1] != len(original)
                or np.any(ranges[:, 0] >= ranges[:, 1])
                or not np.array_equal(ranges[:-1, 1], ranges[1:, 0])):
            raise ValueError('Invalid fitted geometry correspondence')
        covered = np.zeros(len(faces), dtype=bool)
        for name, (start, end) in zip(names, ranges):
            name = str(name)
            if name in positions:
                raise ValueError(f'Duplicate mesh {name}')
            data = source.data(name)
            dest = destination.data(name) if destination is not None else data
            v = np.asarray(data['V'])
            src_faces = np.asarray(data['F'])
            if (np.asarray(dest['V']).shape != v.shape or
                    not np.array_equal(src_faces, dest['F'])):
                raise ValueError(f'{name}: destination changes authored vertex storage')
            if data.get('UV') is not None and not np.array_equal(data['UV'], dest.get('UV')):
                raise ValueError(f'{name}: destination UV storage differs from source')
            mask = ((faces >= start) & (faces < end)).all(axis=1)
            covered |= mask
            ids, raw = faces[mask].ravel(), corners[mask].ravel()
            if not len(raw) or raw.min() < 0 or raw.max() >= len(v):
                raise ValueError(f'{name}: invalid source corner indices')
            if not np.array_equal(v[raw].astype(np.float32), original[ids].astype(np.float32)):
                raise ValueError(f'{name}: source correspondence mismatch')
            out = v.copy()
            order = np.argsort(raw, kind='stable')
            r, s = raw[order], ids[order]
            same = r[1:] == r[:-1]
            if np.any(np.linalg.norm(fitted[s[1:][same]]-fitted[s[:-1][same]], axis=1) > 1e-6):
                raise ValueError(f'{name}: conflicting fitted positions for authored vertex')
            out[raw] = fitted[ids]
            seen = np.zeros(len(v), dtype=bool)
            seen[raw] = True
            # Degenerate faces can reference corners dropped by indexed_surface.
            # Only exact source-coincident, consistently fitted corners may share
            # a result. Unused storage is left alone; never source an invented fit.
            missing = np.setdiff1d(np.unique(src_faces), np.unique(raw))
            if len(missing):
                lookup = {}
                for i in np.flatnonzero(seen):
                    lookup.setdefault(tuple(v[i].astype(np.float32)), []).append(i)
                for i in missing:
                    choices = lookup.get(tuple(v[i].astype(np.float32)), [])
                    if not choices or np.any(np.linalg.norm(out[choices] - out[choices[0]], axis=1) > 1e-6):
                        raise ValueError(f'{name}: referenced vertex {i} has no unique fitted correspondence')
                    out[i] = out[choices[0]]
            weights = np.asarray(dest['W'])
            joint_names = list(dest['joint_names'])
            if (weights.shape != (len(v), len(joint_names)) or not np.isfinite(weights).all()
                    or np.any(weights < 0) or np.any(weights.sum(axis=1) <= 0)):
                raise ValueError(f'{name}: invalid authored game weights')
            if destination is not None:
                validate_proxy_skin(data,dest,bone_map or {},name)
            positions[name] = out
            skinning[name] = {'weights': weights.copy(), 'joint_names': joint_names,
                              'stage': {'mode': 'lobofit_authored_weights',
                                        'exact_source_weight_preserve': not bool(bone_map and any(bone in bone_map for bone in data['joint_names'])),
                                        'unreferenced_vertices': int(len(v)-len(np.unique(src_faces))),
                                        'degenerate_corners_restored': int(len(missing))}}
        if not covered.all():
            raise ValueError('A fitted face spans unrelated authored mesh domains')
        index += 1
    if not positions:
        raise ValueError('No fitted meshes')
    return positions, skinning
