from __future__ import annotations

import hashlib
import json
import re
import struct
from pathlib import Path
from typing import Any

MODEL_DATA_FMT = '<8hHBBHBBffHhBBBB6h'
USAGE = {0:'POSITION',1:'BONE_WEIGHT',2:'BONE_INDEX',3:'NORMAL',4:'TEXCOORD',5:'FLOW',6:'BINORMAL',7:'COLOR'}
TYPE = {0:'FLOAT1',1:'FLOAT2',2:'FLOAT3',3:'FLOAT4',5:'UBYTE4',6:'SHORT2',7:'SHORT4',8:'UBYTE4N',9:'SHORT2N',10:'SHORT4N',13:'HALF2',14:'HALF4',17:'UBYTE8'}

MODEL_DATA_KEYS = [
    'MeshCount','AttributeCount','MeshPartCount','MaterialCount','BoneCount','BoneSetCount','ShapeCount','ShapePartCount',
    'ShapeDataCount','LoDCount','Flags1','ElementIdCount','TerrainShadowMeshCount','Flags2','ModelClip','ShadowClip',
    'FurnitureBBoxCount','TerrainShadowPartCount','Flags3','BgChange','BgCrest','NeckMorph','BoneSetSize','Unknown13',
    'Patch72','Unknown15','Unknown16','Unknown17',
]
_MESH_RE = re.compile(r'^mesh\s+(?P<mesh>\d+)(?:[.-](?P<sub>\d+))?$', re.IGNORECASE)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _parse_mesh_name(name: str) -> tuple[int, int] | None:
    match = _MESH_RE.match(str(name or ''))
    return None if match is None else (int(match.group('mesh')), int(match.group('sub') or 0))


def _parse(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    data = bytearray(path.read_bytes())
    if len(data) < 68:
        raise ValueError(f'MDL is too small: {path}')
    version16 = struct.unpack_from('<H', data, 0)[0]
    mdl_version = 6 if version16 >= 6 else 5
    if mdl_version < 6:
        raise NotImplementedError('Native body graft currently requires FFXIV MDL v6 bone-set layout.')

    mesh_count = struct.unpack_from('<H', data, 12)[0]
    if mesh_count <= 0 or 68 + 136 * mesh_count >= len(data):
        raise ValueError(f'Invalid MDL mesh count {mesh_count}: {path}')

    declarations = []
    for mesh_index in range(mesh_count):
        start = 68 + mesh_index * 136
        declarations.append(bytes(data[start:start + 136]))

    off = 68 + 136 * mesh_count
    _, path_size = struct.unpack_from('<ii', data, off)
    off += 8
    path_block = bytes(data[off:off + path_size])
    off += path_size
    radius = struct.unpack_from('<f', data, off)[0]
    off += 4
    model_data_offset = off
    values = struct.unpack_from(MODEL_DATA_FMT, data, off)
    off += struct.calcsize(MODEL_DATA_FMT)
    model_data = {'Radius': radius, **dict(zip(MODEL_DATA_KEYS, values))}
    off += model_data['ElementIdCount'] * 32

    lods = []
    for _ in range(3):
        lod_offset = off
        std_i, std_c = struct.unpack_from('<HH', data, off); off += 4
        mdl_range, tex_range = struct.unpack_from('<ff', data, off); off += 8
        water = struct.unpack_from('<HH', data, off); off += 4
        shadow = struct.unpack_from('<HH', data, off); off += 4
        terrain = struct.unpack_from('<HH', data, off); off += 4
        fog = struct.unpack_from('<HH', data, off); off += 4
        edge_size, edge_off, u6, u7, vsize, isize, voff, ioff = struct.unpack_from('<8i', data, off); off += 32
        lods.append({
            'std_i': std_i, 'std_c': std_c, 'water': water, 'shadow': shadow, 'terrain': terrain, 'fog': fog,
            'vsize': vsize, 'isize': isize, 'voff': voff, 'ioff': ioff, 'struct_off': lod_offset,
        })

    infos = []
    for lod in lods:
        count = lod['std_c'] + lod['water'][1] + lod['shadow'][1] + lod['fog'][1]
        rows = []
        for _ in range(count):
            struct_offset = off
            vals = struct.unpack_from('<iihhhhiiiiBBBB', data, off); off += 36
            rows.append({
                'vcount': vals[0], 'icount': vals[1], 'mat': vals[2], 'part_index': vals[3], 'part_count': vals[4],
                'bone_set': vals[5], 'idxoff': vals[6], 'vdo': [vals[7], vals[8], vals[9]],
                'stride': [vals[10], vals[11], vals[12]], 'stream_count': vals[13], 'struct_off': struct_offset,
            })
        infos.append(rows)

    off += model_data['AttributeCount'] * 4
    off += lods[0]['terrain'][1] * 20

    # Preserve MeshPart.AttributeMask; piercing/visibility IMC depends on it.
    mesh_parts_start = off
    mesh_parts = []
    for part_index in range(model_data['MeshPartCount']):
        struct_offset = off
        index_offset, index_count, attribute_mask, bone_start, bone_count = struct.unpack_from('<IIIHH', data, off)
        off += 16
        mesh_parts.append({
            'index_offset': index_offset, 'index_count': index_count, 'attribute_mask': attribute_mask,
            'bone_start': bone_start, 'bone_count': bone_count, 'struct_off': struct_offset, 'part_index': part_index,
        })
    for rows in infos:
        for info in rows:
            start = int(info['part_index']); count = int(info['part_count'])
            if start < 0 or count < 0 or start + count > len(mesh_parts):
                raise ValueError(f'Invalid MeshPart range {start}+{count} in {path}.')
            info['parts'] = mesh_parts[start:start + count]
    mesh_parts_end = off
    off += model_data['TerrainShadowPartCount'] * 12
    off += model_data['MaterialCount'] * 4
    off += model_data['BoneCount'] * 4

    bone_set_start = off
    bone_set_end = bone_set_start + model_data['BoneSetSize'] * 2 + model_data['BoneSetCount'] * 4
    bone_sets = []
    bone_set_meta = []
    meta = []
    for _ in range(model_data['BoneSetCount']):
        a, count = struct.unpack_from('<hh', data, off)
        meta.append((a, count, off))
        off += 4
    for _, count, meta_off in meta:
        data_off = off
        values = list(struct.unpack_from('<' + 'h' * count, data, off)) if count else []
        off += 2 * count
        if count % 2:
            off += 2
        bone_sets.append(values)
        bone_set_meta.append({'meta_off': meta_off, 'data_off': data_off, 'count': count})
    off = bone_set_end

    strings = [item.decode('utf-8', 'replace') for item in path_block.split(b'\0') if item]
    attribute_names = strings[:model_data['AttributeCount']]
    if len(attribute_names) != model_data['AttributeCount']:
        raise ValueError(f'Attribute path count mismatch in {path}: {len(attribute_names)} != {model_data["AttributeCount"]}')
    bone_start = model_data['AttributeCount']
    bone_end = bone_start + model_data['BoneCount']
    material_end = bone_end + model_data['MaterialCount']
    joint_names = strings[bone_start:bone_end]
    material_names = strings[bone_end:material_end]

    if len(joint_names) != model_data['BoneCount']:
        raise ValueError(f'Bone path count mismatch in {path}: {len(joint_names)} != {model_data["BoneCount"]}')
    return {
        'path': str(path), 'data': data, 'mdl_version': mdl_version, 'model_data': model_data,
        'path_block': path_block,
        'model_data_offset': model_data_offset, 'lods': lods, 'infos': infos, 'declarations': declarations,
        'attributes': attribute_names, 'mesh_parts': mesh_parts,
        'mesh_parts_start': mesh_parts_start, 'mesh_parts_end': mesh_parts_end,
        'joint_names': joint_names, 'materials': material_names, 'bone_sets': bone_sets, 'bone_set_meta': bone_set_meta,
        'bone_set_start': bone_set_start, 'bone_set_end': bone_set_end,
    }


def _pack_bone_sets(sets: list[list[int]]) -> tuple[bytes, int]:
    """FFXIV v6: per-set relative dword offset, count, padded int16 indices."""
    headers=bytearray();values=bytearray()
    for i,indices in enumerate(sets):
        # Offset measured from this four-byte header, not from the table start.
        relative=(4*len(sets)+len(values)-4*i)//4
        if not 0 <= relative <= 32767 or len(indices)>32767:
            raise ValueError('Native body graft exceeds XIV bone-set metadata limits.')
        if any(not 0 <= v <= 32767 for v in indices):
            raise ValueError('Native body graft contains an invalid global joint index.')
        headers.extend(struct.pack('<hh',relative,len(indices)))
        if indices:values.extend(struct.pack('<'+'h'*len(indices),*indices))
        if len(indices)%2:values.extend(b'\0\0')
    words=len(values)//2
    if words>32767:raise ValueError('Native body graft exceeds XIV bone-set storage.')
    return bytes(headers+values),words


def _bone_names(model: dict[str, Any], mesh_index: int) -> list[str]:
    info = model['infos'][0][mesh_index]
    bone_set_index = int(info['bone_set'])
    if bone_set_index < 0 or bone_set_index >= len(model['bone_sets']):
        raise ValueError(f'Mesh {mesh_index} references invalid bone set {bone_set_index} in {model["path"]}')
    out = []
    for global_index in model['bone_sets'][bone_set_index]:
        if global_index < 0 or global_index >= len(model['joint_names']):
            raise ValueError(f'Mesh {mesh_index} bone set references invalid global joint {global_index} in {model["path"]}')
        out.append(model['joint_names'][global_index])
    return out


def _stream_block(model: dict[str, Any], mesh_index: int, stream: int) -> bytes:
    lod = model['lods'][0]
    info = model['infos'][0][mesh_index]
    stride = int(info['stride'][stream])
    if stride <= 0:
        return b''
    start = lod['voff'] + int(info['vdo'][stream])
    size = int(info['vcount']) * stride
    return bytes(model['data'][start:start + size])


def _index_block(model: dict[str, Any], mesh_index: int) -> bytes:
    lod = model['lods'][0]
    info = model['infos'][0][mesh_index]
    start = lod['ioff'] + int(info['idxoff']) * 2
    return bytes(model['data'][start:start + int(info['icount']) * 2])


def _suppress_index_block(block: bytes, mesh_index: int, triangles: list[int] | tuple[int, ...] | set[int]) -> bytes:
    block = bytearray(block)
    triangle_count = len(block) // 6
    for triangle in sorted({int(value) for value in triangles}):
        if triangle < 0 or triangle >= triangle_count:
            raise ValueError(f'Suppressed native triangle {triangle} is outside mesh {mesh_index} ({triangle_count} triangles).')
        offset = triangle * 6
        first = struct.unpack_from('<H', block, offset)[0]
        struct.pack_into('<HHH', block, offset, first, first, first)
    return bytes(block)


def _suppressed_index_block(model: dict[str, Any], mesh_index: int, triangles: list[int] | tuple[int, ...] | set[int]) -> bytes:
    return _suppress_index_block(_index_block(model, mesh_index), mesh_index, triangles)


def _position_array(model: dict[str, Any], mesh_index: int):
    import numpy as np
    info = model['infos'][0][mesh_index]
    declarations = _parse_decl_elements(model['declarations'][mesh_index])
    positions = next((item for item in declarations if item[3] == 0), None)
    if positions is None:
        raise ValueError(f'Native mesh {mesh_index} has no POSITION declaration in {model["path"]}.')
    block, doff, typ, _, _ = positions
    if block > 2 or int(info['stride'][block]) <= 0:
        raise ValueError(f'Native mesh {mesh_index} has an invalid POSITION stream in {model["path"]}.')
    base = model['lods'][0]['voff'] + int(info['vdo'][block])
    values = np.asarray(_decode_attribute(model['data'], base, int(info['stride'][block]), doff, typ, int(info['vcount'])), dtype=np.float32)
    if values.ndim != 2 or values.shape[0] != int(info['vcount']) or values.shape[1] < 3:
        raise ValueError(f'Native mesh {mesh_index} POSITION data is malformed in {model["path"]}.')
    return values[:, :3]


def _penumbra_normalised_index_topology(model: dict[str, Any], mesh_index: int) -> dict[str, Any]:
    """Mirror the one topology normalisation Penumbra's glTF exporter performs that matters here.

    SharpGLTF/Penumbra omits triangles whose vertices collapse to the exact same POSITION. XIV MDLs
    can legitimately contain those zero-area triangles. They render nothing, but their omission changes
    MeshPart/index counts on an MDL -> glTF -> MDL round trip. Build the canonical native index payload
    after only those exporter-degenerate triangles are removed; any other topology difference remains fatal.
    """
    import numpy as np
    info = model['infos'][0][mesh_index]
    positions = _position_array(model, mesh_index)
    raw = np.frombuffer(_index_block(model, mesh_index), dtype='<u2')
    chunks: list[bytes] = []
    part_counts: list[int] = []
    part_offsets: list[int] = []
    dropped: list[dict[str, int]] = []
    running = 0
    mesh_triangle_base = 0
    for part_ordinal, part in enumerate(info.get('parts') or []):
        relative = int(part['index_offset']) - int(info['idxoff'])
        count = int(part['index_count'])
        if relative < 0 or count < 0 or relative + count > len(raw) or count % 3:
            raise ValueError(
                f'Native mesh {mesh_index} part {part_ordinal} has invalid triangle range {relative}/{count} '
                f'within {len(raw)} indices in {model["path"]}.'
            )
        triangles = raw[relative:relative + count].reshape((-1, 3))
        keep = np.ones(len(triangles), dtype=bool)
        for triangle_ordinal, triangle in enumerate(triangles):
            if np.any(triangle >= len(positions)):
                raise ValueError(f'Native mesh {mesh_index} part {part_ordinal} references a vertex outside {len(positions)} vertices.')
            a, b, c = positions[triangle]
            if np.array_equal(a, b) or np.array_equal(b, c) or np.array_equal(a, c):
                keep[triangle_ordinal] = False
                dropped.append({
                    'part': part_ordinal,
                    'part_triangle': triangle_ordinal,
                    'mesh_triangle': mesh_triangle_base + triangle_ordinal,
                })
        filtered = np.asarray(triangles[keep], dtype='<u2').reshape(-1)
        part_offsets.append(running)
        part_counts.append(int(filtered.size))
        running += int(filtered.size)
        chunks.append(filtered.tobytes())
        mesh_triangle_base += len(triangles)
    return {
        'block': b''.join(chunks),
        'part_offsets': part_offsets,
        'part_counts': part_counts,
        'dropped': dropped,
    }


def _mapping_from_report(report: dict[str, Any], target_body_mdls: dict[str, str]) -> list[dict[str, Any]]:
    inserted = list(((report.get('transplant') or {}).get('inserted') or []))
    if not inserted:
        raise ValueError('Conversion report contains no transplanted body meshes to graft.')

    by_output: dict[int, dict[str, Any]] = {}
    for row in inserted:
        parsed = _parse_mesh_name(row.get('name', ''))
        if parsed is None:
            raise ValueError(f'Conversion report contains an invalid output mesh name: {row.get("name")!r}')

        reported_output_mesh, _ = parsed
        slot = str(row.get('slot') or '')
        if slot not in target_body_mdls:
            raise ValueError(f'No native target MDL was supplied for transplanted slot {slot!r}.')

        native_mesh = int(row['target_xiv_mesh_index'])
        candidate = {
            'slot': slot,
            'reported_output_mesh': reported_output_mesh,
            'output_mesh': reported_output_mesh,
            'native_mesh': native_mesh,
            'native_mdl': str(Path(target_body_mdls[slot]).resolve()),
        }

        existing = by_output.get(reported_output_mesh)
        if existing is not None and existing != candidate:
            raise ValueError(
                f'Reported XIV mesh {reported_output_mesh} maps to conflicting native target meshes: '
                f'{existing} vs {candidate}'
            )

        by_output[reported_output_mesh] = candidate

    return [by_output[key] for key in sorted(by_output)]


def _mesh_part_layout(model: dict[str, Any], mesh_index: int) -> tuple[tuple[int, int], ...]:
    info = model['infos'][0][mesh_index]
    base = int(info['idxoff'])
    return tuple(
        (
            int(part['index_offset']) - base,
            int(part['index_count']),
        )
        for part in (info.get('parts') or [])
    )


def _mesh_material_key(model: dict[str, Any], mesh_index: int) -> str:
    info = model['infos'][0][mesh_index]
    material_index = int(info['mat'])
    if material_index < 0 or material_index >= len(model['materials']):
        return ''

    value = str(model['materials'][material_index] or '').replace('\\', '/')
    return value.rsplit('/', 1)[-1].casefold()


def _same_rendered_surface(output, om, native, nm) -> bool:
    """Prove importer vertex welding/splitting, not just a similar vertex count."""
    import numpy as np
    from scipy.spatial import cKDTree
    from collections import Counter
    a = _position_array(output, om)
    b = _position_array(native, nm)
    if not len(a) or not len(b) or not np.isfinite(a).all() or not np.isfinite(b).all():
        return False
    canonical, native_ids = np.unique(b, axis=0, return_inverse=True)
    distance, output_ids = cKDTree(canonical).query(a)
    if distance.max(initial=0) > 1e-7:
        return False

    def triangles(model, mesh, ids):
        faces = np.frombuffer(_index_block(model, mesh), dtype='<u2')
        if len(faces) % 3 or faces.max(initial=0) >= len(ids):
            raise ValueError('Invalid triangle indices while certifying body round trip.')
        faces = np.sort(ids[faces.reshape(-1, 3)], axis=1)
        # Exporter may omit collapsed triangles that render nothing.
        faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2])]
        return Counter(map(tuple, faces.tolist()))

    source = triangles(native, nm, native_ids)
    return bool(source) and source == triangles(output, om, output_ids)


def _body_topology_candidate(
    output: dict[str, Any],
    output_mesh: int,
    native: dict[str, Any],
    native_mesh: int,
) -> bool:
    """Identify the reconstructed placeholder for a transplanted native body mesh.

    Penumbra/SharpGLTF is allowed to rewrite index topology during the GLB -> MDL
    import (for example by dropping exporter-degenerate triangles).  The native body
    graft exists specifically to replace that reconstructed placeholder with the
    authoritative RBODY/native MDL data, so index-layout equality must not be a
    prerequisite for finding it.

    A changed storage count requires exact material and rendered-face proof. Penumbra/SharpGLTF may also
    consolidate MeshParts during import (for example seven native parts becoming
    three reconstructed primitives), so MeshPart count is not an identity guard.
    When topology or part layout differs, exact native-body material identity is the
    stable lineage used to admit the placeholder; the graft later restores the full
    authoritative native MeshPart table.
    """
    if output_mesh < 0 or output_mesh >= len(output['infos'][0]):
        return False
    if native_mesh < 0 or native_mesh >= len(native['infos'][0]):
        return False

    oi = output['infos'][0][output_mesh]
    ni = native['infos'][0][native_mesh]

    if int(oi['vcount']) != int(ni['vcount']):
        material = _mesh_material_key(output, output_mesh)
        if not material or material != _mesh_material_key(native, native_mesh):
            return False
        try:
            return _same_rendered_surface(output, output_mesh, native, native_mesh)
        except (KeyError, ValueError, TypeError, IndexError, struct.error):
            # Incomplete or malformed evidence never authorizes a mismatch.
            return False

    output_layout = _mesh_part_layout(output, output_mesh)
    native_layout = _mesh_part_layout(native, native_mesh)

    if int(oi['icount']) == int(ni['icount']) and output_layout == native_layout:
        return True

    normalised = _penumbra_normalised_index_topology(native, native_mesh)
    normalised_layout = tuple(zip(normalised['part_offsets'], normalised['part_counts']))
    if (
        bool(normalised['dropped'])
        and int(oi['icount']) == len(normalised['block']) // 2
        and output_layout == normalised_layout
    ):
        return True

    output_material = _mesh_material_key(output, output_mesh)
    native_material = _mesh_material_key(native, native_mesh)
    # Exact target-body material + exact vertex count is the stable lineage.
    # Index count/layout and MeshPart segmentation are intentionally not identity
    # guards here: those are the two structures Penumbra is allowed to rewrite
    # and that this native-body graft exists to restore.
    return bool(output_material) and output_material == native_material


def _body_candidate_score(
    output: dict[str, Any],
    output_mesh: int,
    row: dict[str, Any],
    native: dict[str, Any],
) -> tuple[int, int, int, int]:
    native_mesh = int(row['native_mesh'])
    reported = int(row['reported_output_mesh'])

    material_match = int(
        bool(_mesh_material_key(output, output_mesh))
        and _mesh_material_key(output, output_mesh) == _mesh_material_key(native, native_mesh)
    )

    bone_match = 0
    try:
        output_bones = _weighted_bone_names_for_mesh(output, output_mesh)
        native_bones = _weighted_bone_names_for_mesh(native, native_mesh)
        bone_match = int(bool(native_bones) and output_bones == native_bones)
    except Exception:
        # Bone identity is additional disambiguation only. The full graft audit
        # below remains authoritative.
        pass

    exact_reported_index = int(output_mesh == reported)

    # Final tie-breaker only. Penumbra preserves mesh ordering while compacting
    # sparse glTF mesh identities, so the nearest order-preserving position is
    # preferable when otherwise identical native body pieces exist.
    displacement = -abs(output_mesh - reported)

    return material_match, bone_match, exact_reported_index, displacement


def _resolve_reconstructed_body_mapping(
    output: dict[str, Any],
    mapping: list[dict[str, Any]],
    native_models: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not mapping:
        return mapping, []

    ordered = sorted(
        mapping,
        key=lambda row: (
            int(row['reported_output_mesh']),
            str(row['slot']),
            int(row['native_mesh']),
        ),
    )

    candidates: list[list[int]] = []
    for row in ordered:
        native = native_models[row['native_mdl']]
        native_mesh = int(row['native_mesh'])

        matches = [
            output_mesh
            for output_mesh in range(len(output['infos'][0]))
            if _body_topology_candidate(output, output_mesh, native, native_mesh)
        ]

        if not matches:
            native_info = native['infos'][0][native_mesh]
            native_signature = (
                f'v={int(native_info["vcount"])} i={int(native_info["icount"])} '
                f'parts={int(native_info["part_count"])} material={_mesh_material_key(native, native_mesh)!r}'
            )
            output_signatures = ', '.join(
                f'{mesh_index}:v={int(info["vcount"])} i={int(info["icount"])} '
                f'parts={int(info["part_count"])} material={_mesh_material_key(output, mesh_index)!r}'
                for mesh_index, info in enumerate(output['infos'][0])
            )
            raise ValueError(
                f'Native body graft could not locate reconstructed counterpart for reported mesh '
                f'{row["reported_output_mesh"]} ({row["slot"]} native mesh {native_mesh}). '
                f'Required native signature: {native_signature}. Imported model contains '
                f'{len(output["infos"][0])} mesh(es): [{output_signatures}].'
            )

        candidates.append(matches)

    solutions: list[tuple[tuple[int, int, int, int], list[int]]] = []

    def search(position: int, used: set[int], previous: int, chosen: list[int],
               score: tuple[int, int, int, int]) -> None:
        if position == len(ordered):
            solutions.append((score, list(chosen)))
            return

        row = ordered[position]
        native = native_models[row['native_mdl']]

        for output_mesh in candidates[position]:
            if output_mesh in used:
                continue

            # Penumbra may compact sparse mesh identities, but it preserves their
            # relative order. Never solve an ambiguity by swapping body pieces.
            if output_mesh <= previous:
                continue

            part_score = _body_candidate_score(output, output_mesh, row, native)
            next_score = tuple(score[i] + part_score[i] for i in range(4))

            used.add(output_mesh)
            chosen.append(output_mesh)
            search(position + 1, used, output_mesh, chosen, next_score)
            chosen.pop()
            used.remove(output_mesh)

    search(0, set(), -1, [], (0, 0, 0, 0))

    if not solutions:
        detail = '; '.join(
            f'{row["reported_output_mesh"]}->{matches}'
            for row, matches in zip(ordered, candidates)
        )
        raise ValueError(
            'Native body graft found compatible body meshes but could not produce a unique '
            f'order-preserving reconstructed mapping. Candidates: {detail}'
        )

    solutions.sort(key=lambda item: item[0], reverse=True)
    best_score = solutions[0][0]
    best = [item for item in solutions if item[0] == best_score]

    if len(best) != 1:
        detail = '; '.join(
            f'{row["reported_output_mesh"]}->{matches}'
            for row, matches in zip(ordered, candidates)
        )
        raise ValueError(
            'Native body graft reconstructed mesh mapping is ambiguous even after topology, '
            f'material, weighted-bone and ordering checks. Candidates: {detail}'
        )

    resolved_indices = best[0][1]
    resolved: list[dict[str, Any]] = []
    remap_details: list[dict[str, Any]] = []

    for row, output_mesh in zip(ordered, resolved_indices):
        updated = dict(row)
        updated['output_mesh'] = int(output_mesh)
        resolved.append(updated)

        remap_details.append({
            'slot': row['slot'],
            'native_mesh': int(row['native_mesh']),
            'reported_output_mesh': int(row['reported_output_mesh']),
            'resolved_output_mesh': int(output_mesh),
            'compacted': int(row['reported_output_mesh']) != int(output_mesh),
        })

    return resolved, remap_details



def _decode_attribute(data: bytes | bytearray, base: int, stride: int, offset: int, typ: int, n: int):
    specs = {
        0: ('<f4', 1), 1: ('<f4', 2), 2: ('<f4', 3), 3: ('<f4', 4),
        5: ('u1', 4), 6: ('<i2', 2), 7: ('<i2', 4), 8: ('u1', 4),
        9: ('<i2', 2), 10: ('<i2', 4), 13: ('<f2', 2), 14: ('<f2', 4), 17: ('u1', 8),
    }
    if typ not in specs:
        raise ValueError(('unsupported vertex type', typ))
    import numpy as np
    dtype, nc = specs[typ]
    dt = np.dtype(dtype)
    arr = np.ndarray((n, nc), dtype=dt, buffer=data, offset=base + offset, strides=(stride, dt.itemsize)).copy()
    if typ == 8:
        return arr.astype(np.float32) / 255.0
    if typ in (9, 10):
        return np.maximum(arr.astype(np.float32) / 32767.0, -1.0)
    if typ in (13, 14):
        return arr.astype(np.float32)
    return arr


def _parse_decl_elements(declaration: bytes) -> list[tuple[int, int, int, int, int]]:
    elems = []
    q = 0
    lim = min(len(declaration), 136)
    while q < lim:
        block = declaration[q]
        if block == 255:
            break
        doff, typ, usage, count = declaration[q + 1:q + 5]
        elems.append((block, doff, typ, usage, count))
        q += 8
    return elems


def _weighted_local_bone_ordinals_for_mesh(model: dict[str, Any], mesh_index: int) -> set[int]:
    import numpy as np
    info = model['infos'][0][mesh_index]
    decls = _parse_decl_elements(model['declarations'][mesh_index])
    decl_by_usage: dict[int, list[tuple[int, int, int, int, int]]] = {}
    for d in decls:
        decl_by_usage.setdefault(d[3], []).append(d)
    bid = decl_by_usage.get(2, [None])[0]
    bwd = decl_by_usage.get(1, [None])[0]
    if bid is None or bwd is None:
        return set()

    def attr(d):
        block, doff, typ, usage, cnt = d
        if block > 2 or info['stride'][block] <= 0:
            raise ValueError(('bad stream', block, info['stride']))
        return _decode_attribute(model['data'], model['lods'][0]['voff'] + info['vdo'][block], info['stride'][block], doff, typ, int(info['vcount']))

    local_joints = np.asarray(attr(bid), dtype=np.int64)
    weights = np.asarray(attr(bwd), dtype=np.float32)
    if local_joints.ndim != 2 or weights.ndim != 2:
        return set()
    k = min(local_joints.shape[1], weights.shape[1])
    local_joints = local_joints[:, :k]
    weights = weights[:, :k]
    bone_set_index = int(info['bone_set'])
    if bone_set_index < 0 or bone_set_index >= len(model['bone_sets']):
        return set()
    bone_set_count = len(model['bone_sets'][bone_set_index])
    valid = (local_joints >= 0) & (local_joints < bone_set_count) & (weights > 1e-8)
    return {int(value) for value in local_joints[valid].tolist()} if np.any(valid) else set()


def _weighted_bone_names_for_mesh(model: dict[str, Any], mesh_index: int) -> set[str]:
    info = model['infos'][0][mesh_index]
    bone_set_index = int(info['bone_set'])
    if bone_set_index < 0 or bone_set_index >= len(model['bone_sets']):
        return set()
    bone_set = model['bone_sets'][bone_set_index]
    names: set[str] = set()
    for ordinal in _weighted_local_bone_ordinals_for_mesh(model, mesh_index):
        if ordinal < 0 or ordinal >= len(bone_set):
            continue
        global_index = int(bone_set[ordinal])
        if 0 <= global_index < len(model['joint_names']):
            names.add(model['joint_names'][global_index])
    return names


def _covered_piercing_triangles(native, mesh_index, topology_block, part_offsets, part_counts, rows):
    """Resolve export evidence against the final canonical native MDL topology.

    GLB submesh ordering may change during import; exact triangle position
    hashes plus the native material/part attribute identity establish authority.
    Only the selected part's triangles may be suppressed. Unknown keys fail.
    """
    if not rows:
        return set()
    import numpy as np
    from piercing_coverage import triangle_keys, is_body_hair_material
    indices=np.frombuffer(topology_block,dtype='<u2')
    positions=_position_array(native,mesh_index)
    parts=native['infos'][0][mesh_index]['parts']
    suppressed=set()
    for row in rows:
        part=int(row['native_part'])
        if part<0 or part>=len(parts) or part>=len(part_offsets):
            raise ValueError('Covered piercing part is outside the native mesh')
        material=str(row['material']).replace(chr(92),'/').rsplit('/',1)[-1].casefold()
        kind=row.get('kind','piercing')
        if kind=='body_hair':
            eligible=row.get('slot')=='Legs' and is_body_hair_material(material)
        elif kind=='piercing':
            eligible='pierc' in material
        elif kind=='source_cutaway':
            eligible=True
        else:
            eligible=False
        if material!=_mesh_material_key(native,mesh_index) or not eligible:
            raise ValueError('Covered adornment material does not match native jewellery or body hair')
        mask=int(parts[part]['attribute_mask'])
        actual=sorted(name for bit,name in enumerate(native['attributes']) if mask & (1<<bit))
        if actual!=sorted(row['attributes']) or (kind=='piercing' and (not actual or any(re.fullmatch(r'atr_tv_[a-j]',a) is None for a in actual))):
            raise ValueError('Covered adornment attributes do not match native part')
        offset,count=int(part_offsets[part]),int(part_counts[part])
        if offset%3 or count%3 or offset<0 or offset+count>len(indices):
            raise ValueError('Invalid canonical native piercing part triangle range')
        keys=set(row['triangle_keys'])
        if not keys:
            raise ValueError('Covered piercing plan has no triangle evidence')
        actual_keys=triangle_keys(positions[indices[offset:offset+count].reshape(-1,3)])
        found={key for key in actual_keys if key in keys}
        if found!=keys:
            raise ValueError('Covered piercing triangle identity does not match native MDL')
        suppressed.update(offset//3+j for j,key in enumerate(actual_keys) if key in keys)
    return suppressed

def _pose_native_foot(model, pose, mesh_ids):
    """Edit only geometry channels in the canonical native LOD0 streams."""
    import numpy as np
    from lobofit.foot_pose import transform_normal, transform_direction
    for mesh_index in sorted(mesh_ids):
        if mesh_index < 0 or mesh_index >= len(model["infos"][0]):
            raise ValueError("Native foot pose references missing target mesh")
        info=model["infos"][0][mesh_index]
        vertices=_position_array(model,mesh_index)
        posed=pose.transform(vertices).astype("f4")
        jac=pose.jacobian(vertices)
        changed=np.max(np.abs(jac-np.eye(3)),axis=(1,2))>=1e-8
        for block,offset,typ,usage,ordinal in _parse_decl_elements(model["declarations"][mesh_index]):
            if usage not in (0,3,5,6):
                continue
            base=model["lods"][0]["voff"]+int(info["vdo"][block])
            stride=int(info["stride"][block])
            if usage in (0,3) and typ in (2,3,14):
                dtype,nc=("<f2",4) if typ==14 else ("<f4",3 if typ==2 else 4)
                if usage==0 and typ==14:
                    # GLB is float32. Quantized half positions would need an
                    # independent exact-clearance audit of that quantization.
                    raise ValueError("Authored foot pose requires float native positions")
                dt=np.dtype(dtype)
                view=np.ndarray((len(vertices),nc),dtype=dt,buffer=model["data"],
                                offset=base+offset,strides=(stride,dt.itemsize))
                if usage==0:
                    view[:,:3]=posed
                else:
                    view[changed,:3]=transform_normal(jac[changed],view[changed,:3].copy())
            elif usage==6 and typ==8:
                # FFXIV packed tangent frame: xyz is signed normalized, w is
                # the authored handedness.  Leave the fourth byte untouched.
                view=np.ndarray((len(vertices),4),dtype=np.uint8,buffer=model["data"],
                                offset=base+offset,strides=(stride,1))
                direction=view[changed,:3].astype(float)/127.5-1
                updated=transform_direction(jac[changed],direction)
                view[changed,:3]=np.rint(np.clip((updated+1)*127.5,0,255)).astype(np.uint8)
            else:
                raise ValueError(f"Unsupported native foot geometry channel {USAGE.get(usage)}/{TYPE.get(typ)}")
    return model


def prepare_posed_native_foot(native_path, posed_glb, pose, mesh_ids):
    """Validate the exact posed MDL geometry that the native graft will restore."""
    import numpy as np
    from collections import Counter
    from scipy.spatial import cKDTree
    from multi_primitive_glb import ProductionGLB
    from piercing_coverage import triangle_keys
    from final_geometry_review import _nonadjacent
    native=_parse(native_path)
    original_hash=_sha(bytes(native["data"]))
    # Keep topology and compare exact posed skin faces to the GLB after
    # exporter-degenerate faces are removed.  This also binds mesh identity.
    before={i:_position_array(native,i).copy() for i in mesh_ids}
    _pose_native_foot(native,pose,mesh_ids)
    glb=ProductionGLB(posed_glb);skin=[];stream_hashes={};contact_audits={}
    for i in sorted(mesh_ids):
        positions=_position_array(native,i)
        faces=np.frombuffer(_index_block(native,i),dtype="<u2").reshape(-1,3).astype(np.int64)
        # The native mesh stores authored subparts together, including a
        # toe-surface overlay and split connector seams.  Distinguish true
        # within-part self-crossing from existing overlay intersections;
        # do not count geometric seam neighbours as unrelated triangles.
        def independent(pairs):
            if not len(pairs):
                return pairs
            a,b=before[i][faces[pairs[:,0]]],before[i][faces[pairs[:,1]]]
            shared=np.linalg.norm(a[:,:,None,:]-b[:,None,:,:],axis=3).min((1,2))<=2e-7
            return pairs[~shared]
        old_pairs=independent(_nonadjacent(before[i],faces))
        new_pairs=independent(_nonadjacent(positions,faces))
        info=native["infos"][0][i]
        bounds=np.asarray([(part["index_offset"]-info["idxoff"])//3 for part in info["parts"]])
        if not len(bounds) or bounds[0]!=0:
            raise ValueError("Native foot mesh has no authoritative first part")
        def part_pairs(pairs):
            return np.searchsorted(bounds,pairs,side="right")-1
        prior=Counter(map(tuple,part_pairs(old_pairs).tolist()))
        current=Counter(map(tuple,part_pairs(new_pairs).tolist()))
        if any(n>prior[key] for key,n in current.items()):
            raise ValueError("Authored posed native foot increased native part intersections")
        added=set(map(tuple,new_pairs.tolist()))-set(map(tuple,old_pairs.tolist()))
        if any(a==b for a,b in part_pairs(np.asarray(sorted(added),dtype=int).reshape(-1,2))):
            raise ValueError("Authored posed native foot has new within-part self-crossings")
        contact_audits[str(i)]={"original_pairs":len(old_pairs),"posed_pairs":len(new_pairs),
                                "added_pairs":len(added),"removed_pairs":len(set(map(tuple,old_pairs.tolist()))-set(map(tuple,new_pairs.tolist())))}
        names=[n for n in glb.mesh_names() if (_parse_mesh_name(n) or (-1,0))[0]==i]
        if not names:
            raise ValueError("Posed native foot is missing from the target GLB")
        actual_points=np.vstack([glb.data(n)["V"] for n in names])
        # Penumbra can merge coincident native vertices or omit a storage
        # duplicate. Validate the actual positions and every nondegenerate
        # face below, not the exporter's storage count. Native streams remain
        # untouched except for the independently certified pose.
        dist,index=cKDTree(positions).query(actual_points)
        if dist.max(initial=0)>1e-7 or cKDTree(actual_points).query(positions)[0].max(initial=0)>1e-7:
            raise ValueError("Posed GLB and native MDL positions disagree")
        native_tri=positions[faces]
        # Map GLB corners to exact MDL float32 coordinates so any different
        # BLAS rounding below the checked tolerance cannot change identity.
        exported_tri=[]
        offset=0
        for n in names:
            d=glb.data(n);nverts=len(d["V"])
            exported_tri.append(positions[index[offset:offset+nverts][d["F"]]])
            offset+=nverts
        exported_tri=np.vstack(exported_tri)
        def valid(t):
            a,b,c=t.transpose(1,0,2)
            return t[np.linalg.norm(np.cross(b-a,c-a),axis=1)>1e-10]
        native_tri=valid(native_tri);exported_tri=valid(exported_tri)
        if Counter(triangle_keys(native_tri))!=Counter(triangle_keys(exported_tri)):
            raise ValueError("Posed GLB and native MDL face identities disagree")
        skin.append(native_tri)
        stream_hashes[str(i)]=[_sha(_stream_block(native,i,k)) for k in range(3)]
    report=pose.report()
    report.update(native_sha256=original_hash,mesh_stream_sha256=stream_hashes,native_part_contacts=contact_audits)
    return report,np.vstack(skin)


def _apply_reported_foot_pose(native, report, mesh_ids):
    from lobofit.foot_pose import FootPose
    if _sha(bytes(native["data"]))!=report.get("native_sha256"):
        raise ValueError("Authored foot pose does not match supplied native target MDL")
    hashes=report.get("mesh_stream_sha256") or {}
    if set(hashes)!={str(i) for i in mesh_ids}:
        raise ValueError("Authored foot pose references different native geometry")
    _pose_native_foot(native,FootPose.from_report(report),mesh_ids)
    for i in mesh_ids:
        if [_sha(_stream_block(native,i,k)) for k in range(3)]!=hashes[str(i)]:
            raise ValueError("Native posed foot streams differ from clearance-verified streams")


def _read_shapes(model, *, native_lod0_only=False):
    """Read named LOD0 morph shape parts and their mesh-local replacement indices."""
    data=model['data']; hdr=model['model_data']; start=model['bone_set_end']
    parts_start=start+16*int(hdr['ShapeCount'])
    values_start=parts_start+12*int(hdr['ShapePartCount'])
    end=values_start+4*int(hdr['ShapeDataCount'])
    if end>model['lods'][0]['voff']:
        raise ValueError('MDL shape table exceeds runtime metadata.')
    mesh_by_offset={int(i['idxoff']):j for j,i in enumerate(model['infos'][0])}
    names={}
    for i in range(int(hdr['ShapeCount'])):
        nameoff, a,b,c, n0,n1,n2=struct.unpack_from('<I6H',data,start+16*i)
        if (n1 or n2) and not native_lod0_only: raise NotImplementedError('Native body graft cannot rebuild populated non-LOD0 shapes.')
        if nameoff>=len(model['path_block']): raise ValueError('Shape name outside MDL path table.')
        name=model['path_block'][nameoff:].split(b'\0',1)[0]
        if not name or name in names: raise ValueError('Invalid or duplicate MDL shape name.')
        if a+n0>int(hdr['ShapePartCount']): raise ValueError('Shape parts outside MDL table.')
        rows={}
        for j in range(a,a+n0):
            offset,count,first=struct.unpack_from('<3I',data,parts_start+12*j)
            if offset not in mesh_by_offset or first+count>int(hdr['ShapeDataCount']):
                raise ValueError('Invalid MDL shape mesh or value range.')
            mesh=mesh_by_offset[offset]; info=model['infos'][0][mesh]
            vals=list(struct.iter_unpack('<HH',data[values_start+4*first:values_start+4*(first+count)]))
            if any(index>=int(info['icount']) or vertex>=int(info['vcount']) for index,vertex in vals):
                raise ValueError('MDL shape references invalid mesh-local indices.')
            rows.setdefault(mesh,[]).extend(vals)
        names[name]=(nameoff,rows)
    return names,end


def _rebuild_shape_table(output, mapping_by_output, native_models, new_idxoff,
                         exporter_dropped_by_output, suppression_by_native, topology_modes):
    """Keep garment morphs, restore native body morph indices after any importer reindexing."""
    imported,end=_read_shapes(output)
    # Shape names are already recorded by the GLB importer. Keep its named
    # options, but use authoritative native replacement indices for body meshes.
    native_shapes={key:_read_shapes(model,native_lod0_only=True)[0] for key,model in native_models.items()}
    header=bytearray(); parts=bytearray(); values=bytearray()
    for name,(nameoff,old_rows) in imported.items():
        first_part=len(parts)//12
        for mesh in range(len(output['infos'][0])):
            row=mapping_by_output.get(mesh)
            if row is None:
                entries=old_rows.get(mesh,[])
            else:
                nm=int(row['native_mesh'])
                native_row=native_shapes[row['native_mdl']].get(name)
                # A body shape can be deleted by the importer if all its
                # values were unused; don't invent a replacement for an
                # unrelated name. Native references are used when present.
                entries=[] if native_row is None else native_row[1].get(nm,[])
                if mesh in old_rows and native_row is None:
                    raise ValueError('Imported body morph has no corresponding native shape name.')
                dropped={int(x['mesh_triangle']) for x in exporter_dropped_by_output.get(mesh,[])}
                suppressed=suppression_by_native.get((row['slot'],nm),set())
                from bisect import bisect_left
                dropped_order=sorted(dropped)
                filtered=[]
                for index,vertex in entries:
                    triangle=index//3
                    if triangle in dropped: continue
                    new_index=index-3*bisect_left(dropped_order,triangle)
                    if new_index//3 in suppressed: continue
                    filtered.append((new_index,vertex))
                entries=filtered
            if not entries: continue
            parts.extend(struct.pack('<3I',new_idxoff[mesh],len(entries),len(values)//4))
            values.extend(b''.join(struct.pack('<HH',i,v) for i,v in entries))
        count=len(parts)//12-first_part
        if first_part>65535 or count>65535: raise ValueError('Native shape part range overflow.')
        header.extend(struct.pack('<I6H',nameoff,first_part,0,0,count,0,0))
    if len(parts)//12>32767 or len(values)//4>65535:
        raise ValueError('Native shape table exceeds MDL limits.')
    return bytes(header+parts+values),end,len(parts)//12,len(values)//4


def graft_native_body(imported_mdl: str | Path, output_mdl: str | Path, conversion_report: str | Path, target_body_mdls: dict[str, str], source_model_mdl: str | Path | None = None) -> dict[str, Any]:
    imported_mdl = Path(imported_mdl).resolve()
    output_mdl = Path(output_mdl).resolve()
    conversion_report = Path(conversion_report).resolve()
    if not imported_mdl.exists(): raise FileNotFoundError(imported_mdl)
    if not conversion_report.exists(): raise FileNotFoundError(conversion_report)
    report = json.loads(conversion_report.read_text(encoding='utf-8'))
    mapping = _mapping_from_report(report, target_body_mdls)
    suppression_rows=list((((report.get('transplant') or {}).get('body_suppression') or {}).get('native_suppression') or []))
    suppression_by_native: dict[tuple[str,int], set[int]] = {}
    source_cutaway_rows=list((((report.get('transplant') or {}).get('body_suppression') or {}).get('native_evidence') or []))
    piercing_rows=list(((report.get('transplant') or {}).get('piercing_suppression') or []))
    hair_rows=list(((report.get('transplant') or {}).get('body_hair_suppression') or []))
    piercing_by_native: dict[tuple[str,int],list[dict[str,Any]]] = {}
    for row in piercing_rows+hair_rows+source_cutaway_rows:
        piercing_by_native.setdefault((str(row['slot']),int(row['native_mesh'])),[]).append(row)
    mapped_native={(row['slot'],row['native_mesh']) for row in mapping}
    if set(piercing_by_native)-mapped_native:
        raise ValueError('Covered adornment plan references an untransplanted native mesh')
    for row in suppression_rows:
        key=(str(row.get('slot') or ''),int(row.get('native_mesh',-1)));suppression_by_native.setdefault(key,set()).update(int(value) for value in (row.get('triangles') or []))

    output = _parse(imported_mdl)
    lod0 = output['lods'][0]
    for index, lod in enumerate(output['lods'][1:], start=1):
        if int(lod['std_c']) or int(lod['vsize']) or int(lod['isize']):
            raise NotImplementedError(f'Native body graft refuses a reconstructed model with populated LOD{index}; preserving extra LOD buffers is not implemented.')
    if lod0['std_i'] != 0:
        raise NotImplementedError('Native body graft currently requires LOD0 standard meshes to begin at index 0.')

    native_models: dict[str, dict[str, Any]] = {}
    for row in mapping:
        native_models.setdefault(row['native_mdl'], _parse(row['native_mdl']))
    pose_report=(report.get('transplant') or {}).get('authored_foot_pose')
    if pose_report is not None:
        feet=[r for r in mapping if r['slot']=='Feet']
        paths={r['native_mdl'] for r in feet}
        if len(paths)!=1 or any(r['native_mdl'] in paths for r in mapping if r['slot']!='Feet'):
            raise ValueError("Authored foot pose requires one isolated native Feet target")
        _apply_reported_foot_pose(native_models[paths.pop()],pose_report,{r['native_mesh'] for r in feet})

    # The solver report retains the original sparse glTF/XIV mesh identity
    # (for example mesh 0, mesh 5, mesh 6). Penumbra's glTF -> MDL importer
    # compacts those identities into a dense MDL mesh array. Resolve the body
    # rows against the actually reconstructed topology instead of assuming the
    # reported mesh number is still a direct MDL array index.
    mapping, output_mesh_remap = _resolve_reconstructed_body_mapping(
        output,
        mapping,
        native_models,
    )

    mapped_output_meshes = {row['output_mesh'] for row in mapping}

    # Check topology and counts before touching the MDL.
    pair_details = []
    expected_index_blocks: dict[int, bytes] = {}
    topology_modes: dict[int, str] = {}
    exporter_dropped_by_output: dict[int, list[dict[str, int]]] = {}
    expected_part_offsets: dict[int, list[int]] = {}
    expected_part_counts: dict[int, list[int]] = {}
    part_attribute_masks: dict[int, list[int]] = {}
    bone_set_requirements: dict[int, list[str]] = {}
    bone_set_owners: dict[int, set[int]] = {}
    for mesh_index, info in enumerate(output['infos'][0]):
        bone_set_owners.setdefault(int(info['bone_set']), set()).add(mesh_index)
    for row in mapping:
        native = native_models[row['native_mdl']]
        om = row['output_mesh']; nm = row['native_mesh']
        if nm < 0 or nm >= len(native['infos'][0]):
            raise ValueError(f'Native target mesh {nm} is outside {row["native_mdl"]}.')
        oi = output['infos'][0][om]; ni = native['infos'][0][nm]
        changed_storage = int(oi['vcount']) != int(ni['vcount'])
        if changed_storage and not _body_topology_candidate(output, om, native, nm):
            raise ValueError(
                f'Native body graft topology mismatch for output mesh {om} <- {row["slot"]} native mesh {nm}: '
                f'vertices {oi["vcount"]}/{ni["vcount"]}.'
            )
        output_parts = oi.get('parts') or []
        native_parts = ni.get('parts') or []
        output_mesh_index_base = int(oi['idxoff'])
        native_mesh_index_base = int(ni['idxoff'])
        raw_part_offsets = [int(part['index_offset']) - native_mesh_index_base for part in native_parts]
        raw_part_counts = [int(part['index_count']) for part in native_parts]
        output_part_offsets = [int(part['index_offset']) - output_mesh_index_base for part in output_parts]
        output_part_counts = [int(part['index_count']) for part in output_parts]

        topology_mode = 'native'
        topology_block = _index_block(native, nm)
        topology_part_offsets = raw_part_offsets
        topology_part_counts = raw_part_counts
        exporter_dropped: list[dict[str, int]] = []
        raw_matches = (
            int(oi['icount']) == int(ni['icount'])
            and output_part_offsets == raw_part_offsets
            and output_part_counts == raw_part_counts
        )
        if not raw_matches:
            normalised = _penumbra_normalised_index_topology(native, nm)
            normalised_count = len(normalised['block']) // 2
            normalised_matches = (
                int(oi['icount']) == normalised_count
                and output_part_offsets == normalised['part_offsets']
                and output_part_counts == normalised['part_counts']
                and bool(normalised['dropped'])
            )
            if normalised_matches:
                topology_mode = 'penumbra-zero-area-normalised'
                topology_block = normalised['block']
                topology_part_offsets = normalised['part_offsets']
                topology_part_counts = normalised['part_counts']
                exporter_dropped = list(normalised['dropped'])
            else:
                # Penumbra/SharpGLTF may legally rebuild the imported index topology.
                # At this point the mesh has already been identified by native body
                # exact body material + vertex lineage. Restore the canonical native
                # index payload instead of rejecting the very round-trip this graft is
                # designed to repair.
                output_material = _mesh_material_key(output, om)
                native_material = _mesh_material_key(native, nm)
                if not output_material or output_material != native_material:
                    raise ValueError(
                        f'Native body graft topology mismatch for output mesh {om} <- {row["slot"]} native mesh {nm}: '
                        f'vertices {oi["vcount"]}/{ni["vcount"]}, indices {oi["icount"]}/{ni["icount"]}; '
                        f'Penumbra-normalised native indices={normalised_count}, material '
                        f'{output_material!r}/{native_material!r}. The reconstructed mesh cannot be proven to be '
                        'the transplanted native-body placeholder.'
                    )
                topology_mode = 'native-index-rebuild'
                topology_block = _index_block(native, nm)
                topology_part_offsets = raw_part_offsets
                topology_part_counts = raw_part_counts

        for part_ordinal, output_part in enumerate(output_parts):
            output_relative = output_part_offsets[part_ordinal]
            output_count = output_part_counts[part_ordinal]
            if output_relative < 0 or output_relative + output_count > int(oi['icount']):
                raise ValueError(
                    f'Reconstructed MeshPart range is outside output mesh {om}, part {part_ordinal}: '
                    f'relative offset/count {output_relative}/{output_count} within {oi["icount"]} indices.'
                )
        for part_ordinal, native_part in enumerate(native_parts):
            native_relative = raw_part_offsets[part_ordinal]
            native_count = raw_part_counts[part_ordinal]
            if native_relative < 0 or native_relative + native_count > int(ni['icount']):
                raise ValueError(
                    f'Native MeshPart range is outside target mesh {nm}, part {part_ordinal}: '
                    f'relative offset/count {native_relative}/{native_count} within {ni["icount"]} indices.'
                )
        if topology_mode != 'native-index-rebuild':
            if len(output_parts) != len(topology_part_offsets):
                raise ValueError(
                    f'Native body graft MeshPart count mismatch for output mesh {om}: '
                    f'{len(output_parts)} reconstructed vs {len(topology_part_offsets)} canonical.'
                )
            for part_ordinal, (output_relative, output_count) in enumerate(zip(output_part_offsets, output_part_counts)):
                if (
                    output_relative != topology_part_offsets[part_ordinal]
                    or output_count != topology_part_counts[part_ordinal]
                ):
                    raise ValueError(
                        f'Native body graft MeshPart topology mismatch for output mesh {om}, part {part_ordinal}: '
                        f'relative offset/count {output_relative}/{output_count} reconstructed vs '
                        f'{topology_part_offsets[part_ordinal]}/{topology_part_counts[part_ordinal]} canonical native.'
                    )
        key=(row['slot'],nm)
        adornment_rows=piercing_by_native.get(key,[])
        piercing_suppressed=_covered_piercing_triangles(native,nm,topology_block,topology_part_offsets,topology_part_counts,[r for r in adornment_rows if r.get('kind','piercing')=='piercing'])
        hair_suppressed=_covered_piercing_triangles(native,nm,topology_block,topology_part_offsets,topology_part_counts,[r for r in adornment_rows if r.get('kind')=='body_hair'])
        cutaway_suppressed=_covered_piercing_triangles(native,nm,topology_block,topology_part_offsets,topology_part_counts,[r for r in adornment_rows if r.get('kind')=='source_cutaway'])
        if any(r.get('kind','piercing') not in ('piercing','body_hair','source_cutaway') for r in adornment_rows):
            raise ValueError('Unknown covered native adornment kind')
        suppressed = suppression_by_native.get(key, set()) | piercing_suppressed | hair_suppressed | cutaway_suppressed
        suppression_by_native[key]=suppressed
        expected_index_block = _suppress_index_block(topology_block, nm, suppressed) if suppressed else topology_block
        expected_index_blocks[om] = expected_index_block
        expected_part_offsets[om] = list(topology_part_offsets)
        expected_part_counts[om] = list(topology_part_counts)
        topology_modes[om] = topology_mode
        exporter_dropped_by_output[om] = exporter_dropped
        output_attr = {name: index for index, name in enumerate(output['attributes'])}
        remapped_masks: list[int] = []
        for native_part in native_parts:
            native_mask = int(native_part['attribute_mask'])
            remapped = 0
            for bit in range(32):
                if not (native_mask & (1 << bit)):
                    continue
                if bit >= len(native['attributes']):
                    raise ValueError(f'Native body mesh {nm} uses unknown attribute bit {bit} in {row["native_mdl"]}.')
                attribute_name = native['attributes'][bit]
                output_bit = output_attr.get(attribute_name)
                if output_bit is None or output_bit >= 32:
                    raise ValueError(
                        f'Reconstructed model is missing native body attribute {attribute_name!r} required by '
                        f'{row["slot"]} mesh {nm}; refusing to break target-body option semantics.'
                    )
                remapped |= 1 << output_bit
            remapped_masks.append(remapped)
        part_attribute_masks[om] = remapped_masks
        native_bones = _bone_names(native, nm)
        output_bone_set = int(oi['bone_set'])
        existing = bone_set_requirements.get(output_bone_set)
        if existing is not None and existing != native_bones:
            raise ValueError(f'Two native target meshes require different local bone orders in shared output bone set {output_bone_set}.')
        owners = bone_set_owners.get(output_bone_set, set())
        foreign_owners = sorted(owners - mapped_output_meshes)
        if foreign_owners:
            current_bones = _bone_names(output, om)
            if current_bones != native_bones:
                raise ValueError(
                    f'Output body mesh {om} shares bone set {output_bone_set} with non-body mesh(es) {foreign_owners}; '
                    'the native local bone order differs, so grafting would alter garment skinning.'
                )
        bone_set_requirements[output_bone_set] = native_bones
        pair_details.append({
            **row,
            'vertices': int(ni['vcount']), 'reconstructed_vertices': int(oi['vcount']), 'indices': int(oi['icount']),
            'certified_vertex_storage_rebuild': changed_storage,
            'reconstructed_parts': int(oi['part_count']), 'native_parts': int(ni['part_count']),
            'native_strides': list(ni['stride']), 'reconstructed_strides': list(oi['stride']),
            'native_attribute_masks': [int(p['attribute_mask']) for p in native_parts],
            'restored_attribute_masks': remapped_masks,
            'native_bones': native_bones,
            'suppressed_triangles': len(suppression_by_native.get((row['slot'],nm),set())),
            'covered_piercing_triangles': len(piercing_suppressed),
            'covered_body_hair_triangles': len(hair_suppressed),
            'topology_mode': topology_modes[om],
            'exporter_zero_area_triangles_omitted': len(exporter_dropped_by_output[om]),
        })

    old = bytes(output['data'])
    prefix = bytearray(old[:lod0['voff']])
    suffix = old[lod0['ioff'] + lod0['isize']:]
    mapping_by_output = {row['output_mesh']: row for row in mapping}

    # Rebuild LOD0 body streams only; garment streams stay byte-for-byte intact.
    new_vertex_buffer = bytearray()
    new_vdo: dict[int, list[int]] = {}
    new_stride: dict[int, list[int]] = {}
    untouched_hashes = {}
    for mesh_index, info in enumerate(output['infos'][0]):
        new_vdo[mesh_index] = [0, 0, 0]
        new_stride[mesh_index] = list(info['stride'])
        row = mapping_by_output.get(mesh_index)
        if row is not None:
            native = native_models[row['native_mdl']]; ni = native['infos'][0][row['native_mesh']]
            for stream in range(3):
                stride = int(ni['stride'][stream])
                if stride <= 0: continue
                new_vdo[mesh_index][stream] = len(new_vertex_buffer)
                new_vertex_buffer.extend(_stream_block(native, row['native_mesh'], stream))
            new_stride[mesh_index] = list(ni['stride'])
        else:
            before = []
            for stream in range(3):
                stride = int(info['stride'][stream])
                if stride <= 0: continue
                new_vdo[mesh_index][stream] = len(new_vertex_buffer)
                block = _stream_block(output, mesh_index, stream)
                before.append(_sha(block))
                new_vertex_buffer.extend(block)
            untouched_hashes[mesh_index] = before

    # Restore native body vertex declarations, including extra UV/colour/tangent channels.
    for om, row in mapping_by_output.items():
        native = native_models[row['native_mdl']]
        dst = 68 + om * 136
        src = 68 + row['native_mesh'] * 136
        prefix[dst:dst + 136] = bytes(native['data'][src:src + 136])

    # Rebuild the complete LOD0 index buffer and MeshPart table. Penumbra may
    # compact both triangle topology and primitive/MeshPart segmentation during
    # GLB -> MDL import. Body meshes therefore receive authoritative native index
    # bytes *and* authoritative native MeshPart segmentation, while every garment
    # mesh retains its imported part semantics with only absolute index offsets
    # shifted to the newly packed index buffer.
    original_lod0_part_count = sum(len(info.get('parts') or []) for info in output['infos'][0])
    if original_lod0_part_count != int(output['model_data']['MeshPartCount']):
        raise NotImplementedError(
            'Native body graft currently requires every MeshPart to belong to LOD0; '
            f'LOD0 owns {original_lod0_part_count} but the model declares '
            f'{output["model_data"]["MeshPartCount"]} total parts.'
        )

    new_index_buffer = bytearray()
    new_idxoff: dict[int, int] = {}
    new_icount: dict[int, int] = {}
    new_mesh_parts_by_mesh: dict[int, list[tuple[int, int, int, int, int]]] = {}
    garment_part_signatures: dict[int, list[tuple[int, int, int, int]]] = {}

    for mesh_index, info in enumerate(output['infos'][0]):
        idxoff = len(new_index_buffer) // 2
        new_idxoff[mesh_index] = idxoff
        row = mapping_by_output.get(mesh_index)
        records: list[tuple[int, int, int, int, int]] = []

        if row is not None:
            block = expected_index_blocks[mesh_index]
            offsets = expected_part_offsets[mesh_index]
            counts = expected_part_counts[mesh_index]
            native = native_models[row['native_mdl']]
            native_parts = native['infos'][0][row['native_mesh']].get('parts') or []
            masks = part_attribute_masks[mesh_index]
            if not (len(native_parts) == len(offsets) == len(counts) == len(masks)):
                raise ValueError(
                    f'Native body graft cannot rebuild MeshPart metadata for output mesh {mesh_index}: '
                    f'native/offset/count/mask lengths are '
                    f'{len(native_parts)}/{len(offsets)}/{len(counts)}/{len(masks)}.'
                )
            for native_part, relative, count, mask in zip(native_parts, offsets, counts, masks):
                records.append((
                    int(idxoff + relative),
                    int(count),
                    int(mask),
                    int(native_part['bone_start']),
                    int(native_part['bone_count']),
                ))
        else:
            block = _index_block(output, mesh_index)
            old_base = int(info['idxoff'])
            signatures: list[tuple[int, int, int, int]] = []
            for output_part in info.get('parts') or []:
                relative = int(output_part['index_offset']) - old_base
                count = int(output_part['index_count'])
                if relative < 0 or relative + count > int(info['icount']):
                    raise ValueError(
                        f'Garment MeshPart range is outside output mesh {mesh_index}: '
                        f'{relative}/{count} within {info["icount"]} indices.'
                    )
                mask = int(output_part['attribute_mask'])
                bone_start = int(output_part['bone_start'])
                bone_count = int(output_part['bone_count'])
                records.append((int(idxoff + relative), count, mask, bone_start, bone_count))
                signatures.append((relative, count, mask, (bone_start << 16) | bone_count))
            garment_part_signatures[mesh_index] = signatures

        if len(block) % 2:
            raise ValueError(f'Index payload for output mesh {mesh_index} is not uint16 aligned.')
        new_index_buffer.extend(block)
        new_icount[mesh_index] = len(block) // 2
        new_mesh_parts_by_mesh[mesh_index] = records

    # Rebuild the global MeshPart table in mesh order. This is the crucial step
    # for body round-trips where Penumbra merges native parts (e.g. 7 -> 3).
    # Merely relaxing the resolver would leave too few physical part records.
    new_mesh_part_table = bytearray()
    next_part_index = 0
    for mesh_index, info in enumerate(output['infos'][0]):
        records = new_mesh_parts_by_mesh[mesh_index]
        if next_part_index > 32767 or len(records) > 32767:
            raise ValueError('Native body graft MeshPart table exceeds XIV int16 mesh part indexing.')
        struct_offset = int(info['struct_off'])
        struct.pack_into('<h', prefix, struct_offset + 10, int(next_part_index))
        struct.pack_into('<h', prefix, struct_offset + 12, int(len(records)))
        for record in records:
            new_mesh_part_table.extend(struct.pack('<IIIHH', *record))
        next_part_index += len(records)

    if next_part_index > 32767:
        raise ValueError(f'Native body graft generated too many MeshParts: {next_part_index}.')
    struct.pack_into('<h', prefix, output['model_data_offset'] + 4, int(next_part_index))

    # Keep the importer's mesh table/bone-set ownership, but point it at the
    # rebuilt vertex/index buffers and restore authoritative body index counts.
    for mesh_index, info in enumerate(output['infos'][0]):
        struct_offset = int(info['struct_off'])
        row = mapping_by_output.get(mesh_index)
        if row is not None:
            ni = native_models[row['native_mdl']]['infos'][0][row['native_mesh']]
            struct.pack_into('<i', prefix, struct_offset, int(ni['vcount']))
            struct.pack_into('<B', prefix, struct_offset + 35, int(ni['stream_count']))
        struct.pack_into('<i', prefix, struct_offset + 4, int(new_icount[mesh_index]))
        struct.pack_into('<i', prefix, struct_offset + 16, int(new_idxoff[mesh_index]))
        struct.pack_into('<3i', prefix, struct_offset + 20, *new_vdo[mesh_index])
        struct.pack_into('<3B', prefix, struct_offset + 32, *new_stride[mesh_index])

    # XIV vertex BONE_INDEX values are UBYTE ordinals into a per-mesh bone set. The bone-set table itself
    # stores global joint indices. Preserve every local ordinal that carries positive weight exactly; an
    # importer may legitimately omit a global joint name that only occupied an unused local slot.
    output_global = {name: index for index, name in enumerate(output['joint_names'])}
    if not output_global:
        raise ValueError('Reconstructed model contains no global joints for native body grafting.')
    fallback_global_index = output_global.get('j_kosi', 0)
    weighted_ordinals_by_bone_set: dict[int, set[int]] = {}
    for row in mapping:
        native = native_models[row['native_mdl']]
        om = row['output_mesh']; nm = row['native_mesh']
        bone_set_index = int(output['infos'][0][om]['bone_set'])
        weighted_ordinals_by_bone_set.setdefault(bone_set_index, set()).update(_weighted_local_bone_ordinals_for_mesh(native, nm))

    substituted_unused_slots: dict[int, list[tuple[int, str]]] = {}
    rebuilt_bone_sets=[list(indices) for indices in output['bone_sets']]
    for bone_set_index, native_names in bone_set_requirements.items():
        weighted_ordinals = weighted_ordinals_by_bone_set.get(bone_set_index, set())
        translated = []
        substitutions = []
        for ordinal, name in enumerate(native_names):
            global_index = output_global.get(name)
            if global_index is None:
                if ordinal in weighted_ordinals:
                    raise ValueError(
                        f'Reconstructed model lacks weighted native body bone {name!r} required by '
                        f'bone set {bone_set_index} local slot {ordinal}.'
                    )
                global_index = fallback_global_index
                substitutions.append((ordinal, name))
            translated.append(global_index)
        # Penumbra may compact unused ordinals. Restore the complete local
        # table before inserting byte-exact native vertex streams. Every
        # untouched garment set remains numerically identical.
        rebuilt_bone_sets[bone_set_index]=translated
        substituted_unused_slots[bone_set_index]=substitutions

    new_bone_set_table,bone_set_words=_pack_bone_sets(rebuilt_bone_sets)
    # BoneSetSize is measured in int16 words, including per-set alignment.
    struct.pack_into('<h',prefix,output['model_data_offset']+40,bone_set_words)
    bone_set_start=int(output['bone_set_start']);bone_set_end=int(output['bone_set_end'])
    bone_set_delta=len(new_bone_set_table)-(bone_set_end-bone_set_start)

    new_shape_table,shape_end,shape_part_count,shape_value_count=_rebuild_shape_table(
        output,mapping_by_output,native_models,new_idxoff,exporter_dropped_by_output,
        suppression_by_native,topology_modes)
    shape_start=int(output['bone_set_end'])
    shape_delta=len(new_shape_table)-(shape_end-shape_start)
    struct.pack_into('<h',prefix,output['model_data_offset']+14,shape_part_count)
    struct.pack_into('<H',prefix,output['model_data_offset']+16,shape_value_count)
    new_vertex_size = len(new_vertex_buffer)
    new_index_size = len(new_index_buffer)

    old_mesh_part_bytes = int(output['mesh_parts_end']) - int(output['mesh_parts_start'])
    mesh_part_delta = len(new_mesh_part_table) - old_mesh_part_bytes
    new_vertex_offset = int(lod0['voff']) + mesh_part_delta + bone_set_delta + shape_delta
    new_index_offset = new_vertex_offset + new_vertex_size
    if new_vertex_offset < 0 or new_index_offset < new_vertex_offset:
        raise ValueError('Native body graft generated invalid vertex/index buffer offsets.')

    # Runtime metadata includes both resized tables; retain the original stack size.
    runtime_size=new_vertex_offset-68-struct.unpack_from('<I',prefix,4)[0]
    if runtime_size<0:raise ValueError('Native body graft generated invalid runtime metadata size.')
    struct.pack_into('<I',prefix,8,runtime_size)
    struct.pack_into('<I', prefix, 16, new_vertex_offset) # file header vertexBufferOffsets[0]
    struct.pack_into('<I', prefix, 28, new_index_offset)  # file header indexBufferOffsets[0]
    struct.pack_into('<I', prefix, 40, new_vertex_size)   # file header vertexBufferSizes[0]
    struct.pack_into('<I', prefix, 52, new_index_size)    # file header indexBufferSizes[0]
    struct.pack_into('<i', prefix, lod0['struct_off'] + 44, new_vertex_size)
    struct.pack_into('<i', prefix, lod0['struct_off'] + 48, new_index_size)
    struct.pack_into('<i', prefix, lod0['struct_off'] + 52, new_vertex_offset)
    struct.pack_into('<i', prefix, lod0['struct_off'] + 56, new_index_offset)

    # Keep the source equipment-model flags; the generic importer resets some of them.
    preserved_flags = None
    if source_model_mdl is not None:
        source_model = _parse(Path(source_model_mdl).resolve())
        preserved_flags = {}
        for name, relative in (('Flags1', 19), ('Flags2', 23), ('Flags3', 36)):
            value = int(source_model['model_data'][name])
            prefix[output['model_data_offset'] + relative] = value & 0xFF
            preserved_flags[name] = value

    # All edits above used offsets from the original metadata layout. Splice the
    # resized MeshPart table only after those writes so downstream tables (bone
    # sets, materials, shape metadata) move together without stale write offsets.
    mesh_parts_start = int(output['mesh_parts_start'])
    mesh_parts_end = int(output['mesh_parts_end'])
    # Bone tables occur after MeshParts; splice the later table first so both original offsets stay valid.
    prefix = prefix[:shape_start]+new_shape_table+prefix[shape_end:]
    prefix = prefix[:bone_set_start]+new_bone_set_table+prefix[bone_set_end:]
    prefix = prefix[:mesh_parts_start] + new_mesh_part_table + prefix[mesh_parts_end:]
    if len(prefix) != new_vertex_offset:
        raise ValueError(
            f'Native body graft metadata resize mismatch: prefix={len(prefix)} expected vertex offset={new_vertex_offset}.'
        )

    result = bytes(prefix) + bytes(new_vertex_buffer) + bytes(new_index_buffer) + suffix
    output_mdl.parent.mkdir(parents=True, exist_ok=True)
    output_mdl.write_bytes(result)

    # Final audit: native body data must match and non-body data must still be untouched.
    final = _parse(output_mdl)
    _read_shapes(final)  # audit rebuilt mesh-local indices and metadata ranges
    body_checks = {}
    for om, row in mapping_by_output.items():
        native = native_models[row['native_mdl']]; nm = row['native_mesh']
        stream_checks = []
        for stream in range(3):
            native_block = _stream_block(native, nm, stream)
            final_block = _stream_block(final, om, stream)
            stream_checks.append({
                'stream': stream, 'present': bool(native_block), 'exact': native_block == final_block,
                'native_sha256': _sha(native_block), 'output_sha256': _sha(final_block),
            })
        suppressed=suppression_by_native.get((row['slot'],nm),set())
        expected_index = expected_index_blocks[om]
        index_exact = _index_block(final, om) == expected_index
        final_bones = _bone_names(final, om)
        native_bones = _bone_names(native, nm)
        weighted_ordinals = _weighted_local_bone_ordinals_for_mesh(native, nm)
        weighted_bones_exact = all(
            ordinal < len(final_bones) and ordinal < len(native_bones) and final_bones[ordinal] == native_bones[ordinal]
            for ordinal in weighted_ordinals
        )
        full_bones_exact = final_bones == native_bones
        declaration_exact = final['declarations'][om] == native['declarations'][nm]
        final_parts = final['infos'][0][om]['parts']
        final_base = int(final['infos'][0][om]['idxoff'])
        final_layout = [(int(p['index_offset']) - final_base, int(p['index_count'])) for p in final_parts]
        expected_layout = list(zip(expected_part_offsets[om], expected_part_counts[om]))
        part_layout_exact = final_layout == expected_layout
        final_masks = [int(p['attribute_mask']) for p in final_parts]
        expected_masks = part_attribute_masks[om]
        attribute_masks_exact = final_masks == expected_masks
        if not all(item['exact'] for item in stream_checks) or not index_exact or not weighted_bones_exact or not declaration_exact or not attribute_masks_exact or not part_layout_exact:
            raise ValueError(f'Native body graft post-write audit failed for output mesh {om}.')
        bone_set_index = int(final['infos'][0][om]['bone_set'])
        body_checks[str(om)] = {
            'slot': row['slot'], 'native_mesh': nm, 'streams': stream_checks,
            'authored_foot_pose': pose_report is not None and row['slot']=='Feet',
            'indices_exact': index_exact, 'weighted_bone_names_exact': weighted_bones_exact,
            'full_bone_names_exact': full_bones_exact,
            'unused_bone_substitutions': [
                {'local_slot': ordinal, 'native_name': name}
                for ordinal, name in substituted_unused_slots.get(bone_set_index, [])
            ],
            'declaration_exact': declaration_exact,
            'mesh_part_layout_exact': part_layout_exact, 'mesh_part_count': len(final_parts),
            'attribute_masks_exact': attribute_masks_exact, 'attribute_masks': final_masks,
            'suppressed_triangles': len(suppressed),
            'topology_mode': topology_modes[om],
            'exporter_zero_area_triangles_omitted': len(exporter_dropped_by_output[om]),
        }

    garment_checks = {}
    for mesh_index, before_hashes in untouched_hashes.items():
        after_hashes = []
        for stream in range(3):
            if int(output['infos'][0][mesh_index]['stride'][stream]) <= 0: continue
            after_hashes.append(_sha(_stream_block(final, mesh_index, stream)))
        index_exact = _index_block(final, mesh_index) == _index_block(output, mesh_index)
        final_info = final['infos'][0][mesh_index]
        final_base = int(final_info['idxoff'])
        final_part_signature = [
            (
                int(part['index_offset']) - final_base,
                int(part['index_count']),
                int(part['attribute_mask']),
                (int(part['bone_start']) << 16) | int(part['bone_count']),
            )
            for part in (final_info.get('parts') or [])
        ]
        part_semantics_exact = final_part_signature == garment_part_signatures.get(mesh_index, [])
        bone_table_exact = _bone_names(final,mesh_index)==_bone_names(output,mesh_index)
        exact = before_hashes == after_hashes and index_exact and part_semantics_exact and bone_table_exact
        if not exact:
            raise ValueError(f'Native body graft altered non-body output mesh {mesh_index}.')
        garment_checks[str(mesh_index)] = {
            'vertex_streams_exact': before_hashes == after_hashes,
            'indices_exact': index_exact, 'mesh_part_semantics_exact': part_semantics_exact,
            'bone_table_exact': bone_table_exact,
        }

    if preserved_flags is not None:
        for key, expected in preserved_flags.items():
            if int(final['model_data'][key]) != expected:
                raise ValueError(f'Native body graft failed to preserve source model {key}: {final["model_data"][key]} != {expected}')

    return {
        'ok': True,
        'imported_mdl': str(imported_mdl), 'output_mdl': str(output_mdl), 'conversion_report': str(conversion_report),
        'input_sha256': _sha(imported_mdl.read_bytes()), 'output_sha256': _sha(result),
        'old_vertex_buffer_size': int(lod0['vsize']), 'new_vertex_buffer_size': int(new_vertex_size),
        'body_meshes': pair_details, 'body_checks': body_checks, 'non_body_checks': garment_checks,
        'output_mesh_remap': output_mesh_remap,
        'preserved_model_flags': preserved_flags,
    }
