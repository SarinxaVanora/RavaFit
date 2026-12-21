"""Read IVCS v2.3 base skeletons for the LoBoFit geometry experiment.

Only the 168-bone, inline-name HK 2014 tagfile layout is supported. Reading
the three arrays as a unit avoids confusing mapper poses with the base pose.
"""
from pathlib import Path
import re
import struct
from zipfile import ZipFile

import numpy as np
from scipy.spatial.transform import Rotation


_LIMIT = 8 * 1024 * 1024
_TAG = bytes.fromhex('1e0db0cacefa11d0020a1c') + b'hk_2014.2.5-r1'
_COUNT = 168
_ARRAY = b'\xd0\x02'  # packed integer 168


def _read(path, code):
    path = Path(path)
    if path.suffix.lower() == '.pmp':
        suffix = f'chara/human/c{code}/skeleton/base/b0001/skl_c{code}b0001.sklb'
        with ZipFile(path) as pack:
            matches = [i for i in pack.infolist()
                       if ('/' + i.filename.replace('\\', '/').lower()).endswith('/' + suffix)]
            if len(matches) != 1 or matches[0].file_size > _LIMIT:
                raise ValueError(f"Expected one base SKLB for c{code}")
            with pack.open(matches[0]) as file:
                return file.read(_LIMIT + 1)
    if path.suffix.lower() != '.sklb':
        raise ValueError("Expected a .pmp or .sklb skeleton")
    with path.open('rb') as file:
        return file.read(_LIMIT + 1)


def _decode(data, code):
    if not 24 <= len(data) <= _LIMIT or data[:8] != b'blks0031':
        raise ValueError("Unsupported SKLB header")
    offset = struct.unpack_from('<I', data, 12)[0]
    if struct.unpack_from('<I', data, 20)[0] != int(code):
        raise ValueError("Skeleton race does not match the requested body")
    if offset < 24 or not data.startswith(_TAG, offset):
        raise ValueError("Unsupported SKLB Havok payload")
    root = _ARRAY + b'\x01\x0cn_root'
    names_at = data.find(root, offset)
    if names_at < 0 or data.find(root, names_at + 1) >= 0:
        raise ValueError("Missing or ambiguous IVCS base skeleton")
    # One to two packed bytes per parent. The first index is -1.
    begin = data.rfind(_ARRAY + b'\x08\x03', max(offset, names_at - 2*_COUNT - 3), names_at)
    if begin < 0:
        raise ValueError("Missing IVCS parent array")
    pos = begin + 3
    parents = []
    for i in range(_COUNT):
        if pos >= names_at:
            raise ValueError("Truncated parent table")
        n = data[pos]
        pos += 1
        if n & 128:
            if pos >= names_at or not 0 < data[pos] < 128:
                raise ValueError("Invalid packed parent")
            n = (n & 127) + 128 * data[pos]
            pos += 1
        if (i == 0 and n != 3) or (i and (n & 1 or n//2 >= i)):
            raise ValueError("Invalid IVCS parent index")
        parents.append(-1 if not i else n//2)
    if pos != names_at:
        raise ValueError("IVCS bone count mismatch")
    pos += 3
    names = []
    for _ in parents:
        if pos >= len(data) or data[pos] & 129:
            raise ValueError("Unsupported IVCS name table")
        size = data[pos] // 2
        pos += 1
        token = data[pos:pos+size]
        if not re.fullmatch(rb'[a-zA-Z0-9_]+', token):
            raise ValueError("Malformed IVCS bone name")
        names.append(token.decode('ascii'))
        pos += size
    if len(set(names)) != _COUNT or not data.startswith(_ARRAY, pos):
        raise ValueError("Ambiguous names or missing IVCS reference pose")
    pos += len(_ARRAY)
    if pos + 48*_COUNT > len(data):
        raise ValueError("Truncated IVCS reference pose")
    pose = np.frombuffer(data, '<f4', 12*_COUNT, pos).reshape(-1, 12).astype(float)
    q = pose[:, 4:8]
    scale = pose[:, 8:11]
    if (not np.isfinite(pose).all() or not np.allclose(np.linalg.norm(q, axis=1), 1, atol=1e-4)
            or (scale <= 0).any() or not np.allclose(scale, 1, atol=1e-3)):
        raise ValueError("Invalid or unsupported IVCS reference transforms")
    return names, parents, pose


def landmarks_from_skeleton(path, race):
    code = str(race)
    if not re.fullmatch('[0-9]{4}', code):
        raise ValueError("Select a four-digit skeleton race")
    names, parents, pose = _decode(_read(path, code), code)
    world = np.repeat(np.eye(4)[None], len(names), axis=0)
    world[:, :3, :3] = Rotation.from_quat(pose[:, 4:8]).as_matrix() * pose[:, None, 8:11]
    world[:, :3, 3] = pose[:, :3]
    # The GLB rest frame is root-relative. Omit the root's placement.
    world[0] = np.eye(4)
    for i in range(1, len(parents)):
        world[i] = world[parents[i]] @ world[i]
    return dict(zip(names, world[:, :3, 3]))
