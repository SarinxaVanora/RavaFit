"""Translate FFXIV rest landmarks and body influences to the 24 research frames."""
import numpy as np

from .reference.bone_projection import BoneStructure, BonesID_dict, KeyBonesNames
from .reference.object_Handle import BodyMesh


class RestLandmarks(dict):
    """Rest points plus the selected rig's explicit native joint hierarchy."""
    def __init__(self, points, parents):
        super().__init__(points)
        self.parents = parents


def landmarks(glb):
    skins = glb.js.get('skins', [])
    if not skins or 'inverseBindMatrices' not in skins[0]:
        raise ValueError("Expected a complete rest skin with inverse bind matrices")
    skin = skins[0]
    names = [glb.js['nodes'][n]['name'] for n in skin['joints']]
    inv = glb.accessor(skin['inverseBindMatrices'])
    if len(set(names)) != len(names) or inv.shape != (len(names), 16):
        raise ValueError("Ambiguous rest skeleton")
    for other in skins[1:]:
        other_names = [glb.js['nodes'][n]['name'] for n in other['joints']]
        if (other_names != names or 'inverseBindMatrices' not in other
                or not np.allclose(glb.accessor(other['inverseBindMatrices']), inv, atol=1e-6)):
            raise ValueError("Conflicting rest skins")
    points = np.linalg.inv(inv.astype(float).reshape(-1, 4, 4).transpose(0, 2, 1))[:, :3, 3]
    # Only use verified ancestry from the exported SKLB. Non-joint scene
    # nodes may occur between joints; walk them, never guess from a label.
    nodes = glb.js['nodes']
    parent_nodes = {}
    for parent, node in enumerate(nodes):
        for child in node.get('children', []):
            if not isinstance(child, int) or not 0 <= child < len(nodes) or child in parent_nodes:
                raise ValueError("Ambiguous skeleton hierarchy")
            parent_nodes[child] = parent
    joint_names = dict(zip(skin['joints'], names))
    parents = {}
    for joint, name in joint_names.items():
        seen = {joint}
        ancestor = parent_nodes.get(joint)
        while ancestor is not None:
            if ancestor in seen:
                raise ValueError("Cyclic skeleton hierarchy")
            seen.add(ancestor)
            if ancestor in joint_names:
                parents[name] = joint_names[ancestor]
                break
            ancestor = parent_nodes.get(ancestor)
    return RestLandmarks(zip(names, points), parents)


def skeleton(p):
    # j_kosi and j_sebo_a share an origin. Split their shared lumbar span.
    pelvis = p['j_kosi']
    neck, head = p['j_kubi'], p['j_kao']
    chains = [
        (['Hips', 'Spine', 'Spine1', 'Spine2', 'Neck', 'Head'],
         [pelvis, (p['j_sebo_a'] + p['j_sebo_b']) / 2, p['j_sebo_b'],
          p['j_sebo_c'], neck, head, head + (head - neck)])]
    for side, suffix in [('Left', '_l'), ('Right', '_r')]:
        chains.extend([
            ([side + n for n in ('Rib', 'Shoulder', 'Arm', 'ForeArm', 'Hand')],
             [p['j_sebo_c']] + [p[n + suffix] for n in
                                ('j_sako', 'j_ude_a', 'j_ude_b', 'j_te', 'j_naka_a')]),
            ([side + n for n in ('Crotch', 'UpLeg', 'Leg', 'Foot')],
             [pelvis, p['j_asi_a' + suffix],
              (p['j_asi_b' + suffix] + p['j_asi_c' + suffix]) / 2,
              p['j_asi_d' + suffix], p['j_asi_e' + suffix]])])
    segments = {key: (a, b) for names, points in chains
                for key, a, b in zip(names, points, points[1:])}
    pair = np.array([segments[k] for k in KeyBonesNames])
    if not np.isfinite(pair).all() or (np.linalg.norm(pair[:, 0] - pair[:, 1], axis=1) < 1e-6).any():
        raise ValueError("Invalid or coincident FFXIV landmarks")
    bones = BoneStructure()
    bones.load_bone_from_array(pair[:, 0].copy(), pair[:, 1].copy())
    bones.create_local_coordArray()
    axes = np.stack((bones.lx_coord, bones.ly_coord, bones.lz_coord), axis=2)
    if not np.allclose(np.linalg.det(axes), 1., atol=1e-4):
        raise ValueError("Unstable bone frame")
    return bones


def semantic(name):
    # These aliases reduce body support to the 24 research frames only.
    # They do not rewrite the original native animation/physics weights.
    # YAB abdomen and glute controls descend from j_kosi; IVCS pelvic
    # controls share that same anatomical frame (including their chains).
    pelvic = {'ya_fukubu_phys', 'iv_koumon', 'iv_kuritto', 'iv_omanko',
              'iv_ochinko_a', 'iv_ochinko_b', 'iv_ochinko_c', 'iv_ochinko_d',
              'iv_ochinko_e', 'iv_ochinko_f', 'iv_funyachin_phy_a',
              'iv_funyachin_phy_b', 'iv_funyachin_phy_c', 'iv_funyachin_phy_d'}
    if name in pelvic:
        return 'Hips'
    trunk = {'n_root': 'Hips', 'n_hara': 'Hips', 'j_kosi': 'Hips', 'j_sebo_a': 'Spine',
             'iv_fukubu_phys': 'Spine', 'j_sebo_b': 'Spine1', 'j_sebo_c': 'Spine2',
             'j_kubi': 'Neck', 'j_kao': 'Head'}
    if name in trunk:
        return trunk[name]
    base, _, suffix = name.rpartition('_')
    if suffix not in ('l', 'r'):
        raise ValueError(f"Unmapped body bone {name}")
    side = 'Left' if suffix == 'l' else 'Right'
    if base in ('j_mune', 'iv_kyokin_phys', 'iv_c_mune', 'j_ex_top_a'):
        return 'Spine2'
    if base in ('iv_shiri', 'iv_kougan', 'ya_shiri_phys', 'iv_koumon', 'iv_inshin', 'iv_kintama_phys'):
        return 'Hips'
    if base == 'n_ear_b':
        return 'Head'
    part = {'j_sako': 'Shoulder', 'j_ude_a': 'Arm', 'n_hkata': 'Arm',
            'iv_nitoukin': 'Arm', 'j_ude_b': 'ForeArm', 'n_hhiji': 'ForeArm',
            'j_te': 'Hand', 'n_hte': 'Hand', 'j_asi_a': 'UpLeg', 'j_asi_b': 'UpLeg',
            'iv_daitai_phys': 'UpLeg', 'ya_daitai_phys': 'UpLeg', 'j_asi_c': 'Leg', 'j_asi_d': 'Foot',
            'j_asi_e': 'Foot'}.get(base)
    if base.startswith('iv_asi_'):
        part = 'Foot'
    if base.startswith(('j_hito_', 'j_ko_', 'j_kusu_', 'j_naka_', 'j_oya_',
                        'iv_hito_', 'iv_ko_', 'iv_kusu_', 'iv_naka_', 'iv_oya_')):
        part = 'Hand'
    if part is None:
        raise ValueError(f"Unmapped body bone {name}")
    return side + part


def semantic_from_rig(name, parents=None):
    # Existing known controls keep their certified guide assignment. New
    # controls may inherit the nearest known ancestor ONLY when that exact
    # bone and chain exist in the selected rig. Native weights stay intact.
    visited = set()
    current = name
    while current not in visited:
        visited.add(current)
        try:
            return semantic(current)
        except ValueError:
            if not parents or current not in parents:
                break
            current = parents[current]
    raise ValueError(f"Unmapped body bone {name}: no verified anatomical ancestor")


def reduce_weights(weights, names, parents=None):
    if (weights.ndim != 2 or weights.shape[1] != len(names) or not np.isfinite(weights).all()
            or (weights < 0).any() or (weights.sum(axis=1) <= 0).any()):
        raise ValueError("Invalid body weights")
    out = np.zeros((len(weights), len(KeyBonesNames)), np.float32)
    for j, name in enumerate(names):
        if weights[:, j].any():
            out[:, BonesID_dict[semantic_from_rig(name, parents)]] += weights[:, j]
    return out / out.sum(axis=1, keepdims=True)


def avatar(points, surfaces, *, collision_query="reference"):
    if collision_query == "surface":
        from .collision import SurfaceBody
        body = SurfaceBody()
    elif collision_query == "reference":
        body = BodyMesh()
    else:
        raise ValueError("Unknown LoBoFit collision query")
    body.Bones = skeleton(points)
    verts, faces, weights = [], [], []
    start = 0
    for ref in surfaces:
        v, f = ref['V'], ref['F']
        if (not np.isfinite(v).all() or len(ref['W']) != len(v) or not len(f)
                or f.min() < 0 or f.max() >= len(v)):
            raise ValueError("Invalid catalogue surface")
        verts.append(v)
        faces.append(f + start)
        weights.append(reduce_weights(ref['W'], ref['joint_names'], getattr(points, 'parents', None)))
        start += len(v)
    body.vertices = np.vstack(verts).astype(np.float32)
    body.faces = np.vstack(faces).astype(np.int32)
    body.LBS_weight = np.vstack(weights)
    return body
