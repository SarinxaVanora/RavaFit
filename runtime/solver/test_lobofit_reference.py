"""No game assets or external downloads needed. Install the reference extras first."""

import numpy as np
import pytest

pytest.importorskip("open3d")
torch = pytest.importorskip("torch")
from lobofit import ffxiv, rig
from lobofit.geometry import indexed_surface, build_layer
from lobofit.layers import Stitch, fit_layers
from lobofit.solve import Sampling, connection_term


def points():
    p = dict(j_kosi=(0, 1, 0), j_sebo_a=(0, 1, 0), j_sebo_b=(0, 1.2, 0),
             j_sebo_c=(0, 1.4, 0), j_kubi=(0, 1.6, 0), j_kao=(0, 1.7, 0))
    for letter, sign in (('l', 1), ('r', -1)):
        for name, x, y, z in [('sako', .05, 1.46, 0), ('ude_a', .14, 1.45, 0),
                              ('ude_b', .36, 1.2, 0), ('te', .5, 1, 0),
                              ('naka_a', .55, .96, 0), ('asi_a', .1, .9, 0),
                              ('asi_b', .1, .55, 0), ('asi_c', .1, .47, 0),
                              ('asi_d', .1, .08, 0), ('asi_e', .1, 0, .12)]:
            p[f'j_{name}_{letter}'] = (sign*x, y, z)
    return {k: np.array(v, dtype=float) for k, v in p.items()}


def tube(radius):
    angle = np.arange(12) * np.pi / 6
    v = np.array([[radius*np.cos(t), y, radius*np.sin(t)]
                  for y in (1.21, 1.30, 1.39) for t in angle], np.float32)
    i = np.arange(24)
    j = i // 12 * 12 + (i + 1) % 12
    return v, np.vstack([np.stack([i, i+12, j], 1), np.stack([i+12, j+12, j], 1)])


def body():
    v, f = tube(.13)
    result = rig.avatar(points(), [dict(V=v, F=f, W=np.ones((len(v), 1)), joint_names=['j_sebo_b'])])
    result.region_slots = np.array(['Chest'])
    result.region_retained = np.array([True])
    result.region_vertex_ranges = np.array([[0,len(v)]])
    result.region_face_ranges = np.array([[0,len(f)]])
    return result


def test_complete_local_frame_round_trip():
    b = body()
    v = torch.as_tensor(tube(.14)[0])
    _, coords = b.verts_project_to_abk(v)
    w = torch.full((len(v), 24), 1 / 24)
    assert coords.shape == (len(v), 24, 3)
    torch.testing.assert_close(b.abk_project_to_verts(coords, w), v, atol=5e-7, rtol=0)


def test_ambiguous_rest_pose_fails_closed():
    p = points()
    p['j_kao'] = p['j_kubi']
    with pytest.raises(ValueError, match="coincident"):
        rig.skeleton(p)


def test_reduce_weights_preserves_side_and_rejects_unknown_influence():
    out = rig.reduce_weights(np.array([[.25, .5, .25, 0]]),
                             ['j_te_r', 'j_te_l', 'j_oya_a_r', 'unknown'])
    assert out[0, rig.BonesID_dict['RightHand']] == .5
    assert out[0, rig.BonesID_dict['LeftHand']] == .5
    with pytest.raises(ValueError, match="Unmapped"):
        rig.reduce_weights(np.ones((1, 1)), ['unknown'])


def test_rest_landmarks_capture_native_joint_ancestry():
    class GLB:
        js = {'skins': [{'joints': [0, 2, 3], 'inverseBindMatrices': 0}],
              'nodes': [{'name':'j_kosi','children':[1]},
                        {'name':'scene-wrapper','children':[2]},
                        {'name':'unknown_ctrl','children':[3]},
                        {'name':'unknown_tip'}]}
        def accessor(self, i):
            return np.tile(np.eye(4).reshape(1,16),(3,1))
    rest = rig.landmarks(GLB())
    assert rest.parents == {'unknown_ctrl':'j_kosi','unknown_tip':'unknown_ctrl'}
    assert rig.semantic_from_rig('unknown_tip', rest.parents) == 'Hips'


def test_custom_rig_guide_weights_use_exact_ancestry_only():
    names = ['custom_thigh_ctrl', 'custom_chain', 'j_mune_l']
    weights = np.array([[.25, .5, .25]], dtype=np.float32)
    parents = {'custom_thigh_ctrl': 'custom_thigh_parent',
               'custom_thigh_parent': 'j_asi_a_l',
               'custom_chain': 'j_te_r', 'j_mune_l': 'j_kosi'}
    out = rig.reduce_weights(weights, names, parents)
    assert out[0, rig.BonesID_dict['LeftUpLeg']] == .25
    assert out[0, rig.BonesID_dict['RightHand']] == .5
    assert out[0, rig.BonesID_dict['Spine2']] == .25  # certified alias wins
    np.testing.assert_array_equal(weights, [[.25, .5, .25]])
    for bad in ({}, {'unknown':'custom'}, {'unknown':'cycle','cycle':'unknown'}):
        with pytest.raises(ValueError, match="no verified anatomical ancestor"):
            rig.reduce_weights(np.ones((1, 1)), ['unknown'], bad)


def test_catalogue_physics_bones_reduce_to_anatomical_frames_without_weight_changes():
    groups = {
        'Hips': ['ya_fukubu_phys', 'ya_shiri_phys_l', 'ya_shiri_phys_r',
                 'iv_koumon', 'iv_koumon_l', 'iv_koumon_r', 'iv_inshin_l',
                 'iv_inshin_r', 'iv_kuritto', 'iv_omanko', 'iv_kintama_phys_l',
                 'iv_kintama_phys_r', *['iv_ochinko_' + c for c in 'abcdef'],
                 *['iv_funyachin_phy_' + c for c in 'abcd']],
        'LeftUpLeg': ['ya_daitai_phys_l'],
        'RightUpLeg': ['ya_daitai_phys_r'],
        'Spine2': ['iv_c_mune_l', 'iv_c_mune_r', 'j_ex_top_a_l', 'j_ex_top_a_r'],
    }
    names = [n for ns in groups.values() for n in ns]
    w = np.eye(len(names), dtype=np.float32)
    out = rig.reduce_weights(w, names)
    for frame, ns in groups.items():
        for name in ns:
            assert out[names.index(name), rig.BonesID_dict[frame]] == 1
    np.testing.assert_array_equal(out.sum(axis=1), np.ones(len(names)))
    np.testing.assert_array_equal(w, np.eye(len(names), dtype=np.float32))
    with pytest.raises(ValueError, match="Unmapped"):
        rig.reduce_weights(np.ones((1, 1)), ['ya_unknown_phys'])


def test_invalid_sampling_indices_do_not_wrap():
    sample = Sampling(np.array([[0, -1, 1]]), np.array([[.5, .5, 0]]))
    with pytest.raises(ValueError, match="sampling"):
        sample(torch.eye(3))


def test_split_uv_edges_and_disconnected_fans():
    v = np.array([[0,0,0], [1,0,0], [0,1,0], [1,0,0], [0,0,0], [1,-1,0],
                  [2,0,0], [2,2,0]])
    f = np.array([[0,1,2], [3,4,5], [0,6,7], [0,0,1]])
    points_, faces, ids = indexed_surface(v, f)
    assert len(points_) == 7
    np.testing.assert_array_equal(ids, [0,1,2])
    np.testing.assert_array_equal(points_[faces], v[f[ids]])


def grid(n=7):
    v = np.array([(x, y, 0) for y in range(n) for x in range(n)], np.float32)
    faces = []
    for i in range(n*(n-1)):
        if (i+1) % n:
            faces.extend([[i, i+1, i+n], [i+1, i+n+1, i+n]])
    return v, np.asarray(faces)


def test_nearby_pieces_never_sample_each_other():
    v, f = grid()
    uv = v[f, :2]
    layer = build_layer(np.vstack([v, v+[0., 0., .00001]]), np.vstack([f, f+len(v)]),
                        'all', .5, corner_uv=np.vstack([uv, uv]))
    assert len(layer.coarse_faces) < 2 * len(f)
    values = torch.cat([torch.zeros(len(v), 1), torch.ones(len(v), 1)])
    torch.testing.assert_close(layer.up(layer.down(values)), values)


def test_mirrored_uv_patches_do_not_share_samples():
    v, f = grid()
    uv = v[:, :2].copy()
    uv[:, 0] = abs(uv[:, 0] - 3)
    layer = build_layer(v, f, 'all', .5, corner_uv=uv[f])
    assert len(layer.coarse_faces) < len(f)
    samples = torch.as_tensor(v)
    torch.testing.assert_close(layer.up(layer.down(samples)), samples)
    retained = layer.down.indices[:, 0]
    assert set(np.where(v[:, 0] == 3)[0]) <= set(retained)
    assert (layer.up.weights >= 0).all()


def test_chart_seam_and_zero_area_triangle_keep_their_vertices():
    v, f = grid()
    uv = v[f, :2].copy()
    uv[uv[:, :, 0].mean(1) > 3, :, 0] += 10
    uv[14] = 0
    layer = build_layer(v, f, 'all', .5, corner_uv=uv)
    kept = set(layer.down.indices[:, 0])
    assert len(kept) < len(v)
    assert set(f[14]) <= kept
    assert set(np.where(v[:, 0] == 3)[0]) <= kept


def test_missing_uv_uses_exact_identity_maps():
    v, f = grid()
    for uv in (None, np.full((*f.shape, 2), np.nan)):
        layer = build_layer(v, f, 'all', .25, corner_uv=uv)
        np.testing.assert_array_equal(layer.coarse_faces, f)


def test_reduction_cannot_cut_through_another_component():
    v, f = grid(5)
    # A small vertical triangle under the centre of a raised patch intersects
    # the plane if its centre vertex is dropped.
    v[12, 2] = 1
    tab = np.array([[1.9, 2., -.1], [2.1, 2., -.1], [2., 2.1, .1]], np.float32)
    local = build_layer(v, f, 'all', .25, corner_uv=v[f, :2])
    assert 12 not in local.down.indices
    vertices = np.vstack((v, tab))
    faces = np.vstack((f, [25, 26, 27]))
    layer = build_layer(vertices, faces, 'all', .25, corner_uv=vertices[faces, :2])
    assert 12 in layer.down.indices
    assert len(layer.coarse_faces) == len(faces)


def test_connection_loss_is_distance_preserving_and_one_sided():
    v = torch.tensor([[2., 0., 0.]])
    inside = torch.zeros_like(v, requires_grad=True)
    energy = connection_term(v, inside, inside, [0], [0])
    assert energy(-v).item() == 0
    test = (v * 2).requires_grad_()
    assert energy(test).item() == 4
    energy(test).backward()
    assert test.grad[0, 0] == 4
    assert inside.grad is None


def test_two_levels_and_two_stitched_layers_execute_on_cpu():
    layers = [build_layer(*tube(r), 'all', 1) for r in (.14, .15)]
    pairs = np.array([[0,0], [3,3]])
    target = body()
    history = []
    result = fit_layers(layers, body(), target, steps=4,
                        stitches=[[], [Stitch(0, pairs, pairs)]],
                        report=lambda *args: history.append(args[:3]))
    assert history == [(l, stage, i) for l in (0,1) for stage in ('coarse','fine') for i in (0,3)]
    assert len(target.vertices) == 36 and target.mesh_h is not None
    for layer, outcome in zip(layers, result):
        np.testing.assert_allclose(outcome.initial, layer.vertices, rtol=0, atol=5e-7)
        assert torch.isfinite(outcome.fitted).all()
        assert outcome.blending.shape == (36, 24)


def test_invalid_connections_cannot_refer_to_later_layer():
    pairs = np.array([[0,0]])
    with pytest.raises(ValueError, match="previously"):
        fit_layers([build_layer(*tube(.14), 'all', 1)], body(), body(),
                   stitches=[[Stitch(0, pairs, pairs)]], steps=4)


def test_host_exposes_only_native_conversion():
    import server_core
    assert "convert" in server_core.METHODS
    assert "lobofit_geometry" not in server_core.METHODS


def test_output_is_separate_and_not_overwritten(tmp_path):
    for path in [tmp_path / 'real.glb', tmp_path / 'existing.npz']:
        path.write_bytes(b'unmodified')
        with pytest.raises(ValueError, match="fresh"):
            ffxiv.run({"output_geometry":str(path)})
        assert path.read_bytes() == b'unmodified'


def test_distinct_meshes_with_matching_local_indices_are_not_adjacent(monkeypatch):
    from lobofit import audit
    monkeypatch.setattr(audit, "crossings", lambda *args: np.array([[0, 1], [1, 0]]))
    f = np.arange(6).reshape(2, 3)
    corners = f % 3
    assert audit._self_faces(None, f, corners, np.array([[0, 3], [3, 6]])) == (2, 2)
    assert audit._self_faces(None, f, corners, np.array([[0, 6]])) == (2, 0)


def test_diagnostic_round_trip_retains_original_corners_and_both_stages(tmp_path, monkeypatch):
    import json
    from lobofit import audit
    v, f = tube(.14)

    class Garment:
        def mesh_names(self):
            return ["fabric"]

        def data(self, name):
            return dict(V=v, F=f)

    monkeypatch.setattr(ffxiv, "_inputs", lambda spec: (Garment(), body(), body()))
    monkeypatch.setattr(audit, "_inputs", ffxiv._inputs)
    output = tmp_path / "test.npz"
    spec = dict(output_geometry=str(output), steps=4,
                lobofit_layers=[dict(meshes=["fabric"], focus="all", coarse_ratio=1)])
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(spec))
    assert ffxiv.run(json.loads(path.read_text()))["geometry_only"]
    with np.load(output, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["layer_0_source_corners"], f)
        np.testing.assert_array_equal(data["layer_0_source"][data["layer_0_faces"]], v[f])
    with pytest.raises(ValueError, match="collision query disagree"):
        audit.audit(dict(spec, collision_query="surface"))
    metrics = audit.audit(spec)["measurements"]
    assert [m["side"] for m in metrics] == ["source", "lifted", "raw", "fitted"]
    assert metrics[0]["gap_p05_p50_p95"][1] == pytest.approx(.01, abs=.001)
    assert metrics[0]["body_faces"] == metrics[0]["original_index_self_faces"] == 0
    spec["lobofit_layers"][0]["meshes"] = ["other"]
    with pytest.raises(ValueError, match="disagree"):
        audit.audit(spec)


def test_reduction_rejects_inverted_faces_and_new_crossings():
    from lobofit.geometry import _preserves_surface
    f = np.arange(6).reshape(2, 3)
    v = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0],
                  [3, .5, -1], [3, .5, 1], [3, 1, 1]], dtype=float)
    assert _preserves_surface(v, f, v)
    assert not _preserves_surface(v, f, v[[1, 0, 2, 3, 4, 5]])
    crossed = v.copy()
    crossed[3:, 0] -= 2.5
    assert not _preserves_surface(v, f, crossed)
    assert _preserves_surface(crossed, f, crossed)


def test_unsafe_reduction_keeps_island_at_full_resolution(monkeypatch):
    from lobofit import geometry
    v, f = grid()
    monkeypatch.setattr(geometry, "_preserves_surface", lambda *args: False)
    layer = build_layer(v, f, "all", .5, corner_uv=v[f, :2])
    np.testing.assert_array_equal(layer.coarse_faces, f)
    original = torch.as_tensor(v)
    torch.testing.assert_close(layer.up(layer.down(original)), original, rtol=0, atol=0)


def _test_sklb():
    """Synthetic HK tagfile segment with a translated root and rotated parent."""
    import struct
    data = bytearray(32)
    data[:8] = b'blks0031'
    struct.pack_into('<I', data, 12, 32)
    struct.pack_into('<I', data, 20, 901)
    data += bytes.fromhex('1e0db0cacefa11d0020a1c') + b'hk_2014.2.5-r1'
    data += b'\xd0\x02\x08\x03\x00\x02' + bytes(164) + b'\x80\x01'
    data += b'\xd0\x02\x01'
    names = [b'n_root'] + [f'test_{i}'.encode() for i in range(1, 168)]
    for name in names:
        data += bytes([len(name)*2]) + name
    pose = np.zeros((168, 12), dtype='<f4')
    pose[:, 3] = pose[:, 7] = 1
    pose[:, 8:11] = 1
    pose[0, :3] = [2, 4, 7]
    pose[1, 6:8] = np.sqrt(.5)
    pose[1, 1] = pose[2, 0] = 1
    pose[64, 2] = 3
    data += b'\xd0\x02' + pose.tobytes()
    return data


def test_sklb_composes_root_relative_reference_pose(tmp_path):
    from lobofit.sklb import landmarks_from_skeleton
    path = tmp_path / 'test.sklb'
    path.write_bytes(_test_sklb())
    result = landmarks_from_skeleton(path, '0901')
    assert len(result) == 168
    np.testing.assert_allclose(result['test_2'], [0, 2, 0], atol=1e-7)
    np.testing.assert_allclose(result['test_167'], [0, 0, 3])
    with pytest.raises(ValueError, match='race'):
        landmarks_from_skeleton(path, '0201')


def test_ivcs_pack_requires_a_unique_matching_base(tmp_path):
    from zipfile import ZipFile
    from lobofit.sklb import landmarks_from_skeleton
    path = tmp_path / 'pack.pmp'
    base = 'chara/human/c0901/skeleton/base/b0001/skl_c0901b0001.sklb'
    with ZipFile(path, 'w') as z:
        z.writestr('rig/' + base, _test_sklb())
        z.writestr('other.sklb', b'ignored')
    assert len(landmarks_from_skeleton(path, '0901')) == 168
    with pytest.raises(ValueError, match='one base'):
        landmarks_from_skeleton(path, '0201')
    with ZipFile(path, 'a') as z:
        z.writestr('second/' + base, _test_sklb())
    with pytest.raises(ValueError, match='one base'):
        landmarks_from_skeleton(path, '0901')


def test_ivcs_rejects_bad_pose_and_parent(tmp_path):
    from lobofit.sklb import landmarks_from_skeleton
    path = tmp_path / 'test.sklb'
    data = _test_sklb()
    path.write_bytes(data[:-1])
    with pytest.raises(ValueError, match='Truncated'):
        landmarks_from_skeleton(path, '0901')
    data[-48:-44] = np.array([np.nan], dtype='<f4').tobytes()
    path.write_bytes(data)
    with pytest.raises(ValueError, match='reference transforms'):
        landmarks_from_skeleton(path, '0901')
    data[data.index(b'\xd0\x02\x08\x03') + 4] = 2
    path.write_bytes(data)
    with pytest.raises(ValueError, match='parent index'):
        landmarks_from_skeleton(path, '0901')


def test_skeleton_selection_does_not_load_a_proxy_glb(monkeypatch):
    from lobofit import sklb
    spec = dict(source_rest_glb="original", source_glb="proxy", target_skeleton="skeleton.pmp",
                target_race_code="0901", slots=[{}])
    opened = []
    monkeypatch.setattr(ffxiv, "ProductionGLB", lambda p: opened.append(p) or p)
    monkeypatch.setattr(ffxiv, "landmarks", lambda rig: rig)
    monkeypatch.setattr(sklb, "landmarks_from_skeleton", lambda path, race: (path, race))
    monkeypatch.setattr(ffxiv, "_body", lambda spec, side, points: points)
    assert ffxiv._inputs(spec) == ("original", "original", ("skeleton.pmp", "0901"))
    assert opened == ["original"]
    with pytest.raises(ValueError, match="one target rig"):
        ffxiv._inputs(dict(spec, target_rig_glb='second'))
    with pytest.raises(ValueError, match="one target skeleton race"):
        ffxiv._inputs(dict(spec, slots=[dict(target_race_code='0201')]))


def test_nearest_surface_finds_inward_point_missed_by_centres():
    # The wide triangle at z=0 is closest. Its centre is much farther away
    # than the centre of the small triangle at z=-1.
    v = np.array([[0, 0, 0], [10, 0, 0], [0, 10, 0],
                  [0, 0, -1], [1, 0, -1], [0, 1, -1]], np.float32)
    f = np.arange(6).reshape(2, 3)
    mesh = dict(V=v, F=f, W=np.ones((6, 1)), joint_names=['j_sebo_b'])
    q = torch.tensor([[.2, .2, -.01]], requires_grad=True)
    baseline = rig.avatar(points(), [mesh])
    index, centre, normal, _ = baseline.query_pontential_collision(q)
    assert index.item() == 1 and ((q - centre) * normal).sum() > .008
    target = rig.avatar(points(), [mesh], collision_query="surface")
    index, point, normal, area = target.query_pontential_collision(q)
    assert index.item() == 0 and not point.requires_grad
    torch.testing.assert_close(point, torch.tensor([[.2, .2, 0.]]))
    torch.testing.assert_close(normal, torch.tensor([[0., 0., 1.]]))
    assert area.item() == 50.
    signed = ((q - point) * normal).sum()
    assert signed.item() == pytest.approx(-.01)
    signed.backward()
    torch.testing.assert_close(q.grad, normal)


def test_surface_queries_follow_added_layer_without_mutating_body():
    from lobofit.layers import with_inner_layer
    from types import SimpleNamespace
    mesh = dict(V=tube(.13)[0], F=tube(.13)[1], W=np.ones((36, 1)), joint_names=['j_sebo_b'])
    target = rig.avatar(points(), [mesh], collision_query='surface')
    query = torch.tensor([[.161, 1.30, 0.]])
    assert target.query_pontential_collision(query)[0].item() < len(mesh['F'])
    layer = build_layer(*tube(.16), 'all', 1)
    fitted = SimpleNamespace(fitted=torch.as_tensor(layer.vertices), blending=torch.ones(36, 24)/24)
    combined = with_inner_layer(target, layer, fitted)
    assert combined.query_pontential_collision(query)[0].item() >= len(mesh['F'])
    assert target.query_pontential_collision(query)[0].item() < len(mesh['F'])


def test_collision_query_cannot_silently_fall_back():
    with pytest.raises(ValueError, match='collision query'):
        rig.avatar(points(), [], collision_query="invalid")


def test_surface_query_refreshes_at_configured_intervals(monkeypatch):
    v, f = tube(.13)
    mesh = dict(V=v, F=f, W=np.ones((len(v), 1)), joint_names=['j_sebo_b'])
    target = rig.avatar(points(), [mesh], collision_query="surface")
    query = target.query_pontential_collision
    calls = []

    def record(vertices):
        calls.append(len(vertices))
        return query(vertices)

    monkeypatch.setattr(target, 'query_pontential_collision', record)
    layers = [build_layer(*tube(.14), 'all', 1)]
    fit_layers(layers, body(), target, steps=8, collision_updates=4)
    assert calls == [len(v)] * 8  # Four coarse and four fine lookups
    for invalid in (0, -1, 3, 5, True, 2.0):
        with pytest.raises(ValueError, match="Collision updates"):
            fit_layers(layers, body(), target, steps=8, collision_updates=invalid)


def test_gap_change_reports_drift_for_same_original_vertices():
    from lobofit.audit import _gap_change
    from lobofit.reference.bone_projection import KeyBonesNames
    arms, chest = map(KeyBonesNames.index, ['LeftArm', 'Spine2'])
    summary = _gap_change(np.array([.002, .005, .009]), np.array([.009, .005, .002]),
                          np.array([arms, chest, chest]))
    assert summary['by_source_bone']['LeftArm']['median_fitted'] == pytest.approx(.009)
    assert summary['by_source_bone']['Spine2']['vertices'] == 2
    assert summary['absolute_error_p50_p95'] == pytest.approx([.007, .007])


def test_source_gap_keeps_supported_spacing_and_leaves_loose_garments_alone():
    from lobofit.clearance import source_gap
    plane = np.array([[[-2., -2., 0.], [2., -2., 0.], [0., 2., 0.]]])
    faces = np.array([[0, 1, 2]])
    v = np.array([[-.1, 0., .004], [.1, 0., .004], [0., .1, .004]])
    raw = v + [0, 0, .045]
    result = source_gap(v, faces, raw, plane, plane)
    np.testing.assert_allclose(result, v, atol=1e-7)
    np.testing.assert_array_equal(source_gap(raw, faces, raw, plane, plane), raw)


def test_clearance_detects_body_peak_between_clear_corners():
    from lobofit.clearance import _contacts
    from surface_distance import crossings, closest_surface
    tri = np.array([[[-.1, -.1, -.02], [.1, -.1, -.02], [0., .05, .012]],
                    [[-1., -1., 0.], [1., -1., 0.], [0., 1., 0.]]])
    v = np.array([[-.2, 0., .004], [.2, 0., .004], [0., .3, .004]])
    faces = np.array([[0, 1, 2]])
    assert (closest_surface(v, tri)[2] > .002).all()
    assert len(crossings(v[faces], tri))
    moved = v + _contacts(v, faces, tri, .002)
    assert not len(crossings(moved[faces], tri))


def test_clearance_is_optional_and_preserves_both_optimization_stages():
    from dataclasses import replace
    layer = build_layer(*tube(.14), 'all', 1)
    adjusted = replace(layer, clearance='source_gap')
    fitted = fit_layers([adjusted], body(), body(), steps=8)[0]
    standard = fit_layers([layer], body(), body(), steps=8)[0]
    for key in ('initial', 'coarse', 'lifted', 'raw', 'blending'):
        torch.testing.assert_close(getattr(fitted, key), getattr(standard, key), rtol=0, atol=0)
    assert not torch.equal(fitted.fitted, standard.fitted)
    with pytest.raises(ValueError, match='clearance'):
        fit_layers([replace(layer, clearance='unknown')], body(), body(), steps=8)
    with pytest.raises(ValueError, match='innermost'):
        fit_layers([layer, adjusted], body(), body(), steps=8)


def test_unsupported_cloth_keeps_the_reference_displacement():
    from lobofit.clearance import source_gap
    v, f = tube(.2)
    avatar = body()
    surface = avatar.vertices[avatar.faces]
    reference = v + .001
    np.testing.assert_array_equal(
        source_gap(v, f, v, surface, surface, fallback=reference), reference)


def test_contact_comparison_tracks_faces_and_pieces_separately():
    from lobofit.audit import _contacts, _comparison
    # Two contacts before and after. The first slides on the same buckle,
    # the second moves to another buckle. Component labels are layer-local.
    left = np.array([0, 0, 1, 2])
    right = np.array([0, 1])
    before = _contacts(np.array([[0, 0], [2, 1]]), left, right)
    after = _contacts(np.array([[1, 0], [3, 1]]), left, right)
    summary = _comparison(before, after)
    assert summary['within_piece_pairs'] == 0
    assert summary['face_pair_changes'] == dict(retained=0, added=2, removed=2)
    assert summary['piece_pair_changes'] == dict(retained=1, added=1, removed=1)


def test_self_contacts_count_unordered_piece_pairs_once_and_isolate_folds():
    from lobofit.audit import _contacts, _comparison
    labels = np.array([0, 1, 0, 1])
    pairs = np.array([[0, 1], [1, 2], [1, 3]])
    original = _contacts(pairs, labels, labels, same_layer=True)
    assert original['within_piece'] == 1
    assert original['piece_pairs'] == {(0, 1)}
    empty = _contacts(np.empty((0, 2), dtype=int), labels, labels, same_layer=True)
    result = _comparison(original, empty)
    assert result['pairs'] == 0
    assert result['face_pair_changes']['removed'] == 3
    assert result['piece_pair_changes']['removed'] == 1


def test_layer_support_follows_original_neighbours_even_if_they_pull_away():
    from lobofit.audit import _support_gap
    result = _support_gap(np.array([.003, .004, .3]), np.array([.06, .08, .001]))
    assert result['vertices'] == 2
    assert result['fitted_median'] == pytest.approx(.07)
    assert result['p95_absolute_change'] == pytest.approx(.07505)
    assert _support_gap(np.array([.3]), np.array([.002])) == {'vertices': 0}


def test_shared_grid_preserves_constant_motion_and_coincident_points():
    from lobofit.assembly import _basis
    v = np.array([[.005, 0, .08], [.005, 0, .08], [.31, -.21, .2], [0., 0., 0.]])
    grid = _basis(v, .05)
    np.testing.assert_allclose(grid.sum(1), 1)
    assert grid.data.min() >= 0
    result = grid @ np.arange(grid.shape[1])
    assert result[0] == result[1]


def test_assembly_guides_need_a_positive_volume_transform():
    from lobofit.assembly import assemble
    v, f = tube(.14)
    surface = v[f]
    for guides in ([], [v[:-1]], [v * [-1., 1., 1.]], [v * [1., 0., 1.]]):
        with pytest.raises(ValueError):
            assemble([v], [f], guides, surface, surface)


def test_assembly_requires_real_material_names_and_valid_guide_count():
    target = body()
    target.face_materials = np.array(['skin', 'trim'] * (len(target.faces) // 2))
    spec = dict(lobofit_layers=[{}, {}])
    assert ffxiv.assembly_options(spec, target) == (None, None)
    for cfg in (None, {}, {'guides': 0}, {'guides': 3}, {'guides': True},
                {'guides': 1, 'materials': []}, {'guides': 1, 'materials': ['missing']}):
        with pytest.raises(ValueError):
            ffxiv.assembly_options(dict(spec, assembly=cfg), target)
    guides, selected = ffxiv.assembly_options(
        dict(spec, assembly={'guides': 1, 'materials': ['trim']}), target)
    assert guides == 1
    np.testing.assert_array_equal(selected, target.face_materials == 'trim')


def test_assembly_carries_layers_without_fabricating_solver_stages(tmp_path, monkeypatch):
    from lobofit import audit

    class Garment:
        def mesh_names(self):
            return ['inner', 'trim']

        def data(self, name):
            v, f = tube(.14 if name == 'inner' else .16)
            return dict(V=v, F=f)

    target = body()
    target.face_materials = np.array(['skin'] * len(target.faces))
    monkeypatch.setattr(ffxiv, '_inputs', lambda spec: (Garment(), body(), target))
    monkeypatch.setattr(audit, '_inputs', ffxiv._inputs)
    spec = dict(output_geometry=str(tmp_path / 'stack.npz'), steps=8,
                slots=[dict(slot='Chest'), dict(slot='Hands')],
                assembly=dict(guides=1, materials=['skin'], adaptive=True, guide_slots=['Chest'],
                              details=dict(layer=1, max_span=.035)),
                lobofit_layers=[dict(meshes=[m], focus='all', coarse_ratio=1)
                                 for m in ['inner', 'trim']])
    info = ffxiv.run(spec)
    assert info['layers'][1]['coarse'] is None
    with np.load(spec['output_geometry'], allow_pickle=False) as data:
        assert 'layer_0_individual' in data
        assert 'layer_1_raw' not in data and 'layer_1_blending' not in data
        assert np.isfinite(data['layer_1_fitted']).all()
    rows = audit.audit(spec)['measurements']
    assert [r['side'] for r in rows if r['role'] == 'carried'] == ['source', 'fitted']
    assert rows[-1]['excluded_body_faces'] == 0
    assert rows[-1]['interfaces'][0]['inner_layer'] == 0
    assert 'negative_blend_rows' not in rows[-1]
    with pytest.raises(ValueError, match='contact slots'):
        audit.audit(dict(spec, slots=spec['slots'][:1]))
    with pytest.raises(ValueError, match='assembly options'):
        audit.audit(dict(spec, assembly=dict(guides=2)))


def test_adaptive_assembly_uses_support_without_vertex_correspondence():
    from lobofit.assembly import _body_change
    plane = np.array([[[-2., -2., 0.], [2., -2., 0.], [0., 2., 0.]]])
    support = np.array([[0., 0., 0.], [.1, 0., 0.], [5., 0., 0.]])
    for distance, expected in [(0., 0.), (.01, .5), (.3, 1.)]:
        assert _body_change(support, plane + [0., 0., distance]) == pytest.approx(expected)


def test_detail_options_require_a_carried_layer_and_finite_span():
    spec = dict(lobofit_layers=[{}, {}])
    for details in (None, {}, dict(layer=0, max_span=.05), dict(layer=2, max_span=.05),
                    dict(layer=True, max_span=.05), dict(layer=1, max_span=False),
                    dict(layer=1, max_span=np.inf), dict(layer=1, max_span=-.1)):
        with pytest.raises(ValueError, match='detail'):
            ffxiv.assembly_options(dict(spec, assembly=dict(guides=1, details=details)), None)
    with pytest.raises(ValueError, match='adaptive'):
        ffxiv.assembly_options(dict(spec, assembly=dict(guides=1, adaptive=1)), None)


def test_detail_similarity_is_proper_and_keeps_large_parts_unchanged():
    from lobofit.details import retain_details
    plane = np.array([[[-2., -2., 0.], [2., -2., 0.], [0., 2., 0.]]])
    faces = np.arange(6).reshape(2, 3)
    source = np.array([[-.01, 0, .2], [.01, 0, .2], [0, .02, .2],
                       [-.2, 0, .4], [.2, 0, .4], [0, .2, .4]], dtype=np.float32)
    fitted = source * np.float32(1.5)
    fitted[2, 1] *= 2
    original = fitted.copy()
    result = retain_details([source], [faces], [fitted], plane, 0, .05)
    np.testing.assert_array_equal(original, fitted)
    np.testing.assert_array_equal(result[3:], fitted[3:])
    np.testing.assert_allclose(result[:3].mean(0), fitted[:3].mean(0), atol=1e-7)
    a, b = result[1:3] - result[0]
    assert np.cross(a, b)[2] > 0
    assert np.linalg.norm(b) / np.linalg.norm(a) == pytest.approx(np.sqrt(1.25))


def test_detail_correction_backs_off_at_body_and_other_layers():
    from lobofit.details import retain_details
    from surface_distance import crossings
    plane = np.array([[-2., -2., 0.], [2., -2., 0.], [0., 2., 0.]], dtype=np.float32)
    f = np.array([[0, 1, 2]])
    source = np.array([[-.02, 0., .1], [.02, 0., .1], [0., 0., .16]], dtype=np.float32)
    fitted = source.copy()
    fitted[:, 2] = [.005, .005, .011]
    free = retain_details([source], [f], [fitted], plane[f] - [0, 0, 1], 0, .1)
    assert len(crossings(free[f], plane[f]))
    guarded = retain_details([source], [f], [fitted], plane[f], 0, .1)
    assert guarded[:, 2].min() >= 0
    layered = retain_details([plane, source], [f, f], [plane, fitted], plane[f] - [0, 0, 1], 1, .1)
    assert not len(crossings(layered[f], plane[f]))


def test_assembly_extra_slots_are_measured_without_moving_the_guides(monkeypatch):
    from types import SimpleNamespace
    parts = dict(Chest='torso', Hands='wrist')
    class Library:
        def reference(self, name, slot, *args, **kwargs):
            return dict(mesh_records=[dict(material=parts[slot], face_offset=0, face_count=1, vertex_offset=0, vertex_count=3)], V=np.zeros((3,3)), F=np.array([[0,1,2]]), N=np.zeros((3,3)), UV=np.zeros((3,2)), W=np.ones((3,1)))

    from lobofit import production_spec
    monkeypatch.setattr(production_spec, 'reference', lambda row, side: Library().reference(None,row['slot']))
    monkeypatch.setattr(ffxiv, 'avatar', lambda points, surfaces, **kw: SimpleNamespace(parts=surfaces))
    rows = [dict(slot=slot, target=dict(rbody='test', body='model', variant='standard')) for slot in parts]
    spec = dict(slots=rows, assembly=dict(guides=1, guide_slots=['Chest']))
    target = ffxiv._body(spec, 'target', {})
    assert target.face_materials.tolist() == ['torso', 'wrist']
    assert target.guide_body.parts == target.parts[:1]
    for bad in ([], ['Legs'], ['Hands', 'Hands'], 'Chest'):
        spec['assembly']['guide_slots'] = bad
        with pytest.raises(ValueError, match='guide slots'):
            ffxiv._body(spec, 'target', {})


def _offset_patch(height=.001):
    def square(radius, z):
        v = np.array([[-radius, -radius, z], [radius, -radius, z],
                      [radius, radius, z], [-radius, radius, z]])
        return v[[[0, 1, 2], [0, 2, 3]]]
    return np.vstack([square(.1, 0.), square(.05, height)]), np.array([0, 0, 1, 1])


def test_overlay_requires_a_distinct_close_sheet():
    from lobofit.overlay import detect
    for height in (0., .02):
        assert detect(*_offset_patch(height)) is None
    body_triangles, parts = _offset_patch()
    assert detect(body_triangles, np.zeros_like(parts)) is None
    np.testing.assert_array_equal(detect(body_triangles, parts).outer, parts == 1)
    with pytest.raises(ValueError, match="mesh ranges"):
        detect(body_triangles, parts[:-1])


def test_only_actual_open_border_uses_the_backing_surface():
    from lobofit.overlay import detect
    from surface_distance import closest_surface
    triangles, parts = _offset_patch()
    layer = detect(triangles, parts)
    # Last two points are above the skin but below the patch, including its
    # shared diagonal. Neither is allowed to bypass the ordinary contact test.
    points = np.array([[.0501, 0., .0008], [.0501, .0501, .0008],
                       [.03, 0., .0008], [0., 0., .0008]])
    q, _, signed, _, faces = closest_surface(points, triangles)
    assert (signed < 0).all()
    np.testing.assert_array_equal(layer.rim(triangles, q, signed, faces), [0, 1])
    p, _, depth, _, _ = layer(points, triangles)
    np.testing.assert_allclose(p[:, 2], [0., 0., .001, .001])
    assert (depth < 0).all()
    report = layer.review(points, np.array([[0, 1, 2]]), triangles)
    assert report == dict(inward=4, inward_at_open_rim=2, backing_inward=0,
                          backing_crossing_faces=0)


def test_overlay_does_not_allow_partial_or_ambiguous_surfaces():
    for opt in ({'overlay_contact': 1}, {'overlay_contact': True, 'materials': ['skin']}):
        with pytest.raises(ValueError, match='Overlay contact'):
            ffxiv.assembly_options(dict(lobofit_layers=[{}], assembly=dict(guides=1, **opt)), None)


def test_overlay_falls_back_when_a_backing_surface_is_breached(monkeypatch):
    from lobofit import assembly
    from lobofit.overlay import detect
    triangles, parts = _offset_patch()
    layer = detect(triangles, parts)
    vertices = np.array([[0., 0., .02], [.02, 0., .02], [0., .02, .02], [.01, .01, .04]])
    faces = np.array([[0, 1, 2], [1, 3, 2]])
    calls = []

    def simulate(x, area, f, gap, body, change, query):
        calls.append(query)
        if query is layer:
            x[:, 2] = -.005

    monkeypatch.setattr(assembly, '_relax', simulate)
    result = assembly.assemble([vertices], [faces], [vertices], triangles, triangles, overlay=layer)
    assert calls == [layer, assembly.closest_surface]
    np.testing.assert_allclose(result[0], vertices, atol=1e-7)


def test_broadcast_bone_frames_matches_repeated_frames_exactly():
    from lobofit.reference.bone_projection import Inverse_Relative_Projection
    generator = torch.Generator().manual_seed(71)
    n, k = 129, 24
    src = torch.randn(n, k, 3, generator=generator)
    weight = torch.randn(n, k, generator=generator)
    joints, x, y, z = [torch.randn(k, 3, generator=generator) for _ in range(4)]
    scale = torch.rand(k, 1, generator=generator)
    outputs = []
    for optimized in (False, True):
        coords = src.clone().requires_grad_()
        w = weight.clone().requires_grad_()
        if optimized:
            result = Inverse_Relative_Projection(coords, joints, scale, x, y, z, w)
        else:
            p = coords * scale.unsqueeze(0).repeat(n, 1, 1)
            vec = (p[:, :, 0:1] * x.unsqueeze(0).repeat(n, 1, 1)
                   + p[:, :, 1:2] * y.unsqueeze(0).repeat(n, 1, 1)
                   + p[:, :, 2:3] * z.unsqueeze(0).repeat(n, 1, 1))
            result = torch.matmul(w.unsqueeze(-2), joints.unsqueeze(0).repeat(n, 1, 1) + vec).squeeze(-2)
        result.square().sum().backward()
        outputs.append((result.detach(), coords.grad, w.grad))
    for old, new in zip(*outputs):
        torch.testing.assert_close(old, new, atol=0, rtol=0)


def test_cached_curve_indices_preserve_values_and_gradients():
    from lobofit.reference.mesh_Geo import MeshTopology
    vertices, faces = tube(.14)
    topo = MeshTopology(len(vertices), faces)
    base = torch.as_tensor(vertices)
    outputs = []
    for _ in range(2):
        v = base.clone().requires_grad_()
        c, w, num = topo.compute_curve_adj_cos(v, True)
        loss = sum((a * b).sum() for a, b in zip(c, w))
        loss.backward()
        outputs.append((num, loss.detach(), v.grad))
    assert outputs[0][0] == outputs[1][0]
    for old, new in zip(outputs[0][1:], outputs[1][1:]):
        torch.testing.assert_close(old, new, atol=0, rtol=0)


def test_carried_assembly_layers_skip_unused_uv_proxy(monkeypatch):
    class Garment:
        def mesh_names(self):
            return ['guide', 'carried']

        def data(self, name):
            v, f = grid(9)
            return dict(V=v, F=f, UV=v[:, :2])

    monkeypatch.setattr(ffxiv, '_inputs', lambda spec: (Garment(), body(), body()))
    spec = dict(lobofit_layers=[dict(meshes=[m], focus='all', coarse_ratio=.25)
                               for m in ['guide', 'carried']])
    *_, ordinary, _, _ = ffxiv.prepare(spec)
    *_, assembled, _, _ = ffxiv.prepare(dict(spec, assembly=dict(guides=1)))
    assert len(ordinary[1].coarse_faces) < len(ordinary[1].faces)
    assert len(assembled[1].coarse_faces) == len(assembled[1].faces)
    for a, b in zip(ordinary, assembled):
        np.testing.assert_array_equal(a.vertices, b.vertices)
        np.testing.assert_array_equal(a.faces, b.faces)
    np.testing.assert_array_equal(ordinary[0].coarse_faces, assembled[0].coarse_faces)
    np.testing.assert_array_equal(ordinary[0].up.weights, assembled[0].up.weights)


def test_adaptive_optimizer_preserves_every_collision_phase(monkeypatch):
    from types import SimpleNamespace
    from lobofit.reference import optimize

    class StaticDeformer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.p=torch.nn.Parameter(torch.zeros((3,3)))
        def forward(self,**kw):return self.p
        def bend_metric(self,*args):return self.p.sum()*0
        laplacian_metric=curve_metric=bend_metric
        def reg_k(self):return self.p.sum()*0
        reg_w=reg_k
        def get_new_abk(self):return self.p
        def get_new_w(self,**kw):return self.p

    class Avatar:
        LBS_weight=np.ones((3,1))
        def __init__(self):self.refreshes=0
        def bone_related_search_nearest_body_verts(self,**kwargs):
            return np.arange(3,dtype=np.int32),torch.zeros((3,3)),torch.zeros((3,3)),np.empty((0,3)),torch.ones(3)
        def compute_verts_sign_distance(self,points):return np.zeros(len(points))
        def query_pontential_collision(self,positions):
            self.refreshes+=1
            return None,torch.zeros_like(positions),torch.zeros_like(positions),torch.ones(len(positions))
        def query_nn(self,positions):return torch.zeros_like(positions),torch.zeros_like(positions)

    class Metrics:
        def __init__(self,**kwargs):pass
        def compute_curve_adj_cos(self,**kwargs):return [],[],0
        def compute_dihedral_angle(self,**kwargs):return torch.empty(0),torch.empty(0)
        def compute_norm_laplacian_delta(self,**kwargs):return torch.zeros((3,3))
    monkeypatch.setattr(optimize,'GarmentMesh',Metrics)
    model=StaticDeformer();optimizer=torch.optim.SGD(model.parameters(),lr=.005)
    source=Avatar();target=Avatar();stats={};v=torch.zeros((3,3));focus=torch.arange(3)
    result=optimize.optimize_garment_deformer(model,optimizer,torch.ones((3,1)),v,v,
        SimpleNamespace(faces=torch.tensor([[0,1,2]])),None,focus,source,target,
        iterations=4000,iter_update_hits=2000,update_factor=2,adaptive=True,statistics=stats)
    assert target.refreshes==2
    assert stats['executed']==2250 and stats['maximum']==4000
    assert [(p['start'],p['end'],p['executed']) for p in stats['phases']]==[(0,2000,750),(2000,3000,750),(3000,4000,750)]
    torch.testing.assert_close(result[0],v,atol=0,rtol=0)


def test_fused_cpu_projection_is_exact_and_reference_override_works(monkeypatch):
    from lobofit.reference import cpu_projection
    from lobofit.reference.bone_projection import Inverse_Relative_Projection
    assert cpu_projection._exact_local_probe()
    generator=torch.Generator().manual_seed(123)
    n,k=3193,24
    p=torch.randn(n,k,3,generator=generator)
    w=torch.randn(n,k,generator=generator)
    j,x,y,z=[torch.randn(k,3,generator=generator) for _ in range(4)]
    s=torch.rand(k,1,generator=generator)
    upstream=torch.randn(n,3,generator=generator)
    values=[]
    for mode in ('reference','fused'):
        monkeypatch.setenv('RAVAFIT_CPU_PROJECTION',mode)
        coords=p.clone().requires_grad_();weights=w.clone().requires_grad_()
        out=cpu_projection.fixed_frame_projection(coords,j,s,x,y,z,weights)
        dp,dw=torch.autograd.grad(out,(coords,weights),upstream)
        values.append((out.detach(),dp,dw))
    assert cpu_projection._available is True
    for a,b in zip(*values):torch.testing.assert_close(a,b,atol=0,rtol=0)


def test_disjoint_cpu_curve_batch_preserves_exact_features_gradients_and_solve(monkeypatch):
    from lobofit.reference.mesh_Geo import MeshTopology
    from lobofit.reference.Loss_def import compute_chain_feats_loss
    from lobofit.solve import solve

    v,f=tube(.14)
    topo=MeshTopology(len(v),f)
    topo.to_tensor('cpu')
    reference=torch.tensor(v).float()
    gt,w,n=topo.compute_curve_adj_cos(reference,True)
    assert n==2
    generator=torch.Generator().manual_seed(91)
    probe=reference+.01*torch.randn(reference.shape,generator=generator)
    outcomes=[]
    for mode in ('reference','fused'):
        monkeypatch.setenv('RAVAFIT_CPU_CURVE',mode)
        x=probe.clone().requires_grad_()
        cs,_,count=topo.compute_curve_adj_cos(x,False)
        loss=compute_chain_feats_loss(cs,gt,count,w)
        grad=torch.autograd.grad(loss,x)[0]
        outcomes.append((loss.detach(),grad))
    assert topo._curve_probe_passed is True
    assert all(torch.equal(a,b) for a,b in zip(*outcomes))
    result=[]
    for mode in ('reference','fused'):
        monkeypatch.setenv('RAVAFIT_CPU_CURVE',mode)
        fit=solve(build_layer(v,f,'all',1),body(),body(),steps=40,collision_updates=2)
        result.append(fit)
    for key in ('initial','coarse','lifted','raw','fitted','blending'):
        assert torch.equal(getattr(result[0],key),getattr(result[1],key))
    assert result[0].optimization==result[1].optimization


def test_overlapping_curve_groups_use_reference_order(monkeypatch):
    from lobofit.reference.mesh_Geo import MeshTopology
    v,f=tube(.14)
    topo=MeshTopology(len(v),f)
    topo.to_tensor('cpu')
    topo.curve_cycle_links=(2,[np.array([[0,1],[1,2],[2,0]]),np.array([[2,3],[3,4],[4,2]])])
    topo.compute_curve_adj_cos(torch.tensor(v).float(),False)
    assert topo._curve_probe_passed is False


def test_fused_cpu_frame_backward_matches_reference_for_realistic_shapes(monkeypatch):
    from lobofit.reference import cpu_projection
    for n in (257,1060,3080,7185,16000):
        assert cpu_projection._backward_probe(n,24)
    monkeypatch.setenv('RAVAFIT_CPU_BACKWARD','reference')
    assert not cpu_projection._backward_is_exact(257,24)
def test_fused_forward_projection_reduction_is_exact(monkeypatch):
    from lobofit.reference import cpu_projection
    # Known exact CPU row sums can be fused without changing projected points.
    generator=torch.Generator().manual_seed(33)
    for n in (257, 2859, 7185):
        p=torch.randn(n,24,3,generator=generator);w=torch.randn(n,24,generator=generator)
        j,x,y,z=[torch.randn(24,3,generator=generator) for _ in range(4)]
        scale=torch.rand(24,1,generator=generator)
        outcomes=[]
        for mode in ('reference','fused'):
            monkeypatch.setenv('RAVAFIT_CPU_FORWARD',mode)
            a=p.clone().requires_grad_();b=w.clone().requires_grad_()
            out=cpu_projection.fixed_frame_projection(a,j,scale,x,y,z,b)
            outcomes.append((out,*torch.autograd.grad(out.sum(),(a,b))))
        assert all(torch.equal(a,b) for a,b in zip(*outcomes))
    monkeypatch.setenv('RAVAFIT_CPU_FORWARD','reference')
    assert not cpu_projection._forward_is_exact(257,24)


def test_chain_loss_exact_and_reference_override(monkeypatch):
    from lobofit.reference.Loss_def import compute_chain_feats_loss
    gen=torch.Generator().manual_seed(25)
    feats=[torch.randn(i,generator=gen) for i in (23,18,7,110)]
    targets=[torch.randn(f.shape,generator=gen) for f in feats]
    weights=[torch.rand(f.shape,generator=gen) for f in feats]
    results=[]
    for mode in ('reference','fast'):
        monkeypatch.setenv('RAVAFIT_CPU_CHAIN_LOSS',mode)
        f=[v.clone().requires_grad_() for v in feats]
        loss=compute_chain_feats_loss(f,targets,len(f),weights)
        grads=torch.autograd.grad(loss,f)
        results.append((loss,*grads))
    assert all(torch.equal(a,b)for a,b in zip(*results))


def test_fused_deformer_regularization_matches_reference(monkeypatch):
    from lobofit.reference.cpu_deformer import _reference,try_deformer_regularized
    gen=torch.Generator().manual_seed(281)
    n,k=257,24
    def rand(*shape):return torch.randn(*shape,generator=gen)
    d=rand(n,k,3)
    dw=rand(n,k)
    source=rand(n,k,3)
    ini=rand(n,k)
    j,x,y,z=[rand(k,3)for _ in range(4)]
    s=rand(k,1)
    args=(source,ini,j,s,x,y,z,.1)
    seed=(rand(n,3),rand(1).squeeze(),rand(1).squeeze())
    values=[]
    for mode in ('reference','fast'):
        monkeypatch.setenv('RAVAFIT_CPU_DEFORMER',mode)
        p=d.clone().requires_grad_();w=dw.clone().requires_grad_()
        got=try_deformer_regularized(p,w,*args)
        if mode=='reference':
            assert got is None
        if got is None:
            got=_reference(p,w,*args)
        values.append((*got,*torch.autograd.grad(got,(p,w),seed)))
    assert all(torch.equal(a,b)for a,b in zip(*values))


def test_dense_inplace_deformer_exact_and_falls_back_to_existing_fusion(monkeypatch):
    from lobofit.reference import cpu_deformer as mod
    monkeypatch.delenv('RAVAFIT_CPU_DEFORMER',raising=False)
    monkeypatch.delenv('RAVAFIT_CPU_DEFORMER_INPLACE',raising=False)
    gen=torch.Generator().manual_seed(932)
    n,k=2859,24
    key=(n,k,torch.get_num_threads())
    def rand(*shape):return torch.randn(*shape,generator=gen)
    base=rand(n,k,3);weights=rand(n,k)
    source=rand(n,k,3);ini=rand(n,k)
    j,x,y,z=[rand(k,3)for _ in range(4)]
    s=rand(k,1)
    args=(source,ini,j,s,x,y,z,.1)
    seed=(rand(n,3),rand(1).squeeze(),rand(1).squeeze())
    def evaluate(fn):
        p=base.clone().requires_grad_();w=weights.clone().requires_grad_()
        result=fn(p,w,*args)
        assert result is not None
        grad=torch.autograd.grad(result,(p,w),seed)
        # Storage reuse must not mutate saved source or parameter inputs.
        assert torch.equal(p,base) and torch.equal(w,weights)
        return (*result,*grad)
    try:
        mod._available.pop(key,None);mod._inplace_available.pop(key,None)
        reference=evaluate(mod._reference)
        got=evaluate(mod.try_deformer_regularized)
        assert all(torch.equal(a,b) for a,b in zip(reference,got))
        assert mod._available[key]
        # Simulate a platform where the dense in-place path is not exact.
        original_probe=mod._probe
        monkeypatch.setattr(mod,'_probe',lambda n,k: False if mod._inplace_available.get(key) else original_probe(n,k))
        mod._available.pop(key,None);mod._inplace_available.pop(key,None)
        fallback=evaluate(mod.try_deformer_regularized)
        assert mod._available[key] and not mod._inplace_available[key]
        assert all(torch.equal(a,b) for a,b in zip(reference,fallback))
    finally:
        mod._available.pop(key,None);mod._inplace_available.pop(key,None)


def test_cached_phase_collision_weights_preserve_exact_values_and_gradients():
    from lobofit.reference.Loss_def import compute_loss_collision, compute_feats_loss
    gen=torch.Generator().manual_seed(821)
    n=321
    base=torch.rand((n,3),generator=gen)
    normal=torch.nn.functional.normalize(torch.randn((n,3),generator=gen),dim=-1)
    source=torch.rand((n,3),generator=gen)
    target=torch.rand(n,generator=gen)
    weights=torch.rand(n,generator=gen)
    focus=torch.arange(0,n,3)
    normalizer=weights.sum().clamp_min(1e-12)
    fitness_weights=weights[focus]
    results=[]
    for cached in (False,True):
        v=source.clone().requires_grad_()
        collision,sdf=compute_loss_collision(base,normal,v,d_thre=.008,wei=weights,
                                             weight_sum=normalizer if cached else None)
        fit=compute_feats_loss(sdf[focus],target[focus],fitness_weights if cached else weights[focus])
        result=10*collision+100*fit
        grad=torch.autograd.grad(result,v)[0]
        results.append((result,grad))
    assert all(torch.equal(a,b) for a,b in zip(*results))


def test_parallel_projection_rows_exact_with_two_threads(monkeypatch):
    from lobofit.reference import cpu_projection as m
    from numba import get_num_threads
    if get_num_threads()!=2:
        pytest.skip("parallel row test requires NUMBA_NUM_THREADS=2")
    monkeypatch.setenv('NUMBA_NUM_THREADS','2')
    monkeypatch.delenv('RAVAFIT_CPU_PARALLEL_ROWS',raising=False)
    rng=np.random.default_rng(952)
    def rand(*shape):return rng.standard_normal(shape).astype(np.float32)
    n,k=2859,24
    p=rand(n,k,3);w=rand(n,k);g=rand(n,3)
    j=rand(k,3);scale=rand(k,1);x,y,z=[rand(k,3)for _ in range(3)]
    a,b=m._frame_project_serial(p,j,scale,x,y,z,w)
    c,d=m._frame_project(p,j,scale,x,y,z,w)
    assert np.array_equal(a,c) and np.array_equal(b,d)
    a,b=m._frame_backward_serial(g,w,c,scale,x,y,z)
    q,r=m._frame_backward(g,w,c,scale,x,y,z)
    assert np.array_equal(a,q) and np.array_equal(b,r)
    assert m.projection_stats()['parallel_row_calls']>0
    # Failed per-shape local probe must keep the serial fused kernel, not
    # alter the mathematical objective or fall back to slower unfused Torch.
    def invalid(p,j,s,x,y,z,w):
        pp,oo=m._frame_project_serial(p,j,s,x,y,z,w)
        oo=oo.copy();oo[0,0]+=1
        return pp,oo
    m._parallel_rows_available.clear()
    monkeypatch.setattr(m,'_frame_project_parallel',invalid)
    pp,oo=m._frame_project(p,j,scale,x,y,z,w)
    rp,ro=m._frame_project_serial(p,j,scale,x,y,z,w)
    assert np.array_equal(pp,rp) and np.array_equal(oo,ro)
    m._parallel_rows_available.clear()
