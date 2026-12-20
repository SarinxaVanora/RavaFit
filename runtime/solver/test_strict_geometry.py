from types import SimpleNamespace
import numpy as np
import strict_fit_authority
from test_strict_fit_authority import _PlaneSource, _grid

def test_reversed_macro_normal_does_not_push_clear_cloth_into_body():
    from surface_distance import closest_surface
    plane, faces = _grid(n=7, spacing=.012)
    cloth = plane + [0.,0.,.009]
    source = _PlaneSource(cloth, faces)
    cache = {"_ravafit_strict_source_surface_V":plane, "_ravafit_strict_source_surface_F":faces,
             "_ravafit_strict_target_surface_V":plane, "_ravafit_strict_target_surface_F":faces[:, ::-1],
             "_ravafit_target_collision_triangles":plane[faces]}
    prod = SimpleNamespace(_nearest_surface_reference_chunked=lambda p,t,k: closest_surface(p,t))
    solved, report = strict_fit_authority.enforce_source_standoff(prod,source,cache,{"cloth":cloth})
    np.testing.assert_array_equal(solved["cloth"],cloth)
    assert report["maximum_remaining_shortfall_mm"] == 0.


def test_final_layer_correction_lifts_outer_panel_only():
    import production_b14 as prod
    verts = np.array([[0.,0.,0.],[.01,0.,0.],[0.,.01,0.]])
    faces = np.array([[0,1,2]])
    def layer(name):
        member = SimpleNamespace(mesh_name=name,vertex_ids=(0,1,2))
        return SimpleNamespace(stable_id=name,faces=faces,members=[member])
    rel = {"inner":"lining","outer":"coat","inner_face_index":np.zeros(3,int),
           "inner_barycentric":np.eye(3),"source_gap":np.full(3,.002),"influence_m":.012}
    positions = {"lining":verts+[0.,0.,.004],"coat":verts+[0.,0.,.003]}
    cache = {"_strict_layer_constraints":([layer("lining"),layer("coat")],[rel])}
    check = strict_fit_authority._layer_clearance
    assert check(prod,cache,positions,verts[faces],repair=True)["violations"] == 3
    assert check(prod,cache,positions,verts[faces],repair=False)["violations"] == 0
    np.testing.assert_array_equal(positions["lining"],verts+[0.,0.,.004])
    assert np.all(positions["coat"][:,2] >= .0042)


def test_compact_hardware_remains_rigid_and_preserves_handedness():
    from garment_regularity import condition_components
    from surface_distance import closest_surface
    rest = np.array([[0.,0.,.003],[.001,0.,.003],[0.,.001,.003],[0.,0.,.004]])
    faces = np.array([[0,1,2],[0,2,3],[1,3,2],[0,3,1]])
    source = _PlaneSource(rest, faces)
    member = SimpleNamespace(mesh_name="ring", vertex_ids=range(4), structural_classification="rigid_detail")
    layer = SimpleNamespace(faces=faces, members=[member])
    fitted = rest.copy()
    fitted[0, 2] = -.0001
    plane = np.array([[[-1.,-1.,0.],[1.,-1.,0.],[0.,1.,0.]]])
    pos = {"ring":fitted}
    condition_components(source, pos, [layer], closest_surface, plane)
    from scipy.spatial.distance import pdist
    np.testing.assert_allclose(pdist(rest), pdist(pos["ring"]), atol=1.e-12)
    assert np.linalg.det(pos["ring"][1:] - pos["ring"][0]) > 0
    assert pos["ring"][:,2].min() >= .00045


def test_new_crossing_is_lifted_without_touching_authored_intersections():
    from layer_contacts import repair_crossings
    from surface_distance import crossings
    face = np.array([[0,1,2]])
    base = np.array([[0.,0.,.002],[.006,0.,.002],[0.,.006,.002]])
    crossed = base + [.001, .001, .0003]
    crossed[0, 2] -= .0006
    floor = np.array([[[-1.,-1.,0.],[1.,-1.,0.],[0.,1.,0.]]])
    data = {"outer":{"V":base + [0.,0.,.001], "F":face}, "inner":{"V":base,"F":face}}
    src = SimpleNamespace(data=data.get)
    layer = SimpleNamespace(members=[SimpleNamespace(mesh_name=n, vertex_ids=range(3),
                            face_ids=[0], structural_classification="shell") for n in data])
    positions = {"outer":crossed.copy(), "inner":base.copy()}
    r = repair_crossings(src, positions, [layer], floor, floor, strict_fit_authority._spread_lift)
    assert r["initial"] and not r["unresolved"]
    assert not len(crossings(positions["outer"][face], base[face]))
    np.testing.assert_array_equal(positions["inner"], base)
    data["outer"]["V"] = crossed
    positions["outer"] = crossed.copy()
    r = repair_crossings(src, positions, [layer], floor, floor, strict_fit_authority._spread_lift)
    assert not r["initial"]
    np.testing.assert_array_equal(positions["outer"], crossed)


def test_different_uv_layout_can_use_existing_same_topology_correspondence():
    import production_b14 as prod
    v, f = _grid()
    pair = [({}, {})]
    base = dict(X=v, Y=v+.01, source_surface_V=v, source_surface_F=f,
                target_surface_V=v+.01, target_surface_F=f)
    result = prod._adapter_layer_contract(pair, base, .9)
    assert result["_ravafit_strict_b14_contract"]
    assert "_ravafit_strict_b14_contract" not in base
    assert not prod._adapter_layer_contract(pair, dict(base,X=v[::-1]), .9)["_ravafit_strict_b14_contract"]
    assert not prod._adapter_layer_contract([({},{"_cross_sex_smallclothes_bridge":True})],base,.9)["_ravafit_strict_b14_contract"]


def test_panel_filter_preserves_translation_and_bounds_local_correction():
    from garment_regularity import _smooth_panel
    rest, _ = _grid(n=14)
    fitted = rest + [.03, -.012, .001]
    np.testing.assert_allclose(_smooth_panel(rest, fitted), fitted, atol=1e-13)
    fitted[45, 1] += .025
    smoothed = _smooth_panel(rest, fitted)
    shift = np.linalg.norm(fitted - smoothed, axis=1)
    assert 0 < shift[45] <= .006001
    assert shift.max() <= .006001


def test_small_metal_detail_inherits_carrier_frame_without_shrinking():
    from garment_regularity import _carrier_frames
    cloth, _ = _grid(n=21, spacing=.008)
    ring, _ = _grid(n=7, spacing=.003)
    ring[:, 2] += .003
    src = np.vstack((cloth, ring))
    fitted = src.copy()
    fitted[:len(cloth), :2] *= .8
    fitted[len(cloth):, :2] *= .08
    fitted += [.03, .01, .02]
    members = [SimpleNamespace(mesh_name="top", vertex_ids=range(len(cloth)), component_index=0,
                               structural_classification="open_shell"),
               SimpleNamespace(mesh_name="top", vertex_ids=range(len(cloth),len(src)), component_index=1,
                               structural_classification="rigid_detail")]
    source = SimpleNamespace(data=lambda _: {"V": src})
    frames = _carrier_frames(source, {"top":fitted}, [SimpleNamespace(members=members)])
    carried = frames["top",1]
    np.testing.assert_allclose(carried - carried.mean(0), ring - ring.mean(0), atol=1.e-12)
    assert abs(carried[:,2].mean() - .023) < 1e-9


def test_compact_fitting_gets_room_to_rotate_without_bending():
    from garment_regularity import condition_components
    from surface_distance import closest_surface
    rest, faces = _grid(n=10, spacing=.002)
    rest[:,2] += .00061
    source = _PlaneSource(rest, faces)
    member = SimpleNamespace(mesh_name="trim", component_index=0, vertex_ids=range(len(rest)),
                             structural_classification="shell")
    layer = SimpleNamespace(faces=faces, members=[member])
    fitted = rest.copy()
    fitted[:, 0] *= .65
    plane = np.array([[[-1.,-1.,0.],[1.,-1.,0.],[0.,1.,0.]]])
    positions = {"trim": fitted}
    condition_components(source, positions, [layer], closest_surface, plane)
    assert positions["trim"][:,2].min() >= .00095
    # Axis-aligned bounds change under rotation. Pair distances do not.
    from scipy.spatial.distance import pdist
    np.testing.assert_allclose(pdist(positions["trim"]), pdist(rest), atol=1.e-12)
