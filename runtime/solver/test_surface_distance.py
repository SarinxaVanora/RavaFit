import numpy as np
import pytest
import trimesh

from surface_distance import closest_surface


def test_long_triangle_outside_nearest_centroids_is_the_actual_contact():
    panel = np.array([[0., 0., 0.], [.2, 0., 0.], [0., .2, 0.]])
    patches = np.tile(panel * .01 + [0., 0., .006], (97, 1, 1))
    patches[:, :, 2] += np.arange(len(patches))[:, None] * 1e-5
    p = np.array([[.0004, .0005, -.0002]])
    triangles = np.vstack((patches, panel[None]))
    cp, _, signed, _, ids = closest_surface(p, triangles)
    np.testing.assert_array_equal(ids, [97])
    np.testing.assert_allclose(cp, [[.0004, .0005, 0.]])
    np.testing.assert_allclose(signed, [-.0002])
    triangles[-1] += [0., 0., .05]
    assert closest_surface(p, triangles)[4][0] == 0


def test_tree_matches_exhaustive_projection():
    rng = np.random.default_rng(342)
    triangles = rng.normal(size=(141, 3, 3)) * .07
    points = rng.normal(size=(116, 3)) * .08
    all_cp = trimesh.triangles.closest_point(
        np.tile(triangles, (len(points), 1, 1)), np.repeat(points, len(triangles), axis=0),
    ).reshape(len(points), len(triangles), 3)
    expected = np.linalg.norm(all_cp - points[:, None], axis=2).argmin(axis=1)
    cp, _, _, d, ids = closest_surface(points, triangles)
    np.testing.assert_array_equal(ids, expected)
    np.testing.assert_allclose(cp, all_cp[np.arange(len(points)), expected], atol=1e-12)
    np.testing.assert_allclose(d, np.linalg.norm(cp - points, axis=1))


def test_excludes_collapsed_faces_without_renumbering_and_handles_tiny_detail():
    triangles = np.array([np.zeros((3, 3)), [[0., 0., 0.], [.0001, 0., 0.], [0., .0001, 0.]]])
    cp, _, _, _, ids = closest_surface([[.00002, .00003, .001]], triangles)
    np.testing.assert_array_equal(ids, [1])
    np.testing.assert_allclose(cp, [[.00002, .00003, 0.]])
    with pytest.raises(ValueError, match="usable"):
        closest_surface(cp, triangles[:1])
    with pytest.raises(ValueError, match="finite"):
        closest_surface(cp * np.nan, triangles)


def test_transverse_contacts_ignore_coplanar_faces_and_touches():
    from surface_distance import crossings
    tri = np.array([[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]])
    wall = np.array([[[.2, .3, -.1], [.2, .3, .1], [.2, 1., .1]]])
    np.testing.assert_array_equal(crossings(np.vstack((tri + 1, tri)), wall), [[1, 0]])
    assert not len(crossings(tri, tri))
    assert not len(crossings(wall + [0, 0, .1], tri))


def test_refitted_tree_is_exact_after_pose_and_triangle_reordering():
    from surface_distance import _index, _query, crossed_faces, crossings
    rng = np.random.default_rng(498)
    points = rng.normal(size=(88, 3))
    a = rng.normal(size=(50, 3, 3))
    base = rng.normal(size=(257, 3, 3))
    for triangles in (base, base + rng.normal(size=base.shape) * .002,
                      base[::-1], base * 4., base + 10, base):
        p, n, s, d, ids = closest_surface(points, triangles)
        original = _index(triangles.tobytes())
        expected, faces = _query(points, *original)
        np.testing.assert_array_equal(p, expected)
        np.testing.assert_array_equal(ids, faces)
        np.testing.assert_array_equal(n, original[1][faces])
        np.testing.assert_array_equal(s, np.einsum("ij,ij->i", points - expected, original[1][faces]))
        np.testing.assert_array_equal(d, np.linalg.norm(points - expected, axis=1))
        np.testing.assert_array_equal(crossed_faces(a, triangles),
                                      np.unique(crossings(a, triangles)[:, 0]))


def test_refit_bounds_cover_every_triangle_and_bound_cache_memory():
    from surface_distance import (_refit_index, _refit_templates, _refit_values,
                                  _REFIT_TEMPLATE_BYTES, _REFIT_VALUE_BYTES)
    rng = np.random.default_rng(67)
    for count in (8, 33, 81, 127, 257, 503, 101, 95, 283):
        base = rng.normal(size=(count, 3, 3))
        for t in (base, base + .015, base * 1.1):
            tri, _, nodes, bounds, indices, _ = _refit_index(t.tobytes())
            for i, (left, right, start, stop) in enumerate(nodes):
                if left < 0:
                    leaf = tri[indices[start:stop]]
                    np.testing.assert_array_equal(bounds[i, 0], leaf.min((0, 1)))
                    np.testing.assert_array_equal(bounds[i, 1], leaf.max((0, 1)))
                else:
                    np.testing.assert_array_equal(bounds[i, 0], np.minimum(bounds[left, 0], bounds[right, 0]))
                    np.testing.assert_array_equal(bounds[i, 1], np.maximum(bounds[left, 1], bounds[right, 1]))
        assert len(_refit_values) <= 6 and sum(row[1] for row in _refit_values.values()) <= _REFIT_VALUE_BYTES
        assert len(_refit_templates) <= 8 and sum(row[1] for row in _refit_templates.values()) <= _REFIT_TEMPLATE_BYTES


def test_accelerated_ordered_pairs_match_reference():
    from surface_distance import _index, _intersections_reference, crossings
    rng=np.random.default_rng(257)
    for i in range(48):
        a=rng.normal(size=(32,3,3));b=rng.normal(size=(37,3,3))
        if i%4==0:b[:10]=a[:10]+rng.normal(size=(10,3,3))*1e-9
        if i%4==1:b[:8,2]=b[:8,1]
        na=_index(a.tobytes())[1]
        for first in (False,True):
            expected=np.asarray(_intersections_reference(a,na,*_index(b.tobytes()),first),dtype=np.int64).reshape(-1,2)
            np.testing.assert_array_equal(crossings(a,b,first=first),expected)

def test_parallel_surface_queries_are_exact():
    import numpy as np
    from surface_distance import _query,_query_parallel,_crossed_faces,_crossed_faces_parallel,_refit_index
    rng=np.random.default_rng(772);a=rng.normal(size=(300,3,3));b=rng.normal(size=(180,3,3));points=rng.normal(size=(1300,3));ind=_refit_index(b.astype(np.float64).tobytes());u=_query(points,*ind);v=_query_parallel(points,*ind)
    for x,y in zip(u,v):np.testing.assert_array_equal(x,y)
    normal=np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0]);normal/=np.linalg.norm(normal,axis=1)[:,None];args=(a,normal,*ind,b.min(1)-1e-9,b.max(1)+1e-9)
    np.testing.assert_array_equal(_crossed_faces(*args),_crossed_faces_parallel(*args))


def test_bounded_surface_keeps_every_near_witness_bit_identical():
    from surface_distance import closest_surface
    rng=np.random.default_rng(190)
    tri=rng.normal(size=(80,3,3))
    points=np.vstack([rng.normal(size=(1600,3)),rng.normal(size=(300,3))+12])
    full=closest_surface(points,tri)
    for radius in (.004,.008,.05,.25):
        bounded=closest_surface(points,tri,max_distance=radius)
        near=full[3]<radius
        assert np.array_equal(bounded[3]<radius,near)
        for a,b in zip(full,bounded): assert np.array_equal(a[near],b[near])


def test_refit_unordered_crossings_preserve_all_face_pair_identities():
    from surface_distance import crossings
    rng=np.random.default_rng(737)
    a=rng.normal(size=(90,3,3));b=rng.normal(size=(80,3,3))
    for step in range(6):
        x=a+step*.013*rng.normal(size=a.shape)
        y=b+step*.011*rng.normal(size=b.shape)
        ordered=crossings(x,y)
        unordered=crossings(x,y,stable_order=False)
        assert set(map(tuple,ordered))==set(map(tuple,unordered))
