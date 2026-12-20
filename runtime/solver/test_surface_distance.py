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
