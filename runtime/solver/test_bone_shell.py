import numpy as np
import pytest
from bone_shell import _first_hits, topology


def test_first_hit_ignores_far_surface_and_wrong_winding():
    base = np.array([[1., -1., -1.], [1., 1., -1.], [1., 0., 1.]])
    tri = np.stack([base * 3., base[::-1] * .2, base])
    values = _first_hits(np.zeros((2, 3)), np.array([[1., 0., 0.], [0., 1., 0.]]), tri)
    assert values[0] == pytest.approx(1.)
    assert np.isinf(values[1])


def test_tube_requires_two_connected_rims():
    i = np.arange(8)
    j = (i + 1) % 8
    faces = np.vstack([np.stack([i, j, i+8], 1), np.stack([i+8, j, j+8], 1)])
    _, _, loops = topology(16, faces)
    assert sorted(map(len, loops)) == [8, 8]
    for invalid in (faces[:-2], np.vstack([faces, faces[:1]])):
        with pytest.raises(ValueError):
            topology(16, invalid)
    with pytest.raises(ValueError):
        topology(32, np.vstack([faces, faces+16]))
