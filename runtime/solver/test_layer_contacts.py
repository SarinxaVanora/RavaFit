from types import SimpleNamespace

import numpy as np

from layer_contacts import _recover_sparse_contact
from surface_distance import crossings


def _case(dense=False, rigid=False):
    # Parallel cloth grids with an old seam contact and a new local fold.
    y, x = np.indices((12, 12))
    i = (y[:-1, :-1] * 12 + x[:-1, :-1]).ravel()
    f = np.vstack([np.stack([i, i+1, i+12], 1), np.stack([i+12, i+1, i+13], 1)])
    inner = np.column_stack([x.ravel(), y.ravel(), np.ones(x.size)]) * .002
    outer = inner + [0., 0., .003]
    old = np.array([[0, 0]]) if not dense else np.arange(40).reshape(-1, 2)
    candidate = outer.copy()
    candidate[65, 2] = .0018
    positions = dict(a=candidate.copy(), b=inner.copy())
    data = dict(a={"V": outer}, b={"V": inner})
    body = np.array([[[-1., -1., 0.], [2., -1., 0.], [-1., 2., 0.]]])
    members = dict(a=[SimpleNamespace(structural_classification="rigid_detail" if rigid else "shell",
                                      vertex_ids=np.arange(len(outer)))], b=[])
    pairs = crossings(candidate[f], inner[f])
    assert len(pairs) > 1
    fixed = _recover_sparse_contact("a", "b", old, pairs, data, positions, dict(a=f, b=f),
                                    members, body, body, lambda v, lift, n: lift[:, None]*n)
    assert np.array_equal(positions["b"], inner)
    if fixed:
        assert not len(crossings(positions["a"][f], inner[f]))
    else:
        assert np.array_equal(positions["a"], candidate)
    return fixed


def test_sparse_original_contact_does_not_hide_a_new_crossing():
    assert _case() == "a"


def test_interlocked_or_rigid_details_are_unchanged():
    assert _case(dense=True) is None
    assert _case(rigid=True) is None
