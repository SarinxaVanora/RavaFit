import numpy as np
from lobofit.native_contact_field import propose_native_skin_field

def plane(z):
    v=np.array([[-.05,-.05,z],[.05,-.05,z],[.05,.05,z],[-.05,.05,z]],dtype=np.float32)
    return v[np.array([[0,1,2],[0,2,3]])]

def fabric(z):
    v=np.array([[-.015,-.015,z],[.015,-.015,z],[.015,.015,z],[-.015,.015,z]],dtype=np.float32)
    return {'V':v,'Q':v.copy(),'F':np.array([[0,1,2],[0,2,3]])}

def test_native_contact_rest_clear_noop():
    d=fabric(.002);key=('model','mesh')
    out,rep=propose_native_skin_field({key:d},{'model':plane(0)},{'model':plane(0)},spacing=.015,iterations=2)
    np.testing.assert_array_equal(out[key],d['Q'])
    assert rep['initial']==rep['selected']==0

def test_native_contact_submerged_source_exterior_patch():
    d=fabric(.002);key=('model','mesh');original=d['Q'].copy()
    out,rep=propose_native_skin_field({key:d},{'model':plane(0)},{'model':plane(.003)},spacing=.015,iterations=3)
    assert rep['initial_inward']>rep['selected_inward']
    assert np.all(out[key][:,2]>=.002)
    np.testing.assert_array_equal(d['Q'],original)

def test_native_contact_preserves_explicitly_locked_shell():
    d=fabric(.002);key=('model','mesh')
    out,rep=propose_native_skin_field({key:d},{'model':plane(0)},{'model':plane(0)},locked=[key],lock_surface=d['V'][d['F']],spacing=.015)
    np.testing.assert_array_equal(out[key],d['Q'])

def test_locked_submerged_patch_preserves_geometry_and_reports_remaining_contact():
    d=fabric(.002);key=('model','mesh')
    out,rep=propose_native_skin_field({key:d},{'model':plane(0)},{'model':plane(.003)},locked=[key],lock_surface=d['V'][d['F']],spacing=.015)
    np.testing.assert_array_equal(out[key],d['Q'])
    assert rep['initial_inward']==rep['selected_inward']==4

def test_native_hidden_source_closure_can_preserve_inside_relationship():
    d=fabric(-.001);key=('model','mesh')
    out,rep=propose_native_skin_field({key:d},{'model':plane(0)},{'model':plane(-.002)},spacing=.015,iterations=3,preserve_source_interior=True)
    assert rep['initial_hidden_exposed']>rep['selected_hidden_exposed']
    assert np.all(out[key][:,2]<=-.001)
    np.testing.assert_array_equal(d['Q'],fabric(-.001)['Q'])
