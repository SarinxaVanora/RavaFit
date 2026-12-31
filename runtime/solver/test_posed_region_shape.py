import numpy as np
from types import SimpleNamespace
from lobofit.posed_region_shape import transport


def test_pose_transport_preserves_unrelated_geometry_and_exact_join():
    # Two reversed shared source edges at the ankle, separate chart vertices.
    foot=('foot','shell');leg=('leg','cloth');far=('upper','cloth')
    domains={
        foot:{"V":np.array([[.1,.15,0],[.2,.15,0],[.1,0,.05]],float),"F":np.array([[0,1,2]])},
        leg:{"V":np.array([[.2,.15,0],[.1,.15,0],[.1,.25,0]],float),"F":np.array([[0,1,2]])},
        far:{"V":np.array([[.1,1.,0],[.2,1.,0],[.1,1.2,.05]],float),"F":np.array([[0,1,2]])}}
    placed={k:(d['V']*.5).astype('f4') for k,d in domains.items()}
    pose=SimpleNamespace(ankle_y=.15,target_frames={1:(np.array([.15,.15,0]),np.array([.08,.075,0]),np.array([.7,.5,.6]))})
    q,report=transport(domains,placed,pose,{'foot'})
    assert report['boundary_groups']==2 and report['changed_vertices']==1
    assert np.array_equal(q[leg],placed[leg])
    assert np.array_equal(q[far],placed[far])
    np.testing.assert_array_equal(q[foot][:2],placed[leg][[1,0]])
    assert not np.array_equal(q[foot][2],placed[foot][2])
