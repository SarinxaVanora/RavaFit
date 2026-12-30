import numpy as np
from lobofit.native_motion_envelope import _effective,propose,guard_rest


def test_position_linearization_respects_native_blended_joint_rotation():
    W=np.array([[.25,.75],[1.,0.]])
    R=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    probe=('j',np.zeros(3),[1],R,np.zeros(3))
    expected=np.stack([.25*np.eye(3)+.75*R,np.eye(3)])
    np.testing.assert_allclose(_effective(W,probe),expected)
    matrices=np.repeat(np.eye(4)[None],2,axis=0);matrices[1,:3,:3]=R
    np.testing.assert_allclose(_effective(W,('compound',matrices)),expected)


def test_bounded_motion_envelope_preserves_original_geometry_and_weights():
    source=np.array([[0.,0.,.0005],[.025,0.,.0005],[0.,.025,.0005]],np.float32)
    before=source.copy();before[0,2]=-.0002
    skin=np.array([[-.01,-.01,0],[.05,-.01,0],[-.01,.05,0]],np.float32)
    f=np.array([[0,1,2]]);W=np.ones((3,1));k=('m','mesh')
    d={k:dict(V=source.copy(),Q=before.copy(),F=f,WT=W.copy(),WS=W.copy(),joint_names=['j'])}
    native={'m':(skin,f,W)}
    a=('compound',np.eye(4)[None])
    witness=[(0,0,1,np.array([.8,.1,.1]),np.array([.7,.15,.15]),np.array([0.,0.,1.]),.0007)]
    q,r=propose(d,{k:W},native,native,['j'],[(a,a)],[k],np.array([0,1]),witness,max_mm=.5)
    assert k in q and 0<r['max_mm']<=.5001
    assert guard_rest(d,q,['j'])
    np.testing.assert_array_equal(d[k]['Q'],before)
    np.testing.assert_array_equal(d[k]['V'],source)
    np.testing.assert_array_equal(d[k]['WT'],W)
