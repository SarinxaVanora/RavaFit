import numpy as np
from lobofit.native_visible_weight_refine import project_simplex_fixed,native_displacements
from lobofit.motion_skin import posed_native
from lobofit.native_motion_visibility import visible_depth_witnesses,_view

def test_fixed_simplex_preserves_non_anatomical_native_mass():
    base=np.array([[.2,.3,.5,0.],[.4,.6,0.,0.]])
    fixed=np.array([[True,False,False,True],[True,True,True,True]])
    x=project_simplex_fixed(np.array([[.1,.8,-.1,.7],[.9,.1,0.,0.]]),base,fixed)
    assert np.array_equal(x[fixed],base[fixed]);np.testing.assert_allclose(x.sum(1),1.)
    assert np.all(x>=0)

def test_native_linear_displacement_matches_real_pose():
    v=np.array([[.1,.2,.3],[.2,.1,.3]]);w=np.array([[.4,.6],[.2,.8]]);ids=np.tile(np.arange(2),(2,1));p=('native',np.zeros(3),[1],np.diag([1.05,1.,1.]),np.array([.02,0.,0.]))
    move=np.einsum('vj,vjk->vk',w,native_displacements(v,ids,p))
    np.testing.assert_allclose(v+move,posed_native(v,w,p))
    mat=np.repeat(np.eye(4)[None],2,axis=0);mat[1,:3,3]=[.03,0.,0.];p=('compound',mat)
    move=np.einsum('vj,vjk->vk',w,native_displacements(v,ids,p));np.testing.assert_allclose(v+move,posed_native(v,w,p))

def test_visible_depth_witness_has_correct_tangent_plane_direction():
    t=np.array([[[-.1,0.,0.],[.1,0.,0.],[0.,.2,0.]],[[-.1,0.,.001],[.1,0.,.001],[0.,.2,.001]]]);ids,xy,d=_view(t,0.,64)
    py,px=np.where(ids==1);assert len(px)
    witnesses=visible_depth_witnesses(np.zeros(len(px),int),np.ones(len(px),int),py,px,xy,t,d)
    assert len(witnesses)==3
    for face,other,ba,bb,n,need in witnesses:
        assert face==0 and other==1 and .001<need<.0012
        assert np.dot(n,d)>.99

def test_independent_source_limb_contacts_are_not_co_skinned():
    from lobofit.native_visible_weight_refine import independent_source_regions
    v=np.array([[0.,0.,0.],[.001,0.,0.],[0.,.001,0.]])
    a={'V':v,'WS':np.tile([1.,0.],(3,1))};b={'V':v+[.12,0.,0.],'WS':np.tile([0.,1.],(3,1))};f=np.arange(3)
    assert independent_source_regions(a,b,f,f)
    assert not independent_source_regions(a,dict(b,V=v+[.004,0.,0.]),f,f)
    assert not independent_source_regions(a,dict(b,WS=a['WS']),f,f)
