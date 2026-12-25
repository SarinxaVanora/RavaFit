import numpy as np
from surface_distance import crossings
from lobofit.outfit_layers import _source_order,_push_outer
from lobofit.stress_refit import blend_pose


def _grid(z):
    v=np.array([[x,y,z]for y in (-.01,0,.01)for x in (-.01,0,.01)],np.float32)
    f=[]
    for y in range(2):
        for x in range(2):
            i=y*3+x
            f.extend([(i,i+1,i+4),(i,i+4,i+3)])
    return {"V":v,"F":np.asarray(f,int),"W":np.ones((len(v),1))}


def test_source_order_proves_the_outer_shell_not_the_inner_shell():
    inner=_grid(0.)
    outer=_grid(.001)
    affected=np.arange(len(outer["F"]))
    assert _source_order(outer,inner,affected)==1.
    assert _source_order(inner,outer,affected)==0.


def test_bounded_layer_pressure_clears_a_source_separated_crossing():
    inner=_grid(0.)
    outer=_grid(.001)
    fitted=dict(outer,V=outer["V"].copy())
    fitted["V"][4,2]=-.0003
    assert len(crossings(fitted["V"][outer["F"]],inner["V"][inner["F"]]))>0
    q=_push_outer(outer,inner,fitted,inner,np.array([0],int),[],.001)
    assert not len(crossings(q[outer["F"]],inner["V"][inner["F"]]))
    assert np.array_equal(q[0],fitted["V"][0])
    assert np.max(np.linalg.norm(q-fitted["V"],axis=1))<.003


def test_combined_pose_transforms_each_influence_before_blending():
    v=np.array([[0.,0.,0.],[1.,0.,0.]])
    w=np.array([[.5,.5],[0.,1.]])
    translation=np.array([1.,0.,0.])
    R=np.diag([-1.,-1.,1.])
    prs=[("child",np.zeros(3),[1],np.eye(3),translation),
         ("parent",np.zeros(3),[0,1],R,np.zeros(3))]
    result=blend_pose(v,w,prs)
    np.testing.assert_allclose(result,[[-.5,0.,0.],[-2.,0.,0.]])
