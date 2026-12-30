import numpy as np
from lobofit.body_alias import transfer
from lobofit.motion_skin import posed

def blend_pose(v,w,probes):
    assert len(probes)==1
    return posed(v,w,*probes[0][1:])


NAMES = ['root', 'body_parent', 'body_leaf', 'cloth_control']
V = np.array([[0.,0.,0.], [.01,0.,0.], [0.,.01,0.]])
F = np.array([[0,1,2]])
W = np.tile([0.,.2,.6,.2],(3,1))


class Rig:
    def __init__(self, *, offset=0., leaf_children=False, weights=W):
        self.js = {'skins':[{'joints':[0,1,2,3],'inverseBindMatrices':0}],
                   'nodes':[{'name':'root','children':[1,3]},
                            {'name':'body_parent','children':[2]},
                            {'name':'body_leaf'},
                            {'name':'cloth_control'}]}
        if leaf_children:
            self.js['nodes'][2]['children'] = [3]
            self.js['nodes'][0]['children'] = [1]
        m = np.eye(4)[None].repeat(4,axis=0)
        m[2,0,3] = offset
        self.m = np.linalg.inv(m).transpose(0,2,1)
        self.weights = weights
    def accessor(self, _):
        return self.m.reshape(-1,16)
    def data(self, _):
        return {'V':V, 'F':F, 'W':self.weights, 'joint_names':NAMES}
    def mesh_names(self):
        return ['garment']


def apply(source=None,target=None,sw=None,tw=None,ext=()):
    s=source or Rig()
    t=target or Rig()
    sw=np.tile([0.,0.,1.,0.],(3,1)) if sw is None else sw
    tw=np.tile([0.,1.,0.,0.],(3,1)) if tw is None else tw
    return transfer(s,{'garment':V+.001},
                    {'garment':{'weights':W.copy(),'joint_names':NAMES}},
                    t,(V,F,sw),(V,F,tw),ext)


def test_body_leaf_alias_preserves_mass_cloth_and_parent_motion():
    q,r=apply()
    w=q['garment']
    assert np.allclose(w,np.tile([0.,.8,0.,.2],(3,1)))
    assert r['garment']['changed_vertices']==3
    assert np.all(w[:,3]==W[:,3])
    assert np.allclose(w.sum(1),W.sum(1))
    assert np.all((w>0).sum(1)<=(W>0).sum(1))
    parent=('parent',np.zeros(3),[1,2],np.diag([.9,1.2,1.]),np.array([.03,0,0]))
    assert np.allclose(blend_pose(V,W,[parent]),blend_pose(V,w,[parent]))
    child=('leaf',np.zeros(3),[2],np.eye(3),np.array([.03,0,0]))
    assert np.allclose(blend_pose(V,w,[child]),V)
    assert not np.allclose(blend_pose(V,W,[child]),V)


def test_no_alias_if_target_uses_child():
    assert apply(tw=np.tile([0.,.5,.5,0.],(3,1)))==({},{})


def test_no_alias_if_child_not_source_body_control():
    assert apply(sw=np.tile([0.,1.,0.,0.],(3,1)))==({},{})


def test_no_alias_if_binds_differ_or_child_not_leaf():
    assert apply(source=Rig(offset=.001))==({},{})
    assert apply(target=Rig(offset=.001))==({},{})
    assert apply(target=Rig(leaf_children=True))==({},{})


def test_no_alias_without_local_body_witness():
    s=Rig(); s.data=lambda _: {'V':V+1,'F':F,'W':W,'joint_names':NAMES}
    assert apply(source=s)==({},{})


def test_no_alias_if_other_selected_body_region_uses_child():
    assert transfer(Rig(),{'garment':V+.001},
                    {'garment':{'weights':W.copy(),'joint_names':NAMES}},
                    Rig(),(V,F,np.tile([0.,0.,1.,0.],(3,1))),
                    (V,F,np.tile([0.,1.,0.,0.],(3,1))),
                    target_body_joint_names=['body_leaf'])==({},{})


def test_no_alias_across_external_authored_seam():
    external=Rig()
    external.data=lambda _: {'V':V, 'F':F[:,::-1], 'W':W, 'joint_names':NAMES}
    assert apply(ext=[external])==({},{})
