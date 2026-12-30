import numpy as np
from lobofit import native_motion_transfer as nmt

def test_existing_equal_joint_workflow_is_noop(monkeypatch):
    monkeypatch.setattr(nmt,'landmarks',lambda g:{'root':0,'body':1})
    def fail(*a,**k):raise AssertionError('existing workflow must stay unchanged')
    monkeypatch.setattr(nmt,'candidate',fail)
    result,report=nmt.transfer(object(),object(),{}, {},[],[],lambda n:4)
    assert result=={} and report['status']=='same_native_joint_set'

def test_distinct_rig_donor_uses_original_native_basis_and_retires_only_certified(monkeypatch):
    class G:
        def __init__(self,names):self.names=names
        def data(self,name):
            return dict(V=np.array([[0.,0.,.001],[.01,0,.001],[0,.01,.001]]),F=np.array([[0,1,2]]),
                        W=np.tile([.2,.8],(3,1)),joint_names=self.names)
    source=G(['root','retired']);target=G(['root','body'])
    monkeypatch.setattr(nmt,'landmarks',lambda g:dict.fromkeys(g.names))
    def skin(g,names,basis):
        d=g.data('skin');return d['V'],d['F'],d['W']
    monkeypatch.setattr(nmt,'surface',skin)
    def plan(src,dst,active,weighted):
        assert active=={'retired'} and 'retired'in weighted
        return {'retired':'body'}
    monkeypatch.setattr(nmt,'plan',plan)
    monkeypatch.setattr(nmt,'boundary_edges',lambda _:np.empty((0,2),int))
    monkeypatch.setattr(nmt,'cross_domain_edges',lambda _:[])
    def candidate(v,q,w,src,tgt,capacity):
        np.testing.assert_allclose(src[2],np.tile([.2,.8],(3,1)))
        np.testing.assert_allclose(w,np.tile([.2,.8],(3,1)))
        return w.copy()
    monkeypatch.setattr(nmt,'candidate',candidate)
    result,report=nmt.transfer(source,target,{'cloth':source.data('cloth')['V']},
        {'cloth':{'weights':np.tile([.2,.8],(3,1)),'joint_names':target.names}},['skin'],['skin'],lambda _:4)
    assert result=={} and report['status']=='no_supported_donor'
