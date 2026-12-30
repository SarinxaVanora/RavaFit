import numpy as np
from lobofit.shared_motion_donor import max_residual,quantized_row

def test_functional_body_motion_ignores_flat_weight_difference_if_same_probe_mass():
    v=np.array([[1.,0,0]]);a=np.array([[.4,.6]]);b=np.array([[.5,.5]])
    probe=('native',np.zeros(3),[0,1],np.diag([1.05,1.,1.]),np.zeros(3))
    np.testing.assert_array_equal(max_residual(v,a,b,[probe]),[0.])

def test_native_donor_preserves_exact_garment_only_weight_and_capacity():
    base=np.array([100,100,55,0])/255
    goal=np.array([.1,.2,.3,.4]);fixed=np.array([True,False,False,False])
    q=quantized_row(goal,fixed,base,3)
    assert q[0]==base[0]
    assert np.count_nonzero(q)<=3
    np.testing.assert_allclose(q.sum(),1.,atol=1e-12)
    np.testing.assert_allclose(q*255,np.round(q*255))

def test_source_regional_rollback_follows_both_neighbouring_layers():
    from lobofit.shared_motion_donor import attenuate_shared_regions
    v=np.array([[0.,0.,0.],[.1,0.,0.]])
    base=np.tile([1.,0.],(2,1));proposal=np.tile([100/255,155/255],(2,1))
    d={'outer':dict(V=v,WS=base),'inner':dict(V=v+np.array([0,0,.001]),WS=base)}
    fields={k:proposal.copy()for k in d}
    changed=attenuate_shared_regions(d,fields,{k:base for k in d},{'outer':{0},'inner':set()},lambda k:2)
    assert changed=={'outer','inner'}
    assert fields['outer'][0,1]<proposal[0,1] and fields['inner'][0,1]<proposal[0,1]
    np.testing.assert_array_equal(fields['outer'][1],proposal[1])
    np.testing.assert_array_equal(fields['inner'][1],proposal[1])

def test_reused_native_probe_descendant_mass_is_exact():
    rng=np.random.default_rng(21);v=rng.normal(size=(100,3));a=rng.random((100,7));b=rng.random((100,7))
    probes=[('p',rng.normal(size=3),[1,3,4],np.eye(3)*s,rng.normal(size=3))for s in (.9,1.,1.08)]
    probes+=[('q',np.zeros(3),[2,3],np.eye(3),np.array([.02,0.,0.]))]
    expected=np.zeros(len(v));diff=a-b
    for _,pivot,cols,R,offset in probes:
        m=np.abs(diff[:,cols].sum(1));d=np.linalg.norm((v-pivot)@R.T+pivot-v+offset,axis=1);expected=np.maximum(expected,m*d)
    np.testing.assert_array_equal(max_residual(v,a,b,probes),expected)

def test_combined_qualification_checks_local_and_shared_against_original_native_rows(monkeypatch):
    from lobofit import native_whole_body_follower as follower,native_motion_visibility as visibility,native_pose_validity as validity
    from lobofit.shared_motion_donor import qualify
    a=('m','a');b=('m','b');base=np.tile([1.,0.],(3,1));local=np.tile([.5,.5],(3,1));shared=np.tile([0.,1.],(3,1))
    domains={k:dict(WT=base.copy())for k in (a,b)};current={a:local,b:local}
    V=np.eye(3);F=np.array([[0,1,2]]);skin={'m':(V,F,base)};pose=[(None,None)]
    monkeypatch.setattr(follower,'propose',lambda *args:({a:shared},{'candidate_vertices':3}))
    monkeypatch.setattr(validity,'select',lambda *args,**kwargs:(pose,{'valid':1}))
    def verify(stage,proposed,*args,**kwargs):
        assert all(np.array_equal(d['WT'],base)for d in stage.values())
        np.testing.assert_array_equal(proposed[a],shared)
        np.testing.assert_array_equal(proposed[b],local)
        return {a:shared},{'status':'accepted'}
    monkeypatch.setattr(visibility,'guard',verify)
    q,report=qualify(domains,current,skin,skin,skin,skin,None,None,None,None,pose,lambda _:2,combined=True)
    assert report['status']=='accepted' and set(q)=={a}
    # Unaccepted local rows are not implicitly returned by the combined
    # qualification; the caller retains the exact original native baseline.
    np.testing.assert_array_equal(q.get(b,domains[b]['WT']),base)

