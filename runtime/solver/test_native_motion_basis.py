import numpy as np
import pytest
from lobofit import motion_skin

def test_native_donor_merge_is_mass_preserving_and_does_not_modify_source():
    original=np.array([[.25,.5,.25,0.],[.6,.2,.2,0.]])
    old=original.copy()
    projected=motion_skin.native_donor_weights(original,['body','retired','cloth','unused'],['cloth','body','new'],{'retired':'body'})
    np.testing.assert_allclose(projected,[[.25,.75,0],[.2,.8,0]])
    np.testing.assert_array_equal(original,old)

def test_active_unmapped_control_fails_without_renormalizing():
    with pytest.raises(ValueError,match='Unmapped active'):
        motion_skin.native_donor_weights(np.array([[.6,.4]]),['common','source_only'],['common'])

def test_native_pairs_keep_independent_pivots_and_columns(monkeypatch):
    R=np.eye(3);offset=np.zeros(3)
    a=('shared',np.array([0.,2.,0.]),[1,3],R,offset)
    b=('shared',np.array([1.,5.,0.]),[2,4],R,offset)
    c=('source-only',np.zeros(3),[0],R,offset)
    d=('shared',np.array([4.,7.,0.]),[0],R,np.ones(3))
    monkeypatch.setattr(motion_skin,'pose_probes',lambda rig,names:[a,c,d] if rig=='source' else [b])
    [(source,target)]=motion_skin.native_pose_pairs('source',['a'],'target',['b'])
    assert source is a and target is b
    assert source[2]!=target[2]
    assert not np.array_equal(source[1],target[1])

def test_compound_native_pose_applies_actual_weighted_transforms():
    import numpy as np
    from lobofit.motion_skin import posed_native,posed
    v=np.array([[1.,0,0],[0,1,0]],np.float32);w=np.array([[.5,.5],[1,0]],np.float32)
    R=np.array([[0,-1,0],[1,0,0],[0,0,1]],float);pivot=np.array([0.,0.,0.]);mat=np.repeat(np.eye(4)[None],2,axis=0);mat[1,:3,:3]=R
    np.testing.assert_allclose(posed_native(v,w,('compound',mat)),posed(v,w,pivot,[1],R,np.zeros(3)),atol=1e-7)

def test_mass_identical_probe_skips_pose_geometry(monkeypatch):
    from lobofit import batch_motion
    v=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
    f=np.array([[0,1,2]])
    w=np.tile([.5,.5,0.],(3,1))
    candidate=np.tile([.3,.7,0.],(3,1))
    names=['a','b','c']
    probe=('a',np.zeros(3),[0,1],np.eye(3),np.zeros(3))
    data={('m','n'):dict(V=v,Q=v,F=f,WS=w,WT=w,joint_names=names)}
    monkeypatch.setattr(batch_motion,'posed_native',lambda *a: (_ for _ in ()).throw(AssertionError('unchanged mass must not pose geometry')))
    values,report=batch_motion.guard(data,{('m','n'):candidate},[(probe,probe)])
    assert report['final_body_witnesses']==report['final_layer_witnesses']==0
    assert report['final_seam_witnesses']==0

def test_whole_native_distal_probes_are_opt_in_and_match_only_real_controls():
    class Rig:
        def __init__(self,names):
            self.js={'skins':[{'joints':list(range(len(names))),'inverseBindMatrices':0}],
                     'nodes':[{'name':name}for name in names]}
            self.matrix=np.broadcast_to(np.eye(4),(len(names),4,4)).copy()
        def accessor(self,_):return self.matrix.transpose(0,2,1).reshape(-1,16)
    a=['j_te_l','j_naka_a_l','j_asi_e_r'];b=['j_te_l','j_asi_e_r']
    assert not motion_skin.native_pose_pairs(Rig(a),a,Rig(b),b)
    pairs=motion_skin.native_pose_pairs(Rig(a),a,Rig(b),b,distal=True)
    assert {p[0][0]for p in pairs}=={'j_te_l','j_asi_e_r'}
    assert all(p[0][0]==p[1][0]for p in pairs)


def test_same_body_validity_does_not_evaluate_unused_source_severity(monkeypatch):
    from lobofit import native_pose_validity as validity
    body={'m':object()};rig=object();names=['j'];calls=[]
    prepared=(object(),)
    monkeypatch.setattr(validity,'_prepare',lambda *args:(calls.append('prepare'),prepared)[1])
    def severity(data,probe):
        assert data is prepared
        calls.append(probe[0])
        if probe[0]=='bad':return {('a','b'):(.05,.0005,3)}
        return {}
    monkeypatch.setattr(validity,'_severity',severity)
    poses=[(('unused-source-good',),('good',)),(('unused-source-bad',),('bad',))]
    passed,report=validity.select(poses,body,body,rig,rig,names,names,pose_workers=1,same_body_repair=True)
    assert passed==poses[:1] and report['valid']==1
    assert report['excluded'][0]['body_overlaps'][0]['source_fraction']==0.
    assert calls==['prepare','good','bad']
