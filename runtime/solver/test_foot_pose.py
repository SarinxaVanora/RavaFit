import numpy as np
import pytest

from lobofit import foot_pose


def heeled_surface():
    """Two synthetic, bent foot tubes with separate UV charts and ankle seams."""
    v=[];uv=[];faces=[];weights=[]
    n,m=20,12
    for side in (-1,1):
        base=len(v)
        for u in np.linspace(0,1,n):
            for j,theta in enumerate(np.linspace(0,2*np.pi,m,endpoint=False)):
                # Observed skin is a curved, non-planar UV chart.
                v.append([side*.09+.010*np.cos(theta),.15-.09*u+.004*np.sin(theta)*(1-u),
                          -.03+.15*u+.008*np.sin(theta)])
                uv.append([(u*.42)+(.53 if side>0 else .02),j/(m-1)*.7])
                weights.append([float(side<0),float(side>0)])
        for a in range(n-1):
            for b in range(m-1):
                p=base+a*m+b;q=p+m
                faces.extend([(p,q,q+1),(p,q+1,p+1)])
    v=np.array(v);u=np.clip((.15-v[:,1])/.09,0,1)
    d=np.zeros_like(v)
    d[:,1]=-.052*u*u;d[:,2]=-.046*u*u
    # Provide the actual fixture normals now required by native anatomical
    # material certification (not an invented production fallback).
    F=np.array(faces)
    nrm=np.zeros_like(v)
    fn=np.cross(v[F[:,1]]-v[F[:,0]],v[F[:,2]]-v[F[:,0]])
    for k in range(3):np.add.at(nrm,F[:,k],fn)
    nrm/=np.maximum(np.linalg.norm(nrm,axis=1)[:,None],1e-12)
    body=dict(V=v,F=F,N=nrm,UV=np.array(uv),W=np.array(weights),
              joint_names=["j_asi_d_l","j_asi_d_r"],material="/skin.mtrl")
    body["mesh_records"]=[dict(material="/skin.mtrl",face_offset=0,face_count=len(faces),
                               vertex_offset=0,vertex_count=len(v))]
    return body,dict(body,V=v+d)


class Model:
    def __init__(self, data): self.mesh=data
    def data(self,name): return self.mesh


def spec():
    return {"model_slot":"Feet","slots":[{"slot":"Feet","source_race_code":"0201","target_race_code":"0201",
            "source":{"rbody":"selected","support_materials":["/skin.mtrl"]},"target":{"rbody":"selected"}}]}


def test_same_uv_and_weights_recover_heel_without_moving_ankle(monkeypatch):
    neutral,posed=heeled_surface()
    monkeypatch.setattr(foot_pose,"reference",lambda row,side:neutral)
    pose,report=foot_pose.detect(spec(),Model(posed),{"mesh 0"})
    assert report["uv_weight_match_fraction"]==1
    assert pose is not None and report["heldout_p95_mm"]<1
    p=pose.transform(neutral["V"])
    assert np.percentile(np.linalg.norm(p-posed["V"],axis=1),95)<.001
    assert np.array_equal(p[neutral["V"][:,1]>=pose.ankle_y],neutral["V"][neutral["V"][:,1]>=pose.ankle_y])
    restored=foot_pose.FootPose.from_report(pose.report())
    assert np.array_equal(restored.transform(neutral["V"]),p)
    jac=pose.jacobian(neutral["V"])
    assert np.all(np.linalg.det(jac)>.1)
    normal=foot_pose.transform_normal(jac,np.tile([1.,0,0],(len(jac),1)))
    tangent=foot_pose.transform_direction(jac,np.tile([0.,1,0],(len(jac),1)))
    assert np.allclose(np.sum(normal*tangent,axis=1),0,atol=1e-6)


def test_flat_and_mismatched_source_evidence_do_not_activate(monkeypatch):
    neutral,posed=heeled_surface()
    monkeypatch.setattr(foot_pose,"reference",lambda row,side:neutral)
    assert foot_pose.detect(spec(),Model(neutral),{"mesh 0"})==(None,None)
    wrong=dict(posed,W=posed["W"][:,::-1])
    assert foot_pose.detect(spec(),Model(wrong),{"mesh 0"})==(None,None)
    other=spec();other["slots"][0]["target_race_code"]="1801"
    # A race label is not geometric evidence: identical native skin
    # correspondence still qualifies, while an incompatible target does not.
    detected,_=foot_pose.detect(other,Model(posed),{"mesh 0"})
    assert detected is not None
    moved=dict(neutral,V=neutral["V"]+np.array([0.,.08,0.]))
    monkeypatch.setattr(foot_pose,"reference",lambda row,side:neutral if side=="source" else moved)
    assert foot_pose.detect(other,Model(posed),{"mesh 0"})==(None,None)
    assert foot_pose.detect(dict(spec(),model_slot="Legs"),Model(posed),{"mesh 0"})==(None,None)


def test_oversized_or_nonfinite_pose_fails_closed():
    neutral,posed=heeled_surface()
    with pytest.raises(ValueError,match="Invalid authored foot pose"):
        foot_pose.FootPose(neutral["V"],np.ones_like(neutral["V"]),.15)


def test_native_cross_chart_pose_keeps_target_ankle_and_source_pose(monkeypatch):
    neutral,posed=heeled_surface()
    target=dict(neutral,V=np.asarray(neutral['V'])*np.array([.7,.55,.65]),material="/other-skin.mtrl")
    target["mesh_records"]=[dict(neutral["mesh_records"][0],material="/other-skin.mtrl")]
    monkeypatch.setattr(foot_pose,"reference",lambda row,side:neutral if side=="source" else target)
    pose,report=foot_pose.detect(spec(),Model(posed),{"mesh 0"})
    assert report["target_frame_mode"]=="normalized_native"
    assert np.percentile(np.linalg.norm(pose.transform(neutral["V"],side="source")-posed["V"],axis=1),95)<.001
    assert np.linalg.norm(pose.transform(target["V"])-target["V"],axis=1).max()>.02
    assert np.array_equal(pose.transform(target["V"])[target["V"][:,1]>=max(x[1][1]for x in pose.target_frames.values())],
                          target["V"][target["V"][:,1]>=max(x[1][1]for x in pose.target_frames.values())])
    restore=foot_pose.FootPose.from_report(pose.report())
    np.testing.assert_allclose(restore.transform(target["V"]),pose.transform(target["V"]),atol=1e-12)


def test_normalized_toe_map_is_identity_above_certified_ankle(monkeypatch):
    neutral,posed=heeled_surface()
    target=dict(neutral,V=np.asarray(neutral['V'])*np.array([.7,.55,.65]),material="/other-skin.mtrl")
    target["mesh_records"]=[dict(neutral["mesh_records"][0],material="/other-skin.mtrl")]
    monkeypatch.setattr(foot_pose,"reference",lambda row,side:neutral if side=="source" else target)
    pose,_=foot_pose.detect(spec(),Model(posed),{"mesh 0"})
    assert pose.toe_frames
    # Above-ankle vertices may share toe-forward Z coordinates.
    upper=np.array([[.08,.3,.16],[-.08,.3,.16],[.08,.5,.2],[-.08,.5,.2]])
    assert np.array_equal(pose.transform(upper),upper)
    np.testing.assert_allclose(pose.jacobian(upper),np.broadcast_to(np.eye(3),(4,3,3)),atol=1e-9)
