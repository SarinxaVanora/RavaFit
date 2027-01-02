from copy import deepcopy
import numpy as np
import pytest
from lobofit.authored_driver import shared_body_spec
from lobofit.authored_body_field import fit_domains
from lobofit.authored_surface_pressure import refine as pressure

def test_batch_shape_spec_is_order_independent_and_model_slot_independent(monkeypatch):
    from lobofit import production_spec
    monkeypatch.setattr(production_spec,"complete_slots",lambda spec:spec)
    def row(slot):
        return dict(slot=slot,source={"rbody":"body","body":"src","variant":"one"},
                    target={"rbody":"body","body":"tgt","variant":"two"})
    def spec(path,slot):
        return dict(source_glb=path,target_rig_glb=path+"rig",source_race_code="0201",
                    target_race_code="1201",model_slot=slot,slots=[row(slot)])
    a=spec("/tmp/a","Hands");b=spec("/tmp/b","Chest")
    aa=shared_body_spec(dict(a,_authored_batch_specs=[b]))
    bb=shared_body_spec(dict(b,_authored_batch_specs=[a]))
    assert aa["slots"]==bb["slots"] and aa["model_slot"]==bb["model_slot"]
    assert aa["_authored_reference"]==bb["_authored_reference"]
    assert aa["source_glb"]!=bb["source_glb"]
    c=deepcopy(a);c["slots"][0]["target"]["variant"]="bad"
    with pytest.raises(ValueError,match="Conflicting"):
        shared_body_spec(dict(a,_authored_batch_specs=[c]))

def test_retained_skin_selects_detail_without_labels():
    class Body:
        vertices=np.array([[0,0,0],[1,0,0],[0,1,0]],np.float32)
        faces=np.array([[0,1,2]])
    class Field:
        source=Body();report={}
        def predict(self,v,detail):return v+detail
    parts={"anything":dict(V=Body.vertices,F=Body.faces)}
    a,r=fit_domains(Field(),parts,Body.vertices[Body.faces])
    assert r["surface_detail_blend"]==1
    np.testing.assert_array_equal(a["anything"],Body.vertices+1)
    a,r=fit_domains(Field(),parts,None)
    assert r["surface_detail_blend"]==0
    np.testing.assert_array_equal(a["anything"],Body.vertices)

def test_pressure_no_source_skin_is_exact_noop():
    v=np.ones((3,3),np.float32);f=np.array([[0,1,2]])
    q=v+.1
    out,report=pressure(v,f,q,None,None,None)
    assert out is q
    assert report["witnesses"]==0

def test_native_guide_append_invalidates_warmed_bone_projection():
    import torch
    from test_lobofit_reference import body,points
    from lobofit.native_anatomical_guides import Guide,extend
    from lobofit.native_terminal_guides import TerminalGuide,extend as extend_terminal
    b=body();p=points();v=torch.as_tensor(b.vertices)
    s=[dict(V=b.vertices,F=b.faces,W=np.ones((len(b.vertices),1)),joint_names=['j_sebo_b'])]
    _,initial=b.verts_project_to_abk(v)
    assert initial.shape[1]==24
    extend(b,p,s,[Guide('j_te_l','j_naka_a_l','LeftHand')])
    _,new=b.verts_project_to_abk(v)
    assert new.shape[1]==b.LBS_weight.shape[1]==25
    frame=np.stack([p['j_te_r'],p['j_naka_a_r']])
    extend_terminal(b,s,[TerminalGuide('j_te_r','RightHand',frame,frame)],'source')
    _,new=b.verts_project_to_abk(v)
    assert new.shape[1]==b.LBS_weight.shape[1]==26

def test_restore_own_earlier_source_geometry_only_removes_contact():
    from lobofit.authored_contact_restore import restore
    f=np.array([[0,1,2]],int)
    skin=np.array([[[-.1,-.1,0],[.1,-.1,0],[0,.1,0]]],np.float32)
    v=np.array([[0,0,.001],[.004,0,.001],[0,.004,.001]],np.float32)
    q=v.copy();q[0,2]=-.001
    k=('model','garment');d={k:dict(V=v,F=f,W=np.ones((3,1),np.float32))}
    out,report=restore(d,{k:q},{k:v},skin,skin)
    np.testing.assert_array_equal(out[k],v)
    assert report[str(k)]['before']==1 and report[str(k)]['after']==0
    out,report=restore(d,{k:q},{k:v},skin,skin,locked=[k])
    np.testing.assert_array_equal(out[k],q)
    assert not report

def test_finishing_stage_rejects_regression_without_another_solve():
    from lobofit.authored_stage_guard import choose
    skin=np.array([[[-.1,-.1,0],[.1,-.1,0],[0,.1,0]]],np.float32)
    f=np.array([[0,1,2]],int);v=np.array([[0,0,.001],[.004,0,.001],[0,.004,.001]],np.float32)
    q=v.copy();q[0,2]=-.001;key=('model','surface');d={key:dict(V=v,F=f,W=np.ones((3,1),np.float32))}
    chosen,report=choose(d,{key:v},{key:q},skin,skin)
    np.testing.assert_array_equal(chosen[key],v)
    assert report['status']=='rejected_finishing_regression'
    # The current stage is preferred when it has no contact regression.
    chosen,report=choose(d,{key:q},{key:v},skin,skin)
    np.testing.assert_array_equal(chosen[key],v)
    assert report['status']=='retained_finished'

def test_target_space_contact_recovery_is_shared_and_respects_lock():
    from lobofit.native_target_field import refine
    from surface_distance import crossed_faces
    skin=np.array([[[-.1,-.1,0],[.1,-.1,0],[0,.1,0]]],np.float32)
    f=np.array([[0,1,2]],int);v=np.array([[0,0,.001],[.004,0,.001],[0,.004,.001]],np.float32);q=v.copy();q[0,2]=-.001;k=('m','g');d={k:dict(V=v,F=f,W=np.ones((3,1),np.float32))}
    result,report=refine(d,{k:q},{'m':skin},{'m':skin},rounds=1)
    assert len(crossed_faces(result[k][f],skin))<=len(crossed_faces(q[f],skin))
    result,report=refine(d,{k:q},{'m':skin},{'m':skin},locked=[k],rounds=1)
    np.testing.assert_array_equal(result[k],q)
    assert not report


def test_local_worker_ram_budget_reserves_space_for_other_apps():
    from lobofit.authored_local_shape import local_worker_budget
    G=1024**3
    assert local_worker_budget(16,32*G,12*G)==3
    assert local_worker_budget(16,32*G,5*G)==2
    assert local_worker_budget(16,32*G,3*G)==1
    assert local_worker_budget(6,8*G,4*G)==2
    assert local_worker_budget(16,0,0)==1
    assert local_worker_budget(4,32*G,16*G)==1


def test_mixed_source_accessories_partition_only_incompatible_rows(monkeypatch):
    from lobofit.authored_driver import source_compatible_peers
    from lobofit import production_spec
    monkeypatch.setattr(production_spec,"complete_slots",lambda s:s)
    def row(slot,variant):
        return dict(slot=slot,source=dict(rbody="body",body="source",variant=variant),
                    target=dict(rbody="body",body="target",variant=slot))
    def model(name,slot,rows,fit_only=False):
        return dict(source_glb=name,source_race_code="0201",target_race_code="1201",
                    model_slot=slot,fit_only=fit_only,slots=rows)
    chest=row("Chest","selected")
    hands=row("Hands","selected")
    legs=row("Legs","selected")
    feet=row("Feet","selected")
    batch=[model("top","Chest",[chest,hands]),model("legs","Legs",[legs]),
           model("glove","Hands",[chest,hands,legs]),model("shoe","Feet",[legs,feet]),
           model("neck","Chest",[row("Chest","independent-a")],True),
           model("wrist","Chest",[row("Chest","independent-b")],True)]
    before=deepcopy(batch)
    for m in batch:
        spec=dict(m,_authored_batch_specs=[p for p in reversed(batch) if p is not m])
        peers=source_compatible_peers(spec)
        merged=shared_body_spec(dict(spec,_authored_batch_specs=peers))
        if m["fit_only"]:
            assert not peers
            assert merged["slots"][0]["source"]==m["slots"][0]["source"]
            supported=shared_body_spec(dict(spec,_authored_batch_specs=peers),support_models=batch[:4])
            assert supported["slots"][0]["source"]==m["slots"][0]["source"]
            assert len(supported["slots"])==4
        else:
            assert {p["source_glb"] for p in peers}=={p["source_glb"] for p in batch[:4] if p is not m}
            assert len(merged["slots"])==4
    assert before==batch
    # If automatic selection uses the consistent source context, all six
    # remain one geometry solve; identical variants are never split.
    for m in batch[4:]:m["slots"]=[deepcopy(chest)]
    for m in batch:
        assert len(source_compatible_peers(dict(m,_authored_batch_specs=[p for p in batch if p is not m])))==5
    batch[-1]["slots"][0]["target"]["variant"]="different"
    with pytest.raises(ValueError,match="same target body for Chest"):
        source_compatible_peers(dict(batch[0],_authored_batch_specs=batch[1:]))


def test_literal_vanilla_body_selection_can_be_shared(monkeypatch):
    from lobofit.authored_driver import source_compatible_peers
    from lobofit import production_spec
    monkeypatch.setattr(production_spec,"complete_slots",lambda s:s)
    row=dict(slot="Chest",source=None,source_mode="vanilla",target=dict(body="target",variant="one"))
    a=dict(source_glb="a",model_slot="Chest",source_body_mode="vanilla",slots=[row])
    b=dict(a,source_glb="b")
    spec=dict(a,_authored_batch_specs=[b])
    assert source_compatible_peers(spec)==[b]
    assert shared_body_spec(spec)["slots"][0]["source"] is None
