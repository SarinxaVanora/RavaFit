import numpy as np
import pytest
from collections import OrderedDict

import production_b14 as p


def test_selected_rbody_is_not_reshaped_by_embedded_outfit_body(monkeypatch):
    canonical=np.asarray([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
    class Library:
        def reference(self,*args,**kwargs):
            return {"V":canonical.copy(),"payload_id":"selected-body"}
        def payload_meta(self,*args):return {"body_surface_materials":["/body.mtrl"]}
        def mesh_material_assignments(self,*args):return {0:{"material":"/body.mtrl"}}
    monkeypatch.setattr(p,"_PAIR_CACHE",OrderedDict())
    monkeypatch.setattr(p,"_pair_cache_key",lambda *args:("rbody-source-test",))
    monkeypatch.setattr(p,"_race_retarget_context",lambda *args:None)
    monkeypatch.setattr(p,"get_cached_rbody",lambda *args:Library())
    monkeypatch.setattr(p,"_embedded_body_materials",lambda *args:{"/outfit-body.mtrl"})
    def no_embedded_reference(*args):
        raise AssertionError("An explicit RBODY source must not be replaced by the outfit body")
    monkeypatch.setattr(p,"_embedded_body_reference",no_embedded_reference)
    monkeypatch.setattr(p,"collect_body_pairs",lambda pairs:{"pairs":pairs})
    monkeypatch.setattr(p,"_apply_strict_historical_uv_contract",lambda pairs,cache:cache)
    selection={"rbody":"fixture.rbody","body":"fixture","variant":"medium"}
    spec={"source_body_mode":"rbody","slots":[{"slot":"Chest","source":selection,"target":selection}]}

    _,cache,materials,_,_,_,reports=p._load_pairs(spec,["root"],object())

    np.testing.assert_array_equal(cache["pairs"][0][0]["V"],canonical)
    assert materials=={"/outfit-body.mtrl"}
    assert reports[0]["embedded_source_authority"]["mode"]=="rbody_source_authority"
    # Export-only lookup must preserve all native material authority while
    # skipping the unused historical mapping, even with a warm full cache.
    monkeypatch.setattr(p,"collect_body_pairs",lambda *args:pytest.fail("Export-only should not build a body mapping"))
    _,lean,lean_materials,_,_,_,lean_reports=p._load_pairs(spec,["root"],object(),export_only=True)
    assert lean["_ravafit_source_body_joints_absent_from_target"]==[]
    assert "pairs" not in lean
    assert lean_materials==materials and lean_reports==reports






def test_unchanged_skinning_preserves_authored_accessor_bytes_and_order():
    joints=np.asarray([[3,1,0,2],[2,3,1,0]],dtype=np.uint16)
    values=np.asarray([[.1,.2,.6,.1],[.3,.4,.2,.1]],dtype=np.float32)
    class Editor:
        def accessor(self,index):return [joints,values][index].copy()
        def write_accessor(self,*args):raise AssertionError("Unchanged skinning must not be rewritten")
    dense=np.zeros((2,4))
    for i in range(4):dense[np.arange(2),joints[:,i]]+=values[:,i]
    dense/=dense.sum(axis=1,keepdims=True)

    report=p._write_retargeted_skinning(Editor(),{"attributes":{"JOINTS_0":0,"WEIGHTS_0":1}},dense,"cloth")

    assert report["attributes_preserved"]








@pytest.mark.parametrize("dtype,component", [(np.uint8,5121), (np.uint16,5123)])
@pytest.mark.parametrize("capacity", [4,8])
def test_partial_skin_changes_preserve_unaffected_rows_and_exact_integer_sum(dtype,component,capacity):
    budget = np.iinfo(dtype).max
    arrays = []
    meta = []
    attrs = {}
    for k in range(capacity//4):
        attrs[f"JOINTS_{k}"] = len(arrays)
        attrs[f"WEIGHTS_{k}"] = len(arrays)+1
        joints = np.tile(np.arange(4*k,4*k+4,dtype=np.uint16)[::-1], (2,1))
        w = np.zeros((2,4),dtype=dtype)
        if not k:
            w[:,0] = budget
        arrays.extend([joints,w])
        meta.extend([{"componentType":5123},{"componentType":component,"normalized":True}])
    class Editor:
        js = {"accessors":meta}
        def accessor(self,i):return arrays[i].copy()
        def write_accessor(self,i,x):arrays[i][:]=x
    before = [a.copy() for a in arrays]
    dense = np.zeros((2,capacity))
    dense[0,3] = 1.
    dense[1,:] = 1./capacity
    report = p._write_retargeted_skinning(Editor(),{"attributes":attrs},dense,"panel")
    assert report["changed_rows"] == 1
    for a,b in zip(before,arrays):
        np.testing.assert_array_equal(a[0],b[0])
    w = np.hstack(arrays[1::2])[1]
    assert w.sum() == budget
    assert np.ptp(w) == 1






def test_export_only_retains_target_guided_mapping_for_missing_body_joints(monkeypatch):
    class Library:
        def reference(self,body,*args,**kwargs):
            source=body=='source'
            return dict(payload_id=body,rig_projection_audit=dict(
                weighted_body_joints=[dict(name='root')]+([dict(name='retired')] if source else []),
                original_body_joint_names=['root','retired'] if source else ['root']))
        def payload_meta(self,*args):return {'body_surface_materials':['/body.mtrl']}
        def mesh_material_assignments(self,*args):return {0:{'material':'/body.mtrl'}}
    monkeypatch.setattr(p,'_PAIR_CACHE',OrderedDict())
    monkeypatch.setattr(p,'_pair_cache_key',lambda *args:('retirement-test',))
    monkeypatch.setattr(p,'_race_retarget_context',lambda *args:None)
    monkeypatch.setattr(p,'get_cached_rbody',lambda *args:Library())
    monkeypatch.setattr(p,'_embedded_body_materials',lambda *args:set())
    monkeypatch.setattr(p,'compare_body_rig_audits',lambda *args:{})
    calls=[]
    monkeypatch.setattr(p,'collect_body_pairs',lambda pairs: calls.append('mapping') or {'pairs':pairs})
    monkeypatch.setattr(p,'_apply_strict_historical_uv_contract',lambda pairs,cache: calls.append('historical') or cache)
    spec=dict(slots=[dict(slot='Chest',source=dict(rbody='fixture',body='source',variant='v'),
                         target=dict(rbody='fixture',body='target',variant='v'))])
    _,cache,*_=p._load_pairs(spec,['root'],export_only=True)
    assert cache['_ravafit_source_body_joints_absent_from_target']==['retired']
    assert calls==['mapping','historical']
