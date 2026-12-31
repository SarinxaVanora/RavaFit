"""Target clothing removal must be backed by exact native anatomy."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"rbody"))
from target_anatomy_view import plan,triangles,skin_material,default_clothing,_keys
from rbody_v3_core import apply_model_view


def fixture():
    left=np.array([[0.,0.,0.],[.006,0.,0.],[0.,.006,0.]],np.float32)
    right=left+[.06,0,0]
    modest=np.vstack([left,right])+[0,0,.001]
    accessory=left+[0,0,.002]
    raw=dict(positions=np.vstack([left,right,modest,accessory]).astype(np.float32),
             normals=np.tile([0,0,1.],(15,1)),uv0=np.zeros((15,2)),joints=np.zeros((15,4),np.uint16),
             weights=np.tile([1.,0,0,0],(15,1)),indices=np.arange(15,dtype=np.uint32),
             joint_names=["j_root"],materials=["/mt_c0101b0001_a.mtrl","/mt_c0101e0000_dwn_a.mtrl","/mt_c0101b0001_pierc.mtrl"],
             mesh_records=[
                 dict(mesh_index=0,vertex_offset=0,vertex_count=6,index_offset=0,index_count=6,material_index=0,
                      submeshes=[dict(local_index_offset=0,index_count=3,attributes=[]),dict(local_index_offset=3,index_count=3,attributes=["skin_backing"])]),
                 dict(mesh_index=1,vertex_offset=6,vertex_count=6,index_offset=6,index_count=6,material_index=1,submeshes=[]),
                 dict(mesh_index=2,vertex_offset=12,vertex_count=3,index_offset=12,index_count=3,material_index=2,
                      submeshes=[dict(local_index_offset=0,index_count=3,attributes=["piercing"])]),
             ])
    entries=[dict(id="selected",model_view=dict(attributes=dict(skin_backing=False,piercing=True))),
             dict(id="same",model_view=dict(attributes=dict(skin_backing=True,piercing=False)))]
    class Library:
        def entry(self,b,s,v):return next(x for x in entries if x["id"]==v)
        def resolve_payload_id(self,b,s,v,r):return "same-raw"
        def payload_meta(self,p):return raw
        def parsed_payload(self,p):return raw
        def body(self,b):return dict(slots={"Legs":entries})
    return Library(),raw,entries


def test_recovers_exact_skin_and_removes_only_target_clothing():
    lib,raw,entries=fixture()
    view,report=plan(lib,"body","Legs","selected","0101")
    assert report["status"]=="stripped" and report["restored_skin_faces"]==1
    result=apply_model_view(raw,view)
    assert len(triangles(result,skin_material))==2
    assert not len(triangles(result,default_clothing))
    assert _keys(triangles(result,lambda m:"pierc" in m))==_keys(triangles(raw,lambda m:"pierc" in m))
    assert len(triangles(apply_model_view(raw,entries[0]["model_view"]),default_clothing))==2


def test_cannot_strip_unbacked_or_shape_incompatible_clothing():
    lib,raw,entries=fixture()
    entries[1]["model_view"]["shapes"]=["different-anatomy"]
    view,report=plan(lib,"body","Legs","selected","0101")
    assert report["status"]=="retained_no_certified_skin_backing"
    assert view==entries[0]["model_view"]
    assert len(triangles(apply_model_view(raw,view),default_clothing))==2


def test_never_borrow_skin_from_different_payload():
    lib,raw,entries=fixture()
    lib.resolve_payload_id=lambda b,s,v,r:"same-raw" if v=="selected" else "other-raw"
    view,report=plan(lib,"body","Legs","selected","0101")
    assert report["status"]=="retained_no_certified_skin_backing"
    assert view==entries[0]["model_view"]
