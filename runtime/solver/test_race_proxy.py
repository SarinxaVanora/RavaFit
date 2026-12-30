"""Target-native proxy regressions, independent of proprietary user assets."""
import json,struct
from pathlib import Path
import numpy as np
import pytest
from lobofit.race_proxy import build, plan
from multi_primitive_glb import ProductionGLB
from glb_patch_legacy import GLBEditor

def fixture(path,names,parents,joints,weights,offset=0.):
    """A plain skinned triangle with the same GLB structure as native model I/O."""
    nodes=[{"name":n,"translation":[offset,0.,0.] if i==0 else [0.,.1,0.]} for i,n in enumerate(names)]
    for i,p in enumerate(parents):
        if p>=0:nodes[p].setdefault("children",[]).append(i)
    mats=[]
    for i,p in enumerate(parents):
        t=np.eye(4);t[:3,3]=nodes[i]["translation"]
        mats.append(t if p<0 else mats[p]@t)
    data=bytearray();acc=[];views=[]
    def accessor(a,component,kind,normalized=False):
        a=np.asarray(a);block=a.tobytes()
        while len(data)%4:data.append(0)
        views.append({"buffer":0,"byteOffset":len(data),"byteLength":len(block)})
        data.extend(block)
        row={"bufferView":len(views)-1,"componentType":component,"count":len(a),"type":kind}
        if normalized:row["normalized"]=True
        acc.append(row);return len(acc)-1
    inv=accessor(np.linalg.inv(mats).transpose(0,2,1).reshape(-1,16).astype("<f4"),5126,"MAT4")
    v=accessor(np.array([[0,0,0],[1,0,0],[0,1,0]],"<f4"),5126,"VEC3")
    n=accessor(np.tile(np.array([0,0,1.],"<f4"),(3,1)),5126,"VEC3")
    uv=accessor(np.array([[0,0],[1,0],[0,1]],"<f4"),5126,"VEC2")
    j=accessor(np.asarray(joints,np.uint8),5121,"VEC4")
    w=accessor(np.asarray(weights,np.uint8),5121,"VEC4",True)
    f=accessor(np.array([0,1,2],"<u2"),5123,"SCALAR")
    nodes.append({"name":"mesh 0.0","mesh":0,"skin":0})
    js={"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0,len(nodes)-1]}],
        "nodes":nodes,"skins":[{"joints":list(range(len(names))),"inverseBindMatrices":inv}],
        "meshes":[{"name":"mesh 0.0","primitives":[{"attributes":{"POSITION":v,"NORMAL":n,"TEXCOORD_0":uv,"JOINTS_0":j,"WEIGHTS_0":w},"indices":f,"material":0}]}],
        "materials":[{"name":"fabric"}],"buffers":[{"byteLength":len(data)}],"bufferViews":views,"accessors":acc}
    raw=json.dumps(js,separators=(",",":")).encode();raw+=b" "*((-len(raw))%4);data+=b"\0"*((-len(data))%4)
    path.write_bytes(struct.pack("<4sII",b"glTF",2,12+8+len(raw)+8+len(data))+struct.pack("<II",len(raw),0x4e4f534a)+raw+struct.pack("<II",len(data),0x004e4942)+data)

class Export:
    GLB=ProductionGLB
    GLBEditor=GLBEditor
    @staticmethod
    def _clone_accessor(dst,src,idx,cache):
        from lobofit.race_proxy import _append
        a=src.accessor(idx)
        # IBM accessor comes from the actual target source rather than dst.
        while len(dst.bin)%4:dst.bin.append(0)
        off=len(dst.bin);raw=a.tobytes();dst.bin.extend(raw)
        dst.js["bufferViews"].append({"buffer":0,"byteOffset":off,"byteLength":len(raw)})
        row=dict(src.js["accessors"][idx],bufferView=len(dst.js["bufferViews"])-1,byteOffset=0)
        dst.js["accessors"].append(row);return len(dst.js["accessors"])-1

def test_proxy_preserves_immutable_geometry_exact_mass_and_uses_target_frames(tmp_path):
    source=tmp_path/"source.glb";target=tmp_path/"target.glb";out=tmp_path/"proxy.glb"
    fixture(source,["n_root","j_kosi","j_asi_a_l","iv_daitai_phys_l","ya_daitai_phys_l"],[-1,0,1,2,2],
            [[1,2,3,4]]*3,[[15,100,80,60]]*3)
    fixture(target,["n_root","j_kosi","j_asi_a_l","j_asi_a_r"],[-1,0,1,1],
            [[1,2,3,0]]*3,[[15,100,140,0]]*3,offset=.2)
    original=source.read_bytes()
    result=build(source,target,out,["iv_daitai_phys_l","ya_daitai_phys_l"],Export)
    assert result["bone_map"]=={"iv_daitai_phys_l":"j_asi_a_l","ya_daitai_phys_l":"j_asi_a_l"}
    assert source.read_bytes()==original
    a,b=ProductionGLB(source),ProductionGLB(out)
    data=b.data("mesh 0.0")
    assert data["joint_names"]==["n_root","j_kosi","j_asi_a_l","j_asi_a_r"]
    np.testing.assert_allclose(data["W"],np.tile([0,15/255,240/255,0],(3,1)),atol=1e-6)
    np.testing.assert_array_equal(a.data("mesh 0.0")["V"],data["V"])
    np.testing.assert_array_equal(a.data("mesh 0.0")["F"],data["F"])
    np.testing.assert_array_equal(a.data("mesh 0.0")["UV"],data["UV"])
    np.testing.assert_array_equal(b.accessor(b.js["skins"][0]["inverseBindMatrices"]),ProductionGLB(target).accessor(0))

def test_proxy_rejects_unknown_garment_attachment_and_wrong_side(tmp_path):
    src=tmp_path/"source.glb";tgt=tmp_path/"target.glb"
    fixture(src,["n_root","j_kosi","j_asi_a_r","iv_daitai_phys_l","cloth_custom"],[-1,0,1,2,1],
            [[1,3,4,0]]*3,[[80,100,75,0]]*3)
    fixture(tgt,["n_root","j_kosi","j_asi_a_r"],[-1,0,1],[[1,2,0,0]]*3,[[100,155,0,0]]*3)
    with pytest.raises(ValueError,match="unsupported garment/attachment"):plan(ProductionGLB(src),ProductionGLB(tgt),["cloth_custom"])
    with pytest.raises(ValueError,match="family conflict"):plan(ProductionGLB(src),ProductionGLB(tgt),["iv_daitai_phys_l"])

def test_local_retirement_preserves_common_mass_and_cannot_worsen_motion(monkeypatch,tmp_path):
    from lobofit import race_proxy, seams, motion_skin
    import surface_distance
    p=tmp_path/"target.glb"
    names=["n_root","j_kosi","j_asi_a_l","j_asi_b_l"]
    fixture(p,names,[-1,0,1,2],[[1,2,3,0]]*3,[[100,100,55,0]]*3)
    target=ProductionGLB(p)
    source=dict(V=np.array([[0,0,0],[1,0,0],[0,1,0]],float),F=np.array([[0,1,2]]),joint_names=["j_kosi","iv_daitai_phys_l"],W=np.tile([.25,.75],(3,1)))
    baseline=np.tile([0,.25,.75,0],(3,1))
    cache=dict(names=names,target_surface_V=source["V"],target_surface_F=source["F"],target_surface_W=np.tile([0,0,.1,.9],(3,1)))
    def sampler(points,*args):return np.tile([0,0,.1,.9],(len(points),1)),np.zeros(len(points))
    monkeypatch.setattr(seams,"boundary_edges",lambda d:np.empty((0,2),int))
    monkeypatch.setattr(motion_skin,"pose_probes",lambda *args:[("leg",np.zeros(3),[3],np.eye(3),np.ones(3)*.01)])
    responses=iter([[1],[]])
    monkeypatch.setattr(surface_distance,"crossed_faces",lambda *args:next(responses))
    updated,report=race_proxy.refine_retired(source,source["V"],baseline,names,{"iv_daitai_phys_l":"j_asi_a_l"},cache,4,sampler,target,source["F"])
    assert report["enabled"]
    np.testing.assert_allclose(updated,np.tile([0,.25,.075,.675],(3,1)),atol=1e-8)
    responses=iter([[],[1]])
    rejected,report=race_proxy.refine_retired(source,source["V"],baseline,names,{"iv_daitai_phys_l":"j_asi_a_l"},cache,4,sampler,target,source["F"])
    assert not report["enabled"]
    np.testing.assert_array_equal(rejected,baseline)

def test_unweighted_native_table_entries_do_not_force_fake_bones(tmp_path):
    src=tmp_path/"source.glb";tgt=tmp_path/"target.glb";out=tmp_path/"out.glb"
    fixture(src,["n_root","j_kosi","cloth_unused"],[-1,0,1],
            [[1,2,0,0]]*3,[[255,0,0,0]]*3)
    fixture(tgt,["n_root","j_kosi"],[-1,0],[[1,0,0,0]]*3,[[255,0,0,0]]*3)
    result=build(src,tgt,out,["cloth_unused"],Export)
    assert result["bone_map"]=={} and result["unweighted_missing_bones"]==["cloth_unused"]
    data=ProductionGLB(out).data("mesh 0.0")
    assert data["joint_names"]==["n_root","j_kosi"]
    np.testing.assert_allclose(data["W"],np.tile([0,1],(3,1)))


@pytest.mark.parametrize("proxy_map", [None, {}, {"iv_nitoukin_l": "j_ude_a_l"}])
def test_retarget_accepts_target_only_joint_with_or_without_proxy_remap(tmp_path, proxy_map):
    from production_b14 import _race_retarget_context, _retarget_points_by_skin
    source=tmp_path/"source.glb";target=tmp_path/"target.glb"
    fixture(source,["n_root","j_kosi","j_ude_a_l"],[-1,0,1],
            [[1,2,0,0]]*3,[[100,155,0,0]]*3)
    fixture(target,["n_root","j_kosi","j_ude_a_l","n_hara_noanim_trans"],[-1,0,1,1],
            [[1,2,0,0]]*3,[[100,155,0,0]]*3,offset=.2)
    spec=dict(race_skeleton_retarget=True,source_rest_glb=str(source),
              source_glb=str(target),target_proxy_bone_map=proxy_map)
    names=["n_root","j_kosi","j_ude_a_l","n_hara_noanim_trans"]
    context=_race_retarget_context(spec,names)
    assert context["target_only_joints"]==["n_hara_noanim_trans"]
    assert context["missing_joint_count"]==0
    assert "n_hara_noanim_trans" not in context["transforms"]
    P=np.array([[1.,2.,3.]])
    result=_retarget_points_by_skin(P,np.array([[0.,.5,.5,0.]]),names,context)
    np.testing.assert_allclose(result,P+[.2,0.,0.],atol=1e-7)
    # Do not accept unknown requested bones, or real source joints absent
    # from the target, just because a proxy remapping dictionary exists.
    with pytest.raises(ValueError,match="unknown_joint"):
        _race_retarget_context(spec,names+["unknown_joint"])
    fixture(source,["n_root","j_kosi","j_ude_a_l","source_only"],[-1,0,1,1],
            [[1,2,3,0]]*3,[[100,100,55,0]]*3)
    with pytest.raises(ValueError,match="source_only"):
        _race_retarget_context(spec,names+["source_only"])
