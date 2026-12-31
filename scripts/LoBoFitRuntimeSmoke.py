"""Exercise the installed convert RPC with a tiny, explicitly synthetic test mesh.

Uses the repository's existing rest rig and catalogue, not a cached solved
garment. The synthetic patch is an offline API fixture, never a game mod.
"""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--runtime",type=Path,required=True)
    p.add_argument("--catalogue",type=Path,required=True)
    p.add_argument("--rig",type=Path,required=True)
    p.add_argument("--partial-slot",choices=("Chest","Legs"),help="Use a target catalogue containing only this selected body slot")
    p.add_argument("--batch", action="store_true", help="Exercise two native model workers sharing a prepared transaction")
    a=p.parse_args()
    if a.batch and a.partial_slot: p.error("--batch requires the complete reference catalogue")
    model_slot=a.partial_slot or "Chest"
    variant="Medium" if model_slot=="Chest" else "Small Watermelon Crushers A"
    runtime=a.runtime.resolve()
    sys.path[:0]=[str(runtime/"solver"),str(runtime/"rbody"),str(runtime/"b14_frozen"/"scripts")]
    import numpy as np
    from rbody_v3_loader import get_cached_rbody
    from glb_patch_legacy import GLBEditor

    lib=get_cached_rbody(a.catalogue.resolve())
    body=lib.reference("yab",model_slot,variant,"0201")
    vertices,faces=body["V"],body["F"]
    tri=vertices[faces]
    normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    area=np.linalg.norm(normal,axis=1)
    normal/=np.maximum(area[:,None],1e-12)
    center=tri.mean(1)
    # A small outward plane on the back near the torso. This is deliberately
    # a new synthetic API fixture, never an inference input for a real outfit.
    # Thigh patch is far from the omitted chest, hands and feet.
    probe=[-.05,1.30,-.055] if model_slot=="Chest" else [-.10,.75,-.055]
    score=np.linalg.norm(center-np.array(probe),axis=1)
    selected=np.argmin(np.where((area>1e-6)&(normal[:,2]<-.6),score,np.inf))
    if not np.isfinite(score[selected]) or normal[selected,2]>=-.6:
        raise RuntimeError("Cannot locate a suitable synthetic test surface")
    idx=faces[selected]
    v=vertices[idx]+normal[selected]*(.015 if model_slot=="Legs" else .025)
    ed=GLBEditor(a.rig.resolve())
    skin=ed.js["skins"][0]
    nodes=ed.js["nodes"];joint_names=[nodes[i]["name"] for i in skin["joints"]]
    dense=np.zeros((3,len(joint_names)),float)
    for j,name in enumerate(body["joint_names"]):
        if name in joint_names:dense[:,joint_names.index(name)]=body["W"][idx,j]
        elif (body["W"][idx,j]>1e-8).any():raise RuntimeError("Fixture rig lacks "+name)
    j=np.argsort(-dense,axis=1)[:,:4];w=np.take_along_axis(dense,j,axis=1)
    w/=w.sum(axis=1,keepdims=True)

    def add(values,typ,component):
        values=np.ascontiguousarray(values)
        ed.bin.extend(b"\0"*((-len(ed.bin))%4))
        offset=len(ed.bin);ed.bin.extend(values.tobytes())
        views=ed.js["bufferViews"];views.append(dict(buffer=0,byteOffset=offset,byteLength=values.nbytes))
        row=dict(bufferView=len(views)-1,componentType=component,count=len(values),type=typ)
        if typ=="VEC3":row.update(min=values.min(0).tolist(),max=values.max(0).tolist())
        ed.js["accessors"].append(row)
        return len(ed.js["accessors"])-1
    attrs=dict(POSITION=add(v.astype(np.float32),"VEC3",5126),
               NORMAL=add(np.tile(normal[selected],(3,1)).astype(np.float32),"VEC3",5126),
               TEXCOORD_0=add(np.array([[0.,0.],[1.,0.],[0.,1.]],np.float32),"VEC2",5126),
               JOINTS_0=add(j.astype(np.uint16),"VEC4",5123),WEIGHTS_0=add(w.astype(np.float32),"VEC4",5126))
    for node in nodes:node.pop("mesh",None);node.pop("skin",None)
    ed.js["materials"]=[dict(name="synthetic-runtime-test")]
    ed.js["meshes"]=[dict(name="mesh 1.0",primitives=[dict(attributes=attrs,indices=add(np.array([0,1,2],np.uint32),"SCALAR",5125),material=0)])]
    nodes.append(dict(name="mesh 1.0",mesh=0,skin=0))
    ed.js["scenes"][0]["nodes"].append(len(nodes)-1)
    ed.js["buffers"][0]["byteLength"]=len(ed.bin)
    with tempfile.TemporaryDirectory(prefix="lobofit-runtime-smoke-") as temp:
        temp=Path(temp);source=temp/"source.glb";ed.save(source)
        if a.partial_slot:
            from coverage_analysis import analyse_coverage
            suffix="top" if model_slot=="Chest" else "dwn"
            coverage=analyse_coverage(source,f"chara/equipment/e0001/model/c0201e0001_{suffix}.mdl")
            assert {slot for slot,row in coverage["slots"].items() if row["recommended"] or row["primary"]}=={model_slot}, coverage
        # Same-race same-body fixture tests actual RPC dispatch and export;
        # it cannot demonstrate cross-race correctness or animation.
        rows=[]
        if a.partial_slot:
            # Same authored geometry but a genuinely partial imported target
            # catalogue. The omitted regions are not available to the solver.
            entry=deepcopy(lib.entry("yab",model_slot,variant))
            entry["race_payloads"]=[row for row in entry["race_payloads"] if row["race_code"]=="0201"]
            pid=entry["race_payloads"][0]["solver_payload_id"]
            custom=temp/"partial.rbody"
            with zipfile.ZipFile(custom,"w",compression=zipfile.ZIP_DEFLATED) as archive:
                archive.writestr("manifest.json",json.dumps(dict(format="RBODY",version=4)))
                archive.writestr("catalogue.json",json.dumps(dict(bodies=[dict(id="partial",display_name="Partial body fixture",collection="Custom",slots={model_slot:[entry]})])))
                archive.writestr("payload_index.json",json.dumps({pid:lib.payload_meta(pid)}))
                archive.writestr(f"payloads/{pid}.mdl",lib.raw_mdl(pid))
            rows=[dict(slot=model_slot,source=dict(rbody=str(a.catalogue.resolve()),body="yab",variant=variant),
                       target=dict(rbody=str(custom),body="partial",variant=variant),source_race_code="0201",target_race_code="0201")]
        else:
            for slot,name in [("Chest","Medium"),("Hands","Short Nails"),("Legs","Watermelon Crushers A"),("Feet","Default")]:
                sel=dict(rbody=str(a.catalogue.resolve()),body="yab",variant=name)
                rows.append(dict(slot=slot,source=dict(sel),target=dict(sel),source_race_code="0201",
                                 target_race_code="0201",temporary_support=slot!="Chest"))
        out=temp/"output.glb";spec=temp/"spec.json"
        definition=dict(source_glb=str(source),output_glb=str(out),model_slot=model_slot,
                        source_race_code="0201",target_race_code="0201",source_contains_body=False,
                        fit_only=True,transplant_target_body=False,slots=rows)
        if a.batch:
            # Same source/body selection, two separately prepared garment
            # domains. The second patch is further out along the same normal
            # so it represents an independent, non-intersecting layer.
            # The shared rig-only target artifact is intentional for fit-only
            # output; catalogue surfaces provide the anatomical clearance.
            first=temp/"fixture-outfit-1";second=temp/"fixture-outfit-2"
            first.mkdir();second.mkdir()
            support=first/"target-body-Chest.glb"
            support_ed=GLBEditor(source)
            for node in support_ed.js["nodes"]:
                node.pop("mesh",None);node.pop("skin",None)
            support_ed.js["meshes"]=[]
            support_ed.save(support)
            source=first/"source.glb";ed.save(source)
            other=second/"source.glb"
            ed.js["meshes"][0]["primitives"][0]["attributes"]["POSITION"]=add(
                (v+normal[selected]*.035).astype(np.float32),"VEC3",5126)
            ed.js["buffers"][0]["byteLength"]=len(ed.bin)
            ed.save(other)
            out=first/"output.glb";spec=first/"conversion.json"
            otherout=second/"output.glb";otherspec=second/"conversion.json"
            definition.update(source_glb=str(source),output_glb=str(out),
                              target_body_glbs={"Chest":str(support)})
            otherspec.write_text(json.dumps(dict(definition,source_glb=str(other),output_glb=str(otherout))))
        spec.write_text(json.dumps(definition))
        server=runtime/"solver"/"server.py"
        # When running inside the packaged interpreter, isolated mode is the
        # exact launch used by the client. Linux development uses PYTHONPATH.
        flags=["-I"] if os.name=="nt" else []
        def convert(path,output):
            proc=subprocess.run([sys.executable,*flags,"-u",str(server)],input=json.dumps(dict(id=1,method="convert",payload=dict(spec=str(path))))+"\n",
                                text=True,stdout=subprocess.PIPE,stderr=None,check=True,timeout=900)
            if len(proc.stdout.splitlines()) != 1:
                raise RuntimeError("Unexpected stdout during convert RPC: " + repr(proc.stdout[:2000]))
            reply=json.loads(proc.stdout)
            if not reply.get("ok") or reply.get("solver")!="lobofit" or reply.get("geometry_only") or not output.is_file():
                raise RuntimeError("Packaged convert smoke failed: "+str(reply))
            return reply
        reply=convert(spec,out)
        if a.batch:
            shape=reply["solve"]["authored_shape"]
            cache=Path(shape["transaction_geometry_cache"])
            index=Path(shape["transaction_input_index"])
            assert cache.is_file() and index.is_file(),shape
            peer=convert(otherspec,otherout)
            peer_shape=peer["solve"]["authored_shape"]
            assert peer_shape["transaction_geometry_cache"]==str(cache),peer_shape
            assert peer_shape["transaction_input_index"]==str(index),peer_shape
            assert not cache.exists() and not index.exists(),"Batch cache leaked after both exports"
            print("PACKAGED_LOBOFIT_MULTI_MODEL_CONVERT_OK",out.stat().st_size,otherout.stat().st_size,flush=True)
        if a.partial_slot:
            solve=reply["solve"]
            assert [row["slot"] for row in solve["support_slots"]]==[model_slot]
            assert {row["slot"] for row in solve["omitted_temporary_support"]}=={"Chest","Hands","Legs","Feet"}-{model_slot}
            assert all(not row["body_crossing_faces"] and not row["inward_vertices"] for row in solve["geometry_review"]["meshes"].values())
            assert set(reply["meshes"])=={"mesh 1.0"} and not reply["transplant"]["enabled"]
            print("PACKAGED_LOBOFIT_PARTIAL_CONVERT_OK",model_slot,out.stat().st_size)
        else:
            print("PACKAGED_LOBOFIT_CONVERT_OK",reply["solver"],out.stat().st_size)


if __name__=="__main__":
    main()
