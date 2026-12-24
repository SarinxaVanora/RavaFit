"""Exercise the installed convert RPC with a tiny, explicitly synthetic test mesh.

Uses the repository's existing rest rig and catalogue, not a cached solved
garment. The synthetic patch is an offline API fixture, never a game mod.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--runtime",type=Path,required=True)
    p.add_argument("--catalogue",type=Path,required=True)
    p.add_argument("--rig",type=Path,required=True)
    a=p.parse_args()
    runtime=a.runtime.resolve()
    sys.path[:0]=[str(runtime/"solver"),str(runtime/"rbody"),str(runtime/"b14_frozen"/"scripts")]
    import numpy as np
    from rbody_v3_loader import get_cached_rbody
    from glb_patch_legacy import GLBEditor

    lib=get_cached_rbody(a.catalogue.resolve())
    body=lib.reference("yab","Chest","Medium","0201")
    vertices,faces=body["V"],body["F"]
    tri=vertices[faces]
    normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    area=np.linalg.norm(normal,axis=1)
    normal/=np.maximum(area[:,None],1e-12)
    center=tri.mean(1)
    # A small outward plane on the back near the torso. This is deliberately
    # a new synthetic API fixture, never an inference input for a real outfit.
    score=np.linalg.norm(center-np.array([-.05,1.30,-.055]),axis=1)
    selected=np.argmin(np.where((area>1e-6)&(normal[:,2]<-.6),score,np.inf))
    if not np.isfinite(score[selected]) or normal[selected,2]>=-.6:
        raise RuntimeError("Cannot locate a suitable synthetic test surface")
    idx=faces[selected]
    v=vertices[idx]+normal[selected]*.025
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
        # Same-race same-body fixture tests actual RPC dispatch and export;
        # it cannot demonstrate cross-race correctness or animation.
        rows=[]
        for slot,variant in [("Chest","Medium"),("Hands","Short Nails"),("Legs","Watermelon Crushers A"),("Feet","Default")]:
            sel=dict(rbody=str(a.catalogue.resolve()),body="yab",variant=variant)
            rows.append(dict(slot=slot,source=dict(sel),target=dict(sel),source_race_code="0201",
                             target_race_code="0201",temporary_support=slot!="Chest"))
        out=temp/"output.glb";spec=temp/"spec.json"
        spec.write_text(json.dumps(dict(source_glb=str(source),output_glb=str(out),model_slot="Chest",
                                        source_race_code="0201",target_race_code="0201",source_contains_body=False,
                                        fit_only=True,transplant_target_body=False,slots=rows)))
        server=runtime/"solver"/"server.py"
        # When running inside the packaged interpreter, isolated mode is the
        # exact launch used by the client. Linux development uses PYTHONPATH.
        flags=["-I"] if os.name=="nt" else []
        proc=subprocess.run([sys.executable,*flags,"-u",str(server)],input=json.dumps(dict(id=1,method="convert",payload=dict(spec=str(spec))))+"\n",
                            text=True,stdout=subprocess.PIPE,stderr=None,check=True,timeout=900)
        reply=json.loads(proc.stdout.strip().splitlines()[-1])
        if not reply.get("ok") or reply.get("solver")!="lobofit" or reply.get("geometry_only") or not out.is_file():
            raise RuntimeError("Packaged convert smoke failed: "+str(reply))
        print("PACKAGED_LOBOFIT_CONVERT_OK",reply["solver"],out.stat().st_size)


if __name__=="__main__":
    main()
