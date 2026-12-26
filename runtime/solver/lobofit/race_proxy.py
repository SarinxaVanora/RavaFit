"""Construct a target-native rest proxy without changing authored mesh storage.

Only missing, verified body controls may retire. The user's original GLB
remains the source of fitting geometry, material, seams and source weights.
"""
from copy import deepcopy
from pathlib import Path
import numpy as np
from .rig import landmarks, semantic_from_rig, semantic

def _skin(glb):
    skins=glb.js.get("skins",[])
    if not skins:
        raise ValueError("Race proxy requires an exported native skeleton")
    names=list(landmarks(glb))
    if any(not name for name in names):
        raise ValueError("Race proxy has unnamed joints")
    return skins[0],names

def plan(source, target, referenced, body_names=()):
    """Use the actual source hierarchy, never name-distance or fake target bones."""
    sp=landmarks(source);tp=landmarks(target)
    mapping={}
    body_names=set(body_names)
    for name in sorted(set(referenced)):
        if name in tp:continue
        if name not in sp:raise ValueError(f"Source rig is missing referenced joint {name}")
        # The known body-control aliases include the certified IVCS/YAS controls.
        # For an unknown name, do not infer garment/cloth attachment semantics.
        try:
            if name in body_names:family=semantic_from_rig(name,sp.parents)
            elif name.startswith(("iv_","ya_")):family=semantic(name)
            else:raise ValueError("No selected-body or certified physics-control evidence")
        except ValueError as exc:
            raise ValueError(f"Cannot retire unsupported garment/attachment joint {name}") from exc
        cursor=name;seen=set()
        while cursor not in tp:
            if cursor in seen or cursor not in sp.parents:
                raise ValueError(f"No shared anatomical ancestor for {name}")
            seen.add(cursor);cursor=sp.parents[cursor]
        # Do not collapse an independent limb onto a different limb/root.
        ancestor_family=semantic_from_rig(cursor,sp.parents)
        torso={"Spine","Spine1","Spine2","Hips"}
        if ancestor_family!=family and not (ancestor_family in torso and family in torso):
            raise ValueError(f"Anatomical family conflict retiring {name} to {cursor}")
        mapping[name]=cursor
    return mapping

def build(source_path, target_path, output_path, missing_bones, export, body_names=()):
    source_path,target_path,output_path=map(Path,(source_path,target_path,output_path))
    if source_path.resolve()==output_path.resolve() or target_path.resolve()==output_path.resolve():
        raise ValueError("Race proxy may not overwrite its inputs")
    src=export.GLB(source_path);tgt=export.GLB(target_path)
    _,src_names=_skin(src);target_skin,target_names=_skin(tgt)
    missing=list(missing_bones)
    if len(set(missing))!=len(missing) or set(missing)&set(target_names):
        raise ValueError("Reported missing bones disagree with target armature")
    # Certify ALL actually weighted unavailable joints, not only the native
    # bone table (which may contain entries carrying no vertex weight).
    active=set()
    for name in src.mesh_names():
        row=src.data(name)
        if row.get("W") is None:continue
        active.update(n for i,n in enumerate(row["joint_names"]) if np.any(row["W"][:,i]>1e-8))
    mapping=plan(src,tgt,active & (set(src_names)-set(target_names)),body_names)
    ed=export.GLBEditor(source_path)
    # Only plain exported gear GLBs enter this path. Animations, arbitrary
    # node attachments or transform hierarchies require a separate retargeter.
    if ed.js.get("animations"):raise ValueError("Animated GLBs cannot be used as race proxy input")
    source_nodes=ed.js["nodes"]
    mesh_nodes={}
    for i,n in enumerate(source_nodes):
        if "mesh" in n:
            if "skin" not in n or n.get("children"):
                raise ValueError("Race proxy requires flat skinned garment mesh nodes")
            mesh_nodes[i]=deepcopy(n)
    if not mesh_nodes:raise ValueError("Race proxy has no skinned garment meshes")
    for scene in ed.js.get("scenes",[]):
        if not set(mesh_nodes).issubset(scene.get("nodes",[])):
            raise ValueError("Race proxy requires root-level mesh instances")
    # Copy the exact target skeleton plus non-joint ancestors necessary to
    # preserve its complete hierarchy and inverse binds. No source bones are
    # present in the output node tree.
    target_nodes=tgt.js["nodes"]
    parents={}
    for i,n in enumerate(target_nodes):
        for child in n.get("children",[]):
            if child in parents:raise ValueError("Ambiguous target skeleton hierarchy")
            parents[child]=i
    keep=set(target_skin["joints"])
    for j in list(keep):
        seen=set()
        while j in parents:
            if j in seen:raise ValueError("Cyclic target hierarchy")
            seen.add(j);j=parents[j];keep.add(j)
    indices={j:i for i,j in enumerate(sorted(keep))}
    nodes=[]
    for j in sorted(keep):
        node=deepcopy(target_nodes[j])
        if "mesh" in node or "skin" in node or "camera" in node:
            raise ValueError("Target joint tree contains a non-skeleton attachment")
        children=[indices[c] for c in node.get("children",[]) if c in keep]
        if children:node["children"]=children
        else:node.pop("children",None)
        nodes.append(node)
    roots=[indices[j] for j in sorted(keep) if j not in parents]
    inverse=export._clone_accessor(ed,tgt,target_skin["inverseBindMatrices"],{})
    skin=deepcopy(target_skin);skin["joints"]=[indices[j] for j in target_skin["joints"]];skin["inverseBindMatrices"]=inverse
    if "skeleton" in skin:skin["skeleton"]=indices[skin["skeleton"]]
    # Map each mesh's joint-index streams; preserve exact packed source mass.
    # Merge duplicate indices created by many-to-one retirement without
    # dropping or changing any surviving authored influence.
    dst_index={n:i for i,n in enumerate(target_names)}
    processed={}
    for _,node in mesh_nodes.items():
        old_skin=ed.js["skins"][node["skin"]]
        old_names=[source_nodes[j]["name"] for j in old_skin["joints"]]
        remap=np.array([dst_index.get(mapping.get(n,n),-1) for n in old_names],dtype=np.int64)
        mesh=ed.js["meshes"][node["mesh"]]
        for primitive in mesh["primitives"]:
            attrs=primitive["attributes"]
            pairs=[]
            for suffix in ("0","1"):
                j,w=attrs.get("JOINTS_"+suffix),attrs.get("WEIGHTS_"+suffix)
                if (j is None)!=(w is None):raise ValueError("Incomplete source skinning accessors")
                if j is not None:pairs.append((j,w))
            if not pairs:raise ValueError("Race proxy mesh is unskinned")
            key=(tuple(pairs),tuple(remap))
            if key not in processed:
                rawj=np.hstack([ed.accessor(j) for j,w in pairs]).astype(np.int64)
                raww=np.hstack([ed.accessor(w) for j,w in pairs])
                if np.any(rawj<0) or np.any(rawj>=len(remap)) or not np.isfinite(raww).all() or np.any(raww<0):raise ValueError("Invalid source skin")
                mapped=remap[rawj]
                if np.any((mapped<0)&(raww>0)):raise ValueError("Unmapped weighted native joint")
                mapped[raww==0]=0
                vals=raww.astype(np.float64)
                for a in range(vals.shape[1]):
                    for b in range(a+1,vals.shape[1]):
                        hit=(mapped[:,a]==mapped[:,b])&(vals[:,a]>0)&(vals[:,b]>0)
                        vals[hit,a]+=vals[hit,b];vals[hit,b]=0
                mapped[vals==0]=0
                result=[]
                for i,(j,w) in enumerate(pairs):
                    part=slice(i*4,i*4+4)
                    jd=ed.accessor(j).dtype;wd=ed.accessor(w).dtype
                    if mapped[:,part].max(initial=0)>np.iinfo(jd).max:jd=np.dtype("<u2")
                    jnew=_append(ed,j,mapped[:,part].astype(jd),5123 if jd.itemsize==2 else 5121)
                    if np.issubdtype(wd,np.integer) and vals[:,part].max(initial=0)>np.iinfo(wd).max:raise ValueError("Merged weights exceed native capacity")
                    wnew=_append(ed,w,vals[:,part].astype(wd))
                    result.append((jnew,wnew))
                processed[key]=result
            for i,(j,w) in enumerate(processed[key]):
                attrs["JOINTS_"+str(i)]=j;attrs["WEIGHTS_"+str(i)]=w
        node["skin"]=0
        nodes.append(node);roots.append(len(nodes)-1)
    ed.js["nodes"]=nodes;ed.js["skins"]=[skin]
    for scene in ed.js.get("scenes",[]):scene["nodes"]=roots.copy()
    ed.js["buffers"][0]["byteLength"]=len(ed.bin)
    ed.save(output_path)
    proxy=export.GLB(output_path)
    # Audit original immutable storage and exact merged skin field; this is
    # also repeated by restore_meshes before final fitting outputs.
    from .native_bridge import validate_proxy_skin
    for name in src.mesh_names():
        a,b=src.data(name),proxy.data(name)
        if (not np.array_equal(a["V"],b["V"]) or not np.array_equal(a["F"],b["F"])
            or not np.array_equal(a.get("UV"),b.get("UV"))):
            raise ValueError(f"Race proxy changed authored geometry: {name}")
        validate_proxy_skin(a,b,mapping,name)
    return {"bone_map":mapping,"unweighted_missing_bones":sorted(set(missing)-active),"target_joints":len(target_names),"source_joints":len(src_names)}

def _append(editor, old_index, values, component=None):
    while len(editor.bin)%4:editor.bin.append(0)
    offset=len(editor.bin);raw=np.ascontiguousarray(values).tobytes()
    editor.bin.extend(raw)
    editor.js["bufferViews"].append({"buffer":0,"byteOffset":offset,"byteLength":len(raw),"target":34962})
    accessor=deepcopy(editor.js["accessors"][old_index])
    for key in ("min","max","sparse"):accessor.pop(key,None)
    accessor["bufferView"]=len(editor.js["bufferViews"])-1;accessor["byteOffset"]=0
    if component is not None:accessor["componentType"]=component
    editor.js["accessors"].append(accessor)
    return len(editor.js["accessors"])-1

def refine_retired(original, final, baseline, names, mapping, cache, capacity, sampler, target, faces):
    """Replace only retired weight mass with local target-native support.

    Surviving authored weights are exact. If no compatible local donor exists
    or a novel donor would exceed the real influence capacity, use the exact
    shared ancestor established in the preflight instead. Keep coincident
    authored boundary weights stable and accept changes only if target native
    sampled motion is no worse than the ancestor baseline.
    """
    from .seams import boundary_edges
    from .motion_skin import pose_probes, posed
    from surface_distance import crossed_faces
    from .rig import semantic_from_rig
    W=np.asarray(original["W"],dtype=float);P=np.asarray(final,dtype=float)
    old=list(original["joint_names"]);names=list(names);index={n:i for i,n in enumerate(names)}
    retired=[(j,n,index[mapping[n]]) for j,n in enumerate(old) if n in mapping and W[:,j].any()]
    if not retired:return baseline,{"enabled":False}
    fresh=np.zeros_like(baseline)
    for j,n in enumerate(old):
        if n in index:fresh[:,index[n]]+=W[:,j]
    affected=np.flatnonzero(W[:,[j for j,_,_ in retired]].sum(1)>1e-8)
    if not len(affected):return baseline,{"enabled":False}
    # Exact source-supported joins retain the stable ancestry transfer.
    boundary=np.unique(boundary_edges(original))
    if len(boundary):
        _,raw=np.unique(original["V"].astype(np.float32),axis=0,return_inverse=True)
        affected=affected[~np.isin(raw[affected],raw[boundary])]
    if not len(affected):return baseline,{"enabled":False,"reason":"boundary authority"}
    donors,dist=sampler(P[affected],cache,baseline[affected],names)
    if not np.isfinite(donors).all() or not np.isfinite(dist).all():raise ValueError("Invalid local target support")
    families={}
    parents=landmarks(target).parents
    for i,n in enumerate(names):
        try:families[i]=semantic_from_rig(n,parents)
        except ValueError:pass
    candidate=baseline.copy()
    for k,row in enumerate(affected):
        # Very distant witnesses cannot prove local garment attachment.
        if dist[k]>.025:continue
        result=fresh[row].copy()
        for col,n,ancestor in retired:
            mass=W[row,col]
            if mass<=1e-12:continue
            family=families.get(ancestor)
            allowed=[i for i,name in enumerate(cache["names"]) if name in index
                     and families.get(index[name])==family and donors[k,i]>1e-8]
            rank=sorted(allowed,key=lambda i:(-donors[k,i],i))
            chosen=[i for i in rank if result[index[cache["names"][i]]]>1e-8]
            novel=[i for i in rank if result[index[cache["names"][i]]]<=1e-8]
            # Reserve slots for every subsequent absent source influence.
            pending=sum(W[row,j]>1e-8 for j,_,_ in retired if j>col)
            spare=max(0,capacity-int(np.count_nonzero(result>1e-8))-pending)
            chosen+=novel[:spare]
            if not chosen:
                result[ancestor]+=mass;continue
            blend=np.asarray([donors[k,i] for i in chosen],float);blend/=blend.sum()
            for i,value in zip(chosen,blend):result[index[cache["names"][i]]]+=mass*value
        if np.count_nonzero(result>1e-8)>capacity or not np.isclose(result.sum(),W[row].sum(),atol=1e-7):continue
        candidate[row]=result
    changed=np.flatnonzero(np.abs(candidate-baseline).sum(1)>2/255)
    if not len(changed):return baseline,{"enabled":False,"reason":"ancestry already matches local target"}
    # Only actual target support can certify the non-boundary proposal.
    tv,tf,tw=cache["target_surface_V"],cache["target_surface_F"],cache["target_surface_W"]
    if cache["names"]!=names:raise ValueError("Target native skin order mismatch")
    before=after=0;probes=0
    for bone,pivot,cols,R,offset in pose_probes(target,names):
        if not np.any(tw[:,cols]>1e-7) or not np.any((candidate[:,cols]-baseline[:,cols])!=0):continue
        body=posed(tv,tw,pivot,cols,R,offset)[tf]
        a=posed(P,baseline,pivot,cols,R,offset)[faces];b=posed(P,candidate,pivot,cols,R,offset)[faces]
        n0=len(crossed_faces(a,body));n1=len(crossed_faces(b,body))
        before+=n0;after+=n1;probes+=1
        if n1>n0:return baseline,{"enabled":False,"reason":"target motion rejected local donor","probe":bone}
    if not probes or after>=before:return baseline,{"enabled":False,"reason":"no improved target motion witness"}
    return candidate,{"enabled":True,"affected_vertices":int(len(changed)),"pose_probes":probes,"crossings_before":before,"crossings_after":after}
