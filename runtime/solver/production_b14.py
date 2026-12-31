from __future__ import annotations

import copy
import math
import re
import sys
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial import cKDTree
import trimesh

_MODULE_DIR = Path(__file__).resolve().parent
# Usually lives under Runtime/solver, but tolerate a developer copy in Runtime.
RUNTIME_ROOT = _MODULE_DIR.parent if _MODULE_DIR.name.casefold() == "solver" else _MODULE_DIR
RBODY_TOOLS = RUNTIME_ROOT / "rbody"
B14_SCRIPTS = RUNTIME_ROOT / "b14_frozen" / "scripts"
for p in (RBODY_TOOLS, B14_SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from rbody_v3_loader import get_cached_rbody
from rbody_b14_adapter import collect_body_pairs, build_dense_source_proxy
from surface_distance import closest_surface
from body_rig_audit import compare_body_rig_audits

# Native GLB read/write and rig helpers retained for compatibility.
from ffxiv_lobofit import GLB, skeleton_global_positions
from glb_patch_legacy import GLBEditor, compute_tangents
from multi_primitive_glb import ProductionGLB, mesh_domains, aggregate_mesh_data

# Native export uses the full multi-primitive GLB view.
GLB = ProductionGLB

# Compatibility module name: native export helpers only; geometry is owned by lobofit.authored_driver.
PRODUCTION_REVISION = "1.2.26-authored-universal"


def runtime_self_test() -> dict[str, object]:
    result={"native_export_helpers":True}
    result["race_skeleton_retarget_math"]=_race_retarget_math_self_test()
    return result

_MESH_RE = re.compile(r"^mesh\s+(?P<mesh>\d+)(?:[.-](?P<sub>\d+))?$", re.IGNORECASE)
_SLOT_SUFFIX = {
    "_top.mdl": "Chest",
    "_dwn.mdl": "Legs",
    "_glv.mdl": "Hands",
    "_sho.mdl": "Feet",
}
_ACCESSORY_SUFFIX = {
    "_ear.mdl": "Earrings",
    "_nek.mdl": "Necklace",
    "_wrs.mdl": "Wrists",
    "_rir.mdl": "Right Ring",
    "_ril.mdl": "Left Ring",
}


def _normalise_material(name: str) -> str:
    return str(name or "").replace("\\", "/").strip().casefold()


_BODY_PACKAGE_MATERIAL_RE = re.compile(r"(?:^|/)mt_c\d{4}b(?P<body>\d{4})_(?P<name>[^/]+?)\.mtrl$")


def _body_package_material_key(material: str | None) -> tuple[str, str] | None:
    """Canonical body-package material identity, ignoring the race prefix only."""
    value=_normalise_material(material)
    match=_BODY_PACKAGE_MATERIAL_RE.search(value)
    if match is None:return None
    return match.group("body"),match.group("name")


def _material_matches_body_package(material: str | None, body_materials: set[str]) -> bool:
    value=_normalise_material(material)
    if value in body_materials:return True
    key=_body_package_material_key(value)
    if key is None:return False
    return any(_body_package_material_key(candidate)==key for candidate in body_materials)


def _is_obvious_embedded_body_material(material: str | None) -> bool:
    value = _normalise_material(material)
    marker = value.rfind("/mt_c")
    if marker < 0:
        marker = value.find("mt_c")
    if marker < 0:
        return False
    tail = value[marker + (1 if value[marker] == "/" else 0):]
    return len(tail) >= 14 and tail.startswith("mt_c") and tail[4:8].isdigit() and tail[8] == "b" and tail[9:13].isdigit()


def _embedded_body_reference(glb: GLB, slot: str, rig_joint_names: list[str]):
    rows=[];materials=set();records=[];base=0
    target_index={name:i for i,name in enumerate(rig_joint_names)}
    for name in glb.mesh_names():
        if not name:
            continue
        try:
            data=glb.data(name)
        except Exception:
            continue
        material=_normalise_material(data.get("material"))
        if not _is_obvious_embedded_body_material(material):
            continue
        V=np.asarray(data.get("V"),dtype=np.float64);F=np.asarray(data.get("F"),dtype=np.int64)
        if not len(V) or not len(F):
            continue
        UV=data.get("UV");N=data.get("N")
        if UV is None or len(UV)!=len(V):
            raise ValueError(f"Embedded body support mesh {name!r} has no usable UV data.")
        if N is None or len(N)!=len(V):
            raise ValueError(f"Embedded body support mesh {name!r} has no usable normal data.")
        source_names=list(data.get("joint_names") or [])
        source_weights=np.asarray(data.get("W"),dtype=np.float64)
        if source_weights.ndim!=2 or source_weights.shape[0]!=len(V):
            raise ValueError(f"Embedded body support mesh {name!r} has no usable skin weights.")
        W=np.zeros((len(V),len(rig_joint_names)),dtype=np.float64)
        for source_index,bone_name in enumerate(source_names):
            target=target_index.get(bone_name)
            if target is not None and source_index<source_weights.shape[1]:
                W[:,target]+=source_weights[:,source_index]
        total=W.sum(axis=1,keepdims=True)
        good=total[:,0]>1e-12
        if not np.all(good):
            raise ValueError(f"Embedded body support mesh {name!r} has {int(np.count_nonzero(~good))} vertices with no weights in the resolved rig.")
        W/=total
        rows.append((V,F+base,np.asarray(UV,dtype=np.float64),np.asarray(N,dtype=np.float64),W))
        records.append({"mesh_name":name,"material":material,"vertex_offset":base,"vertex_count":int(len(V)),"index_count":int(len(F)*3)})
        materials.add(material);base+=len(V)
    if not rows:
        available=set()
        for name in glb.mesh_names():
            if not name:
                continue
            try:
                available.add(_normalise_material(glb.data(name).get("material")))
            except Exception:
                continue
        raise ValueError(f"The selected {slot} source-support model contains no usable embedded body surface (mt_c####b####). Model materials were {sorted(available)}.")
    return {
        "V":np.vstack([row[0] for row in rows]),
        "F":np.vstack([row[1] for row in rows]),
        "UV":np.vstack([row[2] for row in rows]),
        "N":np.vstack([row[3] for row in rows]),
        "W":np.vstack([row[4] for row in rows]),
        "joint_names":list(rig_joint_names),
        "slot":slot,
        "mesh_records":records,
    },materials


def _embedded_body_materials(glb: GLB) -> set[str]:
    """Return body-material identities actually present in the outfit without using their geometry as fit support."""
    materials:set[str]=set()
    for name in glb.mesh_names():
        if not name:
            continue
        try:
            data=glb.data(name)
        except Exception:
            continue
        material=_normalise_material(data.get("material"))
        if not _is_obvious_embedded_body_material(material):
            continue
        V=np.asarray(data.get("V"),dtype=np.float64);F=np.asarray(data.get("F"),dtype=np.int64)
        if len(V) and len(F):
            materials.add(material)
    return materials


def _model_slot(game_path: str) -> str:
    p = str(game_path or "").replace("\\", "/").casefold()
    for suffix, slot in _SLOT_SUFFIX.items():
        if p.endswith(suffix):
            return slot
    raise ValueError(f"Could not determine XIV equipment slot from model path: {game_path}")


def _accessory_container_slot(game_path: str) -> str | None:
    p = str(game_path or "").replace("\\", "/").casefold()
    for suffix, slot in _ACCESSORY_SUFFIX.items():
        if p.endswith(suffix):
            return slot
    return None


def _resolve_output_policy(spec: dict[str, Any], source_contains_body: bool) -> tuple[bool, bool, str | None]:
    """Resolve body output authority from the authored source, not garment coverage.

    A target-body region may only be transplanted when the source asset actually contains that
    body region.  This makes complete source omission authoritative (for example, fully enclosed
    boots with no authored foot geometry) while leaving partial hidden-region suppression to the
    topology-based source-body suppression pass.
    """
    accessory_slot = _accessory_container_slot(str(spec.get("game_path") or ""))
    fit_only = bool(spec.get("fit_only", False)) or accessory_slot is not None
    requested_transplant = bool(spec.get("transplant_target_body", source_contains_body)) and bool(source_contains_body)
    return fit_only, False if fit_only else requested_transplant, accessory_slot


_PAIR_CACHE_LIMIT = 8
_PAIR_CACHE: OrderedDict[tuple[Any, ...], tuple[Any, ...]] = OrderedDict()


def _node_local_matrix(node: dict[str, Any]) -> np.ndarray:
    if "matrix" in node:
        return np.asarray(node["matrix"], dtype=np.float64).reshape(4, 4).T
    t=np.asarray(node.get("translation",[0.0,0.0,0.0]),dtype=np.float64)
    q=np.asarray(node.get("rotation",[0.0,0.0,0.0,1.0]),dtype=np.float64)
    sc=np.asarray(node.get("scale",[1.0,1.0,1.0]),dtype=np.float64);x,y,z,w=q
    R=np.asarray([
        [1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
        [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
        [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)],
    ],dtype=np.float64)
    M=np.eye(4,dtype=np.float64);M[:3,:3]=R@np.diag(sc);M[:3,3]=t;return M


def _skinned_joint_names(glb: GLB) -> list[str]:
    names: list[str] = []
    seen: set[str] = set()
    nodes=glb.js.get("nodes",[])
    for skin in glb.js.get("skins",[]):
        for joint in skin.get("joints",[]):
            name=str(nodes[int(joint)].get("name","") or "")
            if name and name not in seen:
                seen.add(name);names.append(name)
    return names


def _global_joint_matrices(glb: GLB, joint_names: list[str]) -> dict[str, np.ndarray]:
    parents={}
    for i,node in enumerate(glb.js.get("nodes",[])):
        for child in node.get("children",[]):parents[int(child)]=i
    cache={}
    def glob(index: int) -> np.ndarray:
        if index in cache:return cache[index]
        M=_node_local_matrix(glb.js["nodes"][index]);M=glob(parents[index])@M if index in parents else M;cache[index]=M;return M
    by_name={node.get("name",""):i for i,node in enumerate(glb.js.get("nodes",[])) if node.get("name")}
    return {name:glob(by_name[name]) for name in joint_names if name in by_name}


def _race_retarget_context(spec: dict[str, Any], joint_names: list[str]) -> dict[str, Any] | None:
    if not bool(spec.get("race_skeleton_retarget")):return None
    source_rest_path=spec.get("source_rest_glb")
    if not source_rest_path:raise ValueError("Race skeleton retarget requested without source_rest_glb")
    source_rest_path=Path(source_rest_path).resolve();target_rest_path=Path(spec["source_glb"]).resolve()
    if not source_rest_path.exists():raise FileNotFoundError(source_rest_path)
    source_rest=GLB(source_rest_path);target_rest=GLB(target_rest_path)

    # Include joints used by every garment mesh, including cloth and IVCS joints.
    source_skin_names=_skinned_joint_names(source_rest);target_skin_names=set(_skinned_joint_names(target_rest))
    common_names=[name for name in source_skin_names if name in target_skin_names]
    source_mats=_global_joint_matrices(source_rest,common_names);target_mats=_global_joint_matrices(target_rest,common_names)
    transforms={};singular=[]
    for name in common_names:
        src=source_mats.get(name);tgt=target_mats.get(name)
        if src is None or tgt is None:continue
        try:transforms[name]=tgt@np.linalg.inv(src)
        except np.linalg.LinAlgError:singular.append(name)
    if not transforms:raise ValueError("Source and target race skeletons expose no common invertible skinned joints")

    requested=list(dict.fromkeys(str(name) for name in joint_names if name))
    # Both directly exported target rigs and remapped target-native proxies
    # may contain additional joints absent from the source skin table. Such
    # target-only joints cannot have source skin influences and therefore do
    # not need a source-to-target rest transform. A null remapping dictionary
    # means the model required no bone retirement, not that both rigs are
    # identical. Keep rejecting unknown names and unresolved shared joints.
    source_skin_set=set(source_skin_names)
    target_only=[name for name in requested if name in target_skin_names and name not in source_skin_set]
    missing=[name for name in requested if name not in transforms and name not in target_only]
    if missing:
        shown=", ".join(missing[:12]);remainder=f" (+{len(missing)-12} more)" if len(missing)>12 else ""
        raise ValueError(f"Race skeleton retarget cannot resolve {len(missing)} required source joint(s) in both rest skeletons: {shown}{remainder}")
    requested_common=[name for name in requested if name in transforms]
    shift=np.zeros(0,dtype=np.float64)
    if requested_common:
        source_pos,_,_=skeleton_global_positions(source_rest,requested_common);target_pos,_,_=skeleton_global_positions(target_rest,requested_common)
        shift=np.linalg.norm(target_pos-source_pos,axis=1)
    return {
        "transforms":transforms,
        "source_race_code":str(spec.get("source_race_code") or ""),"target_race_code":str(spec.get("target_race_code") or ""),
        "joint_count":int(len(transforms)),"requested_joint_count":int(len(requested)),
        "missing_joint_count":int(len(missing)),"missing_joints":missing[:32],"singular_joint_count":int(len(singular)),
        "target_only_joint_count":len(target_only),"target_only_joints":target_only[:32],
        "joint_shift_p50_mm":float(np.percentile(shift,50)*1000.0) if len(shift) else 0.0,
        "joint_shift_p95_mm":float(np.percentile(shift,95)*1000.0) if len(shift) else 0.0,
        "joint_shift_max_mm":float(np.max(shift)*1000.0) if len(shift) else 0.0,
    }


def _retarget_points_by_skin(points: np.ndarray, weights: np.ndarray, joint_names: list[str], context: dict[str, Any]) -> np.ndarray:
    P=np.asarray(points,dtype=np.float64);W=np.asarray(weights,dtype=np.float64)
    if W.shape!=(len(P),len(joint_names)):raise ValueError(f"Skeleton retarget weights {W.shape} do not match points/joints {(len(P),len(joint_names))}")
    out=np.zeros_like(P);mass=np.zeros(len(P),dtype=np.float64);transforms=context["transforms"]
    for column,name in enumerate(joint_names):
        w=W[:,column]
        if not np.any(w>1e-12):continue
        M=transforms.get(name)
        if M is None:continue
        mapped=P@M[:3,:3].T+M[:3,3];out+=w[:,None]*mapped;mass+=w
    missing=mass<1.0-1e-8
    if np.any(missing):out[missing]+=(1.0-mass[missing])[:,None]*P[missing]
    good=mass>1e-12
    out[~good]=P[~good]
    return out


def _retarget_normals_by_skin(normals: np.ndarray, weights: np.ndarray, joint_names: list[str], context: dict[str, Any]) -> np.ndarray:
    N=np.asarray(normals,dtype=np.float64);W=np.asarray(weights,dtype=np.float64);out=np.zeros_like(N);mass=np.zeros(len(N),dtype=np.float64)
    for column,name in enumerate(joint_names):
        w=W[:,column]
        if not np.any(w>1e-12):continue
        M=context["transforms"].get(name)
        if M is None:continue
        try:A=np.linalg.inv(M[:3,:3]).T
        except np.linalg.LinAlgError:A=M[:3,:3]
        out+=w[:,None]*(N@A.T);mass+=w
    missing=mass<1.0-1e-8
    if np.any(missing):out[missing]+=(1.0-mass[missing])[:,None]*N[missing]
    norm=np.linalg.norm(out,axis=1,keepdims=True);return out/np.maximum(norm,1e-12)


def _race_retarget_math_self_test() -> bool:
    points=np.asarray([[1.0,0.0,0.0],[0.0,1.0,0.0],[1.0,1.0,0.0]],dtype=np.float64)
    weights=np.asarray([[1.0,0.0],[0.0,1.0],[0.25,0.75]],dtype=np.float64)
    first=np.eye(4,dtype=np.float64);first[:3,3]=[2.0,0.0,0.0]
    second=np.eye(4,dtype=np.float64);second[:3,3]=[0.0,-4.0,0.0]
    context={"transforms":{"a":first,"b":second}}
    mapped=_retarget_points_by_skin(points,weights,["a","b"],context)
    expected=np.asarray([[3.0,0.0,0.0],[0.0,-3.0,0.0],[1.5,-2.0,0.0]],dtype=np.float64)
    if not np.allclose(mapped,expected,rtol=0.0,atol=1e-12):
        raise RuntimeError("Race skeleton retarget point blend changed unexpectedly.")
    normals=_retarget_normals_by_skin(np.asarray([[0.0,0.0,1.0]]*3,dtype=np.float64),weights,["a","b"],context)
    if not np.all(np.isfinite(normals)) or not np.allclose(np.linalg.norm(normals,axis=1),1.0,atol=1e-12):
        raise RuntimeError("Race skeleton retarget normal blend produced an invalid frame.")
    return True


def _retarget_reference(ref: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    out=copy.deepcopy(ref);names=list(out["joint_names"]);W=np.asarray(out["W"],dtype=np.float64)
    out["V"]=_retarget_points_by_skin(out["V"],W,names,context)
    if out.get("N") is not None:out["N"]=_retarget_normals_by_skin(out["N"],W,names,context)
    return out


def _rig_names_from_loaded_glb(glb: GLB, mesh_name: str | None = None) -> list[str]:
    """Read rig names without reparsing the source GLB."""
    js=glb.js;mi=None
    if mesh_name is not None:
        for i,m in enumerate(js.get("meshes",[])):
            if m.get("name")==mesh_name:mi=i;break
        if mi is None:raise KeyError(f"No mesh {mesh_name!r}")
    node=None
    for n in js.get("nodes",[]):
        if "skin" not in n or "mesh" not in n:continue
        if mi is None or n["mesh"]==mi:node=n;break
    if node is None:raise ValueError("No skinned mesh found in rig GLB")
    skin=js["skins"][node["skin"]];return [js["nodes"][joint].get("name","") for joint in skin["joints"]]


def _rbody_stamp(path: str) -> tuple[str,int,int]:
    resolved=Path(path).resolve();stat=resolved.stat();return str(resolved),int(stat.st_size),int(stat.st_mtime_ns)


def _pair_cache_key(spec: dict[str, Any], names: list[str]) -> tuple[Any, ...]:
    rows=[]
    top_source_mode=str(spec.get("source_body_mode") or "rbody").casefold()
    source_body_glbs=spec.get("source_body_glbs") or {}
    for row in spec["slots"]:
        target_path=str(Path(row["target"]["rbody"]).resolve())
        source_mode=str(row.get("source_mode") or top_source_mode).casefold()
        if source_mode=="embedded":
            source_stamp=("embedded",_rbody_stamp(str(Path(spec["source_glb"]).resolve())),str(row.get("source_race_code") or ""))
        elif source_mode=="vanilla":
            source_body_glb=source_body_glbs.get(str(row["slot"]))
            if not source_body_glb:
                raise ValueError(f"Vanilla {row['slot']} source support is missing from source_body_glbs.")
            source_stamp=("vanilla",_rbody_stamp(str(Path(source_body_glb).resolve())),str(row.get("source_race_code") or ""))
        else:
            source=row.get("source") or {}
            source_path=str(Path(source["rbody"]).resolve())
            source_stamp=(_rbody_stamp(source_path),str(source.get("body") or ""),str(source.get("variant") or ""),str(row.get("source_race_code",row.get("race_code")) or ""),str(row.get("source_support_surface") or "body"))
        rows.append((
            str(row["slot"]),
            source_stamp,
            _rbody_stamp(target_path),str(row["target"]["body"]),str(row["target"]["variant"]),str(row.get("target_race_code",row.get("race_code")) or ""),str(row.get("target_support_surface") or "body"),bool(row.get("cross_sex_smallclothes_bridge")),
        ))
    retarget_stamp=None
    if bool(spec.get("race_skeleton_retarget")):
        source_rest=spec.get("source_rest_glb")
        target_rest=spec.get("source_glb")
        retarget_stamp=(
            _rbody_stamp(source_rest) if source_rest else None,
            _rbody_stamp(target_rest) if target_rest else None,
            str(spec.get("source_race_code") or ""),
            str(spec.get("target_race_code") or ""),
        )
    source_outfit_stamp=None
    if any(str(row.get("source_mode") or top_source_mode).casefold() in ("vanilla","rbody") for row in spec["slots"]):
        source_glb=spec.get("source_glb")
        source_outfit_stamp=_rbody_stamp(str(Path(source_glb).resolve())) if source_glb else None
    return tuple(names),tuple(rows),retarget_stamp,source_outfit_stamp


def _strict_macro_body_surface(ref: dict[str,Any]) -> tuple[dict[str,Any],dict[str,Any]]:
    """Return the broad anatomical surface that should shape clothing in the strict B14 lane.

    RBODY body payloads can contain small local detail meshes (pubic detail, nails, claws, etc.) that
    intentionally reuse parts of the body UV atlas.  They are useful collision/detail geometry, but
    feeding them into the historical UV correspondence makes those duplicate UVs compete with the
    actual macro body and can throw garment anchors across limbs.  Select the material group with the
    broadest spatial coverage and keep every record using that material.  This is geometry/material
    driven and has no body-, slot-, or outfit-specific names.
    """
    records=list(ref.get('mesh_records') or [])
    V=np.asarray(ref.get('V'),dtype=np.float64)
    if not records or V.ndim!=2 or V.shape[1]!=3:
        return ref,{"enabled":False,"reason":"no mesh records","selected_records":len(records)}
    groups:dict[str,list[dict[str,Any]]]={}
    for rec in records:
        material=_normalise_material(rec.get('material'))
        groups.setdefault(material,[]).append(rec)
    scored=[]
    for material,recs in groups.items():
        ids=[]
        for rec in recs:
            a=int(rec.get('vertex_offset',0));b=a+int(rec.get('vertex_count',0))
            if 0<=a<b<=len(V):ids.append(np.arange(a,b,dtype=np.int64))
        if not ids:continue
        ids=np.concatenate(ids);pts=V[ids];extent=np.ptp(pts,axis=0);bbox=float(np.prod(np.maximum(extent,1e-6)))
        # Broad coverage is primary; vertex count only breaks near-ties without favouring tiny dense detail.
        scored.append((bbox,int(len(ids)),material,recs,ids,extent))
    if not scored:
        return ref,{"enabled":False,"reason":"no valid material geometry","selected_records":len(records)}
    bbox,_,material,recs,ids,extent=max(scored,key=lambda row:(row[0],row[1]))
    # Rebuild the selected material group into one compact indexed surface.
    out={key:value for key,value in ref.items() if key not in {'V','F','UV','N','W','mesh_records'}}
    chunks=[];faces=[];new_records=[];base=0
    F0=np.asarray(ref.get('F'),dtype=np.int64)
    for rec in recs:
        a=int(rec.get('vertex_offset',0));vc=int(rec.get('vertex_count',0));b=a+vc
        if vc<=0 or not (0<=a<b<=len(V)):continue
        fo=int(rec.get('face_offset',0));fc=int(rec.get('face_count',int(rec.get('index_count',0))//3))
        localF=F0[fo:fo+fc]-a
        if len(localF) and (int(localF.min())<0 or int(localF.max())>=vc):
            continue
        chunks.append((a,b));faces.append(localF+base)
        nr=dict(rec);nr['vertex_offset']=base;nr['face_offset']=sum(int(x.get('face_count',0)) for x in new_records);nr['face_count']=int(len(localF));nr['index_count']=int(len(localF)*3);new_records.append(nr);base+=vc
    if not chunks:
        return ref,{"enabled":False,"reason":"selected material had no usable indexed records","selected_material":material}
    for key in ('V','UV','N','W'):
        arr=np.asarray(ref.get(key))
        out[key]=np.vstack([arr[a:b] for a,b in chunks]) if arr.ndim==2 else np.concatenate([arr[a:b] for a,b in chunks])
    out['F']=np.vstack(faces) if faces else np.empty((0,3),dtype=np.int64);out['mesh_records']=new_records
    # MDL storage can contain thousands of unreferenced/dead vertices. Historical B14 consumed the
    # rendered/indexed topology, so compact the macro body to triangle-referenced vertices here too.
    if len(out['F']):
        ids=np.unique(out['F'].reshape(-1));remap=np.full(len(out['V']),-1,dtype=np.int64);remap[ids]=np.arange(len(ids),dtype=np.int64)
        for key in ('V','UV','N','W'):out[key]=np.asarray(out[key])[ids].copy()
        out['F']=remap[out['F']]
        out['mesh_records']=[{'mesh_index':int(new_records[0].get('mesh_index',0)),'material':material,'vertex_offset':0,'vertex_count':int(len(ids)),'index_count':int(len(out['F'])*3),'face_offset':0,'face_count':int(len(out['F']))}]
    return out,{"enabled":True,"mode":"broadest-material-spatial-coverage+indexed","selected_material":material,"selected_records":len(new_records),"input_records":len(records),"selected_vertices":int(len(out['V'])),"bbox_volume":bbox,"extent":extent.tolist()}


def _strict_uv_map(SV: np.ndarray, SUV: np.ndarray, SN: np.ndarray, SW: np.ndarray, TV: np.ndarray, TUV: np.ndarray, TN: np.ndarray, TW: np.ndarray) -> tuple[np.ndarray,np.ndarray,dict[str,Any]]:
    """Historical k=12 UV map with a narrow rig-space ambiguity repair for duplicated UV islands."""
    tree=cKDTree(TUV);dist,idx=tree.query(SUV,k=min(12,len(TV)));dist=dist if dist.ndim>1 else dist[:,None];idx=idx if idx.ndim>1 else idx[:,None]
    ww=1.0/(dist*dist+1e-7);ww/=np.maximum(ww.sum(axis=1,keepdims=True),1e-12)
    Y=np.sum(TV[idx]*ww[:,:,None],axis=1);NT=np.sum(TN[idx]*ww[:,:,None],axis=1);NT/=np.maximum(np.linalg.norm(NT,axis=1,keepdims=True),1e-12)
    target_weights=np.sum(TW[idx]*ww[:,:,None],axis=1);target_weights=np.maximum(target_weights,0.0);target_weights/=np.maximum(target_weights.sum(axis=1,keepdims=True),1e-12)
    exact_weight_correspondence=bool(SW.shape==TW.shape and SUV.shape==TUV.shape and np.max(np.abs(SUV-TUV),initial=0.0)<=1e-10)
    if exact_weight_correspondence:target_weights=TW.copy()
    repaired=np.zeros(len(SV),dtype=bool)
    if SW.ndim==2 and TW.ndim==2 and SW.shape[1]==TW.shape[1] and SW.shape[1]>0:
        align=np.einsum('nk,nqk->nq',SW,TW[idx]);spread=np.max(align,axis=1)-np.min(align,axis=1)
        wr=ww*np.square(.05+np.maximum(align,0.0));wr/=np.maximum(wr.sum(axis=1,keepdims=True),1e-12)
        Yr=np.sum(TV[idx]*wr[:,:,None],axis=1);NTr=np.sum(TN[idx]*wr[:,:,None],axis=1);NTr/=np.maximum(np.linalg.norm(NTr,axis=1,keepdims=True),1e-12)
        target_weights_r=np.sum(TW[idx]*wr[:,:,None],axis=1);target_weights_r=np.maximum(target_weights_r,0.0);target_weights_r/=np.maximum(target_weights_r.sum(axis=1,keepdims=True),1e-12)
        delta=np.linalg.norm(Yr-Y,axis=1);base_disp=np.linalg.norm(Y-SV,axis=1);rig_disp=np.linalg.norm(Yr-SV,axis=1)
        # Only repair candidates where UV-near vertices have radically different rig identity and the
        # rig-consistent interpolation removes a large implausible jump. Ordinary historical mapping
        # (including the successful Rue chest case) remains byte-for-byte on the pure UV formula.
        repaired=(spread>.75)&(delta>.020)&(base_disp>.060)&(rig_disp<base_disp*.50)
        if np.any(repaired):
            Y[repaired]=Yr[repaired];NT[repaired]=NTr[repaired]
            if not exact_weight_correspondence:target_weights[repaired]=target_weights_r[repaired]
    return Y,NT,{"rig_ambiguity_repaired_vertices":int(np.count_nonzero(repaired)),"rig_ambiguity_max_correction_mm":float(np.max(np.linalg.norm(Yr-Y,axis=1))*1000.0) if 'Yr' in locals() and len(Yr) else 0.0,"_target_weight_correspondence":target_weights}


def _adapter_layer_contract(pairs, base_cache, p95):
    """Keep the adapter correspondence for incompatible UVs and fit layers together.

    X and Y must refer to the same indexed source topology. The untouched
    target remains separate for collision and weight queries.
    """
    out = dict(base_cache)
    out["_ravafit_strict_b14_contract"] = False
    out["_ravafit_strict_b14_report"] = {
        "enabled": False, "reason": f"body UV layouts are incompatible (p95={p95:.6f})"}
    if any(s.get("_cross_sex_smallclothes_bridge") or t.get("_cross_sex_smallclothes_bridge")
           for s, t in pairs):
        return out
    x = np.asarray(out.get("X", []))
    y = np.asarray(out.get("Y", []))
    if (x.shape != y.shape or x.ndim != 2 or x.shape[1] != 3 or not np.isfinite(y).all()
            or not np.array_equal(x, out.get("source_surface_V"))):
        return out
    for role in ("source", "target"):
        v = np.asarray(out.get(role + "_surface_V", []))
        f = np.asarray(out.get(role + "_surface_F", []))
        if (v.ndim != 2 or v.shape[1] != 3 or f.ndim != 2 or f.shape[1] != 3
                or not len(f) or f.min() < 0 or f.max() >= len(v) or not np.isfinite(v).all()):
            return out
    for role in ("source", "target"):
        for key in ("_surface_V", "_surface_F"):
            out["_ravafit_strict_" + role + key] = out[role + key]
    out["_ravafit_strict_b14_contract"] = True
    out["_ravafit_strict_b14_report"] = {
        "enabled": True, "mode": "adapter-correspondence-on-source-topology",
        "uv_nearest_p95": float(p95), "slot_count": len(pairs), "vertices": len(x)}
    return out


def _apply_strict_historical_uv_contract(pairs: list[tuple[dict[str,Any],dict[str,Any]]], base_cache: dict[str,Any]) -> dict[str,Any]:
    """Restore the successful frozen-B14 body contract without letting local RBODY detail pollute fit authority."""
    if not pairs:return dict(base_cache)
    rows=[];common_names=None;uv_p95=[];macro_reports=[];strict_source_surfaces=[];strict_target_surfaces=[];ambiguity_reports=[]
    for src0,tgt0 in pairs:
        if bool(src0.get('_cross_sex_smallclothes_bridge')) or bool(tgt0.get('_cross_sex_smallclothes_bridge')):
            out=dict(base_cache);out['_ravafit_strict_b14_contract']=False;out['_ravafit_strict_b14_report']={'enabled':False,'reason':'cross-sex smallclothes bridge requires modern adapter'};return out
        src,src_macro=_strict_macro_body_surface(src0);tgt,tgt_macro=_strict_macro_body_surface(tgt0);macro_reports.append({'slot':str(src.get('slot') or tgt.get('slot') or 'body'),'source':src_macro,'target':tgt_macro})
        SV=np.asarray(src.get('V'),dtype=np.float64);SUV=np.asarray(src.get('UV'),dtype=np.float64);SN=np.asarray(src.get('N'),dtype=np.float64);SW=np.asarray(src.get('W'),dtype=np.float64)
        TV=np.asarray(tgt.get('V'),dtype=np.float64);TUV=np.asarray(tgt.get('UV'),dtype=np.float64);TN=np.asarray(tgt.get('N'),dtype=np.float64);TW=np.asarray(tgt.get('W'),dtype=np.float64)
        sn=list(src.get('joint_names') or []);tn=list(tgt.get('joint_names') or [])
        valid=(SV.ndim==2 and SV.shape[1]==3 and len(SV)>=3 and SUV.shape==(len(SV),2) and SN.shape==(len(SV),3) and SW.ndim==2 and SW.shape[0]==len(SV) and TV.ndim==2 and TV.shape[1]==3 and len(TV)>=3 and TUV.shape==(len(TV),2) and TN.shape==(len(TV),3) and TW.ndim==2 and TW.shape[0]==len(TV) and sn==tn and len(sn)==SW.shape[1] and TW.shape[1]==len(sn))
        if not valid:
            out=dict(base_cache);out['_ravafit_strict_b14_contract']=False;out['_ravafit_strict_b14_report']={'enabled':False,'reason':'body references do not expose compatible UV/normal/rig surfaces'};return out
        if common_names is None:common_names=sn
        elif sn!=common_names:
            out=dict(base_cache);out['_ravafit_strict_b14_contract']=False;out['_ravafit_strict_b14_report']={'enabled':False,'reason':'slot body references do not share one rig list'};return out
        nearest=cKDTree(TUV).query(SUV,k=1)[0];p95=float(np.percentile(nearest,95));uv_p95.append(p95)
        if not np.isfinite(p95) or p95>.025:
            return _adapter_layer_contract(pairs, base_cache, p95)
        Y,NT,ambiguity=_strict_uv_map(SV,SUV,SN,SW,TV,TUV,TN,TW);target_correspondence_W=np.asarray(ambiguity.pop('_target_weight_correspondence'),dtype=np.float64);ambiguity_reports.append(ambiguity)
        NS=SN.copy();NS/=np.maximum(np.linalg.norm(NS,axis=1,keepdims=True),1e-12);BW=SW.copy();BW/=np.maximum(BW.sum(axis=1,keepdims=True),1e-12)
        slot=str(src.get('slot') or tgt.get('slot') or 'body');rows.append((SV.copy(),Y,BW,target_correspondence_W,NS,NT,np.asarray([slot]*len(SV),dtype=object)))
        sF_raw=src.get('F');tF_raw=tgt.get('F')
        if sF_raw is not None and tF_raw is not None:
            sF=np.asarray(sF_raw,dtype=np.int64);tF=np.asarray(tF_raw,dtype=np.int64)
            if sF.ndim==2 and sF.shape[1]==3 and tF.ndim==2 and tF.shape[1]==3 and len(sF) and len(tF):
                strict_source_surfaces.append((SV.copy(),sF.copy()));strict_target_surfaces.append((TV.copy(),tF.copy()))
    out=dict(base_cache);out['X']=np.vstack([r[0] for r in rows]);out['Y']=np.vstack([r[1] for r in rows]);out['BW']=np.vstack([r[2] for r in rows]);out['target_correspondence_W']=np.vstack([r[3] for r in rows]);out['NS']=np.vstack([r[4] for r in rows]);out['NT']=np.vstack([r[5] for r in rows]);out['names']=list(common_names or []);out['parts']=np.concatenate([r[6] for r in rows]);out['identity_body_mapping']=bool(np.max(np.linalg.norm(out['Y']-out['X'],axis=1))<1e-9);out['_ravafit_strict_b14_contract']=True
    # Keep macro support separate from complete body-package collision/detail geometry.
    if strict_source_surfaces and len(strict_source_surfaces)==len(strict_target_surfaces):
        sV=[];sF=[];tV=[];tF=[];sb=0;tb=0
        for (sv,sf),(tv,tf) in zip(strict_source_surfaces,strict_target_surfaces):
            sV.append(sv);sF.append(sf+sb);sb+=len(sv);tV.append(tv);tF.append(tf+tb);tb+=len(tv)
        out['_ravafit_strict_source_surface_V']=np.vstack(sV);out['_ravafit_strict_source_surface_F']=np.vstack(sF);out['_ravafit_strict_target_surface_V']=np.vstack(tV);out['_ravafit_strict_target_surface_F']=np.vstack(tF)
    out['_ravafit_strict_b14_report']={'enabled':True,'mode':'historical-k12-inverse-square-uv+macro-support','vertices':int(len(out['X'])),'slot_count':int(len(rows)),'uv_nearest_p95':uv_p95,'macro_support':macro_reports,'ambiguity_repairs':ambiguity_reports,'policy':'broad anatomical support shapes garment; local RBODY detail remains collision-only; no fitted garment/control geometry participates'}
    return out


def _load_pairs(spec: dict[str, Any], names: list[str], source_glb: GLB | None = None, *, export_only: bool = False):
    cache_key=_pair_cache_key(spec,names)+(export_only,);cached=_PAIR_CACHE.get(cache_key)
    if cached is not None:
        _PAIR_CACHE.move_to_end(cache_key);return cached

    pairs=[]
    # These sets identify embedded source-body meshes only; they are not garment classification.
    source_materials: set[str] = set()
    source_materials_by_slot: dict[str, set[str]] = {}
    target_materials_by_slot: dict[str, set[str]] = {}
    target_mesh_materials_by_slot: dict[str, dict[int, dict[str, Any]]] = {}
    payload_details: list[dict[str, Any]] = []
    retarget_context=_race_retarget_context(spec,names)
    embedded_cache: dict[str, tuple[dict[str, Any],set[str]]] = {}
    vanilla_support_cache: dict[str, tuple[dict[str, Any],set[str]]] = {}
    top_source_mode=str(spec.get("source_body_mode") or "rbody").casefold()
    source_body_glbs=spec.get("source_body_glbs") or {}
    vanilla_mode=top_source_mode=="vanilla" or any(str(row.get("source_mode") or top_source_mode).casefold()=="vanilla" for row in spec["slots"])
    actual_outfit_body_materials=_embedded_body_materials(source_glb) if source_glb is not None else set()
    for row in spec["slots"]:
        target_path=str(Path(row["target"]["rbody"]).resolve())
        tgt_lib=get_cached_rbody(target_path)
        target_race=row.get("target_race_code",row.get("race_code"));target_support_surface=str(row.get("target_support_surface") or "body")
        tgt_ref=tgt_lib.reference(row["target"]["body"],row["slot"],row["target"]["variant"],race_code=target_race,rig_joint_names=names,surface_mode=target_support_surface,strip_target_clothing=True)
        # Cross-sex leg smallclothes provide support shape, not a signed collision solid.
        if bool(row.get("cross_sex_smallclothes_bridge")) and str(row.get("slot") or "").casefold()=="legs" and target_support_surface.casefold()=="smallclothes":
            target_body_collision_ref=tgt_lib.reference(row["target"]["body"],row["slot"],row["target"]["variant"],race_code=target_race,rig_joint_names=names,surface_mode="body",strip_target_clothing=True)
            tgt_ref["_cross_sex_collision_V"]=np.asarray(target_body_collision_ref["V"],dtype=np.float64).copy()
            tgt_ref["_cross_sex_collision_F"]=np.asarray(target_body_collision_ref["F"],dtype=np.int64).copy()
            tgt_ref["_cross_sex_collision_W"]=np.asarray(target_body_collision_ref["W"],dtype=np.float64).copy()
            tgt_ref["_cross_sex_collision_mode"]="body_only_with_smallclothes_support"
        tgt_meta=tgt_lib.payload_meta(tgt_ref["payload_id"]);tgt_assignments=tgt_lib.mesh_material_assignments(tgt_ref["payload_id"],tgt_ref.get("model_view"))
        for assignment in tgt_assignments.values():assignment["normalised_material"]=_normalise_material(assignment["material"])
        tgt_mats={assignment["normalised_material"] for assignment in tgt_assignments.values()}
        target_surface_mats={_normalise_material(x) for x in tgt_meta.get("body_surface_materials",[]) if x}

        source_mode=str(row.get("source_mode") or top_source_mode).casefold()
        if source_mode=="embedded":
            if source_glb is None:
                raise ValueError("Embedded source-body mode requires the exported source GLB.")
            cache_slot=str(row["slot"])
            if cache_slot not in embedded_cache:
                embedded_cache[cache_slot]=_embedded_body_reference(source_glb,cache_slot,names)
            src_ref,src_mats=embedded_cache[cache_slot]
            src_meta={"body_surface_materials":sorted(src_mats)}
            source_payload="embedded-vanilla"
            source_race=row.get("source_race_code",row.get("race_code"))
        elif source_mode=="vanilla":
            cache_slot=str(row["slot"])
            source_body_glb=source_body_glbs.get(cache_slot)
            if not source_body_glb:
                raise ValueError(f"Vanilla {cache_slot} source support is missing from source_body_glbs.")
            source_body_path=Path(source_body_glb).resolve()
            if not source_body_path.exists():
                raise FileNotFoundError(source_body_path)
            if cache_slot not in vanilla_support_cache:
                vanilla_support_cache[cache_slot]=_embedded_body_reference(GLB(source_body_path),cache_slot,names)
            literal_src_ref,src_mats=vanilla_support_cache[cache_slot]
            # Vanilla e0000 surfaces are densified before entering the normal body-pair solve.
            src_ref=build_dense_source_proxy(literal_src_ref,tgt_ref)
            src_meta={"body_surface_materials":sorted(src_mats)}
            source_payload=str(src_ref.get("payload_id") or f"dense-xiv-vanilla-e0000:{cache_slot}")
            source_race=row.get("source_race_code",row.get("race_code"))
        else:
            source=row.get("source")
            if not isinstance(source,dict):
                raise ValueError(f"{row['slot']} conversion is missing its RBODY source reference.")
            source_path=str(Path(source["rbody"]).resolve());src_lib=get_cached_rbody(source_path)
            source_race=row.get("source_race_code",row.get("race_code"));source_support_surface=str(row.get("source_support_surface") or "body")
            src_ref=src_lib.reference(source["body"],row["slot"],source["variant"],race_code=source_race,rig_joint_names=names,surface_mode=source_support_surface)
            if retarget_context is not None:
                src_ref=_retarget_reference(src_ref,retarget_context)
            source_payload=src_ref["payload_id"]
            src_meta=src_lib.payload_meta(source_payload);src_assignments=src_lib.mesh_material_assignments(source_payload)
            for assignment in src_assignments.values():assignment["normalised_material"]=_normalise_material(assignment["material"])
            src_mats={assignment["normalised_material"] for assignment in src_assignments.values()}
            # The explicitly selected RBODY owns complete source anatomy. An
            # outfit's embedded body can be cut away, compressed or incomplete;
            # use it only for detach/visibility evidence after the garment fit.
            embedded_source_report={"enabled":False,"mode":"rbody_source_authority",
                                    "reason":"selected RBODY supplies complete source anatomy; embedded outfit body is output visibility evidence only"}
            embedded_source_mats=set(actual_outfit_body_materials)

        if bool(row.get("cross_sex_smallclothes_bridge")) and str(row.get("slot") or "").casefold()=="legs":
            src_ref["_cross_sex_smallclothes_bridge"]=True
            tgt_ref["_cross_sex_smallclothes_bridge"]=True
            literal_source_payload=str(src_ref.get("payload_id") or "source")
            src_ref=build_dense_source_proxy(src_ref,tgt_ref,k=48)
            src_ref["payload_id"]=f"dense-cross-sex:{literal_source_payload}->{tgt_ref.get('payload_id','target')}"
            src_ref["_cross_sex_smallclothes_bridge"]=True
            if isinstance(src_ref.get("_dense_proxy_stats"),dict):
                src_ref["_dense_proxy_stats"]["mode"]="dense_cross_sex_target_topology"
        pairs.append((src_ref,tgt_ref))
        source_surface_mats={_normalise_material(x) for x in src_meta.get("body_surface_materials",[]) if x}
        if source_mode=="vanilla":
            # e0000 is fitting support; outfit materials determine which body fragments are replaced.
            source_materials.update(actual_outfit_body_materials)
            source_materials_by_slot.setdefault(row["slot"],set()).update(actual_outfit_body_materials)
        elif source_mode=="rbody" and embedded_source_mats:
            # Keep embedded-body identification independent of fit authority.
            source_materials.update(embedded_source_mats);source_materials_by_slot.setdefault(row["slot"],set()).update(embedded_source_mats)
        else:
            source_materials.update(src_mats);source_materials_by_slot.setdefault(row["slot"],set()).update(src_mats)
        target_materials_by_slot.setdefault(row["slot"],set()).update(tgt_mats)
        target_mesh_materials_by_slot[row["slot"]]=tgt_assignments
        payload_details.append({
            "slot":row["slot"],"source_mode":source_mode,"source_payload":source_payload,"target_payload":tgt_ref["payload_id"],"source_race_code":source_race,"target_race_code":target_race,"source_support_surface":str(row.get("source_support_surface") or "body"),"target_support_surface":target_support_surface,"target_clothing":tgt_ref.get("target_clothing"),"cross_sex_smallclothes_bridge":bool(row.get("cross_sex_smallclothes_bridge")),
            "source_materials":sorted(actual_outfit_body_materials if source_mode=="vanilla" else (embedded_source_mats if source_mode=="rbody" and embedded_source_mats else src_mats)),"source_support_materials":sorted(src_mats),"target_materials":sorted(tgt_mats),"source_surface_materials":sorted(source_surface_mats),"target_surface_materials":sorted(target_surface_mats),
            "embedded_source_authority":embedded_source_report if source_mode=="rbody" else {"enabled":source_mode=="embedded","mode":source_mode},
            "target_mesh_material_assignments":[tgt_assignments[index] for index in sorted(tgt_assignments)],
            "source_rig_projection_audit":src_ref.get("rig_projection_audit"),
            "target_rig_projection_audit":tgt_ref.get("rig_projection_audit"),
            "source_target_body_joint_comparison":compare_body_rig_audits(src_ref.get("rig_projection_audit"),tgt_ref.get("rig_projection_audit")),
        })
    # Bone retirement must be justified by the *original* source and target MDLs.
    # A body does not own garment-only rigging: never remove a cloth/attachment
    # bone merely because it isn't referenced by the selected target body.
    source_body_used=set()
    target_body_known=set()
    target_body_used=set()
    for source_ref,target_ref in pairs:
        source_audit=source_ref.get("rig_projection_audit") or {}
        target_audit=target_ref.get("rig_projection_audit") or {}
        if not source_audit or not target_audit:
            continue
        source_body_used.update(row["name"] for row in source_audit.get("weighted_body_joints",[]))
        target_body_known.update(target_audit.get("original_body_joint_names",[]))
        target_body_used.update(row["name"] for row in target_audit.get("weighted_body_joints",[]))
    # A joint present in *any* selected target body region is not unavailable.
    absent=sorted(source_body_used-target_body_known)
    # LoBoFit owns the fit. Export needs the native material/rig evidence but
    # uses the legacy correspondence cache only when joints must be retired.
    # Do not compute an unused B14 body mapping in the common unchanged-rig case.
    skip_correspondence=export_only and (not absent or spec.get("target_proxy_bone_map") is not None)
    body_cache={} if skip_correspondence else collect_body_pairs(pairs)
    body_cache["_ravafit_source_body_joints_absent_from_target"]=absent
    body_cache["_ravafit_target_body_weighted_joints"]=sorted(target_body_used)
    if export_only and spec.get("target_proxy_bone_map") is not None:
        # The exact target-native surface supports local retirement without
        # building historical cross-body correspondence that is not used by
        # LoBoFit. Every target row already uses the actual proxy joint order.
        vertices=[];faces=[];weights=[];offset=0
        for _,target_ref in pairs:
            vertices.append(target_ref["V"]);faces.append(target_ref["F"]+offset)
            weights.append(target_ref["W"]);offset+=len(target_ref["V"])
        body_cache.update(names=list(names),target_surface_V=np.vstack(vertices),
                          target_surface_F=np.vstack(faces),target_surface_W=np.vstack(weights))
    if skip_correspondence:
        body_cache['_ravafit_strict_b14_contract']=False
        body_cache['_ravafit_strict_b14_report']={'enabled':False,'reason':'native export requires no retired body joints'}
    elif not vanilla_mode and retarget_context is None:
        body_cache=_apply_strict_historical_uv_contract(pairs,body_cache)
    else:
        body_cache['_ravafit_strict_b14_contract']=False
        body_cache['_ravafit_strict_b14_report']={'enabled':False,'reason':'vanilla dense proxy or race-skeleton retarget uses modern body adapter'}
    if retarget_context is not None:
        body_cache["race_skeleton_retarget"]={key:value for key,value in retarget_context.items() if key!="transforms"}
    result=(names,body_cache,source_materials,source_materials_by_slot,target_materials_by_slot,target_mesh_materials_by_slot,payload_details)
    _PAIR_CACHE[cache_key]=result;_PAIR_CACHE.move_to_end(cache_key)
    while len(_PAIR_CACHE)>_PAIR_CACHE_LIMIT:_PAIR_CACHE.popitem(last=False)
    return result


def _mesh_node_index(glb: GLB, mesh_index: int) -> int | None:
    for ni, node in enumerate(glb.js.get("nodes", [])):
        if node.get("mesh") == mesh_index:
            return ni
    return None


def _primitive_material_names(glb: GLB, mesh_index: int) -> list[str]:
    out: list[str] = []
    materials = glb.js.get("materials", [])
    for p in glb.js.get("meshes", [])[mesh_index].get("primitives", []):
        mi = p.get("material")
        out.append(_normalise_material(materials[mi].get("name", "")) if mi is not None and 0 <= mi < len(materials) else "")
    return out


def _actual_source_body_meshes(glb: GLB, body_materials: set[str]) -> list[str]:
    """Classify body presence from actual indexed model materials, not UI hints.

    Fully enclosed garments frequently contain no embedded skin. A target
    reference is still needed for fitting, but must never cause a skin graft
    or an error merely because the original contained none. Conversely, retain
    strict validation when actual body-package material is present but the
    reference cannot identify it.
    """
    matched=any(_material_matches_body_package(mat,body_materials)
                for mi,_ in enumerate(glb.js.get("meshes", []))
                for mat in _primitive_material_names(glb,mi))
    if matched or _embedded_body_materials(glb):
        return _find_body_meshes(glb,body_materials)
    return []


def _find_body_meshes(glb: GLB, body_materials: set[str]) -> list[str]:
    if not body_materials:
        raise ValueError("Selected source body exposes no body-package material identities.")
    names = []
    for mi, mesh in enumerate(glb.js.get("meshes", [])):
        mats = _primitive_material_names(glb, mi)
        if any(_material_matches_body_package(m,body_materials) for m in mats):
            names.append(mesh.get("name") or f"mesh {mi}")
    if not names:
        available = sorted({m for mi in range(len(glb.js.get("meshes", []))) for m in _primitive_material_names(glb, mi) if m})
        raise ValueError(
            "Could not identify the embedded source-body mesh from the selected RBODY reference. "
            f"Expected one of {sorted(body_materials)}; model materials were {available}."
        )
    return names


def _subdivide_vanilla_garment_data_once(data: dict[str, Any]) -> dict[str, Any]:
    """Subdivide a temporary vanilla garment solve proxy without altering authored output topology."""
    V=np.asarray(data.get("V",[]),dtype=np.float64);F=np.asarray(data.get("F",[]),dtype=np.int64)
    if len(V)<3 or len(F)<1:return dict(data)
    N=np.asarray(data.get("N",[]),dtype=np.float64);UV_raw=data.get("UV");UV=None if UV_raw is None else np.asarray(UV_raw,dtype=np.float64)
    W=np.asarray(data.get("W",[]),dtype=np.float64)
    if W.ndim!=2 or W.shape[0]!=len(V):return dict(data)
    vertices=[row.copy() for row in V];normals=[row.copy() for row in N] if len(N)==len(V) else None;uvs=[row.copy() for row in UV] if UV is not None and len(UV)==len(V) else None;weights=[row.copy() for row in W]
    edges:dict[tuple[int,int],int]={}
    def midpoint(a:int,b:int)->int:
        key=(a,b) if a<b else (b,a);existing=edges.get(key)
        if existing is not None:return existing
        index=len(vertices);edges[key]=index;vertices.append((V[a]+V[b])*.5)
        if normals is not None:
            value=(N[a]+N[b])*.5;length=float(np.linalg.norm(value));normals.append(value/length if length>1e-12 else value)
        if uvs is not None:uvs.append((UV[a]+UV[b])*.5)
        value=(W[a]+W[b])*.5;total=float(np.sum(value));weights.append(value/total if total>1e-12 else value)
        return index
    faces=[]
    for a,b,c in F:
        a=int(a);b=int(b);c=int(c);ab=midpoint(a,b);bc=midpoint(b,c);ca=midpoint(c,a)
        faces.extend(((a,ab,ca),(ab,b,bc),(ca,bc,c),(ab,bc,ca)))
    result=dict(data);result["V"]=np.asarray(vertices,dtype=np.float64);result["F"]=np.asarray(faces,dtype=np.int64);result["W"]=np.asarray(weights,dtype=np.float64)
    if normals is not None:result["N"]=np.asarray(normals,dtype=np.float64)
    if uvs is not None:result["UV"]=np.asarray(uvs,dtype=np.float64)
    result["_ravafit_original_vertex_count"]=int(len(V));return result


def _vanilla_garment_edge_p95(data: dict[str, Any]) -> float:
    V=np.asarray(data.get("V",[]),dtype=np.float64);F=np.asarray(data.get("F",[]),dtype=np.int64)
    if len(V)<3 or len(F)<1:return 0.0
    edges=np.vstack((F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]));edges=np.sort(edges,axis=1);edges=np.unique(edges,axis=0)
    return float(np.percentile(np.linalg.norm(V[edges[:,0]]-V[edges[:,1]],axis=1),95)) if len(edges) else 0.0


def _indexed_render_view(data: dict[str,Any]) -> tuple[dict[str,Any],dict[str,Any]]:
    """Return the triangle-referenced view of one mesh and the exact raw expansion map."""
    V=np.asarray(data.get('V',[]));F=np.asarray(data.get('F',[]),dtype=np.int64)
    if V.ndim!=2 or V.shape[1]!=3 or F.ndim!=2 or (len(F) and F.shape[1]!=3):
        raise ValueError(f"Indexed garment view requires V Nx3 and F Mx3, got {V.shape} / {F.shape}")
    if len(F)==0:
        return dict(data),{'raw_vertices':int(len(V)),'indexed_vertices':int(len(V)),'unindexed_vertices':0,'fraction':0.0}
    if int(np.min(F))<0 or int(np.max(F))>=len(V):raise ValueError('Garment indices reference vertices outside the raw storage range.')
    ids=np.unique(F.reshape(-1));remap=np.full(len(V),-1,dtype=np.int64);remap[ids]=np.arange(len(ids),dtype=np.int64)
    out=dict(data);out['V']=np.asarray(data['V'])[ids].copy();out['F']=remap[F]
    for key in ('N','UV','W'):
        value=data.get(key)
        if value is not None and len(value)==len(V):out[key]=np.asarray(value)[ids].copy()
    out['_ravafit_indexed_raw_ids']=ids;out['_ravafit_raw_vertex_count']=int(len(V));out['_ravafit_indexed_contract']=True
    missing=int(len(V)-len(ids));report={'raw_vertices':int(len(V)),'indexed_vertices':int(len(ids)),'unindexed_vertices':missing,'fraction':float(missing/max(len(V),1))}
    return out,report


class _IndexedRenderGarmentSource:
    """Read-only solve view that excludes non-rendered raw storage vertices from garment topology."""
    def __init__(self,source: Any,body_mesh_names:set[str]):
        self.source=source;self.js=source.js;self.body_mesh_names=set(body_mesh_names);self._data={};self.report={}
        for name in source.mesh_names():
            if not name:continue
            data=source.data(name)
            if name in self.body_mesh_names:
                self._data[name]=data;continue
            indexed,report=_indexed_render_view(data);self._data[name]=indexed;self.report[name]=report
    def mesh_names(self):return self.source.mesh_names()
    def data(self,name):return self._data[name]


class _DenseVanillaGarmentSource:
    """Read-only solve view that densifies sparse vanilla garment geometry only for B14 fitting."""
    def __init__(self,source: GLB,body_mesh_names:set[str],target_edge_p95:float=.060,max_passes:int=2,max_faces:int=24000):
        self.source=source;self.js=source.js;self._data:dict[str,dict[str,Any]]={};self.original_counts:dict[str,int]={};self.report:dict[str,Any]={}
        for name in source.mesh_names():
            if not name:continue
            data=source.data(name);original_count=int(len(np.asarray(data.get("V",[]))));self.original_counts[name]=original_count
            if name in body_mesh_names or original_count<3 or len(np.asarray(data.get("F",[])))<1:
                self._data[name]=data;continue
            work=dict(data);before_faces=int(len(np.asarray(work.get("F",[]))));before_p95=_vanilla_garment_edge_p95(work);passes=0
            while passes<max_passes and _vanilla_garment_edge_p95(work)>target_edge_p95 and int(len(np.asarray(work.get("F",[]))))*4<=max_faces:
                work=_subdivide_vanilla_garment_data_once(work);passes+=1
            self._data[name]=work
            self.report[name]={"original_vertices":original_count,"solve_vertices":int(len(np.asarray(work.get("V",[])))),"original_faces":before_faces,"solve_faces":int(len(np.asarray(work.get("F",[])))),"edge_p95_before_mm":before_p95*1000.0,"edge_p95_after_mm":_vanilla_garment_edge_p95(work)*1000.0,"subdivision_passes":passes}
    def mesh_names(self):return self.source.mesh_names()
    def data(self,name):return self._data[name]


def _leg_joint_columns(names: list[str]):
    left=[i for i,name in enumerate(names) if name.startswith("j_asi_") and name.endswith("_l")]
    right=[i for i,name in enumerate(names) if name.startswith("j_asi_") and name.endswith("_r")]
    return left,right


def _sample_target_skin_weights(points: np.ndarray, target_v: np.ndarray, target_f: np.ndarray, target_w: np.ndarray):
    points=np.asarray(points,dtype=np.float64);target_v=np.asarray(target_v,dtype=np.float64);target_f=np.asarray(target_f,dtype=np.int64);target_w=np.asarray(target_w,dtype=np.float64)
    target_tri=target_v[target_f]
    closest,_,_,distance,face_index=closest_surface(points,target_tri)
    face_index=np.asarray(face_index,dtype=np.int64)
    tri=target_tri[face_index]
    bary=trimesh.triangles.points_to_barycentric(tri,np.asarray(closest,dtype=np.float64))
    tri_weights=target_w[target_f[face_index]]
    weights=np.einsum("ni,nij->nj",bary,tri_weights)
    weights=np.maximum(weights,0.0);total=weights.sum(axis=1,keepdims=True);good=total[:,0]>1e-12;weights[good]/=total[good]

    if not np.all(good):
        vertex_good=target_w.sum(axis=1)>1e-12
        face_good=np.all(vertex_good[target_f],axis=1)
        if int(np.count_nonzero(face_good))<8:face_good=np.any(vertex_good[target_f],axis=1)
        bad=np.flatnonzero(~good)
        if int(np.count_nonzero(face_good)):
            valid_faces=target_f[face_good];valid_tri=target_v[valid_faces]
            fallback_closest,_,_,fallback_distance,fallback_face=closest_surface(points[bad],valid_tri)
            fallback_face=np.asarray(fallback_face,dtype=np.int64);fallback_tri=valid_tri[fallback_face]
            fallback_bary=trimesh.triangles.points_to_barycentric(fallback_tri,np.asarray(fallback_closest,dtype=np.float64))
            fallback_weights=np.einsum("ni,nij->nj",fallback_bary,target_w[valid_faces[fallback_face]])
            fallback_weights=np.maximum(fallback_weights,0.0);fallback_total=fallback_weights.sum(axis=1,keepdims=True);fallback_good=fallback_total[:,0]>1e-12
            fallback_weights[fallback_good]/=fallback_total[fallback_good]
            recovered=bad[fallback_good];weights[recovered]=fallback_weights[fallback_good];distance[recovered]=np.asarray(fallback_distance,dtype=np.float64)[fallback_good];good[recovered]=True

        remaining=np.flatnonzero(~good)
        if len(remaining) and np.any(vertex_good):
            valid_vertices=np.flatnonzero(vertex_good);tree=cKDTree(target_v[valid_vertices]);vd,vi=tree.query(points[remaining],k=1)
            weights[remaining]=target_w[valid_vertices[np.asarray(vi,dtype=np.int64)]];distance[remaining]=np.asarray(vd,dtype=np.float64);good[remaining]=weights[remaining].sum(axis=1)>1e-12

    return weights,np.asarray(distance,dtype=np.float64)


def _target_skin_weights_at_points(points: np.ndarray, cache: dict[str, Any], source_weights: np.ndarray | None = None, source_joint_names: list[str] | None = None):
    """Sample target skinning without letting one leg borrow the other leg's surface."""
    target_v=np.asarray(cache.get("target_surface_V"),dtype=np.float64);target_f=np.asarray(cache.get("target_surface_F"),dtype=np.int64);target_w=np.asarray(cache.get("target_surface_W"),dtype=np.float64)
    if target_w.ndim!=2 or len(target_w)!=len(target_v):raise ValueError("Target body surface weights are missing or do not match target surface vertices.")
    points=np.asarray(points,dtype=np.float64);weights,distance=_sample_target_skin_weights(points,target_v,target_f,target_w)
    if source_weights is None or source_joint_names is None:return weights,distance

    cache_names=list(cache["names"]);source_joint_names=list(source_joint_names);source=np.asarray(source_weights,dtype=np.float64)
    if source.shape[1]!=len(source_joint_names):raise ValueError("Source garment skin weights do not match the source joint list.")
    source_index={name:i for i,name in enumerate(source_joint_names)}
    missing=[name for name in cache_names if name not in source_index]
    if missing:return weights,distance
    source_cache=np.column_stack([source[:,source_index[name]] for name in cache_names])
    left,right=_leg_joint_columns(cache_names)
    if not left or not right:return weights,distance

    source_left=source_cache[:,left].sum(axis=1);source_right=source_cache[:,right].sum(axis=1)
    left_rows=(source_left>=.55)&((source_left-source_right)>=.35)
    right_rows=(source_right>=.55)&((source_right-source_left)>=.35)
    if not np.any(left_rows|right_rows):return weights,distance

    face_weights=np.mean(target_w[target_f],axis=1)
    face_left=face_weights[:,left].sum(axis=1);face_right=face_weights[:,right].sum(axis=1)
    masks=((face_left>=face_right)&(face_left>.10),(face_right>=face_left)&(face_right>.10))
    for rows,mask in ((left_rows,masks[0]),(right_rows,masks[1])):
        if not np.any(rows) or int(np.count_nonzero(mask))<8:continue
        local_weights,local_distance=_sample_target_skin_weights(points[rows],target_v,target_f[mask],target_w)
        weights[rows]=local_weights;distance[rows]=local_distance
    return weights,distance


def _verified_body_skin_delta_at_points(points: np.ndarray, garment_weights: np.ndarray, garment_joint_names: list[str], cache: dict[str,Any]):
    """Transfer only a body-correspondence-proven source->target skin-weight delta to garment points.

    The field is defined on the *paired body correspondence* (X/BW -> Y/target_correspondence_W), not
    by independently sampling whichever target-body triangle happens to be nearest after refitting.
    This distinction is important: moving garment geometry across a skin-weight gradient is not itself
    evidence that the garment should be reweighted.  If paired source/target body weights are the same,
    the returned delta is exactly zero regardless of geometric movement.
    """
    P=np.asarray(points,dtype=np.float64);Wg=np.asarray(garment_weights,dtype=np.float64)
    X=np.asarray(cache.get("X"),dtype=np.float64);BW=np.asarray(cache.get("BW"),dtype=np.float64);TW=np.asarray(cache.get("target_correspondence_W"),dtype=np.float64)
    cache_names=list(cache.get("names") or []);garment_joint_names=list(garment_joint_names)
    if X.ndim!=2 or X.shape[1:]!=(3,) or BW.ndim!=2 or TW.shape!=BW.shape or len(BW)!=len(X) or BW.shape[1]!=len(cache_names):
        return None,{"enabled":False,"reason":"paired source/target body skin-weight correspondence is unavailable"}
    if Wg.ndim!=2 or len(Wg)!=len(P) or Wg.shape[1]!=len(garment_joint_names):
        return None,{"enabled":False,"reason":"garment skinning does not match garment joint list"}
    source_index={name:i for i,name in enumerate(garment_joint_names)}
    common_cache=np.asarray([i for i,name in enumerate(cache_names) if name in source_index],dtype=np.int64)
    if not len(common_cache):
        return None,{"enabled":False,"reason":"garment and paired body expose no common skin joints"}
    body_supported=(np.sum(BW,axis=0)+np.sum(TW,axis=0))>1e-8
    common_cache=common_cache[body_supported[common_cache]]
    if not len(common_cache):
        return None,{"enabled":False,"reason":"no common body-supported skin joints"}

    body_delta=np.asarray(TW-BW,dtype=np.float64)
    body_delta_l1=np.abs(body_delta).sum(axis=1)
    field_max=float(np.max(body_delta_l1,initial=0.0));field_p95=float(np.percentile(body_delta_l1,95)) if len(body_delta_l1) else 0.0
    # One 8-bit weight step transferred from one bone to another is ~2/255 L1.  The correspondence
    # builders preserve exact same-topology weights, while this small floor suppresses interpolation
    # noise for cross-topology pairs that do not contain a meaningful rigging change.
    field_floor=0.0035
    if field_max<=field_floor:
        return np.zeros((len(P),len(cache_names)),dtype=np.float64),{"enabled":True,"verified_body_delta":False,"reason":"paired body weight field is equivalent within quantisation tolerance","field_delta_l1_p95":field_p95,"field_delta_l1_max":field_max,"quantisation_floor":field_floor}

    signature=np.zeros((len(P),len(cache_names)),dtype=np.float64)
    for ci in common_cache.tolist():signature[:,ci]=Wg[:,source_index[cache_names[ci]]]
    signature_total=signature.sum(axis=1,keepdims=True);has_signature=signature_total[:,0]>1e-8;signature[has_signature]/=signature_total[has_signature]
    if not np.any(has_signature):
        return np.zeros((len(P),len(cache_names)),dtype=np.float64),{"enabled":True,"verified_body_delta":False,"reason":"garment has no body-supported weight mass","field_delta_l1_p95":field_p95,"field_delta_l1_max":field_max,"quantisation_floor":field_floor}

    k=min(32,len(X));tree=cKDTree(X);distance,index=tree.query(P,k=k);distance=distance if distance.ndim>1 else distance[:,None];index=index if index.ndim>1 else index[:,None]
    alignment=np.einsum("nk,nqk->nq",signature,BW[index],optimize=True);score=distance+.015*(1.0-alignment)
    sx=np.sign(P[:,0])[:,None];bx=np.sign(X[index][:,:,0]);score+=np.where((np.abs(P[:,0,None])>.020)&(sx!=bx),.080,0.0)
    take=min(12,score.shape[1]);order=np.argpartition(score,take-1,axis=1)[:,:take];selected=np.take_along_axis(index,order,axis=1);selected_score=np.take_along_axis(score,order,axis=1);selected_distance=np.take_along_axis(distance,order,axis=1)
    rel=selected_score-selected_score.min(axis=1,keepdims=True);blend=np.exp(-rel/.0035);blend/=np.maximum(blend.sum(axis=1,keepdims=True),1e-12)
    transferred=np.sum(body_delta[selected]*blend[:,:,None],axis=1);support_distance=np.sum(selected_distance*blend,axis=1);local_l1=np.abs(transferred).sum(axis=1)
    transferred[~has_signature]=0.0;local_l1[~has_signature]=0.0
    return transferred,{"enabled":True,"verified_body_delta":True,"field_delta_l1_p95":field_p95,"field_delta_l1_max":field_max,"local_delta_l1_p95":float(np.percentile(local_l1,95)) if len(local_l1) else 0.0,"local_delta_l1_max":float(np.max(local_l1,initial=0.0)),"support_distance_p95_mm":float(np.percentile(support_distance,95)*1000.0) if len(support_distance) else 0.0,"support_distance":support_distance,"local_delta_l1":local_l1,"body_supported_cache_columns":common_cache,"quantisation_floor":field_floor}


def _retarget_garment_skinning(raw_positions: np.ndarray, source_positions: np.ndarray, source_weights: np.ndarray, source_joint_names: list[str], cache: dict[str, Any], behavior: str, effective_behavior: str, labels: np.ndarray, classes: dict[int, str], raw_to_weld: np.ndarray):
    """Preserve the untouched garment skinning exactly after geometry refitting.

    Target-body geometry is authoritative for fit and collision.  It is not skinning authority.  A
    source->target body weight-field difference can describe the bodies themselves without proving
    that an authored garment should be reweighted, and broad transfer here was able to destroy cloth,
    stocking, strap and pelvis/thigh deformation relationships.  Until a garment-specific necessity is
    proved independently, the untouched garment weights remain byte-stable structural authority.
    """
    raw_positions=np.asarray(raw_positions,dtype=np.float64);source_positions=np.asarray(source_positions,dtype=np.float64);source=np.asarray(source_weights,dtype=np.float64);source_joint_names=list(source_joint_names)
    if raw_positions.shape!=source_positions.shape:raise ValueError(f"Garment skin preserve position mismatch {raw_positions.shape} vs {source_positions.shape}.")
    if source.ndim!=2 or len(source)!=len(raw_positions):raise ValueError(f"Garment skin weights {source.shape} do not match {len(raw_positions)} garment vertices.")
    if source.shape[1]!=len(source_joint_names):raise ValueError(f"Garment skin weights {source.shape} do not match {len(source_joint_names)} source joints.")
    total=source.sum(axis=1)
    if np.any(~np.isfinite(source)) or np.any(~np.isfinite(total)) or np.any(total<=1e-12):
        raise ValueError(f"Source garment skinning contains {int(np.count_nonzero((~np.isfinite(total))|(total<=1e-12)))} invalid or unweighted vertices.")

    geometric_move=np.linalg.norm(raw_positions-source_positions,axis=1);preserved=source.copy()
    left_columns,right_columns=_leg_joint_columns(source_joint_names)
    if left_columns and right_columns:
        source_left=source[:,left_columns].sum(axis=1);source_right=source[:,right_columns].sum(axis=1);bilateral=(source_left>=.04)&(source_right>=.04)
    else:bilateral=np.zeros(len(source),dtype=bool)
    raw_labels=np.asarray(labels,dtype=np.int64)[np.asarray(raw_to_weld,dtype=np.int64)] if len(raw_to_weld)==len(source) else np.full(len(source),-1,dtype=np.int64)
    rigid=np.asarray([str(classes.get(int(component),"")).casefold()=="rigid" for component in raw_labels],dtype=bool)
    return preserved,{
        "mode":"source_authored_skinning_preserved",
        "policy":"target body controls garment fit/clearance; untouched source garment skinning remains exact structural authority unless a future garment-specific rule proves a reweight is required",
        "vertices":int(len(preserved)),"retargeted_vertices":0,"geometry_rigid_vertices":int(np.count_nonzero(rigid)),"skin_rigid_smoothed_vertices":0,"skin_rigid_smoothed_components":0,
        "preserved_non_body_joint_count":int(len(source_joint_names)),"preserved_non_body_weight_mean":1.0,"bilateral_authored_vertices":int(np.count_nonzero(bilateral)),"bilateral_exact_source_weight_preserve":True,
        "source_influence_capacity":int(np.max(np.count_nonzero(source>1e-8,axis=1),initial=0)),"new_target_joint_slots":0,
        "geometric_move_p50_mm":float(np.median(geometric_move)*1000.0) if len(geometric_move) else 0.0,"geometric_move_p95_mm":float(np.percentile(geometric_move,95)*1000.0) if len(geometric_move) else 0.0,
        "alpha_mean":0.0,"alpha_p95":0.0,"target_distance_p50_mm":0.0,"target_distance_p95_mm":0.0,
        "weight_delta_l1_mean":0.0,"weight_delta_l1_p95":0.0,"weight_delta_l1_max":0.0,"exact_source_weight_preserve":True,
        "body_weight_delta":{"enabled":False,"verified_body_delta":False,"reason":"body skin-weight differences are diagnostic only and do not override authored garment skinning"},
    }


class NonFiniteGeometryError(ValueError):
    """Raised when a solver stage produces NaN/Inf geometry."""


_REFERENCE_SURFACE_INDEX_CACHE: dict[int, tuple[np.ndarray, np.ndarray, cKDTree, np.ndarray]] = {}


@dataclass(frozen=True)
class GarmentLayerMember:
    mesh_name: str
    component_index: int
    vertex_ids: tuple[int, ...]
    face_ids: tuple[int, ...]
    material: str
    structural_classification: str
    source_clearance_median_mm: float
    source_clearance_p95_mm: float
    source_signed_clearance_median_mm: float

    @property
    def stable_component_id(self) -> str:
        return f"{self.mesh_name}::component-{self.component_index}"


@dataclass(frozen=True)
class GarmentLayer:
    """Geometry-inferred authored garment layer used only to orchestrate strict B14.

    The representation is deliberately garment-name agnostic.  Faces are stored in layer-local
    vertex indexing; members retain the exact source mesh/component identities so disconnected,
    bilateral, decorative and peer structures never lose their authored identity.
    """
    stable_id: str
    members: tuple[GarmentLayerMember, ...]
    faces: np.ndarray
    materials: tuple[str, ...]
    source_clearance_median_mm: float
    source_clearance_p95_mm: float
    connected_components: tuple[str, ...]
    structural_classification: str
    source_signed_clearance_median_mm: float = 0.0
    source_ordering_relationships: tuple[str, ...] = ()

    @property
    def source_meshes(self) -> tuple[str, ...]:
        return tuple(sorted({member.mesh_name for member in self.members}))


@dataclass(frozen=True)
class B14LayerResult:
    """Immutable geometry returned by the untouched strict B14 worker for one authored layer."""
    stable_id: str
    positions: np.ndarray
    behavior: str
    source_clearance_median_mm: float
    source_clearance_p95_mm: float
    solve_time_sec: float
    stage: dict[str, Any]


_STRICT_B14_INPROCESS_LOCK=threading.RLock()


def _write_retargeted_skinning(ed: GLBEditor, primitive: dict[str, Any], dense_weights: np.ndarray, mesh_name: str):
    attrs=primitive.get("attributes",{});pairs=[]
    for suffix in ("0","1"):
        jk=f"JOINTS_{suffix}";wk=f"WEIGHTS_{suffix}"
        if (jk in attrs)!=(wk in attrs):raise ValueError(f"{mesh_name} has incomplete {jk}/{wk} skinning attributes.")
        if jk in attrs:pairs.append((attrs[jk],attrs[wk]))
    if not pairs:raise ValueError(f"{mesh_name} has no writable JOINTS/WEIGHTS attributes for target-body skin retargeting.")
    capacity=4*len(pairs);weights=np.asarray(dense_weights,dtype=np.float64)
    if weights.ndim!=2:raise ValueError(f"{mesh_name} retargeted weights are not a dense 2D matrix.")
    # Geometry-only fits must not re-sort, re-normalise or re-quantise the
    # authored joint/weight accessors on export. Compare in the same normalised
    # dense representation used by the solver, then leave the original bytes.
    authored=np.zeros_like(weights)
    for joint_accessor,weight_accessor in pairs:
        joints=np.asarray(ed.accessor(joint_accessor),dtype=np.int64)
        values=np.asarray(ed.accessor(weight_accessor),dtype=np.float64)
        if len(joints)!=len(weights) or joints.shape!=values.shape:
            raise ValueError(f"{mesh_name} skin accessor count does not match solved weights.")
        if np.any(joints<0) or np.any(joints>=weights.shape[1]):
            raise ValueError(f"{mesh_name} source joint index exceeds its skin.")
        for corner in range(joints.shape[1]):
            authored[np.arange(len(weights)),joints[:,corner]]+=values[:,corner]
    total=authored.sum(axis=1);valid=total>1e-12
    authored[valid]/=total[valid,None]
    if np.array_equal(authored,weights):
        return {"mode":"source_authored_accessors_preserved","attributes_preserved":True,
                "influence_capacity":capacity,"max_active_influences":int(np.max(np.count_nonzero(weights>1e-8,axis=1),initial=0))}
    changed = np.any(authored != weights, axis=1)
    active = weights[changed]
    if not np.isfinite(active).all() or np.any(active < 0.):
        raise ValueError(f"{mesh_name} has invalid retargeted skin weights.")
    if np.any(np.count_nonzero(active > 1e-8, axis=1) > capacity):
        raise ValueError(f"{mesh_name} has more skin influences than its {capacity} writable slots.")
    # Only rewrite affected rows. Accessories may use a specific slot order.
    order = np.argsort(-active, axis=1, kind="stable")[:, :capacity]
    packed = np.take_along_axis(active, order, axis=1)
    total = packed.sum(axis=1, keepdims=True)
    if np.any(total <= 1e-12):
        raise ValueError(f"{mesh_name} has vertices with no encodable skin weights.")
    packed /= total
    if packed.shape[1] < capacity:
        pad = ((0, 0), (0, capacity - packed.shape[1]))
        order, packed = np.pad(order, pad), np.pad(packed, pad)

    formats = {(ed.js["accessors"][w]["componentType"], bool(ed.js["accessors"][w].get("normalized")))
               for _, w in pairs}
    if formats == {(5126, False)}:
        encoded = packed.astype(np.float32)
    elif formats in ({(5121, True)}, {(5123, True)}):
        # glTF 2.0 requires the integer total across both sets to be
        # exactly 255 or 65535. Distribute the remainder by fractional part.
        dtype = np.uint8 if (5121, True) in formats else np.uint16
        budget = np.iinfo(dtype).max
        scaled = packed * budget
        whole = np.floor(scaled).astype(np.int64)
        remainder = budget - whole.sum(axis=1)
        priority = np.argsort(-(scaled - whole), axis=1, kind="stable")
        rows, rank = np.nonzero(np.arange(capacity) < remainder[:, None])
        whole[rows, priority[rows, rank]] += 1
        encoded = whole.astype(dtype)
    else:
        raise ValueError(f"{mesh_name} has inconsistent or unsupported WEIGHTS encodings: {formats}.")
    order[encoded == 0] = 0
    for index, (ja, wa) in enumerate(pairs):
        joints, values = ed.accessor(ja), ed.accessor(wa)
        part = slice(4 * index, 4 * (index + 1))
        if joints.shape[1] != 4 or values.shape[1] != 4:
            raise ValueError(f"{mesh_name} skin accessor is not VEC4.")
        if not np.issubdtype(joints.dtype, np.integer) or order[:, part].max() > np.iinfo(joints.dtype).max:
            raise ValueError(f"{mesh_name} target-body joint index exceeds {joints.dtype} storage.")
        joints[changed] = order[:, part]
        values[changed] = encoded[:, part]
        ed.write_accessor(ja, joints)
        ed.write_accessor(wa, values)
    return {"influence_capacity": capacity, "changed_rows": int(changed.sum()),
            "max_active_influences": int(np.max(np.count_nonzero(weights > 1e-8, axis=1), initial=0))}


def _rebuild_normals_preserving_authored_splits(vertices: np.ndarray, faces: np.ndarray, source_positions: np.ndarray, source_normals: np.ndarray):
    tri=trimesh.Trimesh(vertices=np.asarray(vertices,dtype=np.float64),faces=np.asarray(faces,dtype=np.int64),process=False)
    normals=np.asarray(tri.vertex_normals,dtype=np.float64).copy()
    source_positions=np.asarray(source_positions,dtype=np.float64);source_normals=np.asarray(source_normals,dtype=np.float64)
    key=np.round(source_positions/1e-7).astype(np.int64);_,inverse=np.unique(key,axis=0,return_inverse=True)
    grouped: dict[int,list[int]]={}
    for index,group in enumerate(inverse):grouped.setdefault(int(group),[]).append(index)
    smoothed_groups=0;smoothed_vertices=0
    for ids in grouped.values():
        if len(ids)<2:continue
        pending=set(ids)
        while pending:
            seed=pending.pop();cluster=[seed];seed_normal=source_normals[seed];seed_len=float(np.linalg.norm(seed_normal))
            if seed_len<=1e-12:continue
            seed_normal=seed_normal/seed_len
            matches=[]
            for candidate in pending:
                cn=source_normals[candidate];cl=float(np.linalg.norm(cn))
                if cl>1e-12 and float(np.dot(seed_normal,cn/cl))>=.98:matches.append(candidate)
            for candidate in matches:pending.remove(candidate);cluster.append(candidate)
            if len(cluster)<2:continue
            average=np.sum(normals[cluster],axis=0);length=float(np.linalg.norm(average))
            if length<=1e-12:continue
            normals[cluster]=average/length;smoothed_groups+=1;smoothed_vertices+=len(cluster)
    length=np.linalg.norm(normals,axis=1);good=length>1e-12;normals[good]/=length[good,None]
    return normals.astype(np.float32),{"smoothed_groups":smoothed_groups,"smoothed_vertices":smoothed_vertices}


def _patch_positions_and_detach_body(source_path: Path, output_path: Path, positions: dict[str, np.ndarray], skinning: dict[str, dict[str, Any]], body_mesh_names: set[str]):
    ed = GLBEditor(source_path)
    body_mesh_indices = {mi for mi, mesh in enumerate(ed.js.get("meshes", [])) if mesh.get("name") in body_mesh_names}
    normal_rebuild={}
    primitive_report={}

    # Production must treat every glTF primitive belonging to one XIV mesh as a
    # single authored mesh. Frozen B14's legacy GLB helpers expose primitives[0]
    # only, which silently discarded MeshParts from outfits such as Duskwing.
    read_view = GLB(source_path)
    for name, newpos in positions.items():
        source_data=aggregate_mesh_data(read_view,name)
        source_v=np.asarray(source_data["V"],dtype=np.float64)
        source_n=np.asarray(source_data["N"],dtype=np.float64) if source_data.get("N") is not None else None
        faces=np.asarray(source_data["F"],dtype=np.int64)
        new=np.asarray(newpos,dtype=np.float32)
        if source_v.shape != new.shape:
            raise ValueError(f"{name} aggregate position count mismatch {source_v.shape} vs {new.shape}")
        unchanged_frame = np.array_equal(source_v.astype(np.float32), new)
        if unchanged_frame:
            normals = source_n if source_n is not None else np.zeros_like(new)
            normal_rebuild[name] = {"authored_frame_preserved": True}
        elif source_n is not None:
            normals,normal_stage=_rebuild_normals_preserving_authored_splits(new,faces,source_v,source_n);normal_rebuild[name]=normal_stage
        else:
            tri=trimesh.Trimesh(vertices=new,faces=faces,process=False);normals=np.asarray(tri.vertex_normals,dtype=np.float32);normal_rebuild[name]={"smoothed_groups":0,"smoothed_vertices":0}

        mi,domains,primitives=mesh_domains(ed,name)
        written_accessors=set();domain_rows=[]
        skin = skinning.get(name)
        if skin is None:
            raise ValueError(f"Solved garment mesh {name} has no retargeted skinning payload.")
        solved_weights=np.asarray(skin["weights"],dtype=np.float64)
        if solved_weights.shape[0] != len(new):
            raise ValueError(f"{name} solved skinning rows {solved_weights.shape[0]} != aggregate vertices {len(new)}")
        packing_rows=[]

        for domain in domains:
            sl=slice(domain.start,domain.start+domain.count)
            domain_new=new[sl]
            domain_normals=normals[sl]
            if domain.position_accessor not in written_accessors:
                ed.write_accessor(domain.position_accessor,domain_new);written_accessors.add(domain.position_accessor)
                ed.js["accessors"][domain.position_accessor]["min"]=domain_new.min(axis=0).astype(float).tolist()
                ed.js["accessors"][domain.position_accessor]["max"]=domain_new.max(axis=0).astype(float).tolist()
            if not unchanged_frame and domain.normal_accessor is not None and domain.normal_accessor not in written_accessors:
                ed.write_accessor(domain.normal_accessor,domain_normals);written_accessors.add(domain.normal_accessor)

            # Tangents need every face in this vertex domain, not merely primitive[0].
            domain_faces=[]
            for pi in domain.primitive_indices:
                primitive=primitives[pi]
                idx=np.asarray(ed.accessor(primitive["indices"]),dtype=np.int64).reshape(-1)
                if len(idx)%3:raise ValueError(f"{name} primitive {pi} index count is not triangular.")
                domain_faces.append(idx.reshape(-1,3))
            domain_faces=np.vstack(domain_faces) if domain_faces else np.zeros((0,3),dtype=np.int64)
            if not unchanged_frame and domain.tangent_accessor is not None and domain.uv_accessor is not None and domain.normal_accessor is not None and domain.tangent_accessor not in written_accessors:
                uv=ed.accessor(domain.uv_accessor).astype(np.float32);fallback=ed.accessor(domain.tangent_accessor).astype(np.float32)
                ed.write_accessor(domain.tangent_accessor,compute_tangents(domain_new,domain_faces,uv,domain_normals,fallback));written_accessors.add(domain.tangent_accessor)

            representative=primitives[domain.primitive_indices[0]]
            packing_rows.append(_write_retargeted_skinning(ed,representative,solved_weights[sl],name))
            domain_rows.append({"start":int(domain.start),"vertices":int(domain.count),"primitives":[int(v) for v in domain.primitive_indices]})

        # All domains of a logical XIV mesh carry one solver skinning stage. Preserve
        # the old public shape while recording the actual primitive/domain fan-out.
        skin["packing"] = packing_rows[0] if len(packing_rows)==1 else {"mode":"multi_primitive_domains","domains":packing_rows}
        primitive_report[name]={"primitive_count":len(primitives),"vertex_domain_count":len(domains),"domains":domain_rows}

    detached_nodes = []
    for ni, node in enumerate(ed.js.get("nodes", [])):
        if node.get("mesh") in body_mesh_indices:
            detached_nodes.append(ni)
            node.pop("mesh", None)
            node.pop("skin", None)

    for scene in ed.js.get("scenes", []):
        scene["nodes"] = [ni for ni in scene.get("nodes", []) if ni not in detached_nodes]

    bounds = _refresh_float_accessor_bounds(ed)
    _validate_float_accessor_bounds(ed)
    ed.save(output_path)
    serialized_bounds = _validate_float_accessor_bounds(GLBEditor(output_path))
    return {
        "body_mesh_indices": sorted(body_mesh_indices),
        "detached_nodes": detached_nodes,
        "normal_rebuild": normal_rebuild,
        "multi_primitive_meshes": primitive_report,
        "retargeted_skinning": {name: {"stage": value.get("stage"), "packing": value.get("packing")} for name, value in skinning.items()},
        "accessor_bounds": {
            "checked": bounds["checked"],
            "repaired_count": bounds["repaired_count"],
            "repaired": bounds["repaired"],
            "serialized_checked": serialized_bounds["checked"],
            "serialized_sparse_checked": serialized_bounds.get("sparse_checked", 0),
        },
    }

def _align4(buf: bytearray):
    while len(buf) % 4:
        buf.append(0)


def _accessor_values_with_sparse(ed: GLBEditor, index: int) -> np.ndarray:
    """Return the resolved accessor payload, including sparse overrides."""
    component_types = {
        5120: np.int8,
        5121: np.uint8,
        5122: np.int16,
        5123: np.uint16,
        5125: np.uint32,
        5126: np.float32,
    }
    component_counts = {
        "SCALAR": 1,
        "VEC2": 2,
        "VEC3": 3,
        "VEC4": 4,
        "MAT2": 4,
        "MAT3": 9,
        "MAT4": 16,
    }

    accessor = ed.js["accessors"][index]
    component_type = int(accessor["componentType"])
    if component_type not in component_types:
        raise ValueError(f"Accessor {index} uses unsupported componentType {component_type}.")
    accessor_type = str(accessor["type"])
    if accessor_type not in component_counts:
        raise ValueError(f"Accessor {index} uses unsupported type {accessor_type}.")

    dtype = np.dtype(component_types[component_type]).newbyteorder("<")
    components = component_counts[accessor_type]
    count = int(accessor.get("count", 0))

    if "bufferView" in accessor:
        values = np.asarray(ed.accessor(index), dtype=dtype).copy()
    else:
        # glTF permits a missing base bufferView for sparse accessors; the base is zero.
        values = np.zeros((count, components), dtype=dtype)

    sparse = accessor.get("sparse")
    if not sparse:
        return values

    sparse_count = int(sparse.get("count", 0))
    if sparse_count <= 0:
        return values

    indices = sparse["indices"]
    index_component_type = int(indices["componentType"])
    if index_component_type not in {5121, 5123, 5125}:
        raise ValueError(f"Accessor {index} sparse indices use invalid componentType {index_component_type}.")
    index_dtype = np.dtype(component_types[index_component_type]).newbyteorder("<")
    index_view = ed.js["bufferViews"][int(indices["bufferView"])]
    index_offset = int(index_view.get("byteOffset", 0)) + int(indices.get("byteOffset", 0))
    sparse_indices = np.frombuffer(ed.bin, dtype=index_dtype, count=sparse_count, offset=index_offset).astype(np.int64)
    if np.any(sparse_indices < 0) or np.any(sparse_indices >= count):
        raise ValueError(f"Accessor {index} sparse indices point outside its {count} elements.")

    sparse_values = sparse["values"]
    value_view = ed.js["bufferViews"][int(sparse_values["bufferView"])]
    value_offset = int(value_view.get("byteOffset", 0)) + int(sparse_values.get("byteOffset", 0))
    replacement = np.frombuffer(ed.bin, dtype=dtype, count=sparse_count * components, offset=value_offset).reshape(sparse_count, components)
    values[sparse_indices] = replacement
    return values


def _refresh_float_accessor_bounds(ed: GLBEditor) -> dict[str, Any]:
    """Refresh float accessor bounds from the resolved binary payload."""
    repaired: list[dict[str, Any]] = []
    checked = 0
    position_accessors = {
        ai
        for mesh in ed.js.get("meshes", [])
        for primitive in mesh.get("primitives", [])
        for ai in ([primitive.get("attributes", {}).get("POSITION")]
                   + [target.get("POSITION") for target in primitive.get("targets", [])])
        if ai is not None
    }
    for index, accessor in enumerate(ed.js.get("accessors", [])):
        if accessor.get("componentType") != 5126:  # FLOAT
            continue
        if accessor.get("type") not in {"SCALAR", "VEC2", "VEC3", "VEC4"}:
            continue
        if "bufferView" not in accessor and "sparse" not in accessor:
            continue

        # POSITION bounds are mandatory; refresh other float bounds only when they already existed.
        is_position = index in position_accessors
        if not is_position and "min" not in accessor and "max" not in accessor:
            continue

        values = np.asarray(_accessor_values_with_sparse(ed, index), dtype=np.float32)
        if values.size == 0:
            continue
        if not np.isfinite(values).all():
            raise ValueError(f"Accessor {index} contains non-finite float data.")

        actual_min = values.min(axis=0).astype(np.float32)
        actual_max = values.max(axis=0).astype(np.float32)
        new_min = [float(v) for v in actual_min.tolist()]
        new_max = [float(v) for v in actual_max.tolist()]
        old_min = copy.deepcopy(accessor.get("min"))
        old_max = copy.deepcopy(accessor.get("max"))
        accessor["min"] = new_min
        accessor["max"] = new_max
        checked += 1
        if old_min != new_min or old_max != new_max:
            repaired.append({
                "accessor": index,
                "type": accessor.get("type"),
                "position": is_position,
                "sparse": "sparse" in accessor,
                "old_min": old_min,
                "old_max": old_max,
                "new_min": new_min,
                "new_max": new_max,
            })

    return {"checked": checked, "repaired": repaired, "repaired_count": len(repaired)}


def _validate_float_accessor_bounds(ed: GLBEditor) -> dict[str, Any]:
    """Fail if serialised float bounds disagree with the resolved payload."""
    checked = 0
    sparse_checked = 0
    for index, accessor in enumerate(ed.js.get("accessors", [])):
        if accessor.get("componentType") != 5126:
            continue
        if "bufferView" not in accessor and "sparse" not in accessor:
            continue
        if "min" not in accessor and "max" not in accessor:
            continue
        if accessor.get("type") not in {"SCALAR", "VEC2", "VEC3", "VEC4"}:
            continue

        values = np.asarray(_accessor_values_with_sparse(ed, index), dtype=np.float32)
        if values.size == 0:
            continue
        if not np.isfinite(values).all():
            raise ValueError(f"Accessor {index} contains non-finite float data.")
        actual_min = values.min(axis=0).astype(np.float32)
        actual_max = values.max(axis=0).astype(np.float32)
        declared_min = np.asarray(accessor.get("min", actual_min), dtype=np.float32)
        declared_max = np.asarray(accessor.get("max", actual_max), dtype=np.float32)
        if declared_min.shape != actual_min.shape or declared_max.shape != actual_max.shape:
            raise ValueError(f"Accessor {index} bounds have the wrong component count.")
        if np.any(actual_min < declared_min) or np.any(actual_max > declared_max):
            raise ValueError(
                f"Accessor {index} bounds do not enclose serialized data: "
                f"declared min={declared_min.tolist()} max={declared_max.tolist()} "
                f"actual min={actual_min.tolist()} max={actual_max.tolist()} sparse={'sparse' in accessor}"
            )
        checked += 1
        if "sparse" in accessor:
            sparse_checked += 1
    return {"checked": checked, "sparse_checked": sparse_checked}


def _clone_accessor(dst: GLBEditor, src: GLB, accessor_index: int, cache: dict[tuple[int, tuple[tuple[int, int], ...] | None], int], joint_map: dict[int, int] | None = None) -> int:
    mapping_key = tuple(sorted(joint_map.items())) if joint_map is not None else None
    key = (accessor_index, mapping_key)
    if key in cache:
        return cache[key]
    accessor = src.js["accessors"][accessor_index]
    # Resolve sparse target-body accessors and store them densely in the fresh output buffer.
    arr = np.asarray(_accessor_values_with_sparse(src, accessor_index)).copy()
    joint_component_type = None
    if joint_map is not None:
        source_component_type = int(accessor.get("componentType", 0))
        if source_component_type not in (5121, 5123):
            raise ValueError(f"Target body JOINTS accessor uses unsupported componentType {source_component_type}; expected UNSIGNED_BYTE or UNSIGNED_SHORT.")
        flat = arr.astype(np.int64, copy=False)
        mapped = np.empty_like(flat)
        for index in np.ndindex(flat.shape):
            old = int(flat[index])
            if old not in joint_map:
                raise ValueError(f"Target body JOINTS accessor references unmapped joint index {old}.")
            mapped[index] = joint_map[old]
        max_joint = int(mapped.max(initial=0)) if mapped.size else 0
        if max_joint > 65535:
            raise ValueError(f"Target-body skin joint index {max_joint} exceeds glTF UNSIGNED_SHORT storage.")
        if max_joint > 255 or source_component_type == 5123:
            arr = mapped.astype(np.dtype('<u2'))
            joint_component_type = 5123
        else:
            arr = mapped.astype(np.uint8)
            joint_component_type = 5121

    _align4(dst.bin)
    byte_offset = len(dst.bin)
    raw = np.ascontiguousarray(arr).tobytes(order="C")
    dst.bin.extend(raw)
    source_bv = src.js["bufferViews"][accessor["bufferView"]] if "bufferView" in accessor else None
    bv = {"buffer": 0, "byteOffset": byte_offset, "byteLength": len(raw)}
    if source_bv is not None and "target" in source_bv:
        bv["target"] = source_bv["target"]
    dst.js.setdefault("bufferViews", []).append(bv)
    bvi = len(dst.js["bufferViews"]) - 1
    cloned = {k: copy.deepcopy(v) for k, v in accessor.items() if k not in ("bufferView", "byteOffset", "sparse")}
    cloned["bufferView"] = bvi
    cloned["byteOffset"] = 0
    if joint_map is not None:
        cloned["componentType"] = joint_component_type
        cloned.pop("min", None)
        cloned.pop("max", None)
    dst.js.setdefault("accessors", []).append(cloned)
    ai = len(dst.js["accessors"]) - 1
    cache[key] = ai
    return ai


def _validate_xiv_weighted_bone_budget(ed: GLBEditor) -> dict[str, Any]:
    meshes = []
    for mesh_index, mesh in enumerate(ed.js.get("meshes", [])):
        used: set[int] = set()
        for primitive_index, primitive in enumerate(mesh.get("primitives", [])):
            attrs = primitive.get("attributes", {})
            joint_sets = sorted(name for name in attrs if name.startswith("JOINTS_"))
            for joint_semantic in joint_sets:
                suffix = joint_semantic.split("_", 1)[1]
                weight_semantic = f"WEIGHTS_{suffix}"
                if weight_semantic not in attrs:
                    raise ValueError(f"Mesh {mesh_index} primitive {primitive_index} has {joint_semantic} without {weight_semantic}.")
                joints = np.asarray(_accessor_values_with_sparse(ed, attrs[joint_semantic]), dtype=np.int64)
                weights = np.asarray(_accessor_values_with_sparse(ed, attrs[weight_semantic]))
                if joints.shape != weights.shape:
                    raise ValueError(f"Mesh {mesh_index} primitive {primitive_index} joint/weight accessor shape mismatch: {joints.shape} vs {weights.shape}.")
                positive = weights.astype(np.float64, copy=False) > 0.0
                used.update(int(value) for value in joints[positive].tolist())
        if len(used) > 64:
            name = str(mesh.get("name") or f"mesh {mesh_index}")
            raise ValueError(f"{name} uses {len(used)} weighted joints; FFXIV MDL supports at most 64 weighted bone mappings per mesh.")
        meshes.append({"mesh_index": mesh_index, "name": str(mesh.get("name") or ""), "weighted_joints": len(used)})
    return {"maximum_weighted_joints_per_mesh": 64, "meshes": meshes}

def _ensure_material(dst: GLBEditor, name: str) -> int:
    """Return or add the XIV material-name placeholder used by Penumbra's importer."""
    wanted = _normalise_material(name)
    materials = dst.js.setdefault("materials", [])
    for i, material in enumerate(materials):
        if _normalise_material(material.get("name", "")) == wanted:
            return i
    materials.append({"name": str(name).replace("\\", "/").strip()})
    return len(materials) - 1


def _parse_mesh_name(name: str):
    m = _MESH_RE.match(str(name or ""))
    if not m:
        return None
    return int(m.group("mesh")), int(m.group("sub") or 0)


def _bone_region(name: str) -> str | None:
    """Map XIV skeleton joints to body-library regions."""
    n = str(name or "").casefold()
    if n.startswith((
        "j_asi_a_", "j_asi_b_", "j_asi_c_",
        "iv_daitai", "ya_daitai", "iv_shiri", "ya_shiri",
        "j_sk_", "n_hiza",
    )):
        return "Legs"
    if n.startswith(("j_asi_d_", "j_asi_e_", "iv_asi_", "ya_asi_")):
        return "Feet"
    if n.startswith((
        "j_te_", "j_hito_", "j_ko_", "j_kusu_", "j_naka_", "j_oya_",
        "iv_hito_", "iv_ko_", "iv_kusu_", "iv_naka_", "iv_oya_",
    )) and "asi_" not in n:
        return "Hands"
    if n.startswith((
        "j_sebo_", "j_mune_", "j_sako_", "j_ude_", "j_kata_", "j_kubi",
        "iv_mune", "iv_sako", "iv_ude", "ya_mune", "ya_sako", "ya_ude",
    )):
        return "Chest"
    return None


def _entry_region_evidence(glb: GLB, entry: dict[str, Any]) -> dict[str, dict[str, float | int]]:
    data = glb.data(entry["mesh_name"])
    weights = np.asarray(data["W"], dtype=np.float64)
    names = list(data["joint_names"])
    count = int(len(weights))
    out: dict[str, dict[str, float | int]] = {}
    for slot in _SLOT_SUFFIX.values():
        ids = [i for i, name in enumerate(names) if _bone_region(name) == slot]
        region_weight = np.sum(weights[:, ids], axis=1) if ids else np.zeros(count, dtype=np.float64)
        strong = int(np.count_nonzero(region_weight >= 0.42))
        out[slot] = {
            "vertices": count,
            "strong_vertices": strong,
            "strong_fraction": float(strong / max(count, 1)),
            "mean_weight": float(np.mean(region_weight)) if count else 0.0,
            "max_weight": float(np.max(region_weight)) if count else 0.0,
        }
    return out


def _strong_region(row: dict[str, float | int]) -> bool:
    vertices = int(row.get("vertices", 0))
    strong = int(row.get("strong_vertices", 0))
    fraction = float(row.get("strong_fraction", 0.0))
    mean = float(row.get("mean_weight", 0.0))
    return strong >= max(16, int(np.ceil(vertices * 0.01))) and (fraction >= 0.03 or mean >= 0.08)


def _source_body_info(glb: GLB, source_materials: set[str]):
    entries = []
    for mi, mesh in enumerate(glb.js.get("meshes", [])):
        mats = _primitive_material_names(glb, mi)
        matching = [m for m in mats if _material_matches_body_package(m,source_materials)]
        if not matching:
            continue
        # If a glTF mesh ever mixes body and garment materials, fail rather than deleting the whole node.
        non_body = [m for m in mats if not _material_matches_body_package(m,source_materials)]
        if non_body:
            raise ValueError(
                f"Body/garment material mixing was found inside {mesh.get('name') or f'mesh {mi}'}: "
                f"body={matching}, non-body={non_body}. RavaFit will not detach a mixed mesh."
            )
        ni = _mesh_node_index(glb, mi)
        if ni is None:
            continue
        node = glb.js["nodes"][ni]
        skin_index = node.get("skin")
        if skin_index is None:
            raise ValueError(f"Source body mesh {mesh.get('name')} is not skinned.")
        entries.append({
            "mesh_index": mi,
            "mesh_name": mesh.get("name") or f"mesh {mi}",
            "node_index": ni,
            "skin_index": int(skin_index),
            "material": matching[0],
        })
    if not entries:
        raise ValueError("No source body nodes were found for body transplant.")
    return entries


def _assign_source_body_regions(glb: GLB, entries: list[dict[str, Any]], source_materials_by_slot: dict[str, set[str]], model_slot: str):
    selected_slots = [slot for slot in ("Chest", "Legs", "Hands", "Feet") if slot in source_materials_by_slot]
    if model_slot not in selected_slots:
        raise ValueError(f"The source body context does not contain the model's primary {model_slot} slot.")

    by_slot: dict[str, list[dict[str, Any]]] = {slot: [] for slot in selected_slots}
    evidence_report: list[dict[str, Any]] = []
    for entry in entries:
        evidence = _entry_region_evidence(glb, entry)
        material_slots = [slot for slot in selected_slots if _material_matches_body_package(entry["material"],source_materials_by_slot.get(slot,set()))]
        if len(material_slots) == 1:
            assigned = material_slots[0]
            reason = "unique source material"
        else:
            ranked = sorted(selected_slots, key=lambda slot: (
                int(evidence[slot]["strong_vertices"]),
                float(evidence[slot]["strong_fraction"]),
                float(evidence[slot]["mean_weight"]),
            ), reverse=True)
            best = ranked[0]
            if _strong_region(evidence[best]):
                assigned = best
                reason = "direct skeleton-weight anatomy"
            elif model_slot in material_slots or not material_slots:
                assigned = model_slot
                reason = "primary model-slot fallback"
            else:
                assigned = material_slots[0]
                reason = "shared-material fallback"
        by_slot.setdefault(assigned, []).append(entry)
        evidence_report.append({
            "mesh": entry["mesh_name"],
            "material": entry["material"],
            "assigned_slot": assigned,
            "reason": reason,
            "material_slots": material_slots,
            "evidence": evidence,
        })

    if not by_slot.get(model_slot):
        raise ValueError(f"Could not associate any embedded source-body geometry with the primary {model_slot} slot.")

    present = [slot for slot in selected_slots if by_slot.get(slot)]
    return by_slot, present, evidence_report


def _target_body_nodes(glb: GLB, target_mesh_materials: dict[int, dict[str, Any]]):
    """Bind target GLB pieces to RBODY's per-mesh material assignments."""
    entries = []
    found_mesh_indices: set[int] = set()
    for ni, node in enumerate(glb.js.get("nodes", [])):
        mi = node.get("mesh")
        if mi is None:
            continue
        mesh = glb.js["meshes"][mi]
        mesh_name = mesh.get("name") or f"mesh {mi}"
        parsed = _parse_mesh_name(mesh_name)
        if parsed is None:
            continue
        xiv_mesh_index, _ = parsed
        assignment = target_mesh_materials.get(xiv_mesh_index)
        if assignment is None:
            continue
        if node.get("skin") is None:
            raise ValueError(f"Target body mesh {mesh_name} is not skinned.")

        actual = _primitive_material_names(glb, mi)
        expected = assignment["normalised_material"]
        if not actual:
            raise ValueError(f"Target body mesh {mesh_name} has no glTF primitives/material assignment.")
        mismatched = [material for material in actual if material != expected]
        if mismatched:
            raise ValueError(
                f"Target body export material mismatch for XIV mesh {xiv_mesh_index}: RBODY assigns "
                f"{assignment['material']!r}, but {mesh_name} exported {actual}."
            )
        found_mesh_indices.add(xiv_mesh_index)
        entries.append({
            "node_index": ni,
            "mesh_index": int(mi),
            "xiv_mesh_index": xiv_mesh_index,
            "skin_index": int(node["skin"]),
            "primitive_indices": list(range(len(mesh.get("primitives", [])))),
            "mesh_name": mesh_name,
            "material": assignment["material"],
            "material_table_index": assignment["material_table_index"],
            "rbody_record_ordinal": assignment["record_ordinal"],
        })
    missing = sorted(set(target_mesh_materials) - found_mesh_indices)
    if missing:
        available = sorted(str(mesh.get("name") or f"mesh {i}") for i, mesh in enumerate(glb.js.get("meshes", [])))
        raise ValueError(
            f"Target body export is missing RBODY standard mesh index(es) {missing}. "
            f"Exported target meshes were {available}."
        )
    if not entries:
        raise ValueError("Selected target RBODY payload contains no transplantable body-package geometry in the exported GLB.")
    return entries


def _filter_target_entries_for_slot(glb: GLB, entries: list[dict[str, Any]], slot: str, selected_slots: list[str], target_mesh_materials_by_slot: dict[str, dict[int, dict[str, Any]]] | None = None):
    """De-duplicate only body roles genuinely shared by selected slot payloads."""
    target_mesh_materials_by_slot = target_mesh_materials_by_slot or {}
    kept = []
    report = []
    any_strong = False
    for entry in entries:
        role_material = _normalise_material(entry.get("material", ""))
        owner_slots = []
        for candidate in selected_slots:
            assignment = target_mesh_materials_by_slot.get(candidate, {}).get(int(entry.get("xiv_mesh_index", -1)))
            if assignment is not None and _normalise_material(assignment.get("material", "")) == role_material:
                owner_slots.append(candidate)

        if owner_slots == [slot]:
            kept.append(entry)
            report.append({
                "mesh": entry["mesh_name"],
                "material": entry.get("material"),
                "owner_slots": owner_slots,
                "included": True,
                "reason": "unique RBODY slot ownership",
            })
            continue

        evidence = _entry_region_evidence(glb, entry)
        ranked = sorted(selected_slots, key=lambda candidate: (
            int(evidence[candidate]["strong_vertices"]),
            float(evidence[candidate]["strong_fraction"]),
            float(evidence[candidate]["mean_weight"]),
        ), reverse=True)
        best = ranked[0] if ranked else slot
        best_is_strong = bool(ranked) and _strong_region(evidence[best])
        any_strong |= best_is_strong
        include = not best_is_strong or best == slot
        if include:
            kept.append(entry)
        report.append({
            "mesh": entry["mesh_name"],
            "material": entry.get("material"),
            "owner_slots": owner_slots,
            "best_slot": best,
            "best_strong": best_is_strong,
            "included": include,
            "reason": "shared RBODY role; skeleton-weight anatomy" if len(owner_slots) > 1 else "anatomical fallback",
            "evidence": evidence,
        })
    if kept:
        return kept, report
    if not any_strong:
        return entries, report
    raise ValueError(f"The selected {slot} target payload contains shared body-package geometry, but every candidate is strongly owned by another selected body region.")


def _skin_joint_names(glb: GLB, skin_index: int) -> list[str]:
    skin = glb.js["skins"][skin_index]
    return [glb.js["nodes"][j].get("name", "") for j in skin.get("joints", [])]


def _clone_body_mesh(dst: GLBEditor, target: GLB, target_entry: dict[str, Any], output_name: str, destination_skin: int, accessor_cache: dict[tuple[int, tuple[tuple[int, int], ...] | None], int]):
    src_mesh = target.js["meshes"][target_entry["mesh_index"]]
    target_joint_names = _skin_joint_names(target, target_entry["skin_index"])
    dest_skin = dst.js["skins"][destination_skin]
    dest_joint_names = [dst.js["nodes"][j].get("name", "") for j in dest_skin.get("joints", [])]
    dest_by_name = {name: i for i, name in enumerate(dest_joint_names) if name}
    missing = sorted({name for name in target_joint_names if name and name not in dest_by_name})
    if missing:
        raise ValueError(f"Target body requires skeleton joints missing from the retained source armature: {', '.join(missing[:20])}")
    joint_map = {i: dest_by_name[name] for i, name in enumerate(target_joint_names) if name in dest_by_name}
    material_index = _ensure_material(dst, target_entry["material"])

    mesh = copy.deepcopy(src_mesh)
    mesh["name"] = output_name
    mesh["primitives"] = []
    for pi in target_entry["primitive_indices"]:
        p = src_mesh.get("primitives", [])[pi]
        q = copy.deepcopy(p)
        attrs = {}
        for semantic, ai in p.get("attributes", {}).items():
            attrs[semantic] = _clone_accessor(dst, target, ai, accessor_cache, joint_map if semantic.startswith("JOINTS_") else None)
        q["attributes"] = attrs
        if "indices" in p:
            q["indices"] = _clone_accessor(dst, target, p["indices"], accessor_cache)
        if "targets" in p:
            q["targets"] = [
                {semantic: _clone_accessor(dst, target, ai, accessor_cache) for semantic, ai in morph.items()}
                for morph in p["targets"]
            ]
        q["material"] = material_index
        mesh["primitives"].append(q)
    return mesh


def _region_output_names(target_entries: list[dict[str, Any]], reserved_names: set[str]) -> list[str]:
    """Preserve XIV mesh grouping while avoiding retained garment-name collisions."""
    if not target_entries:
        return []
    reserved_bases = {parsed[0] for name in reserved_names if (parsed := _parse_mesh_name(name)) is not None}
    parsed_entries: list[tuple[int, int]] = []
    groups: dict[int, list[int]] = {}
    for i, entry in enumerate(target_entries):
        parsed = _parse_mesh_name(entry["mesh_name"])
        if parsed is None:
            raise ValueError(f"Target body mesh name is not an XIV mesh/submesh name: {entry['mesh_name']!r}")
        parsed_entries.append(parsed)
        groups.setdefault(parsed[0], []).append(i)

    base_map: dict[int, int] = {}
    for target_base in sorted(groups):
        output_base = target_base
        if output_base in reserved_bases:
            output_base = next((candidate for candidate in range(256) if candidate not in reserved_bases), -1)
            if output_base < 0:
                raise ValueError("Could not allocate a free XIV mesh group for transplanted target-body geometry.")
        base_map[target_base] = output_base
        reserved_bases.add(output_base)

    names = [f"mesh {base_map[base]}.{sub}" for base, sub in parsed_entries]
    if len(set(names)) != len(names):
        raise ValueError(f"Target body export contains duplicate logical mesh names after grouping: {names}")
    reserved_names.update(names)
    return names


def _same_accessor_payload(a: GLBEditor, ai: int, b: GLBEditor, bi: int) -> bool:
    left = _accessor_values_with_sparse(a, ai)
    right = _accessor_values_with_sparse(b, bi)
    return left.shape == right.shape and left.dtype == right.dtype and np.array_equal(left, right)


def _audit_garment_integrity(original_source_glb: Path, output_glb: Path, source_body_meshes: set[str], reweighted_meshes: set[str]):
    """Check that garment topology, materials and immutable attributes survived."""
    src = GLBEditor(original_source_glb)
    dst = GLBEditor(output_glb)
    src_by_name: dict[str, list[dict[str, Any]]] = {}
    dst_by_name: dict[str, list[dict[str, Any]]] = {}
    for mesh in src.js.get("meshes", []):
        src_by_name.setdefault(str(mesh.get("name") or ""), []).append(mesh)
    for mesh in dst.js.get("meshes", []):
        dst_by_name.setdefault(str(mesh.get("name") or ""), []).append(mesh)

    audited = []
    frame_mutable = {"POSITION", "NORMAL", "TANGENT"}
    skin_mutable = {"JOINTS_0", "JOINTS_1", "WEIGHTS_0", "WEIGHTS_1"}
    for name, src_meshes in src_by_name.items():
        if not name or name in source_body_meshes:
            continue
        if len(src_meshes) != 1 or len(dst_by_name.get(name, [])) != 1:
            raise ValueError(f"Garment integrity failure: mesh {name!r} is not present exactly once in the final GLB.")
        src_mesh = src_meshes[0]
        dst_mesh = dst_by_name[name][0]
        src_primitives = src_mesh.get("primitives", [])
        dst_primitives = dst_mesh.get("primitives", [])
        if len(src_primitives) != len(dst_primitives):
            raise ValueError(f"Garment integrity failure: {name} primitive count changed.")
        for pi, (sp, dp) in enumerate(zip(src_primitives, dst_primitives)):
            sm = sp.get("material")
            dm = dp.get("material")
            sm_name = "" if sm is None else _normalise_material(src.js.get("materials", [])[sm].get("name", ""))
            dm_name = "" if dm is None else _normalise_material(dst.js.get("materials", [])[dm].get("name", ""))
            if sm_name != dm_name:
                raise ValueError(f"Garment integrity failure: {name} primitive {pi} material changed from {sm_name!r} to {dm_name!r}.")
            if ("indices" in sp) != ("indices" in dp) or ("indices" in sp and not _same_accessor_payload(src, sp["indices"], dst, dp["indices"])):
                raise ValueError(f"Garment integrity failure: {name} primitive {pi} topology/index data changed.")
            sa = sp.get("attributes", {})
            da = dp.get("attributes", {})
            if set(sa) != set(da):
                raise ValueError(f"Garment integrity failure: {name} primitive {pi} vertex attribute layout changed.")
            for semantic in sa:
                mutable = semantic in frame_mutable or (name in reweighted_meshes and semantic in skin_mutable)
                if mutable:
                    if src.js["accessors"][sa[semantic]].get("count") != dst.js["accessors"][da[semantic]].get("count"):
                        raise ValueError(f"Garment integrity failure: {name} primitive {pi} {semantic} vertex count changed.")
                    continue
                if not _same_accessor_payload(src, sa[semantic], dst, da[semantic]):
                    raise ValueError(f"Garment integrity failure: {name} primitive {pi} immutable {semantic} data changed.")
            st = sp.get("targets", [])
            dt = dp.get("targets", [])
            if len(st) != len(dt):
                raise ValueError(f"Garment integrity failure: {name} primitive {pi} morph-target count changed.")
            for ti, (source_target, output_target) in enumerate(zip(st, dt)):
                if set(source_target) != set(output_target):
                    raise ValueError(f"Garment integrity failure: {name} primitive {pi} morph target {ti} layout changed.")
                for semantic in source_target:
                    if not _same_accessor_payload(src, source_target[semantic], dst, output_target[semantic]):
                        raise ValueError(f"Garment integrity failure: {name} primitive {pi} morph target {ti} {semantic} changed.")
        audited.append(name)
    return {"mesh_count": len(audited), "meshes": audited, "immutable_data_preserved": True, "reweighted_meshes": sorted(reweighted_meshes)}


def _transplant_target_bodies(
    fitted_glb: Path,
    original_source_glb: Path,
    target_glbs_by_slot: dict[str, Path],
    output_glb: Path,
    source_materials: set[str],
    source_materials_by_slot: dict[str, set[str]],
    target_materials_by_slot: dict[str, set[str]],
    target_mesh_materials_by_slot: dict[str, dict[int, dict[str, Any]]],
    model_slot: str,
    reweighted_meshes: set[str],
    body_suppression: dict[str, Any] | None = None,
):
    source_before = GLB(original_source_glb)
    source_entries = _source_body_info(source_before, source_materials)
    source_by_slot, present_slots, source_region_report = _assign_source_body_regions(source_before, source_entries, source_materials_by_slot, model_slot)
    missing_targets = [slot for slot in present_slots if slot not in target_glbs_by_slot]
    if missing_targets:
        raise ValueError(f"RavaFit would remove embedded source body region(s) {missing_targets} without a corresponding selected target payload. Conversion aborted.")

    dst = GLBEditor(fitted_glb)
    source_node_indices = [entry["node_index"] for entry in source_entries]
    active_nodes: list[int] = []
    inserted: list[dict[str, Any]] = []
    target_region_report: dict[str, Any] = {}
    source_body_names = {entry["mesh_name"] for entry in source_entries}
    reserved_names = {
        str(mesh.get("name") or "")
        for mesh in source_before.js.get("meshes", [])
        if mesh.get("name") and str(mesh.get("name")) not in source_body_names
    }
    transplanted_slots: list[str] = []

    for slot in ("Chest", "Legs", "Hands", "Feet"):
        region_sources = source_by_slot.get(slot, [])
        if not region_sources:
            continue
        target_materials = target_materials_by_slot.get(slot, set())
        target_mesh_materials = target_mesh_materials_by_slot.get(slot, {})
        if not target_mesh_materials:
            raise ValueError(f"Embedded source {slot} geometry was detected, but the selected {slot} RBODY target exposes no mesh/material assignments.")
        target_path = target_glbs_by_slot[slot]
        if not target_path.exists():
            raise FileNotFoundError(target_path)
        target = GLB(target_path)
        target_entries = _target_body_nodes(target, target_mesh_materials)
        target_entries, region_detail = _filter_target_entries_for_slot(target, target_entries, slot, present_slots, target_mesh_materials_by_slot)
        if not target_entries:
            raise ValueError(f"The selected {slot} target contains no transplantable body geometry.")

        destination_skin = region_sources[0]["skin_index"]
        output_names = _region_output_names(target_entries, reserved_names)
        accessor_cache: dict[tuple[int, tuple[tuple[int, int], ...] | None], int] = {}

        for i, (entry, output_name) in enumerate(zip(target_entries, output_names)):
            material = entry["material"]
            new_mesh = _clone_body_mesh(dst, target, entry, output_name, destination_skin, accessor_cache)
            if i < len(region_sources):
                source_entry = region_sources[i]
                mesh_index = source_entry["mesh_index"]
                dst.js["meshes"][mesh_index] = new_mesh
                node_index = source_entry["node_index"]
                node = dst.js["nodes"][node_index]
                node["mesh"] = mesh_index
                node["skin"] = destination_skin
                node["name"] = output_name
                node["extras"] = copy.deepcopy(target.js["nodes"][entry["node_index"]].get("extras", {}))
            else:
                mesh_index = len(dst.js["meshes"])
                dst.js["meshes"].append(new_mesh)
                node_index = len(dst.js["nodes"])
                dst.js["nodes"].append({
                    "name": output_name,
                    "mesh": mesh_index,
                    "skin": destination_skin,
                    "extras": copy.deepcopy(target.js["nodes"][entry["node_index"]].get("extras", {})),
                })
            active_nodes.append(node_index)
            inserted.append({
                "slot": slot,
                "name": output_name,
                "node": node_index,
                "mesh": mesh_index,
                "material": material,
                "target_mesh": entry["mesh_name"],
                "target_xiv_mesh_index": entry["xiv_mesh_index"],
                "rbody_material_table_index": entry["material_table_index"],
                "rbody_record_ordinal": entry["rbody_record_ordinal"],
            })

        # Leave unused source-body pieces detached so they cannot leak into the result.
        for source_entry in region_sources[len(target_entries):]:
            node = dst.js["nodes"][source_entry["node_index"]]
            node.pop("mesh", None)
            node.pop("skin", None)

        target_region_report[slot] = {
            "target_glb": str(target_path),
            "source_meshes": [entry["mesh_name"] for entry in region_sources],
            "target_meshes": [entry["mesh_name"] for entry in target_entries],
            "selection": region_detail,
            "retained_skin": destination_skin,
            "target_package_materials": sorted(target_materials),
            "target_mesh_material_assignments": [target_mesh_materials[index] for index in sorted(target_mesh_materials)],
            "output_materials": [entry["material"] for entry in target_entries],
        }
        transplanted_slots.append(slot)

    if set(transplanted_slots) != set(present_slots):
        raise ValueError(f"Body transplant parity failure: source regions={present_slots}, transplanted regions={transplanted_slots}.")

    # Rebuild scene membership from the transplanted body nodes only.
    for node_index in source_node_indices:
        if node_index not in active_nodes:
            dst.js["nodes"][node_index].pop("mesh", None)
            dst.js["nodes"][node_index].pop("skin", None)
    for scene in dst.js.get("scenes", []):
        current = [ni for ni in scene.get("nodes", []) if ni not in source_node_indices and ni not in active_nodes]
        scene["nodes"] = current + active_nodes

    dst.js["buffers"][0]["byteLength"] = len(dst.bin)
    bounds = _refresh_float_accessor_bounds(dst)
    _validate_float_accessor_bounds(dst)
    xiv_skinning = _validate_xiv_weighted_bone_budget(dst)
    dst.save(output_glb)
    serialized_bounds = _validate_float_accessor_bounds(GLBEditor(output_glb))
    garment_audit = _audit_garment_integrity(original_source_glb, output_glb, {entry["mesh_name"] for entry in source_entries}, reweighted_meshes)
    return {
        "source_body_meshes": [entry["mesh_name"] for entry in source_entries],
        "source_regions": present_slots,
        "transplanted_regions": transplanted_slots,
        "source_region_assignment": source_region_report,
        "target_regions": target_region_report,
        "inserted": inserted,
        "body_suppression": body_suppression or {"enabled":False},
        "garment_integrity": garment_audit,
        "xiv_skinning": xiv_skinning,
        "accessor_bounds": {
            "checked": bounds["checked"],
            "repaired_count": bounds["repaired_count"],
            "repaired": bounds["repaired"],
            "serialized_checked": serialized_bounds["checked"],
            "serialized_sparse_checked": serialized_bounds.get("sparse_checked", 0),
        },
    }

def _strict_json_safe(value: Any) -> Any:
    """Normalise diagnostic values for strict JSON."""
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        numeric = float(value)
        return numeric if math.isfinite(numeric) else None
    if isinstance(value, np.ndarray):
        return _strict_json_safe(value.tolist())
    if isinstance(value, dict):
        return {key: _strict_json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_strict_json_safe(item) for item in value]
    return value
