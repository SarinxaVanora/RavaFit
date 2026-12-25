"""Atomic final coordination of authored joins across independently fitted MDLs.

The current plugin prepares every specification before starting its ordered fit
workers and imports the GLBs only after all worker responses. Its per-outfit
target body artifact cache gives us an exact shared artifact path, not a fuzzy
timestamp or equipment-name guess. Only specifications connected by a shared
work-local target export, with identical race and body selections, are eligible.
No worker waits for an unstarted solve.
"""
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import os
import sys
import numpy as np

from .seams import cross_domain_edges, seam_groups, relax_boundary
from surface_distance import closest_surface


def _read(p):return json.loads(p.read_text(encoding="utf-8-sig"))
def _artifact_paths(row,root):
    result=set()
    for raw in (row.get("target_body_glbs") or {}).values():
        p=Path(raw).resolve()
        if p.parent.parent==root and p.name.startswith("target-body-") and p.suffix==".glb":
            result.add(p)
    return result


def _identity(row):
    # Selection context is a second gate, alongside the actual shared path.
    return (row.get("source_race_code"),row.get("target_race_code"),
            json.dumps(row.get("support_context"),sort_keys=True))


def discover_batch(spec_path,spec):
    spec_path=Path(spec_path).resolve();root=spec_path.parent.parent
    if spec_path.name!="conversion.json" or "-outfit-" not in spec_path.parent.name:
        return {spec_path:spec}
    artifacts=_artifact_paths(spec,root)
    if not artifacts:return {spec_path:spec}
    found={spec_path:spec};pending={}
    for folder in root.iterdir():
        p=folder/"conversion.json"
        if p==spec_path or "-outfit-" not in folder.name or not p.is_file():continue
        try: row=_read(p)
        except (OSError,ValueError):continue
        if _identity(row)!=_identity(spec):continue
        # Every file to be inspected must reside in its own prepared work
        # directory. A malformed or old spec cannot redirect this operation.
        if any(Path(row.get(k,"")).resolve().parent!=folder.resolve()
               for k in ("source_glb","output_glb")):continue
        pending[p]=(row,_artifact_paths(row,root))
    changed=True
    while changed:
        changed=False
        for p,(row,refs) in list(pending.items()):
            if artifacts & refs:
                found[p]=row;artifacts|=refs;del pending[p];changed=True
    return found


@contextmanager
def _lock(path):
    # OS locks release automatically on process death on Windows and Linux.
    with open(path,"a+b") as f:
        f.seek(0,2)
        if f.tell()==0:f.write(b"0");f.flush()
        f.seek(0)
        if os.name=="nt":
            import msvcrt
            msvcrt.locking(f.fileno(),msvcrt.LK_LOCK,1)
        else:
            import fcntl
            fcntl.flock(f,fcntl.LOCK_EX)
        try:yield
        finally:
            f.seek(0)
            if os.name=="nt":msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
            else:fcntl.flock(f,fcntl.LOCK_UN)


def _anatomy(g,report):
    optional={(r["output_mesh"]) for key in ("piercing_suppression","body_hair_suppression")
              for r in report.get("transplant",{}).get(key,[])}
    # Also exclude adornments expressly established as optional by the
    # individual fit's clearance review. Everything else is anatomical.
    review=report.get("solve",{}).get("geometry_review",{})
    for key in ("optional_piercing_contacts","optional_body_hair_contacts"):
        optional.update(r["body"] for r in review.get(key,[]))
    result=[]
    for item in report.get("transplant",{}).get("inserted",[]):
        if item["name"] in optional:continue
        d=g.data(item["name"]);result.append(d["V"][d["F"]])
    return np.vstack(result) if result else None


def _check(before,after,faces,body):
    # Check precisely the changed faces, including the same self-contact,
    # winding and signed-clearance witnesses as the full-mesh test.
    from .local_check import check
    return check(before,after,faces,body)


def _no_new_layer_contacts(sources,baseline,changed):
    from itertools import combinations
    for a,b in combinations(sources,2):
        if a not in changed and b not in changed:continue
        fa,fb=sources[a]["F"],sources[b]["F"]
        old_a,old_b=baseline[a][fa],baseline[b][fb]
        new_a,new_b=changed.get(a,baseline[a])[fa],changed.get(b,baseline[b])[fb]
        # Disjoint bounding boxes guarantee no transverse crossing.
        if np.any(new_a.max((0,1))<new_b.min((0,1))) or np.any(new_b.max((0,1))<new_a.min((0,1))):continue
        from .contact_delta import new_pairs
        if new_pairs(old_a,old_b,new_a,new_b):return False
    return True


def _narrow_join_motion_safe(rows,fitted,changed,batch,export):
    """The local join cannot introduce a new contact in sampled poses."""
    from .motion_skin import surface,pose_probes,posed,_remap
    from surface_distance import crossed_faces
    from .contact_delta import new_pairs
    from itertools import combinations
    names=sorted({n for d in fitted.values() for n in d["joint_names"]})
    if not names:return True
    weights={k:_remap(d,names) for k,d in fitted.items()}
    probes={}
    anatomy={}
    for p,(_,_,_,dst,report,_) in rows.items():
        probes[p]={(a,r.tobytes(),o.tobytes()):(a,pi,c,r,o)
                   for a,pi,c,r,o in pose_probes(dst,names)}
        if not any(k[0]==p for k in changed):continue
        body_names=[r["name"] for r in report.get("transplant",{}).get("inserted",[])]
        anatomy[p]=surface(dst,body_names,names)
        if anatomy[p] is None:
            # Garment-only exports can use the prepared, contact-only target
            # body witness. This never writes support geometry to the result.
            parts=[];offset=0
            for path in (batch[p].get("target_body_glbs") or {}).values():
                path=Path(path)
                if not path.is_file():continue
                support=export.GLB(path)
                part=surface(support,support.mesh_names(),names)
                if part is None:continue
                v,f,w=part;parts.append((v,f+offset,w));offset+=len(v)
            if not parts:return False
            anatomy[p]=tuple(np.vstack([part[i] for part in parts]) for i in range(3))
    all_probes=set().union(*(set(x) for x in probes.values()))
    for key in sorted(all_probes):
        prior={};after={}
        for k,d in fitted.items():
            pr=probes[k[0]].get(key)
            if pr is None:
                prior[k]=after[k]=d["V"][d["F"]]
                continue
            old=posed(d["V"],weights[k],*pr[1:])[d["F"]]
            prior[k]=old
            if k not in changed:
                after[k]=old;continue
            new=posed(changed[k],weights[k],*pr[1:])[d["F"]]
            after[k]=new
            ids=np.flatnonzero(np.any(old!=new,axis=(1,2)))
            if not len(ids):continue
            v,f,w=anatomy[k[0]]
            body=posed(v,w,*pr[1:])[f]
            hit=crossed_faces(new[ids],body)
            if len(hit) and len(np.setdiff1d(hit,crossed_faces(old[ids],body))):
                return False
        for a,b in combinations(fitted,2):
            if a not in changed and b not in changed:continue
            if new_pairs(prior[a],prior[b],after[a],after[b]):return False
    return True


def _choose_join(sources,fitted,pairs,groups,bodies,body,motion_safe):
    """Try a bounded, smaller neighborhood without relaxing any gate."""
    # Test a symmetric join first, then each original fitted model as a
    # possible anchor authority. A seam attached to rigid hardware may
    # require retaining the already valid side without any displacement.
    alternatives=[None]+sorted({k[0] for g in groups for k,_ in g})
    changed=None
    baseline={k:v["V"] for k,v in fitted.items()}
    chosen_radius=None
    for shared_push in (None,0.,.0005,.001,.002,.004):
        for radius in (.04,.02,.01):
            for owner in alternatives:
                anchors={}
                for group in groups:
                    preferred=[fitted[k]["V"][i] for k,i in group if k[0]==owner]
                    p=np.mean(preferred or [fitted[k]["V"][i] for k,i in group],axis=0)
                    if shared_push is not None:
                        q,n,s,_,_=closest_surface(p[None],body)
                        if s[0]<shared_push:p=p+n[0]*(shared_push-s[0])
                    for k,i in group:anchors.setdefault(k,{})[i]=p.astype(np.float32)
                proposed={k:relax_boundary(sources[k],fitted[k]["V"],a,radius=radius) for k,a in anchors.items()}
                if not all(np.linalg.norm(proposed[a][i]-proposed[b][j])<=1e-7 for a,i,b,j in pairs):
                    continue
                if (all(_check(fitted[k]["V"],v,sources[k]["F"],bodies[k[0]]) for k,v in proposed.items())
                        and _no_new_layer_contacts(sources,baseline,proposed)):
                    # A tighter propagation region must still pass the
                    # articulated check; it is not a relaxed quality gate.
                    if radius!=.04 and not motion_safe(proposed):
                        continue
                    changed=proposed;chosen_radius=radius;break
            if changed is not None:break
        if changed is not None:break
    return changed,chosen_radius

def reconcile(batch,export):
    rows={};sources={};fitted={};groups_by_model={}
    for p,row in batch.items():
        out=Path(row["output_glb"]);rep=out.with_suffix(".ravafit.json")
        if not out.is_file() or not rep.is_file():return False
        report=_read(rep)
        if not report.get("ok"):return False
        src=export.GLB(Path(row.get("source_rest_glb") or row["source_glb"]))
        dst=export.GLB(out);body=_anatomy(dst,report)
        if body is None:
            # Garment-only fits intentionally contain no embedded native body.
            # Their prepared support exports still give the same anatomical
            # clearance witness; they must never be transplanted here.
            parts=[]
            for target in (row.get("target_body_glbs") or {}).values():
                target=Path(target)
                if not target.is_file():continue
                support=export.GLB(target)
                for n in support.mesh_names():
                    data=support.data(n)
                    if any(x in data.get("material","").casefold() for x in ("pierc","pube","nail")):continue
                    parts.append(data["V"][data["F"]])
            if not parts:return False
            body=np.vstack(parts)
        rows[p]=(out,rep,src,dst,report,body)
        for name in report["meshes"]:
            key=(p,name);sources[key]=src.data(name);fitted[key]=dst.data(name)
    pairs=cross_domain_edges(sources)
    pairs=[pair for pair in pairs if pair[0][0]!=pair[2][0]]
    groups=seam_groups(pairs,sources)
    changed={};chosen_radius=None
    if pairs and not all(np.linalg.norm(fitted[a]["V"][i]-fitted[b]["V"][j])<=1e-7 for a,i,b,j in pairs):
        body=np.vstack([row[-1] for row in rows.values()])
        changed,chosen_radius=_choose_join(sources,fitted,pairs,groups,
            {p:row[-1] for p,row in rows.items()},body,
            lambda proposed:_narrow_join_motion_safe(rows,fitted,proposed,batch,export))
        if changed is None:
            raise ValueError("Cannot preserve the source cross-model garment seam without creating new intersections")
    seam_changed=set(changed)
    from .outfit_layers import repair
    working={k:dict(d,V=changed.get(k,d["V"]))for k,d in fitted.items()}
    layers,layer_report=repair(rows,batch,export,sources,working)
    changed.update(layers)
    if not changed:return False
    if any(np.linalg.norm(changed.get(a,fitted[a]["V"])[i]-changed.get(b,fitted[b]["V"])[j])>1e-7 for a,i,b,j in pairs):
        raise ValueError("Outfit layer refinement changed an authored garment join")
    with TemporaryDirectory(prefix="outfit-seams-",dir=next(iter(rows.values()))[0].parent) as tmp:
        staged=[]
        for p,(out,rep,src,dst,report,body) in rows.items():
            pos={k[1]:v for k,v in changed.items() if k[0]==p}
            if not pos:continue
            skin={n:{"weights":dst.data(n)["W"],"joint_names":dst.data(n)["joint_names"],"stage":{}} for n in pos}
            stage=Path(tmp)/f"{len(staged)}.glb"
            export._patch_positions_and_detach_body(out,stage,pos,skin,set())
            checked=export.GLB(stage)
            for n,v in pos.items():
                if not np.array_equal(checked.data(n)["V"].astype(np.float32),v):raise ValueError("Cross-model seam export changed position storage")
                if not np.array_equal(checked.data(n)["W"],dst.data(n)["W"]):raise ValueError("Cross-model seam export changed authored skinning")
            export._validate_xiv_weighted_bone_budget(export.GLBEditor(stage))
            if any(k[0]==p for k in seam_changed):
                report["solve"]["cross_model_seams"]={"joined_edges":len(pairs)//2,"joined_vertices":len(groups),"relaxation_radius_mm":chosen_radius*1000,"max_adjustment_mm":max(float(np.linalg.norm(pos[n]-dst.data(n)["V"],axis=1).max()*1000) for n in pos if (p,n) in seam_changed)}
            if any(k[0]==p for k in layers):
                report["solve"]["outfit_layer_clearance"]=layer_report
            stage_rep=stage.with_suffix(".json");stage_rep.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
            staged.append((stage,out,stage_rep,rep))
        for a,b,c,d in staged:a.replace(b);c.replace(d)
    if seam_changed:
        print(f"[LoBoFit] Preserved {len(groups)} cross-model garment seam vertices.",file=sys.stderr,flush=True)
    if layer_report:
        print(f"[LoBoFit] Restored clearance for {len(layer_report)} cross-model garment layer pair(s).",file=sys.stderr,flush=True)
    return True


def finalize(spec_path,spec,result,export):
    batch=discover_batch(spec_path,spec)
    if len(batch)<2:return result
    lock=sorted(batch)[0].parent/".ravafit-outfit-seams.lock"
    with _lock(lock):
        if reconcile(batch,export):
            return _read(Path(spec["output_glb"]).with_suffix(".ravafit.json"))
    return result
