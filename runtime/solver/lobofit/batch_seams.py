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
from .production_spec import excluded_anatomical_material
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


def _work_kind(folder):
    # Both entrypoints prepare an explicit outfit of coordinated models.
    if "-race-swap-" in folder.name:return "race-swap"
    if "-outfit-" in folder.name:return "outfit"
    return None


def discover_batch(spec_path,spec):
    spec_path=Path(spec_path).resolve();root=spec_path.parent.parent
    kind=_work_kind(spec_path.parent)
    if spec_path.name!="conversion.json" or kind is None:
        return {spec_path:spec}
    artifacts=_artifact_paths(spec,root)
    if not artifacts:return {spec_path:spec}
    found={spec_path:spec};pending={}
    for folder in root.iterdir():
        p=folder/"conversion.json"
        if p==spec_path or _work_kind(folder)!=kind or not p.is_file():continue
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
    from .source_body_cutaway import body_faces
    optional={(r["output_mesh"]) for key in ("piercing_suppression","body_hair_suppression")
              for r in report.get("transplant",{}).get(key,[])}
    # Also exclude adornments expressly established as optional by the
    # individual fit's clearance review. Everything else is anatomical.
    review=report.get("solve",{}).get("geometry_review",{})
    for key in ("optional_piercing_contacts","optional_body_hair_contacts"):
        optional.update(r["body"] for r in review.get(key,[]))
    result=[]
    for item in report.get("transplant",{}).get("inserted",[]):
        if item["name"] in optional or excluded_anatomical_material(item.get("material","")):continue
        d=g.data(item["name"]);f=body_faces(report.get("transplant",{}).get("body_suppression"),item["name"],d["F"])
        if len(f):result.append(d["V"][f])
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
        anatomy[p]=surface(dst,body_names,names,report.get("transplant",{}).get("body_suppression"))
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

def _qualify_batch_weights(rows,sources,fitted,changed,progress=None):
    from .rig import landmarks
    from .motion_skin import native_pose_pairs,native_donor_weights,surface,compound_pose_pairs
    from .batch_motion import guard
    src=max((row[2]for row in rows.values()),key=lambda g:len(landmarks(g)))
    dst=max((row[3]for row in rows.values()),key=lambda g:len(landmarks(g)))
    sn=list(landmarks(src));tn=list(landmarks(dst));pairs=native_pose_pairs(src,sn,dst,tn,distal=True)
    if not pairs:return {},{"status":"missing_common_native_pose"}
    domains={};proposed={};S={};T={}
    for model,(out,rep,original,target,report,body) in rows.items():
        sidecar=out.with_suffix(".motion-baseline.npz")
        if not sidecar.is_file():return {},{"status":"missing_weight_baseline"}
        with np.load(sidecar,allow_pickle=False)as z:
            for i,n in enumerate(z["names"]):
                n=str(n);k=model,n;d=sources[k];f=fitted[k]
                W=native_donor_weights(z[f"w{i}"],list(z[f"j{i}"]),tn)
                final=native_donor_weights(f["W"],f["joint_names"],tn)
                domains[k]=dict(V=d["V"],Q=changed.get(k,f["V"]),F=d["F"],WS=native_donor_weights(d["W"],d["joint_names"],sn),WT=W,joint_names=sn)
                if not np.array_equal(W,final):proposed[k]=final
        source_body=surface(original,report.get("source_body_meshes",[]),sn)
        target_body=surface(target,[item["name"]for item in report.get("transplant",{}).get("inserted",[])],tn,report.get("transplant",{}).get("body_suppression"))
        if source_body is not None and target_body is not None:S[model]=source_body;T[model]=target_body
    retained_source=dict(S);retained_target=dict(T)
    # The source omitted this equipment's body entirely. Its actual visible
    # neighbouring skin is still a motion authority, on each native rig.
    # Never pose a fictitious full hidden reference body.
    def combined(parts):
        vv=[];ff=[];ww=[];offset=0
        for v,f,w in parts:
            vv.append(v);ff.append(f+offset);ww.append(w);offset+=len(v)
        return np.vstack(vv),np.vstack(ff),np.vstack(ww)
    if S and T:
        source_peer,target_peer=combined(list(S.values())),combined(list(T.values()))
        for model,row in rows.items():
            rep=row[4]
            if model not in S and not rep.get("source_contains_body",True) and not rep.get("fit_only",True):
                S[model]=source_peer;T[model]=target_peer
    # Propose per-model and whole-anatomy native weights together, then
    # qualify once against the original serialized weights. This avoids
    # repeating the full raw intersection sweep on accepted whole-body fields.
    compounds=compound_pose_pairs(src,sn,dst,tn,extended=True);poses=pairs+compounds
    final={k:d["WT"]for k,d in domains.items()}
    local_report={"status":"combined_native_motion_qualification","compound_poses":len(compounds)}
    shared_report={"status":"no_actual_native_skin"};combined_report=None
    current={k:proposed.get(k,d["WT"])for k,d in domains.items()}
    caps={}
    if retained_source and retained_target:
        from .shared_motion_donor import qualify
        from multi_primitive_glb import mesh_domains
        try:
            for k in domains:
                _,parts,_=mesh_domains(rows[k[0]][3],k[1])
                caps[k]=min(4*sum(j is not None for j in part.joints_accessors)for part in parts)
            shared,shared_report=qualify(domains,current,S,T,retained_source,retained_target,
                src,dst,sn,tn,poses,lambda k:caps[k],progress=progress,combined=True)
            if shared:final.update(shared)
        except (ValueError,KeyError,IndexError,np.linalg.LinAlgError) as ex:
            shared_report={"status":"unavailable","reason":str(ex)}
    if shared_report.get("status")!="accepted" and not(shared_report.get("status")=="native_motion_inspected" and not proposed):
        # Do not lose a previously safe local motion field if a combined
        # proposal is not source-visible-qualified or skin is unavailable.
        # This is the same native motion guard, not an alternate geometry fit.
        combined_report=shared_report
        accepted,local_report=guard(domains,proposed,poses,S,T,progress=progress)
        local_report["compound_poses"]=len(compounds)
        current={k:accepted.get(k,d["WT"])for k,d in domains.items()}
        final=dict(current)
        if caps and retained_source and retained_target:
            try:
                shared,shared_report=qualify(domains,current,S,T,retained_source,retained_target,
                    src,dst,sn,tn,poses,lambda k:caps[k],progress=progress)
                final.update(shared)
            except (ValueError,KeyError,IndexError,np.linalg.LinAlgError) as ex:
                shared_report={"status":"unavailable","reason":str(ex)}
    report=dict(local_report,shared_source_region_motion=shared_report)
    if shared_report.get("status")=="accepted":
        report={"status":"accepted","qualification":"source_relative_native_visible_motion",
                "local_native_guard":local_report,"shared_source_region_motion":shared_report,
                "poses":shared_report.get("qualification",{}).get("poses",0),
                "compound_poses":len(compounds),
                "final_seam_witnesses":shared_report.get("qualification",{}).get("final_seam_witnesses",0)}
    else:
        # Local native invariants alone are not the whole-outfit visible
        # motion qualification. Preserve the compatible fitted output, but
        # state the limitation explicitly rather than reporting a full pass.
        report["status"]="native_motion_warning"
        report["qualification"]="local_native_only"
        if progress:progress("WARNING: Full source-visible native motion was not qualified; retained the separately guarded local weights.")
    if combined_report is not None:report["combined_motion_attempt"]=combined_report
    result={}
    for k in domains:
        current_output=proposed.get(k,domains[k]["WT"]);actual=final[k]
        if not np.array_equal(current_output,actual):
            result[k]=native_donor_weights(actual,tn,fitted[k]["joint_names"])
    return result,report


def reconcile(batch,export):
    rows={};sources={};fitted={};groups_by_model={};retained={}
    for p,row in batch.items():
        out=Path(row["output_glb"]);rep=out.with_suffix(".ravafit.json")
        if not out.is_file() or not rep.is_file():return False
        report=_read(rep)
        if not report.get("ok"):return False
        src=export.GLB(Path(row.get("source_rest_glb") or row["source_glb"]))
        dst=export.GLB(out);body=_anatomy(dst,report)
        if body is not None:retained[p]=body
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
                    material=data.get("material","").casefold()
                    if excluded_anatomical_material(material) or any(x in material for x in ("pierc","pube","nail")):continue
                    parts.append(data["V"][data["F"]])
            body=np.vstack(parts) if parts else None
        rows[p]=(out,rep,src,dst,report,body)
        for name in report["meshes"]:
            key=(p,name);sources[key]=src.data(name);fitted[key]=dst.data(name)
    # One batch finalization even if several workers finish in the same
    # instant. The final report is the transaction-local completion marker.
    if all("whole_outfit_motion" in row[4].get("solve",{}) and "whole_outfit_clearance" in row[4].get("solve",{}) for row in rows.values()):return True
    if retained:
        peer=np.vstack(list(retained.values()))
        for p,row in list(rows.items()):
            report=row[4]
            if p not in retained and not report.get("source_contains_body",True) and not report.get("fit_only",True):
                rows[p]=(*row[:-1],peer)
    if any(row[-1] is None for row in rows.values()):return False
    from .native_clearance_gate import export_aggregate_clearance,clearance_preview_allowed
    evidence=[]
    for row in rows.values():
        geom=row[4].get("solve",{}).get("geometry_review",{})
        native=geom.get("serialized_body",{}).get("meshes",{})
        for name,r in geom.get("meshes",{}).items():
            evidence.append(native.get(name,{}).get("native_qualification") or r.get("native_qualification") or r.get("source_qualification"))
    combined=export_aggregate_clearance(evidence)
    if combined["status"]=="failed":
        if not clearance_preview_allowed(combined,all(row.get("allow_clearance_preview") is True for row in batch.values())):
            raise ValueError("RavaFit cumulative outfit clearance exceeds the quality margin")
        warning="PREVIEW ONLY: whole-outfit clearance failed: "+combined.get("reason","")
        for row in rows.values():
            row[4]["quality_qualified"]=False
            row[4].setdefault("warnings",[]).append(warning)
        print(f"[LoBoFit] WARNING: {warning}",file=sys.stderr,flush=True)
    if combined["status"]=="tolerated_warning":
        warning=f"FIT QUALITY WARNING: whole outfit has {combined['affected_fraction']*100:.2f}% affected surface within the 10% export margin; inspect in game."
        for row in rows.values():
            row[4]["quality_qualified"]=False
            row[4].setdefault("warnings",[]).append(warning)
        print(f"[LoBoFit] WARNING: {warning}",file=sys.stderr,flush=True)
    all_pairs=cross_domain_edges(sources)
    pairs=[pair for pair in all_pairs if pair[0][0]!=pair[2][0]]
    groups=seam_groups(pairs,sources)
    changed={};chosen_radius=None
    if pairs and not all(np.linalg.norm(fitted[a]["V"][i]-fitted[b]["V"][j])<=1e-7 for a,i,b,j in pairs):
        raise ValueError("Unified fit did not preserve a certified source seam; no post-fit geometry change is permitted")
    seam_changed=set(changed)
    # All geometry fitting and source-relative layer clearance already ran
    # once in the shared authored driver, before native export. Do not fit
    # the outfit again after individual models have been serialized.
    try:
        weight_changes,motion_report=_qualify_batch_weights(rows,sources,fitted,changed,
            progress=lambda msg:print(f"[LoBoFit] {msg}",file=sys.stderr,flush=True))
    except (ValueError,KeyError,IndexError,np.linalg.LinAlgError) as ex:
        # Optional motion proposals must not make an otherwise valid native
        # outfit unusable when its independent rig basis cannot be compared.
        # Restore the verified, already serialized native baseline; never
        # drop active joint mass to manufacture a common QA skeleton.
        from .motion_skin import native_donor_weights
        weight_changes={}
        for model,row in rows.items():
            sidecar=row[0].with_suffix(".motion-baseline.npz")
            if not sidecar.is_file():continue
            with np.load(sidecar,allow_pickle=False)as z:
                for i,n in enumerate(z["names"]):
                    k=model,str(n);cur=fitted[k];w=native_donor_weights(z[f"w{i}"],list(z[f"j{i}"]),cur["joint_names"])
                    if not np.array_equal(w,cur["W"]):weight_changes[k]=w
        warning=f"Optional whole-outfit motion refinement could not be qualified on these native rigs: {ex}. Preserved baseline native weights."
        motion_report={"status":"native_baseline_preserved","reason":str(ex)}
        for row in rows.values():row[4].setdefault("warnings",[]).append(warning)
        print(f"[LoBoFit] WARNING: {warning}",file=sys.stderr,flush=True)
    if changed:
        raise ValueError("Motion qualification attempted to change locked fitted geometry")
    if not changed and not weight_changes:
        for _,rep,_,_,report,_ in rows.values():
            report["solve"]["whole_outfit_motion"]=motion_report
            report["solve"]["whole_outfit_clearance"]=combined
            temp=rep.with_suffix(".motion-qualified.tmp");temp.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8");temp.replace(rep)
        return True
    if any(np.linalg.norm(changed.get(a,fitted[a]["V"])[i]-changed.get(b,fitted[b]["V"])[j])>1e-7 for a,i,b,j in pairs):
        raise ValueError("Outfit layer refinement changed an authored garment join")
    with TemporaryDirectory(prefix="outfit-seams-",dir=next(iter(rows.values()))[0].parent) as tmp:
        staged=[]
        for p,(out,rep,src,dst,report,body) in rows.items():
            pos={k[1]:v for k,v in changed.items() if k[0]==p}
            for k in weight_changes:
                if k[0]==p:pos.setdefault(k[1],dst.data(k[1])["V"].astype(np.float32))
            report["solve"]["whole_outfit_motion"]=motion_report
            report["solve"]["whole_outfit_clearance"]=combined
            if not pos:
                stage_rep=Path(tmp)/f"{len(staged)}-report.json";stage_rep.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8");staged.append((None,out,stage_rep,rep));continue
            skin={n:{"weights":weight_changes.get((p,n),dst.data(n)["W"]),"joint_names":dst.data(n)["joint_names"],"stage":{}} for n in pos}
            stage=Path(tmp)/f"{len(staged)}.glb"
            export._patch_positions_and_detach_body(out,stage,pos,skin,set())
            checked=export.GLB(stage)
            for n,v in pos.items():
                if not np.array_equal(v,dst.data(n)["V"].astype(np.float32)):
                    raise ValueError("Motion qualification changed fitted geometry")
                if not np.array_equal(checked.data(n)["V"].astype(np.float32),v):raise ValueError("Cross-model seam export changed position storage")
                if (p,n) not in weight_changes and not np.array_equal(checked.data(n)["W"],dst.data(n)["W"]):raise ValueError("Cross-model seam export changed authored skinning")
                if (p,n) in weight_changes and (not np.isfinite(checked.data(n)["W"]).all()or not np.allclose(checked.data(n)["W"],weight_changes[p,n],atol=(1./255)+1e-6)):
                    raise ValueError("Whole-outfit motion weight serialization changed selected weights")
            export._validate_xiv_weighted_bone_budget(export.GLBEditor(stage))
            if any(k[0]==p for k in seam_changed):
                report["solve"]["cross_model_seams"]={"joined_edges":len(pairs)//2,"joined_vertices":len(groups),"relaxation_radius_mm":chosen_radius*1000,"max_adjustment_mm":max(float(np.linalg.norm(pos[n]-dst.data(n)["V"],axis=1).max()*1000) for n in pos if (p,n) in seam_changed)}
            report["solve"]["whole_outfit_motion"]=motion_report
            stage_rep=stage.with_suffix(".json");stage_rep.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
            staged.append((stage,out,stage_rep,rep))
        for a,b,c,d in staged:
            if a is not None:a.replace(b)
            c.replace(d)
    if seam_changed:
        print(f"[LoBoFit] Preserved {len(groups)} cross-model garment seam vertices.",file=sys.stderr,flush=True)
    return True


def finalize(spec_path,spec,result,export):
    batch=discover_batch(spec_path,spec)
    if not batch:return result
    lock=sorted(batch)[0].parent/".ravafit-outfit-seams.lock"
    with _lock(lock):
        updated=reconcile(batch,export)
        reports=[Path(row["output_glb"]).with_suffix(".ravafit.json")for row in batch.values()]
        if all(p.is_file()for p in reports):
            for p in reports:
                data=_read(p)
                if not data.get("ok"):break
            else:
                for p in reports:
                    shape=_read(p).get("solve",{}).get("authored_shape",{})
                    for key,prefix,suffix in (("transaction_geometry_cache",".ravafit-authored-",".npz"),
                                              ("transaction_input_index",".ravafit-authored-input-",".json")):
                        cache=shape.get(key)
                        if not cache:continue
                        q=Path(cache).resolve()
                        # Clean only the exact generated transaction cache in this
                        # Work root, never arbitrary data supplied in a report.
                        if q.parent==spec_path.resolve().parent.parent and q.name.startswith(prefix) and q.suffix==suffix:q.unlink(missing_ok=True)
        if updated:return _read(Path(spec["output_glb"]).with_suffix(".ravafit.json"))
    return result
