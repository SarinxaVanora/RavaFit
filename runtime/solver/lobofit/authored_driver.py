"""The single shape-first geometry driver for all RavaFit body conversions.

One body-derived field from untouched source anatomy, one shared source
differential transport, and geometry-certified structural/terminal
construction. No prior fitted models or serialized preview coordinates.
Native export and source-relative/motion qualification remain outside this
geometry stage. Failed qualification never silently runs another solver.
"""
from pathlib import Path
import numpy as np
from surface_distance import closest_surface
from .authored_body_field import build,fit_domains
from .authored_differential import source_fit
from .authored_structure import propose as structure
from .regional_construction_batch import propose_outfit,select_terminal_domain
from .regional_construction import ConstructionUnavailable
from .native_contact_runtime import source_anatomy
from .native_bridge import validate_proxy_skin


def _selected_region_identity(model, row, side):
    # Material selections can be unioned, but different native anatomy or
    # surface modes cannot be treated as interchangeable.
    selected=row.get(side)
    mode=row.get("source_mode",model.get("source_body_mode","rbody")) if side=="source" else None
    return (None if selected is None else {k:v for k,v in selected.items() if k!="support_materials"},
            row.get(side+"_race_code",model.get(side+"_race_code")),
            row.get(side+"_support_surface","body"),mode)


def source_compatible_peers(spec):
    """Partition actual selected source anatomy without changing any choice.

    A transaction may include independently authored accessories or garments.
    They can be fitted against their own reference with the same driver,
    while the original transaction still undergoes whole-outfit seam and
    motion qualification. The partition is deterministic for every worker
    and only excludes overlapping, genuinely different source selections.
    """
    models=sorted([spec,*spec.get("_authored_batch_specs",[])],
                  key=lambda m:(bool(m.get("fit_only")),m["source_glb"]))
    groups=[]
    targets={}
    for model in models:
        source={}
        for row in model["slots"]:
            if row.get("temporary_support"):continue
            slot=row["slot"]
            target=_selected_region_identity(model,row,"target")
            if slot in targets and targets[slot]!=target:
                raise ValueError(f"Choose the same target body for {slot} on all outfit pieces.")
            targets[slot]=target
            source[slot]=_selected_region_identity(model,row,"source")
        compatible=next((g for g in groups if all(k not in g[0] or g[0][k]==v for k,v in source.items())),None)
        if compatible is None:
            compatible=({},[])
            groups.append(compatible)
        compatible[0].update(source)
        compatible[1].append(model)
    for _,members in groups:
        if any(m["source_glb"]==spec["source_glb"] for m in members):
            return [m for m in members if m["source_glb"]!=spec["source_glb"]]
    return []


def shared_body_spec(spec, *, support_models=()):
    """Merge exact selected anatomical regions for the certified transaction.

    Per-model flags still control native body insertion; the geometry field
    always sees the same explicitly selected source and target anatomy.
    """
    from copy import deepcopy
    from .production_spec import SLOTS,complete_slots
    rows={}
    models=sorted([spec,*spec.get("_authored_batch_specs",[])],key=lambda r:r["source_glb"])
    for model in models:
        for raw in model["slots"]:
            if raw.get("temporary_support"):continue
            row=deepcopy(raw);slot=row["slot"]
            for side in ("source","target"):
                row.setdefault(side+"_race_code",model.get(side+"_race_code"))
            if slot not in rows:
                rows[slot]=row
                continue
            previous=rows[slot]
            for side in ("source","target"):
                a,b=previous[side],row[side]
                a_id=None if a is None else {k:v for k,v in a.items()if k!="support_materials"}
                b_id=None if b is None else {k:v for k,v in b.items()if k!="support_materials"}
                if a_id!=b_id or previous.get(side+"_race_code")!=row.get(side+"_race_code"):
                    raise ValueError(f"Conflicting source/target support for authored region {slot}")
                if a is None:continue # literal vanilla support is loaded by complete_slots
                if a.get("support_materials")is not None and b.get("support_materials")is not None:
                    a["support_materials"]=sorted(set(a["support_materials"])|set(b["support_materials"]))
                else:a.pop("support_materials",None)
            # Slot-specific surface mode still has to agree, because
            # differently exposed anatomy cannot be silently substituted.
            for side in ("source","target"):
                if previous.get(side+"_support_surface","body")!=row.get(side+"_support_surface","body"):
                    raise ValueError(f"Conflicting anatomical surface mode for {slot}")
    # An independent source group still needs the same chosen anatomical
    # regions elsewhere on the outfit. Borrow unambiguous references only;
    # never override a group's own selected source or transplant extra skin.
    for slot in SLOTS:
        if slot in rows:continue
        candidates=[(m,r) for m in support_models for r in m["slots"]
                    if r["slot"]==slot and not r.get("temporary_support")]
        if not candidates:continue
        first,row=candidates[0]
        if any(_selected_region_identity(first,row,side)!=_selected_region_identity(m,r,side)
               for m,r in candidates[1:] for side in ("source","target")):continue
        row=deepcopy(row)
        for side in ("source","target"):
            row.setdefault(side+"_race_code",first.get(side+"_race_code"))
            if row[side] is not None:
                materials=[r[side].get("support_materials") for _,r in candidates]
                if all(m is not None for m in materials):
                    row[side]["support_materials"]=sorted(set().union(*materials))
                else:row[side].pop("support_materials",None)
        rows[slot]=row
    from .shared_payload_alignment import alignments_equivalent
    shared_rigs={side:{} for side in ("source","target")}
    for model in [*models,*support_models]:
        for side in shared_rigs:
            for race,pair in (model.get("shared_payload_rigs")or {}).get(side,{}).items():
                old=shared_rigs[side].get(race)
                if old is not None and not alignments_equivalent(old,pair):
                    raise ValueError(f"Conflicting shared {side} bind frames for c{race}")
                shared_rigs[side].setdefault(race,pair)
    selected=[rows[k]for k in SLOTS if k in rows]
    canonical=models[0]
    out=dict(spec,shared_payload_rigs=shared_rigs,slots=selected,model_slot=selected[0]["slot"],
             _authored_output_model_slot=spec.get("model_slot"))
    # Use the same actual reference rig for each output worker. Keep the
    # worker's own source_glb untouched for native vertex/weight export.
    out["_authored_reference"]={
        "source_rest_glb":canonical.get("source_rest_glb")or canonical["source_glb"],
        "target_rig_glb":canonical.get("target_rig_glb")or canonical["source_glb"],
        "target_skeleton":canonical.get("target_skeleton")}
    return complete_slots(out)


def solve_models(source,target,models,source_skin,*,progress=None,posed_terminal=False,local_provider=None,local_batch_provider=None,stage_observer=None,native_clearance=False,native_regions=()):
    """models maps native model identifiers to untouched garment V/F domains."""
    field=build(source,target,progress)
    domains={(model,n):data for model,parts in models.items()for n,data in parts.items()}
    raw={};model_reports={}
    for model,parts in models.items():
        mapped,info=fit_domains(field,parts,source_skin)
        raw.update({(model,n):v for n,v in mapped.items()});model_reports[str(model)]=info
    # The visually approved source workflow used the common anatomical
    # field for terminal assemblies, retaining the local source-shape
    # objective in the surrounding regions. Derive that choice from actual
    # source anatomical influence mass, not model/slot/race labels. Blend
    # the same terminal field into nearby source geometry continuously.
    from .authored_region_weights import source_region_weights
    from .reference.bone_projection import KeyBonesNames
    distal=[i for i,n in enumerate(KeyBonesNames)if n.endswith(("ForeArm","Hand","Leg","Foot")) and not n.endswith("UpLeg")]
    extra=list(range(len(KeyBonesNames),source.LBS_weight.shape[1]))
    distal+=extra
    endpoints=[i for i,n in enumerate(KeyBonesNames)if n.endswith(("Hand","Foot"))]+extra
    terminal_models=set();region_reports={}
    for model,parts in models.items():
        mass_total=terminal_mass=endpoint_mass=0.
        for data in parts.values():
            v0,f0=data["V"],data["F"];tri=v0[f0]
            a=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)/6
            m=np.bincount(f0.ravel(),weights=np.repeat(a,3),minlength=len(v0))
            rw=source_region_weights(v0,source)
            mass_total+=float(m.sum());terminal_mass+=float(m@rw[:,distal].sum(1))
            endpoint_mass+=float(m@rw[:,endpoints].sum(1))
        fraction=terminal_mass/max(mass_total,1e-12);end_fraction=endpoint_mass/max(mass_total,1e-12)
        # Require a real terminal witness rather than treating a long
        # hanging garment that happens to cover the shin as a terminal.
        if fraction>=.65 and end_fraction>=.12:terminal_models.add(model)
        region_reports[str(model)]={"terminal_anatomical_area":fraction,"terminal_endpoint_area":end_fraction,
                                    "local_shape":model not in terminal_models}
    # Reproduce the accepted original stage order: solve retained-source
    # clearance on the terminal assemblies first, then carry that exact
    # source-space displacement into adjacent charts. The original join
    # uses the closest terminal assembly's own anatomical detail field.
    from .authored_surface_pressure import refine as terminal_pressure
    terminal_order=sorted(terminal_models)
    terminal_surfaces={model:np.vstack([d["V"][d["F"]]for d in models[model].values()])for model in terminal_order}
    if terminal_order:
        tk=[k for k in domains if k[0] in terminal_models]
        toff=np.r_[0,np.cumsum([len(domains[k]["V"])for k in tk])]
        tv=np.vstack([domains[k]["V"]for k in tk]);tq=np.vstack([raw[k]for k in tk]);tf=np.vstack([domains[k]["F"]+toff[i]for i,k in enumerate(tk)])
        corrected,pressure_report,pressure=terminal_pressure(tv,tf,tq,source,target,source_skin,progress,return_field=True)
        for i,k in enumerate(tk):raw[k]=corrected[toff[i]:toff[i+1]]
    else:
        pressure_report={"status":"no_terminal_domain"}
        pressure=lambda v:np.zeros_like(v)
    local_models={model:parts for model,parts in models.items()if model not in terminal_models}
    local_results=local_batch_provider(local_models) if local_batch_provider is not None and local_models else {}
    for model,parts in models.items():
        if (local_provider is None and local_batch_provider is None) or model in terminal_models:continue
        local=local_results[model] if model in local_results else local_provider(model,parts)
        if set(local)!=set(parts):raise ValueError("Incomplete source local shape guidance")
        for n,data in parts.items():
            v=data["V"];p=np.asarray(local[n],dtype=np.float32)
            if not terminal_order:raw[model,n]=p;continue
            distances=np.column_stack([closest_surface(v,terminal_surfaces[k])[3]for k in terminal_order])
            nearest=distances.argmin(1);distance=distances.min(1)
            t=np.clip((.04-distance)/.025,0,1);t=t*t*(3-2*t)
            z=p.copy()
            for i,terminal in enumerate(terminal_order):
                ids=np.flatnonzero((nearest==i)&(t>0))
                if not len(ids):continue
                vsub=v[ids];detail=model_reports[str(terminal)]["surface_detail_blend"]
                dest=field.predict(vsub,detail)+pressure(vsub)
                z[ids]=p[ids]+t[ids,None]*(dest-p[ids])
            raw[model,n]=z
    from .native_distal_skin_field import build as build_native_distal,pressure as distal_pressure
    distal_report=[]
    for owner,source_refs,target_refs,source_points,target_points in sorted(native_regions,key=lambda r:r[0]):
        try:regional=build_native_distal(source_refs,target_refs,source_points,target_points,progress)
        except (ValueError,KeyError,np.linalg.LinAlgError) as ex:
            distal_report.append(dict(owner=owner,status="unavailable",reason=str(ex)))
            continue
        if regional is None:continue
        transform,skin0,skin1,region_support=regional
        counts={};proposed={}
        for k,d in domains.items():
            q,count=transform(d["V"],raw[k])
            if count:counts[str(k)]=count;proposed[k]=q
        own=[k for k in domains if k[0]==owner]
        if not own or not proposed:continue
        off=np.r_[0,np.cumsum([len(domains[k]["V"]) for k in own])]
        v=np.vstack([domains[k]["V"] for k in own]);f=np.vstack([domains[k]["F"]+off[i] for i,k in enumerate(own)])
        q=np.vstack([proposed.get(k,raw[k]) for k in own])
        for spacing,cap in ((.010,.0015),(.008,.0006)):
            delta=distal_pressure(v,f,q,skin0,skin1,spacing,cap,region_support)
            q=(q+delta(v)).astype(np.float32)
            for k,d in domains.items():
                if k[0]!=owner and k in proposed:
                    proposed[k]=(proposed[k]+delta(d["V"])).astype(np.float32)
        for i,k in enumerate(own):proposed[k]=q[off[i]:off[i+1]]
        from surface_distance import crossings
        source_inside=closest_surface(v,skin0)[2]< -1e-5
        authored=set(crossings(v[f],skin0)[:,0])
        def clearance(x):
            sd=closest_surface(x,skin1)[2]
            return (int(np.sum((~source_inside)&(sd< -1e-5))),len(set(crossings(x[f],skin1)[:,0])-authored),float(np.maximum(-sd[~source_inside],0).sum()))
        before=clearance(np.vstack([raw[k]for k in own]));after=clearance(q)
        # Select the actual native source-field only when it improves the
        # affected region's own contact rather than overriding a better fit.
        accepted=after[0]<=before[0] and after[2]<=before[2]+1e-6 and after[1]<=before[1]
        if accepted:raw.update(proposed)
        distal_report.append(dict(owner=owner,vertices=counts,before=before,after=after,accepted=accepted))
        if progress:progress(f"Native distal contact: {before} -> {after}; accepted={accepted}")
    if stage_observer is not None:stage_observer(raw)
    base_report={"driver":"authored_shared_native_field","body_field":field.report,"models":model_reports,
                 "source_cutaway_map":{"source":field.control_pairs[0].astype("f4").tolist(),"target":field.control_pairs[1].astype("f4").tolist()},
                 "source_contact_anchors":{"status":"replaced_approximation_with_original_terminal_clearance"},
                 "source_retained_pressure":pressure_report,"regional_source_shape":region_reports,"native_distal_registration":distal_report}
    return finish_models(source,target,models,source_skin,raw,base_report,progress=progress,posed_terminal=posed_terminal,native_clearance=native_clearance)


def finish_models(source,target,models,source_skin,raw,base_report,*,progress=None,posed_terminal=False,native_clearance=False):
    """Deterministic continuation of the original source-region fitting stages."""
    domains={(model,n):data for model,parts in models.items()for n,data in parts.items()}
    keys=list(domains);off=np.r_[0,np.cumsum([len(domains[k]['V'])for k in keys])]
    v=np.vstack([domains[k]['V']for k in keys]);q=np.vstack([raw[k]for k in keys])
    f=np.vstack([domains[k]['F']+off[i]for i,k in enumerate(keys)])
    smooth=source_fit(v,q,f,k=48)
    fitted={k:dict(domains[k],V=smooth[off[i]:off[i+1]].astype(np.float32))for i,k in enumerate(keys)}
    S=source.vertices[source.faces];T=target.vertices[target.faces]
    from .authored_quality_restore import restore as restore_local_quality
    quality_restored={}
    for model,parts in models.items():
        md={(model,n):domains[model,n]for n in parts}
        restored,rows=restore_local_quality(md,raw,{k:fitted[k]['V']for k in md},S,T)
        for k,p in restored.items():fitted[k]['V']=p
        quality_restored[str(model)]=rows
        if rows and progress:progress(f"Source-local layer restoration: {len(rows)} certified inversions.")
    terminal=[];term_report=None
    # The final whole-terminal construction used by the visually accepted
    # shoe fit: actual hidden source foot and calf, one source-authored shell.
    # Missing retained source support or a source-authored posed terminal
    # must not manufacture an anatomical shell.
    if not posed_terminal and source_skin is not None and len(source_skin):
        try:
            _,terminal=select_terminal_domain(domains,source.native_points)
            proposal,term_report=propose_outfit(domains,fitted,S,T,
                source.native_points,target.native_points,source_skin)
            for k,p in proposal.items():fitted[k]['V']=p
        except (ConstructionUnavailable,KeyError,ValueError,np.linalg.LinAlgError) as ex:
            term_report={"status":"unavailable","reason":str(ex)}
    # The final local structure stage operates on source closed components;
    # terminal shells are already expressed by the coherent construction.
    adjusted=[]
    for k in keys:
        if k in terminal:continue
        before=fitted[k]['V'];after=structure(domains[k],before,S,T)
        if not np.array_equal(before,after):
            fitted[k]['V']=after;adjusted.append((str(k[0]),k[1]))
    from .authored_structural_seating import seat_standalone
    fitted,seating_report=seat_standalone(domains,fitted,S,T,locked=terminal,progress=progress)
    # Reconcile the actual source-authored cross-domain edges at the
    # geometry stage, not after independently fitting the next item.
    from .seams import cross_domain_edges,seam_groups,relax_boundary
    from .batch_seams import _no_new_layer_contacts,_check
    pairs=cross_domain_edges(domains)
    seam_report={"joined_vertices":0,"before_gap_mm":0.,"after_gap_mm":0.,"status":"none"}
    if pairs:
        groups=seam_groups(pairs,domains)
        baseline={k:d["V"]for k,d in fitted.items()}
        gap=lambda pos:max(float(np.linalg.norm(pos[a][i]-pos[b][j]))for a,i,b,j in pairs)
        oldgap=gap(baseline);seam_report={"joined_vertices":len(groups),"before_gap_mm":oldgap*1000,"after_gap_mm":oldgap*1000,"status":"already_joined"}
        if oldgap>1e-7:
            anchors={}
            for group in groups:
                point=np.mean([baseline[k][i]for k,i in group],axis=0).astype(np.float32)
                for k,i in group:anchors.setdefault(k,{})[i]=point
            proposal={k:relax_boundary(domains[k],baseline[k],a)for k,a in anchors.items()}
            if (gap({**baseline,**proposal})<=1e-7 and
                    all(_check(baseline[k],p,domains[k]["F"],T)for k,p in proposal.items())and
                    _no_new_layer_contacts(domains,baseline,proposal)):
                for k,p in proposal.items():fitted[k]["V"]=p
                seam_report.update(status="accepted",after_gap_mm=gap({**baseline,**proposal})*1000)
            else:seam_report["status"]="geometry_guard_rejected"
    from .authored_layer_stage import refine as refine_source_layers
    fitted,layer_report=refine_source_layers(domains,fitted,S,T,locked=terminal,progress=progress)
    # A reference-only fit has no native body stage. Recover its own source
    # local geometry on exact reference witnesses. Native output instead
    # uses the real retained source/target body in the following shared stage.
    contact_report={}
    if not native_clearance:
        from .authored_contact_restore import restore as restore_contacts
        recovered,contact_report=restore_contacts(domains,{k:d['V']for k,d in fitted.items()},raw,S,T,locked=terminal,progress=progress)
        for k,v in recovered.items():fitted[k]['V']=v
    # The shared finishing stages are optional improvements, not permission
    # to discard a better result of the same fresh source-local objective.
    stage_gate={"status":"actual_native_authority_follows"}
    if not native_clearance:
        from .authored_stage_guard import choose
        selected,stage_gate=choose(domains,raw,{k:d['V']for k,d in fitted.items()},S,T,progress)
        for k,v in selected.items():fitted[k]['V']=v
    report={**base_report,"source_contact_recovery":contact_report,"source_finishing_gate":stage_gate,"source_differential":True,"terminal_construction":term_report,
            "local_quality_restoration":quality_restored,"structure_adjusted":adjusted,"standalone_structural_seating":seating_report,"source_joins":seam_report,"source_layer_order":layer_report}
    return {k:v['V']for k,v in fitted.items()},report


def source_model_authority(export,row,*,native=False,detailed=False):
    """Use the same native body-material authority as the real export."""
    from .production_spec import complete_slots
    proxy=export.GLB(Path(row["source_glb"]))
    original=export.GLB(Path(row.get("source_rest_glb")or row["source_glb"]))
    fit=complete_slots(row)
    metadata=dict(row,slots=[])
    for r in fit["slots"]:
        if r.get("temporary_support"):continue
        item=dict(r)
        for side in ("source","target"):
            item[side+"_race_code"]=item[side].get("payload_race_code",item.get(side+"_race_code"))
        metadata["slots"].append(item)
    names=export._rig_names_from_loaded_glb(proxy,row.get("rig_mesh"))
    _,_,materials,by_slot,_,tmaterials,payloads=export._load_pairs(metadata,names,proxy,export_only=True)
    body=set(export._actual_source_body_meshes(proxy,materials))
    if not native:return original,body
    from .native_contact_runtime import prepared_anatomy
    from .production_spec import native_materials
    source_skin=source_anatomy(original,body)
    targets={slot:Path(path).resolve()for slot,path in (row.get("target_body_glbs")or {}).items()}
    primary=row.get("model_slot")or metadata["slots"][0]["slot"] if metadata["slots"] else None
    if not targets and row.get("target_body_glb") and primary:targets={primary:Path(row["target_body_glb"]).resolve()}
    if source_skin is None or not targets:return (original,body,None,None,[]) if detailed else (original,body,None,None)
    for item in metadata["slots"]:
        slot=item["slot"]
        tmaterials[slot],_=native_materials(item,tmaterials[slot])
    target_skin,refs=prepared_anatomy(export,proxy,original,materials,by_slot,tmaterials,targets,primary,metadata["slots"],payloads)
    return (original,body,source_skin,target_skin,refs) if detailed else (original,body,source_skin,target_skin)


def repair_native_outfit(source,domains,fitted,skinS,skinT,*,progress=None):
    """The original accepted two-scale native skin field, followed by the
    source-relative visible layer ordering on the actually retained body."""
    from .native_contact_field import propose_native_skin_field
    from .authored_layer_stage import refine as repair_layers
    if not skinS or set(skinS)!=set(skinT):return fitted,{"status":"no_native_authority"}
    # Terminal construction is the accepted source shell. Lock its entire
    # original assembly and carry only source-near adjustments elsewhere.
    try:_,terminal=select_terminal_domain(domains,source.native_points)
    except (ConstructionUnavailable,KeyError,ValueError,np.linalg.LinAlgError):terminal=[]
    shell=np.vstack([domains[k]["V"][domains[k]["F"]]for k in terminal])if terminal else None
    d={k:dict(V=v["V"],F=v["F"],Q=fitted[k])for k,v in domains.items()}
    q,coarse=propose_native_skin_field(d,skinS,skinT,locked=terminal,lock_surface=shell,spacing=.025,progress=progress)
    for k,v in q.items():d[k]["Q"]=v
    q,fine=propose_native_skin_field(d,skinS,skinT,locked=terminal,lock_surface=shell,spacing=.018,progress=progress)
    from .native_hidden_returns import refine as restore_hidden
    q,hidden=restore_hidden(domains,q,skinS,skinT,locked=terminal,progress=progress)
    selected={k:dict(domains[k],V=v)for k,v in q.items()}
    result,layer=repair_layers(domains,selected,None,None,locked=terminal,progress=progress,native_source=skinS,native_target=skinT)
    from .native_target_field import refine as coherent_contact
    result,coherent=coherent_contact(domains,{k:v["V"]for k,v in result.items()},skinS,skinT,locked=terminal,progress=progress,rounds=1)
    return result,dict(status="native_rest_contact",coarse=coarse,fine=fine,hidden_returns=hidden,layer=layer,coherent_target_contact=coherent)


def _production_fit_uncached(export,spec,original,proxy,src_body,tgt_body,expected,body_meshes,source_materials,posed_terminal=False,root_spec=None,root_native=None):
    """Build the actual fit from an explicit prepared outfit transaction."""
    root=str(Path(spec["source_glb"]).resolve())
    models={root:{n:original.data(n)for n in sorted(expected)}}
    model_specs={root:root_spec or spec}
    native_geo={};nativeS={};nativeT={};native_regions=[]
    shared_pose=spec.get("_authored_foot_pose")
    normalized_pose=bool(posed_terminal and shared_pose is not None and getattr(shared_pose,"target_frames",{}))
    def pose_native_skin(tri):
        return shared_pose.transform(tri.reshape(-1,3)).astype(np.float32).reshape(tri.shape) if tri is not None else None
    from .rig import landmarks
    def add_region(owner,g,body,refs):
        if not refs or not body:return
        try:native_regions.append((owner,[(g,n) for n in sorted(body)],refs,landmarks(g),landmarks(refs[0][0])))
        except (ValueError,KeyError,np.linalg.LinAlgError):return
    s=source_anatomy(original,body_meshes)
    if s is not None:native_geo[root]=s
    if normalized_pose:
        g,body,skin,target,refs=source_model_authority(export,root_spec or spec,native=True,detailed=True)
        if skin is not None and target is not None:
            nativeS[root]=skin;nativeT[root]=pose_native_skin(target)
        if (root_spec or spec).get("model_slot")!="Feet":add_region(root,g,body,refs)
    elif s is not None and root_native is not None:
        nativeS[root]=s;nativeT[root]=root_native
        if not posed_terminal:
            g,body,_,_,refs=source_model_authority(export,root_spec or spec,native=True,detailed=True)
            add_region(root,g,body,refs)
    for row in sorted(spec.get("_authored_batch_specs",[]),key=lambda r:r["source_glb"]):
        key=str(Path(row["source_glb"]).resolve())
        if key==root:continue
        # Batch discovery has already certified work-local shared target
        # artifacts and the selection context. Use only the actual source.
        if normalized_pose:
            g,body,skin,target,refs=source_model_authority(export,row,native=True,detailed=True)
            target=pose_native_skin(target)
            if row.get("model_slot")!="Feet":add_region(key,g,body,refs)
        elif posed_terminal:g,body=source_model_authority(export,row);skin=source_anatomy(g,body);target=None
        else:
            g,body,skin,target,refs=source_model_authority(export,row,native=True,detailed=True)
            add_region(key,g,body,refs)
        if skin is not None and target is not None:nativeS[key]=skin;nativeT[key]=target
        if skin is not None:native_geo[key]=skin
        allowed=set(row.get("mesh_filter")or g.mesh_names())-body
        parts={n:g.data(n)for n in sorted(allowed)}
        if parts:
            models[key]=parts;model_specs[key]=row
    # Deterministic same iteration order for every independently scheduled
    # native model in the same transaction.
    models=dict(sorted(models.items()))
    target_skin=np.vstack([native_geo[k] for k in sorted(native_geo)]) if native_geo else None
    import sys
    from .authored_local_shape import fit_model,fit_models_parallel
    def emit(msg):print(f"[LoBoFit] {msg}",file=sys.stderr,flush=True)
    def local_provider(model,parts):
        return fit_model(model_specs[model],spec,parts,progress=emit)
    def local_batch_provider(parts):
        return fit_models_parallel(model_specs,spec,parts,progress=emit)
    def compute():
        fitted,report=solve_models(src_body,tgt_body,models,target_skin,
            progress=emit,posed_terminal=posed_terminal,local_provider=local_provider,local_batch_provider=local_batch_provider,native_clearance=bool(nativeS) and (not posed_terminal or normalized_pose),native_regions=native_regions)
        if nativeS and (not posed_terminal or normalized_pose):
            domains={(model,n):d for model,parts in models.items()for n,d in parts.items()}
            pose_owners={m for m,r in model_specs.items() if normalized_pose and r.get("model_slot")=="Feet" and m in nativeS}
            if pose_owners:
                from .posed_region_shape import transport,finish
                fitted,pose_shape=transport(domains,fitted,shared_pose,pose_owners)
                report["source_pose_region"]=pose_shape
                emit(f"Source-certified regional pose transport: {pose_shape['changed_vertices']} vertices.")
            fitted,native_report=repair_native_outfit(src_body,domains,fitted,nativeS,nativeT,progress=emit)
            if pose_owners:
                fitted,pose_contact=finish(domains,fitted,nativeS,nativeT,pose_owners,progress=emit)
                native_report["posed_region_contacts"]=pose_contact
            report["actual_native_rest"]=native_report
        return fitted,report
    if len(models)>1:
        from .batch_geometry_once import fingerprint,once
        key=fingerprint(src_body,tgt_body,models,model_specs,native_geo,nativeT,posed_terminal)
        transaction=Path(root).parent.parent
        cache=transaction/(".ravafit-authored-"+key+".npz")
        expected_shapes={(m,n):d["V"].shape for m,parts in models.items()for n,d in parts.items()}
        fitted,report=once(cache,key,expected_shapes,compute,emit)
        report["transaction_geometry_cache"]=str(cache)
    else:fitted,report=compute()
    return _native_output(spec,original,proxy,{n:fitted[root,n]for n in sorted(expected)},report)


def _native_output(spec,original,proxy,positions,report):
    skinning={}
    bone_map=spec.get("target_proxy_bone_map")or{}
    for n,p in positions.items():
        old=original.data(n);dest=proxy.data(n)
        if p.shape!=old["V"].shape or not np.isfinite(p).all() or not np.array_equal(old["F"],dest["F"]):
            raise ValueError(f"{n}: source vertex identity changed")
        if old.get("UV")is not None and not np.array_equal(old["UV"],dest.get("UV")):
            raise ValueError(f"{n}: source UV identity changed")
        validate_proxy_skin(old,dest,bone_map,n)
        w=np.asarray(dest["W"])
        if not np.isfinite(w).all()or np.any(w<0)or np.any(w.sum(1)<=0):
            raise ValueError(f"{n}: invalid native game weights")
        skinning[n]={"weights":w.copy(),"joint_names":list(dest["joint_names"]),
                     "stage":{"mode":"authored_shared_native_weights",
                              "exact_source_weight_preserve":not any(b in bone_map for b in old["joint_names"]),
                              "unreferenced_vertices":int(len(p)-len(np.unique(old["F"]))),
                              "degenerate_corners_restored":0}}
    return positions,skinning,report

def production_fit(export,spec,original,proxy,src_body,tgt_body,expected,body_meshes,source_materials,posed_terminal=False,root_spec=None,root_native=None):
    """Reuse exact shared geometry without rebuilding every peer body/rig."""
    peers=spec.get('_authored_batch_specs',[])
    def compute():
        return _production_fit_uncached(export,spec,original,proxy,src_body,tgt_body,expected,
            body_meshes,source_materials,posed_terminal,root_spec,root_native)
    if not peers:return compute()
    from .batch_geometry_once import input_fingerprint,read_input_index,write_input_index
    from filelock import FileLock
    root=str(Path(spec['source_glb']).resolve());transaction=Path(root).parent.parent
    signature=input_fingerprint(src_body,tgt_body,[root_spec or spec,*peers],posed_terminal)
    if signature is None:return compute()
    index=transaction/('.ravafit-authored-input-'+signature+'.json')
    expected_shapes={(root,n):original.data(n)['V'].shape for n in expected}
    # The initial worker computes the actual native geometry fingerprint
    # and writes complete verified positions. Siblings need only verify
    # the identical input bytes and their own native mesh identity.
    with FileLock(str(index)+'.lock',timeout=1800):
        hit=read_input_index(index,signature,expected_shapes)
        if hit is not None:
            import sys
            fitted,report=hit
            print('[LoBoFit] Reusing verified shared geometry without rebuilding peer anatomy.',file=sys.stderr,flush=True)
            return _native_output(spec,original,proxy,{n:fitted[root,n]for n in sorted(expected)},report)
        positions,skinning,report=compute()
        cache=report.get('transaction_geometry_cache')
        if cache:
            write_input_index(index,signature,cache)
            if index.is_file():report['transaction_input_index']=str(index)
        return positions,skinning,report
