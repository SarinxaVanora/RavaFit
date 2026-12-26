"""Production conversion entry point: LoBoFit geometry, native RavaFit export.

The old solver is not a fallback. Existing export/skin utilities are shared,
but none of the legacy mesh deformation/recovery stages are called.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import shutil
import sys
import numpy as np

from .production_spec import complete_slots, infer_layers, native_materials, optional_piercing_part, target_option_groups
from .ffxiv import run, _inputs
from .native_bridge import restore_meshes
from .foot_pose import detect as detect_foot_pose, pose_glb
from final_geometry_review import inspect_final_geometry
from surface_distance import closest_surface, crossings
from piercing_coverage import covered_components, triangle_keys, is_body_hair_material, attached_body_hair

BACKEND = "lobofit"


def review_native_clearance(original, positions, serialized, inserted, metadata_rows, payloads, *, suppress_covered=False):
    """Audit serialized anatomy separately from proven decorative surfaces."""
    native_parts=[]
    optional_parts=[]
    hair_candidates=[]
    rows={row["slot"]:row for row in metadata_rows}
    surfaces={row["slot"]:row["target_surface_materials"] for row in payloads}
    option_groups={}
    for item in inserted:
        data=serialized.data(item["name"])
        tri=data["V"][data["F"]]
        a,b,c=tri.transpose(1,0,2)
        tri=tri[np.linalg.norm(np.cross(b-a,c-a),axis=1)>1e-10]
        if not len(tri):
            continue
        slot=item["slot"]
        row=rows[slot]
        # Native skin remains authoritative. The two known body-hair
        # materials are eligible only if the actual fitting support excluded
        # them geometrically and they have independently verified skin backing.
        target_support={str(m).replace(chr(92),"/").casefold() for m in row.get("target",{}).get("support_materials",[])}
        material=item["material"].replace(chr(92),"/").casefold()
        if (slot=="Legs" and is_body_hair_material(material) and target_support
                and material not in target_support and material in {str(m).replace(chr(92),"/").casefold() for m in surfaces[slot]}):
            hair_candidates.append((item,tri))
            continue
        # Only explicitly classified piercing materials can be optional.
        if "pierc" in item["material"].casefold() and slot not in option_groups:
            option_groups[slot]=target_option_groups(row)
        extras=serialized.js["nodes"][item["node"]].get("extras")
        if optional_piercing_part(item["material"],extras,surfaces[slot],option_groups.get(slot,[]),slot,row.get("target_race_code")):
            optional_parts.append((dict(item,adornment_kind="piercing"),tri))
        else:
            native_parts.append((item,tri))
    if hair_candidates and native_parts:
        skin=np.vstack([tri for _,tri in native_parts])
        for item,tri in hair_candidates:
            data=serialized.data(item["name"])
            if attached_body_hair(data["V"],data["F"],skin):
                optional_parts.append((dict(item,adornment_kind="body_hair"),tri))
            else:
                native_parts.append((item,tri))
    else:
        native_parts.extend(hair_candidates)
    if not native_parts:
        raise ValueError("No actual native transplant triangles")
    skin=np.vstack([tri for _,tri in native_parts])
    review=inspect_final_geometry(original,positions,skin)
    suppression=[]
    if suppress_covered and optional_parts:
        cloth=np.vstack([coords[original.data(name)["F"]] for name,coords in positions.items()])
        remaining=[]
        for item,_ in optional_parts:
            data=serialized.data(item["name"])
            selected,coverage=covered_components(data["V"],data["F"],skin,cloth)
            tri=data["V"][data["F"]]
            keep=np.ones(len(tri),dtype=bool)
            if selected:
                # The MDL graft restores full native streams/part attributes
                # before suppressing these exact position-identified triangles.
                keep[selected]=False
                extras=serialized.js["nodes"][item["node"]].get("extras") or {}
                suppression.append(dict(kind=item["adornment_kind"],slot=item["slot"],native_mesh=item["target_xiv_mesh_index"],
                    native_part=int(item["target_mesh"].rsplit(".",1)[1]),material=item["material"],
                    attributes=sorted(k for k,v in extras.items() if v is True and k.startswith("atr_")),
                    output_mesh=item["name"],triangle_keys=sorted(set(triangle_keys(tri[selected]))),
                    suppressed_faces=selected,coverage=coverage))
            a,b,c=tri.transpose(1,0,2)
            keep&=np.linalg.norm(np.cross(b-a,c-a),axis=1)>1e-10
            if np.any(keep):remaining.append((item,tri[keep]))
        optional_parts=remaining
    # Authored toggleable piercing contacts neither mould the cloth nor
    # masquerade as skin clipping; retain every witness in the report.
    optional_contacts=[]
    for name,coords in positions.items():
        garment_tri=coords[original.data(name)["F"]]
        for item,tri in optional_parts:
            hit=crossings(garment_tri,tri)
            if len(hit):
                optional_contacts.append(dict(garment=name,body=item["name"],material=item["material"],
                    slot=item["slot"],kind=item["adornment_kind"],garment_faces=np.unique(hit[:,0]).tolist(),body_face_count=int(len(np.unique(hit[:,1])))))
    return review,optional_contacts,native_parts,suppression


class FitClearanceError(ValueError):
    """A solved garment failed anatomical or conservative self-contact checks."""

    def __init__(self, message, *, retry_reference=True):
        super().__init__(message)
        self.retry_reference=retry_reference


def complete_reference_schedule(optimization, *, guides, steps):
    """Prove no optimizer phase skipped any iterations, not just its final label.

    Missing or incomplete statistics cannot establish equivalence; in that
    case retain the existing conservative reference retry.
    """
    if not isinstance(optimization,list) or len(optimization)!=guides or guides<=0:
        return False
    for layer in optimization:
        if not isinstance(layer,dict) or set(layer)!={"coarse","fine"}:
            return False
        for level in layer.values():
            if not isinstance(level,dict) or level.get("maximum")!=steps or level.get("executed")!=steps:
                return False
            phases=level.get("phases")
            if not isinstance(phases,list) or not phases:
                return False
            cursor=0
            for phase in phases:
                if (not isinstance(phase,dict) or phase.get("start")!=cursor
                        or type(phase.get("end")) is not int or phase["end"]<=cursor
                        or phase.get("executed")!=phase["end"]-cursor):
                    return False
                cursor=phase["end"]
            if cursor!=steps:
                return False
    return True


def audit_fit_clearance(name, row, *, retry_reference):
    if row["body_crossing_faces"] or row["inward_vertices"]:
        raise FitClearanceError(f"LoBoFit body clearance failed on {name}: {row['body_crossing_faces']} crossing faces and {row['inward_vertices']} inward vertices",retry_reference=retry_reference)
    if not row["source_self_crossing_faces"] and row["output_self_crossing_faces"]:
        if retry_reference:
            raise FitClearanceError(f"Adaptive fit introduced self-crossings on initially clean {name}")
        # The original full-reference path already reports such contacts and
        # accepts them after the separate anatomical gate. Repeating identical
        # arithmetic cannot remove them. Make that residual issue visible.
        return (f"Full reference fit has {row['output_self_crossing_faces']} self-crossing garment faces in {name}. "
                "Skin clearance passed separately; inspect this garment region.")
    return None


class FastQualityFallback(FitClearanceError):
    """Reduced candidate failed its source-relative acceptance gate."""


def convert(spec, export):
    adaptive=spec.get("adaptive_optimizer",True)
    if type(adaptive) is not bool:
        raise ValueError("Adaptive optimizer must be boolean")
    from .quality_gate import eligible_race_context
    fast=spec.get("fast_optimizer",adaptive)
    if type(fast) is not bool:
        raise ValueError("Fast optimizer must be boolean")
    if fast and eligible_race_context(spec):
        try:
            return _convert(spec,export,adaptive_optimizer=False,fast_optimizer=True)
        except (FitClearanceError, FloatingPointError, np.linalg.LinAlgError) as failure:
            print(f"[LoBoFit] Fast quality gate: {failure}; full reference fallback from untouched inputs.",file=sys.stderr,flush=True)
            return _convert(spec,export,adaptive_optimizer=False,retry_reason=str(failure))
    try:
        return _convert(spec,export,adaptive_optimizer=adaptive)
    except FitClearanceError as failure:
        if not adaptive or not failure.retry_reference:
            raise
        print(f"[LoBoFit] Adaptive fit did not pass clearance; rerunning the full reference schedule from the original inputs: {failure}",file=sys.stderr,flush=True)
        return _convert(spec,export,adaptive_optimizer=False,retry_reason=str(failure))


def _convert(spec, export, *, adaptive_optimizer, retry_reason=None, fast_optimizer=False):
    src_path = Path(spec["source_glb"]).resolve()
    out = Path(spec["output_glb"]).resolve()
    if src_path == out:
        raise ValueError("Conversion output cannot overwrite untouched source")
    model_slot = spec.get("model_slot") or export._model_slot(spec.get("game_path",""))
    source = export.GLB(src_path)
    original = export.GLB(Path(spec.get("source_rest_glb") or src_path))
    raw_targets = spec.get("target_body_glbs") or {}
    targets = {slot:Path(path).resolve() for slot,path in raw_targets.items()}
    if not targets and spec.get("target_body_glb"):
        targets = {model_slot:Path(spec["target_body_glb"]).resolve()}
    for path in targets.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    out.parent.mkdir(parents=True,exist_ok=True)

    # The existing body-pair metadata and target-native weight helpers are
    # reused solely for export; they never determine the LoBoFit geometry.
    export._reset_b14_runtime_caches()
    names = export._rig_names_from_loaded_glb(source,spec.get("rig_mesh"))
    fit_spec = complete_slots(dict(spec, model_slot=model_slot))
    omitted_support = fit_spec.get("omitted_temporary_support",[])
    if omitted_support:
        labels = ", ".join(f"{row['slot']} ({'/'.join(row['unavailable'])})" for row in omitted_support)
        print(f"[LoBoFit] Optional support unavailable, fitting selected regions only: {labels}",file=sys.stderr,flush=True)
    metadata_spec = dict(spec, slots=[])
    for row in fit_spec["slots"]:
        if row.get("temporary_support"):
            continue
        copy = dict(row)
        for side in ("source","target"):
            copy[side+"_race_code"] = row[side].get("payload_race_code",row.get(side+"_race_code"))
        metadata_spec["slots"].append(copy)
    try:
        names,cache,source_materials,source_by_slot,target_materials,target_mesh_materials,payloads = export._load_pairs(metadata_spec,names,source,export_only=True)
        cache=dict(cache)
        target_materials={slot:set(values) for slot,values in target_materials.items()}
        target_mesh_materials={slot:dict(values) for slot,values in target_mesh_materials.items()}
        # The same certified redundant anatomical shells must not be reintroduced
        # by raw target MDL transplantation. Other package adornments and baked
        # model-view geometry remain native and are not filtered as body support.
        omitted_overlay={}
        for row in metadata_spec["slots"]:
            slot=row["slot"]
            kept,excluded=native_materials(row,target_mesh_materials[slot])
            target_mesh_materials[slot]=kept
            target_materials[slot]={m["normalised_material"] for m in kept.values()}
            if excluded:omitted_overlay[slot]=excluded
        source_contains_body=bool(spec.get("source_contains_body",bool(export._embedded_body_materials(source))))
        fit_only,transplant,accessory_slot=export._resolve_output_policy(spec,source_contains_body)
        body_meshes=set(export._find_body_meshes(source,source_materials)) if source_contains_body else set()
        if transplant and not targets:
            raise ValueError("No native target body exports were supplied")
        mesh_filter=set(spec["mesh_filter"]) if spec.get("mesh_filter") else None

        fit_spec["collision_query"]="surface"
        fit_spec["collision_updates"]=2
        fit_spec["steps"]=8000
        fit_spec["adaptive_optimizer"]=adaptive_optimizer
        fit_spec.pop("assembly",None)
        fit_spec.pop("lobofit_layers",None)
        fit_spec.pop("_authored_foot_pose",None)
        foot_pose,foot_evidence=detect_foot_pose(fit_spec,original,body_meshes) if transplant else (None,None)
        if foot_pose is not None:
            if "Feet" not in targets:
                raise ValueError("Authored heel pose requires the selected native foot body")
            fit_spec["_authored_foot_pose"]=foot_pose
            print("[LoBoFit] Authored heeled-foot pose recovered from source skin UV and bone correspondence.",file=sys.stderr,flush=True)
        _,src_body,tgt_body=_inputs(fit_spec)
        layers,assembly,layer_evidence=infer_layers(original,src_body.vertices[src_body.faces],body_meshes,mesh_filter,model_slot,source_avatar=src_body)
        fit_spec["lobofit_layers"]=layers
        if assembly:
            fit_spec["assembly"]=assembly
        expected={n for r in layers for n in r["meshes"]}
        with TemporaryDirectory(prefix="lobofit-",dir=out.parent) as d:
            d=Path(d)
            export_targets=dict(targets)
            pose_report=None
            if foot_pose is not None:
                from native_body_graft import prepare_posed_native_foot
                posed_glb=d/"posed-target-feet.glb"
                foot_evidence["native_glb"]=pose_glb(targets["Feet"],posed_glb,foot_pose)
                pose_report,posed_native_triangles=prepare_posed_native_foot(
                    targets["Feet"].with_suffix(".mdl"),posed_glb,foot_pose,
                    set(target_mesh_materials["Feet"]))
                export_targets["Feet"]=posed_glb
            fit_spec["output_geometry"]=str(d/"geometry.npz")
            def progress(layer,level,step,loss):
                print(f"[LoBoFit] layer {layer} {level} iteration {step}: {loss}",file=sys.stderr,flush=True)
            uv=None
            if fast_optimizer:
                from functools import partial
                from .reduced_uv import optimize_reduced
                from .uv_anchor import UVAnchor
                if transplant and model_slot in export_targets:
                    try:
                        trial=UVAnchor(src_path,export_targets[model_slot],sorted(body_meshes),sorted(expected))
                        if (trial.map[:,0]>=0).any():uv=trial
                    except (ValueError,KeyError,IndexError):
                        pass
                print("[LoBoFit] Guarded reduced CPU optimizer.",file=sys.stderr,flush=True)
                diagnostic=run(fit_spec,report=progress,optimizer=partial(optimize_reduced,uv_anchor=uv))
            else:
                diagnostic=run(fit_spec,report=progress)
            if diagnostic.get("solver") != BACKEND:
                raise ValueError("Unexpected geometry backend")
            full_schedule=complete_reference_schedule(diagnostic.get("optimization"),
                guides=assembly["guides"] if assembly else len(layers),steps=fit_spec["steps"])
            retry_reference=adaptive_optimizer and not full_schedule
            if adaptive_optimizer and full_schedule:
                print("[LoBoFit] All reference optimization phases executed; no redundant reference retry is needed.",file=sys.stderr,flush=True)
            with np.load(fit_spec["output_geometry"],allow_pickle=False) as arrays:
                positions,skinning=restore_meshes(original,arrays,destination=source,bone_map=spec.get("target_proxy_bone_map"))
            if set(positions)!=expected:
                raise ValueError("Garment correspondence did not cover selected layers")
            body=tgt_body.vertices[tgt_body.faces]
            from .seams import reconcile_local
            positions,seam_report=reconcile_local(original,positions,body)
            review=inspect_final_geometry(original,positions,body)
            residual_report={}
            if any(row["body_crossing_faces"] for row in review["meshes"].values()):
                from .residual_contact import repair as repair_residual, motion_evidence
                other=[export.GLB(Path(p)) for p in spec.get("_motion_batch_sources",[]) if Path(p).is_file()]
                motion_guard=motion_evidence(original,sorted(body_meshes),[export.GLB(p) for p in export_targets.values()])
                if motion_guard is not None:
                    positions,residual_report=repair_residual(original,positions,body,src_body.vertices[src_body.faces],other,motion_guard)
                if residual_report:
                    print(f"[LoBoFit] Source-shape recovery resolved sparse residual contacts in {len(residual_report)} garment mesh(es).",file=sys.stderr,flush=True)
                    review=inspect_final_geometry(original,positions,body)
            warnings=[]
            for name,coords in positions.items():
                ids=np.unique(original.data(name)["F"])
                _,_,signed,target_gap,_=closest_surface(coords[ids],body)
                row=review["meshes"][name]
                source_gap=closest_surface(original.data(name)["V"][ids],src_body.vertices[src_body.faces])[3]
                contact=source_gap<.02
                # Clearance alone can pass on a badly flared garment. This
                # source-supported gap metric is diagnostic, not extra deformation.
                row["source_contact_vertices"]=int(np.count_nonzero(contact))
                if np.any(contact):
                    error=np.abs(target_gap[contact]-source_gap[contact])*1000
                    row["source_contact_gap_error_mm"]={"median":float(np.median(error)),
                        "p95":float(np.percentile(error,95)),"max":float(np.max(error))}
                row["inward_vertices"]=int(np.count_nonzero(signed < -1e-5))
                warning=audit_fit_clearance(name,row,retry_reference=retry_reference)
                if warning:
                    warnings.append(warning)
                    print(f"[LoBoFit] WARNING: {warning}",file=sys.stderr,flush=True)
            if foot_pose is not None:
                # The actual native stream bytes, not an approximate reference
                # surface, must pass the same clearance test before export.
                native_review=inspect_final_geometry(original,positions,posed_native_triangles)
                for name,coords in positions.items():
                    ids=np.unique(original.data(name)["F"])
                    nr=native_review["meshes"][name]
                    nr["inward_vertices"]=int(np.count_nonzero(closest_surface(coords[ids],posed_native_triangles)[2]<-1e-5))
                    if nr["body_crossing_faces"] or nr["inward_vertices"]:
                        raise FitClearanceError(f"LoBoFit posed native feet clearance failed on {name}: {nr['body_crossing_faces']} crossing faces and {nr['inward_vertices']} inward vertices",retry_reference=retry_reference)
                foot_evidence["native_clearance"]=native_review
            # Preserve original game weights. Retire absent body joints only
            # via the existing target-guided weight transfer; never use the
            # research deformation coefficient matrix as game weights.
            retirement={}
            proxy_map=spec.get("target_proxy_bone_map")
            if proxy_map:
                from .race_proxy import refine_retired
                from multi_primitive_glb import mesh_domains
                target_rig=export.GLB(next(iter(targets.values())))
                for name,final in positions.items():
                    skin=skinning[name]
                    _,domains,_=mesh_domains(source,name)
                    capacity=min(4*sum(j is not None for j in domain.joints_accessors) for domain in domains)
                    weights,report=refine_retired(original.data(name),final,skin["weights"],skin["joint_names"],proxy_map,cache,capacity,export._target_skin_weights_at_points,target_rig,original.data(name)["F"])
                    skin["stage"]["target_proxy_bone_map"]=proxy_map
                    skin["stage"]["target_proxy_local_retirement"]=report
                    if report.get("enabled"):
                        skin["weights"]=weights
                        retirement[name]=report
            if cache.get("_ravafit_source_body_joints_absent_from_target"):
                import adaptive_skinning
                import target_guided_bone_retirement
                adaptive_skinning.register_source_influence_capacities(cache,source)
                for name,final in positions.items():
                    skin=skinning[name]
                    weights,report=target_guided_bone_retirement.remap_unavailable_body_bones(
                        final,source.data(name)["V"],skin["weights"],skin["joint_names"],cache,export._target_skin_weights_at_points)
                    if report.get("enabled"):
                        skin["weights"]=weights
                        skin["stage"].update(exact_source_weight_preserve=False,target_guided_unavailable_body_bones=report)
                        retirement[name]=report
            garment=d/"garment.glb"
            detach=export._patch_positions_and_detach_body(src_path,garment,positions,skinning,body_meshes)
            final=d/"final.glb"
            if transplant:
                # Only source-authored body regions are transplanted. Contact-
                # only rows were excluded from metadata_spec, never exported.
                graft=export._transplant_target_bodies(garment,src_path,export_targets,final,source_materials,source_by_slot,target_materials,target_mesh_materials,model_slot,set(retirement))
            else:
                shutil.copyfile(garment,final)
                graft={"enabled":False}
                export._audit_garment_integrity(src_path,final,body_meshes,set(retirement))
            motion_report={}
            if transplant:
                # Source skin attachment and articulated target clearance
                # must both justify any change to authored garment weights.
                from .motion_skin import surface as motion_surface, audit_fit as audit_motion
                from multi_primitive_glb import mesh_domains
                motion_target=export.GLB(final)
                joint_names=next(iter(skinning.values()))["joint_names"]
                motion_src=motion_surface(original,sorted(body_meshes),joint_names)
                motion_tgt=motion_surface(motion_target,[r["name"] for r in graft["inserted"]],joint_names)
                if motion_src is not None and motion_tgt is not None:
                    def capacity(name):
                        _,domains,_=mesh_domains(source,name)
                        return min(4*sum(j is not None for j in domain.joints_accessors) for domain in domains)
                    checks={};motion_candidates={}
                    corrected=audit_motion(original,positions,skinning,source,motion_target,motion_src,motion_tgt,capacity,checks,motion_candidates)
                    motion_report={"sampled_pose_crossings":checks,"adjusted_meshes":sorted(corrected)}
                    for name,val in corrected.items():
                        skinning[name]["weights"]=val["weights"]
                        skinning[name]["stage"].update(exact_source_weight_preserve=False,motion_pose_clearance=val["pose_audit"])
                    changed_names=set(corrected)
                    # Clear residual unintended pose intersections with a
                    # tiny, local source-relative allowance, not a bulk
                    # rescale or source-agnostic weight transfer.
                    from .motion_clearance import refine as refine_motion, refine_contact_weights
                    from .batch_seams import _check, _no_new_layer_contacts
                    external=[export.GLB(Path(p)) for p in spec.get("_motion_batch_sources",[]) if Path(p).is_file()]
                    locally_weighted,local_weight_report=refine_contact_weights(original,positions,skinning,motion_target,motion_src,motion_tgt,capacity,external,motion_candidates)
                    if locally_weighted:
                        for name,weights in locally_weighted.items():
                            skinning[name]["weights"]=weights
                            skinning[name]["stage"].update(exact_source_weight_preserve=False,motion_local_weight_clearance=local_weight_report[name])
                            corrected[name]={"weights":weights,"pose_audit":local_weight_report[name]}
                        changed_names.update(locally_weighted)
                        motion_report["local_weight_pose_refinement"]=local_weight_report
                        motion_report["adjusted_meshes"]=sorted(corrected)
                    refined,motion_refinement_report=refine_motion(original,positions,skinning,motion_target,motion_src,motion_tgt,capacity,external)
                    if fast_optimizer and uv is not None:
                        from .quality_refit import quality_refit
                        draftP={n:refined.get(n,{}).get("positions",p)for n,p in positions.items()}
                        draftS={n:dict(skinning[n],weights=refined.get(n,{}).get("weights",skinning[n]["weights"]))for n in positions}
                        proposed,quality_report=quality_refit(original,draftP,draftS,motion_target,motion_src,motion_tgt,capacity,external,uv)
                        refined.update(proposed)
                        motion_refinement_report.update(quality_report)
                    # Large soft-tissue and combined upper-body motion can
                    # exceed the single-joint moderate QA sweeps.
                    from .stress_refit import refine as refine_stress
                    draftP={n:refined.get(n,{}).get("positions",p) for n,p in positions.items()}
                    draftS={n:dict(skinning[n],weights=refined.get(n,{}).get("weights",skinning[n]["weights"])) for n in positions}
                    stress_fixed,stress_report=refine_stress(original,draftP,draftS,motion_target,motion_src,motion_tgt,capacity,external)
                    if stress_fixed:
                        refined.update(stress_fixed)
                        for n,row in stress_report.items():
                            motion_refinement_report.setdefault(n,{})["soft_tissue_stress"]=row
                        print(f"[LoBoFit] Soft-tissue and combined-pose clearance refined {len(stress_fixed)} garment mesh(es).",file=sys.stderr,flush=True)
                    from .motion_detail import refine as refine_detail
                    draftP={n:refined.get(n,{}).get("positions",p)for n,p in positions.items()}
                    draftS={n:dict(skinning[n],weights=refined.get(n,{}).get("weights",skinning[n]["weights"]))for n in positions}
                    detail_fixed,detail_report=refine_detail(original,draftP,draftS,motion_target,motion_src,motion_tgt,external)
                    if detail_fixed:
                        refined.update(detail_fixed)
                        for n,row in detail_report.items():motion_refinement_report.setdefault(n,{})["source_clear_motion_detail"]=row
                    if refined:
                        adjusted={n:r["positions"] for n,r in refined.items()
                                  if not np.array_equal(r["positions"],positions[n].astype(np.float32))}
                        all_data={n:original.data(n) for n in positions}
                        geometry_safe=all(_check(positions[n],v,all_data[n]["F"],body) for n,v in adjusted.items())
                        if foot_pose is not None:
                            geometry_safe=geometry_safe and all(_check(positions[n],v,all_data[n]["F"],posed_native_triangles) for n,v in adjusted.items())
                        # The motion refinement already verifies assembly contacts
                        # against the untouched source and prior fitted garment.
                        if geometry_safe:
                            positions.update(adjusted)
                            for name,val in refined.items():
                                if not np.array_equal(skinning[name]["weights"],val["weights"]):
                                    skinning[name]["weights"]=val["weights"]
                                    skinning[name]["stage"].update(exact_source_weight_preserve=False,motion_attachment=motion_refinement_report[name])
                                    corrected[name]=val
                                if name in adjusted:skinning[name]["stage"]["motion_geometry_clearance"]=motion_refinement_report[name]
                            changed_names.update(refined)
                            motion_report["source_relative_pose_refinement"]=motion_refinement_report
                            motion_report["adjusted_meshes"]=sorted(corrected)
                            if adjusted:
                                revised=inspect_final_geometry(original,positions,body)
                                for name,coords in positions.items():
                                    ids=np.unique(original.data(name)["F"])
                                    _,_,signed,target_gap,_=closest_surface(coords[ids],body)
                                    source_gap=closest_surface(original.data(name)["V"][ids],src_body.vertices[src_body.faces])[3]
                                    contact=source_gap<.02;row=revised["meshes"][name]
                                    row["source_contact_vertices"]=int(np.count_nonzero(contact))
                                    row["inward_vertices"]=int(np.count_nonzero(signed < -1e-5))
                                    if np.any(contact):
                                        error=np.abs(target_gap[contact]-source_gap[contact])*1000
                                        row["source_contact_gap_error_mm"]={"median":float(np.median(error)),"p95":float(np.percentile(error,95)),"max":float(np.max(error))}
                                    audit_fit_clearance(name,row,retry_reference=False)
                                review=revised
                                if foot_pose is not None:
                                    revised_native=inspect_final_geometry(original,positions,posed_native_triangles)
                                    for name,coords in positions.items():
                                        ids=np.unique(original.data(name)["F"])
                                        revised_native["meshes"][name]["inward_vertices"]=int(np.count_nonzero(closest_surface(coords[ids],posed_native_triangles)[2]<-1e-5))
                                    foot_evidence["native_clearance"]=revised_native
                                print(f"[LoBoFit] Source-relative posed clearance refined {len(adjusted)} garment mesh(es).",file=sys.stderr,flush=True)
                    # Source skin may use an independently moving, coincident
                    # leaf while the destination skin uses its parent. Match
                    # the body controls after local refinements so the final
                    # native weights follow the selected anatomical rig.
                    from .body_alias import transfer as transfer_body_aliases
                    alias_weights,alias_report=transfer_body_aliases(original,positions,skinning,motion_target,motion_src,motion_tgt,external,cache.get("_ravafit_target_body_weighted_joints"))
                    if alias_weights:
                        for name,weights in alias_weights.items():
                            skinning[name]["weights"]=weights
                            skinning[name]["stage"].update(exact_source_weight_preserve=False,body_control_alias=alias_report[name])
                            corrected[name]={"weights":weights}
                        changed_names.update(alias_weights)
                        motion_report["body_control_aliases"]=alias_report
                        motion_report["adjusted_meshes"]=sorted(corrected)
                        print(f"[LoBoFit] Matched source-only body controls to target skin in {len(alias_weights)} garment mesh(es).",file=sys.stderr,flush=True)
                    # Large compound upper-body rotations reveal differences
                    # between the authored and selected anatomical weight fields.
                    from .articulated_attachment import refine as refine_articulated
                    articulated,articulated_report=refine_articulated(original,positions,skinning,motion_target,motion_src,motion_tgt,capacity,external)
                    if articulated:
                        adjusted={n:val["positions"] for n,val in articulated.items()
                                  if not np.array_equal(val["positions"],positions[n].astype(np.float32))}
                        geometry_safe=all(_check(positions[n],v,original.data(n)["F"],body)for n,v in adjusted.items())
                        if foot_pose is not None:
                            geometry_safe=geometry_safe and all(_check(positions[n],v,original.data(n)["F"],posed_native_triangles)for n,v in adjusted.items())
                        if geometry_safe:
                            positions.update(adjusted)
                            for name,val in articulated.items():
                                skinning[name]["weights"]=val["weights"]
                                skinning[name]["stage"].update(exact_source_weight_preserve=False,articulated_attachment=articulated_report[name])
                                corrected[name]=val
                            changed_names.update(articulated)
                            motion_report["articulated_attachment"]=articulated_report
                            motion_report["adjusted_meshes"]=sorted(corrected)
                            if adjusted:
                                revised=inspect_final_geometry(original,positions,body)
                                for name,coords in positions.items():
                                    ids=np.unique(original.data(name)["F"])
                                    _,_,signed,target_gap,_=closest_surface(coords[ids],body)
                                    source_gap=closest_surface(original.data(name)["V"][ids],src_body.vertices[src_body.faces])[3]
                                    contact=source_gap<.02;row=revised["meshes"][name]
                                    row["source_contact_vertices"]=int(np.count_nonzero(contact))
                                    row["inward_vertices"]=int(np.count_nonzero(signed < -1e-5))
                                    if np.any(contact):
                                        error=np.abs(target_gap[contact]-source_gap[contact])*1000
                                        row["source_contact_gap_error_mm"]={"median":float(np.median(error)),
                                            "p95":float(np.percentile(error,95)),"max":float(np.max(error))}
                                    audit_fit_clearance(name,row,retry_reference=False)
                                review=revised
                                if foot_pose is not None:
                                    revised_native=inspect_final_geometry(original,positions,posed_native_triangles)
                                    for name,coords in positions.items():
                                        ids=np.unique(original.data(name)["F"])
                                        revised_native["meshes"][name]["inward_vertices"]=int(np.count_nonzero(closest_surface(coords[ids],posed_native_triangles)[2]<-1e-5))
                                    foot_evidence["native_clearance"]=revised_native
                            print(f"[LoBoFit] Articulated anatomical attachment refined {len(articulated)} garment mesh(es).",file=sys.stderr,flush=True)
                    if changed_names:
                        corrected_path=d/"motion-checked.glb"
                        changed={n:positions[n] for n in changed_names}
                        patched=export._patch_positions_and_detach_body(final,corrected_path,changed,{n:skinning[n] for n in changed_names},set())
                        for name in changed_names:
                            detach["retargeted_skinning"][name]=patched["retargeted_skinning"][name]
                        # No topology, UV, material or unrelated weights may change.
                        graft["garment_integrity"]=export._audit_garment_integrity(src_path,corrected_path,body_meshes,set(retirement)|set(corrected))
                        corrected_path.replace(final)
                        print(f"[LoBoFit] Motion-aware anatomical weights accepted for {len(corrected)} garment mesh(es).",file=sys.stderr,flush=True)
            if transplant:
                # Independently verify the actual serialized body, including any
                # retained native adornment. No contact-only support can leak.
                serialized=export.GLB(final)
                export_review,optional_contacts,native_parts,suppression=review_native_clearance(
                    original,positions,serialized,graft["inserted"],metadata_spec["slots"],payloads,suppress_covered=True)
                if pose_report is not None:
                    graft["authored_foot_pose"]=pose_report
                graft["piercing_suppression"]=[r for r in suppression if r["kind"]=="piercing"]
                graft["body_hair_suppression"]=[r for r in suppression if r["kind"]=="body_hair"]
                for kind,key in (("piercing","piercing_suppression"),("body hair","body_hair_suppression")):
                    if graft[key]:
                        print(f"[LoBoFit] Covered native {kind} faces slated for MDL suppression: {sum(len(r['suppressed_faces']) for r in graft[key])}",file=sys.stderr,flush=True)
                review["serialized_body"]=export_review
                review["optional_piercing_contacts"]=[r for r in optional_contacts if r["kind"]=="piercing"]
                review["optional_body_hair_contacts"]=[r for r in optional_contacts if r["kind"]=="body_hair"]
                failed={name:row for name,row in export_review["meshes"].items() if row["body_crossing_faces"]}
                if failed:
                    # Do not publish a failed fit, but retain its exact geometry
                    # and witnesses for diagnosis rather than losing a long solve.
                    witnesses=[]
                    for name,row in failed.items():
                        garment_tri=positions[name][original.data(name)["F"]]
                        for item,tri in native_parts:
                            hit=crossings(garment_tri,tri)
                            if len(hit):
                                witnesses.append(dict(garment=name,body=item["name"],material=item["material"],
                                    slot=item["slot"],kind=item["adornment_kind"],garment_faces=np.unique(hit[:,0]).tolist(),body_face_count=int(len(np.unique(hit[:,1])))))
                    suffix=".reduced.failed-native" if fast_optimizer else (".adaptive.failed-native" if retry_reference else ".failed-native")
                    preview=out.with_suffix(suffix+".glb")
                    report=out.with_suffix(suffix+".ravafit.json")
                    if preview.exists() or report.exists():
                        raise FileExistsError("Native failure diagnostic already exists; choose a fresh conversion output")
                    data=export._strict_json_safe(dict(ok=False,solver=BACKEND,preview=str(preview),review=review,witnesses=witnesses))
                    (d/"failed-native.json").write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf-8")
                    final.replace(preview)
                    (d/"failed-native.json").replace(report)
                    first, row = next(iter(failed.items()))
                    raise FitClearanceError(f"LoBoFit final native export has {row['body_crossing_faces']} body-crossing faces in {first}; diagnostic {report}",retry_reference=retry_reference)
                if optional_contacts:
                    count=sum(len(set(face for r in optional_contacts if r["garment"]==name for face in r["garment_faces"])) for name in positions)
                    warning=f"Optional target-body adornments contact {count} garment faces. Skin clearance passed separately; check exposed jewellery or body-hair options if visible."
                    warnings.append(warning)
                    print(f"[LoBoFit] WARNING: {warning}",file=sys.stderr,flush=True)
            if fast_optimizer:
                from .quality_gate import reference_reason
                reason=reference_reason(review)
                if reason:raise FastQualityFallback(reason,retry_reference=True)
            checked=export.GLBEditor(final)
            export._validate_float_accessor_bounds(checked)
            skin_audit=export._validate_xiv_weighted_bone_budget(checked)
            result={"ok":True,"solver":BACKEND,"geometry_only":False,"source_glb":str(src_path),"output_glb":str(out),
                    "target_body_glbs":{k:str(v) for k,v in targets.items()},"model_slot":model_slot,"fit_only":fit_only,"warnings":warnings,
                    "accessory_container_slot":accessory_slot,"source_contains_body":source_contains_body,
                    "source_body_meshes":sorted(body_meshes),"transplant_target_body":transplant,"payloads":payloads,
                    "source_body_materials":sorted(source_materials),"source_body_materials_by_slot":{k:sorted(v) for k,v in source_by_slot.items()},
                    "target_body_materials_by_slot":{k:sorted(v) for k,v in target_materials.items()},
                    "target_mesh_materials_by_slot":{k:list(v.values()) for k,v in target_mesh_materials.items()},
                    "solve":{"backend":BACKEND,"adaptive_optimizer":adaptive_optimizer,"optimization":diagnostic.get("optimization",[]),"cpu_projection":diagnostic.get("cpu_projection",{}),
                             "fast_optimizer":fast_optimizer,"full_reference_retry_reason":retry_reason,"reference_schedule_complete":full_schedule,"geometry_review":review,"layers":layers,"layer_evidence":layer_evidence,
                             "omitted_redundant_anatomical_shells":omitted_overlay,"authored_foot_pose":foot_evidence,
                             "support_slots":fit_spec["slots"],"omitted_temporary_support":omitted_support,"assembly":assembly,"target_guided_unavailable_body_bones":retirement,
                             "motion_skinning":motion_report,"authored_seams":seam_report,"residual_contact_repair":residual_report},
                    "meshes":{k:{"skinning":v["stage"]} for k,v in skinning.items()},"detach":detach,"transplant":graft,"xiv_skinning":skin_audit}
            result=export._strict_json_safe(result)
            report_path=out.with_suffix(".ravafit.json")
            result["report"]=str(report_path)
            report_temp=d/"report.json"
            report_temp.write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
            final.replace(out)
            report_temp.replace(report_path)
            return result
    finally:
        export._reset_b14_runtime_caches()
