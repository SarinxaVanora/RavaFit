"""Production conversion: one authored source geometry driver, native export.

The shared source-anatomy field, local source-shape objective and
source-certified construction stages are used for every conversion. A failed
native gate never re-enters a same-race or cross-race production alternative.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import shutil
import sys
import time
import numpy as np

from .production_spec import complete_slots, infer_layers, native_materials, optional_piercing_part, target_option_groups, excluded_anatomical_material
from .ffxiv import _inputs
from .foot_pose import detect as detect_foot_pose, pose_glb
from final_geometry_review import inspect_final_geometry
from surface_distance import closest_surface, crossings
from piercing_coverage import covered_components, triangle_keys, is_body_hair_material, attached_body_hair

BACKEND = "lobofit"


def review_native_clearance(original, positions, serialized, inserted, metadata_rows, payloads, *, suppress_covered=False, body_suppression=None):
    """Audit serialized anatomy separately from proven decorative surfaces."""
    from .source_body_cutaway import body_faces
    native_parts=[]
    optional_parts=[]
    hair_candidates=[]
    rows={row["slot"]:row for row in metadata_rows}
    surfaces={row["slot"]:row["target_surface_materials"] for row in payloads}
    option_groups={}
    for item in inserted:
        data=serialized.data(item["name"])
        tri=data["V"][body_faces(body_suppression,item["name"],data["F"])]
        a,b,c=tri.transpose(1,0,2)
        tri=tri[np.linalg.norm(np.cross(b-a,c-a),axis=1)>1e-10]
        if not len(tri):
            continue
        slot=item["slot"]
        row=rows[slot]
        # Native skin remains authoritative. Recognized body-hair roles are
        # checked separately when excluded from actual fitting support.
        # Suppression still requires independent skin-backing evidence.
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
            attached=attached_body_hair(data["V"],data["F"],skin)
            # Native _h is a known cosmetic material role. Backing is still
            # required for suppression, but not a pretext to treat a distant
            # hair tip as human anatomy in clearance checks.
            if attached or excluded_anatomical_material(item["material"]):
                optional_parts.append((dict(item,adornment_kind="body_hair",
                                            suppression_eligible=attached),tri))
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
        for item,original_tri in optional_parts:
            if not item.get("suppression_eligible",True):
                remaining.append((item,original_tri))
                continue
            data=serialized.data(item["name"])
            selected,coverage=covered_components(data["V"],data["F"],skin,cloth)
            tri=data["V"][data["F"]]
            keep=np.ones(len(tri),dtype=bool)
            if body_suppression:
                keep[np.asarray(body_suppression.get("glb_faces",{}).get(item["name"],[]),int)]=False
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

    pass


def _clearance_margin_summary(evidence):
    m=evidence.get("contact_margin",{})
    if not m:return "physical contact measurement unavailable"
    return (f"{m['exterior_contact_fraction']*100:.2f}% exterior affected area, "
            f"{m['exterior_depth_p95_mm']:.2f} mm p95 / {m['exterior_depth_max_mm']:.2f} mm maximum sampled penetration")


def audit_fit_clearance(name,row,allow_preview=False,use_export_margin=False):
    from .native_clearance_gate import clearance_decision,export_clearance_decision,clearance_preview_allowed
    evidence=row.get("native_qualification") or row.get("source_qualification")
    faces=evidence["new_crossing_faces"] if evidence else row["body_crossing_faces"]
    inside=evidence["new_inward_vertices"] if evidence else row["inward_vertices"]
    decision=(export_clearance_decision(evidence) if use_export_margin else clearance_decision(evidence)) if evidence is not None else {
        "status":"failed" if faces or inside else "clear","reason":"physical contact measurement unavailable"}
    status=decision["status"];row["clearance_status"]=status;row["clearance_decision"]=decision
    if status=="failed":
        if clearance_preview_allowed(decision,allow_preview):
            row["preview_export"]=True
            return (f"PREVIEW ONLY: {name} clearance failed ({decision['reason']}); "
                    f"{faces} crossing faces, {inside} inward vertices; "
                    f"{_clearance_margin_summary(evidence)}. Inspect before use.")
        raise FitClearanceError(f"LoBoFit body clearance failed on {name}: {faces} new crossing faces and {inside} new inward vertices; {decision['reason']}")
    if status=="tolerated_warning":
        return (f"FIT QUALITY WARNING: {name} has {decision['affected_fraction']*100:.2f}% affected surface "
                f"within the 10% export margin; strict QA: {decision['strict_decision']['reason']}; "
                f"{_clearance_margin_summary(evidence)}. Inspect in game.")
    if status=="minor_warning":
        return (f"Minor source-relative clearance contacts on {name}: {faces} crossing faces, {inside} inward vertices; "
                f"{_clearance_margin_summary(evidence)}. Inspect in game.")
    if not row["source_self_crossing_faces"] and row["output_self_crossing_faces"]:
        return (f"Authored fit has {row['output_self_crossing_faces']} self-crossing garment faces in {name}. "
                "Skin clearance passed separately; inspect this garment region.")
    return None


def convert(spec,export):
    """Sole outfit conversion route, for every compatible native body rig."""
    return _convert(spec,export)


def _convert(spec,export):
    from .native_clearance_gate import clearance_preview_allowed,export_aggregate_clearance
    allow_preview=spec.get("allow_clearance_preview") is True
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
    names,cache,source_materials,source_by_slot,target_materials,target_mesh_materials,payloads = export._load_pairs(metadata_spec,names,source,export_only=True)
    cache=dict(cache)
    target_clothing_warnings=[]
    for payload in payloads:
        clothing=payload.get("target_clothing") or {}
        if clothing.get("status")=="stripped":
            print(f"[LoBoFit] {payload['slot']}: removed default target clothing before fitting; restored {clothing['restored_skin_faces']} authored skin faces.",file=sys.stderr,flush=True)
        elif str(clothing.get("status","")).startswith("retained_"):
            warning=f"{payload['slot']}: target default clothing is retained only because the selected payload lacks certified underlying native skin. Select an anatomy-backed body view to remove it."
            target_clothing_warnings.append(warning)
            print(f"[LoBoFit] WARNING: {warning}",file=sys.stderr,flush=True)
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
    body_meshes=set(export._actual_source_body_meshes(source,source_materials))
    source_contains_body=bool(body_meshes)
    fit_only,transplant,accessory_slot=export._resolve_output_policy(spec,source_contains_body)
    if not source_contains_body and spec.get("source_contains_body"):
        print("[LoBoFit] Source model has no embedded body; preserving the authored garment-only output.",file=sys.stderr,flush=True)
    if transplant and not targets:
        raise ValueError("No native target body exports were supplied")
    mesh_filter=set(spec["mesh_filter"]) if spec.get("mesh_filter") else None

    fit_spec["collision_query"]="surface"
    fit_spec.pop("assembly",None)
    fit_spec.pop("lobofit_layers",None)
    fit_spec.pop("_authored_foot_pose",None)
    foot_pose,foot_evidence=detect_foot_pose(fit_spec,original,body_meshes) if transplant else (None,None)
    if foot_pose is not None:
        if "Feet" not in targets:
            raise ValueError("Authored heel pose requires the selected native foot body")
        fit_spec["_authored_foot_pose"]=foot_pose
        print("[LoBoFit] Authored heeled-foot pose recovered from source skin UV and bone correspondence.",file=sys.stderr,flush=True)
    from .authored_driver import shared_body_spec,source_model_authority,source_compatible_peers
    peers=source_compatible_peers(spec)
    # Retain all original peers for native clearance and transaction-wide
    # finalization; only the source anatomy field requires compatible rows.
    if len(peers)!=len(spec.get("_authored_batch_specs",[])):
        print("[LoBoFit] Independently authored source body selections: fitting each compatible anatomy group with the shared driver.",file=sys.stderr,flush=True)
    # Only otherwise-unrepresented, unambiguous regions are borrowed by
    # independent groups; no foreign source-domain vertices enter the solve.
    shape_spec=shared_body_spec(dict(spec,_authored_batch_specs=peers),
        support_models=[p for p in spec.get("_authored_batch_specs",[]) if p["source_glb"] not in {r["source_glb"] for r in peers}])
    shape_spec["collision_query"]="surface"
    # All native output domains in a certified batch see the same actual
    # source-posed foot support, while only a model that originally
    # retained that native part can transplant it.
    shared_pose=foot_pose
    if shared_pose is None:
        for peer in spec.get("_authored_batch_specs",[]):
            if peer.get("model_slot")!="Feet":continue
            g,bm=source_model_authority(export,peer)
            shared_pose,_=detect_foot_pose(dict(shape_spec,model_slot="Feet",target_body_glbs=peer.get("target_body_glbs")or {}),g,bm)
            if shared_pose is not None:break
    if shared_pose is not None:shape_spec["_authored_foot_pose"]=shared_pose
    _,src_body,tgt_body=_inputs(shape_spec)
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
        from .unified_fit import production_fit
        from .native_contact_runtime import prepared_anatomy,source_anatomy
        from .native_clearance_gate import witnesses as clearance_witnesses, retained_peer_skin
        retained_anatomy=source_anatomy(original,body_meshes)
        native_authority=None
        if transplant:
            native_authority,_=prepared_anatomy(export,source,original,source_materials,source_by_slot,
                target_mesh_materials,export_targets,model_slot,metadata_spec["slots"],payloads)
        # A complete source-authored body omission (e.g. enclosed equipment)
        # never adds a fictitious body to the native output. Qualify against
        # the actual retained skin of the same outfit transaction instead.
        peer_skin=retained_peer_skin(export,spec.get("_authored_batch_specs",[]),source_contains_body,fit_only,shared_pose is not None)
        positions,skinning,shape_report=production_fit(
            export,shape_spec,original,source,src_body,tgt_body,expected,
            body_meshes,source_materials,posed_terminal=shared_pose is not None,root_spec=spec,root_native=native_authority if shared_pose is None else None)
        # The geometry driver is deterministic and independent of the
        # older iterative optimizer schedules. No secondary geometry
        # solve is available on a failed qualification.
        diagnostic={"solver":BACKEND,"authored_shape":shape_report}
        uv=None
        if set(positions)!=expected:
            raise ValueError("Garment correspondence did not cover selected layers")
        out.with_suffix(".authored-shape.json").write_text(
            json.dumps(shape_report,indent=2,allow_nan=False),encoding="utf-8")
        body=tgt_body.vertices[tgt_body.faces]
        seam_report={"mode":"shared_source_coordinate_field"}
        review=inspect_final_geometry(original,positions,body)
        residual_report={}
        warnings=list(target_clothing_warnings)
        def finish_fit_review(coords_by_name, geometry):
            for name,coords in coords_by_name.items():
                ids=np.unique(original.data(name)["F"])
                _,_,signed,target_gap,_=closest_surface(coords[ids],body)
                row=geometry["meshes"][name]
                source_gap=closest_surface(original.data(name)["V"][ids],src_body.vertices[src_body.faces])[3]
                contact=source_gap<.02
                row["source_contact_vertices"]=int(np.count_nonzero(contact))
                if np.any(contact):
                    error=np.abs(target_gap[contact]-source_gap[contact])*1000
                    row["source_contact_gap_error_mm"]={"median":float(np.median(error)),
                        "p95":float(np.percentile(error,95)),"max":float(np.max(error))}
                row["inward_vertices"]=int(np.count_nonzero(signed < -1e-5))
                # Count identical original face identities separately from
                # newly introduced contacts; the absolute native export
                # guard remains in place until source-hidden evidence is
                # independently certified.
                from surface_distance import crossed_faces
                source_data=original.data(name);f=source_data["F"]
                source_tri=src_body.vertices[src_body.faces]
                old=set(crossed_faces(source_data["V"][f],source_tri).tolist())
                new=set(crossed_faces(coords[f],body).tolist())
                source_signed=closest_surface(source_data["V"][ids],source_tri)[2]
                row["source_relative_clearance"]={"source_crossing_faces":len(old),
                    "retained_crossing_faces":len(old&new),"new_crossing_faces":len(new-old),
                    "removed_crossing_faces":len(old-new),
                    "source_inward_vertices":int(np.count_nonzero(source_signed < -1e-5)),
                    "new_inward_vertices":int(np.count_nonzero((signed < -1e-5)&(source_signed>=-1e-5)))}
                row["source_qualification"]=clearance_witnesses(source_data,coords,source_tri,body)
                if retained_anatomy is not None and native_authority is not None:
                    row["native_qualification"]=clearance_witnesses(source_data,coords,retained_anatomy,native_authority)
                elif peer_skin is not None:
                    row["native_qualification"]=clearance_witnesses(source_data,coords,*peer_skin)
                    row["native_qualification"]["authority"]="actual_retained_outfit_peer_skin"
            return geometry
        review=finish_fit_review(positions,review)
        try:
            for name,row in review["meshes"].items():
                warning=audit_fit_clearance(name,row,allow_preview,use_export_margin=True)
                if warning:
                    warnings.append(warning)
                    print(f"[LoBoFit] WARNING: {warning}",file=sys.stderr,flush=True)
            review["aggregate_clearance"]=export_aggregate_clearance([r.get("native_qualification") or r.get("source_qualification") for r in review["meshes"].values()])
            if review["aggregate_clearance"]["status"]=="tolerated_warning":
                warnings.append(f"FIT QUALITY WARNING: cumulative garment affected surface {review['aggregate_clearance']['affected_fraction']*100:.2f}% within the 10% export margin.")
            if review["aggregate_clearance"]["status"]=="failed":
                if clearance_preview_allowed(review["aggregate_clearance"],allow_preview):
                    review["preview_export"]=True
                    warnings.append("PREVIEW ONLY: cumulative garment clearance failed: "+review["aggregate_clearance"].get("reason",""))
                else:
                    raise FitClearanceError("LoBoFit cumulative garment clearance exceeds the quality margin: "+review["aggregate_clearance"].get("reason",""))
        except FitClearanceError as error:
            if transplant and retained_anatomy is not None:
                # The complete selected body is fitting support, not the
                # final body. A proven source cutaway may remove these
                # contacts. The exact retained, serialized native skin
                # below still owns the mandatory fatal clearance gate.
                review["pre_export_clearance_deferred"]=str(error)
            else:
                # A rejected work-folder artifact is not a success.
                np.savez_compressed(out.with_suffix(".failed-fit.npz"),
                    names=np.asarray(sorted(positions)),
                    **{f"p{i}":positions[n] for i,n in enumerate(sorted(positions))})
                out.with_suffix(".failed-fit.json").write_text(
                    json.dumps(review,indent=2,allow_nan=False),encoding="utf-8")
                raise
        if foot_pose is not None:
            # The actual native stream bytes, not an approximate reference
            # surface, must pass the same clearance test before export.
            native_review=inspect_final_geometry(original,positions,posed_native_triangles)
            for name,coords in positions.items():
                ids=np.unique(original.data(name)["F"])
                nr=native_review["meshes"][name]
                nr["inward_vertices"]=int(np.count_nonzero(closest_surface(coords[ids],posed_native_triangles)[2]<-1e-5))
                if retained_anatomy is not None:
                    nr["native_qualification"]=clearance_witnesses(original.data(name),coords,retained_anatomy,posed_native_triangles)
                    try:warning=audit_fit_clearance(name,nr,allow_preview,use_export_margin=True)
                    except FitClearanceError as error:
                        if not transplant:raise
                        nr["pre_export_clearance_deferred"]=str(error);warning=None
                    if warning and warning not in warnings:warnings.append(warning)
                elif nr["body_crossing_faces"] or nr["inward_vertices"]:
                    raise FitClearanceError(f"LoBoFit posed native feet clearance failed on {name}: {nr['body_crossing_faces']} crossing faces and {nr['inward_vertices']} inward vertices")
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
            from .source_body_cutaway import plan as source_cutaway
            graft["body_suppression"]=source_cutaway(metadata_spec,original,export.GLB(final),graft,positions,foot_pose=foot_pose,correspondence=shape_report.get("source_cutaway_map"),progress=lambda m:print(f"[LoBoFit] {m}",file=sys.stderr,flush=True))
        else:
            shutil.copyfile(garment,final)
            graft={"enabled":False}
            export._audit_garment_integrity(src_path,final,body_meshes,set(retirement))
        # The native retirement/export stage has finished. Save actual
        # serialized baseline weights (not optimizer weights) so the whole
        # outfit can verify motion coherency across models without changing
        # the approved rest geometry.
        motion_baseline=export.GLB(final)
        baseline_names=sorted(positions)
        baseline_arrays={"names":np.asarray(baseline_names)}
        for i,n in enumerate(baseline_names):
            native=motion_baseline.data(n)
            baseline_arrays[f"w{i}"]=native["W"]
            baseline_arrays[f"j{i}"]=np.asarray(native["joint_names"])
        motion_report={};corrected={};native_motion_accepted=set()
        if transplant:
            # Source skin attachment and articulated target clearance
            # must both justify any change to authored garment weights.
            from .motion_skin import surface as motion_surface, audit_fit as audit_motion
            from multi_primitive_glb import mesh_domains
            motion_target=export.GLB(final)
            joint_names=next(iter(skinning.values()))["joint_names"]
            # A distinct native joint basis is not a reason for the
            # source-supported donor to silently skip the garment. Use
            # hierarchy-certified donor mapping and independent native
            # source/target poses, leaving the equal-rig path unchanged.
            from .rig import landmarks
            if set(landmarks(original))!=set(landmarks(motion_target)):
                from .native_motion_transfer import transfer as transfer_native
                def native_capacity(name):
                    _,domains,_=mesh_domains(source,name)
                    return min(4*sum(j is not None for j in domain.joints_accessors) for domain in domains)
                try:
                    native_weights,donor_report=transfer_native(original,motion_target,positions,skinning,sorted(body_meshes),
                        [r["name"]for r in graft["inserted"]],native_capacity,graft.get("body_suppression"))
                    if native_weights:
                        staged_weights={n:dict(skinning[n],weights=w,stage=dict(skinning[n]["stage"],
                            exact_source_weight_preserve=False,native_source_motion_donor=True))for n,w in native_weights.items()}
                        donor_out=d/"native-motion-donor.glb"
                        patched=export._patch_positions_and_detach_body(final,donor_out,
                            {n:positions[n]for n in native_weights},staged_weights,set())
                        checked_donor=export.GLB(donor_out)
                        for n in native_weights:
                            if not np.array_equal(checked_donor.data(n)["V"].astype(np.float32),positions[n]):raise ValueError("Native donor modified geometry")
                        graft["garment_integrity"]=export._audit_garment_integrity(src_path,donor_out,body_meshes,set(retirement)|set(native_weights))
                        export._validate_xiv_weighted_bone_budget(export.GLBEditor(donor_out))
                        donor_out.replace(final)
                        skinning.update(staged_weights);native_motion_accepted.update(native_weights)
                        for name in native_weights:detach["retargeted_skinning"][name]=patched["retargeted_skinning"][name]
                        motion_target=export.GLB(final)
                except (ValueError,KeyError,IndexError,np.linalg.LinAlgError) as ex:
                    donor_report={"status":"unavailable","reason":str(ex)}
                motion_report["native_source_motion_donor"]=donor_report
            motion_src=motion_surface(original,sorted(body_meshes),joint_names)
            motion_tgt=motion_surface(motion_target,[r["name"] for r in graft["inserted"]],joint_names,graft.get("body_suppression"))
            if motion_src is not None and motion_tgt is not None:
                def capacity(name):
                    _,domains,_=mesh_domains(source,name)
                    return min(4*sum(j is not None for j in domain.joints_accessors) for domain in domains)
                def timed_motion(label,fn,*args):
                    start=time.monotonic()
                    print(f"[LoBoFit] Starting {label}",file=sys.stderr,flush=True)
                    result=fn(*args)
                    print(f"[LoBoFit] {label}: {time.monotonic()-start:.2f}s",file=sys.stderr,flush=True)
                    return result
                checks={};motion_candidates={}
                corrected=timed_motion("native motion weight audit",audit_motion,original,positions,skinning,source,motion_target,motion_src,motion_tgt,capacity,checks,motion_candidates)
                motion_report.update({"sampled_pose_crossings":checks,"adjusted_meshes":sorted(set(corrected)|native_motion_accepted)})
                for name,val in corrected.items():
                    skinning[name]["weights"]=val["weights"]
                    skinning[name]["stage"].update(exact_source_weight_preserve=False,motion_pose_clearance=val["pose_audit"])
                changed_names=set(corrected)
                # Clear residual unintended pose intersections with a
                # tiny, local source-relative allowance, not a bulk
                # rescale or source-agnostic weight transfer.
                from .motion_clearance import refine_contact_weights
                external=[export.GLB(Path(p)) for p in spec.get("_motion_batch_sources",[]) if Path(p).is_file()]
                locally_weighted,local_weight_report=timed_motion("local contact weights",refine_contact_weights,original,positions,skinning,motion_target,motion_src,motion_tgt,capacity,external,motion_candidates)
                if locally_weighted:
                    for name,weights in locally_weighted.items():
                        skinning[name]["weights"]=weights
                        skinning[name]["stage"].update(exact_source_weight_preserve=False,motion_local_weight_clearance=local_weight_report[name])
                        corrected[name]={"weights":weights,"pose_audit":local_weight_report[name]}
                    changed_names.update(locally_weighted)
                    motion_report["local_weight_pose_refinement"]=local_weight_report
                    motion_report["adjusted_meshes"]=sorted(set(corrected)|native_motion_accepted)
                # Preserve the already-qualified rest geometry. Coupled
                # native articulation is checked in the single whole-outfit
                # weight guard after all native models have been serialized.
                # Source skin may use an independently moving, coincident
                # leaf while the destination skin uses its parent. Match
                # the body controls after local refinements so the final
                # native weights follow the selected anatomical rig.
                from .body_alias import transfer as transfer_body_aliases
                alias_weights,alias_report=timed_motion("anatomical control aliases",transfer_body_aliases,original,positions,skinning,motion_target,motion_src,motion_tgt,external,cache.get("_ravafit_target_body_weighted_joints"))
                if alias_weights:
                    for name,weights in alias_weights.items():
                        skinning[name]["weights"]=weights
                        skinning[name]["stage"].update(exact_source_weight_preserve=False,body_control_alias=alias_report[name])
                        corrected[name]={"weights":weights}
                    changed_names.update(alias_weights)
                    motion_report["body_control_aliases"]=alias_report
                    motion_report["adjusted_meshes"]=sorted(set(corrected)|native_motion_accepted)
                    print(f"[LoBoFit] Matched source-only body controls to target skin in {len(alias_weights)} garment mesh(es).",file=sys.stderr,flush=True)
                # No independent post-fit rest reshaping. The shared source
                # geometry remains the same throughout native motion testing.
                if changed_names:
                    corrected_path=d/"motion-checked.glb"
                    changed={n:positions[n] for n in changed_names}
                    patched=export._patch_positions_and_detach_body(final,corrected_path,changed,{n:skinning[n] for n in changed_names},set())
                    for name in changed_names:
                        detach["retargeted_skinning"][name]=patched["retargeted_skinning"][name]
                    # No topology, UV, material or unrelated weights may change.
                    graft["garment_integrity"]=export._audit_garment_integrity(src_path,corrected_path,body_meshes,set(retirement)|set(corrected)|native_motion_accepted)
                    corrected_path.replace(final)
                    print(f"[LoBoFit] Motion-aware anatomical weights accepted for {len(corrected)} garment mesh(es).",file=sys.stderr,flush=True)
        if transplant:
            # Independently verify the actual serialized body, including any
            # retained native adornment. No contact-only support can leak.
            serialized=export.GLB(final)
            export_review,optional_contacts,native_parts,suppression=review_native_clearance(
                original,positions,serialized,graft["inserted"],metadata_spec["slots"],payloads,suppress_covered=True,body_suppression=graft.get("body_suppression"))
            if retained_anatomy is not None:
                actual_skin=np.vstack([tri for _,tri in native_parts])
                for name,row in export_review["meshes"].items():
                    row["native_qualification"]=clearance_witnesses(original.data(name),positions[name],retained_anatomy,actual_skin)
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
            from .native_clearance_gate import export_clearance_decision
            failed={}
            for name,row in export_review["meshes"].items():
                evidence=row.get("native_qualification")
                if evidence is None:
                    row["clearance_status"]="failed" if row["body_crossing_faces"] else "not_measured"
                    if row["body_crossing_faces"]:failed[name]=row
                    continue
                decision=export_clearance_decision(evidence)
                status=decision["status"];row["clearance_status"]=status;row["clearance_decision"]=decision
                if status=="failed":failed[name]=row
                elif status=="tolerated_warning":
                    msg=f"FIT QUALITY WARNING: serialized {name} has {decision['affected_fraction']*100:.2f}% affected surface within the 10% export margin; strict QA: {decision['strict_decision']['reason']}; {_clearance_margin_summary(evidence)}."
                    if msg not in warnings:warnings.append(msg)
                    print(f"[LoBoFit] WARNING: {msg}",file=sys.stderr,flush=True)
                elif status=="minor_warning":
                    msg=f"Minor serialized native clearance contacts in {name}: {_clearance_margin_summary(evidence)}. Inspect in game."
                    if msg not in warnings:warnings.append(msg)
                    print(f"[LoBoFit] WARNING: {msg}",file=sys.stderr,flush=True)
            export_review["aggregate_clearance"]=export_aggregate_clearance([r.get("native_qualification") for r in export_review["meshes"].values()])
            if export_review["aggregate_clearance"]["status"]=="tolerated_warning":
                warnings.append(f"FIT QUALITY WARNING: cumulative serialized affected surface {export_review['aggregate_clearance']['affected_fraction']*100:.2f}% within the 10% export margin.")
            aggregate_failed=export_review["aggregate_clearance"]["status"]=="failed"
            preview_serialized=(failed or aggregate_failed) and clearance_preview_allowed(export_review["aggregate_clearance"],allow_preview) and all(
                clearance_preview_allowed(r.get("clearance_decision",{}),allow_preview) for r in failed.values())
            if preview_serialized:
                export_review["preview_export"]=True
                for name,row in failed.items():
                    row["preview_export"]=True
                    warning=f"PREVIEW ONLY: serialized native clearance failed in {name}: {row['clearance_decision']['reason']}; {_clearance_margin_summary(row['native_qualification'])}."
                    warnings.append(warning)
                    print(f"[LoBoFit] WARNING: {warning}",file=sys.stderr,flush=True)
                warnings.append("PREVIEW ONLY: cumulative serialized clearance failed: "+export_review["aggregate_clearance"].get("reason",""))
            if (failed or aggregate_failed) and not preview_serialized:
                # Do not publish a failed fit, but retain its exact geometry
                # and witnesses for diagnosis rather than losing a long solve.
                witnesses=[]
                affected=failed or {name:row for name,row in export_review["meshes"].items()
                                    if row.get("clearance_status")=="minor_warning"}
                for name,row in affected.items():
                    garment_tri=positions[name][original.data(name)["F"]]
                    for item,tri in native_parts:
                        hit=crossings(garment_tri,tri)
                        if len(hit):
                            witnesses.append(dict(garment=name,body=item["name"],material=item["material"],
                                slot=item["slot"],kind=item.get("adornment_kind","native_skin"),garment_faces=np.unique(hit[:,0]).tolist(),body_face_count=int(len(np.unique(hit[:,1])))))
                suffix=".failed-native"
                preview=out.with_suffix(suffix+".glb")
                report=out.with_suffix(suffix+".ravafit.json")
                if preview.exists() or report.exists():
                    raise FileExistsError("Native failure diagnostic already exists; choose a fresh conversion output")
                data=export._strict_json_safe(dict(ok=False,solver=BACKEND,preview=str(preview),review=review,witnesses=witnesses))
                (d/"failed-native.json").write_text(json.dumps(data,indent=2,allow_nan=False),encoding="utf-8")
                final.replace(preview)
                (d/"failed-native.json").replace(report)
                if not failed:
                    raise FitClearanceError(f"LoBoFit cumulative serialized native clearance exceeds the quality margin: {export_review['aggregate_clearance'].get('reason','')}; diagnostic {report}")
                first, row = next(iter(failed.items()))
                raise FitClearanceError(f"LoBoFit final native export has {row.get('native_qualification',{}).get('new_crossing_faces',row['body_crossing_faces'])} new body-crossing faces in {first}; {row.get('clearance_decision',{}).get('reason','physical contact measurement unavailable')}; diagnostic {report}")
            if optional_contacts:
                count=sum(len(set(face for r in optional_contacts if r["garment"]==name for face in r["garment_faces"])) for name in positions)
                warning=f"Optional target-body adornments contact {count} garment faces. Skin clearance passed separately; check exposed jewellery or body-hair options if visible."
                warnings.append(warning)
                print(f"[LoBoFit] WARNING: {warning}",file=sys.stderr,flush=True)
        checked=export.GLBEditor(final)
        export._validate_float_accessor_bounds(checked)
        skin_audit=export._validate_xiv_weighted_bone_budget(checked)
        result={"ok":True,"solver":BACKEND,"geometry_only":False,"source_glb":str(src_path),"output_glb":str(out),
                "target_body_glbs":{k:str(v) for k,v in targets.items()},"model_slot":model_slot,"fit_only":fit_only,"warnings":warnings,
                "clearance_preview_requested":allow_preview,"quality_qualified":not any(w.startswith(("PREVIEW ONLY:","FIT QUALITY WARNING:")) for w in warnings),
                "accessory_container_slot":accessory_slot,"source_contains_body":source_contains_body,
                "source_body_meshes":sorted(body_meshes),"transplant_target_body":transplant,"payloads":payloads,
                "source_body_materials":sorted(source_materials),"source_body_materials_by_slot":{k:sorted(v) for k,v in source_by_slot.items()},
                "target_body_materials_by_slot":{k:sorted(v) for k,v in target_materials.items()},
                "target_mesh_materials_by_slot":{k:list(v.values()) for k,v in target_mesh_materials.items()},
                "solve":{"backend":BACKEND,"adaptive_optimizer":False,"optimization":diagnostic.get("optimization",[]),"cpu_projection":diagnostic.get("cpu_projection",{}),
                         "geometry_driver":"authored_shared_native_field","authored_shape":shape_report,
                         "fast_optimizer":False,"full_reference_retry_reason":None,"reference_schedule_complete":False,"geometry_review":review,"layers":layers,"layer_evidence":layer_evidence,
                         "omitted_redundant_anatomical_shells":omitted_overlay,"authored_foot_pose":foot_evidence,
                         "support_slots":fit_spec["slots"],"omitted_temporary_support":omitted_support,"assembly":assembly,"target_guided_unavailable_body_bones":retirement,
                         "motion_skinning":motion_report,"authored_seams":seam_report,"residual_contact_repair":residual_report},
                "meshes":{k:{"skinning":v["stage"]} for k,v in skinning.items()},"detach":detach,"transplant":graft,"xiv_skinning":skin_audit}
        result=export._strict_json_safe(result)
        report_path=out.with_suffix(".ravafit.json")
        result["report"]=str(report_path)
        report_temp=d/"report.json"
        report_temp.write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
        baseline_path=d/"motion-baseline.npz"
        np.savez_compressed(baseline_path,**baseline_arrays)
        final.replace(out)
        baseline_path.replace(out.with_suffix(".motion-baseline.npz"))
        report_temp.replace(report_path)
        return result
