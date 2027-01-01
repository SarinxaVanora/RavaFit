"""Source-only production planning for LoBoFit.

These functions select support and groups; they never move garment vertices.
Release requires the resulting specification to match independently verified fits.
"""
from copy import deepcopy
import json
from pathlib import Path
import re
import numpy as np
from scipy.spatial import cKDTree
from rbody_v3_loader import get_cached_rbody
from fitting_reference_policy import allows_fitting_reference

SLOTS = ("Chest", "Hands", "Legs", "Feet")
ADJACENT = {"Chest": ("Hands", "Legs"), "Hands": ("Chest",),
            "Legs": ("Chest", "Feet"), "Feet": ("Legs",)}


def reference(row, side):
    sel = row[side]
    if sel.get("glb"):
        from multi_primitive_glb import ProductionGLB
        model=ProductionGLB(sel["glb"])
        refs=[];records=[];joints=None;vo=fo=0
        for name in model.mesh_names():
            data=model.data(name)
            if joints is None:joints=list(data["joint_names"])
            if list(data["joint_names"])!=joints:
                raise ValueError("Conflicting literal body skin domains")
            if data.get("UV") is None or data.get("N") is None:
                raise ValueError("Literal body support lacks normals or UV")
            refs.append(data)
            records.append(dict(material=data["material"],vertex_offset=vo,vertex_count=len(data["V"]),
                                face_offset=fo,face_count=len(data["F"])))
            vo+=len(data["V"]);fo+=len(data["F"])
        if not refs:raise ValueError("Missing literal body geometry")
        return dict(V=np.vstack([x["V"] for x in refs]),N=np.vstack([x["N"] for x in refs]),
                    UV=np.vstack([x["UV"] for x in refs]), W=np.vstack([x["W"] for x in refs]),
                    F=np.vstack([x["F"]+r["vertex_offset"] for x,r in zip(refs,records)]),
                    joint_names=joints,mesh_records=records)
    library=get_cached_rbody(sel["rbody"])
    actor_race=row.get(side+"_race_code")
    payload_race=sel.get("payload_race_code",actor_race)
    entry=library.entry(sel["body"],row["slot"],sel["variant"])
    if not allows_fitting_reference(library,sel["body"],row["slot"],entry,payload_race,actor_race=actor_race):
        raise ValueError(f"{row['slot']}: select a neutral native fitting reference with verified anatomical backing")
    ref=library.reference(sel["body"],row["slot"],sel["variant"],payload_race,
        surface_mode=row.get(side+"_support_surface","body"),strip_target_clothing=side=="target" or str(actor_race)not in {"1101","1201"},
        **({"rest_alignment":sel["rest_alignment"]} if sel.get("rest_alignment") else {}))
    report=ref.get("target_clothing")or {}
    if side=="target" and str(actor_race)not in {"1101","1201"} and str(report.get("status","")).startswith("retained_"):
        raise ValueError(f"{row['slot']}: chosen target lacks certified underlying anatomy")
    return ref


def backing_materials(surface, *, shell_only=False):
    """Discard only a redundant, consistently outward material shell.

    Both directions must agree on orientation. Disjoint or ambiguous parts stay.
    This uses the catalogue normals and actual spatial support, not filenames.
    """
    v, n = surface["V"], surface["N"]
    parts, areas = {}, {}
    for m in surface["mesh_records"]:
        f = surface["F"][m["face_offset"]:m["face_offset"]+m["face_count"]]
        name = m["material"]
        parts.setdefault(name, []).append(np.unique(f))
        a,b,c = v[f].transpose(1,0,2)
        areas[name] = areas.get(name,0.) + float(np.linalg.norm(np.cross(b-a,c-a),axis=1).sum()/2)
    parts = {m: np.unique(np.concatenate(ids)) for m, ids in parts.items()}
    trees = {m: cKDTree(v[ids]) for m, ids in parts.items()}
    def evidence(a, b):
        ids, ref = parts[a], parts[b]
        distance, near = trees[b].query(v[ids])
        close = distance < .012
        if not close.any():
            return 0., 0., 0.
        delta = v[ids[close]] - v[ref[near[close]]]
        normal = n[ref[near[close]]]
        signed = np.einsum("ij,ij->i", delta, normal)
        return close.mean(), (signed > .0001).mean(), (signed < -.0001).mean()
    exclude = set()
    for a in parts:
        for b in parts:
            if a == b:
                continue
            coverage, outward, _ = evidence(a,b)
            reverse_coverage, _, inward = evidence(b,a)
            if coverage >= .85 and outward >= .9 and reverse_coverage >= .5 and inward >= .8:
                exclude.add(a)
            # Small separate material patches close to the backing are not
            # independent anatomical volumes (e.g. duplicated surface charts).
            if not shell_only and areas[a] <= .1*areas[b] and coverage >= .75:
                ids, ref = parts[a], parts[b]
                d, near = trees[b].query(v[ids])
                normal = n[ref[near]]
                signed = np.einsum("ij,ij->i",v[ids]-v[ref[near]],normal)
                if (signed[d < .012] >= -.00025).mean() >= .9:
                    exclude.add(a)
    keep = sorted(set(parts)-exclude)
    if not keep:
        raise ValueError("Ambiguous anatomical material support")
    return keep


def excluded_anatomical_material(name):
    """Native body-hair material is cosmetic, never a body fitting surface.

    Match the native character-body material convention, not a garment
    material ending in _h and not an arbitrary separate mesh. Native
    export options are independent of this fitting-only classification.
    """
    base = str(name).replace(chr(92), "/").rsplit("/", 1)[-1].casefold()
    return re.fullmatch(r"mt_c[0-9]{4}b[0-9]{4}_h\.mtrl", base) is not None


def anatomical_support_materials(surface, mode="body", explicit=None):
    allowed = sorted({m["material"] for m in surface["mesh_records"]
                      if not excluded_anatomical_material(m["material"])})
    if explicit is not None:
        # Existing specs may already have stored a contaminated selection.
        # Never silently accept unknown non-hair material names.
        chosen = [m for m in explicit if not excluded_anatomical_material(m)]
        if not chosen or not set(chosen).issubset(allowed):
            raise ValueError("Unknown or empty anatomical support material")
        return chosen
    if not allowed:
        raise ValueError("No anatomical support material")
    if mode == "smallclothes":
        # Keep authored smallclothes and true skin, but never decorative hair.
        return allowed
    filtered = dict(surface, mesh_records=[m for m in surface["mesh_records"]
                      if m["material"] in allowed])
    return backing_materials(filtered)


def native_materials(row, assignments):
    """Native output follows the selected anatomical mode, not every raw MDL part.

    Equipment e0000 meshes in a body payload are its smallclothes, not source-
    authored garment geometry. Only an explicitly selected smallclothes support
    mode may retain them. Other body adornments remain eligible for native graft.
    """
    surface=reference(row,"target")
    all_materials={m["material"] for m in surface["mesh_records"]}
    omitted=all_materials-set(backing_materials(surface,shell_only=True))
    if row["target"].get("export_materials") is not None:
        omitted=all_materials-set(row["target"]["export_materials"])
    def smallclothes(name):
        return re.search(r"(?:^|/)mt_c[0-9]{4}e0000_",name.casefold().replace(chr(92),"/")) is not None
    if row.get("target_support_surface","body")=="body":
        omitted.update(m["material"] for m in assignments.values() if smallclothes(m["material"]))
    else:
        omitted={m for m in omitted if not smallclothes(m)}
    kept={i:m for i,m in assignments.items() if m["material"] not in omitted}
    if not kept:
        raise ValueError("Selected target contains no native body material")
    return kept,sorted(omitted)


def optional_piercing_part(material, extras, surface_materials, option_groups, slot, race):
    """Prove native jewellery is excluded from anatomy and has authored toggles.

    Do not classify all non-support materials as cosmetic: an unfamiliar mesh
    or an anatomical patch remains subject to the native body clearance gate.
    """
    normalise=lambda name:str(name).replace(chr(92),"/").strip().casefold()
    material=normalise(material)
    if "pierc" not in material or not surface_materials or material in {normalise(m) for m in surface_materials}:
        return False
    if not isinstance(extras,dict):
        return False
    attributes=[name for name,value in extras.items() if value is True and name.startswith("atr_")]
    if not attributes or any(re.fullmatch(r"atr_tv_[a-j]",name) is None for name in attributes):
        return False
    mask=0
    for name in attributes:
        mask|=1 << (ord(name[-1])-ord("a"))
    for row in option_groups:
        slots=row.get("slots") or []
        races=row.get("race_codes") or []
        if (slots and slot not in slots) or (races and race not in races):
            continue
        group=row.get("group") or {}
        if str(group.get("Type", "")).casefold()!="imc":
            continue
        controlled=0
        for option in group.get("Options") or []:
            label=str(option.get("Name", "")).casefold()
            bit=option.get("AttributeMask")
            if type(bit) is int and bit>0 and any(token in label for token in ("pierc", "dermal")):
                controlled|=bit
        if mask & ~controlled == 0:
            return True
    return False


def target_option_groups(row):
    selection=row["target"]
    library=get_cached_rbody(selection["rbody"])
    profile_id=(library.entry(selection["body"],row["slot"],selection["variant"]).get("target_option_profile_id")
                or library.body(selection["body"]).get("target_option_profile_id"))
    if not profile_id or "target_options.json" not in library.z.namelist():
        return []
    profiles=json.loads(library.z.read("target_options.json")).get("profiles",{})
    return profiles.get(profile_id,{}).get("groups",[])


def _points(surface, materials):
    ids = np.concatenate([surface["F"][m["face_offset"]:m["face_offset"]+m["face_count"]].ravel()
                          for m in surface["mesh_records"] if m["material"] in materials])
    return surface["V"][np.unique(ids)]


def _boundary(surface, materials):
    v = _points(surface, materials)
    # Actual welded boundary vertices, not UV seams.
    faces = np.vstack([surface["F"][m["face_offset"]:m["face_offset"]+m["face_count"]]
                       for m in surface["mesh_records"] if m["material"] in materials])
    unique, inv = np.unique(surface["V"].astype(np.float32),axis=0,return_inverse=True)
    f = inv[faces]
    edges = np.sort(np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1)
    edge,count = np.unique(edges,axis=0,return_counts=True)
    boundary = unique[np.unique(edge[count==1])]
    return boundary if len(boundary) else v


def _seam_score(candidate, neighbor):
    # Compare the nearest parts of two authored cut boundaries. Score actual
    # shared border points, not overall volume or body name.
    d = cKDTree(neighbor).query(candidate)[0]
    reverse = cKDTree(candidate).query(neighbor)[0]
    return float(np.quantile(d,.1)+np.quantile(reverse,.1))


def _temporary_candidates(spec, rows, primary, slot, side):
    """Resolve availability before decoding support meshes; no unselected families."""
    seed = primary[side]
    lib = get_cached_rbody(seed["rbody"])
    race = spec.get(side+"_race_code") or primary[side+"_race_code"]
    seed_entry = lib.entry(seed["body"],primary["slot"],seed["variant"])
    seed_tokens = set(re.findall(r"[a-z0-9]+",seed_entry["display_name"].lower()))
    other_seed = primary["target" if side=="source" else "source"]
    other_entry = (get_cached_rbody(other_seed["rbody"]).entry(other_seed["body"],primary["slot"],other_seed["variant"])
                   if other_seed.get("rbody") else {})
    male_cross = seed_entry.get("sexes")==["male"] and other_entry.get("sexes")==["female"]

    def entries_for(family, *, exact_variant=None, fallback=False):
        family_lib = get_cached_rbody(family["rbody"])
        family_body = family_lib.body(family["body"])
        entries = family_body["slots"].get(slot,[])
        if exact_variant is not None:
            entries = [e for e in entries if e["id"]==exact_variant or e["display_name"]==exact_variant]
        for e in entries:
            available={x["race_code"] for x in e.get("race_payloads",[])}
            requested=family.get("payload_race_code") if exact_variant is not None else None
            if requested is not None:
                if requested not in available:continue
                payload_race=requested
            elif race in available:payload_race=race
            elif slot=="Feet" and race=="1201" and "1101" in available:payload_race="1101"
            elif race not in {"1101","1201"}:
                payload_race="0101" if int(race[:2])%2 else "0201"
                if payload_race not in available:continue
            else:continue
            if not allows_fitting_reference(family_lib,family["body"],slot,e,payload_race,actor_race=race,cross_sex=male_cross):
                continue
            sel = {"rbody":family["rbody"],"body":family["body"],"variant":e["id"]}
            if payload_race!=race:
                sel["payload_race_code"]=payload_race
                pair=(spec.get("shared_payload_rigs")or {}).get(side,{}).get(payload_race)
                if not pair:continue
                sel["rest_alignment"]=pair
            mode="smallclothes" if fallback and str(race)=="1101" and male_cross and slot=="Legs" else "body"
            yield sel,e,mode

    entries=list(entries_for(seed))
    if not entries:
        # Use another explicitly chosen region of this outfit, never an
        # unrelated library default. Only temporary references are affected.
        context=(spec.get("support_context") or {}).get(side,[])
        for hint in context:
            if hint.get("slot")==slot:
                entries.extend(entries_for(hint,exact_variant=hint["variant"],fallback=True))
        if not entries:
            families={}
            for existing in rows:
                family=existing.get(side) or {}
                if family.get("rbody") and family.get("body"):
                    families.setdefault((family["rbody"],family["body"]),family)
            for hint in context:
                families.setdefault((hint["rbody"],hint["body"]),hint)
            families.pop((seed["rbody"],seed["body"]),None)
            for family in families.values():
                entries.extend(entries_for(family,fallback=True))
    return race,seed_tokens,entries


def complete_slots(spec):
    """Preserve explicit regions and fill contact-only anatomy from the catalogue.

    Prefer the selected body family and a compatible race payload. If a partial
    body has no such region, reuse the outfit's chosen support context, then
    seam-rank only other families already chosen for this outfit. A region
    not requested by coverage is optional: if either side has no support,
    omit the pair rather than inventing an unrelated body or failing.
    Cross-sex temporary male legs must use catalogue-marked smallclothes.
    A female Lalafell foot may use the authored shared male payload; the
    skeleton still remains the requested female skeleton.
    """
    out = deepcopy(spec)
    out.pop("omitted_temporary_support",None)
    rows = out["slots"]
    if not rows or len({r["slot"] for r in rows}) != len(rows):
        raise ValueError("Expected distinct selected body regions")
    selected = {r["slot"]:r for r in rows}
    primary = selected.get(out.get("model_slot"), rows[0])
    modes={r.get("source_mode",out.get("source_body_mode","rbody")) for r in rows}
    if len(modes)!=1 or not modes.issubset({"rbody","vanilla"}):
        raise ValueError("LoBoFit requires complete literal source body support")
    vanilla = modes=={"vanilla"}
    vanilla_glbs=out.get("source_body_glbs") or {}
    if vanilla:
        if not set(SLOTS).issubset(vanilla_glbs):
            raise ValueError("Vanilla fitting requires all four literal source body regions")
        for row in rows:
            row["source"]={"glb":vanilla_glbs[row["slot"]]}
    refs = {side:{} for side in ("source","target")}
    for side in refs:
        for row in rows:
            listed=row.get(side+"_race_code",out.get(side+"_race_code"))
            actor=out.get(side+"_race_code")or listed
            selection=row[side]
            payload_race=selection.get("payload_race_code",listed)
            row[side+"_race_code"]=actor
            if selection.get("rbody") and payload_race!=actor:
                selection["payload_race_code"]=payload_race
                pair=(out.get("shared_payload_rigs")or {}).get(side,{}).get(payload_race)
                if not pair:raise ValueError(f"{row['slot']} shared {side} payload c{payload_race} requires verified actor c{actor} bind alignment")
                selection["rest_alignment"]=pair
            r = reference(row,side)
            row[side]["support_materials"] = anatomical_support_materials(
                r, row.get(side+"_support_surface","body"), row[side].get("support_materials"))
            refs[side][row["slot"]] = (r, row[side]["support_materials"])
    omitted = []
    for slot in SLOTS:
        if slot in selected:
            continue
        row = {"slot":slot,"temporary_support":True}
        plans = {side:_temporary_candidates(out,rows,primary,slot,side) for side in refs
                 if not (side=="source" and vanilla)}
        unavailable = [side for side,(_,_,entries) in plans.items() if not entries]
        if unavailable:
            # Paired surfaces only, so an absent region cannot bias the source
            # correspondence against a nonexistent target. No mesh decoding
            # or seam comparisons are needed for an unavailable pair.
            omitted.append({"slot":slot,"unavailable":unavailable})
            continue
        for side in refs:
            if side=="source" and vanilla:
                row["source"]={"glb":vanilla_glbs[slot]}
                row["source_race_code"]=out.get("source_race_code") or primary["source_race_code"]
                r=reference(row,side);mats=anatomical_support_materials(r)
                row["source"]["support_materials"]=mats
                row["source_mode"]="vanilla"
                refs[side][slot]=(r,mats)
                continue
            race,seed_tokens,entries=plans[side]
            row[side+"_race_code"]=race
            neighbors=[_boundary(*refs[side][s]) for s in ADJACENT[slot] if s in refs[side]]
            candidates=[]
            for sel,e,mode in entries:
                trial=dict(row,**{side:sel,side+"_support_surface":mode})
                try:r=reference(trial,side)
                except ValueError:
                    if sel.get("rest_alignment"):continue
                    raise
                mats=anatomical_support_materials(r,mode)
                pts=_points(r,mats)
                boundary=_boundary(r,mats)
                seam=sum(_seam_score(boundary,n) for n in neighbors)
                tokens=set(re.findall(r"[a-z0-9]+",e["display_name"].lower()))
                # Existing same-family rank is unchanged.
                area=float(np.prod(np.ptp(pts,axis=0)))
                rank=(round(seam,4),-len(tokens & seed_tokens),area,e["id"])
                candidates.append((rank,sel,r,mats,mode))
            if not candidates:
                unavailable.append(side)
                break
            _,sel,r,mats,mode=min(candidates,key=lambda x:x[0])
            sel["support_materials"]=mats
            row[side]=sel
            if mode=="smallclothes":
                row[side+"_support_surface"]="smallclothes"
            refs[side][slot]=(r,mats)
        if unavailable:
            for side in refs:refs[side].pop(slot,None)
            omitted.append({"slot":slot,"unavailable":unavailable})
            continue
        rows.append(row)
    if omitted:
        out["omitted_temporary_support"] = omitted
    return out


def choose_source_focus(preferred, close, selected):
    """Do not use a nominal focus that misses virtually all close source cloth.

    The LoBoFit 'all' region is an existing research option, not a new fit
    algorithm. Only the single-layer route calls this coverage check; the
    validated multilayer guide policy is retained.
    """
    if preferred=="all" or not np.any(close):
        return preferred
    selected=np.asarray(selected,dtype=np.int64)
    supported=int(np.count_nonzero(close))
    hit=int(np.count_nonzero(close[selected]))
    return "all" if hit < .1*supported else preferred


def infer_layers(source, body_triangles, body_meshes, mesh_filter, slot, source_avatar=None):
    """Group complete authored mesh domains by material, order by source gaps."""
    from surface_distance import closest_surface
    from .geometry import _components
    groups={}
    expected=set(mesh_filter) if mesh_filter is not None else None
    for name in source.mesh_names():
        if name in body_meshes or (expected is not None and name not in expected):
            continue
        data=source.data(name)
        mat=data.get("material") or name
        groups.setdefault(mat,[]).append((name,data))
    if expected is not None and {n for g in groups.values() for n,_ in g}!=expected-body_meshes:
        raise ValueError("Requested garment mesh missing from source")
    rows=[]
    for mat,group in groups.items():
        vertices=[]; areas=[]; spans=[]; triangles=[]
        for name,data in group:
            v,f=np.asarray(data["V"]),np.asarray(data["F"])
            used=np.unique(f)
            vertices.append(v[used])
            triangles.append(v[f])
            _,ids=np.unique(v.astype(np.float32),axis=0,return_inverse=True)
            f=ids[f]
            unique=np.unique(v.astype(np.float32),axis=0)
            labels=_components(len(unique),np.concatenate([f[:,[0,1]],f[:,[1,2]]]))
            for label in np.unique(labels[f[:,0]]):
                sub=f[labels[f[:,0]]==label]
                a,b,c=unique[sub].transpose(1,0,2)
                area=np.linalg.norm(np.cross(b-a,c-a),axis=1).sum()/2
                spans.append(float(np.linalg.norm(np.ptp(unique[np.unique(sub)],axis=0))))
                areas.append(float(area))
        points=np.vstack(vertices)
        gap=closest_surface(points,body_triangles)[3]
        total=sum(areas)
        detail_fraction=sum(a for a,s in zip(areas,spans) if s<=.035)/max(total,1e-12)
        rows.append({"meshes":[n for n,_ in group],"gap":float(np.median(gap)),
                     "area":total,"detail_fraction":detail_fraction,"material":mat,
                     "_points":points,"_triangles":np.vstack(triangles)})
    if not rows:
        raise ValueError("No garment layers were selected")
    # Global gap alone is not layer order: a large fishnet may sit very close
    # to bare sleeves but lie outside a small bra at their authored overlap.
    # Establish pairwise evidence on the overlap and topologically sort it.
    def direction(a,b):
        pts=a["_points"]
        near,_,_,dist,_=closest_surface(pts,b["_triangles"])
        _,normal,_,_,_=closest_surface(pts,body_triangles)
        close=dist<.012
        if close.sum()<6 or close.mean()<.035:
            return 0.,0.
        signed=np.einsum("ij,ij->i",pts[close]-near[close],normal[close])
        return float((signed>.0001).mean()),float((signed<-.0001).mean())
    edges={i:set() for i in range(len(rows))}
    shells=[i for i,r in enumerate(rows) if r["detail_fraction"]<=.25]
    details=[i for i in edges if i not in shells]
    for i in shells:
        for j in shells:
            if i>=j:continue
            pos,neg=direction(rows[i],rows[j]); rpos,rneg=direction(rows[j],rows[i])
            if neg>=.68 and rpos>=.68:edges[j].add(i)
            elif pos>=.68 and rneg>=.68:edges[i].add(j)
    for i in details:edges[i].update(shells)
    ordered=[];pending=set(edges)
    while pending:
        choices=[i for i in pending if not (edges[i]&pending)]
        if not choices:raise ValueError("Ambiguous source garment layer order")
        i=min(choices,key=lambda i:(rows[i]["gap"], rows[i]["material"]))
        ordered.append(rows[i]);pending.remove(i)
    rows=ordered
    nominal={"Chest":"torso","Legs":"waist"}.get(slot,"all")
    guides=min(2,len(rows))
    # The fit region belongs to each actual solved source guide, not to an
    # equipment slot or the race. Long near-skin layers can have no support
    # whatsoever within a nominal waist/torso region. Carried detail layers
    # are not optimized, so there is no point sampling their focus.
    for i,r in enumerate(rows):
        actual=nominal
        if i<guides and source_avatar is not None and nominal!="all":
            import torch
            from .reference.GarmentDeformer import abk_fit_focus
            pts=r["_points"]
            close=closest_surface(pts,body_triangles)[3]<.02
            _,proj=source_avatar.verts_project_to_abk(torch.as_tensor(pts,dtype=torch.float32))
            selected=abk_fit_focus(proj,fit_mode=nominal).cpu().numpy()
            actual=choose_source_focus(nominal,close,selected)
            r["focus_evidence"]={"nominal":nominal,"chosen":actual,
                                "near_source_vertices":int(close.sum()),
                                "near_source_vertices_in_nominal_focus":int(close[selected].sum())}
        r["focus"]=actual
        r.pop("_points");r.pop("_triangles")
    layers=[{"meshes":r["meshes"],"focus":r["focus"],"clearance":"source_gap" if i==0 else "reference"}
            for i,r in enumerate(rows)]
    assembly={"guides":guides,"adaptive":True}
    if len(rows)>guides and rows[-1]["detail_fraction"]>.25:
        assembly["details"]={"layer":len(rows)-1,"max_span":.035}
    # A single sheet may be planar, so do not force the shared affine field.
    if len(rows)==1:
        assembly=None
    return layers,assembly,rows
