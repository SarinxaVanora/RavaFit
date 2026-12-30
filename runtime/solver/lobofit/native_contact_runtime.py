"""Native source and target anatomical authority for the shared driver.

Only actual retained source skin and native target anatomy are exported here.
"""
from pathlib import Path
import numpy as np
from .production_spec import excluded_anatomical_material


def _cosmetic(material):
    m=str(material).casefold().replace("\\","/")
    return excluded_anatomical_material(m) or any(x in m for x in ("pierc","pube","nail"))


def source_anatomy(original,body_meshes):
    parts=[]
    for name in sorted(body_meshes):
        d=original.data(name)
        if not _cosmetic(d.get("material","")):
            tri=d["V"][d["F"]]
            if len(tri):parts.append(tri)
    return np.vstack(parts) if parts else None


def prepared_anatomy(export,source,original,source_materials,source_by_slot,
                     target_mesh_materials,targets,model_slot,metadata_rows,payloads):
    """Read the exact same native body entries selected by native graft."""
    from .production_spec import optional_piercing_part,target_option_groups
    entries=export._source_body_info(source,source_materials)
    by_slot,present,_=export._assign_source_body_regions(source,entries,source_by_slot,model_slot)
    rows={r["slot"]:r for r in metadata_rows}
    surfaces={r["slot"]:r["target_surface_materials"] for r in payloads}
    parts=[];refs=[]
    for slot in present:
        if slot not in targets or slot not in target_mesh_materials:return None,[]
        target=export.GLB(Path(targets[slot]))
        found=export._target_body_nodes(target,target_mesh_materials[slot])
        found,_=export._filter_target_entries_for_slot(target,found,slot,present,target_mesh_materials)
        for entry in found:
            mat=entry.get("material","")
            if excluded_anatomical_material(mat):continue
            extras=target.js["nodes"][entry["node_index"]].get("extras")
            if "pierc" in mat.casefold() and optional_piercing_part(mat,extras,surfaces.get(slot,[]),target_option_groups(rows[slot]),slot,rows[slot].get("target_race_code")):continue
            d=target.data(entry["mesh_name"]);tri=d["V"][d["F"]]
            if len(tri):parts.append(tri);refs.append((target,entry["mesh_name"]))
    return (np.vstack(parts),refs) if parts else (None,[])

