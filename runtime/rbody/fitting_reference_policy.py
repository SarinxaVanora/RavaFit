"""Neutral anatomy policy: support is selected by authored native skin evidence."""
import re
from target_anatomy_view import skin_material, default_clothing

def allows_fitting_reference(library,body,slot,entry,payload_race,*,actor_race=None,cross_sex=False):
    race=str(actor_race or payload_race)
    if race in {"1101","1201"}:
        # Existing Lalafell authored option/skin restoration, not a new nude variant.
        return not(cross_sex and race=="1101" and slot=="Legs" and entry.get("support_surface")!="smallclothes")
    if entry.get("support_surface")=="smallclothes":return False
    meta=library.payload_meta(library.resolve_payload_id(body,slot,entry["id"],payload_race))
    words=set(re.findall(r"[a-z0-9]+",(entry["id"]+" "+entry["display_name"]).lower()))
    excluded=set((entry.get("model_view")or {}).get("exclude_meshes",[]))
    mats=[m for i,m in enumerate(meta.get("materials",[])) if i not in excluded]
    if not any(skin_material(m)for m in mats):return False
    if any(default_clothing(m)for m in mats) and words&{"sfw","underwear","briefs","boxers","smallclothes"}:return False
    genital=any(re.search(r"penis|kokan|chinko|chinchin|dick|shaft|cock|genital",x,re.I)for x in meta.get("joint_names",[]))
    if words&{"erect","erection","hard","aroused","boner"} and (words&{"erect","erection","aroused","boner"} or genital or words&{"penis","cock","dick","shaft","genital","nsfw"}):return False
    _,report=library.target_model_view(body,slot,entry["id"],payload_race)
    return report.get("status") in {"no_target_clothing","stripped"}
