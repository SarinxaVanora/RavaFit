"""Source-certified, anatomically bounded pose transport within the shared driver.

The native pose is derived from actual retained source skin, never from the
garment name or a failed fit. All connected source garment charts use the same
regional deformation. Existing shared geometry is authoritative outside the
posed anatomical region, including neighbouring garment joins.
"""
import numpy as np
from .seams import cross_domain_edges,seam_groups,relax_boundary


def _connections(domains,owners):
    selected={k for k in domains if k[0] in owners}
    groups=seam_groups(cross_domain_edges(domains),domains)
    cross=[g for g in groups if any(k in selected for k,_ in g) and any(k not in selected for k,_ in g)]
    return selected,cross


def _anchors(domains,placed,selected,groups):
    anchors={}
    for group in groups:
        fixed=[placed[k][i] for k,i in group if k not in selected]
        moving=[(k,i) for k,i in group if k in selected]
        if not fixed or not moving:continue
        # The shared geometry is authoritative at the untouched region.
        point=np.mean(fixed,axis=0).astype(np.float32)
        for k,i in moving:anchors.setdefault(k,{})[i]=point
    return anchors


def transport(domains,placed,pose,owners):
    selected,groups=_connections(domains,owners)
    if not selected or not pose.target_frames:return placed,{"changed_vertices":0}
    anchors=_anchors(domains,placed,selected,groups)
    q=dict(placed);count=0
    sea=np.vstack([domains[k]["V"][list(a)] for k,a in anchors.items()]) if anchors else np.empty((0,3))
    points=np.vstack([domains[k]["V"] for k in sorted(selected)])
    frames={}
    for sign,(a,b,scale) in pose.target_frames.items():
        side=points[points[:,0]*sign>0]
        if not len(side):continue
        seam=sea[sea[:,0]*sign>0]
        # A source-authored join constrains the end of the anatomical
        # transport. Otherwise use the independently observed ankle.
        upper=min(float(pose.ankle_y),float(seam[:,1].min())) if len(seam) else float(pose.ankle_y)
        extent=max(.03,upper-float(side[:,1].min()))
        frames[sign]=(a,b,scale,upper,max(.03,extent*.55))
    for k in sorted(selected):
        v=np.asarray(domains[k]["V"]);base=placed[k];out=base.copy()
        for sign,(a,b,scale,upper,width) in frames.items():
            m=(v[:,0]*sign>0)&(v[:,1]<upper)
            if not m.any():continue
            t=np.clip((upper-v[m,1])/width,0,1);w=t*t*(3-2*t)
            mapped=b+(v[m]-a)*scale
            out[m]=(base[m]+w[:,None]*(mapped-base[m])).astype(np.float32)
        for i,p in anchors.get(k,{}).items():out[i]=p
        count+=int(np.count_nonzero(np.linalg.norm(out-base,axis=1)>1e-7))
        q[k]=out
    return q,{"changed_vertices":count,"domains":len(selected),"boundary_groups":len(groups)}


def finish(domains,placed,source_skin,target_skin,owners,*,progress=None):
    """Refine residual contact in the posed region without re-solving peers."""
    from .native_contact_field import propose_native_skin_field
    from .native_target_field import refine
    from .local_check import _self_delta
    from .batch_seams import _no_new_layer_contacts
    selected,groups=_connections(domains,owners)
    local={k:domains[k] for k in sorted(selected)}
    if not local:return placed,{"status":"no_pose_region"}
    src={k:source_skin[k] for k in owners if k in source_skin}
    tgt={k:target_skin[k] for k in src if k in target_skin}
    if set(src)!=set(tgt) or not src:return placed,{"status":"no_native_authority"}
    raw={k:placed[k] for k in local}
    data={k:dict(V=v["V"],F=v["F"],Q=raw[k]) for k,v in local.items()}
    result,report=propose_native_skin_field(data,src,tgt,spacing=.012,iterations=5,progress=progress)
    result,coherent=refine(local,result,src,tgt,progress=progress,rounds=1)
    merged={**placed,**result}
    anchors=_anchors(domains,merged,selected,groups)
    for k,a in anchors.items():
        proposed=relax_boundary(domains[k],merged[k],a,radius=.04)
        ff=domains[k]["F"];old=merged[k][ff];new=proposed[ff]
        na=np.cross(old[:,1]-old[:,0],old[:,2]-old[:,0])
        nb=np.cross(new[:,1]-new[:,0],new[:,2]-new[:,0])
        if np.any((np.linalg.norm(na,axis=1)>1e-12)&(np.sum(na*nb,axis=1)<=0)) or _self_delta(old.astype(float),new.astype(float),ff):
            # A pressure trial must not sacrifice a source-certified seam.
            return placed,{"status":"pose_join_guard_rejected","contact":report}
        merged[k]=proposed
    delta={k:merged[k] for k in local if not np.array_equal(placed[k],merged[k])}
    if not _no_new_layer_contacts(domains,placed,delta):
        return placed,{"status":"pose_layer_guard_rejected","contact":report}
    return merged,{"status":"pose_native_contact","contact":report,"coherent":coherent,"boundary_groups":len(groups)}
