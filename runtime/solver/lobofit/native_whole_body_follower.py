"""Source-certified full-anatomy native weight transfer, on locked rest meshes.

An item slot is a file/container boundary, not an anatomical motion region.
Actual retained source and target skin from all selected models supplies a
single body-motion reference. A garment which follows its source anatomical
skin must follow the target skin, even where their native spine/shoulder
weight paint differs. Independent garment controls and physical source joins
remain authoritative.
"""
import numpy as np
from scipy.sparse.csgraph import shortest_path
from .motion_skin import sample,pose_probes,native_donor_weights
from .rig import landmarks,reduce_weights,KeyBonesNames
from .reference.bone_projection import (Spine_Chain,Left_Crotch_Chain,Right_Crotch_Chain,
                                        Left_Rib_Chain,Right_Rib_Chain)
from .race_proxy import plan
from .seams import cross_domain_edges
from .shared_motion_donor import _combine,max_residual,quantized_row


def _neighbourhood():
    names=list(KeyBonesNames);N=len(names)
    graph=np.full((N,N),np.inf);np.fill_diagonal(graph,0)
    chains=[Spine_Chain,['Hips']+Left_Crotch_Chain,['Hips']+Right_Crotch_Chain,
            ['Spine2']+Left_Rib_Chain,['Spine2']+Right_Rib_Chain]
    for chain in chains:
        for a,b in zip(chain,chain[1:]):
            i=names.index(a);j=names.index(b);graph[i,j]=graph[j,i]=1
    dist=shortest_path(graph,directed=False)
    near=np.where(dist<=2,np.exp(-.6*dist),0.)
    return near/near.sum(1,keepdims=True)


_NEAR=_neighbourhood()


def anatomical_overlap(a,b):
    """Adjacent research guide frames describe a shared anatomical region.

    Broaden region evidence along the actual skeletal guide topology; this
    cannot match opposing distal limbs or unrelated body regions.
    """
    if a.shape!=b.shape or a.shape[-1]!=len(_NEAR):raise ValueError('Invalid native anatomical role basis')
    return np.maximum(np.minimum(a,b).sum(1),np.minimum(a@_NEAR,b@_NEAR).sum(1))


def follower_strength(source_distance,target_distance,source_residual,target_residual,role_overlap,source_agreement):
    """A strong native source body follower warrants a strong target donor.

    Motion residual alone is insufficient when a cosmetic joint was not
    excited by the probes. Independent native source weight agreement also
    certifies the follower. Existing source cloth motion is not overwritten.
    """
    c=np.clip((.007-source_residual)/.006,0,1)*np.clip((.05-source_distance)/.03,0,1)
    c*=np.clip((.085-target_distance)/.045,0,1)*np.clip((role_overlap-.15)/.20,0,1)
    c*=np.clip((source_agreement-.72)/.25,0,1)
    c*=np.clip((target_residual-source_residual-.00025)/.002,0,1)
    return c


def propose(domains,current,retained_source,retained_target,source_rig,target_rig,
            source_names,target_names,capacity,*,expanded=False):
    """Return native weight rows only, at actual full-anatomy body witnesses."""
    sa=_combine(retained_source.values());ta=_combine(retained_target.values())
    if sa is None or ta is None:return {},{'status':'no_actual_native_body'}
    source_active={n for i,n in enumerate(source_names)if np.any(sa[2][:,i]>1e-8)}
    mapping=plan(source_rig,target_rig,source_active-set(target_names),source_active)
    body_mapped=native_donor_weights(sa[2],source_names,target_names,mapping).max(0)>1e-8
    target_active=ta[2].max(0)>1e-8
    ps=landmarks(source_rig).parents;pt=landmarks(target_rig).parents
    sp=pose_probes(source_rig,source_names,distal=True) if expanded else pose_probes(source_rig,source_names)
    tp=pose_probes(target_rig,target_names,distal=True) if expanded else pose_probes(target_rig,target_names)
    if not sp or not tp:return {},{'status':'missing_native_articulation'}
    locks={k:set()for k in domains}
    for a,i,b,j in cross_domain_edges({k:dict(d,W=d['WS'],joint_names=source_names)for k,d in domains.items()}):
        locks[a].add(i);locks[b].add(j)
    result={};reports={};count=0
    for k,d in domains.items():
        w=current.get(k,d['WT']);v=d['V'];q=d['Q']
        # Consult the entire actual anatomical skin, even if the equipment
        # model contains only a distal portion (e.g. a neighbouring limb).
        vs,sd=sample(v,sa);vt,td=sample(q,ta)
        rs=max_residual(v,d['WS'],vs,sp);rt=max_residual(q,w,vt,tp)
        r1=reduce_weights(vs,source_names,ps);r2=reduce_weights(vt,target_names,pt)
        overlap=anatomical_overlap(r1,r2);agreement=np.minimum(d['WS'],vs).sum(1)
        strength=follower_strength(sd,td,rs,rt,overlap,agreement)
        sw=native_donor_weights(vs,source_names,target_names,mapping)
        # Preserve the original anatomical weight residual, not the old
        # body's absolute paint. This is exact when the source follows skin.
        desired=np.maximum(vt+d['WT']-sw,0);desired/=np.maximum(desired.sum(1,keepdims=True),1e-12)
        fixed=(w>1e-8)&(~body_mapped[None,:])&(~target_active[None,:])
        goal=w+strength[:,None]*(desired-w);packed=w.copy();cap=capacity(k)
        for i in np.flatnonzero(strength>.01):
            if np.linalg.norm(goal[i]-w[i],ord=1)>2/255:
                packed[i]=quantized_row(goal[i],fixed[i],w[i],cap)
        # True source physical joins and coincident chart fan rows must not
        # separate. No assumption is made from equipment slot names.
        _,iv,cnt=np.unique(v.astype('f4'),axis=0,return_inverse=True,return_counts=True);iv=iv.reshape(-1)
        if locks[k]:
            keep=np.isin(iv,iv[list(locks[k])]);packed[keep]=w[keep]
        for j in np.flatnonzero(cnt>1):
            ids=np.flatnonzero(iv==j)
            if (np.abs(w[ids]-w[ids[0]]).sum(1).max()>2/255 or
                np.abs(d['WS'][ids]-d['WS'][ids[0]]).sum(1).max()>2/255 or
                np.abs(packed[ids]-packed[ids[0]]).sum(1).max()>2/255):
                packed[ids]=w[ids]
        changed=int(np.count_nonzero(np.any(packed!=w,axis=1)))
        if changed:result[k]=packed;count+=changed
        reports[str(k)]={'certified_followers':int(np.count_nonzero(strength>.9)),
                         'changed_vertices':changed}
    return result,{'status':'whole_anatomical_native_follower','native_sites':int(count),
                   'candidate_domains':len(result),'candidate_vertices':count,'domains':reports}
