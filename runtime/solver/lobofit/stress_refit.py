"""Bounded source-relative refinement for soft-tissue motion and combined poses."""
import numpy as np
from scipy.sparse.csgraph import dijkstra
from surface_distance import closest_surface,crossed_faces
from .motion_skin import pose_probes,sample,_remap
from .motion_clearance import _chart_graph,_connectivity,protected_vertices,changed_hits
from .contact_delta import new_pairs
from .local_check import check
from .packed_vector import packed_vector


def blend_pose(v,w,probes):
    """Apply transforms to each joint before linear blend skinning."""
    maps={}
    for _,pivot,cols,R,offset in probes:
        b=pivot-R@pivot+offset
        for c in cols:
            prev=maps.get(c,(np.eye(3),np.zeros(3)))
            maps[c]=(R@prev[0],R@prev[1]+b)
    out=v.astype(float).copy()
    for c,(R,b)in maps.items():
        if np.any(w[:,c]):out+=w[:,c,None]*(v@R.T+b-v)
    return out


def cases(source,target,names,target_weights):
    key=lambda p:(p[0],p[3].tobytes(),p[4].tobytes())
    src={key(p):p for p in pose_probes(source,names)}
    dst={key(p):p for p in pose_probes(target,names)}
    keys=sorted(set(src)&set(dst))
    ordinary=[(k[0],[src[k]],[dst[k]])for k in keys]
    extended=[]
    for k in keys:
        bone=k[0]
        if not bone.startswith(("j_mune_","iv_kyokin_phys_")) or not np.any(target_weights[:,dst[k][2]]>1e-7):continue
        def magnify(probe,factor):
            n,p,c,R,o=probe
            if np.any(o):return n,p,c,R,o*factor
            if np.allclose(R,np.eye(3)*R[0,0]):return n,p,c,np.eye(3)*(1+(R[0,0]-1)*factor),o
            return probe
        for factor in (1.5,2.):
            extended.append((bone+" stress",[magnify(src[k],factor)],[magnify(dst[k],factor)]))
        if np.any(dst[k][4]):
            for j in keys:
                if j[0] in ("j_sebo_b","j_sako_"+bone[-1]) and not np.any(dst[j][4]):
                    extended.append((bone+" + "+j[0],[src[k],src[j]],[dst[k],dst[j]]))
    return ordinary,extended


def refine(original,positions,skinning,target,source_body,target_body,capacity,external):
    if not positions:return {},{}
    names=next(iter(skinning.values()))["joint_names"]
    if any(d["joint_names"]!=names for d in skinning.values()):return {},{}
    sv,sf,sw=source_body;tv,tf,tw=target_body
    ordinary,extended=cases(original,target,names,tw)
    if not extended:return {},{}
    # Work only on geometry with a body contact in the stronger diagnostic
    # poses. Ordinary probes are retained as acceptance witnesses.
    D={n:original.data(n)for n in positions}
    P={n:np.asarray(v,dtype=float)for n,v in positions.items()}
    W={n:skinning[n]["weights"]for n in positions}
    locked=protected_vertices(original,P,external)
    result={};reports={}
    # Do not retain hundreds of full posed anatomy copies. Compute each
    # witness on demand and retain only garment face IDs.
    for n,d in D.items():
        f=d["F"];v=P[n];w=W[n];source_w=_remap(d,names)
        # Cheap broad-phase: only the breast/upper torso influence region
        # needs the additional checks, not a distant skirt or boot surface.
        active=np.unique(np.concatenate([np.asarray(p[2],dtype=int)for _,_,prs in extended for p in prs if p[0].startswith(("j_mune_","iv_kyokin_phys_"))]))
        if not len(active):continue
        near_body=np.flatnonzero(np.any(tw[:,active]>1e-5,axis=1))
        if not len(near_body):continue
        lo=tv[near_body].min(0)-.035;hi=tv[near_body].max(0)+.035
        if np.any(v.max(0)<lo)or np.any(hi<v.min(0)):continue
        seeds=[];audits=[]
        # Probe the extended cases first; if they encounter nothing new
        # there is no reason to repeat the already qualified ordinary cases.
        for label,sp,tp in extended:
            source=blend_pose(d["V"],source_w,sp)[f];old=blend_pose(v,w,tp)[f]
            hs=crossed_faces(source,blend_pose(sv,sw,sp)[sf]);ht=crossed_faces(old,blend_pose(tv,tw,tp)[tf])
            novel=np.setdiff1d(ht,hs)
            if len(novel):seeds.extend(f[novel].ravel())
            audits.append((tp,ht,hs))
        if not seeds:continue
        for label,sp,tp in ordinary:
            source=blend_pose(d["V"],source_w,sp)[f];old=blend_pose(v,w,tp)[f]
            hs=crossed_faces(source,blend_pose(sv,sw,sp)[sf]);ht=crossed_faces(old,blend_pose(tv,tw,tp)[tf])
            novel=np.setdiff1d(ht,hs)
            if len(novel):seeds.extend(f[novel].ravel())
            audits.append((tp,ht,hs))
        if not seeds:continue
        before=sum(len(np.setdiff1d(ht,hs))for _,ht,hs in audits)
        first,raw=_chart_graph(d["V"],v,w);graph=_connectivity(f,raw,v,first)
        swit,sg=sample(d["V"],source_body);twit,tg=sample(v,target_body)
        normal=closest_surface(v,tv[tf])[1]
        fixed=(w>1e-8)&(swit<1e-8)&(twit<1e-8)
        for radius,alpha,mm in ((.008,.5,1.),(.008,.25,.5),(.015,.5,1.),(.008,.75,1.),(.015,.25,.5)):
            dist=dijkstra(graph,directed=False,indices=np.unique(raw[seeds]),min_only=True,limit=radius)[raw]
            strength=np.maximum(1-dist/radius,0)**2
            strength[(tg>.005)|np.isin(raw,raw[locked[n]])]=0
            # Preserve every non-anatomical influence at its exact old weight.
            q=packed_vector(w+strength[:,None]*alpha*(twit-w),capacity(n),w)
            q[np.any(fixed&(q!=w),axis=1)]=w[np.any(fixed&(q!=w),axis=1)]
            q=q[first][raw]
            pos=(v+strength[:,None]*(mm/1000)*normal).astype(np.float32)[first][raw]
            if not check(v,pos,f,tv[tf]):continue
            if any(new_pairs(v[f],P[m][D[m]["F"]],pos[f],P[m][D[m]["F"]])for m in P if m!=n):continue
            total=0;valid=True
            for tp,ht,hs in audits:
                old=blend_pose(v,w,tp)[f];body=blend_pose(tv,tw,tp)[tf]
                changed=blend_pose(pos,q,tp)[f];hits=changed_hits(old,changed,body,ht)
                rel=np.setdiff1d(hits,hs);prior=np.setdiff1d(ht,hs)
                if len(rel)>len(prior)or len(np.setdiff1d(rel,prior)):valid=False;break
                total+=len(rel)
                for m in P:
                    if m==n:continue
                    fm=D[m]["F"];other=blend_pose(P[m],W[m],tp)[fm]
                    if new_pairs(old,other,changed,other):valid=False;break
                if not valid:break
            if not valid or total>=before:continue
            # The whole test set is approved; no unrelated pose can regress.
            result[n]={"positions":pos,"weights":q}
            reports[n]={"source_relative_before":before,"source_relative_after":total,
                        "sampled_poses":len(audits),"changed_weights":int(np.count_nonzero(np.any(q!=w,axis=1))),
                        "maximum_adjustment_mm":float(np.linalg.norm(pos-v,axis=1).max()*1000)}
            P[n]=pos;W[n]=q;break
    return result,reports
