"""Refine close body-supported upper garments under articulated rotation.

A single-axis displacement test can miss relative skin motion in breast yaw,
shoulder roll, arm twist, and combinations of those bones. Probe both sides
from the actual rig. Use only locally sampled target skin weights and a
submillimetre adjustment where the source-relative intersections justify it.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.sparse.csgraph import dijkstra
from surface_distance import crossed_faces, closest_surface
from .motion_skin import _remap, sample
from .motion_clearance import _chart_graph, _connectivity, protected_vertices, changed_hits
from .stress_refit import blend_pose, cases
from .motion_detail import probes as detail_probes
from .packed_vector import packed_vector
from .local_check import check
from .contact_delta import new_pairs


def _crop(tri, a, b=None):
    """Exact conservative triangle broad phase for changed face patches."""
    if not len(a):return tri[:0]
    lo=a.reshape(-1,3).min(0);hi=a.reshape(-1,3).max(0)
    if b is not None:
        lo=np.minimum(lo,b.reshape(-1,3).min(0));hi=np.maximum(hi,b.reshape(-1,3).max(0))
    # Retain any face whose AABB can touch either patch, including epsilon.
    mask=np.all(tri.max(1)>=lo-1e-6,axis=1)&np.all(tri.min(1)<=hi+1e-6,axis=1)
    return tri[mask]


def _hits(tri,body):
    cropped=_crop(body,tri)
    return crossed_faces(tri,cropped) if len(cropped) else np.empty(0,dtype=int)


def _rig(g,names):
    sk=g.js['skins'][0];nodes=g.js['nodes']
    jnames=[nodes[i]['name']for i in sk['joints']]
    mats=np.linalg.inv(g.accessor(sk['inverseBindMatrices']).astype(float).reshape(-1,4,4).transpose(0,2,1))
    def children(i):
        out={i}
        for j in nodes[i].get('children',[]):out.update(children(j))
        return out
    return {n:(mats[k,:3,3],[i for i,name in enumerate(names)if name in {nodes[j].get('name')for j in children(sk['joints'][k])}])for k,n in enumerate(jnames)}


def rotational_cases(source,target,names):
    sr,tr=_rig(source,names),_rig(target,names);out=[]
    def recipe(label,seq):
        if not all(n in sr and n in tr for n,_,_ in seq):return
        def make(rig):
            p=[]
            for n,axis,angle in seq:
                vec=np.zeros(3);vec[axis]=np.deg2rad(angle)
                p.append((n,*rig[n],Rotation.from_rotvec(vec).as_matrix(),np.zeros(3)))
            return p
        out.append((label,make(sr),make(tr)))
    for side in ('l','r'):
        for bone,degs in [('j_mune',(15,25)),('j_sako',(20,40)),('j_ude_a',(35,60))]:
            for ax in range(3):
                for ang in degs:
                    for sign in (-1,1):recipe(bone+'_'+side,[(bone+'_'+side,ax,sign*ang)])
    for ax in range(3):
        for ang in (-25,25):recipe('neck',[('j_kubi',ax,ang)])
    # Compose child controls before ancestor transforms around bind pivots.
    for side in ('l','r'):
        sign=1 if side=='l' else -1
        for d in (-1,1):
            for a,b in ((1,1),(1,0),(2,1),(0,2)):
                recipe('compound',[('j_ude_a_'+side,a,d*sign*50),('j_sako_'+side,b,d*sign*30),('j_mune_'+side,a,-d*sign*15),('j_sebo_b',1,d*25)])
    return out


def refine(original,positions,skinning,target,source_body,target_body,capacity,external):
    if not positions:return {},{}
    names=next(iter(skinning.values()))['joint_names']
    if any(s['joint_names']!=names for s in skinning.values()):return {},{}
    sv,sf,sw=source_body;tv,tf,tw=target_body
    upper=[i for i,n in enumerate(names)if n.startswith(('j_mune_','j_sako_','j_ude_a_')) or n=='j_kubi']
    if not upper or not np.any(tw[:,upper]>1e-5):return {},{}
    D={n:original.data(n)for n in positions};P={n:np.asarray(v,dtype=float)for n,v in positions.items()}
    W={n:skinning[n]['weights']for n in positions}
    candidates=[n for n in P if np.any(W[n][:,upper]>.01)]
    if not candidates:return {},{}
    rotational=rotational_cases(original,target,names)
    if not rotational:return {},{}
    ordinary,extended=cases(original,target,names,tw)
    previous=ordinary+extended+detail_probes(original,target,names,tw)
    locks=protected_vertices(original,P,external)
    bodymask=np.any(sw>1e-7,axis=0)|np.any(tw>1e-7,axis=0)
    results={};reports={}
    for n in candidates:
        d=D[n];v=P[n];w=W[n];f=d['F'];source_w=_remap(d,names)
        seed=[];audits=[]
        def witness(sp,tp):
            h0=_hits(blend_pose(d['V'],source_w,sp)[f],blend_pose(sv,sw,sp)[sf])
            h1=_hits(blend_pose(v,w,tp)[f],blend_pose(tv,tw,tp)[tf])
            return sp,tp,h0,h1
        for _,sp,tp in rotational:
            row=witness(sp,tp);audits.append(row)
            novel=np.setdiff1d(row[3],row[2])
            if len(novel):seed.extend(f[novel].ravel())
        if not seed:continue
        first,raw=_chart_graph(d['V'],v,w);graph=_connectivity(f,raw,v,first)
        dist=dijkstra(graph,directed=False,indices=np.unique(raw[seed]),min_only=True,limit=.008)[raw]
        strength=np.maximum(1-dist/.008,0)**2
        twit,td=sample(v,target_body)
        strength[(td>.012)|np.isin(raw,raw[locks[n]])]=0
        if not np.any(strength):continue
        fixed=(w>1e-7)&~bodymask[None,:]
        q=packed_vector(w+strength[:,None]*.75*(twit-w),capacity(n),w)
        fixed_changed=np.any(fixed&(np.abs(q-w)>1e-8),axis=1)
        q[fixed_changed]=w[fixed_changed]
        q=q[first][raw]
        normal=closest_surface(v,tv[tf])[1]
        Q=(v+strength[:,None]*normal*.00025).astype(np.float32)[first][raw]
        # A face can only acquire a new witness if at least one of its
        # vertices changes. Evaluate all prior poses on these exact affected
        # faces, rather than resampling every untouched garment triangle.
        original_changed=np.any(q!=w,axis=1)|np.any(Q!=v,axis=1)
        affected=np.flatnonzero(np.any(original_changed[f],axis=1))
        if not len(affected):continue
        affected_ids=np.unique(f[affected]);compact_f=np.searchsorted(affected_ids,f[affected])
        for _,sp,tp in previous:
            h0=_hits(blend_pose(d['V'][affected_ids],source_w[affected_ids],sp)[compact_f],blend_pose(sv,sw,sp)[sf])
            h1=_hits(blend_pose(v[affected_ids],w[affected_ids],tp)[compact_f],blend_pose(tv,tw,tp)[tf])
            audits.append((sp,tp,affected[h0],affected[h1]))
        before=sum(len(np.setdiff1d(h1,h0))for _,_,h0,h1 in audits)
        # Float32 source chart groups share positions and influences. Protect
        # joins and roll back any local chart introducing a novel witness.
        for _ in range(5):
            bad=[];total=0
            for sp,tp,h0,h1 in audits:
                old=blend_pose(v[affected_ids],w[affected_ids],tp)[compact_f]
                new=blend_pose(Q[affected_ids],q[affected_ids],tp)[compact_f]
                changed=np.any(old!=new,axis=(1,2))
                if not changed.any():
                    total+=len(np.setdiff1d(h1,h0));continue
                ids=affected[changed];old=old[changed];new=new[changed]
                body=blend_pose(tv,tw,tp)[tf]
                h=np.unique(np.r_[np.setdiff1d(h1,ids),ids[_hits(new,body)]])
                rel=np.setdiff1d(h,h0);total+=len(rel)
                delta=np.setdiff1d(rel,np.setdiff1d(h1,h0))
                if len(delta):bad.extend(f[delta].ravel())
                # Only changed triangles can introduce new layer contacts.
                # The spatial crop is a conservative broad-phase, not a new
                # contact threshold; exact pair checks remain authoritative.
                for m in P:
                    if m==n:continue
                    other=_crop(blend_pose(P[m],W[m],tp)[D[m]['F']],old,new)
                    if not len(other):continue
                    extra=new_pairs(old,other,new,other)
                    if extra:bad.extend(f[ids[np.asarray([a for a,_ in extra],int)]].ravel())
            if not bad:
                if total>=before or not check(v,Q,f,tv[tf]):break
                if any(new_pairs(v[f],P[m][D[m]['F']],Q[f],P[m][D[m]['F']])for m in P if m!=n):break
                results[n]={'positions':Q,'weights':q}
                reports[n]={'source_relative_before':before,'source_relative_after':total,
                            'sampled_poses':len(audits),'changed_weights':int(np.count_nonzero(np.any(q!=w,axis=1))),
                            'maximum_adjustment_mm':float(np.linalg.norm(Q-v,axis=1).max()*1000),
                            'no_sampled_pose_worsened':True}
                P[n]=Q;W[n]=q
                break
            rollback=np.isin(raw,raw[bad])
            if not np.any(np.any(q[rollback]!=w[rollback],axis=1)|np.any(Q[rollback]!=v[rollback],axis=1)):break
            q[rollback]=w[rollback];Q[rollback]=v[rollback]
    return results,reports
