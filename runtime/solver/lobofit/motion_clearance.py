"""Bounded pose-relative cloth clearance, using the untouched source as witness."""
from collections import defaultdict
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from surface_distance import closest_surface, crossings, crossed_faces
from .motion_skin import pose_probes, posed, sample, candidate as anatomical_candidate
from .seams import boundary_edges, cross_domain_edges


def _packed(weights, capacity, baseline):
    result=baseline.copy()
    for i,row in enumerate(weights):
        if not np.all(np.isfinite(row)):continue
        row=np.maximum(row,0)
        order=np.argsort(-row,kind="stable")[:capacity]
        if row[order].sum()<=1e-12:continue
        scaled=row[order]/row[order].sum()*255.
        q=np.floor(scaled).astype(int)
        q[np.argsort(-(scaled-q),kind="stable")[:255-int(q.sum())]]+=1
        candidate=np.zeros(len(row));candidate[order]=q/255.
        if np.abs(candidate-baseline[i]).sum()>2/255:result[i]=candidate
    return result


def protected_vertices(original, positions, external=None):
    """Lock true source joins, including other selected equipment slots.

    With no independently prepared outfit context, keep every physical edge
    fixed; an isolated conversion cannot prove whether another item joins it.
    """
    data={n:original.data(n) for n in positions}
    sources={(0,n):d for n,d in data.items()}
    if external:
        for i,glb in enumerate(external,1):
            for n in glb.mesh_names():
                sources[i,n]=glb.data(n)
    lock={n:set() for n in data}
    for a,i,b,j in cross_domain_edges(sources):
        if a[0]==0:lock[a[1]].add(i)
        if b[0]==0:lock[b[1]].add(j)
    if not external:
        for n,d in data.items():lock[n].update(np.unique(boundary_edges(d)).tolist())
    return {n:np.array(sorted(ids),dtype=int) for n,ids in lock.items()}


def _chart_graph(source,fit,weights):
    # Share displacement only where source AND fitted position and native
    # weights agree; do not merge disconnected coincident garment fans.
    keys=np.column_stack((source.astype(np.float32),fit.astype(np.float32),weights.astype(np.float32)))
    _,first,raw=np.unique(keys,axis=0,return_index=True,return_inverse=True)
    return first,raw.reshape(-1)


def _connectivity(f,raw,fit,first):
    f=raw[f]
    e=np.unique(np.sort(np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1),axis=0)
    e=e[e[:,0]!=e[:,1]]
    i,j=e.T
    length=np.maximum(np.linalg.norm(fit[first][i]-fit[first][j],axis=1),1e-6)
    return coo_matrix((np.r_[length,length],(np.r_[i,j],np.r_[j,i])),shape=(len(first),len(first))).tocsr()


def _pose_hits(v,w,f,probe,body):
    _,pivot,cols,R,offset=probe
    tri=posed(v,w,pivot,cols,R,offset)[f]
    return crossed_faces(tri,body)


def changed_hits(before,after,body,known):
    """Exact face witnesses, querying only triangles whose coordinates changed."""
    changed=np.any(before!=after,axis=(1,2))
    ids=np.flatnonzero(changed)
    if not len(ids):return np.asarray(known,dtype=int)
    hit=crossed_faces(after[ids],body)
    return np.unique(np.r_[np.asarray(known)[~changed[np.asarray(known,dtype=int)]],ids[hit]]).astype(int)


def changed_pairs(old_a,old_b,new_a,new_b,known):
    """Exact pair witnesses, without re-testing unchanged triangle pairs."""
    ca=np.any(old_a!=new_a,axis=(1,2));cb=np.any(old_b!=new_b,axis=(1,2))
    ia=np.flatnonzero(ca);ib=np.flatnonzero(cb);stable=np.flatnonzero(~ca)
    out={(i,j) for i,j in known if not ca[i] and not cb[j]}
    if len(ia):
        out.update((int(ia[i]),int(j)) for i,j in crossings(new_a[ia],new_b))
    if len(stable) and len(ib):
        out.update((int(stable[i]),int(ib[j])) for i,j in crossings(new_a[stable],new_b[ib]))
    return out


def _contact_safe(source_a,source_b,old_a,old_b,new_a,new_b,fa,fb):
    before=set(map(tuple,crossings(old_a,old_b).tolist()))
    after=changed_pairs(old_a,old_b,new_a,new_b,before)
    if not (after-before):return True
    authored=set(map(tuple,crossings(source_a,source_b).tolist()))
    if not authored or len(after)>max(len(before),len(authored)):return False
    # Small changes within the same already-contacting patch are inherent
    # to different body shapes. Never create a newly contacted remote patch.
    def ring(face_ids,faces):
        ids=np.array(sorted(face_ids),dtype=int)
        if not len(ids):return set()
        vertices=np.unique(faces[ids])
        return set(np.flatnonzero(np.isin(faces,vertices).any(1)).tolist())
    known=before|authored
    ra=ring({i for i,j in known},fa);rb=ring({j for i,j in known},fb)
    return all(i in ra and j in rb for i,j in after-before)


def refine_contact_weights(original,positions,skinning,target_glb,source_body,target_body,capacity,external=None,candidate_cache=None):
    """Resolve remaining pose-local contacts without moving authored seams.

    The first motion pass may conservatively retain original weights at every
    open edge, or reject a whole mesh when one pose worsens. A second, local
    witness can unlock a true open edge when other selected models establish
    it is not a join, and keep only the target-supported corrections that
    remove actual new skin intersections. Source joint retirement and real
    joins remain authoritative; no mesh name or garment category is used.
    """
    names=list(positions)
    if not names:return {},{}
    joints=skinning[names[0]]["joint_names"]
    source={n:original.data(n) for n in names}
    if any(skinning[n]["joint_names"]!=joints or source[n]["joint_names"]!=joints for n in names):return {},{}
    lock=protected_vertices(original,positions,external)
    sv,sf,sw=source_body;tv,tf,tw=target_body
    # Compare each skeleton in its own rest frame, not a source posed about
    # the destination's pivot (which can differ in race/body conversions).
    def key(p):return p[0],p[3].tobytes(),p[4].tobytes()
    source_probes={key(p):p for p in pose_probes(original,joints)}
    probe_cache={}
    all_probes=pose_probes(target_glb,joints)
    results={};records={}
    def base_weight(n):return results.get(n,skinning[n]["weights"])
    for n in names:
        d=source[n];p=positions[n];w=skinning[n]["weights"];f=d["F"]
        if skinning[n].get("stage",{}).get("target_guided_unavailable_body_bones"):continue
        proposal=(candidate_cache[n].copy() if candidate_cache is not None and n in candidate_cache
                  else anatomical_candidate(d["V"],p,d["W"],source_body,target_body,capacity(n)))
        _,coord=np.unique(d["V"].astype(np.float32),axis=0,return_inverse=True)
        if len(lock[n]):
            protected=np.isin(coord,coord[lock[n]])
            proposal[protected]=w[protected]
        if np.array_equal(proposal,w):continue
        cache={};good=set();bad=set()
        for pr in all_probes:
            bone,pivot,cols,R,off=pr
            if not np.any(tw[:,cols]>1e-7):continue
            before_tri=posed(p,w,pivot,cols,R,off)[f]
            after_tri=posed(p,proposal,pivot,cols,R,off)[f]
            if np.array_equal(before_tri,after_tri):continue
            k=key(pr)
            if k not in probe_cache:
                source_pr=source_probes.get(k)
                sb=sv[sf] if source_pr is None else posed(sv,sw,*source_pr[1:])[sf]
                tb=posed(tv,tw,pivot,cols,R,off)[tf]
                probe_cache[k]=(source_pr,sb,tb)
            sp,sb,tb=probe_cache[k]
            src_v=d["V"] if sp is None else posed(d["V"],d["W"],*sp[1:])
            src=crossed_faces(src_v[f],sb)
            old=crossed_faces(before_tri,tb)
            new=changed_hits(before_tri,after_tri,tb,old)
            resolved=np.setdiff1d(np.setdiff1d(old,src),new)
            created=np.setdiff1d(new,old)
            good.update(f[resolved].ravel().tolist());bad.update(f[created].ravel().tolist())
            cache[k]=(pr,sp,tb,src,before_tri,old)
        if not good:continue
        first,raw=_chart_graph(d["V"],p,w)
        graph=_connectivity(f,raw,p,first)
        good_distance=dijkstra(graph,directed=False,indices=np.unique(raw[list(good)]),min_only=True)
        bad_distance=(dijkstra(graph,directed=False,indices=np.unique(raw[list(bad)]),min_only=True)
                      if bad else np.full(len(first),np.inf))
        for radius in (.008,.004):
            gain=np.maximum(1-good_distance[raw]/radius,0)*np.clip(bad_distance[raw]/radius,0,1)
            if len(lock[n]):gain[np.isin(coord,coord[lock[n]])]=0
            trial=_packed(w+gain[:,None]*(proposal-w),capacity(n),w)
            # Capacity truncation and native quantization may not evict an
            # unchanged garment influence. The full donor already preserved
            # it; retain the current native row if interpolation cannot.
            preserve=(proposal==w)&(w>0)
            trial[np.any(preserve&(trial!=w),axis=1)]=w[np.any(preserve&(trial!=w),axis=1)]
            if np.array_equal(trial,w):continue
            relative_before=relative_after=total_before=total_after=0
            safe=True
            for pr in all_probes:
                bone,pivot,cols,R,off=pr
                if not np.any(tw[:,cols]>1e-7):continue
                k=key(pr)
                posed_before=posed(p,w,pivot,cols,R,off)
                posed_after=posed(p,trial,pivot,cols,R,off)
                new_tri=posed_after[f]
                if k in cache:
                    _,sp,tb,src,before_tri,old=cache[k]
                else:
                    # Fractional native packing could affect a probe whose
                    # full donor had equal total mass. Audit any actual new
                    # movement rather than assuming the donor's mask.
                    if np.array_equal(posed_before,posed_after):continue
                    if k not in probe_cache:
                        sp=source_probes.get(k)
                        sb=sv[sf] if sp is None else posed(sv,sw,*sp[1:])[sf]
                        tb=posed(tv,tw,pivot,cols,R,off)[tf]
                        probe_cache[k]=(sp,sb,tb)
                    sp,sb,tb=probe_cache[k]
                    src_v=d["V"] if sp is None else posed(d["V"],d["W"],*sp[1:])
                    src=crossed_faces(src_v[f],sb)
                    before_tri=posed_before[f];old=crossed_faces(before_tri,tb)
                new=changed_hits(before_tri,new_tri,tb,old)
                bi=len(np.setdiff1d(old,src));ai=len(np.setdiff1d(new,src))
                if len(new)>len(old) or ai>bi:safe=False;break
                relative_before+=bi;relative_after+=ai;total_before+=len(old);total_after+=len(new)
                changed=np.any(posed_before!=posed_after,axis=1)
                if not np.any(changed):continue
                # A crossing-free candidate cannot bury previously visible
                # vertices or press unrelated decorative layers together.
                def inward(v):
                    _,_,signed,distance,_=closest_surface(v[changed],tb)
                    return np.count_nonzero((signed<-.0001)&(distance<.012))
                if inward(posed_after)>inward(posed_before):safe=False;break
                for m in names:
                    if m==n:continue
                    dm=source[m];mf=dm["F"]
                    other=posed(positions[m],base_weight(m),pivot,cols,R,off)[mf]
                    if np.any(new_tri.max((0,1))<other.min((0,1))) or np.any(other.max((0,1))<new_tri.min((0,1))):continue
                    sa=d["V"][f] if sp is None else posed(d["V"],d["W"],*sp[1:])[f]
                    sb=dm["V"][mf] if sp is None else posed(dm["V"],dm["W"],*sp[1:])[mf]
                    if not _contact_safe(sa,sb,before_tri,other,new_tri,other,f,mf):safe=False;break
                if not safe:break
            if safe and relative_after<relative_before:
                results[n]=trial
                records[n]={"source_relative_before":relative_before,"source_relative_after":relative_after,
                            "crossing_faces_before":total_before,"crossing_faces_after":total_after,
                            "changed_vertices":int(np.count_nonzero(np.any(trial!=w,axis=1))),
                            "no_sampled_pose_worsened":True}
                break
    return results,records
