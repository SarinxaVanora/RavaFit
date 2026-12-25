"""Bounded pose-relative cloth clearance, using the untouched source as witness."""
from collections import defaultdict
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from surface_distance import closest_surface, crossings, crossed_faces
from .motion_skin import pose_probes, posed, sample, candidate as anatomical_candidate
from .seams import boundary_edges, cross_domain_edges


def _barycentric_field(points, data, field):
    return sample(points,(data["V"],data["F"],field))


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


def clearance_candidate(source,fit,W,source_body,target_body,probes,source_hits,locked,max_mm=2.):
    """Move only source-attached or lost-clearance cloth, less than 2 mm.

    Local contact pressure considers entire crossed triangle samples. Every
    accepted change must improve the source-relative pose intersection count
    without increasing it in any sampled pose; the caller audits static and
    inter-layer clearance for the complete garment.
    """
    from .batch_seams import _check
    P=np.asarray(fit,dtype=float);F=source["F"];sv,sf,_=source_body;tv,tf,_=target_body
    rest=tv[tf]
    _,norm,_,gap,_=closest_surface(P,rest)
    sgap=closest_surface(source["V"],sv[sf])[3]
    allowed=((sgap<.02)|((sgap>gap+.005)&(gap<.01)))&(gap<.025)
    first,raw=_chart_graph(source["V"],P,W)
    allowed[np.isin(raw,raw[locked])]=False
    # Entire chart groups must agree on whether they can move.
    forbidden=np.unique(raw[~allowed]);allowed[np.isin(raw,forbidden)]=False
    graph=_connectivity(F,raw,P,first)
    base_tri=[posed(P,W,probe[1],probe[2],probe[3],probe[4])[F] for probe,_ in probes]
    old=[crossed_faces(tri,body) for tri,(_,body) in zip(base_tri,probes)]
    before=[len(np.setdiff1d(h,s)) for h,s in zip(old,source_hits)]
    if not sum(before):return P,None
    Q=P.copy();accum=np.zeros(len(P));best=P.copy();best_counts=before;best_total=sum(before)
    for _ in range(3):
        need=np.zeros(len(P))
        for (probe,body),src,base,h0 in zip(probes,source_hits,base_tri,old):
            _,pivot,cols,R,offset=probe
            v=posed(Q,W,pivot,cols,R,offset)
            hit=np.setdiff1d(changed_hits(base,v[F],body,h0),src)
            if not len(hit):continue
            tri=v[F[hit]]
            pts=np.concatenate((tri,(tri+tri[:,[1,2,0]])*.5,tri.mean(1)[:,None,:]),axis=1)
            signed=closest_surface(pts.reshape(-1,3),body)[2].reshape(-1,7)
            depth=np.maximum(.0004-signed.min(1),.0004)
            np.maximum.at(need,F[hit].ravel(),np.repeat(depth,3))
        need[~allowed]=0
        seeds=np.flatnonzero(need>.00005)
        if not len(seeds):break
        # Cap to the strongest distinct local pressures so a dense garment
        # never creates an unbounded dense shortest-path allocation.
        ranked=seeds[np.argsort(-need[seeds],kind="stable")]
        seen=set();chosen=[]
        for i in ranked:
            if raw[i] in seen:continue
            seen.add(raw[i]);chosen.append(i)
            if len(chosen)==512:break
        delta=np.zeros(len(first))
        for i in chosen:
            dist=dijkstra(graph,directed=False,indices=int(raw[i]),limit=.015)
            delta=np.maximum(delta,need[i]*np.maximum(1-dist/.015,0)**2)
        move=np.minimum(delta[raw],np.maximum(max_mm/1000-accum,0));move[~allowed]=0
        if not np.any(move>1e-7):break
        Q+=norm*move[:,None];accum+=move
        Q=Q[first][raw]
        counts=[len(np.setdiff1d(changed_hits(base,posed(Q,W,p[1],p[2],p[3],p[4])[F],body,h0),src))
                for (p,body),src,base,h0 in zip(probes,source_hits,base_tri,old)]
        if (sum(counts)<best_total and all(a<=b for a,b in zip(counts,before))
                and _check(P,Q,F,rest)):
            best=Q.copy();best_counts=counts;best_total=sum(counts)
        if best_total==0:break
    if best_total>=sum(before):return P,None
    return best.astype(np.float32),{"source_relative_before":sum(before),"source_relative_after":best_total,
                                    "max_displacement_mm":float(np.linalg.norm(best-P,axis=1).max()*1000),
                                    "no_sampled_pose_worsened":all(a<=b for a,b in zip(best_counts,before))}


def _attachment_candidate(source, guide, guide_weights, guide_displacement, baseline, capacity,lock):
    sw,gap=_barycentric_field(source["V"],guide,guide["W"])
    dw,_=_barycentric_field(source["V"],guide,guide_weights-guide["W"])
    dp,_=_barycentric_field(source["V"],guide,guide_displacement)
    align=np.abs(source["W"]-sw).sum(1)
    gain=np.clip((.008-gap)/.004,0,1)*np.clip((.05-align)/.025,0,1)
    geom_gain=np.clip((.012-gap)/.006,0,1)*np.clip((.05-align)/.025,0,1)
    _,raw=np.unique(source["V"].astype(np.float32),axis=0,return_inverse=True)
    protected=np.isin(raw,raw[lock])
    gain[protected]=0.;geom_gain[protected]=0.
    w=_packed(baseline+gain[:,None]*dw,capacity,baseline)
    return w,geom_gain[:,None]*dp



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


def refine(original,positions,skinning,target_glb,source_body,target_body,capacity,external=None):
    """Preserve original joins and reduce new posed skin intersections."""
    from .batch_seams import _check
    names=list(positions);joints=skinning[names[0]]["joint_names"]
    if any(skinning[n]["joint_names"]!=joints for n in names):return {},{}
    source={n:original.data(n) for n in names}
    if any(source[n]["joint_names"]!=joints for n in names):return {},{}
    locked=protected_vertices(original,positions,external)
    sv,sf,sw=source_body;tv,tf,tw=target_body
    all_probe=[]
    for p in pose_probes(target_glb,joints):
        _,pivot,cols,R,offset=p
        if not np.any(tw[:,cols]>1e-7) and not np.any(sw[:,cols]>1e-7):continue
        all_probe.append((p,posed(sv,sw,pivot,cols,R,offset)[sf],posed(tv,tw,pivot,cols,R,offset)[tf]))
    if not all_probe:return {},{}
    records={};updates={}
    for n in names:
        v=positions[n];w=skinning[n]["weights"];d=source[n]
        if not np.any(np.abs(w-d["W"])>1e-8):continue
        relevant=[(p,a,b) for p,a,b in all_probe if np.any(w[:,p[2]]>1e-7) or np.any(d["W"][:,p[2]]>1e-7)]
        src=[_pose_hits(d["V"],d["W"],d["F"],p,body) for p,body,_ in relevant]
        q,record=clearance_candidate(d,v,w,source_body,target_body,[(p,b) for p,_,b in relevant],src,locked[n])
        if record:
            updates[n]={"positions":q,"weights":w};records[n]=record
    # Convey body-supported cloth's deformation to actual attached trim.
    # Require both source proximity and source-weight agreement, never a
    # material/name classification. Meshes already fitted as skin-following
    # remain independent authoritative solutions.
    guides=[n for n in names if np.any(np.abs(skinning[n]["weights"]-source[n]["W"])>1e-8)]
    for n in names:
        if n in updates:continue
        for g in guides:
            if g==n:continue
            disp=updates.get(g,{}).get("positions",positions[g])-positions[g]
            w,delta=_attachment_candidate(source[n],source[g],skinning[g]["weights"],disp,skinning[n]["weights"],capacity(n),locked[n])
            if n in guides:w=skinning[n]["weights"]
            if not np.array_equal(w,skinning[n]["weights"]) or np.any(np.abs(delta)>1e-7):
                updates[n]={"positions":(positions[n]+delta).astype(np.float32),"weights":w}
                records[n]={"attached_to":g,"max_displacement_mm":float(np.linalg.norm(delta,axis=1).max()*1000)}
                break
    if not updates:return {},{}
    rest=tv[tf]

    def validate(trial):
        from itertools import combinations
        moved={n:x["positions"] for n,x in trial.items()
               if not np.array_equal(x["positions"],positions[n].astype(np.float32))}
        if any(not _check(positions[n],v,source[n]["F"],rest) for n,v in moved.items()):return None
        for a,b in combinations(names,2):
            if a not in moved and b not in moved:continue
            fa,fb=source[a]["F"],source[b]["F"]
            if not _contact_safe(source[a]["V"][fa],source[b]["V"][fb],
                                 positions[a][fa],positions[b][fb],
                                 moved.get(a,positions[a])[fa],moved.get(b,positions[b])[fb],fa,fb):
                return None
        relative={n:[0,0] for n in trial if "source_relative_before" in records[n]}
        # Recheck full posed anatomy and neighbouring cloth after propagating
        # attachment movement. A body correction cannot trade clipping for
        # a new penetration of decorative layers in the same stress pose.
        for p,prior_body,body in all_probe:
            _,pivot,cols,R,offset=p
            old_tri={};new_tri={}
            for n in names:
                d=source[n];previous=skinning[n]["weights"]
                x=trial.get(n,{"positions":positions[n],"weights":previous})
                old_v=posed(positions[n],previous,pivot,cols,R,offset)
                new_v=posed(x["positions"],x["weights"],pivot,cols,R,offset)
                old_tri[n]=old_v[d["F"]];new_tri[n]=new_v[d["F"]]
                if n not in trial:continue
                if np.array_equal(old_v,new_v) and n not in relative:continue
                old=crossed_faces(old_tri[n],body)
                new=changed_hits(old_tri[n],new_tri[n],body,old)
                if len(new)>len(old):return None
                if n in relative:
                    src=_pose_hits(d["V"],d["W"],d["F"],p,prior_body)
                    before=len(np.setdiff1d(old,src));after=len(np.setdiff1d(new,src))
                    if after>before:return None
                    relative[n][0]+=before;relative[n][1]+=after
                if n in moved:
                    changed_vertices=np.any(old_v!=new_v,axis=1)
                    def inward(v):
                        if not np.any(changed_vertices):return 0
                        _,_,signed,distance,_=closest_surface(v[changed_vertices],body)
                        return np.count_nonzero((signed<-.0001)&(distance<.012))
                    if inward(new_v)>inward(old_v):return None
            for a,b in combinations(names,2):
                if a not in trial and b not in trial:continue
                if np.array_equal(old_tri[a],new_tri[a]) and np.array_equal(old_tri[b],new_tri[b]):continue
                av,bv=new_tri[a],new_tri[b]
                if np.any(av.max((0,1))<bv.min((0,1))) or np.any(bv.max((0,1))<av.min((0,1))):continue
                da,db=source[a],source[b]
                sa=posed(da["V"],da["W"],pivot,cols,R,offset)[da["F"]]
                sb=posed(db["V"],db["W"],pivot,cols,R,offset)[db["F"]]
                if not _contact_safe(sa,sb,old_tri[a],old_tri[b],av,bv,da["F"],db["F"]):return None
        if relative and not any(b<a for a,b in relative.values()):return None
        checked={n:dict(records[n]) for n in trial}
        for n,row in checked.items():
            row["max_displacement_mm"]=float(np.linalg.norm(trial[n]["positions"]-positions[n],axis=1).max()*1000)
            if n in relative:
                row["source_relative_before"],row["source_relative_after"]=relative[n]
                row["no_sampled_pose_worsened"]=True
        return checked

    # A full correction can press into a nearby authored layer in motion.
    # Retain the largest safe fraction instead of throwing away every gain.
    for fraction in (1.,.75,.5,.25):
        if fraction==1.:
            trial=updates
        else:
            trial={}
            for n,x in updates.items():
                baseline=skinning[n]["weights"]
                w=_packed(baseline+fraction*(x["weights"]-baseline),capacity(n),baseline)
                v=(positions[n]+fraction*(x["positions"]-positions[n])).astype(np.float32)
                trial[n]={"positions":v,"weights":w}
        checked=validate(trial)
        if checked is not None:
            for r in checked.values():r["accepted_fraction"]=fraction
            return trial,checked
    return {},{}
