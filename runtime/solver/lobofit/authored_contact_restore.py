"""Restore only certified source-local detail where shared finishing introduced contact.
The candidate is the current transaction's own earlier source geometry, never
an older solver or cached fit. Keep all rest seams, layers and winding intact.
"""
import numpy as np
from scipy.spatial import cKDTree
from surface_distance import crossed_faces,closest_surface
from .local_check import _self_delta
from .contact_delta import new_pairs
from .seams import cross_domain_edges


def restore(domains, fitted, earlier, S, T, *, locked=(), progress=None):
    out={k:q.copy() for k,q in fitted.items()};report={};locked=set(locked)
    seams={k:set()for k in domains}
    for a,i,b,j in cross_domain_edges(domains):seams[a].add(i);seams[b].add(j)
    for k,d in domains.items():
        if k in locked:continue
        v,f=d['V'],d['F'];q=out[k];r=earlier[k];source=set(crossed_faces(v[f],S).tolist());old=set(crossed_faces(q[f],T).tolist())-source
        if not old or len(old)>64:continue
        prev=set(crossed_faces(r[f],T).tolist())-source
        repairable=old-prev
        if not repairable:continue
        ids=np.unique(f[np.asarray(sorted(repairable),int)]);dist=cKDTree(v[ids]).query(v)[0]
        # Limited smooth recovery of the original source-local shape; the
        # original seam endpoints and their exact source-space duplicates stay fixed.
        lock=np.zeros(len(v),bool)
        if seams[k]:
            _,group=np.unique(np.c_[v.astype('f4'),q.astype('f4')],axis=0,return_inverse=True);group=group.reshape(-1)
            lock=np.isin(group,group[np.asarray(sorted(seams[k]),int)])
        ss=closest_surface(v,S);before=closest_surface(q,T);valid=(ss[2]>=-.00005)&(ss[3]<.014)&(before[3]<.035)
        original=q[f];normal=np.cross(original[:,1]-original[:,0],original[:,2]-original[:,0]);best=q;best_hits=old
        for radius in (.008,.015,.025,.04):
            w=np.clip((radius-dist)/(radius*.5),0,1);w=w*w*(3-2*w);w[lock]=0
            for factor in (.5,1.):
                trial=(q+(r-q)*(factor*w[:,None])).astype(np.float32)
                if np.max(np.linalg.norm(trial-q,axis=1))>max(.004,radius*.35):continue
                after=set(crossed_faces(trial[f],T).tolist())-source
                if after-old or len(after)>=len(best_hits):continue
                signs=closest_surface(trial,T);near=valid&(signs[3]<.035)
                if np.any(near&(signs[2]<np.minimum(before[2],-.00008)-1e-6)):continue
                exterior=ids[(ss[2][ids]>.00008)&(ss[3][ids]<.014)]
                if np.any(signs[2][exterior]<.00008):continue
                triangles=trial[f];new_normal=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0]);nz=np.linalg.norm(normal,axis=1)>1e-12
                if np.any(nz&(np.sum(normal*new_normal,axis=1)<=0)):continue
                if _self_delta(original.astype(float),triangles.astype(float),f):continue
                if any(new_pairs(original,out[j][domains[j]['F']],triangles,out[j][domains[j]['F']]) for j in domains if j!=k):continue
                best=trial;best_hits=after
            if not best_hits:break
        if len(best_hits)<len(old):
            out[k]=best;report[str(k)]={'before':len(old),'after':len(best_hits),'max_mm':float(np.linalg.norm(best-q,axis=1).max()*1000)}
            if progress:progress(f'Certified source-local contact recovery {len(old)} -> {len(best_hits)}')
    return out,report
